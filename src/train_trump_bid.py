import os
import time
import signal
from collections import deque
import multiprocessing as mp
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from src.whist_env import ContractWhistPlayEnv, TRUMP_CYCLE, apply_frisch_pass
from src.train_play import load_play_checkpoint
from src.train_bid import PlayActorCriticNet, BiddingNet, build_bid_obs_and_mask

NUM_TRUMP_BID_ACTIONS = 46  # 0 = PASS, 1..45 = (tricks 5..13, trump 0..4)
TRUMP_BID_OBS_DIM = 70
MAX_FRISCH_ROUNDS = 4


def action_to_trump_bid(action: int) -> tuple[int, int] | None:
    """Convert action index (0..45) to (tricks, trump_suit) or None for PASS."""
    if action == 0:
        return None
    idx = action - 1
    tricks = 5 + (idx // 5)
    trump_suit = idx % 5
    return tricks, trump_suit


def trump_bid_to_action(tricks: int, trump_suit: int) -> int:
    """Convert (tricks 5..13, trump_suit 0..4) to action index (1..45)."""
    return 1 + (tricks - 5) * 5 + trump_suit


def permute_suit_batch(
    obs: torch.Tensor,
    masks: torch.Tensor,
    actions: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """
    Randomly permutes the 4 trump suits (0=C, 1=D, 2=H, 3=S), keeping 4=NT fixed,
    on opening-auction samples (obs[:, 62] == 0).
    Returns (perm_obs, perm_masks, perm_actions, perm).
    """
    perm = rng.permutation(4)  # new_suit = perm[old_suit]
    inv_perm = np.argsort(perm)  # old_suit = inv_perm[new_suit]

    perm_obs = obs.clone()
    perm_masks = masks.clone()
    perm_actions = actions.clone()

    open_idx = (obs[:, 62] == 0).nonzero(as_tuple=True)[0]
    if open_idx.numel() == 0:
        return perm_obs, perm_masks, perm_actions, perm

    # Permute 52-card hand vector (4 blocks of 13 cards)
    hand_view = obs[open_idx, :52].view(-1, 4, 13)
    perm_obs[open_idx, :52] = hand_view[:, inv_perm, :].reshape(-1, 52)

    # Permute legal mask suit slots across each tricks level 5..13 (5 actions per level: C, D, H, S, NT)
    mask_view = masks[open_idx, 1:46].view(-1, 9, 5)
    suit_perm_5 = np.append(inv_perm, 4)
    perm_masks[open_idx, 1:46] = mask_view[:, :, suit_perm_5].reshape(-1, 45)

    # Remap non-PASS actions whose trump suit is 0..3
    act_open = actions[open_idx]
    non_pass = act_open > 0
    if non_pass.any():
        np_acts = act_open[non_pass] - 1
        tricks_idx = torch.div(np_acts, 5, rounding_mode="floor")
        suit_idx = np_acts % 5
        suit_map = torch.tensor([int(perm[0]), int(perm[1]), int(perm[2]), int(perm[3]), 4], device=actions.device)
        new_suit_idx = suit_map[suit_idx]
        act_open[non_pass] = 1 + tricks_idx * 5 + new_suit_idx
        perm_actions[open_idx] = act_open

    return perm_obs, perm_masks, perm_actions, perm


def select_frisch_cards(hand: set[int], rng: np.random.Generator) -> list[int]:
    """
    Pluggable helper for Frisch card selection: returns 3 cards to pass clockwise.
    Interim heuristic: pass the 3 lowest-ranked cards in the hand (ties broken randomly).
    """
    cards = list(hand)
    cards.sort(key=lambda c: (c % 13, float(rng.random())))
    return cards[:3]


class TrumpBiddingNet(nn.Module):
    """
    Policy & Value network for the trump-selection auction (46 actions).
    Observation dim = 70 floats:
      - Hand (52)
      - Current highest tricks / 13.0 (1)
      - Current highest trump one-hot: C, D, H, S, NT (5)
      - Highest bidder relative seat one-hot (4)
      - Has any bid been placed yet (1)
      - Seat relative to dealer one-hot (4)
      - Whether this player has already passed in current auction (1)
      - Consecutive passes / 3.0 (1)
      - Frisch count / 5.0 (1)
    """

    def __init__(self, obs_dim: int = TRUMP_BID_OBS_DIM, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.bid_logits = nn.Linear(hidden_dim, NUM_TRUMP_BID_ACTIONS)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, legal_mask: torch.Tensor):
        h = self.net(obs)
        logits = self.bid_logits(h)
        masked_logits = logits.masked_fill(legal_mask == 0, -1e9)
        value = self.value_head(h).squeeze(-1)
        return masked_logits, value


def build_trump_bid_obs_and_mask(
    hand: set[int],
    player: int,
    dealer: int,
    highest_action: int,
    highest_bidder: int,
    has_passed: bool,
    consecutive_passes: int,
    frisch_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    obs = np.zeros(TRUMP_BID_OBS_DIM, dtype=np.float32)
    for c in hand:
        obs[c] = 1.0

    if highest_action > 0:
        tricks, trump_suit = action_to_trump_bid(highest_action)
        obs[52] = tricks / 13.0
        obs[53 + trump_suit] = 1.0
        rel_bidder = (highest_bidder - player) % 4
        obs[58 + rel_bidder] = 1.0
        obs[62] = 1.0

    rel_dealer = (player - dealer) % 4
    obs[63 + rel_dealer] = 1.0
    obs[67] = 1.0 if has_passed else 0.0
    obs[68] = consecutive_passes / 3.0
    obs[69] = min(frisch_count, 5) / 5.0

    mask = np.zeros(NUM_TRUMP_BID_ACTIONS, dtype=np.int8)
    mask[0] = 1  # PASS is always legal
    if highest_action == 0:
        mask[1:] = 1
    elif highest_action < NUM_TRUMP_BID_ACTIONS - 1:
        mask[highest_action + 1 :] = 1

    return obs, mask


def _init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def trump_bid_rollout_worker(
    worker_id: int,
    num_hands: int,
    trump_bid_weights: dict,
    bid_weights: dict | None,
    play_weights: dict | None,
    frisch_penalty: float = 0.08,
    scoring_mode: str = "linear",
):
    """
    Simulates `num_hands` full rounds:
      1. Trump-selection auction (with Frisch 3-card passing if all 4 pass)
      2. Winner's optional final raise via frozen BiddingNet
      3. Remaining 3 players' standard bidding (clockwise from winner, Screw the Dealer on last)
      4. 13-trick card play via frozen PlayActorCriticNet
    """
    torch.set_num_threads(1)
    env = ContractWhistPlayEnv(scoring_mode=scoring_mode)
    rng = np.random.default_rng(seed=int(time.time() * 1000) % 2**32 + worker_id)

    trump_bid_net = TrumpBiddingNet()
    trump_bid_net.load_state_dict(trump_bid_weights)
    trump_bid_net.eval()

    bid_net = None
    if bid_weights is not None:
        bid_net = BiddingNet()
        bid_net.load_state_dict(bid_weights)
        bid_net.eval()

    play_net = None
    if play_weights is not None:
        play_net = PlayActorCriticNet(obs_dim=env.obs_dim)
        load_play_checkpoint(play_net, play_weights)
        play_net.eval()

    tb_obs_list = []
    tb_mask_list = []
    tb_act_list = []
    tb_lp_list = []
    tb_val_list = []
    tb_ret_list = []

    total_score = 0.0
    total_seats = 0
    total_frisch = 0
    winning_tricks_sum = 0
    suit_counts = np.zeros(5, dtype=np.int64)

    with torch.no_grad():
        for _ in range(num_hands):
            round_idx = int(rng.integers(0, env.num_rounds))
            dealer = round_idx % 4

            deck = rng.permutation(52)
            hands = [set(int(c) for c in deck[p * 13 : (p + 1) * 13]) for p in range(4)]

            frisch_count = 0
            winner = -1
            winning_action = 0
            step_records = []  # (player, obs, mask, act, lp, val)

            while True:
                highest_action = 0
                highest_bidder = -1
                consecutive_passes = 0
                has_passed = [False] * 4
                turn_idx = 0

                while True:
                    p = (dealer + 1 + turn_idx) % 4
                    turn_idx += 1

                    obs_np, mask_np = build_trump_bid_obs_and_mask(
                        hand=hands[p],
                        player=p,
                        dealer=dealer,
                        highest_action=highest_action,
                        highest_bidder=highest_bidder,
                        has_passed=has_passed[p],
                        consecutive_passes=consecutive_passes,
                        frisch_count=frisch_count,
                    )
                    obs_t = torch.from_numpy(obs_np).unsqueeze(0)
                    mask_t = torch.from_numpy(mask_np).unsqueeze(0)

                    logits, val = trump_bid_net(obs_t, mask_t)
                    dist = Categorical(logits=logits)
                    action = int(dist.sample().item())
                    lp = float(dist.log_prob(torch.tensor(action)).item())

                    step_records.append((p, obs_np, mask_np, action, lp, float(val.item())))

                    if action == 0:
                        has_passed[p] = True
                        consecutive_passes += 1
                        if highest_action == 0 and consecutive_passes == 4:
                            # All 4 passed -> Frisch
                            break
                        if highest_action > 0 and consecutive_passes == 3:
                            winner = highest_bidder
                            winning_action = highest_action
                            break
                    else:
                        highest_action = action
                        highest_bidder = p
                        consecutive_passes = 0
                        has_passed[p] = False

                if winner != -1:
                    break

                # Frisch triggered
                if frisch_count >= MAX_FRISCH_ROUNDS:
                    # Safety cap: force last actor to bid minimum 5 Clubs
                    winner = (dealer + 4) % 4
                    winning_action = 1
                    break

                frisch_count += 1
                total_frisch += 1
                apply_frisch_pass(hands)

            winning_tricks, trump_suit = action_to_trump_bid(winning_action)
            winning_tricks_sum += winning_tricks
            suit_counts[trump_suit] += 1

            # 1) Winner's optional final raise using frozen BiddingNet (same trump_suit, >= winning_tricks)
            if bid_net is not None:
                w_obs_np, w_mask_np = build_bid_obs_and_mask(hands[winner], trump_suit, 0, [])
                w_mask_np[:winning_tricks] = 0
                w_obs_t = torch.from_numpy(w_obs_np).unsqueeze(0)
                w_mask_t = torch.from_numpy(w_mask_np).unsqueeze(0)
                w_logits, _ = bid_net(w_obs_t, w_mask_t)
                winner_final_bid = int(torch.argmax(w_logits, dim=-1).item())
            else:
                winner_final_bid = winning_tricks

            # 2) Remaining 3 players bid clockwise from winner; last gets Screw the Dealer (bid_pos == 3)
            bids = [0] * 4
            bids[winner] = winner_final_bid
            prior_bids = [winner_final_bid]
            remaining_order = [(winner + 1 + i) % 4 for i in range(3)]

            for i, p in enumerate(remaining_order):
                bid_pos = i + 1  # 1, 2, 3
                if bid_net is not None:
                    b_obs_np, b_mask_np = build_bid_obs_and_mask(hands[p], trump_suit, bid_pos, prior_bids)
                    b_obs_t = torch.from_numpy(b_obs_np).unsqueeze(0)
                    b_mask_t = torch.from_numpy(b_mask_np).unsqueeze(0)
                    b_logits, _ = bid_net(b_obs_t, b_mask_t)
                    chosen_bid = int(torch.argmax(b_logits, dim=-1).item())
                else:
                    _, b_mask_np = build_bid_obs_and_mask(hands[p], trump_suit, bid_pos, prior_bids)
                    chosen_bid = int(rng.choice(np.flatnonzero(b_mask_np)))
                bids[p] = chosen_bid
                prior_bids.append(chosen_bid)

            # 3) Play out 13 tricks
            obs, info = env.reset(
                options={"round_idx": round_idx, "dealer": dealer, "trump_suit": trump_suit, "bids": bids}
            )
            env.hands = [set(h) for h in hands]
            obs = env._get_obs(env.current_player)
            info["action_mask"] = env.get_action_mask()

            done = False
            while not done:
                mask = info["action_mask"]
                if play_net is not None:
                    obs_t = torch.from_numpy(obs).unsqueeze(0)
                    mask_t = torch.from_numpy(mask).unsqueeze(0)
                    logits = play_net(obs_t, mask_t)
                    action = int(torch.argmax(logits, dim=-1).item())
                else:
                    action = int(rng.choice(np.flatnonzero(mask)))
                obs, _, done, _, info = env.step(action)

            raw_scores = info["raw_scores"]
            for p in range(4):
                total_seats += 1
                total_score += raw_scores[p]

            hand_frisch_penalty = frisch_penalty * frisch_count
            reward_scale = 15.0 if scoring_mode == "linear" else 45.0
            for p, s_obs, s_mask, s_act, s_lp, s_val in step_records:
                tb_obs_list.append(s_obs)
                tb_mask_list.append(s_mask)
                tb_act_list.append(s_act)
                tb_lp_list.append(s_lp)
                tb_val_list.append(s_val)
                tb_ret_list.append(raw_scores[p] / reward_scale - hand_frisch_penalty)

    return {
        "obs": np.array(tb_obs_list, dtype=np.float32),
        "masks": np.array(tb_mask_list, dtype=np.int8),
        "actions": np.array(tb_act_list, dtype=np.int64),
        "logprobs": np.array(tb_lp_list, dtype=np.float32),
        "values": np.array(tb_val_list, dtype=np.float32),
        "returns": np.array(tb_ret_list, dtype=np.float32),
        "score_sum": total_score,
        "total_seats": total_seats,
        "total_frisch": total_frisch,
        "winning_tricks_sum": winning_tricks_sum,
        "suit_counts": suit_counts,
        "num_hands": num_hands,
    }


def train_trump_bidding(
    total_iterations: int = 100,
    num_workers: int = 6,
    hands_per_worker: int = 256,
    lr: float = 1e-4,
    ppo_epochs: int = 4,
    batch_size: int = 1024,
    entropy_coef_start: float = 0.05,
    entropy_coef_end: float = 0.025,
    sym_coef: float = 0.08,
    frisch_penalty: float = 0.08,
    bid_model_path: str | None = None,
    play_model_path: str | None = None,
    resume_trump_bid_path: str | None = None,
    save_dir: str = "models",
    scoring_mode: str = "linear",
):
    if scoring_mode not in ("linear", "quadratic"):
        raise ValueError(f"Unknown scoring_mode '{scoring_mode}'. Expected 'linear' or 'quadratic'.")

    if bid_model_path is None:
        bid_model_path = f"models/bid_policy_{scoring_mode}_best.pt"
    if play_model_path is None:
        play_model_path = f"models/play_policy_{scoring_mode}_best.pt"

    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bid_weights = None
    if os.path.exists(bid_model_path):
        bid_weights = torch.load(bid_model_path, map_location="cpu", weights_only=True)
        print(f"Loaded frozen Bidding Policy from {bid_model_path}")
    else:
        print(f"WARNING: {bid_model_path} not found! Falling back to random bidding.")

    play_weights = None
    if os.path.exists(play_model_path):
        play_weights = torch.load(play_model_path, map_location="cpu", weights_only=True)
        print(f"Loaded frozen Card-Play Policy from {play_model_path}")
    else:
        print(f"WARNING: {play_model_path} not found! Falling back to random card play.")

    trump_bid_model = TrumpBiddingNet().to(device)
    if resume_trump_bid_path and os.path.exists(resume_trump_bid_path):
        trump_bid_model.load_state_dict(
            torch.load(resume_trump_bid_path, map_location=device, weights_only=True)
        )
        print(f"Resumed Trump-Bidding Policy weights from {resume_trump_bid_path}")

    print(f"Training Trump-Bidding Policy on {device} using {num_workers} CPU rollout workers...")
    print("Press Ctrl+C at any time to save checkpoint and exit immediately.")

    optimizer = optim.AdamW(trump_bid_model.parameters(), lr=lr, weight_decay=1e-5)

    best_avg_score = -1e9
    recent_scores: deque[float] = deque(maxlen=5)
    pool = mp.Pool(processes=num_workers, initializer=_init_worker)

    try:
        for it in range(1, total_iterations + 1):
            t0 = time.perf_counter()
            cpu_weights = {k: v.cpu() for k, v in trump_bid_model.state_dict().items()}

            jobs = [
                (w_id, hands_per_worker, cpu_weights, bid_weights, play_weights, frisch_penalty, scoring_mode)
                for w_id in range(num_workers)
            ]
            results = pool.starmap(trump_bid_rollout_worker, jobs)

            obs = torch.from_numpy(np.concatenate([r["obs"] for r in results])).to(device)
            masks = torch.from_numpy(np.concatenate([r["masks"] for r in results])).to(device)
            actions = torch.from_numpy(np.concatenate([r["actions"] for r in results])).to(device)
            old_logprobs = torch.from_numpy(np.concatenate([r["logprobs"] for r in results])).to(device)
            old_values = torch.from_numpy(np.concatenate([r["values"] for r in results])).to(device)
            returns = torch.from_numpy(np.concatenate([r["returns"] for r in results])).to(device)

            advantages = returns - old_values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            n_samples = obs.shape[0]
            indices = np.arange(n_samples)
            frac = (it - 1) / max(1, total_iterations - 1) if total_iterations > 1 else 1.0
            entropy_coef = entropy_coef_start + frac * (entropy_coef_end - entropy_coef_start)
            sym_rng = np.random.default_rng()

            trump_bid_model.train()
            for _ in range(ppo_epochs):
                np.random.shuffle(indices)
                for start in range(0, n_samples, batch_size):
                    mb_idx = indices[start : start + batch_size]
                    mb_obs = obs[mb_idx]
                    mb_masks = masks[mb_idx]
                    mb_actions = actions[mb_idx]

                    logits, new_values = trump_bid_model(mb_obs, mb_masks)
                    dist = Categorical(logits=logits)
                    new_logprobs = dist.log_prob(mb_actions)
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logprobs - old_logprobs[mb_idx])
                    surr1 = ratio * advantages[mb_idx]
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages[mb_idx]
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = 0.5 * ((new_values - returns[mb_idx]) ** 2).mean()

                    # Suit-symmetry consistency loss on opening-auction states (obs[:, 62] == 0)
                    sym_loss = torch.tensor(0.0, device=device)
                    open_mask = mb_obs[:, 62] == 0
                    if open_mask.any():
                        o_obs = mb_obs[open_mask]
                        o_masks = mb_masks[open_mask]
                        o_acts = mb_actions[open_mask]
                        perm_obs, perm_masks, _, perm = permute_suit_batch(o_obs, o_masks, o_acts, sym_rng)
                        perm_logits, _ = trump_bid_model(perm_obs, perm_masks)

                        inv_perm = np.argsort(perm)
                        suit_perm_5 = np.append(inv_perm, 4)
                        with torch.no_grad():
                            orig_probs = torch.softmax(logits[open_mask], dim=-1)
                            target_probs = orig_probs.clone()
                            target_probs[:, 1:46] = (
                                orig_probs[:, 1:46].view(-1, 9, 5)[:, :, suit_perm_5].reshape(-1, 45)
                            )
                        perm_log_probs = torch.log_softmax(perm_logits, dim=-1)
                        sym_loss = nn.functional.kl_div(perm_log_probs, target_probs, reduction="batchmean")

                    loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy + sym_coef * sym_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(trump_bid_model.parameters(), 0.5)
                    optimizer.step()

            total_seats = sum(r["total_seats"] for r in results)
            total_score = sum(r["score_sum"] for r in results)
            total_frisch = sum(r["total_frisch"] for r in results)
            total_hands = sum(r["num_hands"] for r in results)
            winning_tricks_sum = sum(r["winning_tricks_sum"] for r in results)
            total_suit_counts = np.sum([r["suit_counts"] for r in results], axis=0)
            suit_pcts = 100.0 * total_suit_counts / max(1, total_hands)

            avg_score = total_score / max(1, total_seats)
            recent_scores.append(avg_score)
            rolling_avg = sum(recent_scores) / len(recent_scores)
            avg_win_tricks = winning_tricks_sum / max(1, total_hands)
            frisch_rate = total_frisch / max(1, total_hands)
            dt = time.perf_counter() - t0

            print(
                f"Iter {it:03d}/{total_iterations} | "
                f"Avg Score: {avg_score:+.3f}/seat (Roll5: {rolling_avg:+.3f}) | "
                f"Avg Win Bid: {avg_win_tricks:.2f} | "
                f"Frisch/Hand: {frisch_rate:.2f} | "
                f"Suits: C {suit_pcts[0]:.0f}% D {suit_pcts[1]:.0f}% H {suit_pcts[2]:.0f}% S {suit_pcts[3]:.0f}% NT {suit_pcts[4]:.0f}% | "
                f"Ent: {entropy_coef:.3f} | Steps: {n_samples} | {dt:.1f}s"
            )

            if it >= 5 and rolling_avg > best_avg_score:
                best_avg_score = rolling_avg
                torch.save(
                    trump_bid_model.state_dict(),
                    os.path.join(save_dir, f"trump_bid_policy_{scoring_mode}_best.pt"),
                )

    except KeyboardInterrupt:
        print(f"\nInterrupted! Saving trump_bid_policy_{scoring_mode}_final.pt...")
    finally:
        pool.terminate()
        pool.join()
        torch.save(
            trump_bid_model.state_dict(),
            os.path.join(save_dir, f"trump_bid_policy_{scoring_mode}_final.pt"),
        )
        print(f"Saved trump_bid_policy_{scoring_mode}_final.pt")


if __name__ == "__main__":
    import argparse

    mp.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring-mode", choices=["linear", "quadratic"], default="linear")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--hands-per-worker", type=int, default=256)
    parser.add_argument("--sym-coef", type=float, default=0.08)
    parser.add_argument("--entropy-end", type=float, default=0.025)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    train_trump_bidding(
        total_iterations=args.iterations,
        hands_per_worker=args.hands_per_worker,
        entropy_coef_end=args.entropy_end,
        sym_coef=args.sym_coef,
        resume_trump_bid_path=args.resume,
        scoring_mode=args.scoring_mode,
    )
