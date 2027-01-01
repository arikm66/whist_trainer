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


class PlayActorCriticNet(nn.Module):
    """
    Exact architecture of Stage 1 card-play policy (loaded frozen to simulate tricks).
    """

    def __init__(self, obs_dim: int = 363, hidden_dim: int = 512):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.SiLU()
        self.policy_head = nn.Linear(hidden_dim, 52)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.void_head = nn.Linear(hidden_dim, 12)

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor):
        h = self.input_layer(obs)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        logits = self.policy_head(h)
        masked_logits = logits.masked_fill(action_mask == 0, -1e9)
        return masked_logits


class BiddingNet(nn.Module):
    """
    Policy & Value network for bidding 0..13 with 'Screw the Dealer' action masking.
    Observation dim = 66 floats:
      - Hand (52)
      - Trump suit one-hot: C, D, H, S, NT (5)
      - Bidding order one-hot: 1st, 2nd, 3rd, 4th/Dealer (4)
      - Prior bids in clockwise order (-1.0 if not yet bid, else bid/13.0) (3)
      - Number of prior bids / 3.0 (1)
      - Sum of prior bids / 13.0 (1)
    """

    def __init__(self, obs_dim: int = 66, hidden_dim: int = 256):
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
        self.bid_logits = nn.Linear(hidden_dim, 14)  # Bids 0..13
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, legal_bid_mask: torch.Tensor):
        h = self.net(obs)
        logits = self.bid_logits(h)
        masked_logits = logits.masked_fill(legal_bid_mask == 0, -1e9)
        value = self.value_head(h).squeeze(-1)
        return masked_logits, value


def build_bid_obs_and_mask(hand: set[int], trump_suit: int, bid_pos: int, prior_bids: list[int]):
    """
    Constructs the 66-float bidding state and 14-element legal bid mask.
    """
    obs = np.zeros(66, dtype=np.float32)
    for c in hand:
        obs[c] = 1.0
    obs[52 + trump_suit] = 1.0
    obs[57 + bid_pos] = 1.0

    for i in range(3):
        if i < len(prior_bids):
            obs[61 + i] = prior_bids[i] / 13.0
        else:
            obs[61 + i] = -1.0

    obs[64] = len(prior_bids) / 3.0
    obs[65] = sum(prior_bids) / 13.0

    mask = np.ones(14, dtype=np.int8)
    # Enforce Screw the Dealer on 4th bidder (bid_pos == 3)
    if bid_pos == 3:
        forbidden = 13 - sum(prior_bids)
        if 0 <= forbidden <= 13:
            mask[forbidden] = 0

    return obs, mask


def _init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def bid_rollout_worker(
    worker_id: int,
    num_hands: int,
    bid_weights: dict,
    play_weights: dict | None,
    scoring_mode: str = "linear",
    trump_bid_weights: dict | None = None,
):
    """
    Simulates `num_hands` auctions using BiddingNet, then plays out all 13 tricks
    using the trained Card-Play policy to measure exact points scored per bid.
    """
    torch.set_num_threads(1)
    env = ContractWhistPlayEnv(scoring_mode=scoring_mode)
    rng = np.random.default_rng(seed=int(time.time() * 1000) % 2**32 + worker_id)

    bid_net = BiddingNet()
    bid_net.load_state_dict(bid_weights)
    bid_net.eval()

    play_net = None
    if play_weights is not None:
        play_net = PlayActorCriticNet(obs_dim=env.obs_dim)
        load_play_checkpoint(play_net, play_weights)
        play_net.eval()

    trump_bid_net = None
    if trump_bid_weights is not None:
        from src.train_trump_bid import TrumpBiddingNet

        trump_bid_net = TrumpBiddingNet()
        trump_bid_net.load_state_dict(trump_bid_weights)
        trump_bid_net.eval()

    b_obs_list = []
    b_mask_list = []
    b_act_list = []
    b_lp_list = []
    b_val_list = []
    b_ret_list = []

    exact_hits = 0
    underbids = 0
    overbids = 0
    zero_bids = 0
    one_bids = 0
    total_bids = 0
    total_score = 0.0
    bid_sum = 0

    with torch.no_grad():
        for _ in range(num_hands):
            round_idx = int(rng.integers(0, env.num_rounds))
            dealer = round_idx % 4

            deck = rng.permutation(52)
            hands = [set(int(c) for c in deck[p * 13 : (p + 1) * 13]) for p in range(4)]

            bids = [0] * 4
            seat_records = {}

            if trump_bid_net is not None:
                from src.train_trump_bid import (
                    action_to_trump_bid,
                    build_trump_bid_obs_and_mask,
                    MAX_FRISCH_ROUNDS,
                )

                frisch_count = 0
                winner = -1
                winning_action = 0
                while True:
                    highest_action = 0
                    highest_bidder = -1
                    consecutive_passes = 0
                    has_passed = [False] * 4
                    turn_idx = 0
                    while True:
                        p = (dealer + 1 + turn_idx) % 4
                        turn_idx += 1
                        tb_obs, tb_mask = build_trump_bid_obs_and_mask(
                            hand=hands[p],
                            player=p,
                            dealer=dealer,
                            highest_action=highest_action,
                            highest_bidder=highest_bidder,
                            has_passed=has_passed[p],
                            consecutive_passes=consecutive_passes,
                            frisch_count=frisch_count,
                        )
                        tb_logits, _ = trump_bid_net(
                            torch.from_numpy(tb_obs).unsqueeze(0),
                            torch.from_numpy(tb_mask).unsqueeze(0),
                        )
                        tb_act = int(torch.argmax(tb_logits, dim=-1).item())
                        if tb_act == 0:
                            has_passed[p] = True
                            consecutive_passes += 1
                            if highest_action == 0 and consecutive_passes == 4:
                                break
                            if highest_action > 0 and consecutive_passes == 3:
                                winner = highest_bidder
                                winning_action = highest_action
                                break
                        else:
                            highest_action = tb_act
                            highest_bidder = p
                            consecutive_passes = 0
                            has_passed[p] = False
                    if winner != -1:
                        break
                    if frisch_count >= MAX_FRISCH_ROUNDS:
                        winner = (dealer + 4) % 4
                        winning_action = 1
                        break
                    frisch_count += 1
                    apply_frisch_pass(hands)

                winning_tricks, trump_suit = action_to_trump_bid(winning_action)

                # Winner's optional final raise
                w_obs, w_mask = build_bid_obs_and_mask(hands[winner], trump_suit, 0, [])
                w_mask[:winning_tricks] = 0
                w_logits, w_val = bid_net(
                    torch.from_numpy(w_obs).unsqueeze(0),
                    torch.from_numpy(w_mask).unsqueeze(0),
                )
                w_dist = Categorical(logits=w_logits)
                w_bid = int(w_dist.sample().item())
                w_lp = float(w_dist.log_prob(torch.tensor(w_bid)).item())
                bids[winner] = w_bid
                seat_records[winner] = (w_obs, w_mask, w_bid, w_lp, float(w_val.item()))

                prior_bids = [w_bid]
                for i, p in enumerate([(winner + 1 + k) % 4 for k in range(3)]):
                    obs_np, mask_np = build_bid_obs_and_mask(hands[p], trump_suit, i + 1, prior_bids)
                    logits, val = bid_net(
                        torch.from_numpy(obs_np).unsqueeze(0),
                        torch.from_numpy(mask_np).unsqueeze(0),
                    )
                    dist = Categorical(logits=logits)
                    chosen_bid = int(dist.sample().item())
                    lp = float(dist.log_prob(torch.tensor(chosen_bid)).item())
                    bids[p] = chosen_bid
                    prior_bids.append(chosen_bid)
                    seat_records[p] = (obs_np, mask_np, chosen_bid, lp, float(val.item()))
            else:
                trump_suit = TRUMP_CYCLE[round_idx % 5]
                order = [(dealer + 1 + i) % 4 for i in range(4)]
                prior_bids = []

                for bid_pos, p in enumerate(order):
                    obs_np, mask_np = build_bid_obs_and_mask(hands[p], trump_suit, bid_pos, prior_bids)
                    obs_t = torch.from_numpy(obs_np).unsqueeze(0)
                    mask_t = torch.from_numpy(mask_np).unsqueeze(0)

                    logits, val = bid_net(obs_t, mask_t)
                    dist = Categorical(logits=logits)
                    chosen_bid = int(dist.sample().item())
                    lp = float(dist.log_prob(torch.tensor(chosen_bid)).item())

                    bids[p] = chosen_bid
                    prior_bids.append(chosen_bid)
                    seat_records[p] = (obs_np, mask_np, chosen_bid, lp, float(val.item()))

            # Reset play environment with dealt hands, trump, and auctioned bids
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
                    legal = np.flatnonzero(mask)
                    action = int(rng.choice(legal))
                obs, _, done, _, info = env.step(action)

            raw_scores = info["raw_scores"]
            for p in range(4):
                total_bids += 1
                total_score += raw_scores[p]
                bid_sum += bids[p]
                if bids[p] == 0:
                    zero_bids += 1
                elif bids[p] == 1:
                    one_bids += 1
                if env.tricks_won[p] == bids[p]:
                    exact_hits += 1
                elif env.tricks_won[p] > bids[p]:
                    underbids += 1
                else:
                    overbids += 1

                s_obs, s_mask, s_act, s_lp, s_val = seat_records[p]
                reward_scale = 15.0 if scoring_mode == "linear" else 45.0
                reward = raw_scores[p] / reward_scale

                b_obs_list.append(s_obs)
                b_mask_list.append(s_mask)
                b_act_list.append(s_act)
                b_lp_list.append(s_lp)
                b_val_list.append(s_val)
                b_ret_list.append(reward)

    return {
        "obs": np.array(b_obs_list, dtype=np.float32),
        "masks": np.array(b_mask_list, dtype=np.int8),
        "actions": np.array(b_act_list, dtype=np.int64),
        "logprobs": np.array(b_lp_list, dtype=np.float32),
        "values": np.array(b_val_list, dtype=np.float32),
        "returns": np.array(b_ret_list, dtype=np.float32),
        "exact_hits": exact_hits,
        "underbids": underbids,
        "overbids": overbids,
        "zero_bids": zero_bids,
        "one_bids": one_bids,
        "total_bids": total_bids,
        "score_sum": total_score,
        "bid_sum": bid_sum,
    }


def train_bidding(
    total_iterations: int = 100,
    num_workers: int = 6,
    hands_per_worker: int = 256,
    lr: float = 1e-4,
    ppo_epochs: int = 4,
    batch_size: int = 1024,
    entropy_coef_start: float = 0.05,
    entropy_coef_end: float = 0.025,
    play_model_path: str | None = None,
    trump_bid_model_path: str | None = None,
    resume_bid_path: str | None = None,
    save_dir: str = "models",
    scoring_mode: str = "linear",
):
    if scoring_mode not in ("linear", "quadratic"):
        raise ValueError(f"Unknown scoring_mode '{scoring_mode}'. Expected 'linear' or 'quadratic'.")

    if play_model_path is None:
        play_model_path = f"models/play_policy_{scoring_mode}_best.pt"
    if trump_bid_model_path is None and scoring_mode == "quadratic":
        trump_bid_model_path = f"models/trump_bid_policy_{scoring_mode}_best.pt"

    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    play_weights = None
    if os.path.exists(play_model_path):
        play_weights = torch.load(play_model_path, map_location="cpu", weights_only=True)
        print(f"Loaded Stage 1 Card-Play Policy from {play_model_path}")
    else:
        print(f"WARNING: {play_model_path} not found! Falling back to random card play.")

    trump_bid_weights = None
    if trump_bid_model_path and os.path.exists(trump_bid_model_path):
        trump_bid_weights = torch.load(trump_bid_model_path, map_location="cpu", weights_only=True)
        print(f"Loaded frozen Trump-Bidding Policy from {trump_bid_model_path}")

    bid_model = BiddingNet().to(device)
    if resume_bid_path and os.path.exists(resume_bid_path):
        bid_model.load_state_dict(torch.load(resume_bid_path, map_location=device, weights_only=True))
        print(f"Resumed Bidding Policy weights from {resume_bid_path}")

    print(f"Training Bidding Policy on {device} using {num_workers} CPU rollout workers...")
    print("Press Ctrl+C at any time to save checkpoint and exit immediately.")

    optimizer = optim.AdamW(bid_model.parameters(), lr=lr, weight_decay=1e-5)

    best_avg_score = float("-inf")
    recent_scores: deque[float] = deque(maxlen=5)
    pool = mp.Pool(processes=num_workers, initializer=_init_worker)

    try:
        for it in range(1, total_iterations + 1):
            t0 = time.perf_counter()
            cpu_bid_weights = {k: v.cpu() for k, v in bid_model.state_dict().items()}

            jobs = [
                (w_id, hands_per_worker, cpu_bid_weights, play_weights, scoring_mode, trump_bid_weights)
                for w_id in range(num_workers)
            ]
            results = pool.starmap(bid_rollout_worker, jobs)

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

            bid_model.train()
            for _ in range(ppo_epochs):
                np.random.shuffle(indices)
                for start in range(0, n_samples, batch_size):
                    mb_idx = indices[start : start + batch_size]
                    logits, new_values = bid_model(obs[mb_idx], masks[mb_idx])
                    dist = Categorical(logits=logits)
                    new_logprobs = dist.log_prob(actions[mb_idx])
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logprobs - old_logprobs[mb_idx])
                    surr1 = ratio * advantages[mb_idx]
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages[mb_idx]
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = 0.5 * ((new_values - returns[mb_idx]) ** 2).mean()

                    loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(bid_model.parameters(), 0.5)
                    optimizer.step()

            total_hits = sum(r["exact_hits"] for r in results)
            total_under = sum(r["underbids"] for r in results)
            total_over = sum(r["overbids"] for r in results)
            total_zero = sum(r["zero_bids"] for r in results)
            total_one = sum(r["one_bids"] for r in results)
            total_bids = sum(r["total_bids"] for r in results)
            total_score = sum(r["score_sum"] for r in results)
            total_bid_val = sum(r["bid_sum"] for r in results)

            hit_rate = 100.0 * total_hits / max(1, total_bids)
            under_rate = 100.0 * total_under / max(1, total_bids)
            over_rate = 100.0 * total_over / max(1, total_bids)
            zero_rate = 100.0 * total_zero / max(1, total_bids)
            one_rate = 100.0 * total_one / max(1, total_bids)
            avg_score = total_score / max(1, total_bids)
            recent_scores.append(avg_score)
            rolling_avg = sum(recent_scores) / len(recent_scores)
            avg_bid = total_bid_val / max(1, total_bids)
            dt = time.perf_counter() - t0

            print(
                f"Iter {it:03d}/{total_iterations} | "
                f"Avg Score: {avg_score:+.2f} (Roll5: {rolling_avg:+.2f}) | "
                f"Hit: {hit_rate:4.1f}% Under: {under_rate:4.1f}% Over: {over_rate:4.1f}% | "
                f"0-bid: {zero_rate:4.1f}% 1-bid: {one_rate:4.1f}% | "
                f"Avg Bid: {avg_bid:4.2f} | Ent: {entropy_coef:.3f} | {dt:.2f}s"
            )

            if it >= 5 and rolling_avg > best_avg_score:
                best_avg_score = rolling_avg
                torch.save(bid_model.state_dict(), os.path.join(save_dir, f"bid_policy_{scoring_mode}_best.pt"))

        pool.close()
        pool.join()
    except KeyboardInterrupt:
        print("\nInterrupted by user — terminating worker pool and saving checkpoint...")
        pool.terminate()
        pool.join()

    torch.save(bid_model.state_dict(), os.path.join(save_dir, f"bid_policy_{scoring_mode}_final.pt"))
    print(f"Bidding training complete. Best Avg Score: {best_avg_score:.2f} pts/round")


if __name__ == "__main__":
    import argparse

    mp.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring-mode", choices=["linear", "quadratic"], default="linear")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--hands-per-worker", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--entropy-start", type=float, default=0.05)
    parser.add_argument("--entropy-end", type=float, default=0.025)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    train_bidding(
        total_iterations=args.iterations,
        hands_per_worker=args.hands_per_worker,
        lr=args.lr,
        entropy_coef_start=args.entropy_start,
        entropy_coef_end=args.entropy_end,
        resume_bid_path=args.resume,
        scoring_mode=args.scoring_mode,
    )