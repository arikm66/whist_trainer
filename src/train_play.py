import os
import time
import copy
import signal
from collections import deque
import multiprocessing as mp
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from src.whist_env import ContractWhistPlayEnv, TRUMP_CYCLE, apply_frisch_pass


class ActorCriticNet(nn.Module):
    """
    Residual MLP Policy & Value network for 52-card action-masked play.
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

    def _encode(self, obs: torch.Tensor):
        h = self.input_layer(obs)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return h

    def _policy_value(self, h: torch.Tensor, action_mask: torch.Tensor):
        logits = self.policy_head(h)
        masked_logits = logits.masked_fill(action_mask == 0, -1e9)
        value = self.value_head(h).squeeze(-1)
        return masked_logits, value

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor):
        h = self._encode(obs)
        return self._policy_value(h, action_mask)

    def forward_with_aux(self, obs: torch.Tensor, action_mask: torch.Tensor):
        h = self._encode(obs)
        logits, value = self._policy_value(h, action_mask)
        return logits, value, self.void_head(h)


def load_play_checkpoint(model: nn.Module, weights: dict[str, torch.Tensor]) -> None:
    """Load current weights, migrating the previous 335-feature policy if needed."""
    model_weights = model.state_dict()
    weights = dict(weights)
    old_input = weights.get("input_layer.0.weight")
    new_input = model_weights["input_layer.0.weight"]
    if (
        old_input is not None
        and tuple(old_input.shape) == (new_input.shape[0], 335)
        and new_input.shape[1] == 363
    ):
        expanded_input = torch.zeros_like(new_input)
        expanded_input[:, :335] = old_input
        weights["input_layer.0.weight"] = expanded_input

    # Older checkpoints predate the auxiliary task; retain the new head's initialization.
    missing_aux = {"void_head.weight", "void_head.bias"} - weights.keys()
    if missing_aux:
        if missing_aux != {"void_head.weight", "void_head.bias"}:
            raise RuntimeError("Checkpoint has an incomplete opponent-void prediction head.")
        if not all(key in model_weights for key in missing_aux):
            raise RuntimeError("The play model does not define the opponent-void prediction head.")
        weights.update({key: model_weights[key] for key in missing_aux})
    model.load_state_dict(weights)


class BiddingNet(nn.Module):
    """
    Exact architecture of Stage 2 Bidding Policy (loaded frozen to run realistic auctions).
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
        self.bid_logits = nn.Linear(hidden_dim, 14)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, legal_bid_mask: torch.Tensor):
        h = self.net(obs)
        logits = self.bid_logits(h)
        masked_logits = logits.masked_fill(legal_bid_mask == 0, -1e9)
        return masked_logits


def build_bid_obs_and_mask(hand: set[int], trump_suit: int, bid_pos: int, prior_bids: list[int]):
    obs = np.zeros(66, dtype=np.float32)
    for c in hand:
        obs[c] = 1.0
    obs[52 + trump_suit] = 1.0
    obs[57 + bid_pos] = 1.0

    for i in range(3):
        obs[61 + i] = (prior_bids[i] / 13.0) if i < len(prior_bids) else -1.0

    obs[64] = len(prior_bids) / 3.0
    obs[65] = sum(prior_bids) / 13.0

    mask = np.ones(14, dtype=np.int8)
    if bid_pos == 3:
        forbidden = 13 - sum(prior_bids)
        if 0 <= forbidden <= 13:
            mask[forbidden] = 0
    return obs, mask


def _init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def rollout_worker(
    worker_id: int,
    num_hands: int,
    learner_weights: dict,
    opp_weights_list: list,
    bid_weights: dict | None = None,
    scoring_mode: str = "linear",
    trump_bid_weights: dict | None = None,
    diverse_bid_prob: float = 0.15,
):
    """
    Runs `num_hands` complete 13-trick episodes on CPU.
    If `trump_bid_weights` and `bid_weights` are provided, runs the full trump-selection
    auction (with Frisch) + standard bidding; otherwise uses `bid_weights` with cyclic
    trumps or the environment's heuristic bids.
    """
    torch.set_num_threads(1)
    env = ContractWhistPlayEnv(scoring_mode=scoring_mode)
    rng = np.random.default_rng(seed=int(time.time() * 1000) % 2**32 + worker_id)

    learner_net = ActorCriticNet(obs_dim=env.obs_dim)
    learner_net.load_state_dict(learner_weights)
    learner_net.eval()

    opp_nets = []
    for w in opp_weights_list:
        net = ActorCriticNet(obs_dim=env.obs_dim)
        net.load_state_dict(w)
        net.eval()
        opp_nets.append(net)

    trump_bid_net = None
    if trump_bid_weights is not None:
        from src.train_trump_bid import TrumpBiddingNet

        trump_bid_net = TrumpBiddingNet()
        trump_bid_net.load_state_dict(trump_bid_weights)
        trump_bid_net.eval()

    bid_net = None
    if bid_weights is not None:
        bid_net = BiddingNet()
        bid_net.load_state_dict(bid_weights)
        bid_net.eval()

    traj_obs = []
    traj_masks = []
    traj_actions = []
    traj_logprobs = []
    traj_values = []
    traj_returns = []
    traj_void_targets = []

    exact_hits = 0
    zero_bids = 0
    zero_bid_made = 0
    total_learner_seats = 0
    total_score = 0.0
    gamma = 0.96

    with torch.no_grad():
        for _ in range(num_hands):
            use_diverse = float(rng.random()) < diverse_bid_prob
            if trump_bid_net is not None and bid_net is not None and not use_diverse:
                from src.train_trump_bid import (
                    action_to_trump_bid,
                    build_trump_bid_obs_and_mask,
                    MAX_FRISCH_ROUNDS,
                )

                round_idx = int(rng.integers(0, env.num_rounds))
                dealer = round_idx % 4
                deck = rng.permutation(52)
                hands = [set(int(c) for c in deck[p * 13 : (p + 1) * 13]) for p in range(4)]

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
                bids = [0] * 4
                w_obs, w_mask = build_bid_obs_and_mask(hands[winner], trump_suit, 0, [])
                w_mask[:winning_tricks] = 0
                w_logits = bid_net(torch.from_numpy(w_obs).unsqueeze(0), torch.from_numpy(w_mask).unsqueeze(0))
                bids[winner] = int(Categorical(logits=w_logits).sample().item())

                prior_bids = [bids[winner]]
                for i, p in enumerate([(winner + 1 + k) % 4 for k in range(3)]):
                    b_obs, b_mask = build_bid_obs_and_mask(hands[p], trump_suit, i + 1, prior_bids)
                    logits = bid_net(torch.from_numpy(b_obs).unsqueeze(0), torch.from_numpy(b_mask).unsqueeze(0))
                    chosen_bid = int(Categorical(logits=logits).sample().item())
                    bids[p] = chosen_bid
                    prior_bids.append(chosen_bid)

                obs, info = env.reset(
                    options={"round_idx": round_idx, "dealer": dealer, "trump_suit": trump_suit, "bids": bids}
                )
                env.hands = [set(h) for h in hands]
                obs = env._get_obs(env.current_player)
                info["action_mask"] = env.get_action_mask()
            elif bid_net is not None and not use_diverse:
                round_idx = int(rng.integers(0, env.num_rounds))
                dealer = round_idx % 4
                trump_suit = TRUMP_CYCLE[round_idx % 5]
                deck = rng.permutation(52)
                hands = [set(int(c) for c in deck[p * 13 : (p + 1) * 13]) for p in range(4)]

                order = [(dealer + 1 + i) % 4 for i in range(4)]
                bids = [0] * 4
                prior_bids = []
                for bid_pos, p in enumerate(order):
                    b_obs, b_mask = build_bid_obs_and_mask(hands[p], trump_suit, bid_pos, prior_bids)
                    logits = bid_net(
                        torch.from_numpy(b_obs).unsqueeze(0),
                        torch.from_numpy(b_mask).unsqueeze(0),
                    )
                    # Sample bids so play network sees realistic auction variance
                    chosen_bid = int(Categorical(logits=logits).sample().item())
                    bids[p] = chosen_bid
                    prior_bids.append(chosen_bid)

                obs, info = env.reset(
                    options={"round_idx": round_idx, "dealer": dealer, "trump_suit": trump_suit, "bids": bids}
                )
                env.hands = [set(h) for h in hands]
                obs = env._get_obs(env.current_player)
                info["action_mask"] = env.get_action_mask()
            else:
                obs, info = env.reset()

            seats = rng.permutation(4)
            learner_seats = set(seats[:2].tolist())
            seat_models = {}
            for s in range(4):
                if s in learner_seats or not opp_nets:
                    seat_models[s] = learner_net
                else:
                    seat_models[s] = opp_nets[int(rng.integers(0, len(opp_nets)))]

            ep_records = {s: [] for s in learner_seats}

            done = False
            while not done:
                p = env.current_player
                mask = info["action_mask"]
                obs_t = torch.from_numpy(obs).unsqueeze(0)
                mask_t = torch.from_numpy(mask).unsqueeze(0)

                logits, val = seat_models[p](obs_t, mask_t)
                dist = Categorical(logits=logits)
                action = int(dist.sample().item())

                prev_won = list(env.tricks_won)
                prev_tricks_played = env.tricks_played

                obs, _, done, _, info = env.step(action)

                trick_finished = env.tricks_played > prev_tricks_played
                step_r = 0.0
                if trick_finished and p in learner_seats:
                    won_trick = env.tricks_won[p] > prev_won[p]
                    bid = env.bids[p]
                    if won_trick:
                        step_r = 0.08 if env.tricks_won[p] <= bid else -0.14
                    else:
                        step_r = 0.03 if env.tricks_won[p] == bid else 0.0

                if p in learner_seats:
                    void_target = np.array(
                        [
                            [
                                float(
                                    not any(
                                        card // 13 == suit
                                        for card in env.hands[(p + offset) % 4]
                                    )
                                )
                                for suit in range(4)
                            ]
                            for offset in (1, 2, 3)
                        ],
                        dtype=np.float32,
                    ).reshape(12)
                    ep_records[p].append(
                        [
                            obs_t.squeeze(0).numpy().copy(),
                            mask.copy(),
                            action,
                            float(dist.log_prob(torch.tensor(action)).item()),
                            float(val.item()),
                            step_r,
                            void_target,
                        ]
                    )

                if trick_finished:
                    for s in learner_seats:
                        if s != p and len(ep_records[s]) > 0:
                            won_trick = env.tricks_won[s] > prev_won[s]
                            bid = env.bids[s]
                            if won_trick:
                                r_s = 0.08 if env.tricks_won[s] <= bid else -0.14
                            else:
                                r_s = 0.03 if env.tricks_won[s] == bid else 0.0
                            ep_records[s][-1][5] += r_s

            raw_scores = info["raw_scores"]
            term_rewards = info["rewards"]
            for s in learner_seats:
                total_learner_seats += 1
                total_score += raw_scores[s]
                if env.bids[s] == 0:
                    zero_bids += 1
                    if env.tricks_won[s] == 0:
                        zero_bid_made += 1
                if env.tricks_won[s] == env.bids[s]:
                    exact_hits += 1

                recs = ep_records[s]
                recs[-1][5] += term_rewards[s]

                running_ret = 0.0
                seat_returns = [0.0] * len(recs)
                for t in reversed(range(len(recs))):
                    running_ret = recs[t][5] + gamma * running_ret
                    seat_returns[t] = running_ret

                for t, (s_obs, s_mask, s_act, s_lp, s_val, _, s_void_target) in enumerate(recs):
                    traj_obs.append(s_obs)
                    traj_masks.append(s_mask)
                    traj_actions.append(s_act)
                    traj_logprobs.append(s_lp)
                    traj_values.append(s_val)
                    traj_returns.append(seat_returns[t])
                    traj_void_targets.append(s_void_target)

    return {
        "obs": np.array(traj_obs, dtype=np.float32),
        "masks": np.array(traj_masks, dtype=np.int8),
        "actions": np.array(traj_actions, dtype=np.int64),
        "logprobs": np.array(traj_logprobs, dtype=np.float32),
        "values": np.array(traj_values, dtype=np.float32),
        "returns": np.array(traj_returns, dtype=np.float32),
        "void_targets": np.array(traj_void_targets, dtype=np.float32),
        "exact_hits": exact_hits,
        "zero_bids": zero_bids,
        "zero_bid_made": zero_bid_made,
        "seats": total_learner_seats,
        "score_sum": total_score,
    }


def train(
    total_iterations: int = 100,
    num_workers: int = 12,
    hands_per_worker: int = 256,
    lr: float = 1e-4,
    ppo_epochs: int = 4,
    batch_size: int = 4096,
    entropy_coef_start: float = 0.012,
    entropy_coef_end: float = 0.005,
    resume_play_path: str | None = None,
    bid_model_path: str | None = None,
    trump_bid_model_path: str | None = None,
    diverse_bid_prob: float = 0.15,
    save_dir: str = "models",
    scoring_mode: str = "linear",
):
    if scoring_mode not in ("linear", "quadratic"):
        raise ValueError(f"Unknown scoring_mode '{scoring_mode}'. Expected 'linear' or 'quadratic'.")

    if resume_play_path is None:
        resume_play_path = f"models/play_policy_{scoring_mode}_best.pt"
    if bid_model_path is None:
        bid_model_path = f"models/bid_policy_{scoring_mode}_best.pt"
    if trump_bid_model_path is None and scoring_mode == "quadratic":
        trump_bid_model_path = f"models/trump_bid_policy_{scoring_mode}_best.pt"

    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ActorCriticNet(obs_dim=ContractWhistPlayEnv().obs_dim).to(device)
    if resume_play_path and os.path.exists(resume_play_path):
        load_play_checkpoint(
            model, torch.load(resume_play_path, map_location=device, weights_only=True)
        )
        print(f"Resumed Card-Play Policy weights from {resume_play_path}")

    bid_weights = None
    if bid_model_path and os.path.exists(bid_model_path):
        bid_weights = torch.load(bid_model_path, map_location="cpu", weights_only=True)
        print(f"Loaded Stage 2 Bidding Policy from {bid_model_path} for realistic table auctions")
    else:
        print("Using built-in heuristic bids (no bid_policy_best.pt found).")

    trump_bid_weights = None
    if trump_bid_model_path and os.path.exists(trump_bid_model_path):
        trump_bid_weights = torch.load(trump_bid_model_path, map_location="cpu", weights_only=True)
        print(f"Loaded Trump-Bidding Policy from {trump_bid_model_path} for realistic trump auctions")

    print(f"Training Card-Play Policy on {device} using {num_workers} CPU rollout workers...")
    print("Press Ctrl+C at any time to save checkpoint and exit immediately.")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    opponent_pool = [copy.deepcopy(model.cpu().state_dict())]
    model.to(device)

    best_hit_rate = 0.0
    recent_hit_rates: deque[float] = deque(maxlen=5)
    pool = mp.Pool(processes=num_workers, initializer=_init_worker)

    try:
        for it in range(1, total_iterations + 1):
            t0 = time.perf_counter()
            cpu_weights = {k: v.cpu() for k, v in model.state_dict().items()}

            pool_indices = np.random.choice(
                len(opponent_pool), size=min(3, len(opponent_pool)), replace=False
            )
            sampled_opps = [opponent_pool[i] for i in pool_indices]

            jobs = [
                (w_id, hands_per_worker, cpu_weights, sampled_opps, bid_weights, scoring_mode, trump_bid_weights, diverse_bid_prob)
                for w_id in range(num_workers)
            ]
            results = pool.starmap(rollout_worker, jobs)

            obs = torch.from_numpy(np.concatenate([r["obs"] for r in results])).to(device)
            masks = torch.from_numpy(np.concatenate([r["masks"] for r in results])).to(device)
            actions = torch.from_numpy(np.concatenate([r["actions"] for r in results])).to(device)
            old_logprobs = torch.from_numpy(np.concatenate([r["logprobs"] for r in results])).to(device)
            old_values = torch.from_numpy(np.concatenate([r["values"] for r in results])).to(device)
            returns = torch.from_numpy(np.concatenate([r["returns"] for r in results])).to(device)
            void_targets = torch.from_numpy(
                np.concatenate([r["void_targets"] for r in results])
            ).to(device)

            advantages = returns - old_values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            n_samples = obs.shape[0]
            indices = np.arange(n_samples)

            frac = (it - 1) / max(1, total_iterations - 1) if total_iterations > 1 else 1.0
            entropy_coef = entropy_coef_start + frac * (entropy_coef_end - entropy_coef_start)
            model.train()
            for _ in range(ppo_epochs):
                np.random.shuffle(indices)
                for start in range(0, n_samples, batch_size):
                    mb_idx = indices[start : start + batch_size]
                    logits, new_values, void_logits = model.forward_with_aux(
                        obs[mb_idx], masks[mb_idx]
                    )
                    dist = Categorical(logits=logits)
                    new_logprobs = dist.log_prob(actions[mb_idx])
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logprobs - old_logprobs[mb_idx])
                    surr1 = ratio * advantages[mb_idx]
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages[mb_idx]
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = 0.5 * ((new_values - returns[mb_idx]) ** 2).mean()
                    void_loss = nn.functional.binary_cross_entropy_with_logits(
                        void_logits, void_targets[mb_idx]
                    )

                    loss = (
                        policy_loss
                        + 0.5 * value_loss
                        + 0.15 * void_loss
                        - entropy_coef * entropy
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

            if it % 20 == 0:
                opponent_pool.append({k: v.cpu() for k, v in model.state_dict().items()})
                if len(opponent_pool) > 12:
                    opponent_pool.pop(0)

            total_hits = sum(r["exact_hits"] for r in results)
            total_zero = sum(r["zero_bids"] for r in results)
            total_zero_made = sum(r["zero_bid_made"] for r in results)
            total_seats = sum(r["seats"] for r in results)
            total_score = sum(r["score_sum"] for r in results)
            hit_rate = 100.0 * total_hits / max(1, total_seats)
            recent_hit_rates.append(hit_rate)
            rolling_hit = sum(recent_hit_rates) / len(recent_hit_rates)
            zero_made_rate = 100.0 * total_zero_made / max(1, total_zero)
            avg_score = total_score / max(1, total_seats)
            dt = time.perf_counter() - t0

            print(
                f"Iter {it:03d}/{total_iterations} | "
                f"Hit: {hit_rate:5.1f}% (Roll5: {rolling_hit:5.1f}%) | "
                f"Avg Score: {avg_score:+5.2f} | "
                f"0-bid Made: {zero_made_rate:5.1f}% | "
                f"Ent: {entropy_coef:.4f} | Steps: {n_samples:,} ({dt:.2f}s)"
            )

            if it >= 5 and rolling_hit > best_hit_rate:
                best_hit_rate = rolling_hit
                torch.save(model.state_dict(), os.path.join(save_dir, f"play_policy_{scoring_mode}_best.pt"))

        pool.close()
        pool.join()
    except KeyboardInterrupt:
        print("\nInterrupted by user — terminating worker pool and saving checkpoint...")
        pool.terminate()
        pool.join()

    torch.save(model.state_dict(), os.path.join(save_dir, f"play_policy_{scoring_mode}_final.pt"))
    print(f"Saved model to {save_dir}/play_policy_{scoring_mode}_final.pt (Best Hit Rate: {best_hit_rate:.1f}%)")


if __name__ == "__main__":
    import argparse

    mp.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring-mode", choices=["linear", "quadratic"], default="linear")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--hands-per-worker", type=int, default=256)
    parser.add_argument("--entropy-start", type=float, default=0.012)
    parser.add_argument("--entropy-end", type=float, default=0.005)
    parser.add_argument("--diverse-bid-prob", type=float, default=0.15)
    args = parser.parse_args()
    train(
        total_iterations=args.iterations,
        hands_per_worker=args.hands_per_worker,
        lr=args.lr,
        entropy_coef_start=args.entropy_start,
        entropy_coef_end=args.entropy_end,
        resume_play_path=args.resume,
        diverse_bid_prob=args.diverse_bid_prob,
        scoring_mode=args.scoring_mode,
    )