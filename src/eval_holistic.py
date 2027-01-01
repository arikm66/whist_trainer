import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import torch

from src.whist_env import (
    ContractWhistPlayEnv,
    TRUMP_CYCLE,
    TRUMP_NAMES,
    apply_frisch_pass,
)
from src.train_play import load_play_checkpoint
from src.train_bid import PlayActorCriticNet, BiddingNet, build_bid_obs_and_mask
from src.train_trump_bid import (
    TrumpBiddingNet,
    action_to_trump_bid,
    build_trump_bid_obs_and_mask,
    MAX_FRISCH_ROUNDS,
)


def heuristic_bid(hand: set[int], trump_suit: int, bid_pos: int, prior_bids: list[int]) -> int:
    """Simple hand-strength heuristic bid for baseline comparison."""
    est = 0.0
    for c in hand:
        suit = c // 13
        rank = c % 13
        if suit == trump_suit:
            if rank >= 9:
                est += 0.9
            elif rank >= 6:
                est += 0.5
            else:
                est += 0.25
        else:
            if rank == 12:
                est += 0.95
            elif rank == 11:
                est += 0.65
            elif rank == 10:
                est += 0.3
    b = int(round(max(0.0, min(13.0, est))))
    if bid_pos == 3 and (sum(prior_bids) + b) == 13:
        b = b - 1 if b > 0 else b + 1
    return b


def heuristic_play(hand: set[int], legal_mask: np.ndarray, current_trick: list[tuple[int, int]], trump_suit: int) -> int:
    """Simple greedy/low-card heuristic play for baseline comparison."""
    legal = np.flatnonzero(legal_mask)
    if len(legal) == 1:
        return int(legal[0])
    if not current_trick:
        # Lead highest non-trump if available, else lowest card
        non_trump = [int(c) for c in legal if (c // 13) != trump_suit]
        if non_trump:
            return max(non_trump, key=lambda c: c % 13)
        return int(min(legal, key=lambda c: c % 13))
    # Follow: play lowest legal card
    return int(min(legal, key=lambda c: (1 if c // 13 == trump_suit else 0, c % 13)))


def run_trump_auction(
    hands: list[set[int]],
    dealer: int,
    trump_bid_net: TrumpBiddingNet,
    device: torch.device,
    stats: dict | None = None,
) -> tuple[int, int, int, int]:
    """Runs trump-selection auction + Frisch. Returns (winner, winning_tricks, trump_suit, frisch_count)."""
    frisch_count = 0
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
            obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)

            raw_logits = trump_bid_net.bid_logits(trump_bid_net.net(obs_t))
            raw_top = int(torch.argmax(raw_logits, dim=-1).item())
            masked_logits, _ = trump_bid_net(obs_t, mask_t)
            action = int(torch.argmax(masked_logits, dim=-1).item())

            if stats is not None:
                stats["turns"] += 1
                if mask_np[raw_top] == 0:
                    stats["illegal_raw_top"] += 1
                if action == 0:
                    stats["passes"] += 1
                else:
                    stats["bids"] += 1

            if action == 0:
                has_passed[p] = True
                consecutive_passes += 1
                if highest_action == 0 and consecutive_passes == 4:
                    break
                if highest_action > 0 and consecutive_passes == 3:
                    winning_tricks, trump_suit = action_to_trump_bid(highest_action)
                    return highest_bidder, winning_tricks, trump_suit, frisch_count
            else:
                highest_action = action
                highest_bidder = p
                consecutive_passes = 0
                has_passed[p] = False

        if frisch_count >= MAX_FRISCH_ROUNDS:
            winning_tricks, trump_suit = action_to_trump_bid(1)
            return (dealer + 4) % 4, winning_tricks, trump_suit, frisch_count

        frisch_count += 1
        apply_frisch_pass(hands)


def simulate_round(
    round_idx: int,
    dealer: int,
    orig_hands: list[set[int]],
    seat_types: tuple[str, str, str, str],
    scoring_mode: str,
    with_trump_auction: bool,
    trump_bid_net: TrumpBiddingNet | None,
    bid_net: BiddingNet,
    play_net: PlayActorCriticNet,
    device: torch.device,
    rng: np.random.Generator,
    trump_stats: dict | None = None,
    play_stats: dict | None = None,
):
    hands = [set(h) for h in orig_hands]
    env = ContractWhistPlayEnv(scoring_mode=scoring_mode)

    winner = -1
    winning_tricks = 0
    if with_trump_auction:
        assert trump_bid_net is not None
        winner, winning_tricks, trump_suit, _ = run_trump_auction(
            hands, dealer, trump_bid_net, device, stats=trump_stats
        )
    else:
        trump_suit = TRUMP_CYCLE[round_idx % 5]

    bids = [0] * 4
    if with_trump_auction:
        # Winner's optional final raise
        if seat_types[winner] == "model":
            w_obs_np, w_mask_np = build_bid_obs_and_mask(hands[winner], trump_suit, 0, [])
            w_mask_np[:winning_tricks] = 0
            w_logits, _ = bid_net(
                torch.from_numpy(w_obs_np).unsqueeze(0).to(device),
                torch.from_numpy(w_mask_np).unsqueeze(0).to(device),
            )
            bids[winner] = int(torch.argmax(w_logits, dim=-1).item())
        else:
            bids[winner] = winning_tricks

        prior_bids = [bids[winner]]
        order = [(winner + 1 + k) % 4 for k in range(3)]
        bid_positions = [1, 2, 3]
    else:
        prior_bids = []
        order = [(dealer + 1 + k) % 4 for k in range(4)]
        bid_positions = [0, 1, 2, 3]

    for pos, p in zip(bid_positions, order):
        st = seat_types[p]
        if st == "model":
            b_obs_np, b_mask_np = build_bid_obs_and_mask(hands[p], trump_suit, pos, prior_bids)
            b_logits, _ = bid_net(
                torch.from_numpy(b_obs_np).unsqueeze(0).to(device),
                torch.from_numpy(b_mask_np).unsqueeze(0).to(device),
            )
            chosen_bid = int(torch.argmax(b_logits, dim=-1).item())
        elif st == "heuristic":
            chosen_bid = heuristic_bid(hands[p], trump_suit, pos, prior_bids)
        else:
            _, b_mask_np = build_bid_obs_and_mask(hands[p], trump_suit, pos, prior_bids)
            chosen_bid = int(rng.choice(np.flatnonzero(b_mask_np)))
        bids[p] = chosen_bid
        prior_bids.append(chosen_bid)

    obs, info = env.reset(
        options={"round_idx": round_idx, "dealer": dealer, "trump_suit": trump_suit, "bids": bids}
    )
    env.hands = [set(h) for h in hands]
    obs = env._get_obs(env.current_player)
    info["action_mask"] = env.get_action_mask()

    done = False
    while not done:
        p = env.current_player
        st = seat_types[p]
        mask = info["action_mask"]
        if st == "model":
            logits = play_net(
                torch.from_numpy(obs).unsqueeze(0).to(device),
                torch.from_numpy(mask).unsqueeze(0).to(device),
            )
            if play_stats is not None:
                probs = torch.softmax(logits, dim=-1)
                log_probs = torch.log_softmax(logits, dim=-1)
                ent = float(-(probs * log_probs).sum(dim=-1).item())
                max_p = float(probs.max(dim=-1).values.item())
                play_stats["entropy_sum"] += ent
                play_stats["max_prob_sum"] += max_p
                play_stats["steps"] += 1
            action = int(torch.argmax(logits, dim=-1).item())
        elif st == "heuristic":
            action = heuristic_play(env.hands[p], mask, env.current_trick, trump_suit)
        else:
            action = int(rng.choice(np.flatnonzero(mask)))
        obs, _, done, _, info = env.step(action)

    return {
        "scores": info["raw_scores"],
        "bids": bids,
        "tricks_won": list(env.tricks_won),
        "winner": winner,
        "winning_tricks": winning_tricks,
        "trump_suit": trump_suit,
    }


def summarize_matchup(scores_per_seat: list[float], first_places: int, last_places: int, num_games: int) -> dict:
    arr = np.array(scores_per_seat, dtype=np.float64)
    return {
        "mean_score": float(np.mean(arr)),
        "std_score": float(np.std(arr)),
        "median_score": float(np.median(arr)),
        "first_place_rate": float(first_places / max(1, num_games)),
        "last_place_rate": float(last_places / max(1, num_games)),
    }


def main():
    parser = argparse.ArgumentParser(description="Holistic evaluation of trained Whist models (read-only).")
    parser.add_argument("--scoring-mode", choices=["linear", "quadratic"], required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--no-trump-auction", action="store_true")
    group.add_argument("--with-trump-auction", action="store_true")
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scoring_mode = args.scoring_mode
    with_trump_auction = args.with_trump_auction
    num_games = args.num_games
    seed = args.seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bid_net = BiddingNet().to(device)
    bid_net.load_state_dict(
        torch.load(f"models/bid_policy_{scoring_mode}_best.pt", map_location=device, weights_only=True)
    )
    bid_net.eval()

    play_net = PlayActorCriticNet(obs_dim=363).to(device)
    load_play_checkpoint(
        play_net,
        torch.load(f"models/play_policy_{scoring_mode}_best.pt", map_location=device, weights_only=True),
    )
    play_net.eval()

    trump_bid_net = None
    if with_trump_auction:
        trump_bid_net = TrumpBiddingNet().to(device)
        trump_bid_net.load_state_dict(
            torch.load(f"models/trump_bid_policy_{scoring_mode}_best.pt", map_location=device, weights_only=True)
        )
        trump_bid_net.eval()

    deal_rng = np.random.default_rng(seed)
    deals = []
    for _ in range(num_games):
        round_idx = int(deal_rng.integers(0, 10))
        dealer = round_idx % 4
        deck = deal_rng.permutation(52)
        hands = [set(int(c) for c in deck[p * 13 : (p + 1) * 13]) for p in range(4)]
        deals.append((round_idx, dealer, hands))

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 1)
    log_every = max(1, num_games // 5)

    # 1. Self-play (all 4 seats = model)
    print(f"[1/3] Running Self-Play ({num_games} games)...", flush=True)
    sp_scores = []
    sp_first = 0
    sp_last = 0
    exact_hits = 0
    underbids = 0
    overbids = 0
    mae_sum = 0
    bid_hist = [0] * 14
    bid_sum_diffs = []
    play_stats = {"entropy_sum": 0.0, "max_prob_sum": 0.0, "steps": 0}
    trump_stats = {"turns": 0, "illegal_raw_top": 0, "passes": 0, "bids": 0}
    win_tricks_hist = {str(k): 0 for k in range(5, 14)}
    win_suit_hist = {name: 0 for name in TRUMP_NAMES}
    winner_made_contract = 0
    winner_scores = []
    non_winner_scores = []

    with torch.no_grad():
        for idx, (round_idx, dealer, hands) in enumerate(deals, start=1):
            res = simulate_round(
                round_idx, dealer, hands, ("model", "model", "model", "model"),
                scoring_mode, with_trump_auction, trump_bid_net, bid_net, play_net,
                device, rng, trump_stats=trump_stats if with_trump_auction else None,
                play_stats=play_stats,
            )
            scores = res["scores"]
            sp_scores.extend(scores)
            max_s = max(scores)
            min_s = min(scores)
            if scores[0] == max_s:
                sp_first += 1
            if scores[0] == min_s:
                sp_last += 1

            bid_sum_diffs.append(sum(res["bids"]) - 13)
            for p in range(4):
                b = res["bids"][p]
                w = res["tricks_won"][p]
                bid_hist[b] += 1
                mae_sum += abs(w - b)
                if w == b:
                    exact_hits += 1
                elif w > b:
                    underbids += 1
                else:
                    overbids += 1

            if with_trump_auction:
                wnr = res["winner"]
                wt = res["winning_tricks"]
                ts = res["trump_suit"]
                win_tricks_hist[str(wt)] += 1
                win_suit_hist[TRUMP_NAMES[ts]] += 1
                if res["tricks_won"][wnr] >= wt:
                    winner_made_contract += 1
                for p in range(4):
                    if p == wnr:
                        winner_scores.append(scores[p])
                    else:
                        non_winner_scores.append(scores[p])

            if idx % log_every == 0 or idx == num_games:
                print(
                    f"  [Self-Play] {idx}/{num_games} ({100.0 * idx / num_games:.0f}%) | {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    # 2. Model (seats 0, 2) vs Random (seats 1, 3) & vs Heuristic (seats 1, 3)
    matchups = {}
    for phase_idx, opp in enumerate(("random", "heuristic"), start=2):
        print(f"[{phase_idx}/3] Running Model vs {opp.capitalize()} ({num_games} games)...", flush=True)
        m_scores = []
        o_scores = []
        m_first = 0
        m_last = 0
        for idx, (round_idx, dealer, hands) in enumerate(deals, start=1):
            res = simulate_round(
                round_idx, dealer, hands, ("model", opp, "model", opp),
                scoring_mode, with_trump_auction, trump_bid_net, bid_net, play_net,
                device, rng,
            )
            scores = res["scores"]
            m_scores.extend([scores[0], scores[2]])
            o_scores.extend([scores[1], scores[3]])
            max_s = max(scores)
            min_s = min(scores)
            if scores[0] == max_s or scores[2] == max_s:
                m_first += 1
            if scores[0] == min_s and scores[2] == min_s:
                m_last += 1
            if idx % log_every == 0 or idx == num_games:
                print(
                    f"  [vs {opp.capitalize()}] {idx}/{num_games} ({100.0 * idx / num_games:.0f}%) | {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
        matchups[f"vs_{opp}"] = {
            "model": summarize_matchup(m_scores, m_first, m_last, num_games),
            "opponent_mean_score": float(np.mean(o_scores)),
        }

    total_bids = num_games * 4
    report = {
        "config": {
            "scoring_mode": scoring_mode,
            "with_trump_auction": with_trump_auction,
            "num_games": num_games,
            "seed": seed,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "overall_performance": {
            "self_play": summarize_matchup(sp_scores, sp_first, sp_last, num_games),
            **matchups,
        },
        "bidding_metrics": {
            "exact_hit_rate": exact_hits / total_bids,
            "underbid_rate": underbids / total_bids,
            "overbid_rate": overbids / total_bids,
            "mae_tricks": mae_sum / total_bids,
            "bid_sum_minus_13_mean": float(np.mean(bid_sum_diffs)),
            "bid_sum_minus_13_std": float(np.std(bid_sum_diffs)),
            "bid_distribution": {str(i): bid_hist[i] for i in range(14)},
        },
        "play_metrics": {
            "mean_action_entropy": play_stats["entropy_sum"] / max(1, play_stats["steps"]),
            "mean_max_softmax_prob": play_stats["max_prob_sum"] / max(1, play_stats["steps"]),
        },
    }

    if with_trump_auction:
        turns = max(1, trump_stats["turns"])
        report["trump_auction_metrics"] = {
            "pass_rate": trump_stats["passes"] / turns,
            "bid_rate": trump_stats["bids"] / turns,
            "illegal_raw_top_rate": trump_stats["illegal_raw_top"] / turns,
            "winner_contract_made_rate": winner_made_contract / num_games,
            "winner_mean_score": float(np.mean(winner_scores)),
            "non_winner_mean_score": float(np.mean(non_winner_scores)),
            "winning_tricks_distribution": win_tricks_hist,
            "winning_suit_distribution": win_suit_hist,
        }

    os.makedirs("models/logs", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    auction_tag = "with_trump_auction" if with_trump_auction else "no_trump_auction"
    stem = f"eval_{scoring_mode}_{auction_tag}_{ts}"
    json_path = os.path.join("models", "logs", f"{stem}.json")
    txt_path = os.path.join("models", "logs", f"{stem}.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"=== Holistic Evaluation: {scoring_mode} | {auction_tag} ({num_games} games, seed={seed}) ===",
        f"Self-Play: mean={report['overall_performance']['self_play']['mean_score']:+.3f}, "
        f"std={report['overall_performance']['self_play']['std_score']:.3f}, "
        f"median={report['overall_performance']['self_play']['median_score']:+.2f}",
        f"vs Random: model={report['overall_performance']['vs_random']['model']['mean_score']:+.3f} "
        f"vs opp={report['overall_performance']['vs_random']['opponent_mean_score']:+.3f} "
        f"(1st={report['overall_performance']['vs_random']['model']['first_place_rate']*100:.1f}%)",
        f"vs Heuristic: model={report['overall_performance']['vs_heuristic']['model']['mean_score']:+.3f} "
        f"vs opp={report['overall_performance']['vs_heuristic']['opponent_mean_score']:+.3f} "
        f"(1st={report['overall_performance']['vs_heuristic']['model']['first_place_rate']*100:.1f}%)",
        f"Bidding: hit={report['bidding_metrics']['exact_hit_rate']*100:.1f}%, "
        f"under={report['bidding_metrics']['underbid_rate']*100:.1f}%, "
        f"over={report['bidding_metrics']['overbid_rate']*100:.1f}%, "
        f"MAE={report['bidding_metrics']['mae_tricks']:.3f}, "
        f"sum-13={report['bidding_metrics']['bid_sum_minus_13_mean']:+.2f}",
        f"Play: entropy={report['play_metrics']['mean_action_entropy']:.3f}, "
        f"max_prob={report['play_metrics']['mean_max_softmax_prob']:.3f}",
    ]
    if with_trump_auction:
        ta = report["trump_auction_metrics"]
        lines.append(
            f"Trump Auction: pass={ta['pass_rate']*100:.1f}%, bid={ta['bid_rate']*100:.1f}%, "
            f"winner_made={ta['winner_contract_made_rate']*100:.1f}%, "
            f"winner_score={ta['winner_mean_score']:+.3f} vs non_winner={ta['non_winner_mean_score']:+.3f}, "
            f"illegal_raw_top={ta['illegal_raw_top_rate']*100:.1f}%"
        )
        lines.append(f"Winning Suits: {ta['winning_suit_distribution']}")

    summary_text = "\n".join(lines)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")

    print(summary_text)
    print(f"\nSaved logs:\n  {json_path}\n  {txt_path}")


if __name__ == "__main__":
    main()
