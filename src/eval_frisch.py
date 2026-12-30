import time
import numpy as np
import torch

from src.whist_env import ContractWhistPlayEnv, RANK_NAMES, SUIT_NAMES, card_to_str
from src.train_play import load_play_checkpoint
from src.train_bid import PlayActorCriticNet, BiddingNet, build_bid_obs_and_mask
from src.train_trump_bid import (
    TrumpBiddingNet,
    action_to_trump_bid,
    build_trump_bid_obs_and_mask,
    MAX_FRISCH_ROUNDS,
)
from src.frisch_heuristic import load_frisch_config, select_frisch_cards


def select_random_cards(hand: set[int], rng: np.random.Generator) -> list[int]:
    return [int(c) for c in rng.choice(list(hand), size=3, replace=False)]


def select_lowest_3_ranks(hand: set[int]) -> list[int]:
    return sorted(hand, key=lambda c: (c % 13, c // 13))[:3]


def format_hand_by_suits(hand: set[int]) -> str:
    parts = []
    for s_idx, s_sym in enumerate(["S", "H", "D", "C"]):
        suit = 3 - s_idx  # S=3, H=2, D=1, C=0
        ranks = sorted([c % 13 for c in hand if c // 13 == suit], reverse=True)
        r_str = "".join(RANK_NAMES[r] for r in ranks) if ranks else "-"
        parts.append(f"{s_sym}{r_str}")
    return " ".join(parts)


def format_shape(hand: set[int]) -> str:
    counts = [sum(1 for c in hand if c // 13 == s) for s in (3, 2, 1, 0)]
    return "-".join(str(x) for x in counts) + " (S-H-D-C)"


def evaluate_strategy(
    strategy_name: str,
    deals: list[tuple[int, int, list[set[int]]]],
    trump_bid_net: TrumpBiddingNet,
    bid_net: BiddingNet,
    play_net: PlayActorCriticNet,
    frisch_cfg: dict,
    device: torch.device,
    seed: int = 12345,
):
    rng = np.random.default_rng(seed)
    env = ContractWhistPlayEnv()
    total_hands = len(deals)
    t0 = time.perf_counter()

    total_score = 0.0
    total_seats = 0

    rank_counts = np.zeros(13, dtype=np.int64)
    shortest_suit_passes = 0
    longest_suit_passes = 0
    total_passed_cards = 0
    samples = []

    def pick_cards(h: set[int]) -> list[int]:
        if strategy_name == "random":
            return select_random_cards(h, rng)
        if strategy_name == "lowest_3_ranks":
            return select_lowest_3_ranks(h)
        if strategy_name == "frisch_rules":
            return select_frisch_cards(h, frisch_cfg)
        raise ValueError(f"Unknown strategy: {strategy_name}")

    with torch.no_grad():
        for hand_idx, (round_idx, dealer, orig_hands) in enumerate(deals):
            hands = [set(h) for h in orig_hands]

            # Forced 1-round Frisch pass on every hand
            passed_cards = [pick_cards(hands[p]) for p in range(4)]

            if strategy_name == "frisch_rules":
                for p in range(4):
                    suit_lens = [sum(1 for c in hands[p] if c // 13 == s) for s in range(4)]
                    non_empty_lens = [l for l in suit_lens if l > 0]
                    min_len = min(non_empty_lens)
                    max_len = max(non_empty_lens)
                    for c in passed_cards[p]:
                        rank_counts[c % 13] += 1
                        s_len = suit_lens[c // 13]
                        if s_len == min_len:
                            shortest_suit_passes += 1
                        if s_len == max_len:
                            longest_suit_passes += 1
                        total_passed_cards += 1

            for p in range(4):
                for c in passed_cards[p]:
                    hands[p].remove(c)
            for p in range(4):
                nxt = (p + 1) % 4
                for c in passed_cards[p]:
                    hands[nxt].add(c)

            if strategy_name == "frisch_rules" and len(samples) < 5:
                samples.append(
                    (
                        hand_idx + 1,
                        format_hand_by_suits(orig_hands[0]),
                        [card_to_str(c) for c in passed_cards[0]],
                        format_shape(hands[0]),
                    )
                )

            # Trump-selection auction starting at frisch_count = 1
            frisch_count = 1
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
                    logits, _ = trump_bid_net(obs_t, mask_t)
                    action = int(torch.argmax(logits, dim=-1).item())

                    if action == 0:
                        has_passed[p] = True
                        consecutive_passes += 1
                        if highest_action == 0 and consecutive_passes == 4:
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

                if frisch_count >= MAX_FRISCH_ROUNDS:
                    winner = (dealer + 4) % 4
                    winning_action = 1
                    break

                frisch_count += 1
                extra_passed = [pick_cards(hands[p]) for p in range(4)]
                for p in range(4):
                    for c in extra_passed[p]:
                        hands[p].remove(c)
                for p in range(4):
                    nxt = (p + 1) % 4
                    for c in extra_passed[p]:
                        hands[nxt].add(c)

            winning_tricks, trump_suit = action_to_trump_bid(winning_action)

            # Winner's optional final raise
            w_obs_np, w_mask_np = build_bid_obs_and_mask(hands[winner], trump_suit, 0, [])
            w_mask_np[:winning_tricks] = 0
            w_logits, _ = bid_net(
                torch.from_numpy(w_obs_np).unsqueeze(0).to(device),
                torch.from_numpy(w_mask_np).unsqueeze(0).to(device),
            )
            winner_final_bid = int(torch.argmax(w_logits, dim=-1).item())

            # Remaining 3 players' standard bidding
            bids = [0] * 4
            bids[winner] = winner_final_bid
            prior_bids = [winner_final_bid]
            for i, p in enumerate([(winner + 1 + k) % 4 for k in range(3)]):
                b_obs_np, b_mask_np = build_bid_obs_and_mask(hands[p], trump_suit, i + 1, prior_bids)
                b_logits, _ = bid_net(
                    torch.from_numpy(b_obs_np).unsqueeze(0).to(device),
                    torch.from_numpy(b_mask_np).unsqueeze(0).to(device),
                )
                chosen_bid = int(torch.argmax(b_logits, dim=-1).item())
                bids[p] = chosen_bid
                prior_bids.append(chosen_bid)

            # Play 13 tricks
            obs, info = env.reset(
                options={"round_idx": round_idx, "dealer": dealer, "trump_suit": trump_suit, "bids": bids}
            )
            env.hands = [set(h) for h in hands]
            obs = env._get_obs(env.current_player)
            info["action_mask"] = env.get_action_mask()

            done = False
            while not done:
                logits = play_net(
                    torch.from_numpy(obs).unsqueeze(0).to(device),
                    torch.from_numpy(info["action_mask"]).unsqueeze(0).to(device),
                )
                action = int(torch.argmax(logits, dim=-1).item())
                obs, _, done, _, info = env.step(action)

            for p in range(4):
                total_score += info["raw_scores"][p]
                total_seats += 1

            if (hand_idx + 1) % 250 == 0 or (hand_idx + 1) == total_hands:
                elapsed = time.perf_counter() - t0
                pct = 100.0 * (hand_idx + 1) / total_hands
                print(
                    f"  [{strategy_name}] {hand_idx + 1}/{total_hands} ({pct:5.1f}%) | {elapsed:.1f}s",
                    flush=True,
                )

    return {
        "avg_score": total_score / max(1, total_seats),
        "rank_counts": rank_counts,
        "shortest_pct": 100.0 * shortest_suit_passes / max(1, total_passed_cards),
        "longest_pct": 100.0 * longest_suit_passes / max(1, total_passed_cards),
        "total_passed_cards": total_passed_cards,
        "samples": samples,
    }


def evaluate_head_to_head(
    seat_strategies: tuple[str, str, str, str],
    deals: list[tuple[int, int, list[set[int]]]],
    trump_bid_net: TrumpBiddingNet,
    bid_net: BiddingNet,
    play_net: PlayActorCriticNet,
    frisch_cfg: dict,
    device: torch.device,
    seed: int = 12345,
    label: str = "head_to_head",
):
    rng = np.random.default_rng(seed)
    env = ContractWhistPlayEnv()
    t0 = time.perf_counter()

    frisch_score = 0.0
    frisch_seats = 0
    opp_score = 0.0
    opp_seats = 0
    frisch_wins = 0
    total_hands = len(deals)

    def pick_cards(strategy_name: str, h: set[int]) -> list[int]:
        if strategy_name == "random":
            return select_random_cards(h, rng)
        if strategy_name == "lowest_3_ranks":
            return select_lowest_3_ranks(h)
        if strategy_name == "frisch_rules":
            return select_frisch_cards(h, frisch_cfg)
        raise ValueError(f"Unknown strategy: {strategy_name}")

    with torch.no_grad():
        for hand_idx, (round_idx, dealer, orig_hands) in enumerate(deals):
            hands = [set(h) for h in orig_hands]

            passed_cards = [pick_cards(seat_strategies[p], hands[p]) for p in range(4)]
            for p in range(4):
                for c in passed_cards[p]:
                    hands[p].remove(c)
            for p in range(4):
                nxt = (p + 1) % 4
                for c in passed_cards[p]:
                    hands[nxt].add(c)

            frisch_count = 1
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
                    logits, _ = trump_bid_net(obs_t, mask_t)
                    action = int(torch.argmax(logits, dim=-1).item())

                    if action == 0:
                        has_passed[p] = True
                        consecutive_passes += 1
                        if highest_action == 0 and consecutive_passes == 4:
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

                if frisch_count >= MAX_FRISCH_ROUNDS:
                    winner = (dealer + 4) % 4
                    winning_action = 1
                    break

                frisch_count += 1
                extra_passed = [pick_cards(seat_strategies[p], hands[p]) for p in range(4)]
                for p in range(4):
                    for c in extra_passed[p]:
                        hands[p].remove(c)
                for p in range(4):
                    nxt = (p + 1) % 4
                    for c in extra_passed[p]:
                        hands[nxt].add(c)

            winning_tricks, trump_suit = action_to_trump_bid(winning_action)

            w_obs_np, w_mask_np = build_bid_obs_and_mask(hands[winner], trump_suit, 0, [])
            w_mask_np[:winning_tricks] = 0
            w_logits, _ = bid_net(
                torch.from_numpy(w_obs_np).unsqueeze(0).to(device),
                torch.from_numpy(w_mask_np).unsqueeze(0).to(device),
            )
            winner_final_bid = int(torch.argmax(w_logits, dim=-1).item())

            bids = [0] * 4
            bids[winner] = winner_final_bid
            prior_bids = [winner_final_bid]
            for i, p in enumerate([(winner + 1 + k) % 4 for k in range(3)]):
                b_obs_np, b_mask_np = build_bid_obs_and_mask(hands[p], trump_suit, i + 1, prior_bids)
                b_logits, _ = bid_net(
                    torch.from_numpy(b_obs_np).unsqueeze(0).to(device),
                    torch.from_numpy(b_mask_np).unsqueeze(0).to(device),
                )
                chosen_bid = int(torch.argmax(b_logits, dim=-1).item())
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
                logits = play_net(
                    torch.from_numpy(obs).unsqueeze(0).to(device),
                    torch.from_numpy(info["action_mask"]).unsqueeze(0).to(device),
                )
                action = int(torch.argmax(logits, dim=-1).item())
                obs, _, done, _, info = env.step(action)

            raw_scores = info["raw_scores"]
            hand_frisch = 0.0
            hand_opp = 0.0
            for p in range(4):
                if seat_strategies[p] == "frisch_rules":
                    frisch_score += raw_scores[p]
                    frisch_seats += 1
                    hand_frisch += raw_scores[p]
                else:
                    opp_score += raw_scores[p]
                    opp_seats += 1
                    hand_opp += raw_scores[p]
            if hand_frisch > hand_opp:
                frisch_wins += 1

            if (hand_idx + 1) % 250 == 0 or (hand_idx + 1) == total_hands:
                elapsed = time.perf_counter() - t0
                pct = 100.0 * (hand_idx + 1) / total_hands
                print(
                    f"  [{label}] {hand_idx + 1}/{total_hands} ({pct:5.1f}%) | {elapsed:.1f}s",
                    flush=True,
                )

    return {
        "frisch_score": frisch_score,
        "frisch_seats": frisch_seats,
        "opp_score": opp_score,
        "opp_seats": opp_seats,
        "frisch_wins": frisch_wins,
        "total_hands": total_hands,
    }


def main():
    num_hands = 2000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trump_bid_net = TrumpBiddingNet().to(device)
    trump_bid_net.load_state_dict(
        torch.load("models/trump_bid_policy_linear_best.pt", map_location=device, weights_only=True)
    )
    trump_bid_net.eval()

    bid_net = BiddingNet().to(device)
    bid_net.load_state_dict(
        torch.load("models/bid_policy_linear_best.pt", map_location=device, weights_only=True)
    )
    bid_net.eval()

    play_net = PlayActorCriticNet(obs_dim=363).to(device)
    load_play_checkpoint(
        play_net,
        torch.load("models/play_policy_linear_best.pt", map_location=device, weights_only=True),
    )
    play_net.eval()

    frisch_cfg = load_frisch_config()

    # Pre-generate 2,000 identical deals
    deal_rng = np.random.default_rng(42)
    deals = []
    for h in range(num_hands):
        round_idx = int(deal_rng.integers(0, 10))
        dealer = round_idx % 4
        deck = deal_rng.permutation(52)
        hands = [set(int(c) for c in deck[p * 13 : (p + 1) * 13]) for p in range(4)]
        deals.append((round_idx, dealer, hands))

    print("Running symmetric benchmark...", flush=True)
    results = {}
    for strat in ("random", "lowest_3_ranks", "frisch_rules"):
        results[strat] = evaluate_strategy(
            strat, deals, trump_bid_net, bid_net, play_net, frisch_cfg, device
        )

    r_rand = results["random"]["avg_score"]
    r_low = results["lowest_3_ranks"]["avg_score"]
    r_frisch = results["frisch_rules"]["avg_score"]

    print("=" * 64)
    print(f"Frisch A/B Benchmark ({num_hands} identical hands, device={device})")
    print("=" * 64)
    print(f"{'Strategy':<18} | {'Avg Score/Seat':>14} | {'vs random':>10} | {'vs lowest_3':>11}")
    print("-" * 64)
    print(f"{'random':<18} | {r_rand:+14.4f} | {0.0:+10.4f} | {r_rand - r_low:+11.4f}")
    print(f"{'lowest_3_ranks':<18} | {r_low:+14.4f} | {r_low - r_rand:+10.4f} | {0.0:+11.4f}")
    print(f"{'frisch_rules':<18} | {r_frisch:+14.4f} | {r_frisch - r_rand:+10.4f} | {r_frisch - r_low:+11.4f}")
    print()

    fr = results["frisch_rules"]
    print("Passed Card Breakdown (frisch_rules):")
    print(f"  From shortest non-empty suit: {fr['shortest_pct']:.1f}%")
    print(f"  From longest suit:            {fr['longest_pct']:.1f}%")
    print("  Rank distribution:")
    for r_idx, r_name in enumerate(RANK_NAMES):
        cnt = fr["rank_counts"][r_idx]
        pct = 100.0 * cnt / max(1, fr["total_passed_cards"])
        print(f"    {r_name:>2}: {cnt:5d} ({pct:5.2f}%)")
    print()

    print("5 Sample Hands (Seat 0):")
    for idx, orig_str, passed_list, new_shape in fr["samples"]:
        print(f"  Hand #{idx}: [{orig_str}] -> {passed_list} -> [{new_shape}]")
    print()

    print("Running head-to-head asymmetric benchmark...", flush=True)
    h2h_rows = []
    for opp in ("random", "lowest_3_ranks"):
        res_a = evaluate_head_to_head(
            ("frisch_rules", opp, "frisch_rules", opp),
            deals, trump_bid_net, bid_net, play_net, frisch_cfg, device,
            label=f"frisch_rules vs {opp} (seats 0,2)",
        )
        res_b = evaluate_head_to_head(
            (opp, "frisch_rules", opp, "frisch_rules"),
            deals, trump_bid_net, bid_net, play_net, frisch_cfg, device,
            label=f"frisch_rules vs {opp} (seats 1,3)",
        )
        f_avg = (res_a["frisch_score"] + res_b["frisch_score"]) / (res_a["frisch_seats"] + res_b["frisch_seats"])
        o_avg = (res_a["opp_score"] + res_b["opp_score"]) / (res_a["opp_seats"] + res_b["opp_seats"])
        win_pct = 100.0 * (res_a["frisch_wins"] + res_b["frisch_wins"]) / (res_a["total_hands"] + res_b["total_hands"])
        h2h_rows.append((opp, f_avg, o_avg, win_pct))

    print("=" * 76, flush=True)
    print(f"Head-to-Head Asymmetric Benchmark ({num_hands} hands x 2 seat-swaps)", flush=True)
    print("=" * 76, flush=True)
    print(f"{'Matchup (frisch_rules vs opp)':<30} | {'frisch/seat':>11} | {'opp/seat':>9} | {'Delta':>8} | {'Win %':>7}", flush=True)
    print("-" * 76, flush=True)
    for opp, f_avg, o_avg, win_pct in h2h_rows:
        label = f"frisch_rules vs {opp}"
        print(f"{label:<30} | {f_avg:+11.4f} | {o_avg:+9.4f} | {f_avg - o_avg:+8.4f} | {win_pct:6.2f}%", flush=True)


if __name__ == "__main__":
    main()
