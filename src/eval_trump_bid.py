import numpy as np
import torch

from src.whist_env import TRUMP_NAMES, card_to_str
from src.train_trump_bid import (
    TrumpBiddingNet,
    build_trump_bid_obs_and_mask,
    action_to_trump_bid,
)


def format_hand(hand: set[int]) -> str:
    suits = {0: [], 1: [], 2: [], 3: []}
    suit_syms = {0: "♣", 1: "♦", 2: "♥", 3: "♠"}
    for c in sorted(hand, reverse=True):
        suits[c // 13].append(card_to_str(c)[:-1])  # rank only
    parts = [f"{suit_syms[s]}{''.join(suits[s]) or '-'}" for s in (3, 2, 1, 0)]
    return "  ".join(parts)


def hand_stats(hand: set[int]) -> dict:
    # Rough strength metrics just for display
    suit_counts = [0, 0, 0, 0]
    hcp = 0  # A=4, K=3, Q=2, J=1
    for c in hand:
        suit_counts[c // 13] += 1
        rank = c % 13
        if rank >= 9:  # J=9, Q=10, K=11, A=12
            hcp += rank - 8
    return {
        "max_suit": max(suit_counts),
        "hcp": hcp,
        "counts": suit_counts,
    }


def main(num_hands: int = 2000, show_examples: int = 5):
    model = TrumpBiddingNet()
    model.load_state_dict(
        torch.load("models/trump_bid_policy_linear_best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()

    rng = np.random.default_rng(42)

    buckets = {
        "PASS": [],
        "5": [],
        "6": [],
        "7+": [],
    }
    suit_counts = {name: 0 for name in TRUMP_NAMES}

    with torch.no_grad():
        for _ in range(num_hands):
            deck = rng.permutation(52)
            hand = set(int(c) for c in deck[:13])

            # Test as opening bidder (no prior bid yet, frisch_count=0)
            obs_np, mask_np = build_trump_bid_obs_and_mask(
                hand=hand,
                player=1,
                dealer=0,
                highest_action=0,
                highest_bidder=-1,
                has_passed=False,
                consecutive_passes=0,
                frisch_count=0,
            )
            logits, _ = model(
                torch.from_numpy(obs_np).unsqueeze(0),
                torch.from_numpy(mask_np).unsqueeze(0),
            )
            action = int(torch.argmax(logits, dim=-1).item())
            stats = hand_stats(hand)

            if action == 0:
                buckets["PASS"].append((hand, "PASS", stats))
            else:
                tricks, trump = action_to_trump_bid(action)
                label = f"{tricks} {TRUMP_NAMES[trump]}"
                suit_counts[TRUMP_NAMES[trump]] += 1
                if tricks == 5:
                    buckets["5"].append((hand, label, stats))
                elif tricks == 6:
                    buckets["6"].append((hand, label, stats))
                else:
                    buckets["7+"].append((hand, label, stats))

    print(f"=== Opening Bid Distribution over {num_hands} Random Hands ===")
    for k, items in buckets.items():
        pct = 100.0 * len(items) / num_hands
        avg_hcp = np.mean([x[2]["hcp"] for x in items]) if items else 0.0
        avg_len = np.mean([x[2]["max_suit"] for x in items]) if items else 0.0
        print(f"{k:4s}: {len(items):4d} ({pct:5.1f}%) | avg HCP: {avg_hcp:4.1f} | avg longest suit: {avg_len:3.1f}")

    print("\n=== Chosen Trump Suits (non-PASS) ===")
    for name, cnt in suit_counts.items():
        print(f"{name:9s}: {cnt}")

    for k in ("PASS", "5", "6", "7+"):
        print(f"\n--- Sample {k} Hands ---")
        for hand, label, stats in buckets[k][:show_examples]:
            print(f"[{label:11s}] HCP={stats['hcp']:2d} maxLen={stats['max_suit']} | {format_hand(hand)}")


if __name__ == "__main__":
    main()