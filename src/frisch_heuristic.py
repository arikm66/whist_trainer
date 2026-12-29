import json
import os
from functools import lru_cache
from typing import Iterable

from src.whist_env import RANK_NAMES, SUIT_NAMES, card_to_str

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "frisch_rules.json",
)


@lru_cache(maxsize=4)
def load_frisch_config(path: str = DEFAULT_CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def score_card(card: int, hand: Iterable[int], config: dict | None = None) -> int:
    if config is None:
        config = load_frisch_config()

    hand_set = hand if isinstance(hand, set) else set(hand)
    suit = card // 13
    rank = card % 13

    rank_score = int(config["rank_penalty"][RANK_NAMES[rank]])

    suit_len = sum(1 for c in hand_set if c // 13 == suit)
    suit_bonus_map = config["suit_length_bonus"]
    max_len_key = max(int(k) for k in suit_bonus_map.keys())
    capped_len = min(suit_len, max_len_key)
    length_score = int(suit_bonus_map[str(capped_len)])

    seq_score = 0
    if rank >= 8:  # 10 (8), J (9), Q (10), K (11), A (12)
        has_lower_adj = rank > 8 and (suit * 13 + rank - 1) in hand_set
        has_upper_adj = rank < 12 and (suit * 13 + rank + 1) in hand_set
        if has_lower_adj or has_upper_adj:
            seq_score = int(config["keep_honor_sequence_bonus"])

    return rank_score + length_score + seq_score


def select_frisch_cards(hand: Iterable[int], config: dict | None = None) -> list[int]:
    if config is None:
        config = load_frisch_config()

    hand_set = hand if isinstance(hand, set) else set(hand)
    scored = [
        (score_card(c, hand_set, config), c % 13, c // 13, c)
        for c in hand_set
    ]
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    cards_to_pass = int(config.get("cards_to_pass", 3))
    return [item[3] for item in scored[:cards_to_pass]]


def _parse_hand(hand_str: str) -> set[int]:
    suit_map = {"♣": 0, "♦": 1, "♥": 2, "♠": 3, "C": 0, "D": 1, "H": 2, "S": 3}
    rank_map = {name: idx for idx, name in enumerate(RANK_NAMES)}
    cards = set()
    for token in hand_str.split():
        suit = suit_map[token[0]]
        ranks_part = token[1:]
        i = 0
        while i < len(ranks_part):
            if ranks_part[i : i + 2] == "10":
                r = rank_map["10"]
                i += 2
            else:
                r = rank_map[ranks_part[i]]
                i += 1
            cards.add(suit * 13 + r)
    assert len(cards) == 13, f"Expected 13 cards, got {len(cards)} from {hand_str}"
    return cards


def _parse_cards(tokens: list[str]) -> list[int]:
    suit_map = {"♣": 0, "♦": 1, "♥": 2, "♠": 3, "C": 0, "D": 1, "H": 2, "S": 3}
    rank_map = {name: idx for idx, name in enumerate(RANK_NAMES)}
    return [suit_map[t[0]] * 13 + rank_map[t[1:]] for t in tokens]


if __name__ == "__main__":
    cfg = load_frisch_config()
    test_vectors = [
        ("Hand 1", "♠Q763 ♥972 ♦8652 ♣K10", ["♥2", "♦2", "♠3"]),
        ("Hand 2", "♠8654 ♥75 ♦K8 ♣AJ1083", ["♥5", "♥7", "♦8"]),
        ("Hand 3", "♠KJ97 ♥J8 ♦5 ♣AKQ1094", ["♦5", "♥8", "♠7"]),
    ]

    all_passed = True
    for name, hand_str, expected_tokens in test_vectors:
        hand = _parse_hand(hand_str)
        expected = _parse_cards(expected_tokens)
        chosen = select_frisch_cards(hand, cfg)
        scores_str = ", ".join(
            f"{card_to_str(c)}:{score_card(c, hand, cfg)}"
            for c in sorted(hand, key=lambda x: (score_card(x, hand, cfg), x % 13, x // 13))
        )
        passed = chosen == expected
        all_passed = all_passed and passed
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
        print(f"  Scores (asc): {scores_str}")
        print(f"  Chosen:   {[card_to_str(c) for c in chosen]}")
        print(f"  Expected: {[card_to_str(c) for c in expected]}")

    if not all_passed:
        raise SystemExit(1)
