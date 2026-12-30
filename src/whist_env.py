import numpy as np
import gymnasium as gym
from gymnasium import spaces

_FRISCH_CONFIG = None

# Card encoding: 0..51
# suit = card // 13  (0: Clubs, 1: Diamonds, 2: Hearts, 3: Spades)
# rank = card % 13   (0: 2, 1: 3, ..., 11: King, 12: Ace)
# Cyclic trump order: Spade (3), Heart (2), Club (0), Diamond (1), No-Trump (4)

SUIT_NAMES = ["C", "D", "H", "S"]
TRUMP_NAMES = ["Clubs", "Diamonds", "Hearts", "Spades", "No-Trump"]
TRUMP_CYCLE = [3, 2, 0, 1, 4]  # Spade, Heart, Club, Diamond, NT
RANK_NAMES = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]


def card_to_str(card: int) -> str:
    return f"{RANK_NAMES[card % 13]}{SUIT_NAMES[card // 13]}"


def apply_frisch_pass(hands: list[set[int]], config: dict | None = None) -> list[list[int]]:
    """
    Simultaneously select 3 cards per seat using the deterministic Frisch heuristic
    and pass them clockwise ((p + 1) % 4). Mutates `hands` in place and returns
    the passed cards per seat.
    """
    global _FRISCH_CONFIG
    from src.frisch_heuristic import load_frisch_config, select_frisch_cards

    if config is not None:
        cfg = config
    else:
        if _FRISCH_CONFIG is None:
            _FRISCH_CONFIG = load_frisch_config()
        cfg = _FRISCH_CONFIG

    passed_cards = [select_frisch_cards(hands[p], cfg) for p in range(4)]
    for p in range(4):
        for c in passed_cards[p]:
            hands[p].remove(c)
    for p in range(4):
        nxt = (p + 1) % 4
        for c in passed_cards[p]:
            hands[nxt].add(c)
    return passed_cards


VALID_SCORING_MODES = ("linear", "quadratic")


def compute_round_scores(
    bids: list[int],
    tricks_won: list[int],
    scoring_mode: str = "linear",
) -> list[float]:
    if scoring_mode not in VALID_SCORING_MODES:
        raise ValueError(f"Unknown scoring_mode '{scoring_mode}'. Expected one of {VALID_SCORING_MODES}.")

    if scoring_mode == "linear":
        return [
            (10.0 + float(tricks_won[p])) if tricks_won[p] == bids[p] else float(tricks_won[p])
            for p in range(4)
        ]

    # Quadratic scoring
    bid_sum = sum(bids)
    scores: list[float] = []
    for p in range(4):
        b = bids[p]
        w = tricks_won[p]
        if b == 0:
            base = 50.0 if bid_sum < 13 else 25.0
            if w == 0:
                scores.append(base)
            else:
                scores.append(-base + float(w - 1) * 10.0)
        else:
            if w == b:
                scores.append(10.0 + float(w * w))
            else:
                scores.append(-10.0 * float(abs(b - w)))
    return scores


class ContractWhistPlayEnv(gym.Env):
    """
    Fast 4-player Contract Whist (Alex Quarmby 'Maximum' variant: 10 rounds of 13 cards)
    card-play environment for self-play RL training.
    """

    def __init__(self, scoring_mode: str = "linear"):
        super().__init__()
        if scoring_mode not in VALID_SCORING_MODES:
            raise ValueError(f"Unknown scoring_mode '{scoring_mode}'. Expected one of {VALID_SCORING_MODES}.")
        self.scoring_mode = scoring_mode
        self.num_players = 4
        self.hand_size = 13
        self.num_rounds = 10

        # Action space: play one of the 52 cards (illegal cards masked out)
        self.action_space = spaces.Discrete(52)

        # Observation space (363 floats):
        # - My current hand (52)
        # - Cards already played in prior tricks (52)
        # - Cards in current trick by relative seat: self, left, across, right (4 * 52 = 208)
        # - Trump suit one-hot: C, D, H, S, NT (5)
        # - Lead suit one-hot: C, D, H, S, Leading Now (5)
        # - Normalized tricks remaining / 13.0 (1)
        # - Relative seat order in current trick 0..3 one-hot (4)
        # - My bid & tricks still needed (2)
        # - Opponents' bids (+1, +2, +3) normalized (3)
        # - Opponents' tricks still needed (+1, +2, +3) normalized (3)
        # - Relative seat/suit void matrix (16)
        # - Unseen remaining suit counts (4)
        # - Relative seat contract status (8)
        self.obs_dim = 52 + 52 + 208 + 5 + 5 + 1 + 4 + 2 + 3 + 3 + 16 + 4 + 8
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
        )

        self.rng = np.random.default_rng()
        self.round_idx = 0
        self.reset()

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        options = options or {}
        if "round_idx" in options:
            self.round_idx = int(options["round_idx"]) % self.num_rounds
        else:
            self.round_idx = int(self.rng.integers(0, self.num_rounds))

        self.dealer = int(options.get("dealer", self.round_idx % 4))
        self.trump_suit = int(options.get("trump_suit", TRUMP_CYCLE[self.round_idx % 5]))

        # Deal all 52 cards (13 per player)
        deck = self.rng.permutation(52)
        self.hands = [
            set(int(c) for c in deck[p * 13 : (p + 1) * 13]) for p in range(4)
        ]

        if "bids" in options:
            self.bids = list(options["bids"])
        else:
            self.bids = self._generate_initial_bids()

        self.tricks_won = [0, 0, 0, 0]
        self.played_cards = np.zeros(52, dtype=np.float32)
        self.void_matrix = np.zeros((4, 4), dtype=np.float32)

        # Left of dealer leads first trick
        self.trick_leader = (self.dealer + 1) % 4
        self.current_player = self.trick_leader
        self.current_trick = []  # list of (player_id, card_id)
        self.tricks_played = 0
        self.done = False

        return self._get_obs(self.current_player), {"action_mask": self.get_action_mask()}

    def _generate_initial_bids(self) -> list[int]:
        """
        Generates diverse, valid bids obeying 'Screw the Dealer' (sum != 13).
        """
        bids = [0] * 4
        order = [(self.dealer + 1 + i) % 4 for i in range(4)]
        for i, p in enumerate(order):
            est = 0.0
            for c in self.hands[p]:
                suit, rank = c // 13, c % 13
                if suit == self.trump_suit:
                    est += 0.45 + 0.04 * rank
                elif rank >= 10:  # Q, K, A
                    est += 0.28 * (rank - 9)
            bid = int(np.clip(round(est + self.rng.normal(0, 0.75)), 0, 13))

            # Enforce Screw the Dealer on the 4th bidder (dealer)
            if i == 3:
                forbidden = 13 - sum(bids)
                if bid == forbidden:
                    bid = bid + 1 if bid < 13 else bid - 1
            bids[p] = bid
        return bids

    def get_action_mask(self, player: int | None = None) -> np.ndarray:
        p = self.current_player if player is None else player
        mask = np.zeros(52, dtype=np.int8)
        hand = self.hands[p]
        if not hand:
            return mask

        if len(self.current_trick) == 0:
            for c in hand:
                mask[c] = 1
        else:
            lead_suit = self.current_trick[0][1] // 13
            same_suit = [c for c in hand if (c // 13) == lead_suit]
            legal = same_suit if same_suit else list(hand)
            for c in legal:
                mask[c] = 1
        return mask

    def _evaluate_trick_winner(self) -> int:
        lead_suit = self.current_trick[0][1] // 13
        best_player, best_card = self.current_trick[0]
        best_is_trump = (best_card // 13) == self.trump_suit

        for p, c in self.current_trick[1:]:
            c_suit = c // 13
            c_is_trump = c_suit == self.trump_suit

            if c_is_trump and not best_is_trump:
                best_player, best_card, best_is_trump = p, c, True
            elif c_is_trump and best_is_trump:
                if (c % 13) > (best_card % 13):
                    best_player, best_card = p, c
            elif not best_is_trump and c_suit == lead_suit:
                if (c % 13) > (best_card % 13):
                    best_player, best_card = p, c
        return best_player

    def _compute_scores(self) -> list[float]:
        return compute_round_scores(self.bids, self.tricks_won, self.scoring_mode)

    def step(self, action: int):
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")

        mask = self.get_action_mask(self.current_player)
        if mask[action] != 1:
            raise ValueError(f"Illegal action {card_to_str(action)} for player {self.current_player}")

        if self.current_trick:
            led_suit = self.current_trick[0][1] // 13
            if action // 13 != led_suit:
                self.void_matrix[self.current_player, led_suit] = 1.0

        self.hands[self.current_player].remove(action)
        self.current_trick.append((self.current_player, action))

        rewards = [0.0, 0.0, 0.0, 0.0]

        if len(self.current_trick) < 4:
            self.current_player = (self.current_player + 1) % 4
        else:
            winner = self._evaluate_trick_winner()
            self.tricks_won[winner] += 1
            for _, c in self.current_trick:
                self.played_cards[c] = 1.0

            self.tricks_played += 1
            self.current_trick = []
            self.trick_leader = winner
            self.current_player = winner

            if self.tricks_played == 13:
                self.done = True
                raw_scores = self._compute_scores()
                mean_score = sum(raw_scores) / 4.0
                # Quadratic scores span roughly -50 to +179 (typical swings ±15..±50);
                # dividing by 45.0 keeps normalized terminal rewards in a similar ~[-1.2, +1.2] range as linear/15.0.
                reward_scale = 15.0 if self.scoring_mode == "linear" else 45.0
                for p in range(4):
                    rewards[p] = (raw_scores[p] - 0.5 * mean_score) / reward_scale

        obs = self._get_obs(self.current_player)
        info = {
            "action_mask": self.get_action_mask(),
            "rewards": rewards,
            "raw_scores": self._compute_scores() if self.done else None,
        }
        return obs, rewards[self.current_player], self.done, False, info

    def _get_obs(self, player: int) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        idx = 0

        # 1. My current hand (52)
        for c in self.hands[player]:
            obs[idx + c] = 1.0
        idx += 52

        # 2. Cards already played in prior tricks (52)
        obs[idx : idx + 52] = self.played_cards
        idx += 52

        # 3. Cards in current trick by relative seat: [self, left (+1), across (+2), right (+3)] (208)
        for p, c in self.current_trick:
            rel_seat = (p - player) % 4
            obs[idx + rel_seat * 52 + c] = 1.0
        idx += 208

        # 4. Trump suit one-hot: C, D, H, S, NT (5)
        obs[idx + self.trump_suit] = 1.0
        idx += 5

        # 5. Lead suit one-hot: C, D, H, S, Leading Now (5)
        if len(self.current_trick) == 0:
            obs[idx + 4] = 1.0
        else:
            obs[idx + (self.current_trick[0][1] // 13)] = 1.0
        idx += 5

        # 6. Remaining tricks normalized (1)
        obs[idx] = (13 - self.tricks_played) / 13.0
        idx += 1

        # 7. Seat order in current trick one-hot (4)
        obs[idx + len(self.current_trick)] = 1.0
        idx += 4

        # 8. My bid and tricks still needed (2)
        my_needed = self.bids[player] - self.tricks_won[player]
        obs[idx] = self.bids[player] / 13.0
        obs[idx + 1] = np.clip(my_needed / 13.0, -1.0, 1.0)
        idx += 2

        # 9. Opponents' bids (+1, +2, +3) normalized (3)
        for offset in (1, 2, 3):
            opp = (player + offset) % 4
            obs[idx + offset - 1] = self.bids[opp] / 13.0
        idx += 3

        # 10. Opponents' tricks still needed (+1, +2, +3) normalized (3)
        for offset in (1, 2, 3):
            opp = (player + offset) % 4
            opp_needed = self.bids[opp] - self.tricks_won[opp]
            obs[idx + offset - 1] = np.clip(opp_needed / 13.0, -1.0, 1.0)
        idx += 3

        # 11. Known suit voids, relative seats [me, left, across, right] (16)
        for offset in range(4):
            seat = (player + offset) % 4
            obs[idx + offset * 4 : idx + (offset + 1) * 4] = self.void_matrix[seat]
        idx += 16

        # 12. Unseen cards remaining by suit (4), including cards on the current trick
        played_by_suit = np.count_nonzero(self.played_cards.reshape(4, 13), axis=1)
        current_trick_by_suit = np.zeros(4, dtype=np.int32)
        for _, card in self.current_trick:
            current_trick_by_suit[card // 13] += 1
        hand_by_suit = np.zeros(4, dtype=np.int32)
        for card in self.hands[player]:
            hand_by_suit[card // 13] += 1
        obs[idx : idx + 4] = (
            13 - played_by_suit - current_trick_by_suit - hand_by_suit
        ) / 13.0
        idx += 4

        # 13. Contract status and the fulfilled-contract cliff edge for each seat (8)
        for offset in range(4):
            seat = (player + offset) % 4
            tricks_won = self.tricks_won[seat]
            bid = self.bids[seat]
            obs[idx + offset * 2] = max(0, bid - tricks_won) / 13.0
            obs[idx + offset * 2 + 1] = float(tricks_won >= bid)

        return obs