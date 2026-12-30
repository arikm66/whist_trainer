# Contract Whist — 4-Player "Maximum" Variant Specification

**Reference Implementation:** Alex Quarmby's *Contract Whist* (Android) — 4-Player Maximum Mode (10-Round Match)  
**Target Environment:** `src/whist_env.py` (`ContractWhistPlayEnv`)

---

## 1. Players, Deck & Match Structure

* **Players:** 4 individual players seated clockwise (`Seat 0`, `Seat 1`, `Seat 2`, `Seat 3`). There are no partnerships.
* **Deck:** Standard 52-card deck (no jokers).
  * **Suits:** Clubs (`C`), Diamonds (`D`), Hearts (`H`), Spades (`S`).
  * **Card Rank Order (low to high):** `2 < 3 < 4 < 5 < 6 < 7 < 8 < 9 < 10 < J < Q < K < A`.
* **Match Length:** **10 rounds** per game.
* **Hand Size:** **13 cards** per player in every round (all 52 cards are dealt out each round; there is no undealt stock).
* **Dealer Rotation:** The dealer rotates clockwise by one seat after each round (`dealer = round_idx % 4`).

---

## 2. Trump Suit Cycle

Trump is determined automatically by a fixed 5-step cyclic rotation across the **10 rounds** (two full cycles):

| Round # | Round Index (`0-based`) | Trump Suit | Environment ID |
| :--- | :---: | :--- | :---: |
| Round 1 | `0` | **Spades** | `3` |
| Round 2 | `1` | **Hearts** | `2` |
| Round 3 | `2` | **Clubs** | `0` |
| Round 4 | `3` | **Diamonds** | `1` |
| Round 5 | `4` | **No-Trump (NT)** | `4` |
| Round 6 | `5` | **Spades** | `3` |
| Round 7 | `6` | **Hearts** | `2` |
| Round 8 | `7` | **Clubs** | `0` |
| Round 9 | `8` | **Diamonds** | `1` |
| Round 10 | `9` | **No-Trump (NT)** | `4` |

---

## 3. Trump-Selection Bidding Round (Pre-Bidding + Frisch)

Before the standard `0..13` trick-bidding round, a trump-selection auction determines the round's trump suit and opening contract:

1. **Auction Order:** Starts with the player immediately to the left of the dealer (`(dealer + 1) % 4`) and rotates clockwise.
2. **Valid Actions:** On each turn, a player either **passes** or places a **strictly higher bid** consisting of `(tricks, trump_suit)`:
   * **Minimum Bid:** **5** tricks (`5..13`).
   * **Trump Strength Order (lowest → highest):** **Clubs (`0`) < Diamonds (`1`) < Hearts (`2`) < Spades (`3`) < No-Trump (`4`)**.
   * A new bid is strictly higher if it has **more tricks**, or the **same number of tricks with a stronger trump suit**.
3. **Auction End:** Once **3 consecutive players pass** after a valid bid, that last bidder wins the contract, and their chosen `trump_suit` becomes the round's trump.
4. **Frisch (All 4 Pass):**
   * If all 4 players pass at the beginning of the trump-selection auction (no bid placed), **Frisch** is triggered.
   * Every player simultaneously passes **exactly 3 cards** clockwise to the next player (`(p + 1) % 4`), and the trump-selection auction restarts with the new hands.

---

## 4. Standard Bidding Rules ("Screw the Dealer")

1. **Winner's Optional Raise:** Immediately after winning the trump-selection auction, the winner gets **one final chance to raise their trick bid** (from their winning `tricks` up to `13`) while keeping the won `trump_suit` unchanged. They cannot lower their bid or change the suit. Their contract bid is then **locked** at that number.
2. **Bidding Order for Remaining Players:** The standard bidding round resumes with the player **immediately clockwise (to the left) of the trump-auction winner**, and continues clockwise for the other 2 players.
3. **Valid Bid Range:** Each of the remaining 3 players bids an integer number of tricks they expect to win in that round, from `0` to `13`.
4. **Dealer Restriction ("Screw the Dealer"):**
   * The **last of those 3 remaining bidders** is prohibited from bidding the number that would make the sum of all 4 bids equal `13`.
   * Formally:
     $$\text{bid}_{\text{last}} \neq 13 - \left(\text{bid}_{\text{winner}} + \sum_{i=1}^{2} \text{bid}_i\right)$$
   * If that forbidden value falls outside `[0, 13]` (i.e., the first three players already bid more than 13 combined), the last bidder may bid any integer in `[0, 13]`.
   * This guarantees that the total tricks bid never equals the 13 tricks available, forcing at least one player to fail their contract every round.

---

## 5. Trick-Taking Play Rules

1. **Opening Lead:** The player to the left of the dealer (`(dealer + 1) % 4`) leads the first trick with any card in their hand.
2. **Following Suit:** Players act in clockwise order. Each player **must** play a card of the led suit if they hold at least one card of that suit.
3. **Void in Led Suit:** If a player holds no cards of the led suit, they may play any card from their hand (including a trump card or a discard from another suit).
4. **Trick Resolution:**
   * **Trump Rounds (`Spades`, `Hearts`, `Clubs`, `Diamonds`):** If one or more trump cards were played to the trick, the highest-ranked trump card wins. Otherwise, the highest-ranked card of the led suit wins.
   * **No-Trump Rounds (`NT`):** The highest-ranked card of the led suit always wins. Off-suit discards never win.
5. **Next Lead:** The winner of each trick leads the first card to the next trick until all 13 tricks are played.

---

## 6. Scoring System

At the end of the 13th trick, each player's round score is calculated independently based on their bid ($B$), tricks won ($W$), and (for `quadratic` zero-bids) the table bid sum ($\text{bidSum} = \sum_{p=0}^{3} B_p$). The environment supports two scoring modes: `linear` (default) and `quadratic`.

### `linear` Scoring (Default / Original)
* **Exact Contract ($W = B$):**
  $$\text{Score} = 10 + W \quad (= 10 + B)$$
* **Missed Contract ($W \neq B$, either over or under):**
  $$\text{Score} = 0 + W$$

#### `linear` Scoring Examples

| Player Bid ($B$) | Tricks Won ($W$) | Outcome | Points Earned |
| :---: | :---: | :--- | :---: |
| `0` | `0` | Exact (`10 + 0`) | **10** |
| `0` | `1` | Missed (`0 + 1`) | **1** |
| `3` | `3` | Exact (`10 + 3`) | **13** |
| `3` | `2` | Missed (`0 + 2`) | **2** |
| `3` | `5` | Missed (`0 + 5`) | **5** |
| `6` | `6` | Exact (`10 + 6`) | **16** |

### `quadratic` Scoring
* **Zero Bid ($B = 0$):**
  * **Made ($W = 0$):** `+50` if $\text{bidSum} < 13$, or `+25` if $\text{bidSum} \ge 13$.
  * **Missed ($W > 0$):** `-50 + (W - 1) × 10` if $\text{bidSum} < 13$, or `-25 + (W - 1) × 10` if $\text{bidSum} \ge 13$.
* **Non-Zero Bid ($B > 0$):**
  * **Exact Contract ($W = B$):** `10 + W²`.
  * **Missed Contract ($W \neq B$):** `-10 × |B - W|`.

#### `quadratic` Scoring Examples

| Player Bid ($B$) | Tricks Won ($W$) | Table `bidSum` | Outcome | Points Earned |
| :---: | :---: | :---: | :--- | :---: |
| `0` | `0` | `< 13` | Zero bid made (`+50`) | **+50** |
| `0` | `0` | `>= 13` | Zero bid made (`+25`) | **+25** |
| `0` | `2` | `< 13` | Zero bid missed (`-50 + 1 × 10`) | **-40** |
| `0` | `2` | `>= 13` | Zero bid missed (`-25 + 1 × 10`) | **-15** |
| `3` | `3` | — | Exact (`10 + 3²`) | **+19** |
| `3` | `1` | — | Missed (`-10 × |3 - 1|`) | **-20** |
| `6` | `6` | — | Exact (`10 + 6²`) | **+46** |

---

## 7. RL Environment Encoding & Reward Design (`src/whist_env.py`)

`ContractWhistPlayEnv` accepts `scoring_mode` (`"linear"` | `"quadratic"`, default `"linear"`) and delegates round scoring to `compute_round_scores(bids, tricks_won, scoring_mode)`. Model checkpoints and ONNX exports follow the `*_linear_*` / `*_quadratic_*` naming convention (e.g., `play_policy_linear_best.pt`, `bid_policy_linear.onnx`, `play_policy_quadratic_best.pt`).

### Card & Action Indexing (`0..51`)
* `card_id = suit * 13 + rank`
  * `suit`: `0 = Clubs`, `1 = Diamonds`, `2 = Hearts`, `3 = Spades`
  * `rank`: `0 = 2`, `1 = 3`, ..., `8 = 10`, `9 = J`, `10 = Q`, `11 = K`, `12 = A`
* **Legal Action Mask:** Binary vector of length `52` (`1` = legal card to play, `0` = illegal). Applied at every step so invalid plays have zero probability.

### State Observation Tensor (`335` float32 features)

| Slice | Size | Feature Description |
| :--- | :---: | :--- |
| `0:52` | 52 | Current player's remaining hand (binary) |
| `52:104` | 52 | Cards already played in completed tricks (binary) |
| `104:312` | 208 | Cards in the current trick by relative seat: `[self, left (+1), across (+2), right (+3)]` (`4 × 52`) |
| `312:317` | 5 | Trump suit one-hot (`Clubs, Diamonds, Hearts, Spades, NT`) |
| `317:322` | 5 | Led suit one-hot (`Clubs, Diamonds, Hearts, Spades, Leading Now`) |
| `322:323` | 1 | Remaining tricks normalized (`(13 - tricks_played) / 13.0`) |
| `323:327` | 4 | Position in current trick one-hot (`1st, 2nd, 3rd, 4th` to act) |
| `327:329` | 2 | Self bid (`B / 13.0`) and tricks still needed (`(B - W) / 13.0`) |
| `329:332` | 3 | Opponents' bids normalized (`+1, +2, +3`) |
| `332:335` | 3 | Opponents' tricks still needed normalized (`+1, +2, +3`) |

### Training Reward Signal
At the end of trick 13, each player receives a normalized terminal reward combining their absolute round score with their edge over the table average:
$$R_p = \frac{\text{Score}_p - 0.5 \cdot \overline{\text{Score}}}{\text{reward\_scale}}$$

* **`linear`:** `reward_scale = 15.0`.
* **`quadratic`:** `reward_scale` is currently a placeholder and pending calibration in Stage 2.