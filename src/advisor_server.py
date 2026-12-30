import os
from typing import List, Literal, Optional
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.whist_env import ContractWhistPlayEnv, SUIT_NAMES, RANK_NAMES, card_to_str
from src.train_play import ActorCriticNet, load_play_checkpoint
from src.train_bid import BiddingNet, build_bid_obs_and_mask

app = FastAPI(title="Contract Whist Live Move Advisor")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PLAY_MODEL_PATH = "models/play_policy_linear_best.pt"
BID_MODEL_PATH = "models/bid_policy_linear_best.pt"
SEAT_LABELS = ["You (0)", "Left (1)", "Across (2)", "Right (3)"]

play_net: Optional[ActorCriticNet] = None
bid_net: Optional[BiddingNet] = None


@app.on_event("startup")
def load_models():
    global play_net, bid_net
    if play_net is None:
        if os.path.exists(PLAY_MODEL_PATH):
            play_net = ActorCriticNet(obs_dim=ContractWhistPlayEnv().obs_dim).to(DEVICE)
            load_play_checkpoint(
                play_net,
                torch.load(PLAY_MODEL_PATH, map_location=DEVICE, weights_only=True),
            )
            play_net.eval()
            print(f"Loaded Play Policy from {PLAY_MODEL_PATH} on {DEVICE}")
        else:
            print(f"WARNING: {PLAY_MODEL_PATH} not found!")

    if bid_net is None:
        if os.path.exists(BID_MODEL_PATH):
            bid_net = BiddingNet(obs_dim=66).to(DEVICE)
            bid_net.load_state_dict(torch.load(BID_MODEL_PATH, map_location=DEVICE, weights_only=True))
            bid_net.eval()
            print(f"Loaded Bidding Policy from {BID_MODEL_PATH} on {DEVICE}")
        else:
            print(f"WARNING: {BID_MODEL_PATH} not found!")


def ensure_models_loaded():
    if play_net is None or bid_net is None:
        load_models()


class BidRequest(BaseModel):
    hand: List[int] = Field(..., description="13 card IDs (0..51)")
    trump_suit: int = Field(..., ge=0, le=4, description="0:C, 1:D, 2:H, 3:S, 4:NT")
    bid_pos: int = Field(..., ge=0, le=3, description="0:1st, 1:2nd, 2:3rd, 3:4th/Dealer")
    prior_bids: List[int] = Field(default_factory=list, description="Bids announced before your turn")


class TrickCard(BaseModel):
    seat: int = Field(..., ge=0, le=3)
    card: int = Field(..., ge=0, le=51)


class PlayRequest(BaseModel):
    my_seat: int = Field(..., ge=0, le=3)
    trump_suit: int = Field(..., ge=0, le=4)
    bids: List[int] = Field(..., min_length=4, max_length=4)
    tricks_won: List[int] = Field(..., min_length=4, max_length=4)
    hand: List[int] = Field(..., description="Remaining card IDs in my hand")
    played_cards: List[int] = Field(default_factory=list, description="Card IDs completed in prior tricks")
    current_trick: List[TrickCard] = Field(default_factory=list, description="Cards on table in current trick")
    trick_history: List[List[TrickCard]] = Field(
        default_factory=list,
        description="Optional completed tricks in play order, for reconstructing known suit voids",
    )


class LastCompletedTrick(BaseModel):
    cards: List[TrickCard] = Field(..., min_length=4, max_length=4)
    winner: int = Field(..., ge=0, le=3)


class SimState(BaseModel):
    trump_suit: int = Field(..., ge=0, le=4)
    bid_pos: int = Field(..., ge=0, le=3, description="User Seat 0 auction position (0=1st, 3=Dealer)")
    hands: List[List[int]] = Field(..., min_length=4, max_length=4)
    bids: List[Optional[int]] = Field(..., min_length=4, max_length=4)
    tricks_won: List[int] = Field(..., min_length=4, max_length=4)
    played_cards: List[int] = Field(default_factory=list)
    trick_history: List[List[TrickCard]] = Field(default_factory=list)
    current_trick: List[TrickCard] = Field(default_factory=list)
    last_completed_trick: Optional[LastCompletedTrick] = None
    phase: Literal["bidding", "play", "round_over"]
    active_seat: int = Field(..., ge=0, le=3)
    log: List[str] = Field(default_factory=list)


class SimNewRoundRequest(BaseModel):
    trump_suit: int = Field(..., ge=0, le=4)
    bid_pos: int = Field(..., ge=0, le=3)


class SimBidRequest(BaseModel):
    sim_state: SimState
    user_bid: int = Field(..., ge=0, le=13)


class SimPlayRequest(BaseModel):
    sim_state: SimState
    user_card: int = Field(..., ge=0, le=51)


@app.post("/api/advise-bid")
def advise_bid(req: BidRequest):
    ensure_models_loaded()
    if bid_net is None:
        raise HTTPException(status_code=503, detail="Bidding model not loaded.")
    if len(req.hand) != 13:
        raise HTTPException(status_code=400, detail=f"Hand must have 13 cards, got {len(req.hand)}.")
    if len(req.prior_bids) != req.bid_pos:
        raise HTTPException(status_code=400, detail="prior_bids length must match bid_pos.")

    obs_np, mask_np = build_bid_obs_and_mask(
        hand=set(req.hand),
        trump_suit=req.trump_suit,
        bid_pos=req.bid_pos,
        prior_bids=req.prior_bids,
    )

    with torch.no_grad():
        obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(DEVICE)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(DEVICE)
        logits, val = bid_net(obs_t, mask_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    candidates = []
    for b in range(14):
        if mask_np[b] == 1:
            candidates.append({"bid": b, "prob": round(float(probs[b]) * 100.0, 1)})
    candidates.sort(key=lambda x: x["prob"], reverse=True)

    forbidden = (13 - sum(req.prior_bids)) if req.bid_pos == 3 else None
    return {
        "recommended_bid": candidates[0]["bid"],
        "confidence": candidates[0]["prob"],
        "expected_value": round(float(val.item()) * 15.0, 2),
        "forbidden_bid": forbidden if (forbidden is not None and 0 <= forbidden <= 13) else None,
        "rankings": candidates[:5],
    }


def build_play_observation(req: PlayRequest):
    if not req.hand:
        raise HTTPException(status_code=400, detail="Hand is empty.")
    if len(req.current_trick) >= 4:
        raise HTTPException(status_code=400, detail="Current trick already has 4 cards.")

    env = ContractWhistPlayEnv()
    env.trump_suit = req.trump_suit
    env.bids = list(req.bids)
    env.tricks_won = list(req.tricks_won)
    env.tricks_played = sum(req.tricks_won)
    env.hands = [set() for _ in range(4)]
    env.hands[req.my_seat] = set(req.hand)

    current_trick_cards = {tc.card for tc in req.current_trick}
    env.played_cards = np.zeros(52, dtype=np.float32)
    for c in req.played_cards:
        if c not in current_trick_cards:
            env.played_cards[c] = 1.0

    env.void_matrix = np.zeros((4, 4), dtype=np.float32)
    for trick in req.trick_history:
        if len(trick) != 4:
            raise HTTPException(
                status_code=400,
                detail="Each trick_history entry must contain exactly 4 cards.",
            )
        led_suit = trick[0].card // 13
        for trick_card in trick[1:]:
            if trick_card.card // 13 != led_suit:
                env.void_matrix[trick_card.seat, led_suit] = 1.0

    env.current_trick = [(tc.seat, tc.card) for tc in req.current_trick]
    if env.current_trick:
        led_suit = env.current_trick[0][1] // 13
        for seat, card in env.current_trick[1:]:
            if card // 13 != led_suit:
                env.void_matrix[seat, led_suit] = 1.0
    env.current_player = req.my_seat

    obs_np = env._get_obs(req.my_seat)
    mask_np = env.get_action_mask(req.my_seat)
    return obs_np, mask_np


@app.post("/api/advise-play")
def advise_play(req: PlayRequest):
    ensure_models_loaded()
    if play_net is None:
        raise HTTPException(status_code=503, detail="Card-play model not loaded.")

    obs_np, mask_np = build_play_observation(req)

    with torch.no_grad():
        obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(DEVICE)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(DEVICE)
        logits, val = play_net(obs_t, mask_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    legal_cards = []
    for c in req.hand:
        if mask_np[c] == 1:
            legal_cards.append(
                {
                    "card": c,
                    "label": card_to_str(c),
                    "suit": SUIT_NAMES[c // 13],
                    "rank": RANK_NAMES[c % 13],
                    "prob": round(float(probs[c]) * 100.0, 1),
                }
            )
    legal_cards.sort(key=lambda x: x["prob"], reverse=True)

    return {
        "recommended_card": legal_cards[0]["card"],
        "recommended_label": legal_cards[0]["label"],
        "confidence": legal_cards[0]["prob"],
        "expected_rel_value": round(float(val.item()) * 15.0, 2),
        "rankings": legal_cards,
    }


def get_auction_order(user_bid_pos: int) -> List[int]:
    first_bidder = (4 - user_bid_pos) % 4
    return [(first_bidder + k) % 4 for k in range(4)]


def evaluate_trick_cards_winner(trick_cards: List[TrickCard], trump_suit: int) -> TrickCard:
    lead_suit = trick_cards[0].card // 13
    best = trick_cards[0]
    best_is_trump = (best.card // 13) == trump_suit

    for tc in trick_cards[1:]:
        c_suit = tc.card // 13
        c_is_trump = c_suit == trump_suit
        if c_is_trump and not best_is_trump:
            best = tc
            best_is_trump = True
        elif c_is_trump and best_is_trump and (tc.card % 13) > (best.card % 13):
            best = tc
        elif not best_is_trump and c_suit == lead_suit and (tc.card % 13) > (best.card % 13):
            best = tc
    return best


def run_ai_bid(sim_state: SimState, seat: int) -> int:
    ensure_models_loaded()
    if bid_net is None:
        raise HTTPException(status_code=503, detail="Bidding model not loaded.")

    auction_order = get_auction_order(sim_state.bid_pos)
    seat_bid_pos = auction_order.index(seat)
    prior_bids: List[int] = []
    for k in range(seat_bid_pos):
        prev_bid = sim_state.bids[auction_order[k]]
        if prev_bid is None:
            raise HTTPException(status_code=400, detail="Invalid auction state: missing prior bid.")
        prior_bids.append(int(prev_bid))

    obs_np, mask_np = build_bid_obs_and_mask(
        hand=set(sim_state.hands[seat]),
        trump_suit=sim_state.trump_suit,
        bid_pos=seat_bid_pos,
        prior_bids=prior_bids,
    )

    with torch.no_grad():
        obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(DEVICE)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(DEVICE)
        logits, _ = bid_net(obs_t, mask_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    legal_bids = [b for b in range(14) if mask_np[b] == 1]
    chosen_bid = max(legal_bids, key=lambda b: float(probs[b]))
    sim_state.bids[seat] = int(chosen_bid)
    sim_state.log.append(f"{SEAT_LABELS[seat]} bid {chosen_bid}")
    return int(chosen_bid)


def apply_card_play(sim_state: SimState, seat: int, card: int) -> None:
    if sim_state.phase != "play":
        raise HTTPException(status_code=400, detail=f"Cannot play card during phase '{sim_state.phase}'.")
    if sim_state.active_seat != seat:
        raise HTTPException(status_code=400, detail=f"It is Seat {sim_state.active_seat}'s turn, not Seat {seat}.")

    hand = sim_state.hands[seat]
    if card not in hand:
        raise HTTPException(status_code=400, detail=f"Card {card_to_str(card)} is not in Seat {seat}'s hand.")

    if sim_state.current_trick:
        led_suit = sim_state.current_trick[0].card // 13
        has_led_suit = any((c // 13) == led_suit for c in hand)
        if has_led_suit and (card // 13) != led_suit:
            raise HTTPException(
                status_code=400,
                detail=f"Illegal play: must follow led suit ({SUIT_NAMES[led_suit]}).",
            )

    hand.remove(card)
    sim_state.played_cards.append(card)
    sim_state.current_trick.append(TrickCard(seat=seat, card=card))
    sim_state.log.append(f"{SEAT_LABELS[seat]} played {card_to_str(card)}")

    if len(sim_state.current_trick) < 4:
        sim_state.active_seat = (seat + 1) % 4
    else:
        completed_cards = list(sim_state.current_trick)
        winning_tc = evaluate_trick_cards_winner(completed_cards, sim_state.trump_suit)
        winner = winning_tc.seat
        sim_state.tricks_won[winner] += 1
        sim_state.trick_history.append(completed_cards)
        sim_state.last_completed_trick = LastCompletedTrick(
            cards=completed_cards,
            winner=winner,
        )
        sim_state.current_trick = []
        trick_num = len(sim_state.trick_history)
        sim_state.log.append(
            f"{SEAT_LABELS[winner]} won Trick {trick_num} with {card_to_str(winning_tc.card)}"
        )

        if trick_num >= 13 or sum(sim_state.tricks_won) >= 13:
            sim_state.phase = "round_over"
            sim_state.active_seat = 0
        else:
            sim_state.active_seat = winner


def run_ai_play(sim_state: SimState, seat: int) -> int:
    ensure_models_loaded()
    if play_net is None:
        raise HTTPException(status_code=503, detail="Card-play model not loaded.")
    if any(b is None for b in sim_state.bids):
        raise HTTPException(status_code=400, detail="All 4 bids must be set before card play.")

    play_req = PlayRequest(
        my_seat=seat,
        trump_suit=sim_state.trump_suit,
        bids=[int(b) for b in sim_state.bids if b is not None],
        tricks_won=list(sim_state.tricks_won),
        hand=list(sim_state.hands[seat]),
        played_cards=list(sim_state.played_cards),
        current_trick=list(sim_state.current_trick),
        trick_history=list(sim_state.trick_history),
    )
    obs_np, mask_np = build_play_observation(play_req)

    with torch.no_grad():
        obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(DEVICE)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(DEVICE)
        logits, _ = play_net(obs_t, mask_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    legal_cards = [c for c in sim_state.hands[seat] if mask_np[c] == 1]
    if not legal_cards:
        raise HTTPException(status_code=500, detail=f"No legal cards available for Seat {seat}.")

    chosen_card = max(legal_cards, key=lambda c: float(probs[c]))
    apply_card_play(sim_state, seat, int(chosen_card))
    return int(chosen_card)


@app.post("/api/sim/new-round")
def sim_new_round(req: SimNewRoundRequest):
    ensure_models_loaded()
    if bid_net is None or play_net is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    rng = np.random.default_rng()
    deck = rng.permutation(52)
    hands = [sorted(int(c) for c in deck[p * 13 : (p + 1) * 13]) for p in range(4)]
    auction_order = get_auction_order(req.bid_pos)

    sim_state = SimState(
        trump_suit=req.trump_suit,
        bid_pos=req.bid_pos,
        hands=hands,
        bids=[None, None, None, None],
        tricks_won=[0, 0, 0, 0],
        played_cards=[],
        trick_history=[],
        current_trick=[],
        last_completed_trick=None,
        phase="bidding",
        active_seat=auction_order[0],
        log=[],
    )

    for k in range(req.bid_pos):
        seat = auction_order[k]
        run_ai_bid(sim_state, seat)

    sim_state.active_seat = 0
    return {"sim_state": sim_state}


@app.post("/api/sim/bid")
def sim_bid(req: SimBidRequest):
    ensure_models_loaded()
    if bid_net is None or play_net is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    sim_state = req.sim_state
    if sim_state.phase != "bidding" or sim_state.active_seat != 0:
        raise HTTPException(status_code=400, detail="Not waiting on User Seat 0's bid.")
    if sim_state.bids[0] is not None:
        raise HTTPException(status_code=400, detail="User Seat 0 has already bid.")

    auction_order = get_auction_order(sim_state.bid_pos)
    prior_bids: List[int] = []
    for k in range(sim_state.bid_pos):
        b = sim_state.bids[auction_order[k]]
        if b is None:
            raise HTTPException(status_code=400, detail="Missing prior AI bid in auction order.")
        prior_bids.append(int(b))

    if sim_state.bid_pos == 3 and (sum(prior_bids) + req.user_bid == 13):
        raise HTTPException(
            status_code=400,
            detail=f"Forbidden dealer bid: {req.user_bid} would make total bids equal 13.",
        )

    sim_state.bids[0] = int(req.user_bid)
    sim_state.log.append(f"{SEAT_LABELS[0]} bid {req.user_bid}")

    for k in range(sim_state.bid_pos + 1, 4):
        seat = auction_order[k]
        run_ai_bid(sim_state, seat)

    sim_state.phase = "play"
    sim_state.active_seat = auction_order[0]

    while sim_state.phase == "play" and sim_state.active_seat != 0:
        run_ai_play(sim_state, sim_state.active_seat)

    return {"sim_state": sim_state}


@app.post("/api/sim/play")
def sim_play(req: SimPlayRequest):
    ensure_models_loaded()
    if play_net is None:
        raise HTTPException(status_code=503, detail="Card-play model not loaded.")

    sim_state = req.sim_state
    if sim_state.phase != "play" or sim_state.active_seat != 0:
        raise HTTPException(status_code=400, detail="Not waiting on User Seat 0's card play.")

    apply_card_play(sim_state, 0, req.user_card)

    while sim_state.phase == "play" and sim_state.active_seat != 0:
        run_ai_play(sim_state, sim_state.active_seat)

    return {"sim_state": sim_state}


os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")