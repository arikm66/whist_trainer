import os
from typing import List, Optional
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
PLAY_MODEL_PATH = "models/play_policy_best.pt"
BID_MODEL_PATH = "models/bid_policy_best.pt"

play_net: Optional[ActorCriticNet] = None
bid_net: Optional[BiddingNet] = None


@app.on_event("startup")
def load_models():
    global play_net, bid_net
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

    if os.path.exists(BID_MODEL_PATH):
        bid_net = BiddingNet(obs_dim=66).to(DEVICE)
        bid_net.load_state_dict(torch.load(BID_MODEL_PATH, map_location=DEVICE, weights_only=True))
        bid_net.eval()
        print(f"Loaded Bidding Policy from {BID_MODEL_PATH} on {DEVICE}")
    else:
        print(f"WARNING: {BID_MODEL_PATH} not found!")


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


@app.post("/api/advise-bid")
def advise_bid(req: BidRequest):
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

    env.played_cards = np.zeros(52, dtype=np.float32)
    for c in req.played_cards:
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


os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")