import json
import os
import numpy as np
import torch
import torch.nn as nn

from src.train_bid import BiddingNet
from src.train_play import ActorCriticNet, load_play_checkpoint
from src.train_trump_bid import TrumpBiddingNet, TRUMP_BID_OBS_DIM


class BidLogitsWrapper(nn.Module):
    def __init__(self, model: BiddingNet):
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model.bid_logits(self.model.net(obs))


class TrumpBidLogitsWrapper(nn.Module):
    def __init__(self, model: TrumpBiddingNet):
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model.bid_logits(self.model.net(obs))


class PlayLogitsWrapper(nn.Module):
    def __init__(self, model: ActorCriticNet):
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model.policy_head(self.model._encode(obs))


def main(scoring_mode: str = "linear"):
    os.makedirs("export", exist_ok=True)
    device = torch.device("cpu")

    # 1. Load & export bid_policy_<scoring_mode>_best.pt
    bid_net = BiddingNet(obs_dim=66).to(device)
    bid_net.load_state_dict(
        torch.load(f"models/bid_policy_{scoring_mode}_best.pt", map_location=device, weights_only=True)
    )
    bid_net.eval()
    bid_wrapper = BidLogitsWrapper(bid_net).eval()

    dummy_bid_obs = torch.zeros((1, 66), dtype=torch.float32, device=device)
    torch.onnx.export(
        bid_wrapper,
        dummy_bid_obs,
        f"export/bid_policy_{scoring_mode}.onnx",
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["logits"],
        dynamo=False,
    )

    # 2. Load & export play_policy_<scoring_mode>_best.pt
    play_net = ActorCriticNet(obs_dim=363).to(device)
    load_play_checkpoint(
        play_net,
        torch.load(f"models/play_policy_{scoring_mode}_best.pt", map_location=device, weights_only=True),
    )
    play_net.eval()
    play_wrapper = PlayLogitsWrapper(play_net).eval()

    dummy_play_obs = torch.zeros((1, 363), dtype=torch.float32, device=device)
    torch.onnx.export(
        play_wrapper,
        dummy_play_obs,
        f"export/play_policy_{scoring_mode}.onnx",
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["logits"],
        dynamo=False,
    )

    # 3. Load & export trump_bid_policy_<scoring_mode>_best.pt
    trump_bid_net = TrumpBiddingNet(obs_dim=TRUMP_BID_OBS_DIM).to(device)
    trump_bid_net.load_state_dict(
        torch.load(
            f"models/trump_bid_policy_{scoring_mode}_best.pt",
            map_location=device,
            weights_only=True,
        )
    )
    trump_bid_net.eval()
    trump_bid_wrapper = TrumpBidLogitsWrapper(trump_bid_net).eval()

    dummy_trump_bid_obs = torch.zeros((1, TRUMP_BID_OBS_DIM), dtype=torch.float32, device=device)
    torch.onnx.export(
        trump_bid_wrapper,
        dummy_trump_bid_obs,
        f"export/trump_bid_policy_{scoring_mode}.onnx",
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["logits"],
        dynamo=False,
    )

    # 4. Generate test_vectors_<scoring_mode>.json
    rng = np.random.default_rng(42)

    bid_vectors = []
    play_vectors = []
    trump_bid_vectors = []
    with torch.no_grad():
        for _ in range(3):
            obs_np = rng.normal(0.0, 1.0, size=(1, 66)).astype(np.float32)
            logits = bid_wrapper(torch.from_numpy(obs_np)).numpy()
            bid_vectors.append({
                "obs": obs_np[0].tolist(),
                "logits": logits[0].tolist(),
            })

        for _ in range(3):
            obs_np = rng.normal(0.0, 1.0, size=(1, 363)).astype(np.float32)
            logits = play_wrapper(torch.from_numpy(obs_np)).numpy()
            play_vectors.append({
                "obs": obs_np[0].tolist(),
                "logits": logits[0].tolist(),
            })

        for _ in range(3):
            obs_np = rng.normal(0.0, 1.0, size=(1, TRUMP_BID_OBS_DIM)).astype(np.float32)
            logits = trump_bid_wrapper(torch.from_numpy(obs_np)).numpy()
            trump_bid_vectors.append({
                "obs": obs_np[0].tolist(),
                "logits": logits[0].tolist(),
            })

    with open(f"export/test_vectors_{scoring_mode}.json", "w", encoding="utf-8") as f:
        json.dump(
            {"bid": bid_vectors, "play": play_vectors, "trump_bid": trump_bid_vectors},
            f,
            indent=2,
        )

    for path in [
        f"export/bid_policy_{scoring_mode}.onnx",
        f"export/play_policy_{scoring_mode}.onnx",
        f"export/trump_bid_policy_{scoring_mode}.onnx",
        f"export/test_vectors_{scoring_mode}.json",
    ]:
        size_bytes = os.path.getsize(path)
        print(f"{path}: {size_bytes:,} bytes ({size_bytes / 1024:.2f} KB)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring-mode", choices=["linear", "quadratic"], default="linear")
    args = parser.parse_args()
    main(scoring_mode=args.scoring_mode)
