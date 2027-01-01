import glob
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from src.train_bid import BiddingNet
from src.train_play import ActorCriticNet, load_play_checkpoint
from src.train_trump_bid import TrumpBiddingNet, TRUMP_BID_OBS_DIM

MODEL_VERSION = "v1.0"


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _parse_major_version(version: str) -> int:
    cleaned = version.lstrip("vV").split(".")[0]
    try:
        return int(cleaned)
    except ValueError:
        return 1


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _embed_onnx_metadata(
    onnx_path: str,
    version: str,
    scoring_mode: str,
    exported_at: str,
    git_commit: str,
    source_checkpoint: str,
) -> None:
    model = onnx.load(onnx_path)
    model.model_version = _parse_major_version(version)
    meta = {
        "version": version,
        "scoring_mode": scoring_mode,
        "exported_at": exported_at,
        "git_commit": git_commit,
        "source_checkpoint": source_checkpoint,
    }
    existing = {p.key: p for p in model.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = v
        else:
            prop = model.metadata_props.add()
            prop.key = k
            prop.value = v
    onnx.save(model, onnx_path)


def _load_latest_holistic_summary(scoring_mode: str) -> dict | None:
    pattern = os.path.join("models", "logs", f"eval_{scoring_mode}_with_trump_auction_*.json")
    matches = sorted(glob.glob(pattern))
    if not matches:
        return None
    try:
        with open(matches[-1], "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "log_file": os.path.basename(matches[-1]),
            "self_play_mean_score": data.get("overall_performance", {}).get("self_play", {}).get("mean_score"),
            "vs_heuristic_first_place_rate": data.get("overall_performance", {})
            .get("vs_heuristic", {})
            .get("model", {})
            .get("first_place_rate"),
            "exact_hit_rate": data.get("bidding_metrics", {}).get("exact_hit_rate"),
            "winner_contract_made_rate": data.get("trump_auction_metrics", {}).get("winner_contract_made_rate"),
        }
    except Exception:
        return None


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


def main(scoring_mode: str = "linear", version: str = MODEL_VERSION):
    os.makedirs("export", exist_ok=True)
    device = torch.device("cpu")
    exported_at = datetime.now(timezone.utc).isoformat()
    git_commit = _get_git_commit()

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

    model_specs = [
        (f"export/bid_policy_{scoring_mode}.onnx", f"models/bid_policy_{scoring_mode}_best.pt"),
        (f"export/play_policy_{scoring_mode}.onnx", f"models/play_policy_{scoring_mode}_best.pt"),
        (f"export/trump_bid_policy_{scoring_mode}.onnx", f"models/trump_bid_policy_{scoring_mode}_best.pt"),
    ]

    manifest_models = []
    for onnx_path, ckpt_path in model_specs:
        _embed_onnx_metadata(onnx_path, version, scoring_mode, exported_at, git_commit, ckpt_path)
        size_bytes = os.path.getsize(onnx_path)
        sha256 = _sha256_file(onnx_path)
        manifest_models.append({
            "filename": os.path.basename(onnx_path),
            "size_bytes": size_bytes,
            "sha256": sha256,
        })
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        meta = sess.get_modelmeta()
        print(
            f"{onnx_path}: {size_bytes:,} bytes ({size_bytes / 1024:.2f} KB) | "
            f"model_version={meta.version} | metadata={meta.custom_metadata_map}"
        )

    manifest = {
        "version": version,
        "scoring_mode": scoring_mode,
        "exported_at": exported_at,
        "git_commit": git_commit,
        "models": manifest_models,
    }
    holistic_summary = _load_latest_holistic_summary(scoring_mode)
    if holistic_summary is not None:
        manifest["holistic_eval"] = holistic_summary

    manifest_path = f"export/manifest_{scoring_mode}.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring-mode", choices=["linear", "quadratic"], default="linear")
    parser.add_argument("--version", type=str, default=MODEL_VERSION)
    args = parser.parse_args()
    main(scoring_mode=args.scoring_mode, version=args.version)
