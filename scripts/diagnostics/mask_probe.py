import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from autohdr.config import load_config
from autohdr.data.pairs import PairedDataset
from autohdr.models.hybridgrid import HybridGrid
from autohdr.utils.torch_utils import get_device


def save_mask(mask: torch.Tensor, path: Path):
    arr = mask.squeeze(0).cpu().numpy()
    arr = (arr * 255).clip(0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gx10.yaml")
    ap.add_argument("--res", type=int, default=1024)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.get("device", "cuda"))
    manifest_path = Path(cfg["paths"]["processed_root"]) / f"{args.res}" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    train_ids = set(Path(cfg["data"]["train_split"]).read_text().split())
    ds = PairedDataset(
        manifest,
        split_ids=train_ids,
        crop_size=cfg["data"]["crop_size"],
        thumb_size=cfg["data"]["thumb_size"],
        p_top=cfg["data"].get("p_top", 0.35),
        p_bright=cfg["data"].get("p_bright", 0.35),
    )
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)
    model = HybridGrid(cfg).to(device)
    batch = next(iter(loader))
    x = batch["input"].to(device)
    y = batch["target"].to(device)
    thumb = batch["thumb"].to(device)
    meta = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["meta"].items()}
    with torch.no_grad():
        pred, aux = model(x, thumb, meta)
    mask = aux["blend"]
    print(f"mask stats: mean={mask.mean().item():.4f}, min={mask.min().item():.4f}, max={mask.max().item():.4f}")
    local_delta = (aux["local_out"] - aux["global_out"]).abs().mean().item()
    print(f"mean |local-global|: {local_delta:.4f}")
    print(f"mean |pred-in|: {(pred - x).abs().mean().item():.4f}")
    save_mask(mask, Path("runs/debug/mask_sample.png"))
    print("saved mask to runs/debug/mask_sample.png")


if __name__ == "__main__":
    main()



