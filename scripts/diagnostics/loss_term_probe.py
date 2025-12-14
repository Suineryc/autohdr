import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from autohdr.config import load_config
from autohdr.data.pairs import PairedDataset
from autohdr.losses import CombinedLoss
from autohdr.models.hybridgrid import HybridGrid
from autohdr.utils.torch_utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gx10.yaml")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--batches", type=int, default=10)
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
    loss_fn = CombinedLoss(cfg["loss"])
    totals = {}
    batches = 0
    for batch in loader:
        batches += 1
        x = batch["input"].to(device)
        y = batch["target"].to(device)
        thumb = batch["thumb"].to(device)
        meta = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["meta"].items()}
        with torch.no_grad():
            pred, aux = model(x, thumb, meta)
            losses = loss_fn(pred, y, aux)
        for k, v in losses.items():
            totals.setdefault(k, 0.0)
            totals[k] += float(v.item())
        if batches >= args.batches:
            break
    print(f"Accumulated over {batches} batches:")
    for k, v in sorted(totals.items()):
        print(f"{k}: {v / batches:.6f}")


if __name__ == "__main__":
    main()



