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


def grad_norm(params):
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.detach().pow(2).sum().item()
    return total ** 0.5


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
    batch = next(iter(loader))

    model = HybridGrid(cfg).to(device)
    loss_fn = CombinedLoss(cfg["loss"])
    x = batch["input"].to(device)
    y = batch["target"].to(device)
    thumb = batch["thumb"].to(device)
    meta = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["meta"].items()}
    pred, aux = model(x, thumb, meta)
    losses = loss_fn(pred, y, aux)
    losses["total"].backward()

    print("Grad norms:")
    print("  encoder:", grad_norm(model.encoder.parameters()))
    print("  delta_bank:", grad_norm([model.delta_bank]))
    print("  grid_head:", grad_norm(model.grid_head.parameters()))
    print("  mask_net:", grad_norm(model.mask_net.parameters()))


if __name__ == "__main__":
    main()



