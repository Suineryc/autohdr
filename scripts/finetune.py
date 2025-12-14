import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from autohdr.config import load_config
from autohdr.data.pairs import PairedDataset
from autohdr.models.hybridgrid import HybridGrid
from autohdr.train.trainer import Trainer
from autohdr.utils.seed import seed_all
from autohdr.utils.torch_utils import get_device


def load_ids(path: str):
    p = Path(path)
    if not p.exists():
        return None
    return set([line.strip() for line in p.read_text().splitlines() if line.strip()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gx10.yaml")
    parser.add_argument("--ckpt", required=True, help="pretrained checkpoint")
    parser.add_argument("--res", type=int, default=1024)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_all(cfg.get("seed", 1337))
    manifest_path = Path(cfg["paths"]["processed_root"]) / f"{args.res}" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    train_ids = load_ids(cfg["data"]["train_split"])
    val_ids = load_ids(cfg["data"]["val_split"])
    train_ds = PairedDataset(
        manifest,
        split_ids=train_ids,
        crop_size=cfg["data"]["crop_size"],
        thumb_size=cfg["data"]["thumb_size"],
        p_top=cfg["data"].get("p_top", 0.35),
        p_bright=cfg["data"].get("p_bright", 0.35),
    )
    val_ds = PairedDataset(
        manifest,
        split_ids=val_ids,
        crop_size=cfg["data"]["crop_size"],
        thumb_size=cfg["data"]["thumb_size"],
        p_top=cfg["data"].get("p_top", 0.35),
        p_bright=cfg["data"].get("p_bright", 0.35),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 8),
        pin_memory=cfg["data"].get("pin_memory", True),
        persistent_workers=cfg["data"].get("persistent_workers", True),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.get("num_workers", 8),
        pin_memory=cfg["data"].get("pin_memory", True),
        persistent_workers=cfg["data"].get("persistent_workers", True),
    )
    device = get_device(cfg.get("device", "cuda"))
    model = HybridGrid(cfg)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["model"])
    trainer = Trainer(cfg, model, train_loader, val_loader, device)
    trainer.train()


if __name__ == "__main__":
    main()



