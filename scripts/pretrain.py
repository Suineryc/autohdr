import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from autohdr.config import load_config
from autohdr.data.external.fivek import load_fivek_pairs
from autohdr.data.preprocess import preprocess_pairs
from autohdr.data.pairs import PairedDataset
from autohdr.models.hybridgrid import HybridGrid
from autohdr.train.trainer import Trainer
from autohdr.utils.seed import seed_all
from autohdr.utils.torch_utils import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain_fivek.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_all(cfg.get("seed", 1337))
    pairs = load_fivek_pairs(cfg["paths"]["fivek_root"])
    manifests = preprocess_pairs(pairs, [cfg["data"]["resolution"]], cfg["paths"]["processed_root"])
    manifest = manifests[cfg["data"]["resolution"]]
    manifest_path = Path(cfg["paths"]["processed_root"]) / f"{cfg['data']['resolution']}" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    train_ds = PairedDataset(
        manifest,
        crop_size=cfg["data"]["crop_size"],
        thumb_size=cfg["data"]["thumb_size"],
        p_top=cfg["data"].get("p_top", 0.25),
        p_bright=cfg["data"].get("p_bright", 0.25),
    )
    loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 8),
        pin_memory=cfg["data"].get("pin_memory", True),
        persistent_workers=cfg["data"].get("persistent_workers", True),
    )
    device = get_device(cfg.get("device", "cuda"))
    model = HybridGrid(cfg)
    trainer = Trainer(cfg, model, loader, None, device)
    trainer.train()


if __name__ == "__main__":
    main()



