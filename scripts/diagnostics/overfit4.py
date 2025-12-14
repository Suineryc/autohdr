import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from autohdr.config import load_config, save_config
from autohdr.data.pairs import PairedDataset
from autohdr.losses import CombinedLoss
from autohdr.models.hybridgrid import HybridGrid
from autohdr.utils.io import save_image
from autohdr.utils.torch_utils import get_device


def select_four(manifest_path: Path):
    rows = json.loads(manifest_path.read_text())
    ids = sorted([r["id"] for r in rows])
    random.seed(0)
    chosen = random.sample(ids, k=4)
    return set(chosen)


def make_loader(cfg, ids):
    manifest_path = Path(cfg["paths"]["processed_root"]) / "1024" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    ds = PairedDataset(
        manifest,
        split_ids=ids,
        crop_size=cfg["data"]["crop_size"],
        thumb_size=cfg["data"]["thumb_size"],
        p_top=0.0,
        p_bright=0.0,
        deterministic=True,
        fixed_ids=list(ids),
    )
    return DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)


def triptych(inp, pred, tgt):
    import numpy as np

    def to_np(t):
        return t.squeeze(0).permute(1, 2, 0).cpu().numpy()

    inp_np, pred_np, tgt_np = to_np(inp), to_np(pred), to_np(tgt)
    diff = np.abs(pred_np - tgt_np)
    concat = torch.tensor(
        np.concatenate([inp_np, pred_np, tgt_np, diff], axis=1)
    )
    return concat.permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gx10_overfit4.yaml")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out_dir", default="runs/overfit4_debug")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.get("device", "cuda"))
    ids = select_four(Path(cfg["paths"]["processed_root"]) / "1024" / "manifest.json")
    loader = make_loader(cfg, ids)
    model = HybridGrid(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=0.0)
    loss_fn = CombinedLoss(cfg["loss"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for batch in loader:
            optim.zero_grad(set_to_none=True)
            x = batch["input"].to(device)
            y = batch["target"].to(device)
            thumb = batch["thumb"].to(device)
            meta = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["meta"].items()}
            pred, aux = model(x, thumb, meta)
            losses = loss_fn(pred, y, aux)
            losses["total"].backward()
            optim.step()
            total += losses["total"].item()
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch} loss {total/len(loader):.4f}")
    # final eval/save
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["input"].to(device)
            y = batch["target"].to(device)
            thumb = batch["thumb"].to(device)
            meta = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["meta"].items()}
            pred, aux = model(x, thumb, meta)
            grid = triptych(x, pred, y)
            img_path = out_dir / f"{batch['id'][0]}_triptych.png"
            save_image(img_path, grid.permute(1, 2, 0).cpu().numpy())
            l1 = F.l1_loss(pred, y).item()
            psnr = -10 * torch.log10(F.mse_loss(pred, y)).item()
            mad_in = (pred - x).abs().mean().item()
            print(f"{batch['id'][0]}: L1={l1:.4f}, PSNR={psnr:.2f}, |pred-in|={mad_in:.4f}, saved {img_path}")


if __name__ == "__main__":
    main()



