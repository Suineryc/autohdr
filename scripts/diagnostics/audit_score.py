import argparse
import json
from pathlib import Path

import numpy as np
import torch

from autohdr.config import load_config
from autohdr.infer.engine import infer_dataset
from autohdr.models.hybridgrid import HybridGrid
from autohdr.utils.io import load_image
from autohdr.utils.torch_utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gx10.yaml")
    ap.add_argument("--ckpt_dir", default="runs/gx10_baseline")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--audit_ids", default="runs/audit_ids.txt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.get("device", "cuda"))
    manifest = json.loads((Path(cfg["paths"]["processed_root"]) / f"{args.res}" / "manifest.json").read_text())
    manifest_map = {row["id"]: row for row in manifest}
    ids = [line.strip() for line in Path(args.audit_ids).read_text().splitlines() if line.strip()]

    ckpts = sorted([p for p in Path(args.ckpt_dir).glob("*.pt") if p.is_file()])
    if not ckpts:
        print("No checkpoints found")
        return

    results = []
    for ck in ckpts:
        # load model
        model = HybridGrid(cfg).to(device)
        state = torch.load(ck, map_location=device)
        state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        l1_list = []
        delta_in = []
        for img_id in ids:
            row = manifest_map.get(img_id)
            if not row or "target_path" not in row:
                continue
            inp = load_image(row["input_path"])
            tgt = load_image(row["target_path"])
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
            thumb = torch.nn.functional.interpolate(
                x, size=(cfg["data"]["thumb_size"], cfg["data"]["thumb_size"]), mode="bilinear", align_corners=False
            )
            meta = {"full_hw": (inp.shape[0], inp.shape[1]), "xy0": (0, 0)}
            with torch.no_grad():
                pred, _ = model(x, thumb, meta)
            pred_np = pred.squeeze(0).cpu().permute(1, 2, 0).numpy()
            l1 = np.abs(pred_np - tgt).mean()
            di = np.abs(pred_np - inp).mean()
            l1_list.append(l1)
            delta_in.append(di)
        if l1_list:
            results.append(
                {
                    "ckpt": ck.name,
                    "l1_mean": float(np.mean(l1_list)),
                    "delta_in_mean": float(np.mean(delta_in)),
                }
            )
        print(f"{ck.name}: l1_mean={np.mean(l1_list):.4f} delta_in_mean={np.mean(delta_in):.4f}")

    out = Path(args.ckpt_dir) / "audit_scores.json"
    out.write_text(json.dumps(results, indent=2))
    print("Saved scores to", out)


if __name__ == "__main__":
    main()



