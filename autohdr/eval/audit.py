from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from autohdr.eval.metrics import compute_metrics
from autohdr.infer.tiling import tiled_inference
from autohdr.utils.io import load_image, save_image


def run_audit(model, cfg: Dict, ids: List[str], manifest_path: str, out_dir: str):
    import json

    manifest_rows = json.loads(Path(manifest_path).read_text())
    manifest = {row["id"]: row for row in manifest_rows}
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    device = next(model.parameters()).device
    for img_id in ids:
        row = manifest.get(img_id)
        if row is None:
            continue
        inp = load_image(row["input_path"])
        tgt = load_image(row["target_path"])
        x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
        thumb = F.interpolate(
            x, size=(cfg["data"]["thumb_size"], cfg["data"]["thumb_size"]), mode="bilinear", align_corners=False
        )
        meta = {"full_hw": (inp.shape[0], inp.shape[1]), "xy0": (0, 0)}
        with torch.no_grad():
            try:
                pred, _ = model(x, thumb, meta)
            except RuntimeError:
                pred = tiled_inference(
                    model,
                    x,
                    thumb,
                    tile_size=cfg["inference"].get("tile_size", 1024),
                    overlap=cfg["inference"].get("tile_overlap", 96),
                    full_hw=(inp.shape[0], inp.shape[1]),
                )
        pred_np = pred.squeeze(0).cpu().permute(1, 2, 0).numpy()
        metrics = compute_metrics(pred_np, tgt)
        diff = np.abs(pred_np - tgt).mean(axis=2, keepdims=True)
        side = np.concatenate([inp, pred_np, tgt, np.repeat(diff, 3, axis=2)], axis=1)
        save_image(out_root / f"{img_id}_audit.png", side)
        results.append({"id": img_id, **metrics})
    Path(out_root / "metrics.json").write_text(json.dumps(results, indent=2))

