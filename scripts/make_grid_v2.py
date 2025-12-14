import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch

from autohdr.config import load_config
from autohdr.infer.engine import infer_single
from autohdr.models.hybridgrid import HybridGrid
from autohdr.utils.io import load_image, save_image
from autohdr.utils.torch_utils import get_device


def load_manifest(path: Path):
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    return json.loads(text)


def select_ids(manifest, ids: List[str]):
    by_id = {r["id"]: r for r in manifest}
    out = []
    for i in ids:
        if i in by_id:
            out.append(by_id[i])
    return out


def select_first(manifest, k: int = 20):
    manifest_sorted = sorted(manifest, key=lambda r: r["id"])
    return manifest_sorted[:k]


def predict_image(model, cfg, row):
    img = load_image(row["input_path"])
    thumb = torch.nn.functional.interpolate(
        torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float(),
        size=(cfg["data"]["thumb_size"], cfg["data"]["thumb_size"]),
        mode="bilinear",
        align_corners=False,
    )
    x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
    device = next(model.parameters()).device
    x = x.to(device)
    thumb = thumb.to(device)
    meta = {"full_hw": (img.shape[0], img.shape[1]), "xy0": (0, 0)}
    with torch.no_grad():
        out, _ = model(x, thumb, meta)
    out_np = out.squeeze(0).cpu().permute(1, 2, 0).numpy()
    return img, out_np


def resize_to_height(img: np.ndarray, h: int):
    import cv2

    cur_h, cur_w = img.shape[:2]
    new_w = int(cur_w * (h / cur_h))
    return cv2.resize(img, (new_w, h), interpolation=cv2.INTER_AREA)


def pad_to_width(img: np.ndarray, w: int):
    import numpy as np

    h, cur_w = img.shape[:2]
    if cur_w == w:
        return img
    if cur_w > w:
        img = img[:, :w, :]
        return img
    pad = w - cur_w
    pad_left = pad // 2
    pad_right = pad - pad_left
    return np.pad(img, ((0, 0), (pad_left, pad_right), (0, 0)), mode="constant", constant_values=0)


def normalize_size(rows_list, target_h=512, target_w=512):
    out = []
    for imgs in rows_list:
        resized = [resize_to_height(im, target_h) for im in imgs]
        padded = [pad_to_width(im, target_w) for im in resized]
        out.append(padded)
    return out


def stack_triptych(triptychs, cols=3):
    triptychs = normalize_size(triptychs, target_h=512, target_w=512)
    rows = []
    for t in triptychs:
        row = np.concatenate(t, axis=1)
        rows.append(row)
    h = rows[0].shape[0]
    w = rows[0].shape[1]
    rows_per = []
    for i in range(0, len(rows), cols):
        chunk = rows[i : i + cols]
        if len(chunk) < cols:
            pad = [np.zeros_like(rows[0]) for _ in range(cols - len(chunk))]
            chunk += pad
        rows_per.append(np.concatenate(chunk, axis=0))
    grid = np.concatenate(rows_per, axis=0)
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train_manifest", default="data/processed/1024/train_manifest.jsonl")
    ap.add_argument("--test_manifest", default="data/processed/1024/test_manifest.json")
    ap.add_argument("--audit_ids", default="runs/audit_ids.txt")
    ap.add_argument("--out_dir", default="runs/preview_v2/grids")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.get("device", "cuda"))
    model = HybridGrid(cfg)
    state = torch.load(args.ckpt, map_location=device)
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    train_manifest = load_manifest(Path(args.train_manifest))
    test_manifest = load_manifest(Path(args.test_manifest))

    # with target (train)
    audit_ids = [line.strip() for line in Path(args.audit_ids).read_text().splitlines() if line.strip()]
    train_rows = select_ids(train_manifest, audit_ids[:20])
    triptychs = []
    for row in train_rows:
        inp, pred = predict_image(model, cfg, row)
        tgt = load_image(row["target_path"])
        triptychs.append([inp, pred, tgt])
    if triptychs:
        grid = stack_triptych(triptychs, cols=3)
        save_image(Path(args.out_dir) / "grid_with_target_v2.png", grid)
        print("Saved grid_with_target_v2.png")

    # no target (test)
    test_rows = select_first(test_manifest, k=20)
    pairs = []
    for row in test_rows:
        inp, pred = predict_image(model, cfg, row)
        pairs.append([inp, pred])
    if pairs:
        grid = stack_triptych(pairs, cols=3)
        save_image(Path(args.out_dir) / "grid_no_target_v2.png", grid)
        print("Saved grid_no_target_v2.png")


if __name__ == "__main__":
    main()

