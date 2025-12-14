import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_img(path):
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(path)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


def save_img(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def make_grid(samples, out_path, with_target: bool):
    rows = []
    for sample in samples:
        imgs = [sample["input"], sample["output"]]
        if with_target and "target" in sample:
            imgs.append(sample["target"])
        # resize each to same H and a fixed W=512 keeping aspect via pad
        target_h = 256
        padded = []
        for im in imgs:
            h, w = im.shape[:2]
            new_w = int(w * target_h / h)
            im_rs = cv2.resize(im, (new_w, target_h), interpolation=cv2.INTER_AREA)
            if new_w < 512:
                pad = 512 - new_w
                im_rs = cv2.copyMakeBorder(im_rs, 0, 0, 0, pad, cv2.BORDER_CONSTANT, value=0)
            elif new_w > 512:
                im_rs = cv2.resize(im_rs, (512, target_h), interpolation=cv2.INTER_AREA)
            padded.append(im_rs)
        row = np.concatenate(padded, axis=1)
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    save_img(out_path, grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="Path to manifest (json array or jsonl)")
    ap.add_argument("--outputs", required=True, help="Path to model outputs dir (pngs named <id>.png)")
    ap.add_argument("--out_dir", default="runs/preview/grids")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    outputs = Path(args.outputs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    if manifest_path.suffix == ".jsonl":
        data = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    else:
        data = json.loads(manifest_path.read_text())
    for row in data:
        out_path = outputs / f"{row['id']}.png"
        if not out_path.exists():
            continue
        sample = {"id": row["id"], "output": load_img(out_path)}
        if "input_path" in row:
            sample["input"] = load_img(row["input_path"])
        if "target_path" in row:
            sample["target"] = load_img(row["target_path"])
        rows.append(sample)
        if len(rows) >= args.limit:
            break
    if not rows:
        print("No samples found.")
        return
    with_target = any("target" in r for r in rows)
    make_grid(rows, out_dir / ("grid_with_target.png" if with_target else "grid_no_target.png"), with_target)
    print(f"wrote grid to {out_dir}")


if __name__ == "__main__":
    main()

