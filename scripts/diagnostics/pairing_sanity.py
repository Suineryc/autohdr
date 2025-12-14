import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np


def load_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/1024/train_manifest.jsonl")
    ap.add_argument("--samples", type=int, default=20)
    args = ap.parse_args()

    man_path = Path(args.manifest)
    rows = []
    if man_path.suffix == ".jsonl":
        rows = [json.loads(l) for l in man_path.read_text().splitlines() if l.strip()]
    else:
        rows = json.loads(man_path.read_text())
    random.seed(0)
    subset = random.sample(rows, k=min(args.samples, len(rows)))

    mad_list = []
    missing = []
    for row in subset:
        inp = Path(row["input_path"])
        tgt = Path(row["target_path"])
        if not inp.exists() or not tgt.exists():
            missing.append(row["id"])
            continue
        x = load_rgb(inp)
        y = load_rgb(tgt)
        mad = np.abs(x - y).mean()
        mad_list.append((row["id"], mad))
    print(f"Checked {len(subset)} samples; missing {len(missing)}: {missing[:5]}")
    if mad_list:
        vals = [m for _, m in mad_list]
        print(f"MAD mean={np.mean(vals):.4f}, median={np.median(vals):.4f}, min={np.min(vals):.4f}, max={np.max(vals):.4f}")
        print("Top 5 largest MAD:", sorted(mad_list, key=lambda x: -x[1])[:5])
        print("Top 5 smallest MAD:", sorted(mad_list, key=lambda x: x[1])[:5])


if __name__ == "__main__":
    main()



