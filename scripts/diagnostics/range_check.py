import argparse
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


def stats(paths):
    arrs = [load_rgb(p) for p in paths]
    stacked = np.concatenate([a.reshape(-1, 3) for a in arrs], axis=0)
    print(f"count={len(paths)}, min={stacked.min():.4f}, max={stacked.max():.4f}, mean={stacked.mean():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default="data/processed/1024/inputs")
    ap.add_argument("--target_dir", default="data/processed/1024/targets")
    ap.add_argument("--samples", type=int, default=10)
    args = ap.parse_args()
    inp_dir = Path(args.input_dir)
    tgt_dir = Path(args.target_dir)
    files = sorted(inp_dir.glob("*.png"))
    random.seed(0)
    picks = random.sample(files, k=min(args.samples, len(files)))
    tgt_paths = [tgt_dir / p.name for p in picks]
    print("Inputs:")
    stats(picks)
    print("Targets:")
    stats(tgt_paths)


if __name__ == "__main__":
    main()



