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
    ap.add_argument("--manifest", default="data/processed/1024/test_manifest.json")
    ap.add_argument("--outputs", default="runs/submission_outputs")
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    random.seed(0)
    rows = random.sample(manifest, k=min(args.samples, len(manifest)))
    outputs = Path(args.outputs)
    for row in rows:
        inp = load_rgb(Path(row["input_path"]))
        out = load_rgb(outputs / f"{row['id']}.png")
        mad = np.abs(out - inp).mean()
        l_in = np.mean(inp)
        l_out = np.mean(out)
        print(f"id={row['id']}: mad(out,in)={mad:.4f}, mean_in={l_in:.4f}, mean_out={l_out:.4f}")


if __name__ == "__main__":
    main()



