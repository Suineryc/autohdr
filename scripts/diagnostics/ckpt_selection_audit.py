import argparse
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/gx10_baseline")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    ckpts = sorted(run_dir.glob("*.pt"), key=os.path.getmtime)
    if not ckpts:
        print("No checkpoints found.")
        return
    print("Checkpoints (oldest -> newest):")
    for c in ckpts:
        print(f"- {c.name} (mtime={c.stat().st_mtime})")
    best = run_dir / "best.pt"
    print(f"\nBest checkpoint exists: {best.exists()}")
    last = ckpts[-1]
    print(f"Latest checkpoint: {last.name}")
    print("Note: best.pt is selected by lowest val_loss in trainer; consider visual audit or alternate metric if identity bias suspected.")


if __name__ == "__main__":
    main()



