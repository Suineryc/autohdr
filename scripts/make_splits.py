import argparse
from pathlib import Path

from autohdr.config import load_config
from autohdr.data.splits import make_splits, write_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gx10.yaml")
    parser.add_argument("--res", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    cfg = load_config(args.config)
    manifest_path = Path(cfg["paths"]["processed_root"]) / f"{args.res}" / "manifest.json"
    train, val, test = make_splits(str(manifest_path), seed=args.seed)
    write_split(train, cfg["data"]["train_split"])
    write_split(val, cfg["data"]["val_split"])
    write_split(test, cfg["data"]["test_split"])
    print(f"train {len(train)} val {len(val)} test {len(test)}")


if __name__ == "__main__":
    main()



