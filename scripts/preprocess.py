import argparse
import json
from pathlib import Path

from autohdr.config import load_config
from autohdr.data.pairs import find_pairs
from autohdr.data.preprocess import preprocess_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gx10.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    raw_root = cfg["paths"]["raw_dataset"]
    print(f"finding pairs in {raw_root}")
    pairs = find_pairs(raw_root)
    manifests = preprocess_pairs(pairs, cfg["data"]["resolutions"], cfg["paths"]["processed_root"])
    for res, rows in manifests.items():
        print(f"wrote {len(rows)} samples for {res}")


if __name__ == "__main__":
    main()



