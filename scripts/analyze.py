import argparse

from autohdr.config import load_config
from autohdr.data.analysis import analyze_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gx10.yaml")
    parser.add_argument("--res", type=int, default=1024)
    parser.add_argument("--out", default="runs/analysis_stats.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    manifest_path = f"{cfg['paths']['processed_root']}/{args.res}/manifest.json"
    stats = analyze_manifest(manifest_path, args.out)
    print(stats)


if __name__ == "__main__":
    main()



