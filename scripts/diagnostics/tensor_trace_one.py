import argparse
import json
from pathlib import Path

from autohdr.config import load_config
from autohdr.infer.engine import infer_dataset


def run_one(mode: str, cfg_path: str, ckpt_path: str, manifest: str, out_root: Path):
    cfg = load_config(cfg_path)
    out_dir = out_root / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    infer_dataset(
        cfg,
        ckpt_path,
        manifest,
        out_dir,
        loaded_state=None,
        debug_dump_dir=str(out_dir),
        debug_one_index=0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train_manifest", default="data/processed/1024/train_manifest.jsonl")
    ap.add_argument("--test_manifest", default="data/processed/1024/test_manifest.json")
    ap.add_argument("--out_root", default="runs/debug_tensor_trace")
    args = ap.parse_args()
    out_root = Path(args.out_root)
    run_one("train", args.config, args.ckpt, args.train_manifest, out_root)
    run_one("test", args.config, args.ckpt, args.test_manifest, out_root)
    # build simple report
    lines = []
    for mode in ["train", "test"]:
        mode_dir = out_root / mode
        subdirs = sorted([p for p in mode_dir.iterdir() if p.is_dir()])
        for sd in subdirs:
            lines.append(f"# {mode} sample {sd.name}")
            for stat_file in sorted(sd.glob("*.json")):
                data = json.loads(stat_file.read_text())
                lines.append(f"## {stat_file.stem}")
                lines.append(json.dumps(data, indent=2))
            lines.append("")
    report = out_root / "REPORT.md"
    report.write_text("\n".join(lines))
    print(f"Trace dumps written under {out_root}")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()

