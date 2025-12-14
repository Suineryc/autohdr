import argparse
import torch

from autohdr.config import load_config
from autohdr.infer.engine import infer_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gx10.yaml")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--debug_dump_dir", default=None)
    parser.add_argument("--debug_one_index", type=int, default=-1)
    args = parser.parse_args()
    cfg = load_config(args.config)
    # compatibility: allow state_dict-only or full checkpoint
    ckpt = torch.load(args.ckpt, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        print("Loaded checkpoint format: full (with model key)")
    else:
        print("Loaded checkpoint format: state_dict-only; wrapping for loader")
        ckpt = {"model": ckpt}
    infer_dataset(
        cfg,
        args.ckpt,
        args.manifest,
        args.out,
        loaded_state=ckpt,
        debug_dump_dir=args.debug_dump_dir,
        debug_one_index=args.debug_one_index,
    )


if __name__ == "__main__":
    main()

