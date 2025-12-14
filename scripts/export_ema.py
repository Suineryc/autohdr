import argparse
import torch

from autohdr.config import load_config
from autohdr.models.hybridgrid import HybridGrid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gx10.yaml")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default="runs/ema_export.pt")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HybridGrid(cfg)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["model"])
    if "ema" in state:
        model.load_state_dict(state["ema"], strict=False)
    torch.save(model.state_dict(), args.out)
    print(f"exported EMA weights to {args.out}")


if __name__ == "__main__":
    main()



