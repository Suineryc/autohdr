import argparse
import json
import time

import torch

from autohdr.config import load_config
from autohdr.models.hybridgrid import HybridGrid
from autohdr.utils.seed import seed_all
from autohdr.utils.torch_utils import get_device


def bench_size(model, device, size: int):
    x = torch.rand(1, 3, size, size, device=device)
    thumb = torch.rand(1, 3, 256, 256, device=device)
    meta = {"full_hw": torch.tensor([[size, size]], device=device), "xy0": torch.tensor([[0, 0]], device=device)}
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    t0 = time.time()
    with torch.no_grad():
        for _ in range(10):
            _ = model(x, thumb, meta)
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    t = (time.time() - t0) / 10
    mem = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0
    return t, mem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gx10.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_all(cfg.get("seed", 1337))
    device = get_device(cfg.get("device", "cuda"))
    model = HybridGrid(cfg).to(device)
    sizes = [1024, 2048, 4096]
    results = {}
    for s in sizes:
        t, mem = bench_size(model, device, s)
        results[s] = {"sec": t, "mb": mem}
        print(f"{s}: {t:.3f}s, {mem:.1f} MB")
    with open("benchmark.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()



