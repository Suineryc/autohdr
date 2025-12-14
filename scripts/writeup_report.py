import argparse
import json
from pathlib import Path

from autohdr.config import load_config
from autohdr.utils.torch_utils import count_parameters
from autohdr.models.hybridgrid import HybridGrid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gx10.yaml")
    parser.add_argument("--benchmark", default="benchmark.json")
    parser.add_argument("--out", default="runs/report.md")
    args = parser.parse_args()
    cfg = load_config(args.config)
    benchmark = json.loads(Path(args.benchmark).read_text()) if Path(args.benchmark).exists() else {}
    model = HybridGrid(cfg)
    total, trainable = count_parameters(model)
    lines = []
    lines.append(f"# AutoHDR Report for {cfg.get('run_name','run')}")
    lines.append("")
    lines.append("## Technique")
    lines.append(
        "HybridGrid: context-conditioned LUT + bilateral grid + learned blend mask with pseudo masks for windows/sky; BF16 + EMA."
    )
    lines.append("## Training")
    lines.append(f"Max epochs: {cfg['optim']['max_epochs']}, batch: {cfg['data']['batch_size']}, lr: {cfg['optim']['lr']}")
    lines.append("## Model")
    lines.append(f"Parameters: {total/1e6:.2f}M (trainable {trainable/1e6:.2f}M)")
    lines.append("## Benchmark")
    lines.append(json.dumps(benchmark, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()



