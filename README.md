# AutoHDR (GX10)

End-to-end HybridGrid pipeline for the Real Estate Photo Editing Hackathon. Runs on ASUS Ascent GX10 (Grace-Blackwell) with batch/CLI only (no ports opened).

## Setup
- `python -m venv .venv && source .venv/bin/activate`
- `pip install -r requirements.txt`
- `pip install -e .`  # first-time setup for imports
- `pip install -e .`  # first-time setup for imports

## Dataset download (public, no-sign)
```bash
python scripts/gx10_verify.py
python scripts/s3_sync_dataset.py --dest data/raw/hackathon_dec12
```

## Preprocess / analyze / splits
```bash
python scripts/preprocess.py --config configs/gx10.yaml
python scripts/analyze.py --config configs/gx10.yaml --res 1024
python scripts/make_splits.py --config configs/gx10.yaml --res 1024
```

## Train baseline (no pretrain)
```bash
python scripts/train.py --config configs/gx10.yaml --res 1024
```

## Optional pretrain on FiveK
Provide local FiveK path at `paths.fivek_root`, then:
```bash
python scripts/pretrain.py --config configs/pretrain_fivek.yaml
```

## Finetune from pretrain
```bash
python scripts/finetune.py --config configs/gx10.yaml --ckpt runs_fivek/checkpoints/epoch_20.pt --res 1024
```

## Inference (full or tiled fallback)
```bash
python scripts/infer.py --config configs/gx10.yaml --ckpt runs/gx10_baseline/best.pt --manifest data/processed/1024/manifest.json --out outputs
```

## Benchmark
```bash
python scripts/benchmark.py --config configs/gx10.yaml
```

## Judge pack and submission
```bash
python scripts/make_judge_pack.py --images_dir runs/gx10_baseline/audit --metrics runs/gx10_baseline/audit/metrics.json --out judge_pack.zip
python scripts/make_submission_zip.py --outputs outputs --out submission.zip
```

## Writeup
```bash
python scripts/writeup_report.py --config configs/gx10.yaml --benchmark benchmark.json --out runs/report.md
```

## Troubleshooting
- AccessDenied from S3: ensure bucket/prefix correct or try `aws s3 ls s3://hackathon-dec12/ --no-sign-request`.
- CUDA/BF16 issues: check `scripts/gx10_verify.py`, fall back to `precision: fp16` in config.
- OOM during inference: reduce `inference.tile_size` or use tiled outputs; overlap should remain < tile/2.
- Color issues: all IO is RGB; only cv2 writes convert to BGR internally.

## Developer quickstart
- Activate venv: `source .venv/bin/activate`
- Install editable: `pip install -e .`
- Sanity import check: `python scripts/dev_check.py`
- Run tests: `pytest -q`

## Plaintext GPU XGBoost (aarch64)
- Pip xgboost on aarch64 is CPU-only; for GPU install via micromamba/conda.
- Example: `micromamba run -n xgb-gpu python /home/asus/Plaintext/scripts/quick_train.py`

## Tensor trace debug (AutoHDR)
- Run a single-sample tensor trace (train+test):
  ```
  source .venv/bin/activate
  python scripts/diagnostics/tensor_trace_one.py --config configs/gx10_v2_highcap_3ep.yaml --ckpt runs/gx10_v2_highcap/best.pt
  ```
- Outputs: `runs/debug_tensor_trace/<train|test>/<id>/` with .pt/.json/.png for tensors and roundtrip checks.

# autohdr
# autohdr
