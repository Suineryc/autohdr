import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from autohdr.utils.io import save_image


def tensor_stats(t: torch.Tensor) -> dict:
    t_cpu = t.detach().float().cpu()
    flat = t_cpu.reshape(-1)
    q = torch.quantile(flat, torch.tensor([0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0]))
    return {
        "dtype": str(t.dtype),
        "device": str(t.device),
        "shape": list(t.shape),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "quantiles": [float(v) for v in q],
    }


def _assert_shape(t: torch.Tensor, name: str, expect_ch: Optional[Sequence[int]] = None):
    if t.dim() not in (3, 4):
        raise AssertionError(f"{name}: expected 3D or 4D tensor, got {t.shape}")
    if t.dim() == 3:
        c = t.shape[0]
    else:
        c = t.shape[1]
    if expect_ch and c not in expect_ch:
        raise AssertionError(f"{name}: expected channels in {expect_ch}, got {c}")


def _to_png_img(t: torch.Tensor, clamp01_for_png: bool = True) -> np.ndarray:
    t_cpu = t.detach().float().cpu()
    if t_cpu.dim() == 4:
        t_cpu = t_cpu.squeeze(0)
    if t_cpu.shape[0] == 1:
        t_cpu = t_cpu.repeat(3, 1, 1)
    arr = t_cpu.permute(1, 2, 0).numpy()
    if clamp01_for_png:
        arr = np.clip(arr, 0.0, 1.0)
    return arr


def save_tensor_debug(
    t: torch.Tensor,
    out_dir: Path,
    name: str,
    expect_ch: Optional[Sequence[int]] = None,
    clamp01_for_png: bool = True,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    _assert_shape(t, name, expect_ch)
    stats = tensor_stats(t)
    (out_dir / f"{name}.json").write_text(json.dumps(stats, indent=2))
    torch.save(t.detach().cpu(), out_dir / f"{name}.pt")
    png = _to_png_img(t, clamp01_for_png=clamp01_for_png)
    save_image(out_dir / f"{name}.png", png)


def save_delta_viz(delta: torch.Tensor, out_dir: Path, name: str, scale: float = 0.2):
    # delta can be negative; visualize as 0.5 + delta/(2*scale)
    viz = 0.5 + delta / (2 * scale)
    save_tensor_debug(viz, out_dir, name, expect_ch=[1, 3], clamp01_for_png=True)


def png_roundtrip_check(pt_path: Path, png_path: Path, name: str):
    t = torch.load(pt_path)
    if t.dim() == 4:
        t = t.squeeze(0)
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    from autohdr.utils.io import load_image

    img = load_image(str(png_path))
    img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()
    if img_t.shape != t.shape:
        raise AssertionError(f"{name} roundtrip shape mismatch: pt {t.shape} vs png {img_t.shape}")
    mad = (img_t - t).abs().mean().item()
    if mad > (1 / 255.0 + 1e-3):
        raise AssertionError(f"{name} roundtrip MAD too high: {mad}")
    return mad

