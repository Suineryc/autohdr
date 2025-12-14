from contextlib import nullcontext
from typing import Any, Iterable, Optional, Tuple

import torch
import torch.nn as nn


def get_device(device_str: str = "cuda") -> torch.device:
    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def get_amp_dtype(precision: str) -> torch.dtype:
    precision = precision.lower()
    if precision == "bf16":
        return torch.bfloat16
    if precision in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def autocast_if_available(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.cuda.amp.autocast(dtype=dtype)
    return nullcontext()


def maybe_compile(model: nn.Module, enabled: bool) -> nn.Module:
    if not enabled:
        return model
    try:
        return torch.compile(model)
    except Exception:
        return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def move_to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(move_to_device(v, device) for v in batch)
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    return batch



