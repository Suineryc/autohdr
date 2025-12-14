import torch
import torch.nn.functional as F


def slice_grid(
    grid: torch.Tensor, x_norm: torch.Tensor, y_norm: torch.Tensor, z_norm: torch.Tensor
) -> torch.Tensor:
    """
    grid: (B, 12, GD, GH, GW)
    x_norm, y_norm, z_norm: (B, 1, H, W) in [-1,1]
    returns coeffs: (B, 12, H, W)
    """
    B, _, GD, GH, GW = grid.shape
    sample_grid = torch.stack([x_norm, y_norm, z_norm], dim=-1)  # (B,1,H,W,3)
    coeffs = F.grid_sample(
        grid,
        sample_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return coeffs.squeeze(2)


def apply_grid(coeffs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    coeffs: (B,12,H,W) with first 9 for A (row-major), last 3 for b
    x: (B,3,H,W)
    """
    B, _, H, W = coeffs.shape
    A = coeffs[:, :9, :, :].view(B, 3, 3, H, W)
    b = coeffs[:, 9:, :, :]
    x_exp = x.unsqueeze(2)  # (B,3,1,H,W)
    out = (A * x_exp).sum(dim=1) + b
    return out



