import torch

from autohdr.models.bilateral import apply_grid, slice_grid


def test_bilateral_slice_apply():
    torch.manual_seed(0)
    B, H, W = 1, 32, 32
    grid = torch.zeros(B, 12, 4, 8, 8)
    grid[:, 0] = 1  # identity A
    grid[:, 4] = 1
    grid[:, 8] = 1
    x_norm = torch.zeros(B, 1, H, W)
    y_norm = torch.zeros(B, 1, H, W)
    z_norm = torch.zeros(B, 1, H, W)
    coeffs = slice_grid(grid, x_norm, y_norm, z_norm)
    assert torch.isfinite(coeffs).all()
    x = torch.rand(B, 3, H, W)
    out = apply_grid(coeffs, x)
    assert out.shape == x.shape



