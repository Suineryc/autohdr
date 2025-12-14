import torch
import torch.nn.functional as F


def tv_3d(lut: torch.Tensor) -> torch.Tensor:
    dx = torch.abs(lut[:, :, 1:, :, :] - lut[:, :, :-1, :, :]).mean()
    dy = torch.abs(lut[:, :, :, 1:, :] - lut[:, :, :, :-1, :]).mean()
    dz = torch.abs(lut[:, :, :, :, 1:] - lut[:, :, :, :, :-1]).mean()
    return dx + dy + dz


def monotonic_diag(lut: torch.Tensor) -> torch.Tensor:
    L = lut.size(-1)
    idx = torch.arange(L, device=lut.device)
    diag = lut[:, :, idx, idx, idx]  # (B,3,L)
    diff = torch.relu(diag[:, :, 1:] - diag[:, :, :-1])
    return diff.mean()


def identity_anchor(lut: torch.Tensor) -> torch.Tensor:
    size = lut.shape[-1]
    target = torch.linspace(0, 1, size, device=lut.device)
    loss = 0.0
    for c in range(3):
        diag = lut[:, c, torch.arange(size), torch.arange(size), torch.arange(size)]
        loss = loss + F.mse_loss(diag, target)
    return loss / 3


def grid_tv(grid: torch.Tensor) -> torch.Tensor:
    dx = torch.abs(grid[:, :, 1:, :, :] - grid[:, :, :-1, :, :]).mean()
    dy = torch.abs(grid[:, :, :, 1:, :] - grid[:, :, :, :-1, :]).mean()
    dz = torch.abs(grid[:, :, :, :, 1:] - grid[:, :, :, :, :-1]).mean()
    return dx + dy + dz


def grid_identity(grid: torch.Tensor) -> torch.Tensor:
    loss = 0.0
    loss += F.mse_loss(grid[:, 0], torch.ones_like(grid[:, 0]))
    loss += F.mse_loss(grid[:, 4], torch.ones_like(grid[:, 4]))
    loss += F.mse_loss(grid[:, 8], torch.ones_like(grid[:, 8]))
    loss += F.mse_loss(grid[:, 9:], torch.zeros_like(grid[:, 9:]))
    return loss / 4


def mask_sparsity(blend: torch.Tensor) -> torch.Tensor:
    return blend.mean()


def delta_restraint(blend: torch.Tensor, local: torch.Tensor, global_out: torch.Tensor) -> torch.Tensor:
    return (blend * torch.abs(local - global_out)).mean()

