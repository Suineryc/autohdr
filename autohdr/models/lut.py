import torch
import torch.nn.functional as F


def identity_lut(size: int = 33) -> torch.Tensor:
    """Return identity LUT of shape (3, size, size, size) in [0,1]."""
    vals = torch.linspace(0, 1, size)
    r = vals.view(1, size, 1, 1).expand(1, size, size, size)
    g = vals.view(1, 1, size, 1).expand(1, size, size, size)
    b = vals.view(1, 1, 1, size).expand(1, size, size, size)
    lut = torch.cat([r, g, b], dim=0)
    return lut


def apply_lut(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Apply 3D LUT to image tensor x in [0,1]."""
    B, C, H, W = x.shape
    L = lut.shape[-1]
    coords = x.clamp(0, 1) * (L - 1)
    coords = coords / (L - 1) * 2 - 1  # [-1,1]
    # grid shape (B, H, W, 3) order z,y,x
    grid = torch.stack(
        [coords[:, 2, ...], coords[:, 1, ...], coords[:, 0, ...]], dim=-1
    )
    # ensure lut has batch dimension
    if lut.dim() == 4:
        lut_b = lut.unsqueeze(0).expand(B, -1, -1, -1, -1)
    elif lut.dim() == 5:
        lut_b = lut
        if lut_b.shape[0] == 1 and B > 1:
            lut_b = lut_b.expand(B, -1, -1, -1, -1)
    else:
        raise ValueError("LUT must be 4D or 5D")
    grid_5d = grid.view(B, 1, H, W, 3)
    sampled = F.grid_sample(
        lut_b,
        grid_5d,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.squeeze(2)

