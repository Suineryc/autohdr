import torch
import torch.nn.functional as F


def rgb_to_lab(x: torch.Tensor) -> torch.Tensor:
    try:
        import kornia
    except ImportError as e:
        raise ImportError("kornia is required for LAB conversion") from e
    return kornia.color.rgb_to_lab(x)


def lab_l1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(rgb_to_lab(x), rgb_to_lab(y))


def lab_l1_weighted(x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(rgb_to_lab(x) - rgb_to_lab(y))
    return (diff * weight).mean()



