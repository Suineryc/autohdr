import torch
import torch.nn.functional as F


def msssim_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    try:
        from pytorch_msssim import ms_ssim

        return 1 - ms_ssim(x, y, data_range=1.0)
    except Exception:
        try:
            import kornia

            return 1 - kornia.metrics.ssim(x, y, 11)
        except Exception as e:
            raise ImportError("MS-SSIM requires pytorch-msssim or kornia") from e


def gradient_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    def grad(img):
        dy = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :])
        dx = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1])
        return dx, dy

    gx, gy = grad(x)
    gy_hat, gy_hat2 = grad(y)
    return (torch.abs(gx - gy_hat).mean() + torch.abs(gy - gy_hat2).mean()) * 0.5



