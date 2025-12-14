import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    psnr = peak_signal_noise_ratio(target, pred, data_range=1.0)
    ssim = structural_similarity(target, pred, channel_axis=2, data_range=1.0)
    mad = float(np.abs(pred - target).mean())
    return {"psnr": psnr, "ssim": ssim, "mad": mad}



