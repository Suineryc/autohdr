from typing import Dict, Optional

import torch
import torch.nn as nn

from autohdr.losses.color import lab_l1, lab_l1_weighted
from autohdr.losses.structural import gradient_loss, msssim_loss
from autohdr.losses.regularizers import (
    delta_restraint,
    grid_identity,
    grid_tv,
    identity_anchor,
    mask_sparsity,
    monotonic_diag,
    tv_3d,
)


class CombinedLoss(nn.Module):
    def __init__(self, weights: Dict):
        super().__init__()
        self.w = weights
        self.lpips_model: Optional[nn.Module] = None
        if weights.get("lpips", 0) > 0:
            try:
                import lpips

                self.lpips_model = lpips.LPIPS(net="vgg")
            except Exception:
                self.lpips_model = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor, aux: Dict) -> Dict[str, torch.Tensor]:
        losses: Dict[str, torch.Tensor] = {}
        window = aux["window"]
        sky = aux["sky"]
        weight = 1 + 2.0 * window + 1.5 * sky

        losses["lab_l1"] = lab_l1(pred, target)
        losses["lab_l1_weighted"] = lab_l1_weighted(pred, target, weight)
        losses["msssim"] = msssim_loss(pred, target)
        losses["grad"] = gradient_loss(pred, target)
        if self.lpips_model is not None and self.w.get("lpips", 0) > 0:
            if next(self.lpips_model.parameters()).device != pred.device:
                self.lpips_model = self.lpips_model.to(pred.device)
            losses["lpips"] = self.lpips_model(pred, target).mean()
        if self.w.get("dino", 0) > 0:
            losses["dino"] = torch.tensor(0.0, device=pred.device)

        # regularizers
        losses["lut_tv"] = tv_3d(aux["lut"])
        losses["lut_mono"] = monotonic_diag(aux["lut"])
        losses["lut_identity"] = identity_anchor(aux["lut"])
        losses["grid_tv"] = grid_tv(aux["grid"])
        losses["grid_identity"] = grid_identity(aux["grid"])
        losses["mask_sparsity"] = mask_sparsity(aux["blend"])
        losses["delta_restraint"] = delta_restraint(aux["blend"], aux["local_out"], aux["global_out"])

        weight_map = {
            "lab_l1": "lab_l1",
            "lab_l1_weighted": "lab_l1_weighted",
            "msssim": "msssim",
            "grad": "grad",
            "lpips": "lpips",
            "dino": "dino",
            "lut_tv": "lut_smooth",
            "lut_mono": "lut_monotonic",
            "lut_identity": "lut_identity",
            "grid_tv": "grid_smooth",
            "grid_identity": "grid_identity",
            "mask_sparsity": "mask_sparsity",
            "delta_restraint": "delta_restraint",
        }
        total = torch.tensor(0.0, device=pred.device)
        for k, v in losses.items():
            weight = self.w.get(weight_map.get(k, k), 0.0)
            total = total + weight * v
        losses["total"] = total
        return losses

    def update_weights(self, new_w: Dict):
        self.w = new_w

