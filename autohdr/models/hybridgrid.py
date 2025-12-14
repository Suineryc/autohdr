from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from autohdr.models.bilateral import apply_grid, slice_grid
from autohdr.models.encoders import build_encoder
from autohdr.models.lut import apply_lut, identity_lut
from autohdr.models.masknet import MaskNet


class HybridGrid(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        mcfg = cfg["model"]
        self.feature_dim = mcfg.get("feature_dim", 256)
        self.lut_size = mcfg.get("lut_size", 33)
        self.lut_bases = mcfg.get("lut_bases", 6)
        self.lut_scale = mcfg.get("lut_scale", 0.1)
        self.grid_depth = mcfg.get("grid_depth", 8)
        self.grid_height = mcfg.get("grid_height", 16)
        self.grid_width = mcfg.get("grid_width", 16)
        self.grid_scale = mcfg.get("grid_scale", 0.1)
        self.mask_in_ch = mcfg.get("mask_channels", 9)

        self.encoder = build_encoder(
            use_pretrained=mcfg.get("use_pretrained_encoder", False),
            out_dim=self.feature_dim,
        )
        self.lut_mlp = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.feature_dim, self.lut_bases),
        )
        self.delta_bank = nn.Parameter(
            torch.zeros(self.lut_bases, 3, self.lut_size, self.lut_size, self.lut_size)
        )

        grid_ch = 12 * self.grid_depth * self.grid_height * self.grid_width
        self.grid_head = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.feature_dim, grid_ch),
        )

        self.mask_net = MaskNet(in_ch=self.mask_in_ch)
        self.register_buffer("identity_lut", identity_lut(self.lut_size), persistent=False)

    def encode(self, thumb: torch.Tensor) -> torch.Tensor:
        return self.encoder(thumb)

    def compute_lut(self, thumb: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        ctx = context if context is not None else self.encode(thumb)
        w = torch.softmax(self.lut_mlp(ctx), dim=-1)  # (B,K)
        delta = torch.einsum("bk,kcxyz->bcxyz", w, self.delta_bank)
        lut = self.identity_lut.to(delta.device) + self.lut_scale * torch.tanh(delta)
        return lut

    def compute_grid(
        self, thumb: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        ctx = context if context is not None else self.encode(thumb)
        raw = self.grid_head(ctx)
        B = raw.shape[0]
        grid = raw.view(
            B,
            12,
            self.grid_depth,
            self.grid_height,
            self.grid_width,
        )
        grid = self.grid_scale * torch.tanh(grid)
        # add identity on diagonals
        grid[:, 0] = grid[:, 0] + 1.0
        grid[:, 4] = grid[:, 4] + 1.0
        grid[:, 8] = grid[:, 8] + 1.0
        return grid

    def forward(
        self,
        x: torch.Tensor,
        thumb: torch.Tensor,
        meta: Dict,
        precomputed: Optional[Dict[str, torch.Tensor]] = None,
        return_debug: bool = False,
    ):
        context = None
        if precomputed is None:
            context = self.encode(thumb)
        lut = precomputed["lut"] if precomputed and "lut" in precomputed else self.compute_lut(thumb, context)
        grid = precomputed["grid"] if precomputed and "grid" in precomputed else self.compute_grid(thumb, context)

        global_out = apply_lut(x, lut)
        luma = 0.2126 * global_out[:, 0:1] + 0.7152 * global_out[:, 1:2] + 0.0722 * global_out[:, 2:3]

        B, _, Hc, Wc = x.shape
        full_hw = meta["full_hw"]
        xy0 = meta["xy0"]
        if torch.is_tensor(full_hw):
            full_h = full_hw[:, 0].view(B, 1, 1, 1)
            full_w = full_hw[:, 1].view(B, 1, 1, 1)
        else:
            full_h = torch.tensor(full_hw[0], device=x.device, dtype=torch.float32).view(1, 1, 1, 1).expand(B, 1, 1, 1)
            full_w = torch.tensor(full_hw[1], device=x.device, dtype=torch.float32).view(1, 1, 1, 1).expand(B, 1, 1, 1)
        if torch.is_tensor(xy0):
            x0 = xy0[:, 0].view(B, 1, 1, 1)
            y0 = xy0[:, 1].view(B, 1, 1, 1)
        else:
            x0 = torch.tensor(xy0[0], device=x.device, dtype=torch.float32).view(1, 1, 1, 1).expand(B, 1, 1, 1)
            y0 = torch.tensor(xy0[1], device=x.device, dtype=torch.float32).view(1, 1, 1, 1).expand(B, 1, 1, 1)
        xs = torch.arange(Wc, device=x.device).view(1, 1, 1, Wc).expand(B, 1, Hc, Wc)
        ys = torch.arange(Hc, device=x.device).view(1, 1, Hc, 1).expand(B, 1, Hc, Wc)
        x_global = x0 + xs
        y_global = y0 + ys
        x_norm = 2 * (x_global / torch.clamp(full_w - 1, min=1)) - 1
        y_norm = 2 * (y_global / torch.clamp(full_h - 1, min=1)) - 1
        z_norm = luma * 2 - 1

        coeffs = slice_grid(grid, x_norm, y_norm, z_norm)
        local_out = apply_grid(coeffs, global_out)

        window_mask = torch.sigmoid((luma - 0.85) / 0.05)
        blue_dom = global_out[:, 2:3] - torch.maximum(global_out[:, 0:1], global_out[:, 1:2])
        sky_color = torch.sigmoid((blue_dom - 0.05) / 0.05)
        sky_bright = torch.sigmoid((luma - 0.25) / 0.10)
        denom_h = torch.clamp(full_h - 1, min=1.0)
        y_frac = y_global / denom_h
        top_ramp = torch.clamp(1 - y_frac / 0.35, 0, 1)
        sky_mask = sky_color * sky_bright * top_ramp

        x_low = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        global_low = F.interpolate(global_out, size=(256, 256), mode="bilinear", align_corners=False)
        window_low = F.interpolate(window_mask, size=(256, 256), mode="bilinear", align_corners=False)
        sky_low = F.interpolate(sky_mask, size=(256, 256), mode="bilinear", align_corners=False)
        luma_low = F.interpolate(luma, size=(256, 256), mode="bilinear", align_corners=False)
        mask_in = torch.cat([x_low, global_low, window_low, sky_low, luma_low], dim=1)
        blend_low = self.mask_net(mask_in)
        blend = F.interpolate(blend_low, size=(Hc, Wc), mode="bilinear", align_corners=False)

        delta = local_out - global_out
        out = global_out + blend * delta
        out = torch.clamp(out, 0.0, 1.0)
        aux = {
            "blend": blend,
            "window": window_mask,
            "sky": sky_mask,
            "global_out": global_out,
            "local_out": local_out,
            "lut": lut,
            "grid": grid,
        }
        if return_debug:
            debug = {
                "global_out": global_out,
                "local_out": local_out,
                "blend": blend,
                "delta": delta,
            }
            return out, aux, debug
        return out, aux

