import torch
import torch.nn.functional as F

from autohdr.infer.tiling import tiled_inference
from autohdr.models.hybridgrid import HybridGrid


def tiny_cfg():
    return {
        "torch_compile": False,
        "model": {
            "feature_dim": 64,
            "lut_size": 17,
            "lut_bases": 4,
            "lut_scale": 0.1,
            "grid_depth": 4,
            "grid_height": 8,
            "grid_width": 8,
            "grid_scale": 0.1,
            "use_pretrained_encoder": False,
        "mask_channels": 9,
        },
        "data": {"thumb_size": 256},
        "inference": {"tile_size": 64, "tile_overlap": 8},
    }


def test_global_coords_tiling_matches_direct():
    cfg = tiny_cfg()
    model = HybridGrid(cfg)
    H, W = 128, 128
    base = torch.linspace(0, 1, H).view(1, 1, H, 1)
    img = torch.cat([base.expand(1, 1, H, W), torch.zeros(1, 1, H, W), 1 - base.expand(1, 1, H, W)], dim=1)
    thumb = F.interpolate(img, size=(cfg["data"]["thumb_size"], cfg["data"]["thumb_size"]), mode="bilinear", align_corners=False)
    meta = {
        "full_hw": torch.tensor([[H, W]], dtype=torch.float32),
        "xy0": torch.tensor([[0, 0]], dtype=torch.float32),
    }
    with torch.no_grad():
        direct, _ = model(img, thumb, meta)
        tiled = tiled_inference(
            model,
            img,
            thumb,
            tile_size=cfg["inference"]["tile_size"],
            overlap=cfg["inference"]["tile_overlap"],
            full_hw=(H, W),
        )
    diff = torch.abs(direct - tiled)
    assert diff.mean() * 255 < 0.8
    assert diff.max() * 255 < 8

