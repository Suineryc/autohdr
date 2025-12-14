import torch
import torch.nn.functional as F


def _feather_window(tile_h: int, tile_w: int, overlap: int, device: torch.device) -> torch.Tensor:
    y = torch.linspace(-1, 1, tile_h, device=device).view(tile_h, 1)
    x = torch.linspace(-1, 1, tile_w, device=device).view(1, tile_w)
    wy = 1 - torch.clamp((torch.abs(y) - (1 - 2 * overlap / max(1, tile_h))) / (2 * overlap / max(1, tile_h)), 0, 1)
    wx = 1 - torch.clamp((torch.abs(x) - (1 - 2 * overlap / max(1, tile_w))) / (2 * overlap / max(1, tile_w)), 0, 1)
    w = wx * wy
    return torch.clamp(w, 0.05, 1.0)


def tiled_inference(
    model,
    img: torch.Tensor,
    thumb: torch.Tensor,
    tile_size: int = 1024,
    overlap: int = 96,
    full_hw=None,
):
    device = img.device
    _, _, H, W = img.shape
    stride = tile_size - overlap * 2
    if stride <= 0:
        raise ValueError("overlap too large relative to tile size")
    weights = torch.zeros((1, 1, H, W), device=device)
    output = torch.zeros_like(img)
    feather = _feather_window(tile_size, tile_size, overlap, device).view(1, 1, tile_size, tile_size)
    with torch.no_grad():
        ctx = model.encode(thumb)
        lut = model.compute_lut(thumb, ctx)
        grid = model.compute_grid(thumb, ctx)
        for y0 in range(0, H, stride):
            for x0 in range(0, W, stride):
                y1 = min(y0 + tile_size, H)
                x1 = min(x0 + tile_size, W)
                tile = img[:, :, y0:y1, x0:x1]
                pad_h = tile_size - tile.shape[2]
                pad_w = tile_size - tile.shape[3]
                pad_mode = "reflect"
                if pad_w >= tile.shape[3] or pad_h >= tile.shape[2]:
                    pad_mode = "replicate"
                tile = F.pad(tile, (0, pad_w, 0, pad_h), mode=pad_mode)
                meta = {"full_hw": full_hw or (H, W), "xy0": (x0, y0)}
                out_tile, _ = model(tile, thumb, meta, precomputed={"lut": lut, "grid": grid})
                out_tile = out_tile[:, :, : y1 - y0, : x1 - x0]
                w = feather[:, :, : y1 - y0, : x1 - x0]
                if y0 == 0:
                    w[:, :, :overlap, :] = 1
                if x0 == 0:
                    w[:, :, :, :overlap] = 1
                if y1 == H:
                    w[:, :, -overlap:, :] = 1
                if x1 == W:
                    w[:, :, :, -overlap:] = 1
                output[:, :, y0:y1, x0:x1] += out_tile * w
                weights[:, :, y0:y1, x0:x1] += w
    return torch.clamp(output / weights, 0.0, 1.0)

