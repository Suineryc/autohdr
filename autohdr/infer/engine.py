import json
from pathlib import Path
from typing import Dict, Optional

import torch

from autohdr.infer.tiling import tiled_inference
from autohdr.models.hybridgrid import HybridGrid
from autohdr.utils.io import load_image, save_image
from autohdr.utils.logging import get_logger
from autohdr.utils.torch_utils import get_amp_dtype, get_device
from autohdr.utils.tensor_debug import save_tensor_debug, save_delta_viz, png_roundtrip_check


logger = get_logger("infer")


def _to_tensor(img):
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()


def infer_single(model: HybridGrid, cfg: Dict, img_id: str, out_dir: Path):
    # This function assumes preprocessed data exists
    manifest_path = Path(cfg["paths"]["processed_root"]) / "1024" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Manifest not found for inference")
    manifest = json.loads(manifest_path.read_text())
    row = next((r for r in manifest if r["id"] == img_id), None)
    if row is None:
        return
    img = load_image(row["input_path"])
    tgt = load_image(row["target_path"])
    thumb = torch.nn.functional.interpolate(
        _to_tensor(img), size=(cfg["data"]["thumb_size"], cfg["data"]["thumb_size"]), mode="bilinear", align_corners=False
    )
    x = _to_tensor(img)
    device = next(model.parameters()).device
    x = x.to(device)
    thumb = thumb.to(device)
    meta = {"full_hw": (img.shape[0], img.shape[1]), "xy0": (0, 0)}
    try:
        with torch.no_grad():
            out, _ = model(x, thumb, meta)
    except RuntimeError:
        out = tiled_inference(
            model,
            x,
            thumb,
            tile_size=cfg["inference"].get("tile_size", 1024),
            overlap=cfg["inference"].get("tile_overlap", 96),
            full_hw=(img.shape[0], img.shape[1]),
        )
    out_np = out.squeeze(0).cpu().permute(1, 2, 0).numpy()
    side_by_side = torch.cat(
        [
            torch.from_numpy(img).permute(2, 0, 1),
            out.squeeze(0).cpu(),
            torch.from_numpy(tgt).permute(2, 0, 1),
        ],
        dim=2,
    ).permute(1, 2, 0).numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_image(out_dir / f"{img_id}.png", out_np)
    save_image(out_dir / f"{img_id}_sxs.png", side_by_side)


def _strip_prefix(state_dict: Dict[str, torch.Tensor], prefixes):
    out = {}
    for k, v in state_dict.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p) :]
        out[nk] = v
    return out


def _load_manifest(path: Path):
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    return json.loads(text)


def infer_dataset(
    cfg: Dict,
    ckpt_path: str,
    manifest_path: str,
    out_dir: str,
    loaded_state: Optional[Dict] = None,
    debug_dump_dir: Optional[str] = None,
    debug_one_index: int = -1,
):
    device = get_device(cfg.get("device", "cuda"))
    model = HybridGrid(cfg)
    state = loaded_state if loaded_state is not None else torch.load(ckpt_path, map_location=device)
    state_dict = None
    if isinstance(state, dict) and "model" in state:
        state_dict = state["model"]
    elif isinstance(state, dict):
        # likely raw state_dict
        state_dict = state
    else:
        raise ValueError("Unsupported checkpoint format")
    try:
        model.load_state_dict(state_dict, strict=True)
        logger.info("Loaded state_dict (strict=True)")
    except RuntimeError as e:
        logger.warning(f"Strict load failed ({e}); retrying after prefix strip")
        stripped = _strip_prefix(state_dict, ["module.", "model.", "ema."])
        model.load_state_dict(stripped, strict=False)
        logger.info("Loaded state_dict after prefix strip (strict=False)")
    model.to(device)
    model.eval()
    manifest = _load_manifest(Path(manifest_path))
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    rows = manifest
    if debug_one_index >= 0:
        rows = [manifest[debug_one_index]]
    for row in rows:
        img = load_image(row["input_path"])
        thumb = torch.nn.functional.interpolate(
            _to_tensor(img), size=(cfg["data"]["thumb_size"], cfg["data"]["thumb_size"]), mode="bilinear", align_corners=False
        )
        x = _to_tensor(img).to(device)
        thumb = thumb.to(device)
        meta = {"full_hw": (img.shape[0], img.shape[1]), "xy0": (0, 0)}
        try:
            with torch.no_grad():
                if debug_one_index >= 0:
                    out, _, dbg = model(x, thumb, meta, return_debug=True)
                else:
                    out, _ = model(x, thumb, meta)
        except RuntimeError:
            out = tiled_inference(
                model,
                x,
                thumb,
                tile_size=cfg["inference"].get("tile_size", 1024),
                overlap=cfg["inference"].get("tile_overlap", 96),
                full_hw=(img.shape[0], img.shape[1]),
            )
        out_np = out.squeeze(0).cpu().permute(1, 2, 0).numpy()
        save_image(out_dir_path / f"{row['id']}.{cfg['inference'].get('output_format', 'png')}", out_np)
        logger.info(f"inferred {row['id']}")
        if debug_one_index >= 0:
            dump_root = Path(debug_dump_dir or "runs/debug_tensor_trace") / row["id"]
            save_tensor_debug(x, dump_root, "x_in", expect_ch=[3])
            save_tensor_debug(dbg["global_out"], dump_root, "global_out", expect_ch=[3])
            save_tensor_debug(dbg["local_out"], dump_root, "local_out", expect_ch=[3])
            save_tensor_debug(dbg["blend"], dump_root, "blend_mask", expect_ch=[1])
            save_delta_viz(dbg["delta"], dump_root, "delta_local_minus_global", scale=0.2)
            save_tensor_debug(out, dump_root, "pred_final", expect_ch=[3])
            png_roundtrip_check(dump_root / "pred_final.pt", dump_root / "pred_final.png", "pred_final")
            logger.info(f"Debug dump written to {dump_root}")
            break

