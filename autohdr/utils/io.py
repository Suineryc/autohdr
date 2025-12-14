import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    """Load image in RGB float32 [0,1]."""
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    arr = arr.astype(np.float32) / 255.0
    return arr


def save_image(path: str, img: np.ndarray) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(img, 0.0, 1.0)
    bgr = cv2.cvtColor((clipped * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), bgr)


def write_json(data: Any, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        json.dump(data, f, indent=2)


def read_json(path: str) -> Any:
    with Path(path).open("r") as f:
        return json.load(f)


def write_jsonl(rows: Iterable[Dict[str, Any]], path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows



