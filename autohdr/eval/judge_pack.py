import json
import zipfile
from pathlib import Path
from typing import List


def make_judge_pack(images_dir: str, metrics_path: str, out_zip: str):
    images_path = Path(images_dir)
    metrics = json.loads(Path(metrics_path).read_text()) if Path(metrics_path).exists() else []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for img_file in images_path.glob("*.png"):
            zf.write(img_file, arcname=img_file.name)
        zf.writestr("metrics.json", json.dumps(metrics, indent=2))



