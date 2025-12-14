import argparse
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="submission.zip")
    args = parser.parse_args()
    out_path = Path(args.out)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for img in Path(args.outputs).glob("*"):
            if img.is_file():
                zf.write(img, arcname=img.name)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()



