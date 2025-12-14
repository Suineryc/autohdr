import argparse

from autohdr.eval.judge_pack import make_judge_pack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", default="runs/audit_latest")
    parser.add_argument("--metrics", default="runs/audit_latest/metrics.json")
    parser.add_argument("--out", default="judge_pack.zip")
    args = parser.parse_args()
    make_judge_pack(args.images_dir, args.metrics, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()



