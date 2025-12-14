import argparse
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.client import Config


def sync_bucket(bucket: str, prefix: str, dest: str):
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            rel = key[len(prefix) :] if key.startswith(prefix) else key
            out_file = dest_path / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading s3://{bucket}/{key} -> {out_file}")
            s3.download_file(bucket, key, str(out_file))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", default="hackathon-dec12")
    parser.add_argument("--prefix", default="autohdr-real-estate-577/")
    parser.add_argument("--dest", default="data/raw/hackathon_dec12")
    args = parser.parse_args()
    sync_bucket(args.bucket, args.prefix, args.dest)


if __name__ == "__main__":
    main()



