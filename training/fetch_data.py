"""Download the training data, pinned and hash-checked.

    python -m training.fetch_data built  [--dest /data]
    python -m training.fetch_data source [--dest /data]
    python -m training.fetch_data retrieval [--dest /data]

built   the exact classifier input the released model was trained on
        (<dest>/mix_full: full.jsonl.gz, splits/val.jsonl, splits/test.jsonl,
        meta.json), from the prompt-rodent-data dataset repo. 3.4 GB.
source  the raw caption sources, at the revisions used, for rebuilding that
        input with training/build_dataset.py (reproduce/reproduce.sh does it):
          <dest>/lode/<month>_grouped.jsonl  lodestones/e621-captions, the 214
                                             months in reference/lode_months.txt
          <dest>/ce/train.jsonl.gz           CaptionEmporium/furry-e621-safe-llama3.2-11b
        21.9 GB.
retrieval e621's db export of 2024-04-07, the snapshot NoobAI-XL was trained
        on (<dest>/era_src: posts, tags, aliases, implications), from
        boxingscorpionbagel/e621-2024, for training/build_retrieval.py. 1.25 GB.

Every file is checked against reference/source_sha256.txt or
reference/built_sha256.txt; a file already present with the right hash is
skipped. HF_TOKEN is optional (higher rate limits).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from fetch_assets import fetch

REFERENCE = Path(__file__).resolve().parent / "reference"
LODE = "lodestones/e621-captions"
LODE_REVISION = "e31f868692ef9d830361c43c026275a3e09bb552"  # 2025-04-04
CE = "CaptionEmporium/furry-e621-safe-llama3.2-11b"
CE_REVISION = "893e670a1306ec70b0ee8c7099599affc4d4b488"  # 2024-10-17
E621 = "boxingscorpionbagel/e621-2024"
E621_REVISION = "9ee7b0ace34c8e06491e77bde071cb82f17a6886"  # 2024-04-14; the 2024-04-07 export
DATA_REPO = os.environ.get("RODENT_DATA_REPO", "ubi39lo/prompt-rodent-data")
DATA_REVISION = os.environ.get("RODENT_DATA_REVISION", "ba176cc135f3fcd5eb5998a5e0ba451ae525f6b0")


def read_hashes(name: str) -> dict:
    """{relative path: sha256} from a sha256sum-style file."""
    out = {}
    for line in (REFERENCE / name).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, path = line.split(None, 1)
            out[path.strip()] = digest
    return out


def dataset_url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def fetch_source(dest: Path, only: str = "") -> None:
    hashes = read_hashes("source_sha256.txt")
    for path, digest in hashes.items():
        name = Path(path).name
        if only and not path.startswith(only):
            continue
        if path.startswith("lode/"):
            fetch(dataset_url(LODE, LODE_REVISION, name), dest / path, digest)
        elif path.startswith("ce/"):
            fetch(dataset_url(CE, CE_REVISION, name), dest / path, digest)
        elif path.startswith("era_src/"):
            fetch(dataset_url(E621, E621_REVISION, "metadata/" + name), dest / path, digest)


def fetch_built(dest: Path) -> None:
    for path, digest in read_hashes("built_sha256.txt").items():
        fetch(dataset_url(DATA_REPO, DATA_REVISION, path), dest / path, digest)


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["built", "source", "retrieval"])
    ap.add_argument("--dest", default="/data")
    args = ap.parse_args(argv[1:])
    if args.what == "built":
        fetch_built(Path(args.dest))
    elif args.what == "retrieval":
        fetch_source(Path(args.dest), only="era_src/")
    else:
        fetch_source(Path(args.dest), only=("lode/", "ce/"))
    print("all files present and verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
