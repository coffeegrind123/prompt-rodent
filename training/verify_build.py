"""Check a rebuilt training input against the released one.

    python -m training.verify_build [--root /data]

Compares <root>/full_lode, <root>/ce_built and <root>/mix_full with
reference/built_content_sha256.txt (.gz files by their decompressed content).
Exit 0 when every file matches, 1 otherwise. With an edited
training/unwanted_tags.txt the build is custom: differences are reported and
exit is 0.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import sys
from pathlib import Path

from training.fetch_data import read_hashes

CHUNK = 1 << 20
UNWANTED_TAGS = Path(__file__).resolve().parent / "unwanted_tags.txt"
# The unwanted-tags list the release was built with. Another list builds a
# different training set by design, so a mismatch then is expected, not an error.
RELEASE_UNWANTED_SHA256 = "586451af82bbb3fa0ec73d93c4aee5d0c8afdb01b9e0c7dbf2a5e01d975ace8e"


def unwanted_is_release() -> bool:
    return hashlib.sha256(UNWANTED_TAGS.read_bytes()).hexdigest() == RELEASE_UNWANTED_SHA256


def content_sha256(path: Path) -> str:
    h = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/data")
    args = ap.parse_args(argv[1:])
    bad = 0
    for rel, expected in read_hashes("built_content_sha256.txt").items():
        path = Path(args.root) / rel
        if not path.is_file():
            print(f"MISSING  {rel}")
            bad += 1
            continue
        got = content_sha256(path)
        ok = got == expected
        bad += not ok
        print(f"{'same    ' if ok else 'DIFFERS '} {rel}" + ("" if ok else f"  expected {expected} got {got}"))
    if not unwanted_is_release():
        print(f"training/unwanted_tags.txt differs from the release's: this is a custom build, "
              f"so differences from the release are expected ({bad} file(s) differ)")
        return 0
    print("the rebuild matches the released training input" if not bad else f"{bad} file(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
