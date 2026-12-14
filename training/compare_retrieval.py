"""Compare rebuilt retrieval tables with the released ones.

    python -m training.compare_retrieval <mine dir> <reference dir>

tags.csv, implications.csv and tfidf.joblib come out of a deterministic build,
so they are compared by SHA-256. FastText trains with several threads and is
not bit-reproducible; it is compared by how far the two models agree on the
nearest neighbours of the 300 most frequent tags.
"""
from __future__ import annotations

import csv
import hashlib
import statistics
import sys
from pathlib import Path

NEIGHBOURS = 10
SAMPLE = 300


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    mine, ref = Path(argv[1]), Path(argv[2])
    bad = 0
    for name in ("tags.csv", "implications.csv", "tfidf.joblib"):
        same = sha256(mine / name) == sha256(ref / name)
        bad += not same
        print(f"{'same    ' if same else 'DIFFERS '} {name}")

    from rodent.assets import install_pickle_guards
    install_pickle_guards()
    import compress_fasttext

    a = compress_fasttext.models.CompressedFastTextKeyedVectors.load(str(mine / "fasttext.bin"))
    b = compress_fasttext.models.CompressedFastTextKeyedVectors.load(str(ref / "fasttext.bin"))
    with open(ref / "tags.csv", encoding="utf-8", newline="") as f:
        tags = [row[0] for _, row in zip(range(SAMPLE), csv.reader(f))]
    overlap = []
    for t in tags:
        na = {w for w, _ in a.most_similar(t, topn=NEIGHBOURS)}
        nb = {w for w, _ in b.most_similar(t, topn=NEIGHBOURS)}
        overlap.append(len(na & nb) / NEIGHBOURS)
    print(f"fasttext: {len(a.key_to_index)} vs {len(b.key_to_index)} words; top-{NEIGHBOURS} neighbour "
          f"overlap over the {len(tags)} most frequent tags: mean {statistics.mean(overlap):.3f}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
