"""Compare a trained classifier with another (e.g. the released one), offline.

    python -m training.compare_model <mine dir> <reference dir> [--sets eval/sets]

No LLM, no key: both classifiers score every description in the evaluation
sets, and the report says how far they agree:
  - labels.json identical or not;
  - thresholds: tags with a 0.95 / 0.90 threshold in each, and the median
    difference where both have one;
  - per description, the overlap (Jaccard) of the auto-added tags and of the
    top-20 candidates, averaged.
Two runs of the same recipe on the same data land close but not bit-identical
(GPU kernels are not deterministic), so this shows how close.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

TOP_K = 20


def thresholds(directory: Path) -> dict:
    out = {}
    path = directory / "classifier_precision_thresholds_calibrated.csv"
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("threshold"):
                out[(row["tag"], float(row["target_precision"]))] = float(row["threshold"])
    return out


def scores(directory: Path, texts):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(directory), local_files_only=True).to(device).eval()
    labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            probs = torch.sigmoid(model(**enc).logits.float()).cpu().tolist()
            out += [dict(zip(labels, row)) for row in probs]
    return out


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mine")
    ap.add_argument("reference")
    ap.add_argument("--sets", default=os.path.join(os.path.dirname(__file__), "..", "eval", "sets"))
    args = ap.parse_args(argv[1:])
    a, b = Path(args.mine), Path(args.reference)

    same_labels = (a / "labels.json").read_bytes() == (b / "labels.json").read_bytes()
    print(f"labels.json identical: {same_labels}")
    ta, tb = thresholds(a), thresholds(b)
    for target in (0.95, 0.9):
        ka = {t for t, p in ta if p == target}
        kb = {t for t, p in tb if p == target}
        both = ka & kb
        diffs = [abs(ta[(t, target)] - tb[(t, target)]) for t in both]
        med = statistics.median(diffs) if diffs else float("nan")
        print(f"thresholds at {target}: mine {len(ka)}, reference {len(kb)}, both {len(both)}, "
              f"median |difference| {med:.4f}")

    texts = []
    for f in sorted(os.listdir(args.sets)):
        if f.endswith(".json"):
            with open(os.path.join(args.sets, f), encoding="utf-8") as fh:
                texts += [r["text"] for r in json.load(fh)]
    sa, sb = scores(a, texts), scores(b, texts)

    def auto(s, t):
        return {tag for tag, p in s.items() if (tag, 0.95) in t and p >= t[(tag, 0.95)]}

    def top(s):
        return set(sorted(s, key=s.get, reverse=True)[:TOP_K])

    auto_j = statistics.mean(jaccard(auto(x, ta), auto(y, tb)) for x, y in zip(sa, sb))
    top_j = statistics.mean(jaccard(top(x), top(y)) for x, y in zip(sa, sb))
    print(f"{len(texts)} descriptions: auto-added tags overlap {auto_j:.3f}, top-{TOP_K} overlap {top_j:.3f} "
          f"(1.0 = identical)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
