"""Draw the tuning (dev) sets from the classifier data's test split.

    python -m eval.build_dev_sets <test.jsonl> <e621_era.json.gz> [--sets eval/sets] [--nsfw 200] [--sfw 100]

The test split (training/build_dataset.py) is disjoint from classifier
training and from the val split that calibrated the thresholds, so tuning here
leaves the lode_* sets and n30/ce50 as untouched checks. One row per post (its
caption_short); rating "e" for dev_nsfw, "s" for dev_sfw; posts already in a
lode_* set are skipped. Ground truth is the row's target_text, kept to general
and species tags as in the lode_* sets. Seeded, so the committed sets are what
this writes.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

from rodent.era import EraTable

SEED = 20261214
KEEP_CATEGORIES = {0, 5}
TASK_PREFIX = "caption_to_tags: "


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test_jsonl")
    ap.add_argument("era")
    ap.add_argument("--sets", default=os.path.join(os.path.dirname(__file__), "sets"))
    ap.add_argument("--nsfw", type=int, default=200)
    ap.add_argument("--sfw", type=int, default=100)
    args = ap.parse_args(argv[1:])

    used = set()
    for name in ("lode_nsfw50", "lode_sfw30"):
        with open(os.path.join(args.sets, f"{name}.json"), encoding="utf-8") as f:
            used |= {str(r["id"]) for r in json.load(f)}

    era = EraTable(args.era)
    cache = {}

    def keep(tag):
        if tag not in cache:
            hit = era.lookup(tag)
            cache[tag] = bool(hit) and hit["category"] in KEEP_CATEGORIES
        return cache[tag]

    pool = {"e": [], "s": []}
    with open(args.test_jsonl, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["caption_field"] != "caption_short" or r["rating"] not in pool or str(r["id"]) in used:
                continue
            tags = [t.strip() for t in r["target_text"].split(",") if t.strip()]
            pool[r["rating"]].append({"id": r["id"], "text": r["source_text"].removeprefix(TASK_PREFIX).strip(),
                                      "gt": sorted({t for t in tags if keep(t)})})

    rng = random.Random(SEED)
    for name, rows in (("dev_nsfw", rng.sample(pool["e"], args.nsfw)), ("dev_sfw", rng.sample(pool["s"], args.sfw))):
        with open(os.path.join(args.sets, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=0)
        print(name, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
