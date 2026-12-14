"""Training data for the prompt-rodent models, all ratings.

Source: lodestones/e621-captions monthly files (CC-BY-NC-SA): an e621 post per
row with Gemini captions. Output, in the formats Prompt Squirrel's training
scripts read:

  full.jsonl.gz     one row per post: id, rating, caption_short / _medium /
                    _long / _mj, tags_ground_truth_categorized
                    (train_tag_classifier.py --train-source full)
  splits/{train,val,test}.jsonl
                    one row per (post, caption field): source_text
                    "caption_to_tags: <caption>", target_text "tag, tag, ..."
                    (train_t5_rewrite.py, and the classifier's val/test)
  meta.json         counts

A second source, CaptionEmporium/furry-e621-safe-llama3.2-11b (CC-BY-SA,
SFW only), is the data Prompt Squirrel's published models were trained on.
Mixed back in, it keeps them from drifting away from its caption style.

Usage (python -I, in a throwaway container with the data volume):
  build_dataset.py tags  <out tags.json> <file>...
      every distinct tag in the files (lodestones months or the
      CaptionEmporium .jsonl.gz), for the era lookup:
      python -m rodent.era lookup <e621_era.json.gz> <tags.json> <era.json>
  build_dataset.py build <era.json> <exclude_ids.json> <out dir> <file>...
      lodestones months, or one CaptionEmporium .jsonl.gz (by its name)
  build_dataset.py mixfull <out dir> <built dir>[:max posts]...
      streaming mix for the full data: full.jsonl.gz sampled per source by
      a hash of the post id, val/test splits concatenated (no train split:
      the classifier trains from full.jsonl.gz, --train-source full)
  build_dataset.py mix <out dir> <built dir>[:max train rows]...
      concatenate built directories, splits shuffled (seed 42); a cap keeps a
      seeded sample of that directory's train rows (and its posts in full.jsonl.gz)

Rows are skipped when Gemini refused (no captions), the post is deleted, or any
tag matches training/unwanted_tags.txt (by default: anything naming or implying
a minor). Tags map to NoobAI's era names through the era
table (rodent/era.py); only general (0) and species (5) tags are kept, and tags the era data
never carried are dropped. Posts in exclude_ids (the test sets) never enter any
split. The split is by a hash of the post id, as in build_t5_rewrite_dataset.py.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter

# training/unwanted_tags.txt (or the file RODENT_UNWANTED_TAGS names): one
# regex per line. A post with any matching tag is dropped, and a matching tag
# is never a target. The shipped list excludes minors.
UNWANTED_TAGS_PATH = os.environ.get("RODENT_UNWANTED_TAGS") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "unwanted_tags.txt")


def load_unwanted(path: str) -> "re.Pattern[str]":
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise SystemExit(f"{path}: no patterns (an empty list would exclude nothing; refusing)")
    return re.compile("(" + "|".join(lines) + ")")


UNWANTED = load_unwanted(UNWANTED_TAGS_PATH)
KEEP_CATEGORIES = {0: "general", 5: "species"}
CAPTION_FIELDS = {
    "caption_short": "brief_summary",
    "caption_medium": "deviantart_commission_request",
    "caption_long": "regular_summary",
    "caption_mj": "midjourney_style_summary",
}
TASK_PREFIX = "caption_to_tags:"
VAL_FRAC = 0.01
TEST_FRAC = 0.01


def rows(paths):
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def raw_tags(r) -> list:
    """The post's e621 tag names, from either source."""
    cats = r.get("tags_ground_truth_categorized")
    if cats is not None:
        if isinstance(cats, str):
            cats = json.loads(cats)
        return [t for v in cats.values() if isinstance(v, list) for t in v]
    return (r.get("tag_string") or "").split()


def as_lode_row(r) -> dict:
    """A CaptionEmporium row in the shape the rest of this script reads.
    Rating "s": the dataset is SFW only."""
    return {
        "id": r["id"], "rating": "s", "response_finish_reason": "STOP", "is_deleted": "f",
        "tag_string": " ".join(raw_tags(r)),
        "brief_summary": r.get("caption_short"), "deviantart_commission_request": r.get("caption_medium"),
        "regular_summary": r.get("caption_long"), "midjourney_style_summary": None,
    }


def usable(r) -> bool:
    if r.get("response_finish_reason") != "STOP" or not r.get("brief_summary"):
        return False
    if r.get("is_deleted") == "t":
        return False
    return not any(UNWANTED.search(t) for t in (r.get("tag_string") or "").split())


def split_name(post_id) -> str:
    bucket = int(hashlib.blake2b(str(post_id).encode(), digest_size=8).hexdigest(), 16) % 10000
    if bucket < round(TEST_FRAC * 10000):
        return "test"
    if bucket < round((TEST_FRAC + VAL_FRAC) * 10000):
        return "val"
    return "train"


def cmd_tags(out_path, paths):
    seen = set()
    for r in rows(paths):
        seen.update(raw_tags(r))
    with open(out_path, "w") as f:
        json.dump(sorted(seen), f)
    print(f"{len(seen)} distinct tags")


def cmd_build(era_path, exclude_path, out_dir, paths):
    era = json.load(open(era_path))
    exclude = {int(x) for x in json.load(open(exclude_path))}
    os.makedirs(f"{out_dir}/splits", exist_ok=True)
    stats = Counter()
    tag_posts = Counter()
    splits = {name: open(f"{out_dir}/splits/{name}.jsonl", "w", encoding="utf-8") for name in ("train", "val", "test")}
    seen_ids = set()

    with gzip.open(f"{out_dir}/full.jsonl.gz", "wt", encoding="utf-8") as full:
        for r in rows(paths):
            if "tags_ground_truth_categorized" in r:
                r = as_lode_row(r)
            stats["rows"] += 1
            pid = int(r["id"])
            if pid in exclude:
                stats["excluded_test"] += 1
                continue
            if pid in seen_ids:
                stats["duplicate"] += 1
                continue
            if not usable(r):
                stats["unusable"] += 1
                continue
            cats = {name: set() for name in KEEP_CATEGORIES.values()}
            for t in r["tag_string"].split():
                e = era.get(t)
                if not e or e["category"] not in KEEP_CATEGORIES:
                    continue
                if UNWANTED.search(e["era"]):
                    continue
                cats[KEEP_CATEGORIES[e["category"]]].add(e["era"])
            tags = sorted(set().union(*cats.values()))
            if not tags:
                stats["no_tags"] += 1
                continue
            seen_ids.add(pid)
            stats["kept"] += 1
            stats[f"rating_{r['rating']}"] += 1
            split = split_name(pid)
            stats[f"split_{split}"] += 1
            captions = {k: " ".join(str(r.get(src) or "").split()) for k, src in CAPTION_FIELDS.items()}
            if split == "train":
                tag_posts.update(tags)
                full.write(json.dumps({
                    "id": pid, "rating": r["rating"], **captions,
                    "tags_ground_truth_categorized": {k: sorted(v) for k, v in cats.items()},
                }, ensure_ascii=False) + "\n")
            target = ", ".join(tags)
            for field, caption in captions.items():
                if caption:
                    splits[split].write(json.dumps({
                        "id": pid, "rating": r["rating"], "caption_field": field,
                        "source_text": f"{TASK_PREFIX} {caption}", "target_text": target,
                    }, ensure_ascii=False) + "\n")
    for f in splits.values():
        f.close()

    meta = {"sources": [os.path.basename(p) for p in paths], "stats": dict(stats),
            "distinct_tags_train": len(tag_posts),
            "tags_with_at_least": {n: sum(1 for c in tag_posts.values() if c >= n) for n in (5, 10, 20, 50, 100, 200)}}
    json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1)
    json.dump(tag_posts.most_common(), open(f"{out_dir}/tag_counts.json", "w"))
    print(json.dumps(meta, indent=1))


def cmd_mix(out_dir, built):
    import random

    os.makedirs(f"{out_dir}/splits", exist_ok=True)
    sources = []
    for spec in built:
        d, _, cap = spec.partition(":")
        sources.append((d, int(cap) if cap else 0))

    counts = {}
    kept_ids = {}
    for name in ("train", "val", "test"):
        lines = []
        for d, cap in sources:
            with open(f"{d}/splits/{name}.jsonl", encoding="utf-8") as f:
                part = f.readlines()
            if name == "train" and cap and cap < len(part):
                random.Random(42).shuffle(part)
                part = part[:cap]
            if name == "train":
                kept_ids[d] = {json.loads(x)["id"] for x in part}
            lines.extend(part)
        random.Random(42).shuffle(lines)
        with open(f"{out_dir}/splits/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(lines)
        counts[name] = len(lines)
    with gzip.open(f"{out_dir}/full.jsonl.gz", "wt", encoding="utf-8") as out:
        for d, _cap in sources:
            with gzip.open(f"{d}/full.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    if json.loads(line)["id"] in kept_ids[d]:
                        out.write(line)
    meta = {"mixed": built, "split_rows": counts}
    json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


def cmd_mixfull(out_dir, built):
    import random

    os.makedirs(f"{out_dir}/splits", exist_ok=True)
    counts = {}
    with gzip.open(f"{out_dir}/full.jsonl.gz", "wt", encoding="utf-8") as out:
        for spec in built:
            d, _, cap = spec.partition(":")
            total = json.load(open(f"{d}/meta.json"))["stats"]["split_train"]
            keep = min(1.0, int(cap) / total) if cap else 1.0
            cut = int(keep * 10000)
            n = 0
            with gzip.open(f"{d}/full.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    pid = json.loads(line)["id"]
                    bucket = int(hashlib.blake2b(f"mix:{pid}".encode(), digest_size=8).hexdigest(), 16) % 10000
                    if bucket < cut:
                        out.write(line)
                        n += 1
            counts[d] = {"posts_total": total, "kept": n}
    for name in ("val", "test"):
        lines = []
        for spec in built:
            d = spec.partition(":")[0]
            with open(f"{d}/splits/{name}.jsonl", encoding="utf-8") as f:
                lines.extend(f)
        random.Random(42).shuffle(lines)
        with open(f"{out_dir}/splits/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(lines)
        counts[name] = len(lines)
    json.dump({"mixed": built, "counts": counts}, open(f"{out_dir}/meta.json", "w"), indent=1)
    print(json.dumps(counts, indent=1))


def main(argv):
    if len(argv) >= 3 and argv[1] == "tags":
        cmd_tags(argv[2], argv[3:])
    elif len(argv) >= 5 and argv[1] == "build":
        cmd_build(argv[2], argv[3], argv[4], argv[5:])
    elif len(argv) >= 4 and argv[1] == "mixfull":
        cmd_mixfull(argv[2], argv[3:])
    elif len(argv) >= 4 and argv[1] == "mix":
        cmd_mix(argv[2], argv[3:])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
