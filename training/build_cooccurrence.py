"""Tags that nearly always come with an NSFW tag, from the classifier's training data.

  python -m training.build_cooccurrence <train.jsonl> <nsfw.csv> <out.json> [--posts N]

For each anchor (a tag from the NSFW list seen on at least MIN_ANCHOR posts),
the tags B with P(B | anchor) >= MIN_CONDITIONAL. The pipeline offers those B
to the LLM selection step whenever the anchor is offered, because the T5
rewrite and the classifier's top-K never offered 45% of ground-truth NSFW tags
on the dev set (docs/results.md), and most of them were the body parts
and states an offered act entails: anal_penetration -> anus, penis, butt.
Selection still decides; this only widens what it can choose from.

One row per post (its caption_short); rows are the build_dataset.py format.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict

MIN_ANCHOR = 200
MIN_CONDITIONAL = 0.6
MAX_PER_ANCHOR = 12


def main(argv) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    limit = 0
    if "--posts" in argv:
        limit = int(argv[argv.index("--posts") + 1])
        args = [a for a in args if a != str(limit)]
    src, nsfw_csv, out = args[:3]
    nsfw = {r["tag"].strip() for r in csv.DictReader(open(nsfw_csv, encoding="utf-8"))}

    counts: Counter = Counter()
    pairs: dict = defaultdict(Counter)
    posts = 0
    with open(src, encoding="utf-8") as f:
        for line in f:
            if '"caption_field": "caption_short"' not in line:
                continue
            row = json.loads(line)
            tags = {t.strip() for t in row["target_text"].split(",") if t.strip()}
            counts.update(tags)
            for a in tags & nsfw:
                pairs[a].update(tags - {a})
            posts += 1
            if posts % 200000 == 0:
                print(f"{posts} posts", flush=True)
            if limit and posts >= limit:
                break

    table = {}
    for a, co in pairs.items():
        n = counts[a]
        if n < MIN_ANCHOR:
            continue
        follow = [(b, round(c / n, 3)) for b, c in co.most_common() if c / n >= MIN_CONDITIONAL]
        if follow:
            table[a] = follow[:MAX_PER_ANCHOR]
    json.dump({"posts": posts, "min_anchor": MIN_ANCHOR, "min_conditional": MIN_CONDITIONAL,
               "table": table}, open(out, "w", encoding="utf-8"), indent=0)
    print(f"{posts} posts, {len(table)} anchors, {sum(len(v) for v in table.values())} pairs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
