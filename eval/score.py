"""Score pipeline runs against the evaluation sets.

    python -m eval.score --era <e621_era.json.gz> --nsfw <corporate_excluded_tags.csv> \
        [--sets eval/sets] label=<run.json> [label=<run.json> ...]

A run is rodent.batch output: rows {set, id, ok, suggested, stages}. Every row
is scored against eval/sets/<set>.json ({id, text, gt}) after mapping both the
ground truth and the prediction to era names (rodent/era.py), so a tag renamed
on e621 since the training data counts as the same tag.

Per set and run: micro precision, recall and F1; average tags per post; tags
the era table doesn't know ("invented"); NSFW-list tags predicted on a set
whose name doesn't contain "nsfw"; and recall per kind of ground-truth tag
(species, gender, count, nsfw). For NSFW sets, also where each ground-truth NSFW
tag was lost: never offered to the selection step, offered but not picked, or
hit (needs stages.candidate_tags, written by every run since it was added).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, Set, Tuple

from rodent.era import EraTable

GENDER = {"male", "female", "ambiguous_gender", "intersex", "gynomorph", "andromorph", "herm", "maleherm"}
COUNT = {"solo", "duo", "trio", "group", "zero_pictured"}
SPECIES_CATEGORY = 5
# Set names in runs made before the sets were renamed.
SET_ALIASES = {"ce50_short": "ce50"}

Key = Tuple[str, str]


def norm(t: str) -> str:
    return t.strip().lower().replace("\\", "").replace(" ", "_")


class Scorer:
    def __init__(self, era: EraTable, nsfw: Set[str]):
        self.era = era
        self.nsfw = nsfw
        self.cache: Dict[str, dict] = {}

    def lookup(self, tag: str):
        if tag not in self.cache:
            self.cache[tag] = self.era.lookup(tag)
        return self.cache[tag]

    def era_set(self, tags) -> Set[str]:
        return {hit["era"] for hit in map(self.lookup, tags) if hit}

    def kind(self, tag: str):
        hit = self.lookup(tag)
        if hit and hit["category"] == SPECIES_CATEGORY:
            return "species"
        if tag in GENDER:
            return "gender"
        if tag in COUNT:
            return "count"
        if tag in self.nsfw:
            return "nsfw"
        return None

    def score(self, set_name: str, gt: Dict[str, Set[str]], pred: Dict[str, Set[str]]) -> dict:
        tp = fp = fn = invented = nsfw_on_sfw = n_pred = n = 0
        kinds = defaultdict(lambda: [0, 0])
        for post, g in gt.items():
            p = pred.get(post)
            if p is None:
                continue
            n += 1
            n_pred += len(p)
            invented += sum(1 for t in p if not self.lookup(t))
            if "nsfw" not in set_name:
                nsfw_on_sfw += sum(1 for t in p if t in self.nsfw)
            ge, pe = self.era_set(g), self.era_set(p)
            tp += len(ge & pe)
            fp += len(pe - ge)
            fn += len(ge - pe)
            for t in g:
                k = self.kind(t)
                if k:
                    kinds[k][1] += 1
                    kinds[k][0] += t in p
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"n": n, "P": precision, "R": recall, "F1": f1, "avg_tags": n_pred / max(1, n),
                "invented": invented, "nsfw_on_sfw": nsfw_on_sfw,
                **{f"R_{k}": hits / total for k, (hits, total) in kinds.items() if total}}

    def fate(self, gt: Dict[str, Set[str]], rows: Dict[str, dict]) -> Counter:
        c: Counter = Counter()
        for post, g in gt.items():
            row = rows.get(post)
            st = (row or {}).get("stages") or {}
            if row is None or "candidate_tags" not in st:
                continue
            pred = _tags(row)
            offered = set(st["candidate_tags"])
            auto = set(st.get("structural", [])) | set(st.get("classifier_auto", []))
            selected = set(st.get("selected", []))
            for t in g:
                if t not in self.nsfw:
                    continue
                if t in pred:
                    c["hit:" + ("selected" if t in selected else "auto" if t in auto else "implied")] += 1
                elif t in offered:
                    c["miss:offered_not_selected"] += 1
                else:
                    c["miss:never_offered"] += 1
        return c


def _tags(row: dict) -> Set[str]:
    return {norm(t) for t in row.get("suggested", "").split(",") if t.strip()}


def fmt(s: dict) -> str:
    kinds = " ".join(f"{k[2:]}={v:.2f}" for k, v in sorted(s.items()) if k.startswith("R_"))
    return (f"n={s['n']:>3} P={s['P']:.3f} R={s['R']:.3f} F1={s['F1']:.3f} avg_tags={s['avg_tags']:.1f} "
            f"invented={s['invented']} nsfw_on_sfw={s['nsfw_on_sfw']} | {kinds}")


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--era", required=True)
    ap.add_argument("--nsfw", required=True, help="the upstream Space's data/corporate_excluded_tags.csv")
    ap.add_argument("--sets", default=os.path.join(os.path.dirname(__file__), "sets"))
    ap.add_argument("runs", nargs="+", help="label=path")
    args = ap.parse_args(argv[1:])

    nsfw = {r["tag"] for r in csv.DictReader(open(args.nsfw, encoding="utf-8"))}
    scorer = Scorer(EraTable(args.era), nsfw)
    sets = {}
    for f in sorted(os.listdir(args.sets)):
        if f.endswith(".json"):
            rows = json.load(open(os.path.join(args.sets, f), encoding="utf-8"))
            sets[f[:-5]] = {str(r["id"]): set(r["gt"]) for r in rows}

    runs = {}
    for arg in args.runs:
        label, path = arg.split("=", 1)
        by_set: Dict[str, Dict[str, dict]] = defaultdict(dict)
        for row in json.load(open(path, encoding="utf-8")):
            if row.get("ok"):
                by_set[SET_ALIASES.get(row["set"], row["set"])][str(row["id"])] = row
        runs[label] = by_set

    for name, gt in sets.items():
        lines = []
        for label, by_set in runs.items():
            rows = by_set.get(name)
            if rows:
                pred = {post: _tags(row) for post, row in rows.items()}
                lines.append(f"  {label:<24} {fmt(scorer.score(name, gt, pred))}")
        if not lines:
            continue
        print(f"\n## {name}")
        print("\n".join(lines))
        if "nsfw" in name:
            for label, by_set in runs.items():
                c = scorer.fate(gt, by_set.get(name, {}))
                if c:
                    total = sum(c.values())
                    print(f"  NSFW-tag fate {label} (n={total}): " +
                          " ".join(f"{k}={v} ({v / total:.0%})" for k, v in sorted(c.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
