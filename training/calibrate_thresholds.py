"""Per-tag thresholds at a target precision, in the CSV format the pipeline reads.

Prompt Squirrel's classifier adds a tag outright ("auto") only when its score
clears a threshold calibrated to 0.95 precision on held-out data; every other
classifier tag is only a candidate for the LLM selection. Their published CSV
(classifier_precision_thresholds_calibrated.csv) has the columns written here;
the script that made it is not in their repository, so this reproduces the
method from the columns: for each frequent tag, the lowest threshold whose
validation precision reaches the target, reported on the test split. A tag
whose target is unreachable gets an empty threshold, which the pipeline skips.

Usage (in the service image, GPU):
  RODENT_CLASSIFIER_DIR=<model dir> python -m training.calibrate_thresholds \
      <splits dir> [--min-val-pos 100] [--fields caption_short,caption_medium]
Writes <model dir>/classifier_precision_thresholds_calibrated.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rodent import pipeline

TARGETS = (0.95, 0.9)
BATCH = 64
FIELDNAMES = ["tag", "target_precision", "threshold", "val_gold_n", "val_pred_n", "val_tp", "val_precision",
              "val_recall", "test_gold_n", "test_pred_n", "test_tp", "test_fp", "test_fn", "test_precision",
              "test_recall", "test_f1"]


def load(path: Path, fields: set, max_rows: int = 0) -> tuple[list[str], list[set]]:
    texts, golds = [], []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("caption_field") not in fields:
            continue
        src = r["source_text"]
        if src.lower().startswith("caption_to_tags:"):
            src = src[len("caption_to_tags:"):].strip()
        texts.append(src)
        golds.append({t.strip() for t in r["target_text"].split(",") if t.strip()})
    if max_rows and len(texts) > max_rows:
        import random

        idx = sorted(random.Random(42).sample(range(len(texts)), max_rows))
        texts, golds = [texts[i] for i in idx], [golds[i] for i in idx]
    return texts, golds


def score(texts: list[str]) -> np.ndarray:
    parts = [pipeline.classifier_probs(texts[start:start + BATCH]) for start in range(0, len(texts), BATCH)]
    return np.vstack(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", type=Path)
    ap.add_argument("--min-val-pos", type=int, default=100)
    ap.add_argument("--fields", default="caption_short,caption_medium")
    # rows x labels float32 scores are held in memory: 20k x 18k labels is 1.4 GB per split
    ap.add_argument("--max-rows", type=int, default=20000)
    # edge: the lowest threshold whose validation precision reaches the target
    # (the published CSV's apparent method). wilson: the lowest threshold whose
    # Wilson lower bound (z) reaches it, which allows for the validation
    # precision at the edge being partly luck.
    ap.add_argument("--rule", choices=["edge", "wilson"], default="wilson")
    ap.add_argument("--out-name", default="classifier_precision_thresholds_calibrated.csv")
    ap.add_argument("--z", type=float, default=1.0)
    args = ap.parse_args()
    fields = set(args.fields.split(","))

    bundle = pipeline._classifier()
    labels = bundle["labels"]
    val_t, val_g = load(args.splits / "val.jsonl", fields, args.max_rows)
    test_t, test_g = load(args.splits / "test.jsonl", fields, args.max_rows)
    val_p, test_p = score(val_t), score(test_t)
    rows = []
    for j, tag in enumerate(labels):
        vy = np.array([tag in g for g in val_g])
        if vy.sum() < args.min_val_pos:
            continue
        ty = np.array([tag in g for g in test_g])
        order = np.argsort(-val_p[:, j], kind="stable")
        tp_cum = np.cumsum(vy[order])
        n_cum = np.arange(1, len(order) + 1)
        prec = tp_cum / n_cum
        if args.rule == "wilson":
            z2 = args.z * args.z
            centre = (prec + z2 / (2 * n_cum)) / (1 + z2 / n_cum)
            half = args.z * np.sqrt(prec * (1 - prec) / n_cum + z2 / (4 * n_cum * n_cum)) / (1 + z2 / n_cum)
            prec = centre - half
        for target in TARGETS:
            row = {"tag": tag, "target_precision": target, "val_gold_n": int(vy.sum()), "test_gold_n": int(ty.sum())}
            ok = np.nonzero(prec >= target)[0]
            if len(ok) == 0:
                rows.append(row)
                continue
            k = ok.max()  # lowest threshold (most predictions) still at the target
            th = float(val_p[order[k], j])
            vp = val_p[:, j] >= th
            tp_ = test_p[:, j] >= th
            vtp, ttp = int((vp & vy).sum()), int((tp_ & ty).sum())
            tfp, tfn = int((tp_ & ~ty).sum()), int((~tp_ & ty).sum())
            tprec = ttp / max(1, ttp + tfp)
            trec = ttp / max(1, ttp + tfn)
            row.update({"threshold": th, "val_pred_n": int(vp.sum()), "val_tp": vtp,
                        "val_precision": vtp / max(1, vp.sum()), "val_recall": vtp / max(1, vy.sum()),
                        "test_pred_n": int(tp_.sum()), "test_tp": ttp, "test_fp": tfp, "test_fn": tfn,
                        "test_precision": tprec, "test_recall": trec,
                        "test_f1": 2 * tprec * trec / max(1e-9, tprec + trec)})
            rows.append(row)

    out = pipeline.CLASSIFIER_DIR / args.out_name
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    usable = [r for r in rows if r["target_precision"] == 0.95 and r.get("threshold") is not None]
    print(f"rule {args.rule} z={args.z}: val rows {len(val_t)}, test rows {len(test_t)}; {len(usable)} tags reach 0.95 -> {out}")
    print("test precision at 0.95 (median):", float(np.median([r["test_precision"] for r in usable])) if usable else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
