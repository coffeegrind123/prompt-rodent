from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_FULL_TRAIN = (
    REPO_ROOT
    / "data"
    / "external"
    / "caption_emporium"
    / "furry-e621-safe-llama3.2-11b"
    / "train.jsonl.gz"
)
DEFAULT_SPLIT_DIR = (
    REPO_ROOT
    / "data"
    / "external"
    / "caption_emporium"
    / "t5_rewrite_splits"
)
DEFAULT_MODEL = "answerdotai/ModernBERT-base"
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "finetune" / "tag-classifier-modernbert-pilot"
DEFAULT_ANALYSIS_DIR = REPO_ROOT / "data" / "analysis"
DEFAULT_CAPTION_FIELDS = ("caption_short", "caption_medium", "caption_long")
# rodent: build_dataset.py also writes Gemini's Midjourney-style summary.
SUPPORTED_CAPTION_FIELDS = DEFAULT_CAPTION_FIELDS + ("caption_mj",)
DEFAULT_CAPTION_WEIGHTS = (0.65, 0.25, 0.10)


BOILERPLATE_PREFIX_RULES: Tuple[Tuple[str, str], ...] = (
    ("here is a detailed description of the image", ""),
    ("here is a detailed caption for the image", ""),
    ("this digital illustration features", ""),
    ("this digital illustration depicts", ""),
    ("this digital artwork features", ""),
    ("this digital artwork depicts", ""),
    ("a digital illustration of", ""),
    ("a cartoon-style illustration of", "cartoon-style"),
    ("a cartoon style illustration of", "cartoon-style"),
    ("a cartoon illustration of", "cartoon"),
    ("a cartoon depiction of", "cartoon"),
    ("a cartoon drawing of", "cartoon drawing of"),
    ("a cartoon character with", "cartoon character with"),
    ("a cartoon character likely", "cartoon character likely"),
    ("a cartoon scene featuring", "cartoon featuring"),
    ("a comic strip featuring", "comic strip featuring"),
    ("a comic strip features", "comic strip features"),
    ("a comic strip titled", "comic strip titled"),
    ("a comic featuring", "comic featuring"),
    ("a comic page featuring", "comic page featuring"),
    ("a two-panel comic featuring", "two-panel comic featuring"),
    ("a three-panel comic featuring", "three-panel comic featuring"),
    ("a four-panel comic featuring", "four-panel comic featuring"),
    ("a digital painting of", "digital painting of"),
    ("a sketch of", "sketch of"),
    ("a pencil drawing of", "pencil drawing of"),
    ("a drawing of", "drawing of"),
    ("a vibrant illustration of", "vibrant"),
    ("a whimsical illustration of", "whimsical"),
    ("a captivating illustration of", "captivating"),
    ("a striking illustration of", "striking"),
    ("a heartwarming scene of", "heartwarming"),
    ("a serene scene of", "serene"),
    ("a depiction of", ""),
    ("an illustration of", ""),
    ("an image of", ""),
    ("the image depicts", ""),
    ("the image features", ""),
    ("this image depicts", ""),
    ("this image features", ""),
)

_BOILERPLATE_PREFIX_RX: Tuple[Tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(r"^" + re.escape(prefix).replace(r"\ ", r"\s+") + r"\b", re.IGNORECASE),
        replacement,
    )
    for prefix, replacement in sorted(BOILERPLATE_PREFIX_RULES, key=lambda x: len(x[0]), reverse=True)
)


@dataclass(frozen=True)
class Row:
    source_text: str
    label_indices: Tuple[int, ...]


class MultiLabelRows(Dataset):
    def __init__(self, rows: Sequence[Row]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Row:
        return self.rows[idx]


def _canon_tag(tag: str) -> str:
    t = " ".join(str(tag or "").strip().split()).lower()
    return t.replace(" ", "_").replace("\\(", "(").replace("\\)", ")")


def _clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def strip_caption_boilerplate(text: str) -> str:
    """Remove generic caption-openers while preserving useful style/media words."""
    out = _clean_space(text)
    for rx, replacement in _BOILERPLATE_PREFIX_RX:
        m = rx.search(out)
        if not m:
            continue
        rest = out[m.end() :].lstrip(" \t,;:-")
        if replacement:
            out = f"{replacement} {rest}".strip()
        else:
            out = rest
        return _clean_space(out)
    return out


def _prepare_source_text(
    text: str,
    *,
    strip_boilerplate: bool,
    keep_task_prefix: bool,
) -> str:
    out = _clean_space(text)
    prefix = "caption_to_tags:"
    if not keep_task_prefix and out.lower().startswith(prefix):
        out = out[len(prefix) :].strip()
    if strip_boilerplate:
        out = strip_caption_boilerplate(out)
    return _clean_space(out)


def _parse_target_text(text: str) -> Set[str]:
    out: Set[str] = set()
    for raw in (text or "").split(","):
        tag = _canon_tag(raw)
        if tag:
            out.add(tag)
    return out


def _iter_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def _tags_from_categorized(raw: object) -> Set[str]:
    cats = raw
    if isinstance(raw, str):
        try:
            cats = json.loads(raw)
        except json.JSONDecodeError:
            return set()
    if not isinstance(cats, dict):
        return set()

    out: Set[str] = set()
    for vals in cats.values():
        if not isinstance(vals, list):
            continue
        for tag in vals:
            ct = _canon_tag(str(tag))
            if ct:
                out.add(ct)
    return out


def _build_label_vocab(full_train_path: Path, min_full_count: int) -> Tuple[List[str], Dict[str, int]]:
    counts: Counter[str] = Counter()
    rows = 0
    for obj in _iter_jsonl(full_train_path):
        rows += 1
        counts.update(_tags_from_categorized(obj.get("tags_ground_truth_categorized")))

    labels = [
        tag
        for tag, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if count >= min_full_count
    ]
    if not labels:
        raise RuntimeError("label vocabulary is empty")
    meta = {
        "full_train_rows": rows,
        "unique_tags_seen": len(counts),
        "min_full_count": min_full_count,
        "labels_kept": len(labels),
    }
    return labels, meta


def _parse_caption_fields(raw: str) -> Tuple[str, ...]:
    aliases = {
        "short": "caption_short",
        "medium": "caption_medium",
        "long": "caption_long",
    }
    fields: List[str] = []
    for part in str(raw or "").split(","):
        key = part.strip().lower()
        if not key:
            continue
        fields.append(aliases.get(key, key))
    if not fields:
        raise ValueError("caption field list is empty")
    bad = [f for f in fields if f not in SUPPORTED_CAPTION_FIELDS]
    if bad:
        raise ValueError(f"unsupported caption fields: {bad}")
    return tuple(fields)


def _parse_caption_weights(raw: str, fields: Sequence[str]) -> Tuple[float, ...]:
    vals = [float(x.strip()) for x in str(raw or "").split(",") if x.strip()]
    if len(vals) != len(fields):
        raise ValueError("caption weight count must match caption field count")
    if any(v < 0 for v in vals) or sum(vals) <= 0:
        raise ValueError("caption weights must be non-negative and sum to a positive value")
    total = sum(vals)
    return tuple(v / total for v in vals)


def _choose_caption(obj: Dict[str, object], fields: Sequence[str], weights: Sequence[float], rng: random.Random) -> str:
    available: List[Tuple[str, float]] = []
    for field, weight in zip(fields, weights):
        text = _clean_space(str(obj.get(field) or ""))
        if text:
            available.append((text, float(weight)))
    if not available:
        return ""
    total = sum(max(0.0, w) for _, w in available)
    if total <= 0:
        return available[0][0]
    pick = rng.random() * total
    upto = 0.0
    for text, weight in available:
        upto += max(0.0, weight)
        if pick <= upto:
            return text
    return available[-1][0]


def _read_split_ids(path: Path, *, limit: int = 0) -> Set[int]:
    ids: Set[int] = set()
    for obj in _iter_jsonl(path):
        if limit > 0 and len(ids) >= limit:
            break
        try:
            ids.add(int(obj.get("id")))
        except (TypeError, ValueError):
            continue
    return ids


def _read_split_rows(
    path: Path,
    label_to_idx: Dict[str, int],
    *,
    limit: int,
    seed: int,
    strip_boilerplate: bool,
    keep_task_prefix: bool,
) -> List[Row]:
    raw_rows: List[Tuple[str, Tuple[int, ...]]] = []
    for obj in _iter_jsonl(path):
        source_text = _prepare_source_text(
            str(obj.get("source_text", "") or ""),
            strip_boilerplate=strip_boilerplate,
            keep_task_prefix=keep_task_prefix,
        )
        target_text = str(obj.get("target_text", "") or "").strip()
        if not source_text or not target_text:
            continue
        label_indices = sorted(
            label_to_idx[tag]
            for tag in _parse_target_text(target_text)
            if tag in label_to_idx
        )
        if not label_indices:
            continue
        raw_rows.append((source_text, tuple(label_indices)))

    if limit > 0 and len(raw_rows) > limit:
        rng = random.Random(seed)
        rng.shuffle(raw_rows)
        raw_rows = raw_rows[:limit]
    return [Row(source, indices) for source, indices in raw_rows]


def _read_full_rows(
    path: Path,
    label_to_idx: Dict[str, int],
    *,
    limit: int,
    seed: int,
    caption_fields: Sequence[str],
    caption_weights: Sequence[float],
    strip_boilerplate: bool,
    exclude_ids: Set[int],
) -> List[Row]:
    rng = random.Random(seed)
    raw_rows: List[Tuple[str, Tuple[int, ...]]] = []
    # rodent: with a limit, keep a reservoir sample while reading, so memory is
    # bounded by the limit rather than by the file (millions of posts).
    seen = 0
    for obj in _iter_jsonl(path):
        try:
            obj_id = int(obj.get("id"))
        except (TypeError, ValueError):
            obj_id = -1
        if obj_id in exclude_ids:
            continue
        source_text = _prepare_source_text(
            _choose_caption(obj, caption_fields, caption_weights, rng),
            strip_boilerplate=strip_boilerplate,
            keep_task_prefix=False,
        )
        labels = _tags_from_categorized(obj.get("tags_ground_truth_categorized"))
        label_indices = sorted(label_to_idx[tag] for tag in labels if tag in label_to_idx)
        if not source_text or not label_indices:
            continue
        seen += 1
        if limit > 0 and len(raw_rows) >= limit:
            j = rng.randrange(seen)
            if j < limit:
                raw_rows[j] = (source_text, tuple(label_indices))
            continue
        raw_rows.append((source_text, tuple(label_indices)))

    if limit > 0 and len(raw_rows) > limit:
        rng.shuffle(raw_rows)
        raw_rows = raw_rows[:limit]
    return [Row(source, indices) for source, indices in raw_rows]


def _count_label_positives(rows: Sequence[Row], num_labels: int) -> np.ndarray:
    counts = np.zeros(num_labels, dtype=np.int64)
    for row in rows:
        for idx in row.label_indices:
            counts[idx] += 1
    return counts


def _make_collate(tokenizer, num_labels: int, max_length: int):
    def _collate(batch: Sequence[Row]) -> Dict[str, torch.Tensor]:
        texts = [row.source_text for row in batch]
        tok = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        labels = torch.zeros((len(batch), num_labels), dtype=torch.float32)
        for i, row in enumerate(batch):
            if row.label_indices:
                labels[i, list(row.label_indices)] = 1.0
        tok["labels"] = labels
        return tok

    return _collate


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def _micro_metrics(pred: np.ndarray, gold: np.ndarray) -> Dict[str, float]:
    tp = int(np.logical_and(pred, gold).sum())
    fp = int(np.logical_and(pred, np.logical_not(gold)).sum())
    fn = int(np.logical_and(np.logical_not(pred), gold).sum())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _topk_metrics(probs: np.ndarray, gold: np.ndarray, ks: Sequence[int]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    n, num_labels = probs.shape
    gold_counts = gold.sum(axis=1)
    for k in ks:
        kk = min(max(1, int(k)), num_labels)
        top_idx = np.argpartition(-probs, kk - 1, axis=1)[:, :kk]
        hits = 0
        pred_total = n * kk
        for i in range(n):
            hits += int(gold[i, top_idx[i]].sum())
        recall_vals = []
        for i in range(n):
            recall_vals.append(_safe_div(float(gold[i, top_idx[i]].sum()), float(gold_counts[i])))
        precision = _safe_div(hits, pred_total)
        recall = float(np.mean(recall_vals)) if recall_vals else 0.0
        rows.append(
            {
                "k": kk,
                "precision": precision,
                "macro_sample_recall": recall,
                "hits": hits,
            }
        )
    return rows


def _threshold_grid() -> np.ndarray:
    return np.asarray(
        [0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60],
        dtype=np.float32,
    )


def _tune_thresholds(
    val_probs: np.ndarray,
    val_gold: np.ndarray,
    train_pos: np.ndarray,
    default_threshold: float,
) -> np.ndarray:
    thresholds = np.full(val_probs.shape[1], float(default_threshold), dtype=np.float32)
    grid = _threshold_grid()
    val_pos = val_gold.sum(axis=0)
    for j in range(val_probs.shape[1]):
        if train_pos[j] <= 0 or val_pos[j] <= 0:
            continue
        best_t = float(default_threshold)
        best_f1 = -1.0
        y = val_gold[:, j]
        p = val_probs[:, j]
        for t in grid:
            pred = p >= t
            tp = int(np.logical_and(pred, y).sum())
            fp = int(np.logical_and(pred, np.logical_not(y)).sum())
            fn = int(np.logical_and(np.logical_not(pred), y).sum())
            precision = _safe_div(tp, tp + fp)
            recall = _safe_div(tp, tp + fn)
            f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        thresholds[j] = best_t
    return thresholds


def _per_tag_metrics(
    labels: Sequence[str],
    probs: np.ndarray,
    gold: np.ndarray,
    thresholds: np.ndarray,
    train_pos: np.ndarray,
    val_pos: np.ndarray,
) -> List[Dict[str, object]]:
    pred = probs >= thresholds.reshape(1, -1)
    rows: List[Dict[str, object]] = []
    for j, tag in enumerate(labels):
        y = gold[:, j]
        p = pred[:, j]
        tp = int(np.logical_and(p, y).sum())
        fp = int(np.logical_and(p, np.logical_not(y)).sum())
        fn = int(np.logical_and(np.logical_not(p), y).sum())
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        rows.append(
            {
                "tag": tag,
                "train_pos": int(train_pos[j]),
                "val_pos": int(val_pos[j]),
                "test_pos": int(y.sum()),
                "threshold": float(thresholds[j]),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "mean_prob_positive": float(probs[y, j].mean()) if y.any() else "",
                "mean_prob_negative": float(probs[np.logical_not(y), j].mean()) if (~y).any() else "",
            }
        )
    return rows


def _bucket_rows(per_tag_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    buckets = [
        ("train_pos_0", lambda n: n == 0),
        ("train_pos_1_9", lambda n: 1 <= n <= 9),
        ("train_pos_10_49", lambda n: 10 <= n <= 49),
        ("train_pos_50_199", lambda n: 50 <= n <= 199),
        ("train_pos_200_999", lambda n: 200 <= n <= 999),
        ("train_pos_1000_plus", lambda n: n >= 1000),
    ]
    out: List[Dict[str, object]] = []
    for name, pred_fn in buckets:
        rows = [r for r in per_tag_rows if pred_fn(int(r["train_pos"]))]
        tp = sum(int(r["tp"]) for r in rows)
        fp = sum(int(r["fp"]) for r in rows)
        fn = sum(int(r["fn"]) for r in rows)
        test_pos = sum(int(r["test_pos"]) for r in rows)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        out.append(
            {
                "bucket": name,
                "n_labels": len(rows),
                "test_pos": test_pos,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return out


def _write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_parts: List[np.ndarray] = []
    labels_parts: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            probs_parts.append(torch.sigmoid(logits).float().cpu().numpy())
            labels_parts.append(labels.bool().numpy())
    return np.vstack(probs_parts), np.vstack(labels_parts)


def _quick_eval_summary(model, loader: Optional[DataLoader], device: torch.device, use_amp: bool) -> Optional[Dict[str, object]]:
    if loader is None:
        return None
    probs, gold = _evaluate(model, loader, device, use_amp=use_amp)
    pred = probs >= 0.5
    return {
        "micro_at_0_5": _micro_metrics(pred, gold),
        "topk": _topk_metrics(probs, gold, ks=[20, 40, 80, 120]),
    }


def _write_progress(path: Optional[Path], payload: Dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _checkpoint_sort_key(path: Path) -> int:
    m = re.search(r"checkpoint-step-(\d+)$", path.name)
    return int(m.group(1)) if m else -1


def _prune_checkpoints(out_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    checkpoints = sorted(
        [p for p in out_dir.glob("checkpoint-step-*") if p.is_dir()],
        key=_checkpoint_sort_key,
    )
    for old in checkpoints[:-keep_last]:
        shutil.rmtree(old, ignore_errors=True)


def _save_checkpoint(
    out_dir: Path,
    *,
    model,
    tokenizer,
    optimizer,
    scheduler,
    scaler,
    labels: Sequence[str],
    global_step: int,
    batches_seen: int,
    epoch_idx: int,
    running_loss: float,
    keep_last: int,
) -> Path:
    ckpt_dir = out_dir / f"checkpoint-step-{global_step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    (ckpt_dir / "labels.json").write_text(json.dumps(list(labels), ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(
        {
            "global_step": global_step,
            "batches_seen": batches_seen,
            "epoch_idx": epoch_idx,
            "running_loss": running_loss,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
        },
        ckpt_dir / "training_state.pt",
    )
    (out_dir / "latest_checkpoint.txt").write_text(str(ckpt_dir), encoding="utf-8")
    _prune_checkpoints(out_dir, keep_last=keep_last)
    return ckpt_dir


def _load_training_state(ckpt_dir: Path) -> Dict[str, object]:
    state_path = ckpt_dir / "training_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"missing checkpoint state: {state_path}")
    return torch.load(state_path, map_location="cpu")


def _write_report(path: Path, payload: Dict[str, object], per_tag_rows: Sequence[Dict[str, object]]) -> None:
    best = sorted(
        [r for r in per_tag_rows if int(r["test_pos"]) >= 5],
        key=lambda r: (float(r["f1"]), int(r["test_pos"])),
        reverse=True,
    )[:20]
    worst = sorted(
        [r for r in per_tag_rows if int(r["test_pos"]) >= 5],
        key=lambda r: (float(r["f1"]), -int(r["test_pos"])),
    )[:20]
    common_missed = sorted(
        [r for r in per_tag_rows if int(r["test_pos"]) >= 10],
        key=lambda r: (int(r["fn"]), int(r["test_pos"])),
        reverse=True,
    )[:20]
    lines = [
        "# Tag Classifier Pilot Report",
        "",
        f"Generated: {payload['meta']['timestamp']}",
        f"Model: `{payload['meta']['model_name_or_path']}`",
        f"Labels: {payload['meta']['num_labels']}",
        f"Train rows: {payload['meta']['rows']['train']}",
        f"Validation rows: {payload['meta']['rows']['val']}",
        f"Test rows: {payload['meta']['rows']['test']}",
        "",
        "## Overall",
        "",
        "Thresholded test metrics:",
        "",
        f"- Precision: {payload['test_thresholded']['precision']:.4f}",
        f"- Recall: {payload['test_thresholded']['recall']:.4f}",
        f"- F1: {payload['test_thresholded']['f1']:.4f}",
        f"- TP/FP/FN: {payload['test_thresholded']['tp']} / {payload['test_thresholded']['fp']} / {payload['test_thresholded']['fn']}",
        "",
        "Top-k candidate behavior:",
        "",
    ]
    for row in payload["test_topk"]:
        lines.append(
            f"- top-{row['k']}: precision={row['precision']:.4f}, "
            f"macro_sample_recall={row['macro_sample_recall']:.4f}, hits={row['hits']}"
        )
    lines.extend(["", "## Buckets", ""])
    for row in payload["train_positive_buckets"]:
        lines.append(
            f"- {row['bucket']}: labels={row['n_labels']}, test_pos={row['test_pos']}, "
            f"P={row['precision']:.4f}, R={row['recall']:.4f}, F1={row['f1']:.4f}"
        )
    lines.extend(["", "## Best Tags", ""])
    for r in best:
        lines.append(
            f"- `{r['tag']}` train={r['train_pos']} test={r['test_pos']} "
            f"P={float(r['precision']):.3f} R={float(r['recall']):.3f} F1={float(r['f1']):.3f}"
        )
    lines.extend(["", "## Weak Tags With Test Support", ""])
    for r in worst:
        lines.append(
            f"- `{r['tag']}` train={r['train_pos']} test={r['test_pos']} "
            f"P={float(r['precision']):.3f} R={float(r['recall']):.3f} F1={float(r['f1']):.3f}"
        )
    lines.extend(["", "## Most Missed Tags", ""])
    for r in common_missed:
        lines.append(
            f"- `{r['tag']}` train={r['train_pos']} test={r['test_pos']} "
            f"tp={r['tp']} fn={r['fn']} fp={r['fp']} threshold={float(r['threshold']):.3f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _init_head_rows(model, source_dir: Path, labels: Sequence[str]) -> int:
    """rodent: copy classifier weight/bias rows for shared labels from source_dir."""
    from safetensors.torch import load_file

    src_labels = [_canon_tag(str(x)) for x in json.loads((source_dir / "labels.json").read_text(encoding="utf-8"))]
    src_index = {t: i for i, t in enumerate(src_labels)}
    state = load_file(str(source_dir / "model.safetensors"))
    weight, bias = state["classifier.weight"], state["classifier.bias"]
    copied = 0
    with torch.no_grad():
        for j, tag in enumerate(labels):
            i = src_index.get(tag)
            if i is None:
                continue
            model.classifier.weight[j].copy_(weight[i].to(model.classifier.weight.dtype))
            model.classifier.bias[j].copy_(bias[i].to(model.classifier.bias.dtype))
            copied += 1
    return copied


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a ModernBERT multi-label tag classifier pilot.")
    ap.add_argument("--full-train", type=Path, default=DEFAULT_FULL_TRAIN)
    ap.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--model-name-or-path", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    ap.add_argument("--min-full-count", type=int, default=1)
    ap.add_argument("--train-source", choices=["split", "full"], default="split")
    ap.add_argument("--caption-fields", type=str, default=",".join(DEFAULT_CAPTION_FIELDS))
    ap.add_argument(
        "--caption-field-weights",
        type=str,
        default=",".join(str(x) for x in DEFAULT_CAPTION_WEIGHTS),
    )
    ap.add_argument("--strip-caption-boilerplate", action="store_true", default=False)
    ap.add_argument("--keep-task-prefix", action="store_true", default=False)
    ap.add_argument("--exclude-eval-ids-from-full-train", action="store_true", default=True)
    ap.add_argument("--include-eval-ids-in-full-train", dest="exclude_eval_ids_from_full_train", action="store_false")
    ap.add_argument("--max-train-samples", type=int, default=60000)
    ap.add_argument("--max-val-samples", type=int, default=3000)
    ap.add_argument("--max-test-samples", type=int, default=3000)
    ap.add_argument("--source-max-len", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--pos-weight-cap", type=float, default=30.0)
    ap.add_argument("--default-threshold", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--local-files-only", action="store_true", default=False)
    ap.add_argument("--checkpoint-every-steps", type=int, default=0)
    ap.add_argument("--keep-last-checkpoints", type=int, default=2)
    ap.add_argument("--resume-from-checkpoint", type=Path, default=None)
    ap.add_argument("--progress-path", type=Path, default=None)
    ap.add_argument("--quick-eval-every-steps", type=int, default=0)
    ap.add_argument("--quick-eval-samples", type=int, default=300)
    # rodent: start the classification head from a trained classifier's rows for
    # every label both vocabularies share (the encoder comes from
    # --model-name-or-path, which may be that same classifier). New labels
    # keep their fresh initialisation.
    ap.add_argument("--init-head-from", type=Path, default=None)
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    full_train = args.full_train if args.full_train.is_absolute() else (REPO_ROOT / args.full_train).resolve()
    split_dir = args.split_dir if args.split_dir.is_absolute() else (REPO_ROOT / args.split_dir).resolve()
    out_dir = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir).resolve()
    analysis_dir = args.analysis_dir if args.analysis_dir.is_absolute() else (REPO_ROOT / args.analysis_dir).resolve()
    progress_path = (
        args.progress_path
        if args.progress_path and args.progress_path.is_absolute()
        else ((REPO_ROOT / args.progress_path).resolve() if args.progress_path else out_dir / "training_progress.json")
    )
    resume_from = (
        args.resume_from_checkpoint
        if args.resume_from_checkpoint and args.resume_from_checkpoint.is_absolute()
        else ((REPO_ROOT / args.resume_from_checkpoint).resolve() if args.resume_from_checkpoint else None)
    )
    caption_fields = _parse_caption_fields(args.caption_fields)
    caption_weights = _parse_caption_weights(args.caption_field_weights, caption_fields)
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this pilot; use .venv-gpu with a CUDA PyTorch build")
    device = torch.device("cuda")

    print("Building label vocabulary from full training dump...")
    labels, vocab_meta = _build_label_vocab(full_train, min_full_count=max(1, args.min_full_count))
    label_to_idx = {tag: i for i, tag in enumerate(labels)}
    num_labels = len(labels)
    print(f"Label vocabulary: {num_labels} labels ({vocab_meta})")

    print("Loading split rows...")
    val_rows = _read_split_rows(
        split_dir / "val.jsonl",
        label_to_idx,
        limit=max(0, args.max_val_samples),
        seed=args.seed,
        strip_boilerplate=bool(args.strip_caption_boilerplate),
        keep_task_prefix=bool(args.keep_task_prefix),
    )
    test_rows = _read_split_rows(
        split_dir / "test.jsonl",
        label_to_idx,
        limit=max(0, args.max_test_samples),
        seed=args.seed,
        strip_boilerplate=bool(args.strip_caption_boilerplate),
        keep_task_prefix=bool(args.keep_task_prefix),
    )
    if args.train_source == "full":
        exclude_ids: Set[int] = set()
        if args.exclude_eval_ids_from_full_train:
            exclude_ids |= _read_split_ids(split_dir / "val.jsonl")
            exclude_ids |= _read_split_ids(split_dir / "test.jsonl")
        print(
            "Loading full-dump train rows "
            f"(caption_fields={caption_fields}, weights={caption_weights}, exclude_eval_ids={len(exclude_ids)})..."
        )
        train_rows = _read_full_rows(
            full_train,
            label_to_idx,
            limit=max(0, args.max_train_samples),
            seed=args.seed,
            caption_fields=caption_fields,
            caption_weights=caption_weights,
            strip_boilerplate=bool(args.strip_caption_boilerplate),
            exclude_ids=exclude_ids,
        )
    else:
        train_rows = _read_split_rows(
            split_dir / "train.jsonl",
            label_to_idx,
            limit=max(0, args.max_train_samples),
            seed=args.seed,
            strip_boilerplate=bool(args.strip_caption_boilerplate),
            keep_task_prefix=bool(args.keep_task_prefix),
        )
    random.Random(args.seed).shuffle(train_rows)
    print(f"Rows: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    train_pos = _count_label_positives(train_rows, num_labels)
    val_pos = _count_label_positives(val_rows, num_labels)
    zero_train_labels = int((train_pos == 0).sum())
    print(f"Labels with zero positives in pilot train subset: {zero_train_labels}/{num_labels}")

    neg = max(1, len(train_rows)) - train_pos
    pos_safe = np.maximum(train_pos, 1)
    pos_weight_np = np.minimum(neg / pos_safe, float(args.pos_weight_cap)).astype(np.float32)
    pos_weight_np[train_pos == 0] = 1.0
    pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32, device=device)

    model_source = str(resume_from) if resume_from else args.model_name_or_path
    print(f"Loading tokenizer/model: {model_source}")
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=args.local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=num_labels,
        problem_type="multi_label_classification",
        ignore_mismatched_sizes=True,
        local_files_only=args.local_files_only,
    )
    # rodent: transformers 5 keeps the checkpoint's dtype (the published
    # classifier is fp16); the AMP loop needs fp32 master weights.
    model.float()
    if args.init_head_from and not resume_from:
        copied = _init_head_rows(model, args.init_head_from, labels)
        print(f"Head rows copied from {args.init_head_from}: {copied}/{num_labels}")
    model.to(device)

    collate = _make_collate(tokenizer, num_labels, max_length=max(16, args.source_max_len))
    train_loader = DataLoader(
        MultiLabelRows(train_rows),
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=max(0, args.num_workers),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        MultiLabelRows(val_rows),
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=max(0, args.num_workers),
        collate_fn=collate,
    )
    test_loader = DataLoader(
        MultiLabelRows(test_rows),
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=max(0, args.num_workers),
        collate_fn=collate,
    )
    quick_val_loader = None
    if args.quick_eval_every_steps > 0 and args.quick_eval_samples > 0:
        quick_val_loader = DataLoader(
            MultiLabelRows(val_rows[: max(1, args.quick_eval_samples)]),
            batch_size=max(1, args.batch_size),
            shuffle=False,
            num_workers=max(0, args.num_workers),
            collate_fn=collate,
        )

    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_steps = max(1, int(math.ceil(float(args.epochs) * steps_per_epoch)))
    warmup_steps = int(total_steps * max(0.0, args.warmup_ratio))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.fp16))
    resume_state: Dict[str, object] = {}
    if resume_from:
        print(f"Loading training state from checkpoint: {resume_from}")
        resume_state = _load_training_state(resume_from)
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        if resume_state.get("scaler") is not None:
            scaler.load_state_dict(resume_state["scaler"])

    print(
        f"Training: epochs={args.epochs} total_steps={total_steps} batch={args.batch_size} "
        f"grad_accum={args.grad_accum} lr={args.lr}"
    )
    train_start = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = int(resume_state.get("global_step", 0) or 0)
    running_loss = float(resume_state.get("running_loss", 0.0) or 0.0)
    max_batches = int(math.ceil(float(args.epochs) * len(train_loader)))
    resume_batches_seen = int(resume_state.get("batches_seen", 0) or 0)
    batches_seen = 0
    epoch_idx = 0
    last_quick_eval: Optional[Dict[str, object]] = None
    _write_progress(
        progress_path,
        {
            "status": "running",
            "timestamp": datetime.now().isoformat(),
            "global_step": global_step,
            "total_steps": total_steps,
            "batches_seen": resume_batches_seen,
            "max_batches": max_batches,
            "epoch_idx": epoch_idx,
            "output_dir": str(out_dir),
            "resume_from_checkpoint": str(resume_from) if resume_from else "",
        },
    )
    while global_step < total_steps and batches_seen < max_batches:
        epoch_idx += 1
        for batch in train_loader:
            batches_seen += 1
            if batches_seen <= resume_batches_seen:
                continue
            labels_t = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=bool(args.fp16)):
                logits = model(**batch).logits
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    labels_t,
                    pos_weight=pos_weight,
                    reduction="mean",
                )
                loss = loss / max(1, args.grad_accum)
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().cpu()) * max(1, args.grad_accum)
            if batches_seen % max(1, args.grad_accum) == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step == 1 or global_step % 100 == 0:
                    elapsed = time.perf_counter() - train_start
                    avg_loss = running_loss / max(1, batches_seen)
                    print(
                        f"step {global_step}/{total_steps} "
                        f"epoch {epoch_idx} "
                        f"batch {batches_seen}/{max_batches} "
                        f"loss={avg_loss:.4f} elapsed_min={elapsed / 60:.1f}"
                    )
                    _write_progress(
                        progress_path,
                        {
                            "status": "running",
                            "timestamp": datetime.now().isoformat(),
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "batches_seen": batches_seen,
                            "max_batches": max_batches,
                            "epoch_idx": epoch_idx,
                            "avg_loss": avg_loss,
                            "elapsed_sec": elapsed,
                            "output_dir": str(out_dir),
                            "last_quick_eval": last_quick_eval,
                        },
                    )
                if args.quick_eval_every_steps > 0 and global_step % max(1, args.quick_eval_every_steps) == 0:
                    last_quick_eval = _quick_eval_summary(
                        model,
                        quick_val_loader,
                        device,
                        use_amp=bool(args.fp16),
                    )
                    model.train()
                    _write_progress(
                        progress_path,
                        {
                            "status": "running",
                            "timestamp": datetime.now().isoformat(),
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "batches_seen": batches_seen,
                            "max_batches": max_batches,
                            "epoch_idx": epoch_idx,
                            "avg_loss": running_loss / max(1, batches_seen),
                            "elapsed_sec": time.perf_counter() - train_start,
                            "output_dir": str(out_dir),
                            "last_quick_eval": last_quick_eval,
                        },
                    )
                if args.checkpoint_every_steps > 0 and global_step % max(1, args.checkpoint_every_steps) == 0:
                    ckpt_dir = _save_checkpoint(
                        out_dir,
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        labels=labels,
                        global_step=global_step,
                        batches_seen=batches_seen,
                        epoch_idx=epoch_idx,
                        running_loss=running_loss,
                        keep_last=max(1, args.keep_last_checkpoints),
                    )
                    print(f"saved checkpoint: {ckpt_dir}")
                if global_step >= total_steps:
                    break
            if batches_seen >= max_batches:
                break
    if batches_seen % max(1, args.grad_accum):
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
    if args.checkpoint_every_steps > 0:
        ckpt_dir = _save_checkpoint(
            out_dir,
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            labels=labels,
            global_step=global_step,
            batches_seen=batches_seen,
            epoch_idx=epoch_idx,
            running_loss=running_loss,
            keep_last=max(1, args.keep_last_checkpoints),
        )
        print(f"saved final training checkpoint: {ckpt_dir}")
    train_sec = time.perf_counter() - train_start

    print("Saving model...")
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Evaluating validation/test...")
    val_probs, val_gold = _evaluate(model, val_loader, device, use_amp=bool(args.fp16))
    test_probs, test_gold = _evaluate(model, test_loader, device, use_amp=bool(args.fp16))
    thresholds = _tune_thresholds(val_probs, val_gold, train_pos, default_threshold=args.default_threshold)
    test_pred = test_probs >= thresholds.reshape(1, -1)
    test_thresholded = _micro_metrics(test_pred, test_gold)
    test_topk = _topk_metrics(test_probs, test_gold, ks=[20, 40, 80, 120])

    per_tag_rows = _per_tag_metrics(labels, test_probs, test_gold, thresholds, train_pos, val_pos)
    bucket_rows = _bucket_rows(per_tag_rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = analysis_dir / f"tag_classifier_modernbert_pilot_{stamp}"
    per_tag_csv = base.with_name(base.name + "_per_tag.csv")
    bucket_csv = base.with_name(base.name + "_buckets.csv")
    report_md = base.with_name(base.name + "_report.md")
    metrics_json = base.with_name(base.name + ".json")

    payload: Dict[str, object] = {
        "meta": {
            "timestamp": datetime.now().isoformat(),
            "model_name_or_path": args.model_name_or_path,
            "output_dir": str(out_dir),
            "num_labels": num_labels,
            "vocab_meta": vocab_meta,
            "zero_train_labels": zero_train_labels,
            "rows": {
                "train": len(train_rows),
                "val": len(val_rows),
                "test": len(test_rows),
            },
            "hyperparameters": {
                "train_source": args.train_source,
                "caption_fields": list(caption_fields),
                "caption_field_weights": list(caption_weights),
                "strip_caption_boilerplate": args.strip_caption_boilerplate,
                "keep_task_prefix": args.keep_task_prefix,
                "source_max_len": args.source_max_len,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "pos_weight_cap": args.pos_weight_cap,
                "default_threshold": args.default_threshold,
                "fp16": args.fp16,
                "seed": args.seed,
                "checkpoint_every_steps": args.checkpoint_every_steps,
                "quick_eval_every_steps": args.quick_eval_every_steps,
                "quick_eval_samples": args.quick_eval_samples,
            },
            "runtime": {
                "train_sec": train_sec,
                "total_steps": total_steps,
                "actual_steps": global_step,
                "batches_seen": batches_seen,
                "steps_per_sec": _safe_div(global_step, train_sec),
                "gpu": torch.cuda.get_device_name(0),
            },
        },
        "test_thresholded": test_thresholded,
        "test_topk": test_topk,
        "last_quick_eval": last_quick_eval,
        "train_positive_buckets": bucket_rows,
        "paths": {
            "metrics_json": str(metrics_json),
            "per_tag_csv": str(per_tag_csv),
            "bucket_csv": str(bucket_csv),
            "report_md": str(report_md),
            "progress_json": str(progress_path) if progress_path else "",
        },
    }
    metrics_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(per_tag_csv, per_tag_rows)
    _write_csv(bucket_csv, bucket_rows)
    _write_report(report_md, payload, per_tag_rows)

    print(
        "test thresholded: "
        f"P={test_thresholded['precision']:.4f} "
        f"R={test_thresholded['recall']:.4f} "
        f"F1={test_thresholded['f1']:.4f}"
    )
    for row in test_topk:
        print(
            f"top-{row['k']}: P={row['precision']:.4f} "
            f"macro_sample_recall={row['macro_sample_recall']:.4f}"
        )
    _write_progress(
        progress_path,
        {
            "status": "complete",
            "timestamp": datetime.now().isoformat(),
            "global_step": global_step,
            "total_steps": total_steps,
            "batches_seen": batches_seen,
            "max_batches": max_batches,
            "epoch_idx": epoch_idx,
            "elapsed_sec": train_sec,
            "output_dir": str(out_dir),
            "metrics_json": str(metrics_json),
            "report_md": str(report_md),
            "per_tag_csv": str(per_tag_csv),
            "last_quick_eval": last_quick_eval,
        },
    )
    print(f"Saved metrics: {metrics_json}")
    print(f"Saved report:  {report_md}")
    print(f"Saved per-tag: {per_tag_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
