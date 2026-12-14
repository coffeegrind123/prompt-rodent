"""Prompt Squirrel RAG's pipeline, headless, with its SFW filter left out.

A port of `rag_pipeline_ui` from FoodDesert/Prompt_Squirrel_RAG's app.py
(Apache-2.0) without the Gradio UI. Stages, in the Space's order and with its
default settings:

  preprocess    short comma/period-separated items and exact tag/alias n-grams
  stage 1       concurrently: T5 rewrite, LLM structural tags, classifier
  retrieval     FastText + TF-IDF/SVD candidates for the rewrite phrases,
                plus the classifier's top candidates
  selection     LLM picks candidate indices (closed set)
  implications  e621 implication expansion

What the Space does and this does not:
  - allow_nsfw_tags is True everywhere;
  - no corporate_excluded_tags.csv, no hard-block regexes, no
    word_rating_probabilities filter;
  - no ranked group display: the answer is every selected tag, in the order
    the stages produced them (the Space's "Suggested Prompt" shows the same
    set, reordered by its display rows).
"""
from __future__ import annotations

import contextvars
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from psq_rag.llm.propose import llm_propose_tags
from psq_rag.llm.rewrite_local_t5 import local_t5_rewrite_prompt
from psq_rag.llm.select import SELECT_VARIANT_OVERRIDE, llm_infer_structural_tags, llm_select_indices
from psq_rag.pipeline.preproc import extract_exact_tag_query_phrases, extract_user_provided_tags_upto_3_words
from psq_rag.retrieval.psq_retrieval import Candidate, _norm_tag_for_lookup, psq_candidates_from_rewrite_phrases
from psq_rag.retrieval.state import (
    expand_tags_via_implications,
    get_alias2tags,
    get_tag_counts,
    get_tag_type_name,
)

ALLOW_NSFW = True

# The Space's defaults (app.py module globals and env fallbacks).
T5_REWRITE_PROMPT_PREFIX = "The image showcases "
MIN_TAG_COUNT = int(os.environ.get("PSQ_MIN_TAG_COUNT", "100"))
RETRIEVAL_GLOBAL_K = 300
RETRIEVAL_PER_PHRASE_K = 10
RETRIEVAL_PER_PHRASE_FINAL_K = 1
RETRIEVAL_EXACT_NGRAM_MAX = 2
SELECTION_MODE = "chunked_map_union"
SELECTION_CHUNK_SIZE = 60
SELECTION_PER_PHRASE_K = 2
# "auto": the lenient selection prompt (states or strongly implies, with the
# DeepSeek contract) for explicit text, upstream's strict one otherwise. The
# lenient prompt raised NSFW-tag recall but cost SFW precision (n30 F1
# 0.728 -> 0.666). Explicit means the classifier auto-added an NSFW-list tag at
# its calibrated precision: true for 91% of the explicit dev posts, 2 of 30 n30
# sentences. Other values ("implied", "explicit") fix the prompt for every request.
SELECT_PROMPT_MODE = (os.environ.get("PSQ_SELECT_PROMPT_VARIANT", "auto") or "auto").strip().lower()


def selection_variant(cls_auto: List[str]) -> str:
    if SELECT_PROMPT_MODE != "auto":
        return SELECT_PROMPT_MODE
    return "implied" if set(cls_auto) & nsfw_tags() else "explicit"
TIMEOUT_REWRITE_S = 45.0
TIMEOUT_STRUCT_S = 45.0
TIMEOUT_CLASSIFIER_S = 60.0
CLASSIFIER_AUTO_PRECISION = float(os.environ.get("PSQ_TAG_CLASSIFIER_AUTO_PRECISION", "0.95"))
# A separate (lower) auto-add precision target for tags on the NSFW list.
# Captions leave out much of what an explicit image shows (nude, butt, nipples),
# so selection rejects those tags as unstated; the calibrated classifier can
# add them at a known precision instead. 0: the general target.
# 0.90 measured best (docs/results.md, 2026-12-14): lode_nsfw50 F1
# 0.457 -> 0.468 and NSFW-tag recall 0.37 -> 0.45 with the gated selection prompt.
CLASSIFIER_AUTO_PRECISION_NSFW = float(os.environ.get("PSQ_TAG_CLASSIFIER_AUTO_PRECISION_NSFW", "0.9") or 0) \
    or CLASSIFIER_AUTO_PRECISION
CLASSIFIER_CANDIDATE_TOP_K = int(os.environ.get("PSQ_TAG_CLASSIFIER_CANDIDATE_TOP_K", "20"))
# Also offer every tag at or above this probability, up to the cap: explicit
# posts have many likely tags and safe ones few, which a fixed top-K ignores.
# 0 disables it (top-K only).
CLASSIFIER_CANDIDATE_MIN_PROB = float(os.environ.get("PSQ_TAG_CLASSIFIER_CANDIDATE_MIN_PROB", "0"))
CLASSIFIER_CANDIDATE_CAP = int(os.environ.get("PSQ_TAG_CLASSIFIER_CANDIDATE_CAP", "80"))
# After the top-K, up to this many more candidates taken only from the NSFW tag
# list, at or above NSFW_MIN_PROB. A blanket top-K 60 raised NSFW-tag recall
# 0.49 -> 0.54 on the dev set but cost as much precision, mostly through extra
# general tags; this aims the extra slots at the tags that were missing.
CLASSIFIER_EXTRA_NSFW_K = int(os.environ.get("PSQ_TAG_CLASSIFIER_EXTRA_NSFW_K", "0"))
CLASSIFIER_EXTRA_NSFW_MIN_PROB = float(os.environ.get("PSQ_TAG_CLASSIFIER_EXTRA_NSFW_MIN_PROB", "0.02"))
CLASSIFIER_MAX_LEN = 160
# Co-occurrence expansion (training/build_cooccurrence.py): offered NSFW tags
# bring the tags that nearly always come with them. Off unless a table is set.
COOC_PATH = os.environ.get("PSQ_COOC_PATH", "")
# DeepSeek's own tag proposals as candidates (psq_rag/llm/propose.py). Off
# unless set: one more DeepSeek call per sentence.
LLM_PROPOSE = os.environ.get("PSQ_LLM_PROPOSE", "") == "1"
TIMEOUT_PROPOSE_S = 45.0
COOC_MAX_ADDED = int(os.environ.get("PSQ_COOC_MAX_ADDED", "40"))
T5_MAX_NEW_TOKENS = 128
SOLO_EXCLUSIVE_BODY = ("anthro", "feral")

ASSET_DIR = Path(os.environ.get("RODENT_ASSET_DIR", "/assets/space"))
T5_DIR = Path(os.environ.get(
    "RODENT_T5_DIR", str(ASSET_DIR / "models/finetune/t5-rewrite-n30best-20260508/checkpoint-18000")))
# The prompt-rodent classifier, as fetch_assets.py lays it out next to the
# Space's files. Upstream's own (models/finetune/tag-classifier-modernbert-full
# in the Space) also works here.
CLASSIFIER_DIR = Path(os.environ.get("RODENT_CLASSIFIER_DIR", str(ASSET_DIR.parent / "model")))
DEVICE = os.environ.get("RODENT_DEVICE", "auto")


def _device():
    import torch

    if DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(DEVICE)


def _filter_min_count(tags: List[str]) -> List[str]:
    counts = get_tag_counts()
    out: List[str] = []
    for raw in tags or []:
        t = _norm_tag_for_lookup(str(raw))
        if t and t not in out and int(counts.get(t, 0) or 0) >= MIN_TAG_COUNT:
            out.append(t)
    return out


# Tags that describe nothing a still image shows, never offered or output:
# e621's "invalid" (disambiguation stubs such as eyes, slit_(disambiguation))
# and "lore" (story facts such as sibling_(lore)) categories, and meta tags
# about the file rather than the picture (animation, sound, resolution, aspect
# ratio, year, ...). Meta tags about how the image looks (sketch, monochrome,
# comic, portrait, english_text) stay. The NoobAI-era tag table holds every
# category; upstream's had no lore tags and no "animated", which the rebuilt
# retrieval then offered from words like "lively" (docs/results.md, section 7).
NON_VISUAL_TYPES = {"invalid", "lore"}
NON_VISUAL_META = re.compile(
    r"^(\d{4}|\d+:\d+|animated|.*_animation|animated_.*|webm|.*_playtime|no_sound|sound|sound_warning|.*_audio"
    r"|loop|music|voice_acted|flash|url|translated|.*_request|low_res|hi_res|absurd_res|superabsurd_res"
    r"|\d+k|widescreen|alpha_channel|thumbnail|meme|crossover|.*_\(artwork\)_.*)$")


def is_visual(tag: str) -> bool:
    kind = get_tag_type_name(tag)
    if kind in NON_VISUAL_TYPES:
        return False
    return not (kind == "meta" and NON_VISUAL_META.match(tag))


def _is_artist(tag: str) -> bool:
    return get_tag_type_name(tag) == "artist" or tag.startswith("by_")


def load_thresholds(directory: Path) -> Dict[str, float]:
    """Each label's calibrated auto-add threshold: NSFW-list tags at
    CLASSIFIER_AUTO_PRECISION_NSFW, the rest at CLASSIFIER_AUTO_PRECISION."""
    thresholds: Dict[str, float] = {}
    nsfw = nsfw_tags()
    for name in ("classifier_precision_thresholds_calibrated.csv", "precision_thresholds_calibrated.csv"):
        path = directory / name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    tag = _norm_tag_for_lookup(row["tag"])
                    target = CLASSIFIER_AUTO_PRECISION_NSFW if tag in nsfw else CLASSIFIER_AUTO_PRECISION
                    if abs(float(row["target_precision"]) - target) > 1e-6:
                        continue
                    thresholds[tag] = float(row["threshold"])
                except (KeyError, TypeError, ValueError):
                    continue
        break
    return thresholds


@lru_cache(maxsize=1)
def _classifier() -> Optional[Dict[str, Any]]:
    """The ModernBERT tag classifier, its labels and its calibrated thresholds."""
    labels_path = CLASSIFIER_DIR / "labels.json"
    if not labels_path.is_file():
        return None

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    thresholds = load_thresholds(CLASSIFIER_DIR)

    device = _device()
    labels = [_norm_tag_for_lookup(str(x)) for x in json.loads(labels_path.read_text(encoding="utf-8"))]
    tokenizer = AutoTokenizer.from_pretrained(str(CLASSIFIER_DIR), local_files_only=True)
    kwargs: Dict[str, Any] = {"local_files_only": True}
    if device.type == "cuda":
        kwargs["dtype"] = torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(str(CLASSIFIER_DIR), **kwargs)
    model.to(device).eval()
    return {"torch": torch, "tokenizer": tokenizer, "model": model, "device": device,
            "labels": labels, "thresholds": thresholds}


def classifier_probs(texts: List[str]):
    """Label probabilities as a (texts, labels) float32 array, in labels.json order."""
    import numpy as np

    bundle = _classifier()
    torch = bundle["torch"]
    with torch.no_grad():
        enc = bundle["tokenizer"]([" ".join(t.split()) for t in texts], padding=True, truncation=True,
                                  max_length=CLASSIFIER_MAX_LEN, return_tensors="pt")
        enc = {k: v.to(bundle["device"]) for k, v in enc.items()}
        return torch.sigmoid(bundle["model"](**enc).logits.float()).cpu().numpy().astype(np.float32)


def classifier_scores(texts: List[str]) -> List[List[Tuple[str, float]]]:
    """Every label's probability for each text, highest first. Used by the
    pipeline and by threshold calibration."""
    bundle = _classifier()
    if bundle is None:
        return [[] for _ in texts]
    torch = bundle["torch"]
    with torch.no_grad():
        enc = bundle["tokenizer"]([" ".join(t.split()) for t in texts], padding=True, truncation=True,
                                  max_length=CLASSIFIER_MAX_LEN, return_tensors="pt")
        enc = {k: v.to(bundle["device"]) for k, v in enc.items()}
        probs = torch.sigmoid(bundle["model"](**enc).logits.float()).cpu().tolist()
    labels = bundle["labels"]
    return [sorted(zip(labels, row), key=lambda kv: kv[1], reverse=True) for row in probs]


@lru_cache(maxsize=1)
def nsfw_tags() -> Set[str]:
    """Prompt Squirrel's own NSFW list (the one its SFW filter used)."""
    path = ASSET_DIR / "data/corporate_excluded_tags.csv"
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8", newline="") as f:
        tags = {_norm_tag_for_lookup(r["tag"]) for r in csv.DictReader(f) if r.get("tag")}
    # The list uses older e621 names for 11 tags (pussy_juice for vaginal_fluids,
    # outdoor_sex for outside_sex, ...); the classifier's labels are era names.
    table = _era_table()
    if table is not None:
        tags |= {hit["era"] for hit in map(table.lookup, list(tags)) if hit}
    return tags


@lru_cache(maxsize=1)
def _cooc_table() -> Dict[str, List[Tuple[str, float]]]:
    if not COOC_PATH:
        return {}
    data = json.loads(Path(COOC_PATH).read_text(encoding="utf-8"))
    return {_norm_tag_for_lookup(a): [(_norm_tag_for_lookup(b), float(p)) for b, p in rows]
            for a, rows in data["table"].items()}


def cooc_followers(offered: List[str], have: Set[str]) -> List[Tuple[str, float]]:
    """Tags the offered anchors bring, not offered yet, highest conditional
    probability first, at most COOC_MAX_ADDED."""
    table = _cooc_table()
    best: Dict[str, float] = {}
    for tag in offered:
        for follower, p in table.get(tag, ()):
            if follower in have or not _classifier_allowed(follower):
                continue
            best[follower] = max(best.get(follower, 0.0), p)
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:COOC_MAX_ADDED]


def _resolve_proposals(tags: List[str]) -> List[str]:
    """Proposed names as tags the database knows: aliases to their canonical
    tags, then the same count floor and artist rule as the classifier."""
    aliases = get_alias2tags()
    out: List[str] = []
    for raw in tags:
        t = _norm_tag_for_lookup(raw)
        for name in aliases.get(t) or [t]:
            name = _norm_tag_for_lookup(name)
            if name and name not in out and _classifier_allowed(name):
                out.append(name)
    return out


def _classifier_allowed(tag: str) -> bool:
    if not tag or _is_artist(tag):
        return False
    return int(get_tag_counts().get(tag, 0) or 0) >= MIN_TAG_COUNT


# "More explicit tags": the number of extra NSFW-only candidates a request asks
# for with more_explicit (POST /tags). 30 measured best for explicit-tag recall
# (dev set 0.51 -> 0.59, F1 0.515 -> about 0.50; docs/results.md, section 5).
MORE_EXPLICIT_NSFW_K = 30


def run_classifier(text: str, extra_nsfw_k: Optional[int] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bundle = _classifier()
    if bundle is None:
        return {"enabled": False, "auto_tags": [], "candidate_tags": [], "score_by_tag": {}}
    ranked = classifier_scores([text])[0]
    thresholds = bundle["thresholds"]

    auto: List[str] = []
    scores: Dict[str, float] = {}
    for tag, score in ranked:
        th = thresholds.get(tag)
        if th is None or score < th or not _classifier_allowed(tag):
            continue
        auto.append(tag)
        scores[tag] = score

    candidates: List[str] = []
    for tag, score in ranked:
        within_top_k = len(candidates) < CLASSIFIER_CANDIDATE_TOP_K
        above_min = CLASSIFIER_CANDIDATE_MIN_PROB > 0 and score >= CLASSIFIER_CANDIDATE_MIN_PROB
        if len(candidates) >= CLASSIFIER_CANDIDATE_CAP or not (within_top_k or above_min):
            break
        if tag in scores or not _classifier_allowed(tag):
            continue
        candidates.append(tag)
        scores[tag] = score
    body = {tag: score for tag, score in ranked if tag in SOLO_EXCLUSIVE_BODY}
    extra_k = CLASSIFIER_EXTRA_NSFW_K if extra_nsfw_k is None else extra_nsfw_k
    if extra_k > 0:
        nsfw, added = nsfw_tags(), 0
        for tag, score in ranked:
            if added >= extra_k or score < CLASSIFIER_EXTRA_NSFW_MIN_PROB:
                break
            if tag in scores or tag not in nsfw or not _classifier_allowed(tag):
                continue
            candidates.append(tag)
            scores[tag] = score
            added += 1

    return {"enabled": True, "auto_tags": auto, "candidate_tags": candidates, "score_by_tag": scores,
            "body_scores": body, "elapsed_s": time.perf_counter() - t0}


# The e621 era table (rodent/era.py), published with the classifier. Every
# output tag is mapped through it, so tags come out by the names NoobAI-XL
# learned whatever stage produced them, and tags its snapshot never carried
# are dropped. Missing table: tags pass through unchanged.
ERA_TABLE_PATH = os.environ.get("RODENT_ERA_TABLE") or str(CLASSIFIER_DIR / "e621_era.json.gz")


@lru_cache(maxsize=1)
def _era_table():
    from rodent.era import EraTable

    return EraTable(ERA_TABLE_PATH) if Path(ERA_TABLE_PATH).is_file() else None


def to_era_names(tags: List[str]) -> Tuple[List[str], List[str]]:
    """(tags renamed to their era names, de-duplicated in order; tags the era
    snapshot never carried, which are dropped)."""
    table = _era_table()
    if table is None:
        return list(tags), []
    out: List[str] = []
    dropped: List[str] = []
    for t in tags:
        hit = table.lookup(t)
        if hit is None:
            dropped.append(t)
        elif hit["era"] not in out:
            out.append(hit["era"])
    return out, dropped


def _resolve_solo_body(tags: List[str], body_scores: Dict[str, float], log: Callable[[str], None]) -> List[str]:
    """One character can't be both anthro and feral. The structural stage picks
    body types from a "pick all" group and sometimes returns both for a solo
    post; no solo post in the ground truth carries both. Keep the one the
    classifier rates higher (anthro on a tie: the e621 majority)."""
    if "solo" not in tags or not all(t in tags for t in SOLO_EXCLUSIVE_BODY):
        return tags
    drop = min(SOLO_EXCLUSIVE_BODY, key=lambda t: (body_scores.get(t, 0.0), t == "anthro"))
    log(f"body: solo with {'+'.join(SOLO_EXCLUSIVE_BODY)}, dropped {drop}")
    return [t for t in tags if t != drop]


def run_rewrite(text: str, log: Callable[[str], None]) -> str:
    return local_t5_rewrite_prompt(
        f"{T5_REWRITE_PROMPT_PREFIX}{text}",
        log=log,
        model_dir=str(T5_DIR),
        num_beams=1,
        max_new_tokens=T5_MAX_NEW_TOKENS,
    )


def _selection_query(prompt: str, rewritten: str, hints: List[str]) -> str:
    lines = [f"IMAGE DESCRIPTION: {prompt.strip()}"]
    if rewritten.strip():
        lines.append(f"REWRITE PHRASES: {rewritten.strip()}")
    if hints:
        lines.append("INFERRED TAG HINTS (context only): " + ", ".join(sorted(set(hints))))
    return "\n".join(lines)


def _submit(ex: ThreadPoolExecutor, fn, *args, **kwargs):
    """Run in the pool with this request's context (its DeepSeek key)."""
    ctx = contextvars.copy_context()
    return ex.submit(ctx.run, fn, *args, **kwargs)


def warm() -> None:
    """Load every model and table now, not on the first request."""
    get_tag_counts()
    get_alias2tags()
    _era_table()
    _cooc_table()
    _classifier()
    run_rewrite("a fox", lambda _m: None)
    psq_candidates_from_rewrite_phrases(
        rewrite_phrases=["fox"], allow_nsfw_tags=ALLOW_NSFW, context_tags=[], global_k=5,
        per_phrase_k=5, per_phrase_final_k=1, min_tag_count=MIN_TAG_COUNT, verbose=False)


def run(prompt: str, *, use_llm: bool = True, more_explicit: bool = False) -> Dict[str, Any]:
    """Tags for one sentence. `use_llm=False` skips both LLM stages (for
    measuring the local parts alone): retrieval candidates are then not
    selected, and only rewrite matches, classifier and implications remain."""
    logs: List[str] = []
    log = logs.append
    timings: Dict[str, float] = {}
    t_total = time.perf_counter()
    text = (prompt or "").strip()
    if not text:
        raise ValueError("empty prompt")

    t0 = time.perf_counter()
    user_tags = _filter_min_count(extract_user_provided_tags_upto_3_words(text))
    exact = extract_exact_tag_query_phrases(
        text, get_tag_counts(), get_alias2tags(),
        min_tag_count=MIN_TAG_COUNT, max_ngram=RETRIEVAL_EXACT_NGRAM_MAX)
    timings["preprocess"] = time.perf_counter() - t0

    ex = ThreadPoolExecutor(max_workers=4)
    try:
        t0 = time.perf_counter()
        f_rewrite = _submit(ex, run_rewrite, text, log)
        f_struct = _submit(ex, llm_infer_structural_tags, text, log=log, model_override="deepseek") if use_llm else None
        f_cls = _submit(ex, run_classifier, text, MORE_EXPLICIT_NSFW_K if more_explicit else None)
        f_prop = _submit(ex, llm_propose_tags, text, log) if use_llm and LLM_PROPOSE else None
        rewritten = f_rewrite.result(timeout=TIMEOUT_REWRITE_S)
        timings["rewrite"] = time.perf_counter() - t0
        structural: List[str] = []
        if f_struct is not None:
            try:
                structural = f_struct.result(timeout=TIMEOUT_STRUCT_S) or []
            except FutureTimeoutError:
                log("structural: timed out")
            timings["structural"] = time.perf_counter() - t0
        try:
            cls = f_cls.result(timeout=TIMEOUT_CLASSIFIER_S)
        except FutureTimeoutError:
            log("classifier: timed out")
            cls = {"enabled": False, "auto_tags": [], "candidate_tags": [], "score_by_tag": {}}
        timings["classifier"] = cls.get("elapsed_s", 0.0)
        proposed: List[str] = []
        if f_prop is not None:
            try:
                proposed = f_prop.result(timeout=TIMEOUT_PROPOSE_S) or []
            except FutureTimeoutError:
                log("propose: timed out")
            timings["propose"] = time.perf_counter() - t0
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    if not rewritten:
        raise RuntimeError("rewrite: empty output")

    structural = _filter_min_count(structural)
    cls_auto = list(cls.get("auto_tags") or [])
    cls_cands = list(cls.get("candidate_tags") or [])
    cls_scores = dict(cls.get("score_by_tag") or {})

    # Retrieval over the rewrite phrases plus the user's short items and exact matches.
    t0 = time.perf_counter()
    hints = list(dict.fromkeys(user_tags + exact))
    phrases_text = rewritten + (", " + ", ".join(hints) if hints else "")
    phrases = [p.strip() for p in phrases_text.split(",") if p.strip()]
    result = psq_candidates_from_rewrite_phrases(
        rewrite_phrases=phrases,
        allow_nsfw_tags=ALLOW_NSFW,
        context_tags=list(dict.fromkeys(structural + cls_auto)),
        global_k=RETRIEVAL_GLOBAL_K,
        per_phrase_k=RETRIEVAL_PER_PHRASE_K,
        per_phrase_final_k=RETRIEVAL_PER_PHRASE_FINAL_K,
        min_tag_count=MIN_TAG_COUNT,
        verbose=False,
    )
    candidates: List[Candidate] = list(result[0] if isinstance(result, tuple) else result)
    have = {_norm_tag_for_lookup(c.tag) for c in candidates}
    counts = get_tag_counts()
    for tag in cls_cands:
        if tag in have:
            continue
        candidates.append(Candidate(tag=tag, score_combined=float(cls_scores.get(tag, 0.0)), score_fasttext=None,
                                    score_context=None, count=counts.get(tag), sources=["classifier_candidate"]))
        have.add(tag)
    proposed = _resolve_proposals(proposed)
    for tag in proposed:
        if tag in have:
            continue
        candidates.append(Candidate(tag=tag, score_combined=float(cls_scores.get(tag, 0.0)), score_fasttext=None,
                                    score_context=None, count=counts.get(tag), sources=["llm_proposal"]))
        have.add(tag)
    offered = [_norm_tag_for_lookup(c.tag) for c in candidates] + structural + cls_auto
    for tag, p in cooc_followers(offered, have | set(structural) | set(cls_auto)):
        candidates.append(Candidate(tag=tag, score_combined=p, score_fasttext=None, score_context=None,
                                    count=counts.get(tag), sources=["cooccurrence"]))
        have.add(tag)
    candidates = [c for c in candidates if is_visual(_norm_tag_for_lookup(c.tag))]
    timings["retrieval"] = time.perf_counter() - t0

    selected: List[str] = []
    variant = selection_variant(cls_auto)
    if use_llm and candidates:
        t0 = time.perf_counter()
        token = SELECT_VARIANT_OVERRIDE.set(variant)
        try:
            picked = llm_select_indices(
                query_text=_selection_query(text, rewritten, structural + cls_auto),
                candidates=candidates,
                max_pick=0,
                log=log,
                mode=SELECTION_MODE,
                chunk_size=SELECTION_CHUNK_SIZE,
                per_phrase_k=SELECTION_PER_PHRASE_K,
                model_override="deepseek",
            )
        finally:
            SELECT_VARIANT_OVERRIDE.reset(token)
        selected = _filter_min_count([candidates[i].tag for i in (picked or [])])
        timings["selection"] = time.perf_counter() - t0

    tags = list(selected)
    for t in structural + cls_auto:
        if t not in tags:
            tags.append(t)
    tags = _resolve_solo_body(tags, dict(cls.get("body_scores") or {}), log)
    direct = list(tags)

    t0 = time.perf_counter()
    _expanded, implied_only = expand_tags_via_implications(set(tags))
    implied = _filter_min_count(sorted(implied_only or []))
    for t in implied:
        if t not in tags:
            tags.append(t)
    timings["implications"] = time.perf_counter() - t0
    tags, not_era = to_era_names([t for t in tags if is_visual(t)])
    timings["total"] = time.perf_counter() - t_total

    return {
        "tags": tags,
        "stages": {
            "user_items": user_tags,
            "exact": exact,
            "rewrite": rewritten,
            "structural": structural,
            "classifier_auto": cls_auto,
            "classifier_candidates": cls_cands,
            "select_prompt": variant,
            "proposed": proposed,
            "candidates": len(candidates),
            # Every tag offered to selection, so a missed tag can be traced to
            # "never proposed" or "proposed, not selected".
            "candidate_tags": [_norm_tag_for_lookup(c.tag) for c in candidates],
            "selected": selected,
            "direct": direct,
            "implied": implied,
            "not_era": not_era,
        },
        "timings": {k: round(v, 3) for k, v in timings.items()},
        "log": logs,
    }
