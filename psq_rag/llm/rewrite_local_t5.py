from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

_LOCK = threading.Lock()
_MODEL = None
_TOKENIZER = None
_MODEL_DIR: Optional[Path] = None


def _resolve_model_dir(model_dir: Optional[str]) -> Path:
    if model_dir:
        return Path(model_dir)
    env_dir = (os.environ.get("PSQ_T5_REWRITE_MODEL_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    return Path("models/finetune/t5-rewrite")


def _load_model(model_dir: Path):
    global _MODEL, _TOKENIZER, _MODEL_DIR
    with _LOCK:
        if _MODEL is not None and _TOKENIZER is not None and _MODEL_DIR == model_dir:
            return _MODEL, _TOKENIZER

        if not model_dir.is_dir():
            raise FileNotFoundError(f"T5 rewrite model directory not found: {model_dir}")

        # Lazy import so missing deps never crash app import/startup.
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=False)
        model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), local_files_only=True)
        # rodent: on the GPU when there is one (the Space runs on CPU).
        if torch.cuda.is_available() and os.environ.get("RODENT_DEVICE", "auto") != "cpu":
            model.to("cuda")
        model.eval()

        _MODEL = model
        _TOKENIZER = tokenizer
        _MODEL_DIR = model_dir
        return _MODEL, _TOKENIZER


def local_t5_rewrite_prompt(
    prompt_in: str,
    log,
    model_dir: Optional[str] = None,
    num_beams: int = 4,
    max_new_tokens: int = 128,
    max_source_length: int = 160,
) -> str:
    text = (prompt_in or "").strip()
    if not text:
        return ""

    try:
        import torch

        resolved_dir = _resolve_model_dir(model_dir).resolve()
        model, tokenizer = _load_model(resolved_dir)
        task_prefix = os.environ.get("PSQ_T5_REWRITE_TASK_PREFIX", "caption_to_tags: ").strip()
        inp = f"{task_prefix} {text}".strip()

        batch = tokenizer(
            [inp],
            return_tensors="pt",
            truncation=True,
            max_length=max_source_length,
        )

        batch = {k: v.to(model.device) for k, v in batch.items()}
        with torch.no_grad():
            out_ids = model.generate(
                **batch,
                do_sample=False,
                num_beams=max(1, int(num_beams)),
                max_new_tokens=max(8, int(max_new_tokens)),
                early_stopping=True,
                # rodent: transformers 5 may torch.compile generation on CUDA,
                # which needs a C compiler this image does not have.
                disable_compile=True,
            )
        out = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        out = " ".join(out.split())
        if len(out) > 800:
            out = out[:800].rstrip()
        if out:
            log("T5 rewrite: ok")
        else:
            log("T5 rewrite: fallback (empty response)")
        return out
    except Exception as e:
        log(f"T5 rewrite: fallback (error: {e})")
        return ""
