"""rodent: DeepSeek proposes tags of its own, as extra selection candidates.

The candidate pool otherwise comes from the T5 rewrite (retrieval), exact
matches and the classifier's top tags. On the dev set 45% of ground-truth NSFW
tags were never in it (docs/results.md). DeepSeek writing tags freely
misses different tags than those sources, so its proposals, kept only when the
tag database knows them, widen the pool; the selection step still decides.

The rules are deepseek_tags_prompt.txt, a standalone sentence-to-tags prompt,
with JSON output, because the service calls DeepSeek in JSON mode.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, List, Optional

from psq_rag.llm.select import DEEPSEEK_CONTRACT, marker_for_model

TAGS_PROMPT = (Path(__file__).resolve().parent / "deepseek_tags_prompt.txt").read_text(encoding="utf-8").strip()
JSON_RULE = 'Instead of a comma-separated list, return JSON ONLY: {"tags": ["tag", ...]}, each tag written as above.'
TEMPERATURE = 0.2
MAX_TOKENS = 600


def parse_proposal(content: str) -> List[str]:
    """The reply's tag names, lowercase, underscores, de-duplicated, in order."""
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return []
    raw = data.get("tags") if isinstance(data, dict) else None
    out: List[str] = []
    for t in raw if isinstance(raw, list) else []:
        if not isinstance(t, str):
            continue
        name = "_".join(t.strip().lower().split())
        if name and name not in out:
            out.append(name)
    return out


def llm_propose_tags(text: str, log: Optional[Callable[[str], None]] = None) -> List[str]:
    from rodent.llm import chat_model

    try:
        llm = chat_model(temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
        reply = llm.invoke([
            ("system", f"{DEEPSEEK_CONTRACT}{TAGS_PROMPT}\n\n{JSON_RULE}"),
            ("human", f"{text}{marker_for_model()}"),
        ])
        return parse_proposal(getattr(reply, "content", "") or "")
    except Exception as e:  # the stage is optional: no proposals, the rest carries on
        if log:
            log(f"propose: {type(e).__name__}: {e}")
        return []
