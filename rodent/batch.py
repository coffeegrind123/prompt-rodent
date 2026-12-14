"""Run the pipeline over evaluation sets, in-process.

  python -m rodent.batch <out.json> <set.json>... [--no-llm]

Each set file is eval/sets format ([{"id", "text", "gt"}]), named by its file
stem; an items file ([{"set", "id", "text"}]) works too. Output rows are
{set, id, ok, secs, suggested, stages, timings, llm_calls, llm_statuses,
usage}, which eval/score.py reads. The DeepSeek key comes from
RODENT_DEEPSEEK_KEY (never written to the output).
"""
from __future__ import annotations

import json
import os
import sys
import time

from rodent import llm, pipeline
from rodent.assets import verify_assets


def load_items(paths):
    """[{set, id, text}] from set files (set = file stem) or items files."""
    items = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        name = os.path.splitext(os.path.basename(path))[0]
        for row in rows:
            items.append({"set": row.get("set", name), "id": row["id"], "text": row["text"]})
    return items


def main(argv) -> int:
    use_llm = "--no-llm" not in argv
    args = [a for a in argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        print(__doc__)
        return 2
    out_path, items = args[0], load_items(args[1:])
    key = os.environ.get("RODENT_DEEPSEEK_KEY", "")
    if use_llm and not key:
        print("RODENT_DEEPSEEK_KEY is not set (or pass --no-llm)")
        return 2
    verify_assets()
    pipeline.warm()
    out, usage = [], {}
    for n, item in enumerate(items, 1):
        state = llm.begin_request(key)
        t0 = time.perf_counter()
        try:
            res = pipeline.run(item["text"], use_llm=use_llm)
            row = {"set": item["set"], "id": item["id"], "ok": True, "secs": round(time.perf_counter() - t0, 2),
                   "suggested": ", ".join(res["tags"]), "stages": res["stages"], "timings": res["timings"],
                   "llm_calls": state.calls, "llm_statuses": state.statuses, "usage": state.usage}
        except Exception as e:
            row = {"set": item["set"], "id": item["id"], "ok": False, "error": f"{type(e).__name__}: {e}"}
        for k, v in state.usage.items():
            usage[k] = usage.get(k, 0) + v
        out.append(row)
        print(f"{n}/{len(items)} {item['set']} {item['id']} ok={row['ok']} {row.get('secs')}s "
              f"tags={len(row.get('suggested', '').split(', ')) if row['ok'] else 0} statuses={state.statuses}",
              flush=True)
        json.dump(out, open(out_path, "w"), indent=1)
    print("usage total:", usage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
