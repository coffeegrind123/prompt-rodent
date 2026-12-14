"""e621 tag names as NoobAI's training data spelled them ("era names").

NoobAI-XL was trained on e621 as it was around 2024. Tags renamed since (e.g.
adult -> young_adult back then) or merged into aliases are known to the model
only by their old names, so ground truth, training targets and predictions are
all mapped to era names before they are compared or trained on.

The table (e621_era.json.gz, published with the classifier) comes from e621's
db_export snapshot of 2024-04-07:
  tags     [name, category, n]  n = posts in the snapshot carrying the tag
  aliases  [antecedent, consequent]
  renames  [current name, era name]  tags renamed on e621 after the snapshot

    python -m rodent.era lookup <table.json.gz> <names.json> <out.json>

writes {name: {"era", "category", "n"} | null} for every name in names.json.
"""
from __future__ import annotations

import gzip
import json
import sys
from typing import Dict, Optional, Tuple

MAX_RENAME_DEPTH = 4


class EraTable:
    def __init__(self, path: str):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        self.tags: Dict[str, Tuple[int, int]] = {name: (cat, n) for name, cat, n in data["tags"]}
        self.aliases: Dict[str, str] = dict(data["aliases"])
        self.renames: Dict[str, str] = dict(data["renames"])

    def lookup(self, name: str, depth: int = 0) -> Optional[dict]:
        """The era tag for a name: itself, its alias, or what it was renamed
        from (following up to MAX_RENAME_DEPTH renames); None if none of those
        carried any posts in the snapshot."""
        hit = self.tags.get(name)
        if hit and hit[1] > 0:
            return {"era": name, "category": hit[0], "n": hit[1]}
        alias = self.aliases.get(name)
        if alias:
            hit = self.tags.get(alias)
            if hit and hit[1] > 0:
                return {"era": alias, "category": hit[0], "n": hit[1]}
        era = self.renames.get(name)
        if era and era != name and depth < MAX_RENAME_DEPTH:
            return self.lookup(era, depth + 1)
        return None


def main(argv) -> int:
    if len(argv) != 5 or argv[1] != "lookup":
        print(__doc__)
        return 2
    table = EraTable(argv[2])
    names = json.load(open(argv[3], encoding="utf-8"))
    out = {n: table.lookup(n) for n in names}
    json.dump(out, open(argv[4], "w", encoding="utf-8"))
    print(f"looked up {len(names)} found {sum(1 for v in out.values() if v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
