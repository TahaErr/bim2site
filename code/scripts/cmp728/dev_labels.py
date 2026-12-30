"""CMP 728: DEVELOPMENT column labels from the PhD's open agent labels (protocol D11). Not course test labels.

Source: work/out/demo_vlm/data/t3.json (523 crops of the Kat_1-2 walk, labelled by a Claude agent; no human has
reviewed them). The column state follows the PhD's mf_adapt.col_state rule exactly: the most common first accepted
answer over a column's crops, with ties going to the label met first in file order (Counter.most_common). Mapping:
acik_beton -> concrete, kalip -> formwork. A column is 'mixed' if its crops carry both answers. These are the PhD's
9 mixed Kat_2 columns.

Outputs (CONTRACTS user-label format, labeler 'agent_t3_majority'):
- work/out/cmp728/labels/dev_agent_labels.json: every column with its majority label;
- work/out/cmp728/labels/dev_agent_labels_nomixed.json: the same, with the mixed columns set to 'mixed_unclear' (so the
  scorer excludes them).
Both are development labels, used only after every real-crop prediction has been hashed (protocol D12).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
T3 = os.path.join(ROOT, "work", "out", "demo_vlm", "data", "t3.json")
OUT = os.path.join(ROOT, "work", "out", "cmp728", "labels")
MAP = {"acik_beton": "concrete", "kalip": "formwork"}
FLOOR = {"1d": "Kat_1", "2d": "Kat_2"}


def col_of_t3(i: str) -> str:
    p = i.split("_")
    return p[1] + "_" + p[2]


def build():
    rows = json.load(open(T3, encoding="utf-8"))
    by = defaultdict(Counter)
    for r in rows:
        by[col_of_t3(r["id"])][r["accepted"][0]] += 1
    sha_t3 = hashlib.sha256(open(T3, "rb").read()).hexdigest()
    sha_me = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    items, items_nm, mixed = [], [], []
    for c in sorted(by):
        cnt = by[c]
        lab = MAP[cnt.most_common(1)[0][0]]
        is_mixed = len(cnt) > 1
        if is_mixed:
            mixed.append(c)
        base = {"floor": FLOOR[c[:2]], "column_id": c, "time": "2026-11-28T00:00:00+03:00",
                "crop_counts": {MAP[k]: v for k, v in cnt.items()}}
        items.append(dict(base, label=lab))
        items_nm.append(dict(base, label="mixed_unclear" if is_mixed else lab))
    os.makedirs(OUT, exist_ok=True)
    meta = {"labeler": "agent_t3_majority", "pass": 1, "development_only": True,
            "source": "work/out/demo_vlm/data/t3.json", "source_sha256": sha_t3, "script_sha256": sha_me,
            "rule": "mf_adapt.col_state (most common first accepted answer; ties by file order)",
            "n_columns": len(items), "mixed_columns": mixed}
    for name, its in (("dev_agent_labels.json", items), ("dev_agent_labels_nomixed.json", items_nm)):
        p = os.path.join(OUT, name)
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(dict(meta, items=its), f, indent=1)
        os.replace(p + ".tmp", p)
    c = Counter(i["label"] for i in items)
    print(json.dumps({"n_columns": len(items), "labels": c, "mixed": mixed}, indent=1))


if __name__ == "__main__":
    build()
