"""tours_for_score.py -- CMP 728: write the tour statuses in the format score.py --tours reads (format bridge only).

NEW file, written 2026-11-28 by the orchestrator, when the frozen scorer refused tours.py's file
("expected an object with either an 'items' list or a 'tours' list"). score.py's docstring defines its own --tours
format and allows a converter that does not touch labels. This is that converter: it reads only
work/out/cmp728/real/tours.json (written by tours.py; no label, no prediction) and writes
work/out/cmp728/real/tours_score.json = {"items": [{"floor", "tour", "column_id", "status"}, ...],
"source": {path, sha256}, "script_sha256"}: one item per floor, tour and column, with the status exactly as tours.py
recorded it. tour is written as the manifest writes it ("0", "1", "2" from the keys "tour0", "tour1", "tour2").
It refuses a status outside captured / timeout / unreachable / not_accepted, a duplicate, or a column id that does
not start with the floor's code.
CLI: python -B scripts/cmp728/tours_for_score.py
"""
from __future__ import annotations

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "work", "out", "cmp728", "real", "tours.json")
DEST = os.path.join(ROOT, "work", "out", "cmp728", "real", "tours_score.json")
STATUSES = {"captured", "timeout", "unreachable", "not_accepted"}


def main():
    raw = open(SRC, "rb").read()
    d = json.loads(raw)
    items, seen = [], set()
    for floor, fl in d["floors"].items():
        code = fl["floor_code"]
        for tkey, tour in fl["tours"].items():
            if not tkey.startswith("tour"):
                raise SystemExit("unexpected tour key %r" % tkey)
            t = tkey[len("tour"):]
            if str(tour["tour"]) != t or tour["floor"] != floor:
                raise SystemExit("tour %s/%s: inner floor/tour fields disagree" % (floor, tkey))
            for cid, c in tour["columns"].items():
                if not cid.startswith(code + "_"):
                    raise SystemExit("column %r does not start with %r" % (cid, code + "_"))
                if c["status"] not in STATUSES:
                    raise SystemExit("column %s: status %r" % (cid, c["status"]))
                k = (floor, t, cid)
                if k in seen:
                    raise SystemExit("duplicate %r" % (k,))
                seen.add(k)
                items.append({"floor": floor, "tour": t, "column_id": cid, "status": c["status"]})
    out = {"items": items,
           "source": {"path": "work/out/cmp728/real/tours.json", "sha256": hashlib.sha256(raw).hexdigest()},
           "script_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()}
    with open(DEST + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.replace(DEST + ".tmp", DEST)
    by = {}
    for it in items:
        by[it["status"]] = by.get(it["status"], 0) + 1
    print("wrote", os.path.relpath(DEST, ROOT), len(items), "items", by)


if __name__ == "__main__":
    main()
