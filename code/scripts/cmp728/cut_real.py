"""CMP 728: cut the real test crops of both variants from the tours' selection (protocol D5).

Reads work/out/cmp728/real/selection.csv (written by tours.py) and calls real_frames.write_crops for the 'noise' and
the 'zero' rows. Output: work/out/cmp728/real/crops/<variant>/*.jpg and crops_manifest.csv (+ sidecars).
Nobody views the crops; real_frames verifies the D5 window gate and the sealed-crop guard before cutting.

CLI: python -B scripts/cmp728/cut_real.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import real_frames as RF  # noqa: E402

SEL = os.path.join(RF.ROOT if hasattr(RF, "ROOT") else os.path.abspath(os.path.join(HERE, "..", "..")),
                   "work", "out", "cmp728", "real", "selection.csv")


def main():
    rows = list(csv.DictReader(open(SEL, encoding="utf-8")))
    sha = hashlib.sha256(open(SEL, "rb").read()).hexdigest()
    out = {}
    for variant in ("noise", "zero"):
        sel = [r for r in rows if r["variant"] == variant]
        written = RF.write_crops(sel, variant, source={"selection": "work/out/cmp728/real/selection.csv",
                                                      "selection_sha256": sha})
        out[variant] = {"selected": len(sel), "written_now": len(written)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
