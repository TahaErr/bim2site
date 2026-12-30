"""CMP 728: frames the twins must not train on (protocol D13).

Every frame chosen as a real test view in work/out/cmp728/real/selection.csv is held out, together with every frame
of the same video within +-1.0 s of it (near-duplicates would let the twin memorise the test view). Frame times come
from the file names (Kat_1d_NNNN_tSSSS.SSs.jpg carries the true video second).

CLI: python -B scripts/cmp728/twin_holdout.py  -> work/out/cmp728/twin/holdout_1d.txt, holdout_2d.txt, holdout.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SEL = os.path.join(ROOT, "work", "out", "cmp728", "real", "selection.csv")
OUT = os.path.join(ROOT, "work", "out", "cmp728", "twin")
FRAMES = {"1d": os.path.join(ROOT, "work", "frames", "Kat_1d"), "2d": os.path.join(ROOT, "work", "frames", "Kat_2d")}
WINDOW_S = 1.0
TRE = re.compile(r"_t(\d+\.\d+)s\.jpg$")


def t_of(name: str) -> float:
    m = TRE.search(name)
    if not m:
        raise ValueError(name)
    return float(m.group(1))


def main():
    os.makedirs(OUT, exist_ok=True)
    chosen = {"1d": set(), "2d": set()}
    with open(SEL, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            chosen[r["floor_code"]].add(r["frame"])
    info = {"selection_sha256": hashlib.sha256(open(SEL, "rb").read()).hexdigest(), "window_s": WINDOW_S}
    for fc in ("1d", "2d"):
        all_frames = sorted(n for n in os.listdir(FRAMES[fc]) if n.endswith(".jpg"))
        times = sorted(t_of(c) for c in chosen[fc])
        hold = []
        import bisect
        for n in all_frames:
            t = t_of(n)
            i = bisect.bisect_left(times, t - WINDOW_S)
            if i < len(times) and times[i] <= t + WINDOW_S:
                hold.append(n)
        with open(os.path.join(OUT, "holdout_%s.txt" % fc), "w", encoding="utf-8") as f:
            f.write("\n".join(hold) + "\n")
        info[fc] = {"chosen_frames": len(chosen[fc]), "held_out": len(hold), "frames_on_disk": len(all_frames)}
    with open(os.path.join(OUT, "holdout.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
