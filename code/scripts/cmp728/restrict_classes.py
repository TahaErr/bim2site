"""restrict_classes.py -- CMP 728: POST HOC, EXPLORATORY: the frozen heads' predictions with the decision restricted to
the states that protocol D1 declared possible on the real floors (formwork, concrete).

NEW file, written 2026-11-28 by the orchestrator AFTER the development scores were seen. It is not a pre-registered
analysis and is never reported as one. Motivation (from the development confusion counts): the heads' main error on
the real crops is the class 'starter_bars', which protocol D1 (written before any prediction) declared absent on
Kat_1 and Kat_2. A robot that knows the floor's possible states from the schedule or the BIM phase would decide among
those only. This script applies that rule to the frozen probability columns: pred = argmax(p_formwork, p_concrete),
ties to the lower index (formwork), as train_head.py breaks ties. The VLM file is copied unchanged (it has no
probabilities; its 'starter_bars' answers stay errors). The frozen scorer then scores the new folder unchanged.
Inputs: work/out/cmp728/preds/<variant>/*.csv (frozen; sha256 in freeze/step5_preds.sha256, checked here).
Outputs: work/out/cmp728/preds_restricted/<variant>/<model>_seed<k>.csv and index.json (input and output sha256).
CLI: python -B scripts/cmp728/restrict_classes.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
C = os.path.join(ROOT, "work", "out", "cmp728")
FIELDS = ["crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def frozen_hashes():
    out = {}
    for line in open(os.path.join(C, "freeze", "step5_preds.sha256"), encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        h, p = line.split(None, 1)
        out[p.strip().lstrip("*").replace("\\", "/")] = h
    return out


def main():
    fz = frozen_hashes()
    index = {"note": "POST HOC, EXPLORATORY; decision restricted to formwork/concrete (protocol D1 states)",
             "script_sha256": sha(open(os.path.abspath(__file__), "rb").read()), "files": {}}
    for variant in ("noise", "zero"):
        src_dir = os.path.join(C, "preds", variant)
        dst_dir = os.path.join(C, "preds_restricted", variant)
        os.makedirs(dst_dir, exist_ok=True)
        for name in sorted(os.listdir(src_dir)):
            if not name.endswith(".csv"):
                continue
            src = os.path.join(src_dir, name)
            raw = open(src, "rb").read()
            key = "work/out/cmp728/preds/%s/%s" % (variant, name)
            if fz.get(key) != sha(raw):
                raise SystemExit("%s does not match its frozen sha256" % key)
            rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
            if name.startswith("vlm_"):
                data = raw
            else:
                buf = io.StringIO(newline="")
                w = csv.writer(buf, lineterminator="\n")
                w.writerow(FIELDS)
                for r in rows:
                    pf, pc = float(r["p_formwork"]), float(r["p_concrete"])
                    pred = "formwork" if pf >= pc else "concrete"
                    w.writerow([r["crop_id"], r["model"], r["seed"], pred, r["p_starter_bars"], r["p_formwork"],
                                r["p_concrete"]])
                data = buf.getvalue().encode("utf-8")
            dst = os.path.join(dst_dir, name)
            with open(dst + ".tmp", "wb") as f:
                f.write(data)
            os.replace(dst + ".tmp", dst)
            index["files"]["%s/%s" % (variant, name)] = {"input_sha256": sha(raw), "output_sha256": sha(data)}
    with open(os.path.join(C, "preds_restricted", "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print("wrote", len(index["files"]), "files")


if __name__ == "__main__":
    main()
