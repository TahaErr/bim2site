"""Tests of lockin_zs_ci.py: paired element bootstrap of trained models against a zero-shot baseline."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lockin_zs_ci as Z  # noqa: E402


def _setup(root, preds):
    """Two storeys, 4 crops each on 2 elements; labels dokulmus / filiz; preds: {file: {arm: {code: vec}}}."""
    rows = {"s1": [("A1", "e1"), ("A2", "e1"), ("A3", "e2"), ("A4", "e2")],
            "s2": [("B1", "f1"), ("B2", "f1"), ("B3", "f2"), ("B4", "f2")]}
    lab = {"s1": "dokulmus", "s2": "filiz"}
    for t, rr in rows.items():
        d = os.path.join(root, t)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "rows.json"), "w", encoding="utf-8") as fh:
            json.dump({"rows": [{"code": c, "element": e} for c, e in rr]}, fh)
        with open(os.path.join(d, "answers.jsonl"), "w", encoding="utf-8") as fh:
            for c, _ in rr:
                fh.write(json.dumps({"code": c, "label": lab[t]}) + "\n")
    for (t, name), arms in preds.items():
        with open(os.path.join(root, t, name), "w", encoding="utf-8") as fh:
            json.dump({"pred": arms}, fh)


def test_invalid_zero_shot_answer_counts_wrong():
    assert Z.pred_index([0, 0, 0]) == -1
    assert Z.pred_index([0, 1, 0]) == 1


def test_identical_models_give_zero_difference(tmp_path):
    good = {"s1": {c: [1, 0, 0] for c in ("A1", "A2", "A3", "A4")},
            "s2": {c: [0, 0, 1] for c in ("B1", "B2", "B3", "B4")}}
    preds = {}
    for t in ("s1", "s2"):
        preds[(t, "pred3_vlm.json")] = {"armx": good[t]}
        preds[(t, "pred3_zs_m.json")] = {"m": good[t]}
    _setup(str(tmp_path), preds)
    res = Z.run(str(tmp_path), ["s1", "s2"], zs_tags=["m"], variant="window", storey2="s2", boot=200)
    c = res["contrasts"]["vlm armx - zero-shot m, pooled BA"]
    assert c["difference"] == pytest.approx(0.0)
    assert c["ci_elements"] == [0.0, 0.0]


def test_better_trained_model_positive(tmp_path):
    preds = {}
    for t, cls in (("s1", 0), ("s2", 2)):
        codes = ("A1", "A2", "A3", "A4") if t == "s1" else ("B1", "B2", "B3", "B4")
        right = [0, 0, 0]
        right[cls] = 1
        preds[(t, "pred3_vlm.json")] = {"armx": {c: right for c in codes}}
        preds[(t, "pred3_zs_m.json")] = {"m": {c: ([0, 0, 0] if c.endswith("1") else right) for c in codes}}
    _setup(str(tmp_path), preds)
    res = Z.run(str(tmp_path), ["s1", "s2"], zs_tags=["m"], variant="window", storey2="s2", boot=200)
    c = res["contrasts"]["vlm armx - zero-shot m, pooled BA"]
    assert c["difference"] == pytest.approx(0.25)
    assert c["share_resamples_above_0"] > 0.5
