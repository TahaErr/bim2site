"""Tests of r2_qwen3vl.py helpers (no GPU, no model load)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import r2_qwen3vl as R  # noqa: E402


def test_names():
    assert R.model_name(0, "") == "q3vl4b_seed0_bal3"
    assert R.model_name(2, "mask") == "q3vl4b_seed2_bal3_mask"
    assert R.pred_name("zs", "") == "pred3_q3vl4b_zs.json"
    assert R.pred_name("seed1", "mask") == "pred3_q3vl4b_seed1_mask.json"


def test_snapshot_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(R, "HOME_HUB", str(tmp_path / "none"))
    with pytest.raises(FileNotFoundError):
        R.snapshot()
    snap = tmp_path / "models--Qwen--Qwen3-VL-4B-Instruct" / "snapshots" / R.QWEN3_REV
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    assert R.snapshot() == str(snap)


def test_seed_rows_reads_the_right_folder(tmp_path, monkeypatch):
    arm = tmp_path / "arm"
    for d, n in (("crops3", 3), ("crops3_seed1", 2)):
        (arm / d).mkdir(parents=True)
        (arm / d / "rows.json").write_text(json.dumps({"rows": [{"path": f"{d}/{i}.jpg", "label": "filiz"}
                                                                 for i in range(n)]}))
    monkeypatch.setattr(R, "arm_root", lambda: str(arm))
    assert len(R.window_rows(0)) == 3
    assert len(R.window_rows(1)) == 2
    with pytest.raises(SystemExit):
        R.window_rows(2)


def test_answer_ids_must_differ():
    class Tok:
        def __call__(self, w, add_special_tokens=False):
            class O:
                input_ids = [7]
            return O()
    with pytest.raises(SystemExit):
        R.answer_ids(Tok())
