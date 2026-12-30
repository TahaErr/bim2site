"""Tests of scripts/samedata/lockin_seeds.py (lock-in protocol v1, section 2: extra seeds). CPU only, seconds.

Real files are read only: the seed-0 draw (pool1213/balanced3_seed0.json, compared byte for byte with a new run of
arm5's draw written into pytest's tmp_path) and six seed-0 crop files per arm (compared byte for byte with the
in-memory cut). Everything else runs on synthetic frames, labels and predictions in tmp_path; the embedder, the LoRA
trainer and the VLM are replaced by small fakes (no GPU, no model weights). No image is looked at by anyone.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys

import numpy as np
import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.insert(0, _SAMEDATA)

import lockin_seeds as S  # noqa: E402

COLOURS = {"dokulmus": (40, 40, 200), "kalipta": (40, 200, 40), "filiz": (200, 40, 40)}   # BGR per class


# ------------------------------------------------------------------------------------------------- real seed 0
def test_select_seed0_gives_the_frozen_draw(tmp_path):
    out = tmp_path / "balanced3_seed0.json"
    S.select_to(0, str(out))
    assert out.read_bytes() == open(S.draw_path(0), "rb").read()
    assert S.F.SEED == 0 and S.F.BAL == S.draw_path(0)               # arm5 is left as it was


def test_select_seed1_is_a_new_balanced_draw(tmp_path):
    out = tmp_path / "balanced3_seed1.json"
    S.select_to(1, str(out))
    new = json.loads(out.read_bytes())
    old = json.load(open(S.draw_path(0), encoding="utf-8"))
    assert new["seed"] == 1 and new["available"] == old["available"]
    assert [sum(r["label"] == c for r in new["rows"]) for c in S.F.CLASSES] == [S.F.PER_CLASS] * 3
    pick = {(r["key"], r["id"]) for r in new["rows"]}
    assert len(pick) == len(new["rows"]) and pick != {(r["key"], r["id"]) for r in old["rows"]}
    with pytest.raises(SystemExit):
        S.select_to(1, str(out))                                       # never overwritten
    with pytest.raises(SystemExit):
        S.cmd_select(0)                                                # seed 0 is the existing draw


@pytest.mark.parametrize("arm", ["sim25d", "isaac_varied", "browser_nosite"])
def test_in_memory_crops_equal_the_seed0_crop_files(arm):
    from PIL import Image
    rows, _ = S.draw_rows(0)
    files = {(r["key"], r["id"]): r["path"] for r in json.load(open(
        os.path.join(S.A.arm_dir(S.F.PLAN, arm), "crops3", "rows.json"), encoding="utf-8"))["rows"]}
    if arm.startswith("isaac") and not os.path.isdir(S.A.ISX_ENCODED):
        pytest.skip("the Isaac renders are not mounted")
    crops = S.DrawCrops(arm, rows[:6])
    for i, r in enumerate(rows[:6]):
        data = open(files[(r["key"], r["id"])], "rb").read()
        assert crops.jpeg(i) == data
        with Image.open(crops[i]) as a, Image.open(files[(r["key"], r["id"])]) as b:
            assert np.array_equal(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))
    assert crops.frames_read == len({r["key"] for r in rows[:6]})      # rows by frame key: each frame read once
    assert len(crops[1:4]) == 3 and all(isinstance(x, io.BytesIO) for x in crops[1:4])
    with pytest.raises(IndexError):
        crops[6]
    ahead = S.DrawCrops(arm, rows[:6], prefetch=2)                     # the thread's crops are the same bytes
    assert [x.getvalue() for x in ahead[0:6]] == [crops.jpeg(i) for i in range(6)]


# ------------------------------------------------------------------------------------------------- synthetic world
@pytest.fixture
def world(tmp_path, monkeypatch):
    """A synthetic plan in tmp_path: three frames, a seed-1 draw of 2 crops per class, two arms, fake embedder."""
    import cv2
    monkeypatch.setattr(S.A, "SAMEDATA", str(tmp_path))
    monkeypatch.setattr(S.A, "ARMS", ("isaac_varied", "isaac_single"))
    monkeypatch.setattr(S.F, "PER_CLASS", 2)
    rng = np.random.default_rng(3)
    frames = {}
    for k, cls in enumerate(S.F.CLASSES):
        img = np.zeros((48, 64, 3), np.uint8)
        img[:, :32] = COLOURS[cls]
        img[:, 32:] = COLOURS[S.F.CLASSES[(k + 1) % 3]]
        img = np.clip(img.astype(int) + rng.integers(-8, 9, img.shape), 0, 255).astype(np.uint8)
        frames[f"c00{k}_f0001"] = img
    paths = {}
    for arm in S.A.ARMS:
        for key, img in frames.items():
            p = tmp_path / "frames" / arm / f"{key}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), img)
            paths[(arm, key)] = str(p)
    monkeypatch.setattr(S.A, "image_of", lambda plan, arm, key, browser: paths[(arm, key)])
    rows = []                                       # left half of frame k is class k, right half class k + 1
    for k, cls in enumerate(S.F.CLASSES):
        nxt = S.F.CLASSES[(k + 1) % 3]
        rows.append({"key": f"c00{k}_f0001", "id": 10 + k, "label": cls, "window": [-5, -3, 30, 40]})
        rows.append({"key": f"c00{k}_f0001", "id": 20 + k, "label": nxt, "window": [34, 4, 70, 52]})
    draw = {"format": "balanced3/1", "plan": S.F.PLAN, "seed": 1, "per_class": 2,
            "available": {c: 2 for c in S.F.CLASSES}, "rows": rows[::-1]}
    os.makedirs(tmp_path / S.F.PLAN)
    (tmp_path / S.F.PLAN / "balanced3_seed1.json").write_bytes(json.dumps(draw, indent=1).encode("utf-8"))
    calls = []

    def fake_embed(family, items):
        from PIL import Image
        feats = []
        for it in items[0:len(items)]:
            with Image.open(it) as im:
                a = np.asarray(im.convert("RGB"), float)
            feats.append(np.concatenate([a.mean((0, 1)), a.std((0, 1))]))
        calls.append((family, len(items), type(items).__name__))
        return np.array(feats)

    monkeypatch.setattr(S.F, "embed", fake_embed)
    return {"tmp": tmp_path, "frames": frames, "rows": rows, "calls": calls}


def sorted_rows(world):
    """The draw file's rows (written in reverse) sorted by frame key, stable: the order of the heads and crops."""
    return sorted(world["rows"][::-1], key=lambda r: r["key"])


def expected_crops(world, arm="isaac_varied"):
    import cv2
    out = []
    for r in sorted_rows(world):
        img = cv2.imread(S.A.image_of(S.F.PLAN, arm, r["key"], None), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        x0, y0, x1, y1 = max(0, r["window"][0]), max(0, r["window"][1]), min(w, r["window"][2]), min(h, r["window"][3])
        ok, buf = cv2.imencode(".jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        out.append(buf.tobytes())
    return out


def test_prefetch_gives_the_same_bytes(world, monkeypatch):
    rows, exp = sorted_rows(world), expected_crops(world)
    order = (0, 3, 1, 2, 3, 4, 5, 0)                                   # out-of-order reads are cut on the spot
    c = S.DrawCrops("isaac_varied", rows, prefetch=2)
    assert [c.jpeg(i) for i in order] == [exp[i] for i in order]
    k = S.DrawCrops("isaac_varied", rows, keep=True, prefetch=2)
    assert [x.getvalue() for x in k[0:6]] == exp and [x.getvalue() for x in k[0:6]] == exp
    digest = hashlib.sha1("".join(hashlib.sha1(b).hexdigest() for b in exp).encode("ascii")).hexdigest()
    assert k.frames_read == 3 and k.sha1() == digest
    monkeypatch.setattr(S.A, "image_of", lambda plan, arm, key, browser: str(world["tmp"] / "none.png"))
    with pytest.raises(SystemExit):                                    # the thread's error reaches the reader
        S.DrawCrops("isaac_varied", rows, prefetch=2).jpeg(0)


def test_heads_both_families(world):
    import joblib
    S.cmd_heads("isaac_varied", "both", 1)
    exp = expected_crops(world)
    digest = hashlib.sha1("".join(hashlib.sha1(b).hexdigest() for b in exp).encode("ascii")).hexdigest()
    assert [c[:2] for c in world["calls"]] == [("dino", 6), ("jepa", 6)]
    assert world["calls"][0][2] == "DrawCrops"
    for fam in ("dino", "jepa"):
        d = S.head_dir("isaac_varied", fam, 1)
        log = json.load(open(os.path.join(d, "train_log.json"), encoding="utf-8"))
        assert (log["seed"], log["family"], log["variant"], log["n_rows"]) == (1, fam, "window", 6)
        assert log["per_class"] == [2, 2, 2] and log["train_accuracy"] == 1.0
        assert log["crops_sha1"] == digest and log["frames_read"] == 3      # one pass, the bytes kept for jepa
        assert log["draw_sha1"] == S.sha1_file(S.draw_path(1))
        clf = joblib.load(os.path.join(d, "head.joblib"))
        assert list(clf.classes_) == [0, 1, 2]
    with pytest.raises(SystemExit):
        S.cmd_heads("isaac_varied", "dino", 1)                         # never overwritten
    with pytest.raises(SystemExit):
        S.cmd_heads("isaac_varied", "dino", 0)                         # seed 0 is the existing set


def test_heads_all_arms_leaves_done_ones(world, capsys):
    S.cmd_heads("isaac_varied", "dino", 1)
    S.cmd_heads("all", "dino", 1)
    assert "isaac_varied: heads of seed 1 exist" in capsys.readouterr().out
    assert os.path.isfile(os.path.join(S.head_dir("isaac_single", "dino", 1), "head.joblib"))
    assert len(world["calls"]) == 2


def make_test(world, name="t1"):
    d = world["tmp"] / name
    os.makedirs(d / "crops")
    rows = []
    for i, b in enumerate(expected_crops(world)):
        p = d / "crops" / f"T{i}.jpg"
        p.write_bytes(b)
        rows.append({"code": f"T{i}", "path": str(p)})
    (d / "rows.json").write_bytes(json.dumps({"rows": rows}).encode("utf-8"))
    return str(d)


def test_predict_all_arms_one_embedding(world):
    S.cmd_heads("all", "dino", 1)
    test = make_test(world)
    n0 = len(world["calls"])
    S.cmd_predict(test, "dino", 1)
    assert len(world["calls"]) == n0 + 1                               # the test crops embedded once
    js = json.load(open(os.path.join(test, "pred3_dino_seed1.json"), encoding="utf-8"))
    assert (js["family"], js["variant"], js["seed"], tuple(js["classes"])) == ("dino", "window", 1, S.F.CLASSES)
    assert sorted(js["pred"]) == sorted(S.A.ARMS)
    labels = [r["label"] for r in sorted_rows(world)]
    for arm, pc in js["pred"].items():
        assert len(pc) == 6 and all(abs(sum(v) - 1) < 1e-3 for v in pc.values())
        assert [S.F.CLASSES[int(np.argmax(pc[f"T{i}"]))] for i in range(6)] == labels
    with pytest.raises(SystemExit):
        S.cmd_predict(test, "dino", 1)
    with pytest.raises(SystemExit):
        S.cmd_predict(test, "jepa", 1)                                 # no jepa heads of seed 1


# ------------------------------------------------------------------------------------------------- VLM (fakes)
class FakeTok:
    def __call__(self, text, add_special_tokens=False):
        return type("T", (), {"input_ids": [{"cast": 1, "formwork": 2, "bars": 3}[text], 9]})()


class FakeProc:
    tokenizer = FakeTok()


class FakeModel:
    def save_pretrained(self, out):
        open(os.path.join(out, "adapter_config.json"), "wb").write(b"{}")


def test_vlm_crops_train_and_predict(world, monkeypatch):
    import torch
    import arm3_vlm as V
    for name in ("CLASSES", "ANSWERS", "PROMPT", "free_gpu_from_ollama", "crop_path", "oversample"):
        monkeypatch.setattr(V.C, name, getattr(V.C, name))            # arm3_vlm.patch() changes them: put back
    seen = {}

    def fake_train(items, labels, seed):
        seen.update(items=list(items), labels=dict(labels), seed=seed, answers=dict(V.C.ANSWERS))
        return FakeModel(), FakeProc(), {"seed": seed}

    monkeypatch.setattr(V.L, "load_processor", lambda: FakeProc())
    monkeypatch.setattr(V.L, "train_lora", fake_train)
    monkeypatch.setattr(V.L, "adapter_check", lambda model, out: {"ok": True})
    S.cmd_vlm("isaac_varied", 1)
    d = os.path.join(S.A.arm_dir(S.F.PLAN, "isaac_varied"), "crops3_seed1")
    rows = json.load(open(os.path.join(d, "rows.json"), encoding="utf-8"))["rows"]
    assert [open(r["path"], "rb").read() for r in rows] == expected_crops(world)
    assert seen["seed"] == 1 and seen["items"] == [r["path"] for r in rows]
    assert seen["labels"] == {r["path"]: r["label"] for r in rows} and seen["answers"] == V.ANSWERS
    log = json.load(open(os.path.join(S.model_dir("isaac_varied", 1), "train_log.json"), encoding="utf-8"))
    assert (log["seed"], log["arm"], log["n_rows"], log["variant"]) == (1, "isaac_varied", 6, "window")
    with pytest.raises(SystemExit):
        S.cmd_vlm("isaac_varied", 1)                                   # the model exists
    os.rename(S.model_dir("isaac_varied", 1), S.model_dir("isaac_varied", 1) + ".moved")
    stamp = os.path.getmtime(rows[0]["path"])
    S.cmd_vlm("isaac_varied", 1)                                       # the complete cut is used again
    assert os.path.getmtime(rows[0]["path"]) == stamp
    broken = os.path.join(S.A.arm_dir(S.F.PLAN, "isaac_single"), "crops3_seed1")
    os.makedirs(broken)
    open(os.path.join(broken, "x.jpg"), "wb").write(b"x")
    with pytest.raises(SystemExit):
        S.vlm_crops("isaac_single", 1)                                 # a stopped cut stops the run

    class Out:
        def __init__(self, logits):
            self.logits = logits

    class Scorer:
        def eval(self):
            return self

        def __call__(self, n, logits_to_keep=1):
            lg = torch.zeros(n, 1, 10)
            lg[:, -1, 2] = 3.0                                         # 'formwork' first token
            return Out(lg)

    monkeypatch.setattr(V.L, "load_for_predict", lambda path: Scorer())
    monkeypatch.setattr(V.L, "make_batch", lambda proc, paths: {"n": len(paths)})
    test = make_test(world)
    S.cmd_vlm_predict(test, 1)
    js = json.load(open(os.path.join(test, "pred3_vlm_seed1.json"), encoding="utf-8"))
    assert sorted(js["pred"]) == ["isaac_varied"] and js["model"] == "seed1_bal3" and js["seed"] == 1
    for v in js["pred"]["isaac_varied"].values():
        assert abs(sum(v) - 1) < 1e-3 and int(np.argmax(v)) == 1
    with pytest.raises(SystemExit):
        S.cmd_vlm_predict(test, 1)


# ------------------------------------------------------------------------------------------------- summary
ARMS3 = ("sim25d", "browser", "isaac_varied")


def make_scored_tests(tmp_path):
    rng = np.random.default_rng(7)
    truth = {}
    for t in ("t1", "t2"):
        d = tmp_path / t
        os.makedirs(d)
        lines, truth[t] = [], {}
        for i in range(40):
            lab = ["dokulmus", "kalipta", "filiz", "belirsiz"][i % 4] if i % 9 else "hatali"
            lines.append(json.dumps({"code": f"T{i}", "label": "kalipta"}))   # replaced by the last answer
            lines.append(json.dumps({"code": f"T{i}", "label": lab}))
            truth[t][f"T{i}"] = lab
        (d / "answers.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

        def write(name, acc):
            pred = {}
            for a, arm in enumerate(ARMS3):
                pc = {}
                for code, lab in truth[t].items():
                    k = S.R.CLASSES.index(lab) if lab in S.R.CLASSES else 0
                    if rng.random() > acc[a]:
                        k = (k + 1 + int(rng.integers(0, 2))) % 3
                    p = [0.1, 0.1, 0.1]
                    p[k] = 0.8
                    pc[code] = p
                pred[arm] = pc
            (d / name).write_bytes(json.dumps({"classes": list(S.R.CLASSES), "pred": pred}).encode("utf-8"))

        for s in range(3):
            write("pred3_dino.json" if s == 0 else f"pred3_dino_seed{s}.json", (0.9, 0.6, 0.4))
        write("pred3_jepa.json", (0.5, 0.7, 0.8))
        write("pred3_vlm.json", (0.8, 0.8, 0.8))
        if t == "t1":
            write("pred3_vlm_seed1.json", (0.8, 0.8, 0.8))             # missing in t2: an incomplete seed
    return truth


def test_summary_uses_the_frozen_scorer(tmp_path, monkeypatch):
    make_scored_tests(tmp_path)
    monkeypatch.setattr(S.R, "TEST", str(tmp_path))
    families, variants = S.R.FAMILIES, S.R.VARIANTS
    res = S.summarise(["t1", "t2"])
    assert (S.R.FAMILIES, S.R.VARIANTS) == (families, variants)       # the scorer is left as it was
    assert res["seeds"] == {"dino": [0, 1, 2], "jepa": [0], "vlm": [0]}
    assert res["incomplete_seeds"]["vlm"] == {"1": ["t2"]} and res["missing_predictions"] == []
    frozen = {(m["family"], m["arm"]): m for m in S.R.score(["t1", "t2"])["models"] if m["variant"] == "window"}
    for m in res["models"]:
        f0 = frozen[(m["family"], m["arm"])]
        for k in ("n", "accuracy", "accuracy_ci", "balanced_accuracy", "balanced_accuracy_ci", "macro_f1",
                  "confusion", "per_storey"):
            assert m["per_seed"]["0"][k] == f0[k]
        assert m["per_seed"]["0"]["n"] == 2 * 30 - 2 * sum(1 for i in range(40) if i % 9 == 0 and i % 4 != 3)
    dino = [m for m in res["models"] if m["family"] == "dino"]
    assert [m["arm"] for m in dino] == list(ARMS3)
    for m in dino:
        v = [m["per_seed"][str(s)]["balanced_accuracy"] for s in (0, 1, 2)]
        assert m["mean"]["balanced_accuracy"] == round(float(np.mean(v)), 4)
        assert m["sd"]["balanced_accuracy"] == round(float(np.std(v, ddof=1)), 4)
        for t in ("t1", "t2"):
            w = [m["per_seed"][str(s)]["per_storey"][t]["macro_f1"] for s in (0, 1, 2)]
            assert m["sd"]["per_storey"][t]["macro_f1"] == round(float(np.std(w, ddof=1)), 4)
    jepa = [m for m in res["models"] if m["family"] == "jepa"]
    assert all(m["sd"]["balanced_accuracy"] is None for m in jepa)
    fam = res["families"]["dino"]
    per = {s: np.mean([m["per_seed"][str(s)]["balanced_accuracy"] for m in dino]) for s in (0, 1, 2)}
    assert fam["mean_balanced_accuracy_per_seed"] == {str(s): round(float(v), 4) for s, v in per.items()}
    assert set(fam["spearman_between_seeds"]) == {"0-1", "0-2", "1-2"}
    assert all(r is None or -1 <= r <= 1 for r in fam["spearman_between_seeds"].values())


def test_summary_writes_once(tmp_path, monkeypatch):
    make_scored_tests(tmp_path)
    monkeypatch.setattr(S.R, "TEST", str(tmp_path))
    monkeypatch.setattr(S, "LOCKIN", str(tmp_path / "lockin"))
    S.cmd_summary(["t1", "t2"], "seeds_x", dry=True, log=False)
    assert not os.path.exists(tmp_path / "lockin" / "seeds_x.json")
    S.cmd_summary(["t1", "t2"], "seeds_x", dry=False, log=False)
    raw = (tmp_path / "lockin" / "seeds_x.json").read_bytes()
    assert b"\r" not in raw and json.loads(raw)["format"] == "lockin-seeds/1"
    with pytest.raises(SystemExit):
        S.cmd_summary(["t1", "t2"], "seeds_x", dry=False, log=False)


def test_rank_and_spearman():
    assert S.rank([3, 1, 2, 2]).tolist() == [4.0, 1.0, 2.5, 2.5]
    assert S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert S.spearman([1, 2], [1, 2]) is None and S.spearman([1, 1, 1], [1, 2, 3]) is None
    assert S.mean_sd([0.5]) == (0.5, None) and S.mean_sd([None]) == (None, None)
