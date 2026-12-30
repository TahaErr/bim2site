"""Tests of scripts/samedata/lockin_baselines.py (lock-in protocol v1, Section 1), on synthetic test folders in pytest's
temp folder. The Ollama HTTP calls are mocked: a real vlm_baseline.OllamaClient gets a fake urllib opener, so no
request leaves the process. The GPU check is a stub. Tiny synthetic JPEGs are written and hashed, never viewed.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sys
import urllib.error

import numpy as np
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SAMEDATA = os.path.dirname(HERE)
if SAMEDATA not in sys.path:
    sys.path.insert(0, SAMEDATA)
import lockin_baselines as LB  # noqa: E402

VB, SC = LB.VB, LB.SC
DIGESTS = {"qwen2.5vl:7b": "5ced39dfa4ba" + "a" * 52, "qwen3-vl:8b-instruct": "70e58e37beb1" + "b" * 52}
Q3, Q25 = "qwen3-vl:8b-instruct", "qwen2.5vl:7b"
STATE = {"concrete": '{"state": "concrete"}', "formwork": '{"state": "formwork"}',
         "starter_bars": '{"state": "starter_bars"}'}


def gpu_ok():
    return {"ok": True, "processes": [], "blocking": [], "error": None}


def quiet(_msg):
    pass


# ------------------------------------------------------------------------------------------------ synthetic folders
LABELS = {"bim_s1": ["dokulmus", "kalipta", "hatali", "filiz"], "bim_s2": ["kalipta", "belirsiz", "dokulmus", "filiz"]}


def jpeg(w: int, h: int, rgb) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), rgb).save(buf, "JPEG")
    return buf.getvalue()


def make_root(tmp_path, tests=("bim_s1", "bim_s2"), n=4):
    root = tmp_path / "realtest"
    for ti, t in enumerate(tests):
        for vi, var in enumerate(("", "_mask")):
            d = root / (t + var)
            (d / "crops").mkdir(parents=True)
            rows = []
            for i in range(n):
                code = f"T{ti}{i:03d}"
                p = d / "crops" / f"{code}.jpg"
                p.write_bytes(jpeg(8 + i, 12 + ti, (20 * i, 90 * vi, 40 * ti)))
                rows.append({"code": code, "storey": ti + 1, "element": f"E{i}", "path": str(p)})
            (d / "rows.json").write_bytes(json.dumps({"format": "realtest-rows/1", "rows": rows}).encode("utf-8"))
        lines = [{"code": f"T{ti}{i:03d}", "label": lab, "t": i} for i, lab in enumerate(LABELS[t])]
        if t == "bim_s1":                                     # the last answer wins: T0001 was dokulmus first
            lines.insert(0, {"code": "T0001", "label": "dokulmus", "t": -1})
        (root / t / "answers.jsonl").write_bytes("".join(json.dumps(x) + "\n" for x in lines).encode("utf-8"))
    return str(root)


def crop_sha(root, test, variant, code):
    d = LB.test_dir(root, test, variant)
    with open(os.path.join(d, "crops", f"{code}.jpg"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------------------------------------ fake Ollama
class Resp:
    def __init__(self, obj):
        self.data = json.dumps(obj).encode("utf-8")

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOllama:
    """Fake urllib opener: /api/version, /api/tags and /api/chat. replies: crop sha256 -> contents per attempt (the
    last repeats). fail_on_chat: the n-th chat raises a refused connection."""

    def __init__(self, replies=None, default=STATE["concrete"], models=None, fail_on_chat=None):
        self.replies = replies or {}
        self.default = default
        self.models = DIGESTS if models is None else models
        self.fail_on_chat = fail_on_chat
        self.urls, self.chats, self.shas = [], [], []

    def open(self, req, timeout=None):
        url = req.full_url
        self.urls.append(url)
        if url.endswith("/api/version"):
            return Resp({"version": "0.13.0"})
        if url.endswith("/api/tags"):
            return Resp({"models": [{"name": n, "model": n, "digest": d} for n, d in self.models.items()]})
        assert url.endswith("/api/chat"), url
        body = json.loads(req.data.decode("utf-8"))
        self.chats.append(body)
        if self.fail_on_chat is not None and len(self.chats) == self.fail_on_chat:
            raise urllib.error.URLError("connection refused")
        sha = hashlib.sha256(base64.b64decode(body["messages"][0]["images"][0])).hexdigest()
        self.shas.append(sha)
        seq = self.replies.get(sha, [self.default])
        content = seq[min(self.shas.count(sha) - 1, len(seq) - 1)]
        return Resp({"model": body["model"], "message": {"role": "assistant", "content": content},
                     "done_reason": "stop", "eval_count": 7})


def client_for(fake):
    c = VB.OllamaClient("http://127.0.0.1:11434", backoff=())
    c._opener = fake
    return c


def zs(root, out, fake, model=Q3, test="bim_s1", variant="window", **kw):
    kw.setdefault("gpu_checker", gpu_ok)
    return LB.run_zeroshot(model, test, variant, root=root, out_dir=out, client=client_for(fake), say=quiet, **kw)


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    assert b"\r" not in data
    return json.loads(data.decode("utf-8"))


def read_lines(path):
    with open(path, "rb") as f:
        return [json.loads(x) for x in f.read().split(b"\n") if x]


# ------------------------------------------------------------------------------------------------ the request
def test_config_equals_first_site_for_qwen25():
    assert LB.config_sha256(Q25) == VB.CONFIG_SHA256
    assert LB.config_of(Q3) == {**VB.CONFIG, "model": Q3}
    assert LB.config_sha256(Q3) != VB.CONFIG_SHA256


@pytest.mark.parametrize("model", [Q25, Q3])
def test_body_is_first_site_body_with_only_the_model_replaced(model):
    sent = []

    class Inner:
        def chat(self, body):
            sent.append(body)
            return {"message": {"content": "{}"}, "_wall_s": 0.0}

    body = VB.request_body("QUJD", VB.attempt_options(2))
    LB.ModelClient(Inner(), model).chat(body)
    want = VB.request_body("QUJD", VB.attempt_options(2))
    want["model"] = model
    assert json.dumps(sent[0]) == json.dumps(want)                 # same keys, same order, same values
    assert body["model"] == VB.MODEL                               # the caller's body is not changed
    with pytest.raises(RuntimeError):
        LB.ModelClient(Inner(), model).chat({**body, "model": "other"})


def test_class_map_and_tags():
    assert LB.CLASS_MAP == {"concrete": "dokulmus", "formwork": "kalipta", "starter_bars": "filiz"}
    assert set(LB.CLASS_MAP) == set(VB.CLASSES)
    assert {m["tag"] for m in LB.MODELS.values()} == {"qwen25vl7b", "qwen3vl8b"}


# ------------------------------------------------------------------------------------------------ zero-shot runs
def test_zeroshot_writes_pred3_calls_and_run_log(tmp_path):
    root, out = make_root(tmp_path), str(tmp_path / "lockin" / "baselines")
    s = [crop_sha(root, "bim_s1", "window", f"T0{i:03d}") for i in range(4)]
    fake = FakeOllama({s[0]: [STATE["concrete"]], s[1]: [STATE["formwork"]],
                       s[2]: ["not json", STATE["starter_bars"]], s[3]: ['{"state": "slab"}']})
    log = zs(root, out, fake)
    pred_path = os.path.join(root, "bim_s1", "pred3_zs_qwen3vl8b.json")
    doc = read(pred_path)
    p = doc["pred"]["qwen3vl8b"]
    assert p == {"T0000": [1.0, 0.0, 0.0], "T0001": [0.0, 1.0, 0.0], "T0002": [0.0, 0.0, 1.0],
                 "T0003": [0.0, 0.0, 0.0]}
    assert doc["classes"] == list(SC.CLASSES) and doc["counts"]["pred"]["invalid"] == 1
    assert doc["invalid_codes"] == ["T0003"] and doc["model_digest"] == DIGESTS[Q3]
    assert doc["digest_deviation"] is None and doc["limit"] == 0
    assert len(fake.chats) == 1 + 1 + 2 + 4
    assert all(b["model"] == Q3 for b in fake.chats)
    last4 = fake.chats[-4:]                                         # the invalid crop: first try and 3 retries
    assert [b["options"]["temperature"] for b in last4] == [0.0, 0.3, 0.3, 0.3]
    assert [b["options"]["seed"] for b in last4] == [VB.BASE_SEED + k for k in range(4)]
    assert all(b["options"]["num_ctx"] == 8192 and b["options"]["num_predict"] == 64 for b in fake.chats)
    assert all(b["format"] == VB.SCHEMA and b["messages"][0]["content"] == VB.PROMPT for b in fake.chats)
    with open(os.path.join(root, "bim_s1", "crops", "T0000.jpg"), "rb") as f:
        assert base64.b64decode(fake.chats[0]["messages"][0]["images"][0]) == f.read()   # bytes as stored
    calls = read_lines(os.path.join(out, "zs_calls", "zs_qwen3vl8b_bim_s1_window.jsonl"))
    assert len(calls) == 4 and [c["pred"] for c in calls] == ["concrete", "formwork", "starter_bars", "invalid"]
    assert all(c["config_sha256"] == LB.config_sha256(Q3) for c in calls)
    run = read(os.path.join(out, "zs_runs", "zs_qwen3vl8b_bim_s1_window.json"))
    assert run["counts"]["answered_on_attempt"] == {"1": 2, "2": 1, "never": 1}
    assert run["pred3_sha256"] == hashlib.sha256(open(pred_path, "rb").read()).hexdigest()
    assert run["gpu_checks"] == 8 and log["counts"]["called"] == 4


def test_existing_outputs_are_refused_before_any_request(tmp_path):
    root, out = make_root(tmp_path), str(tmp_path / "out")
    zs(root, out, FakeOllama())
    for kw in ({}, {"calls_name": "another"}):
        fake = FakeOllama()
        with pytest.raises(LB.RefusedError):
            zs(root, out, fake, **kw)
        assert fake.urls == []


def test_transport_failure_keeps_calls_and_resume_needs_a_new_name(tmp_path):
    root, out = make_root(tmp_path), str(tmp_path / "out")
    s = [crop_sha(root, "bim_s1", "window", f"T0{i:03d}") for i in range(4)]
    replies = {s[0]: [STATE["formwork"]], s[1]: [STATE["concrete"]], s[2]: [STATE["starter_bars"]],
               s[3]: [STATE["formwork"]]}
    with pytest.raises(LB.TransportError):
        zs(root, out, FakeOllama(replies, fail_on_chat=3))
    old = os.path.join(out, "zs_calls", "zs_qwen3vl8b_bim_s1_window.jsonl")
    assert len(read_lines(old)) == 2
    assert not os.path.exists(os.path.join(root, "bim_s1", "pred3_zs_qwen3vl8b.json"))
    assert not os.path.exists(os.path.join(out, "zs_runs", "zs_qwen3vl8b_bim_s1_window.json"))
    fake = FakeOllama(replies)
    with pytest.raises(LB.RefusedError):                          # the same name is refused
        zs(root, out, fake, resume_from=old)
    assert fake.urls == []
    old_bytes = open(old, "rb").read()
    fake = FakeOllama(replies)
    log = zs(root, out, fake, calls_name="zs_qwen3vl8b_bim_s1_window_r1", resume_from=old)
    assert len(fake.chats) == 2 and set(fake.shas) == {s[2], s[3]}
    assert open(old, "rb").read() == old_bytes                     # the old log is never changed
    new = read_lines(os.path.join(out, "zs_calls", "zs_qwen3vl8b_bim_s1_window_r1.jsonl"))
    assert sum("reused_from" in r for r in new) == 2 and len(new) == 4
    assert log["resume"]["reusable"] == 2 and log["counts"]["reused"] == 2
    p = read(os.path.join(root, "bim_s1", "pred3_zs_qwen3vl8b.json"))["pred"]["qwen3vl8b"]
    assert p == {"T0000": [0.0, 1.0, 0.0], "T0001": [1.0, 0.0, 0.0], "T0002": [0.0, 0.0, 1.0],
                 "T0003": [0.0, 1.0, 0.0]}


def _old_log(tmp_path, root, **change):
    sha = crop_sha(root, "bim_s1", "window", "T0000")
    rec = {"key": {"model": Q3, "model_digest": DIGESTS[Q3], "prompt_sha256": VB.PROMPT_SHA256, "crop_sha256": sha},
           "config_sha256": LB.config_sha256(Q3), "model": Q3, "pred": "formwork", "answered_on_attempt": 1,
           "attempts": []}
    rec.update(change)
    path = tmp_path / "old.jsonl"
    path.write_bytes((json.dumps(rec) + "\n").encode("ascii"))
    return str(path)


def test_resume_never_reuses_another_config(tmp_path):
    root = make_root(tmp_path)
    fake = FakeOllama()
    with pytest.raises(LB.InputError):
        zs(root, str(tmp_path / "out"), fake, resume_from=_old_log(tmp_path, root, config_sha256="0" * 64))
    assert fake.chats == []


def test_resume_skips_a_torn_tail_but_not_a_broken_middle(tmp_path):
    root = make_root(tmp_path)
    old = _old_log(tmp_path, root)
    with open(old, "ab") as f:
        f.write(b'{"key": {"mod')                                  # torn last line, no newline
    fake = FakeOllama()
    log = zs(root, str(tmp_path / "out"), fake, resume_from=old)
    assert log["resume"]["torn_tail_skipped"] == 1 and len(fake.chats) == 3
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"{broken\n" + open(old, "rb").read().split(b"\n")[0] + b"\n")
    with pytest.raises(LB.InputError):
        zs(root, str(tmp_path / "out2"), FakeOllama(), test="bim_s2", resume_from=str(bad))


def test_digest_must_match_the_protocol_unless_a_recorded_deviation(tmp_path):
    root = make_root(tmp_path)
    other = {Q3: "deadbeef" * 8}
    fake = FakeOllama(models=other)
    with pytest.raises(LB.RefusedError):
        zs(root, str(tmp_path / "out"), fake)
    assert fake.chats == []
    zs(root, str(tmp_path / "out"), FakeOllama(models=other), allow_digest_mismatch=True, calls_name="dev")
    doc = read(os.path.join(root, "bim_s1", "pred3_zs_qwen3vl8b.json"))
    assert doc["digest_deviation"] == {"expected_prefix": "70e58e37beb1", "found": "deadbeef" * 8}


def test_missing_model_and_blocking_gpu_are_refused_before_any_chat(tmp_path):
    root = make_root(tmp_path)
    fake = FakeOllama(models={Q25: DIGESTS[Q25]})
    with pytest.raises(LB.RefusedError):
        zs(root, str(tmp_path / "o1"), fake)
    assert fake.chats == []
    fake = FakeOllama()
    block = {"ok": False, "processes": [{"pid": "9", "name": "python.exe", "class": "block"}],
             "blocking": [{"pid": "9", "name": "python.exe"}], "error": None}
    with pytest.raises(LB.RefusedError):
        zs(root, str(tmp_path / "o2"), fake, gpu_checker=lambda: block)
    assert fake.chats == []
    assert not os.path.exists(os.path.join(root, "bim_s1", "pred3_zs_qwen3vl8b.json"))


def test_non_local_host_is_refused_by_main(tmp_path):
    root = make_root(tmp_path)
    rc = LB.main(["zeroshot", "--model", Q3, "--test", "bim_s1", "--variant", "window", "--host",
                  "http://10.1.2.3:11434"], root=root, lockin=str(tmp_path / "lockin"), log=quiet)
    assert rc == 3


def test_limit_writes_only_to_smoke_and_duplicates_are_asked_once(tmp_path):
    root, out = make_root(tmp_path), str(tmp_path / "out")
    src = os.path.join(root, "bim_s1", "crops")
    with open(os.path.join(src, "T0000.jpg"), "rb") as f:
        data = f.read()
    with open(os.path.join(src, "T0001.jpg"), "wb") as f:          # same bytes for two codes
        f.write(data)
    fake = FakeOllama()
    log = zs(root, out, fake, limit=3)
    assert len(fake.chats) == 2 and log["counts"]["unique_crops"] == 2
    assert not os.path.exists(os.path.join(root, "bim_s1", "pred3_zs_qwen3vl8b.json"))
    doc = read(os.path.join(out, "smoke", "pred3_zs_qwen3vl8b_bim_s1_window.json"))
    assert doc["limit"] == 3 and len(doc["pred"]["qwen3vl8b"]) == 3


def test_mask_variant_path_and_agreement(tmp_path):
    root, out = make_root(tmp_path), str(tmp_path / "out")
    zs(root, out, FakeOllama())
    m = [crop_sha(root, "bim_s1", "mask", f"T0{i:03d}") for i in range(4)]
    log = zs(root, out, FakeOllama({m[0]: [STATE["formwork"]]}), variant="mask")
    assert os.path.isfile(os.path.join(root, "bim_s1_mask", "pred3_zs_qwen3vl8b_mask.json"))
    ag = log["agreement_with_other_variant"]
    assert ag["matched"] == 4 and ag["agree"] == 3


def test_crop_outside_its_folder_is_refused(tmp_path):
    root = make_root(tmp_path)
    rp = os.path.join(root, "bim_s1_mask", "rows.json")
    js = json.load(open(rp, encoding="utf-8"))
    js["rows"][0]["path"] = os.path.join(root, "bim_s1", "crops", "T0000.jpg")
    with open(rp, "wb") as f:
        f.write(json.dumps(js).encode("utf-8"))
    with pytest.raises(LB.InputError):
        zs(root, str(tmp_path / "out"), FakeOllama(), variant="mask")


# ------------------------------------------------------------------------------------------------ metrics
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_metrics4_is_the_frozen_metrics_without_invalid(seed):
    rng = np.random.default_rng(seed)
    y, p = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
    if seed == 2:
        y[y == 1] = 0                                               # a class absent from the labels
    frozen = SC.metrics(y, p)
    m = LB.metrics4(y, p)
    assert {k: m[k] for k in frozen} == frozen and m["n_invalid"] == 0
    own = LB._metrics_no_pred(y, p)
    assert {k: own[k] for k in frozen} == frozen


def test_metrics4_counts_invalid_as_wrong_and_positive_for_no_class():
    from sklearn.metrics import f1_score, recall_score

    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 3, 1, 0, 3, 3])
    m = LB.metrics4(y, p)
    assert m["accuracy"] == round(2 / 6, 4) and m["n_invalid"] == 3
    assert m["recall"] == {"dokulmus": 0.5, "kalipta": 0.5, "filiz": 0.0}
    assert m["macro_f1"] == round(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0), 4)
    assert m["balanced_accuracy"] == round(recall_score(y, p, labels=[0, 1, 2], average="macro"), 4)
    assert m["confusion"] == [[1, 0, 0], [1, 1, 0], [0, 0, 0]]
    assert m["invalid_by_true_class"] == {"dokulmus": 1, "kalipta": 0, "filiz": 2}
    assert SC.boot_bacc(np.array([0, 1, 2] * 10), np.full(30, 3)) == [0.0, 0.0]


# ------------------------------------------------------------------------------------------------ constant and score
def _trained(root, counts, tests=("bim_s1", "bim_s2"), scored=6):
    js = {"format": "realtest-score3/1", "tests": list(tests), "classes": list(SC.CLASSES), "label_counts": counts,
          "scored_crops": scored, "models": [
              {"variant": "window", "family": "dino", "arm": "isaac_varied", "storeys": list(tests), "n": scored,
               "accuracy": 0.9, "accuracy_ci": [0.5, 1.0], "balanced_accuracy": 0.95,
               "balanced_accuracy_ci": [0.6, 1.0], "macro_f1": 0.9, "recall": {}, "confusion": []},
              {"variant": "mask", "family": "jepa", "arm": "browser", "storeys": list(tests), "n": scored,
               "accuracy": 0.1, "accuracy_ci": [0.0, 0.4], "balanced_accuracy": 0.2,
               "balanced_accuracy_ci": [0.0, 0.5], "macro_f1": 0.1, "recall": {}, "confusion": []}]}
    with open(os.path.join(root, "scores3_s123.json"), "wb") as f:
        f.write(json.dumps(js).encode("utf-8"))


def test_constant_then_score_end_to_end(tmp_path):
    root, lockin = make_root(tmp_path), str(tmp_path / "lockin")
    tests = ["bim_s1", "bim_s2"]
    paths = LB.run_constant(tests, root=root, say=quiet)
    assert [os.path.basename(p) for p in paths] == ["pred3_const.json"] * 2
    with pytest.raises(LB.RefusedError):
        LB.run_constant(tests, root=root, say=quiet)
    c1 = read(paths[0])
    assert set(c1["pred"]) == set(LB.CONST_ARMS) and c1["pred"]["const_kalipta"]["T0002"] == [0.0, 1.0, 0.0]
    s = {t: [crop_sha(root, t, "window", f"T{ti}{i:03d}") for i in range(4)] for ti, t in enumerate(tests)}
    zs(root, str(tmp_path / "lockin" / "baselines"), FakeOllama({s["bim_s1"][1]: [STATE["formwork"]],
                                                                 s["bim_s1"][3]: ["junk"]}), model=Q25)
    zs(root, str(tmp_path / "lockin" / "baselines"), FakeOllama({s["bim_s2"][0]: [STATE["formwork"]],
                                                                 s["bim_s2"][3]: [STATE["starter_bars"]]}),
       model=Q25, test="bim_s2")
    lab, _, counts = LB.read_labels(tests, root)
    _trained(root, counts)
    res = LB.run_score(tests, "baselines_t", root=root, lockin=lockin, say=quiet)
    assert res["scored_crops"] == 6                                  # hatali and belirsiz left out
    assert counts["bim_s1"] == {"dokulmus": 1, "kalipta": 1, "filiz": 1, "belirsiz": 0, "hatali": 1}
    const = {m["arm"]: m for m in res["constant"]}
    assert const["const_dokulmus"]["accuracy"] == round(2 / 6, 4)
    assert const["const_dokulmus"]["balanced_accuracy"] == round(1 / 3, 4)
    assert const["const_kalipta"]["per_storey"]["bim_s1"]["n"] == 3
    (zw,) = res["zeroshot"]
    assert (zw["arm"], zw["variant"], zw["complete"]) == ("qwen25vl7b", "window", True)
    # labels: s1 T0000 dok, T0001 kal, T0003 fil; s2 T1000 kal, T1002 dok, T1003 fil
    # preds:  s1 dok, kal, invalid;            s2 kal, dok, fil
    assert zw["n"] == 6 and zw["n_invalid"] == 1 and zw["accuracy"] == round(5 / 6, 4)
    assert zw["recall"] == {"dokulmus": 1.0, "kalipta": 1.0, "filiz": 0.5}
    assert zw["invalid_by_true_class"]["filiz"] == 1
    assert len(res["missing_predictions"]) == 2 + 4                 # qwen2.5 mask x 2, qwen3 both variants x 2
    tr = res["trained_seed0"]
    assert tr["label_counts_match"] and tr["tests_match"] and tr["scored_crops_match"] and len(tr["models"]) == 2
    order = [(r["variant"], r["kind"]) for r in res["table"]]
    assert order[0] == ("window", "trained_seed0") and order[1] == ("window", "zeroshot")
    assert order[2] == ("mask", "trained_seed0") and all(v == "all" for v, _ in order[3:])
    out = os.path.join(lockin, "baselines_t.json")
    assert read(out)["format"] == "lockin-baselines/1"
    with pytest.raises(LB.RefusedError):
        LB.run_score(tests, "baselines_t", root=root, lockin=lockin, say=quiet)


def test_score_rejects_bad_vectors_smoke_files_and_flags_label_changes(tmp_path):
    root, lockin = make_root(tmp_path), str(tmp_path / "lockin")
    tests = ["bim_s1", "bim_s2"]
    zs(root, str(tmp_path / "b"), FakeOllama(), model=Q25)
    path = os.path.join(root, "bim_s1", "pred3_zs_qwen25vl7b.json")
    doc = read(path)
    doc["pred"]["qwen25vl7b"]["T0000"] = [0.5, 0.5, 0.0]
    os.replace(path, path + ".orig")
    with open(path, "wb") as f:
        f.write(json.dumps(doc).encode("utf-8"))
    with pytest.raises(LB.InputError):
        LB.score_baselines(tests, root=root, say=quiet)
    doc["pred"]["qwen25vl7b"]["T0000"] = [1.0, 0.0, 0.0]
    doc["limit"] = 2
    with open(path, "wb") as f:
        f.write(json.dumps(doc).encode("utf-8"))
    with pytest.raises(LB.InputError):
        LB.score_baselines(tests, root=root, say=quiet)
    os.replace(path + ".orig", path)
    _, _, counts = LB.read_labels(tests, root)
    counts["bim_s1"]["filiz"] += 1
    _trained(root, counts)
    res = LB.score_baselines(tests, root=root, say=quiet)
    assert res["trained_seed0"]["label_counts_match"] is False
    assert res["constant"] == [] and len(res["zeroshot"]) == 1 and res["zeroshot"][0]["complete"] is False


def test_main_constant_and_score_write_one_log_line_each(tmp_path):
    root, lockin = make_root(tmp_path), str(tmp_path / "lockin")
    lines = []
    assert LB.main(["constant", "--tests", "bim_s1,bim_s2"], root=root, lockin=lockin, log=lines.append) == 0
    assert LB.main(["score", "--tests", "bim_s1,bim_s2", "--out", "b"], root=root, lockin=lockin,
                   log=lines.append) == 0
    assert len(lines) == 2 and lines[0].startswith("samedata: lock-in baselines constant")
    assert lines[1].startswith("samedata: lock-in baselines scored")
    assert LB.main(["score", "--tests", "bim_s1,bim_s2", "--out", "b"], root=root, lockin=lockin,
                   log=lines.append) == 3
    assert LB.main(["constant", "--tests", "bim_s1_mask"], root=root, lockin=lockin, log=lines.append) == 1
    assert len(lines) == 2
