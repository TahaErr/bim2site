"""Tests of cmp_vlm.py (protocol D121 (d)). Synthetic data only: no GPU, no model loading, no real label or crop."""
from __future__ import annotations

import csv
import hashlib
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp_vlm as V  # noqa: E402

LIST_COLS = ["sample_id", "path", "sha256", "source", "floor", "column_id", "view_item", "split", "group", "label"]


def fake_rows(n_per_class, n_val=5):
    rows = []
    for c, n in n_per_class.items():
        for i in range(n):
            rows.append({"sample_id": f"g_{c}_{i:05d}", "path": f"X:/{c}/{i}.jpg", "sha256": "0" * 64,
                         "source": "gercekci-v2", "floor": "", "column_id": "", "view_item": "", "split": "train",
                         "group": "", "label": c})
        for i in range(n_val):
            rows.append({"sample_id": f"g_{c}_val{i}", "path": f"X:/{c}/v{i}.jpg", "sha256": "0" * 64,
                         "source": "gercekci-v2", "floor": "", "column_id": "", "view_item": "", "split": "val",
                         "group": "", "label": c})
    return rows


# ---------------------------------------------------------------- subsample
def test_draw_cap_and_train_only():
    rows = fake_rows({"concrete": 1500, "starter_bars": 40, "formwork": 1300})
    got = V.draw_rows(rows)
    n = {c: sum(r["label"] == c for r in got) for c in V.CLASSES}
    assert n == {"starter_bars": 40, "formwork": 1200, "concrete": 1200}
    assert all(r["split"] == "train" for r in got)
    assert len({r["sample_id"] for r in got}) == len(got)


def test_draw_deterministic_and_order_independent():
    rows = fake_rows({"concrete": 1500, "starter_bars": 40, "formwork": 1300})
    a = [r["sample_id"] for r in V.draw_rows(rows)]
    b = [r["sample_id"] for r in V.draw_rows(list(reversed(rows)))]
    assert a == b
    assert V.rows_sha256(V.draw_rows(rows)) == V.rows_sha256(V.draw_rows(list(reversed(rows))))
    assert a != sorted(a)                       # shuffled, not class blocks


def test_draw_follows_the_registered_generator():
    rows = fake_rows({"starter_bars": 30, "formwork": 20, "concrete": 10}, n_val=0)
    rng = np.random.default_rng(0)
    exp = []
    for c in ("starter_bars", "formwork", "concrete"):
        ids = sorted(r["sample_id"] for r in rows if r["label"] == c)
        exp += [ids[j] for j in rng.choice(len(ids), size=min(len(ids), 7), replace=False)]
    exp = [exp[j] for j in rng.permutation(len(exp))]
    assert [r["sample_id"] for r in V.draw_rows(rows, cap=7)] == exp


def test_draw_rejects_unknown_label_and_duplicate_id():
    rows = fake_rows({"concrete": 3}, n_val=0)
    with pytest.raises(ValueError):
        V.draw_rows(rows + [dict(rows[0], sample_id="x", label="erection_partial")])
    with pytest.raises(ValueError):
        V.draw_rows(rows + [dict(rows[0])])


def test_read_list_checks_columns(tmp_path):
    p = tmp_path / "l.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, LIST_COLS)
        w.writeheader()
        w.writerows(fake_rows({"concrete": 2}, n_val=1))
    assert len(V.read_list(str(p))) == 3
    p.write_text("sample_id,path\na,b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        V.read_list(str(p))


# ---------------------------------------------------------------- prompt
def test_prompt_constant():
    assert V.PROMPT == ("This is a crop of a photo from a building construction site. What is the state of the "
                        "vertical element (column or wall) at the centre of the image? Answer with one word: "
                        "concrete, formwork or starter.")
    assert V.CLASSES == ("starter_bars", "formwork", "concrete")
    assert V.ANSWER == {"starter_bars": "starter", "formwork": "formwork", "concrete": "concrete"}
    assert V.PROMPT_SHA256 == hashlib.sha256(V.PROMPT.encode("utf-8")).hexdigest()
    assert V.QWEN_REV == "66285546d2b821cf421d4f5eb2576359d3770cd3"
    assert V.MAX_PIXELS == 448 * 448 and V.MIN_PIXELS == 64 * 28 * 28
    assert V.LORA["r"] == 16 and V.LORA["lora_alpha"] == 32 and V.LORA["lora_dropout"] == 0.05
    assert V.TRAIN == {"lr": 1e-4, "weight_decay": 0.0, "epochs": 1, "batch": 8, "seed": 0, "cap": 1200}


def test_lora_targets_language_model_only():
    import re
    pat = re.compile(V.LORA["target_modules"])
    assert pat.fullmatch("model.language_model.layers.3.self_attn.q_proj")
    assert pat.fullmatch("model.language_model.layers.35.mlp.down_proj")
    assert not pat.fullmatch("model.visual.blocks.0.attn.qkv")
    assert not pat.fullmatch("model.visual.blocks.0.mlp.gate_proj")
    assert not pat.fullmatch("model.language_model.layers.3.self_attn.q_proj.lora_A")


# ---------------------------------------------------------------- readout
def test_pool_forms_is_logsumexp():
    assert V.pool_forms([-1.0, -3.0]) == pytest.approx(np.log(np.exp(-1.0) + np.exp(-3.0)))


def test_probs_softmax_argmax_and_mapping():
    # answer words in the order of V.CLASSES: starter, formwork, concrete
    ll = np.array([[-0.1, -5.0, -6.0], [-9.0, -2.0, -2.5], [-30.0, -20.0, -10.0]])
    p = V.probs_from_loglik(ll)
    assert p.shape == (3, 3)
    assert np.allclose(p.sum(1), 1.0)
    e = np.exp(ll[1])
    assert np.allclose(p[1], e / e.sum())
    assert [V.CLASSES[i] for i in p.argmax(1)] == ["starter_bars", "formwork", "concrete"]
    assert np.isfinite(V.probs_from_loglik(np.array([[-2000.0, -1000.0, -1001.0]]))).all()


def test_predictions_csv_format():
    p = V.probs_from_loglik(np.array([[-0.1, -5.0, -6.0], [-9.0, -2.0, -2.5]]))
    data = V.predictions_csv(["noise_1d_a_tour0", "noise_1d_b_tour0"], "cmp1_vlm3b_base", p)
    assert b"\r" not in data
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"))))
    assert rows[0] == ["crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete"]
    assert rows[1][:4] == ["noise_1d_a_tour0", "cmp1_vlm3b_base", "0", "starter_bars"]
    assert rows[2][:4] == ["noise_1d_b_tour0", "cmp1_vlm3b_base", "0", "formwork"]
    assert [float(v) for v in rows[2][4:]] == pytest.approx(list(p[1]), rel=1e-8)
    assert rows[1][4] == format(float(p[0, 0]), ".9g")


def test_restricted_decision():
    p = np.array([[0.8, 0.05, 0.15], [0.2, 0.5, 0.3], [0.5, 0.25, 0.25]])
    r = V.restrict(p)
    assert np.allclose(r, [[0.0, 0.25, 0.75], [0.0, 0.625, 0.375], [0.0, 0.5, 0.5]])
    rows = list(csv.DictReader(io.StringIO(V.predictions_csv(["a", "b", "c"], "m", r).decode("utf-8"))))
    assert [x["pred"] for x in rows] == ["concrete", "formwork", "formwork"]      # tie -> formwork (lower index)
    assert all(x["pred"] != "starter_bars" for x in rows)


# ---------------------------------------------------------------- GPU guard
HEAD = "pid, process_name, used_gpu_memory [MiB]\n"


def test_gpu_guard_text():
    assert V.gpu_blockers(HEAD + "1, C:\\Windows\\explorer.exe, [N/A]\n2, C:\\x\\python.exe, 900 MiB\n") == []
    assert V.gpu_blockers(HEAD + "7, C:\\Users\\u\\AppData\\Local\\Programs\\Ollama\\ollama.exe, 5000 MiB\n") != []
    assert V.gpu_blockers(HEAD + "7, C:\\x\\LLAMA-server.exe, [N/A]\n") != []
    assert V.gpu_blockers(HEAD) == []


def test_gpu_guard_refuses(monkeypatch):
    class R:
        returncode = 0
        stdout = HEAD + "7, C:\\x\\ollama_llama_server.exe, 5000 MiB\n"
    monkeypatch.setattr(V.subprocess, "run", lambda *a, **k: R())
    with pytest.raises(SystemExit):
        V.gpu_guard()
    R.stdout = HEAD + "1, C:\\Windows\\explorer.exe, [N/A]\n"
    V.gpu_guard()
    R.returncode = 9
    with pytest.raises(SystemExit):
        V.gpu_guard()


def test_gpu_guard_command(monkeypatch):
    seen = {}

    class R:
        returncode = 0
        stdout = HEAD

    def run(cmd, **k):
        seen["cmd"] = cmd
        return R()
    monkeypatch.setattr(V.subprocess, "run", run)
    V.gpu_guard()
    assert seen["cmd"] == ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"]


# ---------------------------------------------------------------- manifest, outputs, overwrite, freeze
def make_manifest(root, n=3, bad=None):
    rows = []
    for variant in ("noise", "zero"):
        for i in range(n):
            rel = f"work/out/cmp728/real/crops/{variant}/{variant}_{i}.jpg"
            p = os.path.join(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            data = f"{variant}{i}".encode()
            with open(p, "wb") as f:
                f.write(data)
            sha = hashlib.sha256(data).hexdigest()
            if bad == (variant, i):
                sha = "f" * 64
            rows.append({"crop_id": f"{variant}_{i}", "variant": variant, "crop_path": rel, "sha256": sha})
    m = os.path.join(root, "work/out/cmp728/real/crops_manifest.csv")
    with open(m, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["crop_id", "variant", "crop_path", "sha256"])
        w.writeheader()
        w.writerows(rows)
    return m


def test_manifest_read_and_sha_check(tmp_path):
    root = str(tmp_path)
    m = make_manifest(root)
    crops = V.read_crops(m, root, expect=6)
    assert [c["crop_id"] for c in crops][:2] == ["noise_0", "noise_1"]
    assert os.path.isabs(crops[0]["abs_path"])
    with pytest.raises(SystemExit):
        V.read_crops(m, root, expect=600)
    with pytest.raises(SystemExit):
        V.read_crops(make_manifest(root, bad=("zero", 1)), root, expect=6)


def test_write_predictions_and_refusal(tmp_path):
    out = str(tmp_path / "work" / "out" / "cmp728")
    ids = {"noise": ["noise_0", "noise_1"], "zero": ["zero_0", "zero_1"]}
    probs = {v: np.array([[0.7, 0.1, 0.2], [0.1, 0.6, 0.3]]) for v in ids}
    paths = V.write_predictions(out, "cmp1_vlm3b_base", ids, probs)
    assert len(paths) == 4
    plain = os.path.join(out, "preds_cmp", "noise", "cmp1_vlm3b_base_seed0.csv")
    rest = os.path.join(out, "preds_cmp_restricted", "zero", "cmp1_vlm3b_base_seed0.csv")
    assert os.path.isfile(plain) and os.path.isfile(rest)
    assert list(csv.DictReader(open(plain, encoding="utf-8")))[0]["pred"] == "starter_bars"
    assert list(csv.DictReader(open(rest, encoding="utf-8")))[0]["pred"] == "concrete"
    before = open(plain, "rb").read()
    with pytest.raises(SystemExit):
        V.write_predictions(out, "cmp1_vlm3b_base", ids, {v: p[::-1] for v, p in probs.items()})
    assert open(plain, "rb").read() == before
    with pytest.raises(SystemExit):                 # one existing file is enough to refuse, before any write
        os.remove(plain)
        V.write_predictions(out, "cmp1_vlm3b_base", ids, probs)
    assert not os.path.exists(plain)


def test_unknown_model_refused(tmp_path):
    with pytest.raises(SystemExit):
        V.pred_paths(str(tmp_path), "cmp2_real")


def test_train_refuses_existing_adapter_dir(tmp_path):
    out = str(tmp_path)
    d = V.adapter_dir(out)
    assert d.replace("\\", "/").endswith("cmp/vlm/cmp1_vlm3b_gercekci")
    V.refuse_existing_adapter(out)                  # nothing there: fine
    os.makedirs(d)
    V.refuse_existing_adapter(out)                  # empty folder: fine
    open(os.path.join(d, "train_log.json"), "w").close()
    with pytest.raises(SystemExit):
        V.refuse_existing_adapter(out)


def test_freeze(tmp_path):
    root = str(tmp_path)
    out = os.path.join(root, "work", "out", "cmp728")
    ids = {"noise": ["noise_0"], "zero": ["zero_0"]}
    probs = {v: np.array([[0.7, 0.1, 0.2]]) for v in ids}
    with pytest.raises(SystemExit):                 # nothing to freeze
        V.freeze(root, out)
    V.write_predictions(out, "cmp1_vlm3b_base", ids, probs)
    f = V.freeze(root, out)
    assert f.replace("\\", "/").endswith("work/out/cmp728/freeze/cmp_vlm_preds.sha256")
    lines = open(f, encoding="utf-8").read().splitlines()
    assert lines[0].startswith("#")
    body = [ln for ln in lines if not ln.startswith("#")]
    assert len(body) == 4
    for ln in body:
        h, rel = ln.split(" *")
        assert "\\" not in rel and rel.startswith("work/out/cmp728/preds_cmp")
        assert hashlib.sha256(open(os.path.join(root, rel), "rb").read()).hexdigest() == h
    assert body == sorted(body, key=lambda s: s.split(" *")[1])
    with pytest.raises(SystemExit):                 # never rewritten
        V.freeze(root, out)


def test_cli_parser():
    ap = V.build_parser()
    assert ap.parse_args(["train"]).dry_run is False
    assert ap.parse_args(["train", "--dry-run"]).dry_run is True
    assert ap.parse_args(["predict", "--model", "cmp1_vlm3b_base"]).model == "cmp1_vlm3b_base"
    with pytest.raises(SystemExit):
        ap.parse_args(["predict", "--model", "sft3"])
    assert ap.parse_args(["freeze"]).cmd == "freeze"


def test_no_phd_import_and_no_ollama_call():
    src = open(V.__file__, encoding="utf-8").read()
    for bad in ("import p2_common", "import demo_vlm", "import mf_common", "import p2_lora", "11434", "api/chat",
                "ollama stop", "ollama ps"):
        assert bad not in src


# ---------------------------------------------------------------- model path with a fake processor and model (CPU)
# The loss mask of make_batch and the index arithmetic of score_crops, pinned without a GPU and without the real
# model: a character tokenizer (<|im_end|> is one token), left padding, and a bigram "model" whose logits at a
# position depend only on the token at that position.
END_ID, PAD_ID, VOCAB = 128, 129, 130


def _tok(text):
    ids = []
    for k, part in enumerate(text.split(V.END)):
        ids += ([END_ID] if k else []) + [ord(ch) for ch in part]
    return ids


class _Batch(dict):
    def to(self, device):
        return self


class _Tokenizer:
    def __call__(self, text, add_special_tokens=False):
        class R:
            input_ids = _tok(text)
        return R


class _Processor:
    tokenizer = _Tokenizer()

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "U:" + msgs[0]["content"][1]["text"][:20] + V.END + "A:"

    def __call__(self, text, images, return_tensors="pt", padding=True):
        import torch
        assert len(text) == len(images)
        seqs = [_tok(t) for t in text]
        width = max(map(len, seqs))
        return _Batch(input_ids=torch.tensor([[PAD_ID] * (width - len(s)) + s for s in seqs]),
                      attention_mask=torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs]))


def _torch():
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    return pytest.importorskip("torch")


def test_make_batch_loss_falls_on_answer_and_end_only(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(V, "open_rgb", lambda p: None)
    answers = ["starter", "formwork", "concrete", "starter"]
    b = V.make_batch(_Processor(), ["a", "b", "c", "d"], answers)
    ids, labels = b["input_ids"], b["labels"]
    assert labels.shape == ids.shape
    assert bool((ids[0] == PAD_ID).any())           # 'starter' is shorter than 'formwork': real left padding
    for i, a in enumerate(answers):
        n = len(a) + 1                              # the answer's characters and <|im_end|>
        assert labels[i, -n:].tolist() == [ord(ch) for ch in a] + [END_ID]
        assert bool((labels[i, :-n] == -100).all())  # prompt and padding carry no loss
    assert int((labels != -100).sum()) == sum(len(a) + 1 for a in answers)


def test_score_crops_is_the_full_word_loglik(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(V, "open_rgb", lambda p: None)
    table = torch.from_numpy(np.random.default_rng(3).normal(size=(VOCAB, VOCAB)) * 2.0)

    class Model:
        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            class O:
                logits = table[input_ids]           # (rows, positions, vocabulary): bigram scores
            return O

    proc = _Processor()
    got = V.score_crops(Model(), proc, ["a", "b"], log_every=0)
    lsm = table.numpy() - np.log(np.exp(table.numpy()).sum(axis=1, keepdims=True))
    base = proc.apply_chat_template([{"content": [None, {"text": V.PROMPT}]}])

    def loglik(word):                               # log P(word + <|im_end|> | prompt), token by token
        seq, n = _tok(base + word + V.END), len(word) + 1
        return sum(lsm[seq[t - 1], seq[t]] for t in range(len(seq) - n, len(seq)))

    want = [np.logaddexp(loglik(V.ANSWER[c]), loglik(V.ANSWER[c].capitalize())) for c in V.CLASSES]
    assert got.shape == (2, 3)
    np.testing.assert_allclose(got, [want, want], rtol=0, atol=1e-4)   # the readout sums in float32
    assert len({round(w, 6) for w in want}) == 3    # the three words really differ in this fake model
