"""test_latency.py -- CMP 728: tests of latency.py (study E6, protocol D59). Plain asserts, no test framework (pytest
also collects them). CPU only: CUDA is hidden before torch can start, no GPU benchmark runs, Ollama is never called.

Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python -B scripts/cmp728/test_latency.py
Covers:
- the source names no sealed or held-back path and never reads a VLM record's answer fields; the imported course
  modules are their frozen versions (freeze/step1_code.sha256);
- the timing harness on a dummy function with a fake clock (warm-up untimed, sync before and inside the timer, the
  hook between warm-up and timed calls, GC off only while timing, the number of calls) and with the real clock;
  summarize and pass_summary;
- the fixed-batch draw (deterministic, sorted, unique, seed-dependent, refusal when too few rows);
- log parsing on synthetic files: .stamps lines (hash lines, labels with spaces, exit codes, durations), the simulator
  log line, calls.jsonl prefix hashing, the VLM source parser (registered prefix, each run's own lines, the call of
  a stopped run, cold vs warm, Kat_1 only: a non-Kat_1 record is counted and its line is never parsed, even when it
  is not JSON; the crop key located in the raw bytes, exactly once, and equal to the parsed one; another config and
  a record outside its run's window stop the step; appended records, a rewritten cache, a frozen copy that is a
  prefix, a manifest that changed), the robot cross-check (and its refusal of disagreeing sources), the simulator
  (worker time), head-training, twin-training and feature-run readers, and the check that the offline cost counts
  exactly the three simulator feature sets whose sidecars name the frozen .npz (freeze step 2b);
- the same parsers on the REAL logs, read-only and printing nothing: every registered prefix is found, the VLM
  records used are exactly the Kat_1 records (keys located in the raw bytes, no record parsed by the test), both
  consistency counts are 0, the three simulator sidecars match freeze step 2b, and the recorded facts the protocol
  states (30,000 poses x 3 arms in 1,612 s; 9 heads; 2 floors x 3 tours) come out;
- MAC counting on a dummy ViT (exact) and on the real DINOv2 ViT-S/14 structure loaded on the CPU (no forward pass),
  parameter and MAC counts of the MLP head, the feature comparison, the GPU-idle rule (with vlm_baseline's own
  classifier; an Ollama process always blocks, an Ollama name cannot be allowed), the utilisation rule and the
  nvidia-smi parser on fake outputs;
- the heads step on synthetic heads saved in train_head's format (real load_head / predict_proba) with its built-in
  check at the 1e-5 tolerance (inside passes, outside refuses) and its refusals; the real heads reproduce their
  registered simulator predictions on the fixed batch (no timing); the dinov2 step end to end on the CPU with a stub
  extractor (bytes -> preprocess -> model -> features), its reproduction check and refusal, and its refusals before
  any model is loaded (busy GPU process, utilisation above 5 % or unknown, an Ollama name in --gpu-allow), also in a
  fresh subprocess, where torch is shown not to be imported when the GPU checks run nor after the refusal; the real
  fixed batch (84 / 83 / 89 crops, ids sha256 7b6d38353bc2..., labels equal in every arm) and its registered
  features and preprocessing inputs exist with the frozen hashes; preflight passes on the real tree;
- the report from parts (missing parts, parts of another script version, parts of another run and parts whose step
  did not exit with 0 in the run are reported as not run) and its markdown wording;
- run ids and stamps: the run state of logs/latency.stamps and the guard that lets a step run only inside the open
  run-all; run-all and the step entry points refuse a wrong sha256, a missing or foreign run id and an Ollama name in
  --gpu-allow, and write nothing; a dry run-all (fake runner) stamps the script, the frozen inputs and 'begin <run
  id>', passes --expect-sha256 and --run-id, gives only dinov2 the GPU, finds each step's guard open, and stops at
  the first failure; the subprocess plumbing on refusing steps.
Temporary files go to a fresh folder in the system temp directory and are removed.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only, before torch can start
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import contextlib  # noqa: E402
import csv  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from types import SimpleNamespace  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import latency as LT  # noqa: E402

OUT = LT.OUT
OWN = LT.sha256_file(LT.SCRIPT)
CROP_KEY = re.compile(rb'"crop_sha256": "([0-9a-f]{64})"')   # the tests' own copy of the record-key pattern


# ------------------------------------------------------------------------------------------------ helpers
class Tmp:
    def __enter__(self):
        self.path = tempfile.mkdtemp(prefix="latency_test_")
        return self.path

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)
        return False


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def write_json(path: str, obj) -> None:
    write_bytes(path, json.dumps(obj, indent=1).encode("utf-8"))


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def quiet(fn, *a, **k):
    """fn(*a, **k) with stdout and stderr swallowed (refusal messages, argparse usage)."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **k)


def tiny_jpeg(rng, w=16, h=12, q=90) -> bytes:
    from PIL import Image
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=q)
    return buf.getvalue()


def write_npz(path: str, ids, feats, shas, meta: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, ids=np.array(ids, dtype=str), feats=np.asarray(feats, dtype=np.float32),
             sha256=np.array(shas, dtype="<U64"), meta=np.array(json.dumps(meta)))


def write_stamps(root: str, run_id: str, exits=(), extra=()) -> str:
    """logs/latency.stamps as run-all writes it: header, script hash, 'begin <run id>', then '<step> exit=N' lines."""
    lines = ["# latency (E6, D59) run-all, started 2026-11-29 01:00:00", f"{OWN} *scripts/cmp728/latency.py",
             f"begin {run_id}"]
    lines += [f"{s} exit={rc} 2026-11-29 01:00:{10 + i:02d}" for i, (s, rc) in enumerate(exits)]
    lines += list(extra)
    p = os.path.join(root, "logs", "latency.stamps")
    write_bytes(p, ("\n".join(lines) + "\n").encode("utf-8"))
    return p


def make_sim_tree(root: str, *, n_val: int = 300, n_train: int = 12, images: bool = False, feature_fn=None,
                  seed: int = 7) -> dict:
    """sim/<arm>/manifest.csv (+ tiny JPEGs) and features/sim_<arm>.npz. Returns {arm: {ids, X, shas}}."""
    rng = np.random.default_rng(seed)
    n = n_val + n_train
    ids = [f"s{i:05d}" for i in range(n)]
    split = ["train"] * n_train + ["val"] * n_val
    out = {}
    for a, arm in enumerate(LT.ARMS):
        rows, shas, feats = [], [], []
        for i, sid in enumerate(ids):
            if images:
                data = tiny_jpeg(rng, q=90 if arm == "plain" else 60 + 10 * a)
                p = os.path.join(root, "sim", arm, "img", f"{sid}.jpg")
                write_bytes(p, data)
                sha = sha_bytes(data)
                feats.append(feature_fn(data) if feature_fn else rng.standard_normal(768))
            else:
                p = os.path.join(root, "sim", arm, "img", f"{sid}.jpg")
                sha = sha_bytes(f"{arm}/{sid}".encode())
                feats.append(rng.standard_normal(768))
            rows.append({"sample_id": sid, "split": split[i], "label": LT.CLASSES[i % 3], "img": p, "sha256": sha})
            shas.append(sha)
        write_csv(os.path.join(root, "sim", arm, "manifest.csv"), rows)
        X = np.asarray(feats, dtype=np.float32)
        write_npz(os.path.join(root, "features", f"sim_{arm}.npz"), ids, X, shas,
                  {"set": f"sim_{arm}", "sha256": {"checkpoint": "c" * 64, "script": "s" * 64}})
        out[arm] = {"ids": ids, "X": X, "shas": shas, "split": split}
    return out


# ------------------------------------------------------------------------------------------------ source and frozen
def test_source_and_frozen_imports():
    with open(LT.SCRIPT, encoding="utf-8") as f:
        src = f.read()
    low = src.lower()
    for bad in ("closed_keys", "closed_labels", "closed_scores", "key_dir", "sealed", "p2_student", "visit2",
                "devkat1", "label_source_kat1", "docs/reports", "closed-page-1", "closed_page_2", "floor_states"):
        assert bad not in low, bad
    for field in ('["pred"]', "['pred']", 'get("pred")', '["raw"]', "['raw']", 'get("raw")'):
        assert field not in src, field                    # a VLM record's answer is never read
    frozen = {}
    with open(os.path.join(OUT, "freeze", "step1_code.sha256"), encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                s, p = line.strip().split(" *", 1)
                frozen[p] = s
    for name in LT.FROZEN_IMPORTS:
        assert LT.sha256_file(os.path.join(HERE, name)) == frozen[f"scripts/cmp728/{name}"], name


# ------------------------------------------------------------------------------------------------ harness
def test_time_calls_fake_clock():
    clock = SimpleNamespace(t=0.0)
    events, gc_state = [], []
    counter = {"n": 0}

    def fn():
        counter["n"] += 1
        events.append("fn")
        gc_state.append(gc.isenabled())
        clock.t += 0.5
        return counter["n"]

    def sync():
        events.append("sync")
        clock.t += 0.1

    def before():
        events.append("before")

    assert gc.isenabled()
    times, out = LT.time_calls(fn, warmup=2, repeats=3, sync=sync, clock=lambda: clock.t, before_timed=before)
    assert len(times) == 3 and all(abs(t - 0.6) < 1e-12 for t in times), times   # fn + trailing sync, not leading
    assert out == 5
    assert events == ["fn", "fn", "before"] + ["sync", "fn", "sync"] * 3, events
    assert gc_state == [True, True, False, False, False], gc_state
    assert gc.isenabled()
    t2, _ = LT.time_calls(fn, warmup=0, repeats=1, clock=lambda: clock.t)
    assert abs(t2[0] - 0.5) < 1e-12
    raises(ValueError, LT.time_calls, fn, warmup=0, repeats=0)
    raises(ValueError, LT.time_calls, fn, warmup=-1, repeats=1)


def test_time_calls_real_clock_and_summaries():
    x = np.arange(20000, dtype=np.float64)
    times, out = LT.time_calls(lambda: float(np.sqrt(x).sum()), warmup=1, repeats=5)
    assert len(times) == 5 and all(t > 0 for t in times) and out > 0
    s = LT.summarize([1, 2, 3, 4, None, float("nan")])
    assert s["n"] == 4 and s["median"] == 2.5 and s["min"] == 1 and s["max"] == 4
    assert abs(s["std"] - np.std([1, 2, 3, 4], ddof=1)) < 1e-12 and abs(s["p90"] - 3.7) < 1e-12
    assert LT.summarize([]) == {"n": 0} and LT.summarize([7])["std"] == 0.0
    ps = LT.pass_summary([2.0, 4.0, 3.0], 4, [0.5] * 12, 1)
    assert ps["per_item_s"]["median"] == 0.75 and ps["items_per_s"] == 4 / 3.0
    assert ps["call_s"]["n"] == 12 and ps["items_per_call"] == 1 and ps["pass_s"] == [2.0, 4.0, 3.0]


def test_select_batch():
    rows = [{"i": i} for i in range(3000)]
    a = LT.select_batch(rows, 256, 20261129)
    b = LT.select_batch(rows, 256, 20261129)
    c = LT.select_batch(rows, 256, 1)
    assert a == b and a != c and len(a) == 256 and len(set(a)) == 256 and a == sorted(a)
    assert all(0 <= i < 3000 for i in a)
    raises(LT.InputError, LT.select_batch, rows[:10], 256, 1)


# ------------------------------------------------------------------------------------------------ log parsing
def test_parse_stamps_and_durations():
    text = "\n".join([
        "# a comment 2026-11-28 01:00:00",
        "6cdbe4fda0fb3daba8053638ec0d15a4ca9947bf668307daa59a16d1461d2418 *scripts/cmp728/twin_prep.py",
        "begin 2026-11-28 02:44:37",
        "prep_1d exit=0 2026-11-28 02:44:44",
        "c945ba5147fe5aedb19b7fb6f21ee09b9f52676ccc3b10145955878f7f50019a *work/out/x.txt",
        "brush_1d exit=0 2026-11-28 02:58:21",
        "resume (steps 6-9 by hand, --gpu-allow ksdeui.exe added) 2026-11-28 03:00:00",
        "vlm_noise exit=3 2026-11-28 03:00:05",
        "no timestamp here",
        "train-all start 2026-11-28 04:37:13",
        "train-all exit=0 2026-11-28 04:38:20"])
    e = LT.parse_stamps(text)
    assert [x["name"] for x in e] == ["begin", "prep_1d", "brush_1d", "resume", "vlm_noise", "train-all",
                                      "train-all"]
    assert [x["exit"] for x in e] == [None, 0, 0, None, 3, None, 0]
    d = LT.stamp_durations(e)
    assert d[0]["seconds"] is None and d[1]["seconds"] == 7 and d[2]["seconds"] == 817
    assert d[3]["label"].startswith("resume (steps 6-9") and d[4]["seconds"] == 5 and d[6]["seconds"] == 67


def test_parse_sim_log():
    text = ("2026-11-28 04:03:29 start n=30000 workers=14 view_rule=p0 out_root=x recorded=0\n"
            "2026-11-28 04:30:21 progress 30000/30000 (100.0%) 18.61 samples/s\n"
            "2026-11-28 04:30:21 generated 30000 samples in 1612.0 s (18.61 samples/s overall, 18.70 samples/s "
            "after warm-up; cpu s per sample: pose 0.063 render 0.678 write 0.007)\n")
    p = LT.parse_sim_log(text)
    assert p["start"] == {"n": 30000, "workers": 14}
    g = p["generated"]
    assert g["samples"] == 30000 and g["wall_s"] == 1612.0 and g["rate_steady"] == 18.70
    assert g["cpu_s_per_sample"] == {"pose": 0.063, "render": 0.678, "write": 0.007}
    assert LT.parse_sim_log("nothing") == {"start": None, "generated": None}


def test_prefix_line_counts():
    with Tmp() as d:
        p = os.path.join(d, "c.jsonl")
        lines = [b'{"a":1}\n', b'{"a":2}\n', b'{"a":3}\n']
        write_bytes(p, b"".join(lines))
        want = {k: sha_bytes(b"".join(lines[:k])) for k in range(4)}
        found, n = LT.prefix_line_counts(p, list(want.values()) + ["0" * 64])
        assert n == 3 and found == {want[k]: k for k in range(4)}


def _vlm_record(sha, *, wall, server_s, load_s, prompt="p" * 64, digest="d" * 64, config="c" * 64,
                time_s="2026-11-28T04:08:40+03:00", attempts=None):
    att = attempts if attempts is not None else [{
        "attempt": 1, "wall_s": wall, "total_duration_ns": int(round(server_s * 1e9)),
        "load_duration_ns": int(round(load_s * 1e9)), "prompt_eval_count": 1197, "eval_count": 7}]
    return {"key": {"model_digest": digest, "prompt_sha256": prompt, "crop_sha256": sha}, "config_sha256": config,
            "time": time_s, "attempts": att, "answered_on_attempt": 1}


def make_vlm_tree(root: str):
    """real/crops_manifest.csv + vlm/calls.jsonl + vlm/run_{noise,zero}.json: a cold call of a stopped run (Kat_1),
    a noise run (3 Kat_1, 2 Kat_2 calls) and a zero run (1 Kat_1, 1 Kat_2 call)."""
    k1 = [sha_bytes(f"k1_{i}".encode()) for i in range(5)]
    k2 = [sha_bytes(f"k2_{i}".encode()) for i in range(3)]
    rows = [{"crop_id": f"noise_1d_S{i}", "variant": "noise", "floor": "Kat_1", "sha256": s} for i, s in enumerate(k1)]
    rows += [{"crop_id": f"noise_2d_S{i}", "variant": "noise", "floor": "Kat_2", "sha256": s} for i, s in enumerate(k2)]
    man = os.path.join(root, "real", "crops_manifest.csv")
    write_csv(man, rows)
    msha = LT.sha256_file(man)
    # Kat_2 records carry absurd values and even malformed attempts: none of it may reach the statistics
    bad = [{"attempt": 1, "wall_s": "not a number"}]
    recs = [_vlm_record(k1[0], wall=10.5, server_s=10.4, load_s=9.8, time_s="2026-11-28T04:07:41+03:00"),
            _vlm_record(k1[1], wall=0.50, server_s=0.48, load_s=0.01),
            _vlm_record(k2[0], wall=999.0, server_s=0, load_s=0, attempts=bad),
            _vlm_record(k1[2], wall=0.60, server_s=0.57, load_s=0.01),
            _vlm_record(k2[1], wall=999.0, server_s=0, load_s=0, attempts=bad),
            _vlm_record(k1[3], wall=0.70, server_s=0.66, load_s=0.02),
            _vlm_record(k2[2], wall=999.0, server_s=0, load_s=0, attempts=bad, time_s="2026-11-28T04:12:00+03:00"),
            _vlm_record(k1[4], wall=0.40, server_s=0.39, load_s=0.01, time_s="2026-11-28T04:12:10+03:00")]
    lines = [(json.dumps(r) + "\n").encode() for r in recs]
    calls = os.path.join(root, "vlm", "calls.jsonl")
    write_bytes(calls, b"".join(lines))
    common = {"manifest": man, "manifest_sha256": msha, "model": "qwen2.5vl:7b", "model_digest": "d" * 64,
              "prompt_sha256": "p" * 64, "config_sha256": "c" * 64, "ollama_version": "0.40.16",
              "options_first": {"temperature": 0.0}, "keep_alive": "30m", "host": "http://127.0.0.1:11434"}
    write_json(os.path.join(root, "vlm", "run_noise.json"), dict(
        common, variant="noise", started="2026-11-28T04:08:34+03:00", finished="2026-11-28T04:11:41+03:00",
        cache_sha256=sha_bytes(b"".join(lines[:6])), counts={"called": 5}))
    write_json(os.path.join(root, "vlm", "run_zero.json"), dict(
        common, variant="zero", started="2026-11-28T04:11:41+03:00", finished="2026-11-28T04:13:22+03:00",
        cache_sha256=sha_bytes(b"".join(lines)), counts={"called": 2}))
    return calls, lines, k1, k2


def rewrite_calls(root: str, lines: list[bytes]) -> None:
    """vlm/calls.jsonl from `lines`, with both run logs re-pointed at its prefixes (noise: 6 lines, zero: all)."""
    write_bytes(os.path.join(root, "vlm", "calls.jsonl"), b"".join(lines))
    for v, k in (("noise", 6), ("zero", len(lines))):
        p = os.path.join(root, "vlm", f"run_{v}.json")
        j = LT.read_json(p)
        j["cache_sha256"] = sha_bytes(b"".join(lines[:k]))
        write_json(p, j)


def test_vlm_source_synthetic():
    with Tmp() as d:
        calls, lines, k1, k2 = make_vlm_tree(d)
        vdir = os.path.join(d, "vlm")
        s = LT.vlm_source("real", vdir, d, {})
        assert s["registered_lines"] == 8 and s["lines_after_registered"] == 0
        assert [r["own_lines"] for r in s["runs"]] == [[2, 6], [7, 8]]
        assert s["n_records_used"] == 5 and s["n_records_not_used"] == 3 and s["n_records_other_config"] == 0
        assert s["n_cold"] == 1 and s["cold"]["load_s"]["max"] == 9.8 and s["cold"]["wall_s"]["max"] == 10.5
        assert s["warm"]["wall_s"]["n"] == 4 and abs(s["warm"]["wall_s"]["median"] - 0.55) < 1e-12
        assert abs(s["warm"]["server_s"]["median"] - 0.525) < 1e-9
        assert abs(s["warm"]["overhead_s"]["max"] - 0.04) < 1e-9
        assert s["by_run"]["noise"]["n"] == 3 and s["by_run"]["zero"]["n"] == 1
        assert s["by_run"]["not in a run log"] == {"n": 1, "n_cold": 1, "warm_wall_s": {"n": 0}}
        assert s["n_run_records_outside_run_window"] == 0
        assert s["prompt_eval_count"] == {"1197": 5} and s["attempts"] == {"1": 5}
        assert s["calls"]["freeze"] == "not listed"
        assert s["all"]["wall_s"]["max"] < 100 and s["all"]["server_s"]["max"] < 100      # no Kat_2 value got in
        assert s["eval_count"]["n"] == 5 and s["eval_count"]["max"] == 7
        # a frozen copy: equal, then appended (records of a later study are excluded and counted)
        idx = {"work/out/cmp728/vlm/calls.jsonl": [(LT.sha256_file(calls), "vlm_preds.sha256")]}
        assert LT.vlm_source("real", vdir, d, idx)["calls"]["freeze"] == "match"
        with open(calls, "ab") as f:
            f.write((json.dumps(_vlm_record(sha_bytes(b"k1_0"), wall=5.0, server_s=5.0, load_s=0.0)) + "\n").encode())
        s2 = LT.vlm_source("real", vdir, d, idx)
        assert s2["lines_after_registered"] == 1 and s2["n_records_used"] == 5
        assert s2["calls"]["freeze"].startswith("the frozen copy is a prefix")
        recs = [json.loads(x) for x in lines]

        def variant(i, new_line: bytes) -> list[bytes]:
            out = list(lines)
            out[i] = new_line
            return out

        # a non-Kat_1 line is only counted and never parsed: even a line that is not JSON at all passes
        torn = b'{"attempts": [{"raw": "' + b"x" * 40 + b'", "key": {"crop_sha256": "' + k2[0].encode() + b'"}, oops\n'
        rewrite_calls(d, variant(2, torn))
        s3 = LT.vlm_source("real", vdir, d, {})
        assert s3["n_records_used"] == 5 and s3["n_records_not_used"] == 3
        # the key must occur exactly once in the raw line, in vlm_baseline's byte form
        for bad_line in ((json.dumps(recs[2], separators=(",", ":")) + "\n").encode(),       # 0 occurrences
                         (json.dumps(dict(recs[2], extra={"crop_sha256": k2[1]})) + "\n").encode()):   # 2
            rewrite_calls(d, variant(2, bad_line))
            e = raises(LT.InputError, LT.vlm_source, "real", vdir, d, {})
            assert "line 3" in str(e) and "crop_sha256" in str(e), e
        # a Kat_1 record whose parsed key is not the crop located in the line
        compact = json.dumps(recs[1]).replace(f'"crop_sha256": "{k1[1]}"', f'"crop_sha256":"{k1[4]}"')
        mixed = ('{"crop_sha256": "' + k1[1] + '", ' + compact[1:] + "\n").encode()
        assert len(CROP_KEY.findall(mixed)) == 1 and json.loads(mixed)["key"]["crop_sha256"] == k1[4]
        rewrite_calls(d, variant(1, mixed))
        e = raises(LT.InputError, LT.vlm_source, "real", vdir, d, {})
        assert "line 2" in str(e) and "not the one located" in str(e), e
        # another config inside the registered prefix stops the step (it was only counted before)
        rewrite_calls(d, variant(3, (json.dumps(dict(recs[3], config_sha256="e" * 64)) + "\n").encode()))
        e = raises(LT.InputError, LT.vlm_source, "real", vdir, d, {})
        assert "1 Kat_1 records whose (model digest, prompt sha256, config sha256) differ" in str(e)
        assert "lines [4]" in str(e), e
        # a record of the noise run outside its window (and one without a time) stop the step too
        for t in ("2026-11-28T05:00:00+03:00", None):
            r5 = dict(recs[5], time=t) if t else {k: v for k, v in recs[5].items() if k != "time"}
            rewrite_calls(d, variant(5, (json.dumps(r5) + "\n").encode()))
            e = raises(LT.InputError, LT.vlm_source, "real", vdir, d, {})
            assert "1 records of a run outside its started-finished window (lines [6])" in str(e), e
        # the call of the stopped run (not in a run log) has no window: its time is not tested
        rewrite_calls(d, variant(0, (json.dumps(dict(recs[0], time="2026-11-28T01:00:00+03:00")) + "\n").encode()))
        assert LT.vlm_source("real", vdir, d, {})["n_records_used"] == 5
        # a rewritten (not appended) cache, a frozen copy that is no prefix, a changed manifest
        rewrite_calls(d, lines)
        write_bytes(calls, b"".join(reversed(lines)))
        raises(LT.InputError, LT.vlm_source, "real", vdir, d, {})
        write_bytes(calls, b"".join(lines))
        raises(LT.InputError, LT.vlm_source, "real", vdir, d,
               {"work/out/cmp728/vlm/calls.jsonl": [("0" * 64, "vlm_preds.sha256")]})
        assert LT.vlm_source("real", vdir, d, {})["n_records_used"] == 5
        with open(os.path.join(d, "real", "crops_manifest.csv"), "a", encoding="utf-8") as f:
            f.write("x,noise,Kat_1,abc\n")
        raises(LT.InputError, LT.vlm_source, "real", vdir, d, {})


def make_robot_tree(root: str) -> None:
    tours = {"floors": {}}
    stats = {"tours": {}, "inputs_sha256": {}}
    for floor, fc in (("Kat_1", "1d"), ("Kat_2", "2d")):
        F = {"floor_code": fc, "tours": {}}
        for k in range(2):
            t = np.arange(0, 101) * 0.05
            x = np.linspace(0, 2.0 + k, 101)
            y = np.zeros(101)
            p = os.path.join(root, "real", f"traj_{fc}_tour{k}.npz")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez(p, t=t, x=x, y=y, psi=y, v=y, omega=y)
            stats["inputs_sha256"][os.path.basename(p)] = LT.sha256_file(p)
            dur, path = float(t[-1] - t[0]), float(np.abs(np.diff(x)).sum())
            cols = {"a": {"status": "captured", "time_s": 2.0, "path_length_m": path * 0.4, "planned_length_m": 1.0},
                    "b": {"status": "captured", "time_s": 3.0, "path_length_m": path * 0.6, "planned_length_m": 2.0},
                    "c": {"status": "unreachable", "time_s": None, "path_length_m": None, "planned_length_m": None}}
            F["tours"][f"tour{k}"] = {"tour": k, "columns": cols, "trajectory": {"path": p},
                                      "robot_params": {"v_max": 0.5},
                                      "totals": {"time_s": dur, "path_length_m": path, "robot_captured": 2,
                                                 "n_columns": 3, "n_goals_sent": 2, "collisions": 0,
                                                 "status_counts": {"captured": 2, "unreachable": 1}}}
            stats["tours"][f"{fc}_tour{k}"] = {"duration_s": dur, "path_m": path, "share_time_turning_in_place": 0.25,
                                               "max_abs_v": 0.5, "max_abs_omega": 1.0, "min_clearance_m": 0.33,
                                               "violations": {"v": 0, "omega": 0}}
        tours["floors"][floor] = F
    write_json(os.path.join(root, "real", "tours.json"), tours)
    write_json(os.path.join(root, "analysis", "robot_stats.json"), stats)


def test_robot_tours_synthetic():
    with Tmp() as d:
        make_robot_tree(d)
        r = LT.robot_tours(d, {})
        assert sorted(r["floors"]) == ["Kat_1", "Kat_2"] and r["largest_source_gap"] < 1e-9
        t0 = r["floors"]["Kat_1"]["tours"][0]
        assert t0["n_captured"] == 2 and abs(t0["time_s"] - 5.0) < 1e-12 and abs(t0["s_per_captured"] - 2.5) < 1e-12
        assert abs(t0["driven_over_planned"] - 2.0 / 3.0) < 1e-12 and t0["leg_time_s"]["n"] == 2
        assert r["floors"]["Kat_2"]["n_captured"] == [2, 2]
        assert abs(r["floors"]["Kat_1"]["columns_per_hour"]["mean"] - 2 / (5.0 / 3600)) < 1e-6
        p = os.path.join(d, "analysis", "robot_stats.json")
        j = LT.read_json(p)
        j["tours"]["2d_tour1"]["path_m"] += 0.01
        write_json(p, j)
        raises(LT.InputError, LT.robot_tours, d, {})
        make_robot_tree(d)
        with open(os.path.join(d, "real", "traj_1d_tour0.npz"), "ab") as f:
            f.write(b"x")
        raises(LT.InputError, LT.robot_tours, d, {})


def test_sim_heads_twins_features_synthetic():
    with Tmp() as d:
        write_json(os.path.join(d, "sim", "dataset.json"), {
            "n": 100, "arms": {"plain": {}, "appearance": {}, "clutter": {}},
            "timing": [{"samples": 100, "wall_s": 10.0}]})
        write_bytes(os.path.join(d, "sim", "runs.jsonl"), (json.dumps({
            "samples": 100, "wall_s": 10.0, "workers": 4, "rate_overall": 10.0, "rate_steady": 10.5,
            "cpu_s_per_sample": {"pose": 0.1, "render": 0.2, "write": 0.05}}) + "\n").encode())
        write_bytes(os.path.join(d, "logs", "sim_dataset_full.log"),
                    b"x generated 100 samples in 10.0 s (10.00 samples/s overall, 10.50 samples/s after warm-up; "
                    b"cpu s per sample: pose 0.100 render 0.200 write 0.050)\n")
        g = LT.simulator_generation(d, {})
        assert g["renders"] == 300 and g["renders_per_s"] == 30.0 and abs(g["worker_s_total"] - 35.0) < 1e-9
        assert abs(g["workers_busy_share"] - 35.0 / 40.0) < 1e-12 and g["log_agrees"] is True
        assert g["worker_s_per_sample"] == {"pose": 0.1, "render": 0.2, "write": 0.05}
        assert abs(g["worker_s_per_sample_total"] - 0.35) < 1e-12 and "not CPU time" in g["worker_time"]
        assert not any(k.startswith("cpu_") for k in g), sorted(g)               # worker time, never 'CPU time'
        write_bytes(os.path.join(d, "logs", "sim_dataset_full.log"),
                    b"x generated 100 samples in 12.0 s (10.00 samples/s overall, 10.50 samples/s after warm-up; "
                    b"cpu s per sample: pose 0.100 render 0.200 write 0.050)\n")
        raises(LT.InputError, LT.simulator_generation, d, {})
        for arm in LT.ARMS:
            for seed in LT.SEEDS:
                write_json(os.path.join(d, "models", f"{arm}_seed{seed}.json"), {
                    "train_seconds": 7.0 + seed, "best_epoch": 3, "class_counts": {"train": {"a": 900, "b": 900}},
                    "hyperparameters": {"epochs": 20, "batch_size": 128, "threads": 1, "device": "cpu"}})
        write_bytes(os.path.join(d, "logs", "train.stamps"),
                    b"train-all start 2026-11-28 04:37:13\ntrain-all exit=0 2026-11-28 04:38:20\n"
                    b"predict-all exit=0 2026-11-28 04:38:28\n")
        h = LT.head_training(d, {})
        assert len(h["items"]) == 9 and h["total_train_seconds"] == 72.0 and h["train_all_wall_s"] == 67.0
        assert h["items"][0]["s_per_epoch"] == 0.35 and h["items"][0]["train_samples_per_s"] == 1800 * 20 / 7.0
        write_bytes(os.path.join(d, "logs", "twin_v2_queue.stamps"),
                    b"begin 2026-11-28 11:28:32\nprep_1d exit=0 2026-11-28 11:29:47\nverify_1d exit=0 "
                    b"2026-11-28 11:29:49\n" + b"a" * 64 + b" *x\nbrush_1d exit=0 2026-11-28 11:44:52\n"
                    b"prep_2d exit=0 2026-11-28 11:46:00\nbrush_2d exit=0 2026-11-28 12:01:00\nend 2026-11-28 12:01:00\n")
        write_bytes(os.path.join(d, "logs", "twin_queue.stamps"),
                    b"begin 2026-11-28 02:44:37\nprep_1d exit=0 2026-11-28 02:44:44\nbrush_1d exit=0 2026-11-28 02:58:21\n")
        write_bytes(os.path.join(d, "twin_v2", "run_1d", "export_30000.ply"), b"")
        write_bytes(os.path.join(d, "twin_v2", "run_1d", "export_5000.ply"), b"")
        tw = LT.twin_training(d)
        assert [t["version"] for t in tw] == ["twin", "twin_v2"]
        assert tw[0]["floors"] == {"Kat_1": {"seconds": 817.0, "exit": 0, "ended": "2026-11-28 02:58:21",
                                             "steps": None}}
        assert tw[1]["floors"]["Kat_1"]["seconds"] == 903.0 and tw[1]["floors"]["Kat_1"]["steps"] == 30000
        assert tw[1]["floors"]["Kat_2"]["seconds"] == 900.0 and tw[1]["total_seconds"] == 1803.0
        assert LT.twin_label("twin") == "twin v1" and LT.twin_label("twin_v1f_s2") == "twin v1f_s2"
        # feature runs: the three registered simulator sets, a later sim_* set and a JSON without stats
        npz_sha = {s: sha_bytes(s.encode()) for s in LT.SIM_SETS}
        for s in LT.SIM_SETS:
            write_json(os.path.join(d, "features", f"{s}.json"), {
                "set": s, "n": 30000, "device": "cuda", "precision": "fp32", "out_sha256": npz_sha[s], "stats": {
                    "n_computed": 30000, "infer_s": 100.0, "first_batch_s": 1.0, "steady_img_per_s": 300.0,
                    "img_per_s": 290.0}})
        write_json(os.path.join(d, "features", "sim_masked.json"), {
            "set": "sim_masked", "n": 9000, "out_sha256": "0" * 64, "stats": {"n_computed": 9000, "infer_s": 50.0}})
        write_json(os.path.join(d, "features", "other.json"), {"no": "stats"})
        fr = LT.feature_runs(d)
        assert sorted(r["set"] for r in fr) == sorted(list(LT.SIM_SETS) + ["sim_masked"])
        assert {r["set"]: r["out_sha256"] for r in fr if r["set"] in LT.SIM_SETS} == npz_sha
        idx = {f"work/out/cmp728/features/{s}.npz": [(npz_sha[s], "step2b_features.sha256")] for s in LT.SIM_SETS}
        chk = LT.sim_feature_check(fr, d, idx)
        assert sorted(chk) == sorted(LT.SIM_SETS) and all(v["out_sha256"] == npz_sha[k] for k, v in chk.items())
        assert LT.SIM_SETS == ("sim_plain", "sim_appearance", "sim_clutter")
        # refused: a sidecar that does not name the frozen .npz, a missing set, a hash listed only in another freeze
        # list, two sidecars of one set
        raises(LT.InputError, LT.sim_feature_check,
               [dict(r, out_sha256="1" * 64) if r["set"] == "sim_clutter" else r for r in fr], d, idx)
        raises(LT.InputError, LT.sim_feature_check,
               [dict(r, out_sha256=None) if r["set"] == "sim_plain" else r for r in fr], d, idx)
        raises(LT.InputError, LT.sim_feature_check, [r for r in fr if r["set"] != "sim_plain"], d, idx)
        other = dict(idx, **{"work/out/cmp728/features/sim_plain.npz": [(npz_sha["sim_plain"], "step5_preds.sha256")]})
        raises(LT.InputError, LT.sim_feature_check, fr, d, other)
        raises(LT.InputError, LT.sim_feature_check, fr + [dict(fr[0], file="copy.json")], d, idx)


def test_real_logs_smoke():
    """The parsers on the real logs, read-only; nothing is printed."""
    part = LT.step_logs(OUT, log=lambda *a: None)
    json.dumps(LT._plain(part), allow_nan=False)
    sg = part["simulator_generation"]
    assert sg["samples"] == 30000 and sg["renders"] == 90000 and abs(sg["wall_s"] - 1612.0) < 0.1
    assert sg["log_agrees"] is True and sg["workers"] == 14
    assert sg["inputs"]["dataset.json"]["freeze"] == "match"
    ht = part["head_training"]
    assert len(ht["items"]) == 9 and all(i["train_seconds"] > 0 for i in ht["items"])
    assert all(i["record"]["freeze"] == "match" for i in ht["items"]) and ht["train_all_wall_s"] == 67.0
    tw = part["twin_training"]
    assert [t["version"] for t in tw] == ["twin", "twin_v2", "twin_v1f", "twin_v1f_s2"]
    assert all(sorted(t["floors"]) == ["Kat_1", "Kat_2"] and all(v["steps"] == 30000 and v["exit"] == 0
                                                                   and v["seconds"] > 0 for v in t["floors"].values())
               for t in tw)
    rb = part["robot"]
    assert sorted(rb["floors"]) == ["Kat_1", "Kat_2"] and rb["largest_source_gap"] <= LT.AGREE_TOL
    assert all(len(F["tours"]) == 3 for F in rb["floors"].values())
    assert rb["inputs"]["tours.json"]["freeze"] == "match"
    assert {r["set"] for r in part["feature_runs"]} >= {"sim_plain", "sim_appearance", "sim_clutter"}
    sfc = part["sim_feature_check"]
    assert sorted(sfc) == sorted(LT.SIM_SETS) and all(v["freeze"].startswith("match") for v in sfc.values())
    assert sum(r["n"] for r in part["feature_runs"] if r["set"] in LT.SIM_SETS) == 90000
    names = [s["source"] for s in part["vlm"]]
    assert names[0] == "real" and sorted(names[1:]) == ["twin", "twin_v1f", "twin_v1f_s2", "twin_v2"]
    man = LT.read_csv(os.path.join(OUT, "real", "crops_manifest.csv"))
    k1 = {r["sha256"].lower() for r in man if r["floor"] == "Kat_1"}
    for s in part["vlm"]:
        assert s["n_records_used"] > 0 and s["lines_after_registered"] >= 0
        assert s["n_records_other_config"] == 0 and s["n_run_records_outside_run_window"] == 0
        assert s["n_records_used"] + s["n_records_not_used"] == s["registered_lines"]
        assert s["warm"]["wall_s"]["n"] + s["n_cold"] == s["n_records_used"]
        if s["source"] == "real":
            assert s["calls"]["freeze"] in ("match", "the frozen copy is a prefix (records appended since)")
            # the records used are exactly the Kat_1 records of the registered prefix (keys located in the raw bytes;
            # the test parses no record either)
            with open(os.path.join(OUT, "vlm", "calls.jsonl"), "rb") as f:
                keys = [CROP_KEY.findall(line) for line, _ in zip(f, range(s["registered_lines"]))]
            assert len(keys) == s["registered_lines"] and all(len(k) == 1 for k in keys)
            assert s["n_records_used"] == sum(1 for k in keys if k[0].decode("ascii") in k1)
            assert [r["variant"] for r in s["runs"]] == ["noise", "zero"]


# ------------------------------------------------------------------------------------------------ compute helpers
def test_vit_macs_dummy_and_mlp():
    import torch
    from torch import nn

    class Attn(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)

    class Mlp(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    class Blk(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.norm1, self.attn, self.mlp = nn.LayerNorm(d), Attn(d), Mlp(d)

    class ViT(nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.patch_embed = SimpleNamespace(proj=nn.Conv2d(3, d, 2, 2))
            self.blocks = nn.ModuleList([Blk(d), Blk(d)])
            self.embed_dim, self.num_tokens, self.num_register_tokens = d, 1, 0

    m = LT.vit_macs(ViT(), 4, 6)
    assert m["n_tokens"] == 7 and m["patch_embed"] == 576 and m["linear"] == 10752 and m["attention"] == 1568
    assert m["total"] == 12896 and m["n_attention_blocks"] == 2
    import train_head as TH
    head = TH.MLPHead()
    assert LT.n_params(head) == 197635 and LT.mlp_macs(head) == 197376
    torch.manual_seed(0)


def test_vit_macs_real_model_structure():
    """The real DINOv2 ViT-S/14 loaded on the CPU (no forward pass): tokens and MACs equal the closed form."""
    import features as FE
    model = FE.load_model("cpu")
    m = LT.vit_macs(model, FE.INPUT_H, FE.INPUT_W)
    n_tok = (FE.INPUT_H // 14) * (FE.INPUT_W // 14) + 1
    d, depth = 384, 12
    closed = 384 * 3 * 14 * 14 * (n_tok - 1) + depth * 12 * d * d * n_tok + depth * 2 * n_tok * n_tok * d
    assert (FE.INPUT_H, FE.INPUT_W) == LT.INPUT_HW and m["n_tokens"] == n_tok == 1037
    assert m["n_attention_blocks"] == depth and m["total"] == closed, (m, closed)
    assert 21.5e6 < LT.n_params(model) < 22.5e6


def test_compare_features():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((5, 768)).astype(np.float32)
    c = LT.compare_features(a, a)
    assert c["max_rel_l2"] == 0 and c["max_abs"] == 0 and c["n"] == 5
    b = a.copy()
    b[2] *= 1.01
    c = LT.compare_features(b, a)
    assert abs(c["max_rel_l2"] - 0.01) < 1e-6 and c["median_rel_l2"] == 0
    raises(LT.InputError, LT.compare_features, a[:4], a)


def test_gpu_idle_check_rule():
    import vlm_baseline as VB

    def base(names, allow=(), error=None):
        procs = [{"pid": str(100 + i), "name": n, "used_memory": "[N/A]", "class": VB.classify_process(n, allow)}
                 for i, n in enumerate(names)]
        return lambda: {"ok": error is None, "processes": procs, "blocking": [], "error": error}

    desk = ["C:\\Windows\\explorer.exe", "C:\\Program Files\\Google\\chrome.exe"]
    assert LT.gpu_idle_check(base_check=base(desk))["ok"]
    r = LT.gpu_idle_check(base_check=base(desk + ["C:\\Users\\u\\anaconda3\\python.exe"]))
    assert not r["ok"] and r["blocking"] == ["python.exe"]
    assert all("\\" not in p["exe"] for p in r["processes"])          # file names only, never paths
    # an Ollama process always blocks here, also when its name is allowed (vlm_baseline itself lets Ollama run)
    llama = "C:\\Users\\u\\AppData\\Local\\Programs\\Ollama\\lib\\ollama\\llama-server.exe"
    assert not LT.gpu_idle_check(base_check=base(desk + [llama]))["ok"]
    r = LT.gpu_idle_check(["llama-server.exe"], base_check=base(desk + [llama], ["llama-server.exe"]))
    assert not r["ok"] and r["blocking"] == ["llama-server.exe"], r
    oll = "C:\\Users\\u\\AppData\\Local\\Programs\\Ollama\\ollama.exe"
    assert VB.classify_process(oll) == "ollama"
    assert not LT.gpu_idle_check(base_check=base(desk + [oll]))["ok"]
    assert not LT.gpu_idle_check(["ollama.exe"], base_check=base(desk + [oll], ["ollama.exe"]))["ok"]
    assert "always blocks" in LT.gpu_idle_check(base_check=base(desk))["rule"]
    # a desktop program vlm_baseline does not know may still be allowed by name
    ks = "C:\\Program Files\\Vendor\\ksdeui.exe"
    assert not LT.gpu_idle_check(base_check=base(desk + [ks]))["ok"]
    r = LT.gpu_idle_check(["ksdeui.exe"], base_check=base(desk + [ks], ["ksdeui.exe"]))
    assert r["ok"] and r["allowed"] == ["ksdeui.exe"]
    own = LT.gpu_idle_check(base_check=base(["C:\\x\\python.exe"]), own_pids=(100,))
    assert own["ok"] and own["processes"][0]["class"] == "this process"
    assert not LT.gpu_idle_check(base_check=base([], error="nvidia-smi failed"))["ok"]
    # which names are Ollama's
    for n in ("ollama.exe", "ollama app.exe", "ollama_llama_server.exe", "llama-server.exe", "LLAMA-SERVER.EXE",
              "Ollama.exe", llama, oll, "/usr/local/bin/ollama"):
        assert LT.is_ollama_name(n), n
    for n in ("python.exe", "ksdeui.exe", "chrome.exe", "llama.exe", "brush_app.exe", "C:\\ollama\\python.exe"):
        assert not LT.is_ollama_name(n), n
    assert LT.ollama_allowed(["ksdeui.exe", "llama-server.exe", "Ollama.exe"]) == ["llama-server.exe", "Ollama.exe"]
    assert LT.ollama_allowed(()) == [] and "ollama stop qwen2.5vl:7b" in LT.OLLAMA_STOP_HINT


def test_gpu_utilisation_rule():
    def q(u):
        return {"ok": True, "gpus": [{"utilization.gpu": u}, {"utilization.gpu": "99"}]}

    assert LT.GPU_UTIL_MAX_PCT == 5.0
    assert LT.gpu_utilisation(q("3")) == 3.0 and LT.utilisation_ok(q("0")) == (0.0, True)
    assert LT.utilisation_ok(q("5")) == (5.0, True)                       # at most 5 %: GPU 0 only
    assert LT.utilisation_ok(q("5.5")) == (5.5, False) and LT.utilisation_ok(q("37")) == (37.0, False)
    for bad in (q("[N/A]"), q("nan"), q(""), {"ok": False, "gpus": []}, {}, None):
        assert LT.utilisation_ok(bad) == (None, False), bad


def test_nvidia_query_parser():
    def fake(stdout=b"", rc=0, stderr=b"", exc=None):
        def run(cmd, **kw):
            assert cmd[1].startswith("--query-gpu=") and "--format=csv,noheader,nounits" in cmd
            if exc:
                raise exc
            return SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)
        return run

    fields = ("name", "driver_version", "memory.total")
    r = LT.nvidia_query(fields=fields, run=fake(b"NVIDIA GeForce RTX 5080, 616.64, 16303\n"))
    assert r["ok"] and r["gpus"] == [{"name": "NVIDIA GeForce RTX 5080", "driver_version": "616.64",
                                      "memory.total": "16303"}]
    assert not LT.nvidia_query(fields=fields, run=fake(b"a, b\n"))["ok"]
    assert not LT.nvidia_query(fields=fields, run=fake(rc=9, stderr=b"bad field"))["ok"]
    assert not LT.nvidia_query(fields=fields, run=fake(exc=OSError("no exe")))["ok"]
    assert not LT.nvidia_query(fields=fields, run=fake(b""))["ok"]
    assert LT.nvidia_query(run=fake(b", ".join([b"x"] * len(LT.GPU_FIELDS)) + b"\n"))["ok"]
    assert "utilization.gpu" in LT.GPU_FIELDS


# ------------------------------------------------------------------------------------------------ heads step
def make_heads_tree(root: str):
    import torch
    import train_head as TH
    sim = make_sim_tree(root)
    cells = []
    for arm in LT.ARMS:
        va = [i for i, s in enumerate(sim[arm]["split"]) if s == "val"]
        ids = [sim[arm]["ids"][i] for i in va]
        X = sim[arm]["X"][va]
        for seed in LT.SEEDS:
            torch.manual_seed(1000 + 10 * LT.ARMS.index(arm) + seed)
            model = TH.MLPHead().eval()
            blob = {"format": "cmp728_head_v1", "arch": {"in_dim": 768, "hidden": 256, "n_classes": 3, "dropout": 0.1},
                    "classes": list(TH.CLASSES), "arm": arm, "seed": seed, "best_epoch": 1, "val_macro_f1": 0.5,
                    "state_dict": model.state_dict()}
            os.makedirs(os.path.join(root, "models"), exist_ok=True)
            torch.save(blob, os.path.join(root, "models", f"{arm}_seed{seed}.pt"))
            data = TH.predictions_csv(ids, arm, seed, TH.predict_proba(model, X))
            p = os.path.join(root, "preds_sim", f"{arm}_seed{seed}__on_{arm}.csv")
            write_bytes(p, data)
            cells.append({"train_arm": arm, "seed": seed, "test_arm": arm, "csv": p, "csv_sha256": sha_bytes(data)})
    write_json(os.path.join(root, "preds_sim", "matrix.json"), {"cells": cells})
    return sim, cells


def test_step_heads_synthetic():
    assert LT.HEAD_PROB_TOL == 1e-5 and LT.HEAD_TIE_MARGIN == 2e-5
    with Tmp() as d:
        make_heads_tree(d)
        part = LT.step_heads(d, threads=(1,), batch_sizes=(1, 64), warmup=1, repeats=2, log=lambda *a: None)
        assert part["models"] == [f"{a}_seed{s}" for a in LT.ARMS for s in LT.SEEDS]
        assert part["head"]["params"] == 197635 and part["head"]["macs_per_crop"] == 197376
        assert part["batch"]["n"] == 256 and sum(part["batch"]["class_counts"].values()) == 256
        assert part["check_rule"] == ("max |p - registered| <= 1e-05; same argmax unless the registered top-2 margin "
                                      "is below 2e-05")
        for name, rec in part["results"].items():
            assert sorted(rec) == ["threads1_bs1", "threads1_bs64"], rec.keys()
            assert rec["threads1_bs1"]["call_s"]["n"] == 2 * 256 and rec["threads1_bs64"]["call_s"]["n"] == 2 * 4
            assert all(r["check"]["ok"] and r["check"]["max_abs_prob_diff"] <= LT.HEAD_PROB_TOL for r in rec.values())
            assert len(rec["threads1_bs1"]["pass_s"]) == 2
        assert sorted(part["summary"]) == ["threads1_bs1", "threads1_bs64"]
        assert part["summary"]["threads1_bs1"]["per_crop_s_over_models"]["n"] == 9
        json.dumps(LT._plain(part), allow_nan=False)
        # a registered probability shifted (sha256 recorded consistently): inside the tolerance passes, outside of
        # it the built-in check refuses
        batch_ids = part["batch"]["ids"]
        p = os.path.join(d, "preds_sim", "clutter_seed2__on_clutter.csv")
        mp = os.path.join(d, "preds_sim", "matrix.json")
        with open(p, encoding="utf-8") as f:
            orig_rows = list(csv.DictReader(f))
        m0 = LT.read_json(mp)

        def shift(delta: float) -> dict:
            rows = [dict(r) for r in orig_rows]
            for r in rows:
                if r["crop_id"] == batch_ids[17]:
                    r["p_formwork"] = repr(float(r["p_formwork"]) + delta)
            write_csv(p, rows)
            m = json.loads(json.dumps(m0))
            for c in m["cells"]:
                if c["train_arm"] == "clutter" and c["seed"] == 2:
                    c["csv_sha256"] = LT.sha256_file(p)
            write_json(mp, m)
            return m

        shift(5e-6)
        ok = LT.step_heads(d, threads=(1,), batch_sizes=(64,), warmup=0, repeats=1, log=lambda *a: None)
        diff = ok["results"]["clutter_seed2"]["threads1_bs64"]["check"]["max_abs_prob_diff"]
        assert 4e-6 < diff <= LT.HEAD_PROB_TOL, diff
        for delta in (3e-5, 1e-3):
            shift(delta)
            e = raises(LT.RefusedError, LT.step_heads, d, threads=(1,), batch_sizes=(64,), warmup=0, repeats=1,
                       log=lambda *a: None)
            assert "clutter_seed2" in str(e), e
        # a CSV that is not the one matrix.json records
        m = shift(0.0)
        m["cells"][0]["csv_sha256"] = "0" * 64
        write_json(mp, m)
        raises(LT.InputError, LT.step_heads, d, threads=(1,), batch_sizes=(64,), warmup=0, repeats=1,
               log=lambda *a: None)


def test_real_heads_reproduce_on_batch():
    """The 9 registered heads, loaded the way the heads step loads them, reproduce their registered simulator
    predictions on the fixed batch at batch sizes 1 and 64 (CPU, no timing)."""
    import features as FE
    import train_head as TH
    idx = LT.load_freeze_index(OUT)
    batch = LT.fixed_batch(OUT, idx)
    csv_sha, chk = LT._load_matrix_csvs(OUT, idx)
    assert chk["freeze"] == "match"
    for arm in LT.ARMS:
        fp = os.path.join(OUT, "features", f"sim_{arm}.npz")
        assert LT.check_input(fp, OUT, idx)["freeze"] == "match"
        X, _ = LT.registered_rows(fp, batch["ids"], batch["arms"][arm]["sha256"], FE.load_set)
        for seed in LT.SEEDS:
            pt = os.path.join(OUT, "models", f"{arm}_seed{seed}.pt")
            assert LT.check_input(pt, OUT, idx)["freeze"] == "match"
            model, _ = TH.load_head(pt)
            cp = os.path.join(OUT, "preds_sim", f"{arm}_seed{seed}__on_{arm}.csv")
            assert LT.sha256_file(cp) == csv_sha[(arm, seed, arm)]
            ref = LT._ref_probs(cp, batch["ids"])
            for bs, n in ((1, 16), (64, 256)):
                got = np.concatenate([TH.predict_proba(model, X[i:i + bs], batch=bs) for i in range(0, n, bs)])
                assert np.abs(got - ref[:n]).max() <= LT.HEAD_PROB_TOL
                assert (got.argmax(1) == ref[:n].argmax(1)).all()


# ------------------------------------------------------------------------------------------------ dinov2 step
class StubFE:
    """A stand-in for features.py on tiny images: the same call signatures, a fixed random projection as model."""
    INPUT_H, INPUT_W = 8, 6

    def __init__(self):
        import torch
        self.P = torch.from_numpy(np.random.default_rng(3).standard_normal((3 * 8 * 6, 768)).astype(np.float32))
        self.loaded = 0

    def preprocess(self, data: bytes):
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            rgb = im.convert("RGB")
        size = rgb.size
        a = np.asarray(rgb.resize((self.INPUT_W, self.INPUT_H), Image.BICUBIC), dtype=np.uint8).transpose(2, 0, 1)
        return np.ascontiguousarray(a), size

    def embed(self, model, batch, precision="fp32"):
        assert precision == "fp32"
        return (batch.float().reshape(batch.shape[0], -1) / 255.0) @ self.P

    def load_model(self, device):
        import torch
        self.loaded += 1
        return torch.nn.Linear(2, 2).eval().to(device)

    @staticmethod
    def load_set(path):
        import features as FE
        return FE.load_set(path)

    def feature(self, data: bytes) -> np.ndarray:
        import torch
        return self.embed(None, torch.from_numpy(self.preprocess(data)[0])[None])[0].numpy()


def test_step_dinov2_cpu_stub():
    with Tmp() as d:
        fe = StubFE()
        make_sim_tree(d, images=True, feature_fn=fe.feature)
        part = LT.step_dinov2(d, device="cpu", fe_module=fe, warmup=1, repeats=2, log=lambda *a: None)
        assert fe.loaded == 1 and part["batch"]["n"] == 256 and part["input_hw"] == [8, 6]
        assert sorted(part["preprocess"]) == sorted(LT.ARMS) and sorted(part["end_to_end_bs1"]) == sorted(LT.ARMS)
        mt = part["model_time"]
        assert sorted(mt) == ["1", "64"] and mt["1"]["call_s"]["n"] == 2 * 256 and mt["64"]["call_s"]["n"] == 2 * 4
        assert mt["1"]["per_item_s"]["n"] == 2 and mt["64"]["items_per_s"] > 0
        assert part["preprocess"]["plain"]["bytes_per_crop"]["n"] == 256
        checks = part["reproduction"]["checks"]
        assert sorted(checks) == ["end_to_end_appearance", "end_to_end_clutter", "end_to_end_plain",
                                  "model_bs1_plain", "model_bs64_plain"]
        assert all(c["max_rel_l2"] <= 1e-5 for c in checks.values()), checks
        assert "error" in part["model"]["macs"] and part["gpu_check_before"] == {"skipped": "device cpu"}
        gr = part["gpu_rule"]
        assert gr["utilisation_max_pct"] == 5.0 and gr["utilisation_before_pct"] is None and part["notes"] == []
        assert "always blocks" in gr["process_check"] and gr["allowed"] == []
        json.dumps(LT._plain(part), allow_nan=False)
        # a registered feature that is not what the pipeline computes -> refused
        fp = os.path.join(d, "features", "sim_plain.npz")
        with np.load(fp) as z:
            ids, feats, shas, meta = z["ids"], z["feats"].copy(), z["sha256"], str(z["meta"])
        pos = list(ids).index(part["batch"]["ids"][5])
        feats[pos] *= 1.01
        write_npz(fp, list(ids), feats, list(shas), json.loads(meta))
        e = raises(LT.RefusedError, LT.step_dinov2, d, device="cpu", fe_module=fe, warmup=0, repeats=1,
                   log=lambda *a: None)
        assert "model_bs1_plain" in str(e) and "end_to_end_plain" in str(e)
        # an image whose bytes differ from its manifest row -> input error
        img = os.path.join(d, "sim", "clutter", "img", part["batch"]["ids"][0] + ".jpg")
        with open(img, "ab") as f:
            f.write(b"\0")
        raises(LT.InputError, LT.step_dinov2, d, device="cpu", fe_module=fe, warmup=0, repeats=1, log=lambda *a: None)


def test_step_dinov2_refusals_before_any_model_load():
    with Tmp() as d:
        fe = StubFE()
        nolog = lambda *a: None                                                    # noqa: E731

        def checker(result, seen=None):
            def c(*a):
                if seen is not None:
                    seen.append(a)
                return result
            return c

        busy = {"ok": False, "error": None, "blocking": ["python.exe"]}
        e = raises(LT.RefusedError, LT.step_dinov2, d, device="cuda", fe_module=fe, gpu_checker=checker(busy),
                   gpu_query=lambda: {}, log=nolog)
        assert "python.exe" in str(e) and fe.loaded == 0
        # a blocking Ollama process: the refusal says how to free the GPU
        e = raises(LT.RefusedError, LT.step_dinov2, d, device="cuda", fe_module=fe, log=nolog, gpu_query=lambda: {},
                   gpu_checker=checker({"ok": False, "error": None, "blocking": ["llama-server.exe"]}))
        assert "llama-server.exe" in str(e) and LT.OLLAMA_STOP_HINT in str(e)
        # no blocking process, but the GPU is busy (above 5 %) or its utilisation cannot be read
        idle = {"ok": True, "error": None, "blocking": []}
        for u in ("37", "5.5", "[N/A]"):
            e = raises(LT.RefusedError, LT.step_dinov2, d, device="cuda", fe_module=fe, log=nolog,
                       gpu_checker=checker(idle), gpu_query=lambda u=u: {"ok": True, "gpus": [{"utilization.gpu": u}]})
            assert "utilisation before the benchmark" in str(e) and "at most 5 %" in str(e), e
        # an Ollama name with --gpu-allow is refused before the GPU check runs, on any device
        seen = []
        for dev in ("cuda", "cpu"):
            e = raises(LT.RefusedError, LT.step_dinov2, d, device=dev, fe_module=fe, log=nolog,
                       gpu_allow=["ksdeui.exe", "llama-server.exe"], gpu_checker=checker(idle, seen),
                       gpu_query=lambda: {"ok": True, "gpus": [{"utilization.gpu": "0"}]})
            assert "llama-server.exe" in str(e) and "run 'ollama stop qwen2.5vl:7b' first" in str(e), e
        assert seen == [] and fe.loaded == 0


_DRIVER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
torch_before_import = "torch" in sys.modules
import latency as LT
tmp = sys.argv[2]
seen = []


def checker(result):
    def c(*a):
        seen.append(["checker", "torch" in sys.modules])
        return result
    return c


def query(util):
    def q():
        seen.append(["query", "torch" in sys.modules])
        return {"ok": True, "gpus": [{"utilization.gpu": util}]}
    return q


busy = {"ok": False, "error": None, "blocking": ["python.exe"]}
idle = {"ok": True, "error": None, "blocking": []}
plan = {"busy_process": dict(gpu_checker=checker(busy), gpu_query=lambda: {}),
        "busy_utilisation": dict(gpu_checker=checker(idle), gpu_query=query("37")),
        "ollama_allowed": dict(gpu_checker=checker(idle), gpu_query=query("0"), gpu_allow=["llama-server.exe"])}
torch_at_start = "torch" in sys.modules
cases = {}
for name, kw in plan.items():
    n0 = len(seen)
    try:
        LT.step_dinov2(tmp, device="cuda", log=lambda *a: None, **kw)
        cases[name] = {"result": "no error"}
    except LT.RefusedError as e:
        cases[name] = {"result": "RefusedError", "message": str(e)}
    except Exception as e:
        cases[name] = {"result": type(e).__name__, "message": str(e)}
    cases[name]["seen"] = seen[n0:]
print("RESULT " + json.dumps({"torch_before_import": torch_before_import, "torch_at_start": torch_at_start,
                              "torch_after": "torch" in sys.modules, "cases": cases}))
"""


def test_step_dinov2_gpu_refusals_before_torch_subprocess():
    """In a fresh process (CUDA hidden), the dinov2 step's GPU checks run, and refuse, before torch is imported."""
    with Tmp() as d:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, "-B", "-c", _DRIVER, HERE, d], cwd=d, env=env, capture_output=True,
                           timeout=300)
        out = r.stdout.decode("utf-8", "replace")
        assert r.returncode == 0, (r.returncode, out, r.stderr.decode("utf-8", "replace")[-2000:])
        res = json.loads([ln for ln in out.splitlines() if ln.startswith("RESULT ")][-1][len("RESULT "):])
        assert res["torch_before_import"] is False and res["torch_at_start"] is False, res
        c = res["cases"]
        assert c["busy_process"]["result"] == "RefusedError" and "python.exe" in c["busy_process"]["message"], c
        assert c["busy_process"]["seen"] == [["checker", False]], c
        assert c["busy_utilisation"]["result"] == "RefusedError" and "37 %" in c["busy_utilisation"]["message"], c
        assert c["busy_utilisation"]["seen"] == [["checker", False], ["query", False]], c
        assert c["ollama_allowed"]["result"] == "RefusedError", c
        assert LT.OLLAMA_STOP_HINT in c["ollama_allowed"]["message"] and c["ollama_allowed"]["seen"] == [], c
        assert res["torch_after"] is False, res                 # nor after the refusals
        assert os.listdir(d) == []                               # nothing written


def test_real_fixed_batch_inputs_and_preflight():
    """The real fixed batch: 256 validation ids, the same in every arm (84 starter_bars, 83 formwork, 89 concrete),
    images and registered features with the frozen hashes (the GPU step's inputs; no image is decoded), and
    preflight passes."""
    import features as FE
    idx = LT.load_freeze_index(OUT)
    b = LT.fixed_batch(OUT, idx)
    assert b["n"] == 256 and b["n_val"] == 3000 and len(set(b["ids"])) == 256
    assert b["class_counts"] == {"starter_bars": 84, "formwork": 83, "concrete": 89}, b["class_counts"]
    assert b["ids_sha256"].startswith("7b6d38353bc2"), b["ids_sha256"]
    assert b["ids_sha256"] == LT.sha256_text("\n".join(b["ids"])) and b["seed"] == 20261129
    for arm in LT.ARMS[1:]:
        assert b["arms"][arm]["labels"] == b["arms"][LT.ARMS[0]]["labels"], arm
    assert all(v["freeze"] == "match" for v in b["inputs"].values())
    for arm in LT.ARMS:
        blobs = LT.read_batch_bytes(b, arm)
        assert len(blobs) == 256 and all(x[:2] == b"\xff\xd8" for x in blobs)     # JPEG magic only
        X, meta = LT.registered_rows(os.path.join(OUT, "features", f"sim_{arm}.npz"), b["ids"],
                                     b["arms"][arm]["sha256"], FE.load_set)
        assert X.shape == (256, 768) and np.isfinite(X).all() and meta.get("set") == f"sim_{arm}"
        assert meta["sha256"]["checkpoint"] == FE.checkpoint_sha256()
        assert meta["sha256"]["script"] == LT.sha256_file(os.path.join(HERE, "features.py"))
    pf = LT.preflight(OUT)
    assert "scripts/cmp728/features.py" in pf and "work/out/cmp728/models/clutter_seed2.pt" in pf and len(pf) == 33


# ------------------------------------------------------------------------------------------------ report
def _synthetic_parts(d: str) -> dict:
    fe = StubFE()
    make_sim_tree(d, images=True, feature_fn=fe.feature)
    dino = LT.step_dinov2(d, device="cpu", fe_module=fe, warmup=1, repeats=2, log=lambda *a: None)
    shutil.rmtree(os.path.join(d, "sim"))
    shutil.rmtree(os.path.join(d, "features"))
    make_heads_tree(d)
    heads = LT.step_heads(d, threads=(1,), batch_sizes=(1, 64), warmup=1, repeats=2, log=lambda *a: None)
    logs = LT.step_logs(OUT, log=lambda *a: None)
    return {"logs": logs, "heads": heads, "dinov2": dino}


def test_report_from_parts():
    rid = "2026-11-29 01:00:00 pid 4242"
    with Tmp() as d:
        parts = _synthetic_parts(d)
        for step, part in parts.items():
            LT.write_part(d, step, part, OWN, rid)
        write_stamps(d, rid, [("logs", 0), ("heads", 0), ("dinov2", 0)])
        R = LT.step_report(d, log=lambda *a: None, gpu_query=lambda: {"ok": False, "gpus": []})
        assert R["status"] == {"logs": "ok", "heads": "ok", "dinov2": "ok"}
        assert R["run"]["run_id"] == rid and R["run"]["stamps"].endswith("logs/latency.stamps")
        jp, mp = os.path.join(d, "analysis", "latency.json"), os.path.join(d, "analysis", "latency.md")
        J = LT.read_json(jp)
        assert J["descriptive"] is True and J["tests"].startswith("nothing") and J["script"]["sha256"] == OWN
        P = J["per_crop"]
        assert P["vlm_over_dinov2_head"] > 0 and P["dinov2_head_bs1_s"] > 0 and sorted(P["dinov2_gpu_s"]) == ["1", "64"]
        assert sorted(P["head_cpu_s"]) == ["threads1_bs1", "threads1_bs64"]
        assert sorted(J["perception_budget"]) == ["Kat_1", "Kat_2"]
        assert all("dinov2_head_share" in r and "vlm_share" in r for rows in J["perception_budget"].values()
                   for r in rows)
        assert J["offline"]["sim_feature_images"] == 90000 and J["offline"]["bim_side_total_s"] > 1612
        assert J["offline"]["sim_feature_sets"] == list(LT.SIM_SETS)
        assert all(v and v["sha256"] for v in J["parts"].values())
        whats = [c["what"] for c in J["checks"]]
        assert any(w.startswith("VLM records used") for w in whats) and any("simulator feature runs" in w
                                                                             for w in whats)
        vchk = [c for c in J["checks"] if c["what"].startswith("VLM records used")][0]
        assert vchk["other_config"] == 0 and vchk["outside_run_window"] == 0
        with open(mp, encoding="utf-8") as f:
            md = f.read()
        for s in ("# E6: compute and latency", "## Per-crop inference cost", "DINOv2 ViT-S/14 fp32", "MLP head",
                  "VLM qwen2.5vl:7b", "times that", "## Robot tours", "### Perception time per tour",
                  "## Offline cost of the simulator route", "## Checks", "## Limits", "tests nothing",
                  f"Run '{rid}'",
                  "### DINOv2 feature extraction (features.py; its CLI defaults are batch 64 and 8 loader workers; "
                  "the sidecars do not record them)",
                  "Worker time per pose (time.perf_counter in each worker; sim_dataset's log calls it cpu s per "
                  "sample)", "worker-hours",
                  "The twins (Brush 3D Gaussian splatting) serve only the secondary twin-fidelity metric and train "
                  "no head; their Brush training alone (prep, rendering and features excluded) took twin v1 ",
                  "Brush training alone: the time from the stamp before each Brush stamp"):
            assert s in md, s
        for s in ("CPU time", "CPU hours", "For comparison", "batch 64, 8 loader workers)"):
            assert s not in md, s
        assert not re.search(r"\|[^\n]*\bD\d{1,2}\b[^\n]*\|", md)                # no protocol codes in tables
        assert "n/a ms" not in md.split("## Recorded runs")[0]
        # an extra simulator feature set in the logs part (e.g. of a later study) is never counted
        L2 = json.loads(json.dumps(LT._plain(parts["logs"])))
        L2["feature_runs"].append({"set": "sim_masked", "n": 9000, "n_computed": 9000, "infer_s": 999.0,
                                   "file": "sim_masked.json", "sidecar": "x", "out_sha256": "0" * 64})
        R3 = LT.build_result({"logs": L2, "heads": None, "dinov2": None}, {"logs": "ok"}, script_sha=OWN, host={},
                             gpu_now=None)
        assert R3["offline"]["sim_feature_images"] == 90000
        assert R3["offline"]["sim_feature_extraction_s"] == J["offline"]["sim_feature_extraction_s"]
        del L2["sim_feature_check"]["sim_clutter"]                            # a logs part without the full check
        raises(LT.InputError, LT.build_result, {"logs": L2}, {"logs": "ok"}, script_sha=OWN, host={}, gpu_now=None)
        # a GPU part whose after-benchmark utilisation failed: the note reaches the report
        D2 = json.loads(json.dumps(LT._plain(parts["dinov2"])))
        D2["gpu_rule"].update(utilisation_before_pct=0.0, utilisation_after_pct=37.0, after_ok=False)
        D2["gpu_check_after"] = {"ok": True, "blocking": []}
        D2["notes"] = ["GPU utilisation after the benchmark was 37 % (rule: at most 5 %)"]
        R4 = LT.build_result({"dinov2": D2}, {"dinov2": "ok"}, script_sha=OWN, host={}, gpu_now=None)
        assert R4["notes"] == D2["notes"]
        gchk = [c for c in R4["checks"] if c["what"].startswith("GPU idle")][0]
        assert gchk["ok"] is False and gchk["utilisation_after_pct"] == 37.0
        # a stale part (another script version) and a missing part are reported as not run
        hp = os.path.join(d, LT.PART_DIRNAME, "heads.json")
        h = LT.read_json(hp)
        h["script_sha256"] = "f" * 64
        write_json(hp, h)
        os.remove(os.path.join(d, LT.PART_DIRNAME, "dinov2.json"))
        R2 = LT.step_report(d, log=lambda *a: None, gpu_query=lambda: {"ok": False, "gpus": []})
        assert R2["status"]["logs"] == "ok" and R2["status"]["dinov2"] == "not run"
        assert R2["status"]["heads"].startswith("not run (the part was written by another script version")
        assert "dinov2_head_bs1_s" not in R2["per_crop"] and "vlm" in R2["per_crop"]
        with open(mp, encoding="utf-8") as f:
            md2 = f.read()
        assert "heads not run" in md2 and "dinov2 not run" in md2 and "VLM qwen2.5vl:7b" in md2
        # a part of this version from another run, and one whose step did not exit with 0 in this run
        h["script_sha256"], h["run_id"] = OWN, "2026-11-28 23:00:00 pid 1"
        write_json(hp, h)
        R5 = LT.step_report(d, log=lambda *a: None, gpu_query=lambda: {"ok": False, "gpus": []})
        assert R5["status"]["heads"] == "not run (part from another run)" and R5["status"]["logs"] == "ok"
        h["run_id"] = rid
        write_json(hp, h)
        write_stamps(d, rid, [("logs", 0), ("heads", 1)], extra=["STOP heads failed (see x)"])
        R6 = LT.step_report(d, log=lambda *a: None, gpu_query=lambda: {"ok": False, "gpus": []})
        assert R6["status"]["heads"] == "not run (the run's stamps record no exit=0 for this step)"
        assert R6["status"]["logs"] == "ok"
        # a newer run-all began: every part is from another run; without stamps, too
        write_stamps(d, "2026-11-29 02:00:00 pid 7", [])
        R7 = LT.step_report(d, log=lambda *a: None, gpu_query=lambda: {"ok": False, "gpus": []})
        assert R7["status"]["logs"] == R7["status"]["heads"] == "not run (part from another run)"
        os.remove(os.path.join(d, "logs", "latency.stamps"))
        R8 = LT.step_report(d, log=lambda *a: None, gpu_query=lambda: {"ok": False, "gpus": []})
        assert R8["status"]["logs"] == "not run (part from another run)" and R8["run"]["run_id"] is None


# ------------------------------------------------------------------------------------------------ run-all and CLI
def test_run_state_and_guard():
    with Tmp() as d:
        st = LT.read_run_state(d)
        assert st["run_id"] is None and "no begin line" in LT.run_guard(st, "logs", "x")
        p = write_stamps(d, "R1", [("logs", 0), ("heads", 1)], extra=["STOP heads failed (see x)", "# again",
                                                                      "a" * 64 + " *x", "begin R2 pid 5",
                                                                      "logs exit=0 2026-11-29 02:00:01"])
        st = LT.read_run_state(d)
        assert st["run_id"] == "R2 pid 5" and st["exits"] == {"logs": 0} and not st["stopped"] and not st["ended"]
        assert LT.run_guard(st, "heads", "R2 pid 5") is None and LT.run_guard(st, "report", "R2 pid 5") is None
        assert "already has an exit stamp" in LT.run_guard(st, "logs", "R2 pid 5")
        assert "is not the id on the last begin line" in LT.run_guard(st, "heads", "R1")
        with open(p, "a", encoding="utf-8") as f:
            f.write("heads exit=0 2026-11-29 02:00:02\ndinov2 exit=3 2026-11-29 02:00:03\nSTOP dinov2 failed (x)\n")
        st = LT.read_run_state(d)
        assert st["stopped"] and st["exits"] == {"logs": 0, "heads": 0, "dinov2": 3}
        assert all("has stopped" in LT.run_guard(st, s, "R2 pid 5") for s in LT.STEPS)
        write_stamps(d, "R3", [(s, 0) for s in LT.STEPS], extra=["b" * 64 + " *work/out/cmp728/analysis/latency.json",
                                                                  "end 2026-11-29 03:00:00"])
        st = LT.read_run_state(d)
        assert st["ended"] and not st["stopped"] and st["exits"] == {s: 0 for s in LT.STEPS}
        assert all("has ended" in LT.run_guard(st, s, "R3") for s in LT.STEPS)


def test_cli_and_run_all_guards():
    watched = [os.path.join(OUT, "logs", "latency.stamps"), os.path.join(OUT, "analysis", "latency.json"),
               os.path.join(OUT, "analysis", "latency.md")] + [os.path.join(OUT, LT.PART_DIRNAME, f"{s}.json")
                                                                for s in LT.PART_STEPS]

    def state():
        return [os.path.getmtime(p) if os.path.exists(p) else None for p in watched]

    before = state()
    assert quiet(LT.main, ["run-all", "--confirm-sha256", "0" * 64]) == 2
    assert quiet(LT.main, ["run-all", "--confirm-sha256", "not-a-hash"]) == 2
    for step in LT.STEPS:
        assert quiet(LT.main, [step, "--expect-sha256", "0" * 64, "--run-id", "x"]) == 2
        try:                                           # --run-id is required by every step
            quiet(LT.main, [step, "--expect-sha256", OWN])
            raise AssertionError(f"{step} ran without --run-id")
        except SystemExit as e:
            assert e.code == 2, e.code
    assert state() == before                           # nothing written in the project
    with Tmp() as d:                                   # the real preflight refuses a tree without freeze lists
        assert quiet(LT.run_all, OWN, out_root=d, runner=lambda *a: 0) == 1
        assert not os.path.exists(os.path.join(d, "logs", "latency.stamps"))
    with Tmp() as d:                                   # an Ollama name in --gpu-allow: refused, nothing written
        ran = []
        assert quiet(LT.run_all, OWN, out_root=d, gpu_allow=["ksdeui.exe", "llama-server.exe"],
                     runner=lambda *a: ran.append(a) or 0, preflight_fn=lambda o: {}) == 3
        assert quiet(LT.main, ["run-all", "--confirm-sha256", OWN, "--gpu-allow", "ollama.exe", "--out-root", d]) == 3
        assert ran == [] and os.listdir(d) == []
    with Tmp() as d:                                   # a step outside an open run-all refuses and runs nothing
        for step in LT.STEPS:
            assert quiet(LT.main, [step, "--expect-sha256", OWN, "--run-id", "x", "--out-root", d]) == 3
        write_stamps(d, "R9", [("logs", 0)])
        for step in LT.STEPS:
            assert quiet(LT.main, [step, "--expect-sha256", OWN, "--run-id", "R8", "--out-root", d]) == 3
        assert quiet(LT.main, ["logs", "--expect-sha256", OWN, "--run-id", "R9", "--out-root", d]) == 3
        assert sorted(os.listdir(d)) == ["logs"] and os.listdir(os.path.join(d, "logs")) == ["latency.stamps"]


def test_run_all_dry():
    with Tmp() as d:
        seen = []

        def runner(args, env, log_path):
            rid = args[args.index("--run-id") + 1]
            seen.append((list(args), env.get("CUDA_VISIBLE_DEVICES"), log_path,
                         LT.run_guard(LT.read_run_state(d), args[0], rid)))
            return 0

        rc = LT.run_all(OWN.upper(), out_root=d, gpu_allow=["ksdeui.exe"], runner=runner,
                        preflight_fn=lambda o: {"work/out/cmp728/x.csv": "a" * 64})
        assert rc == 0
        assert [a[0] for a, _, _, _ in seen] == list(LT.STEPS)
        rid = seen[0][0][seen[0][0].index("--run-id") + 1]
        assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d pid \d+", rid), rid
        for args, cuda, log_path, guard in seen:
            assert args[args.index("--expect-sha256") + 1] == OWN and args[args.index("--out-root") + 1] == d
            assert args[args.index("--run-id") + 1] == rid
            assert (cuda is None) == (args[0] == "dinov2"), (args[0], cuda)
            assert log_path == os.path.join(d, "logs", f"latency_{args[0]}.log")
            assert guard is None, (args[0], guard)     # each step finds the run open when it starts
        dino = [a for a, _, _, _ in seen if a[0] == "dinov2"][0]
        assert dino[dino.index("--gpu-allow") + 1] == "ksdeui.exe"
        with open(os.path.join(d, "logs", "latency.stamps"), encoding="utf-8") as f:
            st = f.read().splitlines()
        assert st[0].startswith("# latency (E6, D59) run-all, started")
        assert st[1] == f"{OWN} *scripts/cmp728/latency.py" and st[2] == "a" * 64 + " *work/out/cmp728/x.csv"
        assert st[3] == f"begin {rid}" and [x.split()[0] for x in st[4:8]] == list(LT.STEPS)
        assert all(" exit=0 " in x for x in st[4:8]) and st[-1].startswith("end ")
        # after the end no step may run, neither under that run id nor another
        state = LT.read_run_state(d)
        assert state["run_id"] == rid and state["ended"] and state["exits"] == {s: 0 for s in LT.STEPS}
        for step in LT.STEPS:
            assert quiet(LT.main, [step, "--expect-sha256", OWN, "--run-id", rid, "--out-root", d]) == 3
        assert not os.path.exists(os.path.join(d, LT.PART_DIRNAME))
        # a failing step stops the run, and the stopped run accepts no further step
        seen.clear()
        rc = LT.run_all(OWN, out_root=d, runner=lambda a, e, p: (seen.append(a[0]) or (3 if a[0] == "dinov2" else 0)),
                        preflight_fn=lambda o: {})
        assert rc == 3 and seen == ["logs", "heads", "dinov2"]
        with open(os.path.join(d, "logs", "latency.stamps"), encoding="utf-8") as f:
            tail = f.read().splitlines()[-2:]
        assert tail[0].startswith("dinov2 exit=3 ") and tail[1].startswith("STOP dinov2 failed")
        state = LT.read_run_state(d)
        assert state["stopped"] and state["exits"] == {"logs": 0, "heads": 0, "dinov2": 3}
        for step in ("dinov2", "report"):
            assert LT.run_guard(state, step, state["run_id"]) is not None


def test_subprocess_plumbing():
    with Tmp() as d:
        log_path = os.path.join(d, "step.log")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1")
        rc = LT._subprocess_runner(["logs", "--expect-sha256", "0" * 64, "--run-id", "x", "--out-root", d], env,
                                   log_path)
        assert rc == 2
        with open(log_path, encoding="utf-8") as f:
            text = f.read()
        assert text.startswith("=== logs ") and "refused: --expect-sha256" in text
        # the right sha256 but no open run: the run guard refuses in the child process
        rc = LT._subprocess_runner(["heads", "--expect-sha256", OWN, "--run-id", "x", "--out-root", d], env, log_path)
        assert rc == 3
        with open(log_path, encoding="utf-8") as f:
            text = f.read()
        assert "=== heads " in text and "has no begin line" in text and "nothing was run" in text
        # a run id as run-all makes it (with spaces) reaches the child intact and opens its guard: the step runs
        # and stops on its missing inputs (exit 1), writing no part
        rid = "2026-11-29 01:00:00 pid 77"
        write_stamps(d, rid, [])
        rc = LT._subprocess_runner(["logs", "--expect-sha256", OWN, "--run-id", rid, "--out-root", d], env, log_path)
        with open(log_path, encoding="utf-8") as f:
            text = f.read()
        assert rc == 1 and "input error:" in text.split("=== logs ")[-1], text[-500:]
        assert not os.path.exists(os.path.join(d, LT.PART_DIRNAME))


# ------------------------------------------------------------------------------------------------ runner
def main() -> int:
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = []
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"ok   {name} ({time.time() - t0:.1f} s)")
        except Exception:                            # noqa: BLE001
            failed.append(name)
            print(f"FAIL {name} ({time.time() - t0:.1f} s)")
            traceback.print_exc()
    print(f"{len(tests) - len(failed)} of {len(tests)} tests passed" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
