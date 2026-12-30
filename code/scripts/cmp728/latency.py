"""latency.py -- CMP 728: study E6, compute and latency (protocol Section 27, D59). Descriptive; it tests nothing.

NEW file, written 2026-11-29. Registered design: work/out/cmp728/protocol.md D59 ("Feature extraction time per crop
(GPU), head inference time (CPU), VLM time per crop (from the run logs) and the robot tour times are measured on a
fixed batch and reported. It tests nothing.") and D61 (agent code and an independent review, a sha256 freeze before
the run, GPU jobs one at a time). No hypothesis is tested, no label is read, no real crop, real frame or twin render
is read or viewed, and nothing is computed from a Kat_2 label or prediction.

Fixed batch (decision)
  256 simulator validation crops: the rows with split == val of work/out/cmp728/sim/plain/manifest.csv (3,000 rows,
  1,000 per class; the arms are pose-matched, D7, so every arm has the same validation sample_ids, which is checked),
  drawn without replacement by numpy.random.default_rng(20261129).choice(3000, 256) and kept in manifest order. The
  same 256 sample_ids are used in every arm. Every image's sha256 must equal its manifest row (frozen in
  freeze/step2_sim.sha256).

Timing protocol (every benchmark)
  time.perf_counter; one untimed warm-up pass over the whole batch, then 5 timed passes (D59's warm-up and 5 repeats);
  Python's garbage collector is off during the timed passes; with CUDA, torch.cuda.synchronize() runs before each
  timed pass and, inside its timer, after it. Time per crop = pass time / 256. The reported value is the median over
  the 5 passes (mean, std, min, max and the raw pass times are kept), plus the distribution of the single calls inside
  the timed passes (1,280 calls at batch 1).

Steps (run-all runs each, in this order, as python -B scripts/cmp728/latency.py <step> --expect-sha256 HEX --run-id ID)
  logs    CPU. Everything recorded by earlier runs; nothing is re-run:
          - VLM time per crop from work/out/cmp728/vlm/ and every work/out/cmp728/twin*_vlm/vlm/ (calls.jsonl and
            run_<variant>.json). Registered records: the prefix of calls.jsonl whose sha256 equals the cache_sha256
            that the LAST run log recorded (appended later records, e.g. of a later study, are excluded and
            counted). A run's own calls are the counts.called lines that end at its own cache_sha256 prefix; lines
            before them are 'not in a run log' (e.g. the call of a run the GPU guard stopped). Each record's crop
            sha256 is first located in its raw line by a byte pattern, without parsing the line (vlm_baseline writes
            sort_keys JSON with the default separators, so '"crop_sha256": "<64 hex>"' occurs exactly once per
            line; any other count stops the step), and joined to the run log's manifest (whose sha256 must equal
            manifest_sha256): ONLY records whose crop is a Kat_1 crop are parsed and used; every other record is
            only counted, and its line is never parsed (a reply's token count would reveal its answer). A used
            record's parsed crop sha256 must equal the located one; its (model digest, prompt sha256, config
            sha256) must equal its run log's, and a record of a run must lie within that run's started-finished
            window (1 s slack); a record that breaks either rule stops the step (InputError), so both counts are 0
            in a part. Per call: client wall time = sum of the attempts' wall_s (the HTTP round trip as
            vlm_baseline.py timed it; it excludes the GPU check that vlm_baseline runs before every call), Ollama's
            total_duration and load_duration. A call is cold when load_duration >= 1 s (the model was loaded for
            it); per-crop statistics are given for the warm calls, the cold ones separately. The run logs' own
            pooled timing fields are not used (they pool both floors).
          - Recorded DINOv2 extraction runs: every features/<set>.json sidecar (features.py stats: images computed,
            inference seconds, first-batch seconds, steady and overall img/s; batch 64 and 8 loader workers are
            features.py's CLI defaults, the sidecars do not record them). The offline cost of the simulator route
            counts exactly SIM_SETS (sim_plain, sim_appearance, sim_clutter): each must have exactly one sidecar
            features/<set>.json whose out_sha256 equals the frozen sha256 of features/<set>.npz in
            freeze/step2b_features.sha256, else InputError; other sim_* sidecars (e.g. of a later study) are listed
            but never counted.
          - Simulator generation: sim/runs.jsonl and sim/dataset.json 'timing' (frozen), cross-checked against the
            'generated N samples in S s' line of logs/sim_dataset_full.log. The per-sample times are worker time:
            time.perf_counter inside each worker process (sim_dataset calls them 'cpu s per sample'), not CPU time.
          - Training: the 9 registered heads' train_seconds (models/<arm>_seed<k>.json, frozen) and the train-all
            wall time (logs/train.stamps); the twins' Brush trainings from logs/twin*_queue.stamps (the time between
            the brush_<fc> stamp and the stamp before it) with the step count from run_<fc>/export_<steps>.ply.
          - Robot tours, both floors (label-free): real/tours.json (frozen) totals and legs, analysis/robot_stats.json,
            and duration and driven length recomputed from real/traj_<fc>_tour<k>.npz (sha256 equal to
            robot_stats.json's record); the three sources must agree within 1e-6.
  heads   CPU (CUDA hidden). train_head.load_head and train_head.predict_proba (imported, frozen) of the 9 registered
          heads (each .pt equal to freeze/step3_models.sha256), each on its own arm's registered features of the
          fixed batch (features/sim_<arm>.npz, frozen; feature sha256 equal to the manifest's). Batch sizes 1 and 64;
          torch threads 1 (train_head's TRAIN_THREADS) and torch's default. Built-in check: the timed probabilities
          equal preds_sim/<arm>_seed<k>__on_<arm>.csv (its sha256 as recorded in the frozen preds_sim/matrix.json)
          within HEAD_PROB_TOL = 1e-5 (the registered CSVs come from batch 4096 at torch's default threads; CPU
          GEMM can change the last float32 bits with the batch size and thread count; another head differs by more
          than 1e-2), with the same argmax unless the reference's top-2 margin is below twice the tolerance (2e-5);
          else the step refuses. The load time of each head is recorded.
  dinov2  GPU, fp32. Refuses before torch is imported unless the GPU is idle:
          - an Ollama name (ollama*, llama-server*) given with --gpu-allow is refused at once (run 'ollama stop
            qwen2.5vl:7b' first): the VLM's runner keeps the model resident, and D61 runs one GPU job at a time;
          - vlm_baseline.gpu_check (imported, frozen: a python*/torchrun*/brush*/colmap*/... compute process or an
            unknown process blocks; desktop processes and the names given with --gpu-allow are allowed; allowed
            names are recorded), and here an Ollama process always blocks;
          - the utilization.gpu of nvidia-smi's GPU 0 must be at most GPU_UTIL_MAX_PCT = 5 % (a value that cannot be
            read refuses too).
          After the benchmark both are repeated (this process excluded), after a GPU_SETTLE_S = 2 s wait so that
          nvidia-smi's utilisation sample no longer covers the benchmark; a failure there adds a note to the part
          and the report. The rule and both readings are recorded (gpu_rule), with nvidia-smi's GPU state (clocks,
          power, temperature, memory) before and after.
          features.load_model('cuda') is the model (features.py's own loading: local hub code and checkpoint, strict
          load, eval, TF32 off). The checkpoint, hub code and features.py sha256 must equal the extractor recorded
          in features/sim_<arm>.npz's meta. Measured, in order:
          a. CUDA start-up (first tensor on the device) and the model load time;
          b. JPEG decode + resize to 392x518 (features.preprocess on the bytes in memory, one thread; file reading
             excluded) for the batch of each arm (the arms differ in JPEG content and quality);
          c. the model time at batch sizes 1 and 64 on the plain arm's batch (plain crops are JPEG q90 like the real
             crops; the model's cost does not depend on the content): per batch, the pinned uint8 tensor goes to the
             GPU (non_blocking), features.embed (normalise, forward_features, CLS and mean patch token) and the copy
             back to the CPU, i.e. the per-batch work of features.extract; with the peak GPU memory per batch size;
          d. end to end at batch 1 for each arm: bytes -> features.preprocess -> GPU -> 768-d feature, one crop at a
             time, as a robot would process its views.
          Built-in check: every feature computed in c and d must equal the registered feature of its sample
          (features/sim_<arm>.npz) within a relative L2 error of 1e-3 (CUDA features differ in the last bits with
          the batch), else the step refuses. Parameters are counted and the multiply-accumulates (MACs) of one
          forward_features pass are derived from the model's modules (patch-embedding convolution, every Linear of
          the blocks applied to every token, and the two attention matmuls 2 N^2 d per block; norms, softmax, GELU,
          LayerScale and the token mean are not counted).
  report  CPU. Merges the parts into work/out/cmp728/analysis/latency.json and latency.md: hardware and software,
          the per-crop table, the VLM / (DINOv2 + head) ratio, the robot tours per floor with the perception time
          per tour as a share of the drive time, and the offline costs. A part is used only when this script
          version wrote it, its run_id is the id on the LAST 'begin' line of logs/latency.stamps, and that run's
          stamps record 'exit=0' for its step; any other part ('part from another run', another script version, a
          failed step) or a missing one is reported as not run.
  run-all --confirm-sha256 HEX   refuses unless HEX is this file's sha256, and refuses an Ollama name in
          --gpu-allow (exit 3); then checks the frozen inputs, stamps the script and their sha256 to
          work/out/cmp728/logs/latency.stamps, stamps 'begin <run id>' (run id = '<YYYY-mm-dd HH:MM:SS> pid <pid>'),
          runs the four steps as their own processes (each with --expect-sha256 and --run-id <run id>, its output
          appended to logs/latency_<step>.log; only dinov2 sees the GPU, the others run with CUDA_VISIBLE_DEVICES=-1),
          stamps each step's exit code and stops at the first failing step ('STOP'); at the end it stamps the sha256
          of the outputs and 'end'.
  Steps run only inside run-all: a step refuses (exit 3, nothing run) unless its --run-id is the id of the open
  run, i.e. the last 'begin' line of logs/latency.stamps with no 'STOP' or 'end' line and no exit stamp of that
  step after it. So every part is written by a run whose stamps record it.
  Parts: work/out/cmp728/latency/<step>.json (atomic writes: <path>.tmp, then os.replace), each with its run_id.
  Exit codes: 0 done, 1 bad or changed input, 2 wrong sha256, 3 refused by a guard (GPU busy, no CUDA, not the
  open run, an Ollama name allowed).

Public API (for the tests)
  summarize(values) -> dict; time_calls(fn, *, warmup, repeats, sync=None, clock=time.perf_counter,
  before_timed=None) -> (pass seconds, last result); select_batch(rows, n, seed); fixed_batch(out_root);
  parse_stamps(text); stamp_durations(entries); parse_sim_log(text); prefix_line_counts(path, shas);
  vlm_source(name, vlm_dir, out_root, index); feature_runs(out_root); sim_feature_check(rows, out_root, index);
  vit_macs(model, height, width); compare_features(a, b); is_ollama_name(name); ollama_allowed(allow);
  gpu_idle_check(...); gpu_utilisation(state); utilisation_ok(state); nvidia_query(...); bench_model(...);
  bench_heads(...); step_logs / step_heads / step_dinov2 / step_report(out_root, ...); read_run_state(out_root);
  run_guard(state, step, run_id); load_parts(out_root, script_sha); build_result(parts, ...); render_md(result);
  run_all(confirm, ...); main(argv).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # the PhD scripts' fix for the anaconda libiomp5 clash

import argparse  # noqa: E402
import csv  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import ntpath  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "work", "out", "cmp728")
SCRIPT = os.path.abspath(__file__)

STUDY = "latency"
PART_DIRNAME = "latency"                 # work/out/cmp728/latency/<step>.json
PART_STEPS = ("logs", "heads", "dinov2")
STEPS = ("logs", "heads", "dinov2", "report")
GPU_STEPS = ("dinov2",)

ARMS = ("plain", "appearance", "clutter")
SEEDS = (0, 1, 2)
VARIANTS = ("noise", "zero")
CLASSES = ("starter_bars", "formwork", "concrete")
FLOOR_USED = "Kat_1"                     # the only floor whose VLM call records are read (D31 (c), D59)
FLOOR_CODES = {"1d": "Kat_1", "2d": "Kat_2"}

BATCH_N = 256
BATCH_SEED = 20261129
BATCH_SIZES = (1, 64)
WARMUP = 1                               # untimed passes over the whole batch before the timed ones
REPEATS = 5                              # timed passes (D59)
GPU_ARM = "plain"                        # arm of the batch for the model-time benchmark (JPEG q90 like real crops)
COLD_LOAD_S = 1.0                        # a VLM call whose Ollama load_duration is at least this loaded the model
FEATURE_TOL_REL_L2 = 1e-3                # timed feature vs registered feature
HEAD_PROB_TOL = 1e-5                     # timed head probabilities vs registered simulator predictions
HEAD_TIE_MARGIN = 2 * HEAD_PROB_TOL      # the argmax must agree unless the reference's top-2 margin is below this
AGREE_TOL = 1e-6                         # robot: tours.json vs robot_stats.json vs trajectory
SIM_LOG_TOL_S = 0.1
INPUT_HW = (518, 392)                    # features.py INPUT_H, INPUT_W (checked against the module at run time)
SIM_SETS = ("sim_plain", "sim_appearance", "sim_clutter")   # the simulator route's feature sets (offline cost)
SIM_SETS_FREEZE = "step2b_features.sha256"                  # the freeze list of their .npz files
OLLAMA_PREFIXES = ("ollama", "llama-server")  # file names of Ollama's server (vlm_baseline's rule) and model runner
OLLAMA_STOP_HINT = "run 'ollama stop qwen2.5vl:7b' first"
GPU_UTIL_MAX_PCT = 5.0                   # nvidia-smi utilization.gpu of GPU 0 before (refuse) and after (note)
GPU_SETTLE_S = 2.0                       # wait before the after-benchmark checks (the utilisation sample window)

GPU_FIELDS = ("name", "driver_version", "memory.total", "memory.used", "utilization.gpu", "temperature.gpu",
              "power.draw", "power.limit", "clocks.sm", "clocks.max.sm", "clocks.mem", "clocks.max.mem", "pstate",
              "pcie.link.gen.current", "pcie.link.width.current", "compute_cap", "vbios_version")
FREEZE_FILES = ("step1_code.sha256", "step2_sim.sha256", "step2b_features.sha256", "step3_models.sha256",
                "step4_real.sha256", "step5_preds.sha256", "vlm_preds.sha256", "twin_vlm_preds.sha256",
                "twin_v2_preds.sha256", "twin_v1f_preds.sha256", "twin_v1f_s2_preds.sha256")
FROZEN_IMPORTS = ("features.py", "train_head.py", "vlm_baseline.py")


class InputError(ValueError):
    """An input is missing, malformed or not the frozen one (exit code 1)."""


class RefusedError(RuntimeError):
    """A guard refused to run (exit code 3)."""


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rel(path: str) -> str:
    """Project-relative path with forward slashes when inside the project, else the absolute path."""
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:
        return p.replace("\\", "/")
    return p.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def now_stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _plain(obj):
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None, tuple keys refused."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def atomic_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: str, obj) -> None:
    atomic_text(path, json.dumps(_plain(obj), indent=1, ensure_ascii=False, allow_nan=False) + "\n")


def resolve_path(p: str, out_root: str) -> str:
    """A path recorded in a project file: anything under 'work/out/cmp728/' is re-rooted to out_root (so tests can use
    a temporary tree); another relative path is relative to the project root; an absolute path is kept."""
    q = str(p).replace("\\", "/")
    key = "work/out/cmp728/"
    i = q.lower().find(key)
    if i >= 0:
        return os.path.normpath(os.path.join(out_root, q[i + len(key):]))
    if os.path.isabs(q):
        return os.path.normpath(q)
    return os.path.normpath(os.path.join(ROOT, q))


def parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(str(s))


def summarize(values) -> dict:
    """n, mean, median, std (n - 1), min, max, p10, p90 of the finite values (numpy linear percentiles)."""
    v = np.asarray([float(x) for x in values if x is not None and math.isfinite(float(x))], dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0, "min": float(v.min()), "max": float(v.max()),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def time_calls(fn, *, warmup: int = WARMUP, repeats: int = REPEATS, sync=None, clock=time.perf_counter,
               before_timed=None):
    """Calls fn() `warmup` times untimed, then `repeats` times timed. With `sync` (e.g. torch.cuda.synchronize), it
    runs before each timed call and, inside the timer, after it. `before_timed()` runs once between the warm-up and
    the timed calls (e.g. to clear per-call records). The garbage collector is off during the timed calls.
    Returns (list of seconds per timed call, the last call's result)."""
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup >= 0")
    for _ in range(warmup):
        fn()
    if before_timed is not None:
        before_timed()
    times, out = [], None
    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        for _ in range(repeats):
            if sync is not None:
                sync()
            t0 = clock()
            out = fn()
            if sync is not None:
                sync()
            times.append(clock() - t0)
    finally:
        if was_enabled:
            gc.enable()
    return times, out


def pass_summary(pass_s: list[float], n_items: int, call_s: list[float] | None = None,
                 items_per_call: int | None = None) -> dict:
    """Pass times -> per-item statistics (the median over passes is the reported value)."""
    out = {"pass_s": [float(t) for t in pass_s], "n_items": int(n_items),
           "per_item_s": summarize([t / n_items for t in pass_s]),
           "items_per_s": float(n_items / np.median(pass_s)) if pass_s and np.median(pass_s) > 0 else None}
    if call_s is not None:
        out["call_s"] = summarize(call_s)
        out["items_per_call"] = items_per_call
    return out


# ------------------------------------------------------------------------------------------------ freeze lists
def load_freeze_index(out_root: str) -> dict[str, list[tuple[str, str]]]:
    """{path as listed: [(sha256, freeze file name)]} from the freeze lists this study relies on."""
    idx: dict[str, list[tuple[str, str]]] = {}
    for name in FREEZE_FILES:
        p = os.path.join(out_root, "freeze", name)
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^([0-9a-f]{64}) \*(.+?)\s*$", line.strip())
                if m:
                    idx.setdefault(m.group(2).replace("\\", "/"), []).append((m.group(1), name))
    return idx


def freeze_key(path: str, out_root: str) -> str:
    """The key a freeze list uses for `path`: 'work/out/cmp728/<path relative to out_root>' inside out_root, else
    the project-relative path (scripts/cmp728/...)."""
    a, o = os.path.abspath(path), os.path.abspath(out_root)
    try:
        r = os.path.relpath(a, o)
    except ValueError:
        r = ".."
    if not r.startswith(".."):
        return "work/out/cmp728/" + r.replace("\\", "/")
    return rel(a)


def check_input(path: str, out_root: str, index: dict, *, required: bool = False, sha: str | None = None) -> dict:
    """sha256 of an input and its freeze status ('match', 'not listed'); a listed file whose sha256 differs, or an
    unlisted one when required, is an InputError."""
    if not os.path.isfile(path):
        raise InputError(f"{rel(path)}: missing")
    sha = sha or sha256_file(path)
    key = freeze_key(path, out_root)
    listed = index.get(key, [])
    if listed and not any(s == sha for s, _ in listed):
        raise InputError(f"{key}: sha256 {sha[:12]} differs from the frozen {[s[:12] for s, _ in listed]} "
                         f"({sorted({n for _, n in listed})})")
    if required and not listed:
        raise InputError(f"{key}: not in a freeze list")
    return {"path": rel(path), "sha256": sha, "freeze": "match" if listed else "not listed",
            "freeze_lists": sorted({n for s, n in listed if s == sha})}


# ------------------------------------------------------------------------------------------------ fixed batch
def select_batch(rows: list[dict], n: int = BATCH_N, seed: int = BATCH_SEED) -> list[int]:
    """Indices into `rows` (validation rows in manifest order): n drawn without replacement, sorted."""
    if n > len(rows):
        raise InputError(f"the batch needs {n} rows, only {len(rows)} exist")
    idx = np.random.default_rng(seed).choice(len(rows), size=n, replace=False)
    return sorted(int(i) for i in idx)


def fixed_batch(out_root: str = OUT, index: dict | None = None, n: int = BATCH_N, seed: int = BATCH_SEED) -> dict:
    """The fixed batch: ids, and per arm the image paths and manifest sha256 (see the module docstring)."""
    index = load_freeze_index(out_root) if index is None else index
    inputs, val_rows = {}, {}
    for arm in ARMS:
        man = os.path.join(out_root, "sim", arm, "manifest.csv")
        inputs[f"sim/{arm}/manifest.csv"] = check_input(man, out_root, index)
        rows = read_csv(man)
        val_rows[arm] = [r for r in rows if r.get("split") == "val"]
    ref_ids = [r["sample_id"] for r in val_rows[ARMS[0]]]
    for arm in ARMS[1:]:
        if [r["sample_id"] for r in val_rows[arm]] != ref_ids:
            raise InputError(f"sim/{arm}: validation sample_ids differ from sim/{ARMS[0]} (D7 says pose-matched)")
    pick = select_batch(val_rows[ARMS[0]], n, seed)
    ids = [ref_ids[i] for i in pick]
    arms = {}
    for arm in ARMS:
        sel = [val_rows[arm][i] for i in pick]
        arms[arm] = {"paths": [resolve_path(r["img"], out_root) for r in sel],
                     "sha256": [r["sha256"].lower() for r in sel],
                     "labels": [r["label"] for r in sel]}
    counts = Counter(arms[ARMS[0]]["labels"])
    return {"n": len(ids), "seed": seed, "source": "sim/<arm>/manifest.csv, split == val", "n_val": len(ref_ids),
            "ids": ids, "ids_sha256": sha256_text("\n".join(ids)), "class_counts": {c: counts.get(c, 0)
                                                                                    for c in CLASSES},
            "arms": arms, "inputs": inputs}


def batch_record(batch: dict) -> dict:
    """The batch as written to a part (ids, not paths)."""
    return {k: batch[k] for k in ("n", "seed", "source", "n_val", "ids", "ids_sha256", "class_counts")}


def read_batch_bytes(batch: dict, arm: str) -> list[bytes]:
    """The batch's image bytes of one arm; each sha256 must equal its manifest row."""
    out = []
    for p, want in zip(batch["arms"][arm]["paths"], batch["arms"][arm]["sha256"]):
        if not os.path.isfile(p):
            raise InputError(f"{rel(p)}: missing")
        with open(p, "rb") as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != want:
            raise InputError(f"{rel(p)}: sha256 differs from the manifest")
        out.append(data)
    return out


def registered_rows(feat_path: str, ids: list[str], want_sha: list[str], load_set) -> tuple[np.ndarray, dict]:
    """(features (n, 768) of `ids` in order, the set's features.py meta); each row's image sha256 must equal the
    manifest's."""
    fids, feats, fshas, meta = load_set(feat_path)
    pos = {str(s): i for i, s in enumerate(fids)}
    rows = []
    for sid, sha in zip(ids, want_sha):
        if sid not in pos:
            raise InputError(f"{rel(feat_path)}: no feature for {sid}")
        if str(fshas[pos[sid]]).lower() != sha:
            raise InputError(f"{rel(feat_path)}: {sid}: image sha256 differs from the manifest (stale features?)")
        rows.append(pos[sid])
    return np.asarray(feats[np.array(rows)], dtype=np.float32), (meta or {})


# ------------------------------------------------------------------------------------------------ hardware
def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def host_info() -> dict:
    """CPU, memory, OS and Python of this machine (no host name, no user name)."""
    info = {"cpu": {"name": cpu_name(), "logical_cpus": os.cpu_count(), "physical_cores": None},
            "ram_bytes": None, "os": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0], "numpy": np.__version__}
    try:
        import psutil
        info["cpu"]["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_bytes"] = int(psutil.virtual_memory().total)
    except Exception:                        # noqa: BLE001 (psutil is optional)
        pass
    return info


def nvidia_query(nvidia_smi: str = "nvidia-smi", fields=GPU_FIELDS, run=subprocess.run) -> dict:
    """GPU state from `nvidia-smi --query-gpu` (a query; nothing runs on the GPU). Units without suffix: MiB, %, C,
    W, MHz. Output is decoded as UTF-8 with replacement (never the console code page)."""
    cmd = [nvidia_smi, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    try:
        r = run(cmd, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return {"ok": False, "error": f"nvidia-smi failed: {e!r}", "gpus": [], "time": now_iso()}
    if r.returncode != 0:
        err = (r.stderr or b"").decode("utf-8", "replace").strip()[:300]
        return {"ok": False, "error": f"nvidia-smi exit {r.returncode}: {err}", "gpus": [], "time": now_iso()}
    gpus = []
    for row in csv.reader(io.StringIO((r.stdout or b"").decode("utf-8", "replace")), skipinitialspace=True):
        if not row:
            continue
        if len(row) != len(fields):
            return {"ok": False, "error": f"nvidia-smi: {len(row)} columns, expected {len(fields)}", "gpus": [],
                    "time": now_iso()}
        gpus.append(dict(zip(fields, (c.strip() for c in row))))
    return {"ok": bool(gpus), "error": None if gpus else "no GPU listed", "gpus": gpus, "time": now_iso()}


def is_ollama_name(name) -> bool:
    """True for the file name (or path) of an Ollama process: its server and helpers (ollama*, as vlm_baseline
    recognises Ollama) or its model runner (llama-server*)."""
    base = ntpath.basename(str(name).strip().lower().replace("/", "\\"))
    return base.startswith(OLLAMA_PREFIXES)


def ollama_allowed(allow) -> list[str]:
    """The Ollama names among `allow` (--gpu-allow); the dinov2 step and run-all refuse them."""
    return [str(a) for a in allow if is_ollama_name(a)]


def gpu_idle_check(allow=(), nvidia_smi: str = "nvidia-smi", *, base_check=None, own_pids=()) -> dict:
    """vlm_baseline.gpu_check (frozen rule: GPU-job prefixes and unknown processes block, desktop processes and the
    names in `allow` do not), plus: an Ollama process (is_ollama_name) always blocks, even when named in `allow`.
    Processes in `own_pids` are ignored. Only file names (never full paths) are kept."""
    if base_check is None:
        import vlm_baseline as VB
        base = VB.gpu_check(nvidia_smi, list(allow))
    else:
        base = base_check()
    allow_l = {str(a).lower() for a in allow}
    own = {str(p) for p in own_pids}
    procs, blocking = [], []
    for p in base.get("processes", []):
        exe = ntpath.basename(str(p.get("name", "")).replace("/", "\\")).lower()
        cls = p.get("class")
        if str(p.get("pid", "")).strip() in own:
            procs.append({"exe": exe, "class": "this process"})
            continue
        block = cls == "block" or cls == "ollama" or is_ollama_name(exe)
        procs.append({"exe": exe, "class": cls, "blocks": block})
        if block:
            blocking.append(exe)
    ok = base.get("error") is None and not blocking
    return {"ok": ok, "error": base.get("error"), "blocking": blocking, "processes": procs,
            "allowed": sorted(allow_l), "time": now_iso(),
            "rule": "vlm_baseline.gpu_check; an Ollama process (ollama*, llama-server*) always blocks"}


def gpu_utilisation(state) -> float | None:
    """utilization.gpu (%) of the first GPU of an nvidia_query result; None when missing or not a finite number."""
    try:
        v = float((state or {})["gpus"][0]["utilization.gpu"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def utilisation_ok(state, max_pct: float = GPU_UTIL_MAX_PCT) -> tuple[float | None, bool]:
    """(utilization.gpu of GPU 0, whether it is at most max_pct); a value that cannot be read is not ok."""
    u = gpu_utilisation(state)
    return u, u is not None and u <= max_pct


# ------------------------------------------------------------------------------------------------ log parsing
_STAMP_TS = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*$")
_STAMP_HASH = re.compile(r"^[0-9a-f]{64} \*")


def parse_stamps(text: str) -> list[dict]:
    """The timestamped lines of a .stamps file, in order: {line, label, name, exit, time}. Hash lines and lines
    without a trailing 'YYYY-mm-dd HH:MM:SS' are skipped. name = the label's first word; exit = the N of 'exit=N'."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#") or _STAMP_HASH.match(s):
            continue
        m = _STAMP_TS.search(s)
        if not m:
            continue
        label = s[:m.start()].strip()
        e = re.search(r"\bexit=(-?\d+)\b", label)
        out.append({"line": i, "label": label, "name": label.split()[0] if label else "",
                    "exit": int(e.group(1)) if e else None,
                    "time": datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")})
    return out


def stamp_durations(entries: list[dict]) -> list[dict]:
    """Seconds from the previous timestamped line to each one (None for the first)."""
    out = []
    for k, e in enumerate(entries):
        d = None if k == 0 else (e["time"] - entries[k - 1]["time"]).total_seconds()
        out.append({"name": e["name"], "label": e["label"], "exit": e["exit"], "seconds": d,
                    "time": e["time"].strftime("%Y-%m-%d %H:%M:%S")})
    return out


_SIM_GEN = re.compile(r"generated (\d+) samples in ([\d.]+) s \(([\d.]+) samples/s overall, ([\d.]+) samples/s after "
                      r"warm-up; cpu s per sample: pose ([\d.]+) render ([\d.]+) write ([\d.]+)\)")
_SIM_START = re.compile(r"\bstart n=(\d+) workers=(\d+)\b")


def parse_sim_log(text: str) -> dict:
    """The 'start n=.. workers=..' and the last 'generated N samples in S s (...)' lines of sim_dataset's log."""
    out = {"start": None, "generated": None}
    for line in text.splitlines():
        m = _SIM_START.search(line)
        if m:
            out["start"] = {"n": int(m.group(1)), "workers": int(m.group(2))}
        m = _SIM_GEN.search(line)
        if m:
            out["generated"] = {"samples": int(m.group(1)), "wall_s": float(m.group(2)),
                                "rate_overall": float(m.group(3)), "rate_steady": float(m.group(4)),
                                "cpu_s_per_sample": {"pose": float(m.group(5)), "render": float(m.group(6)),
                                                     "write": float(m.group(7))}}
    return out


def prefix_line_counts(path: str, shas) -> tuple[dict[str, int], int]:
    """({sha256: n} where the first n lines of the file (bytes, line ends included) hash to that sha256, the
    total number of lines). A sha256 that no line-boundary prefix reaches is absent."""
    want = {str(s).lower() for s in shas if s}
    found: dict[str, int] = {}
    h = hashlib.sha256()
    if h.hexdigest() in want:
        found[h.hexdigest()] = 0
    n = 0
    with open(path, "rb") as f:
        for line in f:
            h.update(line)
            n += 1
            d = h.copy().hexdigest()
            if d in want and d not in found:
                found[d] = n
    return found, n


# the crop key of a calls.jsonl record as vlm_baseline writes it (json.dumps(sort_keys=True), default separators);
# inside a JSON string value every quote is escaped, so a reply cannot contain this byte pattern
_CROP_KEY = re.compile(rb'"crop_sha256": "([0-9a-f]{64})"')


def _first_lines(path: str, n: int) -> list[bytes]:
    out = []
    with open(path, "rb") as f:
        for line in f:
            if len(out) >= n:
                break
            out.append(line)
    return out


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def vlm_source(name: str, vlm_dir: str, out_root: str, index: dict, *, floor: str = FLOOR_USED,
               cold_load_s: float = COLD_LOAD_S) -> dict:
    """VLM time per crop of one VLM output folder (calls.jsonl, run_<variant>.json); see the module docstring."""
    runs = []
    for v in VARIANTS:
        p = os.path.join(vlm_dir, f"run_{v}.json")
        if os.path.isfile(p):
            runs.append({"variant": v, "path": p, "log": read_json(p), "check": check_input(p, out_root, index)})
    if not runs:
        raise InputError(f"{rel(vlm_dir)}: no run_<variant>.json")
    for r in runs:
        for k in ("started", "finished", "cache_sha256", "manifest", "manifest_sha256", "model_digest",
                  "prompt_sha256", "config_sha256", "counts"):
            if k not in r["log"]:
                raise InputError(f"{rel(r['path'])}: no '{k}'")
    runs.sort(key=lambda r: parse_iso(r["log"]["finished"]))
    calls = os.path.join(vlm_dir, "calls.jsonl")
    if not os.path.isfile(calls):
        raise InputError(f"{rel(calls)}: missing")
    cur_sha = sha256_file(calls)
    # a frozen calls.jsonl (freeze/vlm_preds.sha256) must still be a prefix of the file: the cache is append-only
    frozen = [s for s, _ in index.get(freeze_key(calls, out_root), [])]
    found, n_lines = prefix_line_counts(calls, [r["log"]["cache_sha256"] for r in runs] + frozen)
    for s in frozen:
        if s not in found:
            raise InputError(f"{rel(calls)}: the frozen copy ({s[:12]}) is not a prefix of the current file")
    calls_check = {"path": rel(calls), "sha256": cur_sha,
                   "freeze": "not listed" if not frozen else (
                       "match" if cur_sha in frozen else "the frozen copy is a prefix (records appended since)")}
    for r in runs:
        if r["log"]["cache_sha256"].lower() not in found:
            raise InputError(f"{rel(calls)}: no prefix has the cache_sha256 of {rel(r['path'])} (the cache was "
                             f"rewritten, not appended)")
    n_reg = max(found[r["log"]["cache_sha256"].lower()] for r in runs)
    owner: list[int | None] = [None] * n_reg
    prev_end = 0
    for k, r in enumerate(runs):
        end = found[r["log"]["cache_sha256"].lower()]
        called = int(r["log"]["counts"].get("called", 0))
        start = end - called
        if start < prev_end:
            raise InputError(f"{rel(r['path'])}: its {called} calls overlap the previous run's lines")
        for i in range(start, end):
            owner[i] = k
        r["own_lines"] = [start + 1, end] if called else []
        prev_end = end
    # crop sha256 -> floors, from the run logs' manifests
    sha_floors: dict[str, set] = {}
    manifests = {}
    for r in runs:
        mp = resolve_path(r["log"]["manifest"], out_root)
        if not os.path.isfile(mp):
            raise InputError(f"{rel(r['path'])}: manifest {rel(mp)} missing")
        if mp not in manifests:
            msha = sha256_file(mp)
            manifests[mp] = check_input(mp, out_root, index, sha=msha)
            for row in read_csv(mp):
                sha_floors.setdefault(str(row["sha256"]).lower(), set()).add(row["floor"])
        if manifests[mp]["sha256"] != str(r["log"]["manifest_sha256"]).lower():
            raise InputError(f"{rel(mp)}: sha256 differs from the manifest_sha256 of {rel(r['path'])}")
    used, n_not_used, other_config, time_outside = [], 0, [], []
    for i, line in enumerate(_first_lines(calls, n_reg)):
        hits = _CROP_KEY.findall(line)                  # located in the raw bytes; the line is not parsed here
        if len(hits) != 1:
            raise InputError(f"{rel(calls)} line {i + 1}: {len(hits)} '\"crop_sha256\": \"<hex>\"' keys in the "
                             f"line (vlm_baseline writes exactly 1)")
        crop = hits[0].decode("ascii")
        if sha_floors.get(crop, set()) != {floor}:
            n_not_used += 1                             # only counted: this line is never parsed
            continue
        rec = json.loads(line.decode("utf-8"))
        key = rec.get("key") or {}
        if key.get("crop_sha256") != crop:
            raise InputError(f"{rel(calls)} line {i + 1}: the parsed key's crop_sha256 is not the one located in "
                             f"the line")
        k = owner[i]
        ref = runs[k]["log"] if k is not None else runs[0]["log"]
        if (key.get("model_digest"), key.get("prompt_sha256"), rec.get("config_sha256")) != (
                ref["model_digest"], ref["prompt_sha256"], ref["config_sha256"]):
            other_config.append(i + 1)
            continue
        if k is not None:
            t = parse_iso(rec["time"]) if rec.get("time") else None
            if t is None or not (parse_iso(ref["started"]) - timedelta(seconds=1) <= t
                                 <= parse_iso(ref["finished"]) + timedelta(seconds=1)):
                time_outside.append(i + 1)
        att = rec.get("attempts") or []
        if not att:
            raise InputError(f"{rel(calls)} line {i + 1}: no attempts")
        wall = sum(float(a["wall_s"]) for a in att)
        server = [_num(a.get("total_duration_ns")) for a in att]
        server_s = sum(server) / 1e9 if all(s is not None for s in server) else None
        load = _num(att[0].get("load_duration_ns"))
        load_s = load / 1e9 if load is not None else None
        used.append({"run": runs[k]["variant"] if k is not None else "not in a run log", "wall_s": wall,
                     "server_s": server_s, "load_s": load_s, "cold": load_s is None or load_s >= cold_load_s,
                     "n_attempts": len(att), "prompt_eval_count": att[0].get("prompt_eval_count"),
                     "eval_count": sum(int(a.get("eval_count") or 0) for a in att)})
    if other_config or time_outside:
        raise InputError(f"{rel(calls)}: {len(other_config)} {floor} records whose (model digest, prompt sha256, "
                         f"config sha256) differ from their run log (lines {other_config[:5]}), "
                         f"{len(time_outside)} records of a run outside its started-finished window "
                         f"(lines {time_outside[:5]}); both must be 0")
    warm = [u for u in used if not u["cold"]]
    cold = [u for u in used if u["cold"]]

    def block(us):
        return {"n": len(us), "wall_s": summarize([u["wall_s"] for u in us]),
                "server_s": summarize([u["server_s"] for u in us]),
                "overhead_s": summarize([u["wall_s"] - u["server_s"] for u in us if u["server_s"] is not None]),
                "load_s": summarize([u["load_s"] for u in us])}

    by_run = {}
    for lab in [r["variant"] for r in runs] + ["not in a run log"]:
        us = [u for u in used if u["run"] == lab]
        if us:
            by_run[lab] = {"n": len(us), "n_cold": sum(1 for u in us if u["cold"]),
                           "warm_wall_s": summarize([u["wall_s"] for u in us if not u["cold"]])}
    first = runs[0]["log"]
    return {
        "source": name, "folder": rel(vlm_dir), "calls": calls_check, "calls_lines": n_lines,
        "registered_lines": n_reg, "lines_after_registered": n_lines - n_reg,
        "model": first.get("model"), "model_digest": first.get("model_digest"),
        "ollama_version": first.get("ollama_version"), "options_first": first.get("options_first"),
        "keep_alive": first.get("keep_alive"), "host": first.get("host"), "prompt_sha256": first.get("prompt_sha256"),
        "runs": [{"variant": r["variant"], "log": r["check"], "started": r["log"]["started"],
                  "finished": r["log"]["finished"], "own_lines": r["own_lines"],
                  "script_sha256": r["log"].get("script_sha256")} for r in runs],
        "manifests": list(manifests.values()),
        "floor_used": floor, "n_records_used": len(used), "n_records_not_used": n_not_used,
        "n_records_other_config": len(other_config), "n_run_records_outside_run_window": len(time_outside),
        "record_rules": "a used record's parsed crop sha256 equals the located one; its model digest, prompt and "
                        "config equal its run log's; a run's record lies within the run's window (1 s slack); "
                        "else the step stops",
        "cold_rule": f"Ollama load_duration >= {cold_load_s} s", "n_cold": len(cold),
        "warm": block(warm), "cold": block(cold) if cold else None, "all": block(used), "by_run": by_run,
        "attempts": {str(k): v for k, v in sorted(Counter(u["n_attempts"] for u in used).items())},
        "prompt_eval_count": {str(k): v for k, v in sorted(Counter(u["prompt_eval_count"] for u in used).items(),
                                                           key=lambda kv: str(kv[0]))},
        "eval_count": summarize([u["eval_count"] for u in used]),
    }


def vlm_all(out_root: str, index: dict) -> list[dict]:
    """vlm/ (the real crops) first, then every twin*_vlm/vlm/ folder in the order its first run started."""
    out = [vlm_source("real", os.path.join(out_root, "vlm"), out_root, index)]
    twins = []
    for d in sorted(os.listdir(out_root)):
        if re.fullmatch(r"twin[A-Za-z0-9_]*_vlm", d) and os.path.isdir(os.path.join(out_root, d, "vlm")):
            twins.append(vlm_source(d[:-len("_vlm")], os.path.join(out_root, d, "vlm"), out_root, index))
    twins.sort(key=lambda s: (parse_iso(s["runs"][0]["started"]), s["source"]))
    return out + twins


def feature_runs(out_root: str) -> list[dict]:
    """The recorded features.py runs: one row per features/<set>.json sidecar with stats."""
    d = os.path.join(out_root, "features")
    rows = []
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        p = os.path.join(d, name)
        if not (name.endswith(".json") and os.path.isfile(p)):
            continue
        j = read_json(p)
        if not isinstance(j, dict) or "stats" not in j or "set" not in j:
            continue
        s = j["stats"]
        rows.append({"set": j["set"], "n": j.get("n"), "device": j.get("device"), "precision": j.get("precision"),
                     "n_computed": s.get("n_computed"), "n_cache_hits": s.get("n_cache_hits"),
                     "infer_s": s.get("infer_s"), "first_batch_s": s.get("first_batch_s"),
                     "steady_img_per_s": s.get("steady_img_per_s"), "img_per_s": s.get("img_per_s"),
                     "written": j.get("written"), "out_sha256": j.get("out_sha256"), "file": name,
                     "sidecar": rel(p), "sidecar_sha256": sha256_file(p)})
    return rows


def sim_feature_check(rows: list[dict], out_root: str, index: dict) -> dict:
    """The feature runs that the offline cost of the simulator route counts: exactly SIM_SETS, each with exactly one
    sidecar features/<set>.json whose out_sha256 equals the frozen sha256 of features/<set>.npz in
    freeze/step2b_features.sha256; else InputError. Returns {set: record}."""
    out = {}
    for s in SIM_SETS:
        rs = [r for r in rows if r["set"] == s]
        if len(rs) != 1 or rs[0].get("file") != f"{s}.json":
            raise InputError(f"features/: {len(rs)} sidecars of set {s} ({[r.get('file') for r in rs]}); exactly "
                             f"one, features/{s}.json, is expected")
        key = freeze_key(os.path.join(out_root, "features", f"{s}.npz"), out_root)
        frozen = [sha for sha, name in index.get(key, []) if name == SIM_SETS_FREEZE]
        if not frozen:
            raise InputError(f"{key}: not in freeze/{SIM_SETS_FREEZE}")
        got = str(rs[0].get("out_sha256") or "").lower()
        if got not in frozen:
            raise InputError(f"{rs[0]['sidecar']}: out_sha256 {got[:12] or 'missing'} is not the frozen "
                             f"features/{s}.npz ({frozen[0][:12]}, freeze/{SIM_SETS_FREEZE})")
        out[s] = {"sidecar": rs[0]["sidecar"], "out_sha256": got, "frozen_npz": key,
                  "freeze": f"match (freeze/{SIM_SETS_FREEZE})"}
    return out


def simulator_generation(out_root: str, index: dict) -> dict:
    """sim/runs.jsonl and sim/dataset.json timing, cross-checked with logs/sim_dataset_full.log."""
    sim = os.path.join(out_root, "sim")
    ds_path = os.path.join(sim, "dataset.json")
    runs_path = os.path.join(sim, "runs.jsonl")
    log_path = os.path.join(out_root, "logs", "sim_dataset_full.log")
    ds = read_json(ds_path)
    with open(runs_path, encoding="utf-8") as f:
        runs = [json.loads(line) for line in f if line.strip()]
    if not runs:
        raise InputError(f"{rel(runs_path)}: empty")
    reg = [r for r in runs if int(r.get("samples", -1)) == int(ds.get("n", -2))]
    if not reg:
        raise InputError(f"{rel(runs_path)}: no run with {ds.get('n')} samples")
    r = reg[-1]
    arms = sorted((ds.get("arms") or {}).keys())
    per = r.get("cpu_s_per_sample") or {}
    per_total = float(sum(float(v) for v in per.values()))
    out = {"samples": int(r["samples"]), "arms": arms, "renders": int(r["samples"]) * len(arms),
           "wall_s": float(r["wall_s"]), "workers": r.get("workers"), "rate_overall": r.get("rate_overall"),
           "rate_steady": r.get("rate_steady"), "worker_s_per_sample": per, "worker_s_per_sample_total": per_total,
           "worker_time": "time.perf_counter inside each worker process (sim_dataset's 'cpu_s_per_sample' in "
                          "sim/runs.jsonl, 'cpu s per sample' in its log): wall-clock time per worker, not CPU time",
           "mean_pose_tries": r.get("mean_pose_tries"), "started": r.get("started"),
           "inputs": {"dataset.json": check_input(ds_path, out_root, index),
                      "runs.jsonl": check_input(runs_path, out_root, index)},
           "n_runs_in_runs_jsonl": len(runs)}
    out["renders_per_s"] = out["renders"] / out["wall_s"]
    out["worker_s_total"] = per_total * out["samples"]
    if out["workers"]:
        out["workers_busy_share"] = out["worker_s_total"] / (out["wall_s"] * int(out["workers"]))
    ds_t = [t for t in (ds.get("timing") or []) if int(t.get("samples", -1)) == out["samples"]]
    out["dataset_json_wall_s"] = float(ds_t[-1]["wall_s"]) if ds_t else None
    if os.path.isfile(log_path):
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lg = parse_sim_log(f.read())
        out["log"] = {"path": rel(log_path), "sha256": sha256_file(log_path), **lg}
        g = lg.get("generated")
        out["log_agrees"] = bool(g and g["samples"] == out["samples"]
                                 and abs(g["wall_s"] - out["wall_s"]) <= SIM_LOG_TOL_S)
    else:
        out["log"], out["log_agrees"] = None, None
    if out["dataset_json_wall_s"] is not None and abs(out["dataset_json_wall_s"] - out["wall_s"]) > 1e-6:
        raise InputError("sim/dataset.json timing disagrees with sim/runs.jsonl")
    if out["log_agrees"] is False:
        raise InputError("logs/sim_dataset_full.log disagrees with sim/runs.jsonl")
    return out


def head_training(out_root: str, index: dict) -> dict:
    """train_seconds of the 9 registered heads and the train-all wall time from logs/train.stamps."""
    items = []
    for arm in ARMS:
        for seed in SEEDS:
            p = os.path.join(out_root, "models", f"{arm}_seed{seed}.json")
            chk = check_input(p, out_root, index)
            rec = read_json(p)
            hp = rec.get("hyperparameters") or {}
            n_train = int(sum((rec.get("class_counts") or {}).get("train", {}).values()))
            ts = float(rec["train_seconds"])
            ep = int(hp.get("epochs", 0)) or None
            items.append({"model": f"{arm}_seed{seed}", "arm": arm, "seed": seed, "train_seconds": ts,
                          "epochs": ep, "n_train": n_train, "batch_size": hp.get("batch_size"),
                          "threads": hp.get("threads"), "device": hp.get("device"), "best_epoch": rec.get("best_epoch"),
                          "s_per_epoch": ts / ep if ep else None,
                          "train_samples_per_s": n_train * ep / ts if ep and ts > 0 else None, "record": chk})
    out = {"items": items, "total_train_seconds": float(sum(i["train_seconds"] for i in items)),
           "train_seconds": summarize([i["train_seconds"] for i in items]),
           "by_arm": {a: summarize([i["train_seconds"] for i in items if i["arm"] == a]) for a in ARMS}}
    st = os.path.join(out_root, "logs", "train.stamps")
    out["train_all_wall_s"], out["stamps"] = None, None
    if os.path.isfile(st):
        with open(st, encoding="utf-8") as f:
            ents = parse_stamps(f.read())
        s0 = [e for e in ents if e["name"] == "train-all" and e["exit"] is None]
        s1 = [e for e in ents if e["name"] == "train-all" and e["exit"] is not None]
        if s0 and s1:
            out["train_all_wall_s"] = (s1[-1]["time"] - s0[-1]["time"]).total_seconds()
            out["train_all_exit"] = s1[-1]["exit"]
        out["stamps"] = {"path": rel(st), "sha256": sha256_file(st)}
    return out


def twin_training(out_root: str) -> list[dict]:
    """Brush trainings per twin version and floor from logs/twin*_queue.stamps."""
    logs = os.path.join(out_root, "logs")
    out = []
    for name in sorted(os.listdir(logs)) if os.path.isdir(logs) else []:
        m = re.fullmatch(r"(twin[A-Za-z0-9_]*?)_queue\.stamps", name)
        if not m:
            continue
        version = m.group(1)
        p = os.path.join(logs, name)
        with open(p, encoding="utf-8") as f:
            durs = stamp_durations(parse_stamps(f.read()))
        floors = {}
        for fc, floor in FLOOR_CODES.items():
            d = [x for x in durs if x["name"] == f"brush_{fc}"]
            if not d:
                continue
            run_dir = os.path.join(out_root, version, f"run_{fc}")
            steps = None
            if os.path.isdir(run_dir):
                nums = [int(mm.group(1)) for mm in (re.fullmatch(r"export_(\d+)\.ply", n) for n in os.listdir(run_dir))
                        if mm]
                steps = max(nums) if nums else None
            floors[floor] = {"seconds": d[-1]["seconds"], "exit": d[-1]["exit"], "ended": d[-1]["time"],
                             "steps": steps}
        if floors:
            out.append({"version": version, "stamps": {"path": rel(p), "sha256": sha256_file(p)}, "floors": floors,
                        "total_seconds": float(sum(v["seconds"] or 0 for v in floors.values()))})
    out.sort(key=lambda t: (min(v["ended"] for v in t["floors"].values()), t["version"]))
    return out


def robot_tours(out_root: str, index: dict) -> dict:
    """Simulated tour times and driven lengths per floor (label-free; both floors), three sources cross-checked."""
    tours_path = os.path.join(out_root, "real", "tours.json")
    stats_path = os.path.join(out_root, "analysis", "robot_stats.json")
    T = read_json(tours_path)
    S = read_json(stats_path)
    inputs = {"tours.json": check_input(tours_path, out_root, index),
              "robot_stats.json": check_input(stats_path, out_root, index)}
    floors, worst = {}, 0.0
    for floor, F in sorted(T["floors"].items()):
        fc = F["floor_code"]
        tours = []
        for tk in sorted(F["tours"], key=lambda k: int(F["tours"][k]["tour"])):
            t = F["tours"][tk]
            tot = t["totals"]
            cols = list(t["columns"].values())
            cap = [c for c in cols if c.get("status") == "captured"]
            s = S["tours"][f"{fc}_tour{int(t['tour'])}"]
            traj = resolve_path(t["trajectory"]["path"], out_root)
            tsha = sha256_file(traj)
            want = (S.get("inputs_sha256") or {}).get(os.path.basename(traj))
            if want and want != tsha:
                raise InputError(f"{rel(traj)}: sha256 differs from robot_stats.json's record")
            with np.load(traj, allow_pickle=False) as z:
                tt, xx, yy = (np.asarray(z[k], dtype=float) for k in ("t", "x", "y"))
            dur = float(tt[-1] - tt[0])
            path = float(np.hypot(np.diff(xx), np.diff(yy)).sum())
            gaps = [abs(float(tot["time_s"]) - float(s["duration_s"])), abs(dur - float(s["duration_s"])),
                    abs(float(tot["path_length_m"]) - float(s["path_m"])), abs(path - float(s["path_m"]))]
            worst = max(worst, *gaps)
            if max(gaps) > AGREE_TOL:
                raise InputError(f"{floor} tour {t['tour']}: tours.json, robot_stats.json and the trajectory disagree "
                                 f"by {max(gaps):.3g}")
            leg_t = [float(c["time_s"]) for c in cap]
            leg_p = [float(c["path_length_m"]) for c in cap]
            plan = [float(c["planned_length_m"]) for c in cap]
            n_cap = int(tot.get("robot_captured", len(cap)))
            tours.append({
                "tour": int(t["tour"]), "time_s": float(tot["time_s"]), "path_m": float(tot["path_length_m"]),
                "n_columns": tot.get("n_columns"), "n_goals_sent": tot.get("n_goals_sent"), "n_captured": n_cap,
                "status_counts": tot.get("status_counts"), "collisions": tot.get("collisions"),
                "s_per_captured": float(tot["time_s"]) / n_cap if n_cap else None,
                "mean_speed_m_s": float(tot["path_length_m"]) / float(tot["time_s"]) if tot["time_s"] else None,
                "leg_time_s": summarize(leg_t), "leg_path_m": summarize(leg_p),
                "driven_over_planned": float(sum(leg_p) / sum(plan)) if plan and sum(plan) > 0 else None,
                "share_time_turning_in_place": s.get("share_time_turning_in_place"),
                "max_abs_v": s.get("max_abs_v"), "max_abs_omega": s.get("max_abs_omega"),
                "min_clearance_m": s.get("min_clearance_m"),
                "violations": sum((s.get("violations") or {}).values()),
                "trajectory": {"path": rel(traj), "sha256": tsha, "steps": int(len(tt)), "duration_s": dur,
                               "path_m": path}})
        times = [x["time_s"] for x in tours]
        paths = [x["path_m"] for x in tours]
        ncap = [x["n_captured"] for x in tours]
        floors[floor] = {
            "floor_code": fc, "tours": tours, "time_s": summarize(times), "path_m": summarize(paths),
            "n_captured": ncap, "s_per_captured": summarize([x["s_per_captured"] for x in tours]),
            "mean_speed_m_s": summarize([x["mean_speed_m_s"] for x in tours]),
            "leg_time_s": summarize([float(c["time_s"]) for tk2 in F["tours"].values()
                                     for c in tk2["columns"].values() if c.get("status") == "captured"]),
            "share_time_turning_in_place": summarize([x["share_time_turning_in_place"] for x in tours]),
            "columns_per_hour": summarize([x["n_captured"] / (x["time_s"] / 3600.0) for x in tours
                                           if x["time_s"]]),
        }
    first = next(iter(next(iter(T["floors"].values()))["tours"].values()))
    return {"floors": floors, "robot_params": first.get("robot_params"), "largest_source_gap": worst,
            "inputs": inputs, "note": "simulated time of the unicycle robot (dt 0.05 s); capturing a view takes no "
                                      "time in the simulation"}


def step_logs(out_root: str = OUT, log=print) -> dict:
    """Everything recorded (see the module docstring); returns the part."""
    index = load_freeze_index(out_root)
    fr = feature_runs(out_root)
    part = {"step": "logs", "vlm": vlm_all(out_root, index), "feature_runs": fr,
            "sim_feature_check": sim_feature_check(fr, out_root, index),
            "simulator_generation": simulator_generation(out_root, index),
            "head_training": head_training(out_root, index), "twin_training": twin_training(out_root),
            "robot": robot_tours(out_root, index)}
    for s in part["vlm"]:
        log(f"[logs] VLM {s['source']}: {s['n_records_used']} {FLOOR_USED} records used "
            f"({s['n_records_not_used']} not used), {s['lines_after_registered']} lines after the registered prefix")
    log(f"[logs] {len(part['feature_runs'])} feature runs, {len(part['twin_training'])} twin versions, "
        f"{sum(len(f['tours']) for f in part['robot']['floors'].values())} robot tours")
    return part


# ------------------------------------------------------------------------------------------------ benchmarks
def compare_features(got: np.ndarray, ref: np.ndarray) -> dict:
    """Per-row relative L2 error ||got - ref|| / ||ref|| and the largest absolute difference."""
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape:
        raise InputError(f"feature shapes differ: {got.shape} vs {ref.shape}")
    num = np.linalg.norm(got - ref, axis=1)
    den = np.maximum(np.linalg.norm(ref, axis=1), 1e-30)
    r = num / den
    return {"n": int(len(r)), "max_rel_l2": float(r.max()) if len(r) else 0.0,
            "median_rel_l2": float(np.median(r)) if len(r) else 0.0,
            "max_abs": float(np.abs(got - ref).max()) if got.size else 0.0}


def vit_macs(model, height: int, width: int) -> dict:
    """Multiply-accumulates of one forward_features pass of a DINOv2-style ViT at height x width (see the module
    docstring for what is counted)."""
    from torch import nn
    conv = model.patch_embed.proj
    kh, kw = conv.kernel_size
    gh, gw = height // kh, width // kw
    n_patches = gh * gw
    n_tokens = n_patches + int(getattr(model, "num_tokens", 1)) + int(getattr(model, "num_register_tokens", 0))
    groups = int(getattr(conv, "groups", 1))
    patch = conv.out_channels * (conv.in_channels // groups) * kh * kw * n_patches
    linear = sum(m.in_features * m.out_features for m in model.blocks.modules() if isinstance(m, nn.Linear))
    n_attn = sum(1 for m in model.blocks.modules() if isinstance(getattr(m, "qkv", None), nn.Linear))
    attn = n_attn * 2 * n_tokens * n_tokens * int(model.embed_dim)
    return {"height": height, "width": width, "n_patches": n_patches, "n_tokens": n_tokens,
            "patch_embed": int(patch), "linear": int(linear * n_tokens), "attention": int(attn),
            "total": int(patch + linear * n_tokens + attn), "n_attention_blocks": n_attn}


def mlp_macs(model) -> int:
    from torch import nn
    return int(sum(m.in_features * m.out_features for m in model.modules() if isinstance(m, nn.Linear)))


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def bench_model(model, X, *, embed, device: str, batch_sizes=BATCH_SIZES, warmup: int = WARMUP,
                repeats: int = REPEATS, sync=None, memory=None, log=print) -> tuple[dict, dict]:
    """Model time per crop at each batch size: per batch, X[i:i+b] to the device (non_blocking), embed, copy back.
    X is an (N, 3, H, W) uint8 CPU tensor (pinned for CUDA). `memory` = (reset(), peak()) for the peak device memory.
    Returns ({batch size: summary}, {batch size: features of the last timed pass})."""
    n = int(X.shape[0])
    res, feats = {}, {}
    for bs in batch_sizes:
        calls: list[float] = []

        def one_pass(bs=bs, calls=calls):
            out = []
            for i in range(0, n, bs):
                t0 = time.perf_counter()
                f = embed(model, X[i:i + bs].to(device, non_blocking=True)).cpu().numpy()
                calls.append(time.perf_counter() - t0)
                out.append(f)
            return np.concatenate(out).astype(np.float32)

        if memory is not None:
            memory[0]()
        pass_s, f = time_calls(one_pass, warmup=warmup, repeats=repeats, sync=sync, before_timed=calls.clear)
        r = pass_summary(pass_s, n, calls, bs)
        r["batch_size"] = bs
        r["peak_memory_bytes"] = int(memory[1]()) if memory is not None else None
        res[str(bs)] = r
        feats[str(bs)] = f
        log(f"[dinov2] batch {bs}: {1000 * r['per_item_s']['median']:.3f} ms per crop "
            f"({r['items_per_s']:.1f} img/s)")
    return res, feats


def bench_preprocess(blobs: list[bytes], preprocess, *, warmup: int = WARMUP, repeats: int = REPEATS):
    """JPEG decode + resize per crop (bytes in memory). Returns (summary, arrays of the last timed pass)."""
    calls: list[float] = []

    def one_pass():
        out = []
        for b in blobs:
            t0 = time.perf_counter()
            a, _ = preprocess(b)
            calls.append(time.perf_counter() - t0)
            out.append(a)
        return out

    pass_s, arrs = time_calls(one_pass, warmup=warmup, repeats=repeats, before_timed=calls.clear)
    r = pass_summary(pass_s, len(blobs), calls, 1)
    r["bytes_per_crop"] = summarize([len(b) for b in blobs])
    return r, arrs


def bench_end_to_end(model, blobs: list[bytes], *, preprocess, embed, device: str, warmup: int = WARMUP,
                     repeats: int = REPEATS, sync=None):
    """Bytes -> preprocess -> device -> feature, one crop at a time. Returns (summary, features (N, D))."""
    import torch
    calls: list[float] = []

    def one_pass():
        out = []
        for b in blobs:
            t0 = time.perf_counter()
            a, _ = preprocess(b)
            f = embed(model, torch.from_numpy(a).unsqueeze(0).to(device)).cpu().numpy()
            calls.append(time.perf_counter() - t0)
            out.append(f[0])
        return np.stack(out).astype(np.float32)

    pass_s, feats = time_calls(one_pass, warmup=warmup, repeats=repeats, sync=sync, before_timed=calls.clear)
    return pass_summary(pass_s, len(blobs), calls, 1), feats


def bench_heads(models: list[tuple[str, object]], X: np.ndarray, *, predict_proba, ref_probs: dict | None = None,
                threads=(1,), batch_sizes=BATCH_SIZES, warmup: int = WARMUP, repeats: int = REPEATS,
                tol: float = HEAD_PROB_TOL, tie_margin: float = HEAD_TIE_MARGIN, log=print) -> dict:
    """Head time per crop for each model, torch thread count and batch size (CPU). ref_probs {name: (N, 3)}: the
    timed probabilities must equal them (see the module docstring), else RefusedError."""
    import torch
    n = int(X.shape[0])
    old = torch.get_num_threads()
    out = {}
    try:
        for name, model in models:
            rec = {}
            for th in threads:
                torch.set_num_threads(int(th))
                for bs in batch_sizes:
                    calls: list[float] = []

                    def one_pass(bs=bs, calls=calls, model=model):
                        parts = []
                        for i in range(0, n, bs):
                            t0 = time.perf_counter()
                            p = predict_proba(model, X[i:i + bs], batch=bs)
                            calls.append(time.perf_counter() - t0)
                            parts.append(p)
                        return np.concatenate(parts)

                    pass_s, probs = time_calls(one_pass, warmup=warmup, repeats=repeats, before_timed=calls.clear)
                    r = pass_summary(pass_s, n, calls, bs)
                    r.update(threads=int(th), batch_size=int(bs))
                    if ref_probs is not None:
                        ref = np.asarray(ref_probs[name], dtype=np.float64)
                        diff = float(np.abs(np.asarray(probs, dtype=np.float64) - ref).max())
                        srt = np.sort(ref, axis=1)
                        margin = srt[:, -1] - srt[:, -2]
                        flips = int(np.sum((np.argmax(probs, axis=1) != np.argmax(ref, axis=1))
                                           & (margin > tie_margin)))
                        r["check"] = {"max_abs_prob_diff": diff, "argmax_differs": flips,
                                      "ok": bool(diff <= tol and flips == 0)}
                        if not r["check"]["ok"]:
                            raise RefusedError(f"{name}: timed probabilities differ from the registered simulator "
                                               f"predictions (max |diff| {diff:.3g}, {flips} argmax changes)")
                    rec[f"threads{th}_bs{bs}"] = r
            out[name] = rec
            log(f"[heads] {name}: " + ", ".join(f"{k} {1e6 * v['per_item_s']['median']:.2f} us"
                                                for k, v in rec.items()))
    finally:
        torch.set_num_threads(old)
    return out


# ------------------------------------------------------------------------------------------------ steps
def _load_matrix_csvs(out_root: str, index: dict) -> tuple[dict, dict]:
    """({(train arm, seed, test arm): csv sha256} from the frozen preds_sim/matrix.json, its input record)."""
    p = os.path.join(out_root, "preds_sim", "matrix.json")
    chk = check_input(p, out_root, index)
    m = read_json(p)
    return {(c["train_arm"], int(c["seed"]), c["test_arm"]): c["csv_sha256"] for c in m["cells"]}, chk


def _ref_probs(csv_path: str, ids: list[str]) -> np.ndarray:
    rows = {r["crop_id"]: r for r in read_csv(csv_path)}
    out = []
    for sid in ids:
        if sid not in rows:
            raise InputError(f"{rel(csv_path)}: no row for {sid}")
        r = rows[sid]
        out.append([float(r["p_" + c]) for c in CLASSES])
    return np.asarray(out, dtype=np.float64)


def step_heads(out_root: str = OUT, *, threads=None, batch_sizes=BATCH_SIZES, warmup: int = WARMUP,
               repeats: int = REPEATS, log=print, th_module=None, fe_module=None) -> dict:
    """CPU head inference times of the 9 registered heads on the fixed batch (see the module docstring)."""
    import torch
    TH = th_module or importlib.import_module("train_head")
    FE = fe_module or importlib.import_module("features")
    index = load_freeze_index(out_root)
    batch = fixed_batch(out_root, index)
    default_threads = int(torch.get_num_threads())
    threads = tuple(dict.fromkeys(threads or (1, default_threads)))
    csv_sha, matrix_chk = _load_matrix_csvs(out_root, index)
    inputs = {"preds_sim/matrix.json": matrix_chk}
    for name in ("train_head.py", "features.py"):
        p = os.path.join(HERE, name)
        inputs[name] = check_input(p, out_root, index)
    models, refs, load_s, arch = [], {}, {}, None
    per_arm_X = {}
    for arm in ARMS:
        fp = os.path.join(out_root, "features", f"sim_{arm}.npz")
        inputs[f"features/sim_{arm}.npz"] = check_input(fp, out_root, index)
        X, _ = registered_rows(fp, batch["ids"], batch["arms"][arm]["sha256"], FE.load_set)
        per_arm_X[arm] = X
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}_seed{seed}"
            pt = os.path.join(out_root, "models", f"{name}.pt")
            inputs[f"models/{name}.pt"] = check_input(pt, out_root, index)
            t0 = time.perf_counter()
            model, blob = TH.load_head(pt)
            load_s[name] = time.perf_counter() - t0
            cp = os.path.join(out_root, "preds_sim", f"{name}__on_{arm}.csv")
            want = csv_sha.get((arm, seed, arm))
            got = sha256_file(cp)
            if want is None or got != want:
                raise InputError(f"{rel(cp)}: sha256 differs from preds_sim/matrix.json")
            inputs[f"preds_sim/{name}__on_{arm}.csv"] = {"path": rel(cp), "sha256": got,
                                                         "freeze": "match (via preds_sim/matrix.json)"}
            refs[name] = _ref_probs(cp, batch["ids"])
            arch = arch or {"params": n_params(model), "macs_per_crop": mlp_macs(model),
                            "arch": dict(blob.get("arch", {}))}
            results.update(bench_heads([(name, model)], per_arm_X[arm], predict_proba=TH.predict_proba,
                                       ref_probs={name: refs[name]}, threads=threads, batch_sizes=batch_sizes,
                                       warmup=warmup, repeats=repeats, log=log))
            models.append(name)
    summary = {}
    for th in threads:
        for bs in batch_sizes:
            key = f"threads{th}_bs{bs}"
            summary[key] = {"threads": th, "batch_size": bs,
                            "per_crop_s_over_models": summarize([results[m][key]["per_item_s"]["median"]
                                                                  for m in models]),
                            "call_s_median_over_models": summarize([results[m][key]["call_s"]["median"]
                                                                     for m in models])}
    return {"step": "heads", "device": "cpu", "default_threads": default_threads, "threads": list(threads),
            "batch_sizes": list(batch_sizes), "warmup": warmup, "repeats": repeats, "batch": batch_record(batch),
            "models": models, "head": arch, "load_s": load_s, "load_s_summary": summarize(list(load_s.values())),
            "results": results, "summary": summary, "inputs": {**batch["inputs"], **inputs},
            "torch": torch.__version__,
            "check_rule": f"max |p - registered| <= {HEAD_PROB_TOL:g}; same argmax unless the registered top-2 "
                          f"margin is below {HEAD_TIE_MARGIN:g}"}


def step_dinov2(out_root: str = OUT, *, device: str = "cuda", gpu_allow=(), nvidia_smi: str = "nvidia-smi",
                batch_sizes=BATCH_SIZES, warmup: int = WARMUP, repeats: int = REPEATS, arms=ARMS,
                gpu_arm: str = GPU_ARM, tol: float = FEATURE_TOL_REL_L2, log=print, gpu_checker=None,
                gpu_query=None, fe_module=None, settle_s: float = GPU_SETTLE_S) -> dict:
    """GPU benchmark of the frozen DINOv2 extractor on the fixed batch (see the module docstring)."""
    is_cuda = str(device).startswith("cuda")
    bad_allow = ollama_allowed(gpu_allow)
    if bad_allow:
        raise RefusedError(f"--gpu-allow names an Ollama process ({', '.join(bad_allow)}); the VLM must not share the "
                           f"GPU with this benchmark: {OLLAMA_STOP_HINT}")
    checker = gpu_checker or (lambda own=(): gpu_idle_check(gpu_allow, nvidia_smi, own_pids=own))
    query = gpu_query or (lambda: nvidia_query(nvidia_smi))
    gpu_rule = {"process_check": "vlm_baseline.gpu_check; an Ollama process (ollama*, llama-server*) always blocks "
                                 "and may not be named with --gpu-allow",
                "utilisation": f"nvidia-smi utilization.gpu of GPU 0 at most {GPU_UTIL_MAX_PCT:g} % before the "
                               f"benchmark (else refused) and after it (else a note)",
                "utilisation_max_pct": GPU_UTIL_MAX_PCT, "settle_before_after_checks_s": settle_s if is_cuda else None,
                "allowed": sorted({str(a).lower() for a in gpu_allow}),
                "utilisation_before_pct": None, "utilisation_after_pct": None, "after_ok": None}
    notes = []
    if is_cuda:
        before = checker()
        if not before.get("ok"):
            names = [str(n) for n in before.get("blocking", [])]
            hint = f" (an Ollama process: {OLLAMA_STOP_HINT})" if any(is_ollama_name(n) for n in names) else ""
            raise RefusedError("GPU not idle: " + (before.get("error") or ", ".join(names)) + hint)
        state_before = query()
        util, util_ok = utilisation_ok(state_before)
        gpu_rule["utilisation_before_pct"] = util
        if not util_ok:
            raise RefusedError(f"GPU utilisation before the benchmark is "
                               f"{'unknown' if util is None else f'{util:g} %'} (rule: at most "
                               f"{GPU_UTIL_MAX_PCT:g} %); wait until the GPU is idle")
    else:
        before, state_before = {"skipped": f"device {device}"}, None
    import torch                                        # only after the GPU check
    FE = fe_module or importlib.import_module("features")
    index = load_freeze_index(out_root)
    batch = fixed_batch(out_root, index)
    inputs = dict(batch["inputs"])
    fe_path = getattr(FE, "__file__", None)
    if fe_path and os.path.isfile(fe_path):
        inputs["features.py"] = check_input(fe_path, out_root, index)
    in_hw = (int(getattr(FE, "INPUT_H", INPUT_HW[0])), int(getattr(FE, "INPUT_W", INPUT_HW[1])))
    refs, metas = {}, {}
    for arm in arms:
        fp = os.path.join(out_root, "features", f"sim_{arm}.npz")
        inputs[f"features/sim_{arm}.npz"] = check_input(fp, out_root, index)
        refs[arm], metas[arm] = registered_rows(fp, batch["ids"], batch["arms"][arm]["sha256"], FE.load_set)
    extractor = {"registered": (metas[gpu_arm] or {}).get("sha256"), "current": None, "same": None}
    if hasattr(FE, "code_hashes"):
        cur = FE.code_hashes()
        reg = extractor["registered"] or {}
        keys = sorted(k for k in reg if k == "checkpoint" or k == "script" or k.startswith("hub:"))
        extractor["current"] = {k: cur.get(k) for k in keys}
        extractor["same"] = bool(keys) and all(cur.get(k) == reg.get(k) for k in keys)
        if not extractor["same"]:
            bad = [k for k in keys if cur.get(k) != reg.get(k)]
            raise InputError(f"the extractor differs from the registered one in {bad}")
    blobs = {arm: read_batch_bytes(batch, arm) for arm in arms}
    sync = None
    rec = {"device": device, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
    if is_cuda:
        if not torch.cuda.is_available():
            raise RefusedError("CUDA is not available (is CUDA_VISIBLE_DEVICES hiding the GPU?)")
        t0 = time.perf_counter()
        torch.cuda.init()
        torch.zeros(1, device=device)
        torch.cuda.synchronize()
        rec["cuda_init_s"] = time.perf_counter() - t0
        sync = torch.cuda.synchronize
        dev_index = torch.device(device).index
        props = torch.cuda.get_device_properties(dev_index if dev_index is not None else torch.cuda.current_device())
        rec["device_properties"] = {"name": props.name, "total_memory_bytes": int(props.total_memory),
                                    "multi_processor_count": int(props.multi_processor_count),
                                    "capability": f"{props.major}.{props.minor}"}
    t0 = time.perf_counter()
    model = FE.load_model(device)
    if sync:
        sync()
    rec["model_load_s"] = time.perf_counter() - t0
    rec["flags"] = {"matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                    "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                    "float32_matmul_precision": torch.get_float32_matmul_precision(),
                    "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                    "sdp": {k: bool(getattr(torch.backends.cuda, k)()) for k in
                            ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled",
                             "cudnn_sdp_enabled") if hasattr(torch.backends.cuda, k)}}
    rec["params"] = n_params(model)
    rec["param_bytes"] = int(sum(p.numel() * p.element_size() for p in model.parameters()))
    try:
        rec["macs"] = vit_macs(model, *in_hw)
    except Exception as e:                       # noqa: BLE001 (a count, not a timing)
        rec["macs"] = {"error": repr(e)}

    def embed(m, x):
        return FE.embed(m, x, "fp32")

    memory = None
    if is_cuda:
        memory = (torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_allocated)
    checks = {}
    # b. JPEG decode + resize, every arm
    pre, arrays = {}, {}
    for arm in arms:
        pre[arm], arrays[arm] = bench_preprocess(blobs[arm], FE.preprocess, warmup=warmup, repeats=repeats)
        log(f"[dinov2] preprocess {arm}: {1000 * pre[arm]['per_item_s']['median']:.3f} ms per crop")
    # c. model time, batch sizes, on the GPU arm
    X = torch.from_numpy(np.stack(arrays[gpu_arm]))
    if is_cuda:
        X = X.pin_memory()
    model_t, model_f = bench_model(model, X, embed=embed, device=device, batch_sizes=batch_sizes, warmup=warmup,
                                   repeats=repeats, sync=sync, memory=memory, log=log)
    for bs, f in model_f.items():
        checks[f"model_bs{bs}_{gpu_arm}"] = compare_features(f, refs[gpu_arm])
    # d. end to end, batch 1, every arm
    e2e = {}
    for arm in arms:
        e2e[arm], f = bench_end_to_end(model, blobs[arm], preprocess=FE.preprocess, embed=embed, device=device,
                                       warmup=warmup, repeats=repeats, sync=sync)
        checks[f"end_to_end_{arm}"] = compare_features(f, refs[arm])
        log(f"[dinov2] end to end {arm}: {1000 * e2e[arm]['per_item_s']['median']:.3f} ms per crop")
    bad = {k: v for k, v in checks.items() if v["max_rel_l2"] > tol}
    if bad:
        raise RefusedError(f"timed features differ from the registered ones: {sorted(bad)} "
                           f"(max rel L2 {max(v['max_rel_l2'] for v in bad.values()):.3g} > {tol})")
    if is_cuda:
        time.sleep(max(0.0, float(settle_s)))   # nvidia-smi's utilisation sample must no longer cover the benchmark
        after = checker((os.getpid(),))
        state_after = query()
        ua, gpu_rule["after_ok"] = utilisation_ok(state_after)
        gpu_rule["utilisation_after_pct"] = ua
        if not gpu_rule["after_ok"]:
            notes.append(f"GPU utilisation after the benchmark was {'unknown' if ua is None else f'{ua:g} %'} "
                         f"(rule: at most {GPU_UTIL_MAX_PCT:g} %); another GPU job may have overlapped it")
    else:
        after, state_after = {"skipped": f"device {device}"}, None
    try:
        import PIL
        pil = PIL.__version__
    except Exception:                            # noqa: BLE001
        pil = None
    return {"step": "dinov2", "precision": "fp32", "batch_sizes": list(batch_sizes), "warmup": warmup,
            "repeats": repeats, "gpu_arm": gpu_arm, "arms": list(arms), "input_hw": list(in_hw),
            "batch": batch_record(batch), "model": rec, "preprocess": pre, "model_time": model_t,
            "end_to_end_bs1": e2e, "reproduction": {"rule": f"relative L2 <= {tol}", "checks": checks},
            "extractor": extractor, "gpu_rule": gpu_rule, "gpu_check_before": before, "gpu_check_after": after,
            "gpu_state_before": state_before, "gpu_state_after": state_after, "notes": notes, "pillow": pil,
            "inputs": inputs}


# ------------------------------------------------------------------------------------------------ report
def _get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def stamps_path(out_root: str) -> str:
    return os.path.join(out_root, "logs", f"{STUDY}.stamps")


_EXIT_STAMP = re.compile(r"^(\S+) exit=(-?\d+)(?:\s|$)")


def read_run_state(out_root: str) -> dict:
    """The last run-all of logs/latency.stamps: run_id = the text after the LAST 'begin ' line (None without one);
    after that line: exits {step: N of its '<step> exit=N <time>' stamp}, stopped (a 'STOP ' line), ended (an
    'end ' line)."""
    p = stamps_path(out_root)
    state = {"path": rel(p), "run_id": None, "exits": {}, "stopped": False, "ended": False}
    if not os.path.isfile(p):
        return state
    with open(p, encoding="utf-8") as f:
        lines = f.read().splitlines()
    begins = [i for i, ln in enumerate(lines) if ln.startswith("begin ")]
    if not begins:
        return state
    state["run_id"] = lines[begins[-1]][len("begin "):].strip()
    for ln in lines[begins[-1] + 1:]:
        m = _EXIT_STAMP.match(ln)
        if m:
            state["exits"][m.group(1)] = int(m.group(2))
        elif ln.startswith("STOP "):
            state["stopped"] = True
        elif ln.startswith("end "):
            state["ended"] = True
    return state


def run_guard(state: dict, step: str, run_id) -> str | None:
    """Why `step` may not run under `run_id` (None when it may): a step runs only inside the open run-all, i.e. its
    run id is the one on the last begin line, and after that line there is no STOP or end line and no exit stamp of
    this step."""
    if state.get("run_id") is None:
        return f"{state.get('path')} has no begin line"
    if str(run_id) != state["run_id"]:
        return f"--run-id '{run_id}' is not the id on the last begin line of {state['path']} ('{state['run_id']}')"
    if state.get("stopped") or state.get("ended"):
        return f"the run '{state['run_id']}' has {'stopped' if state.get('stopped') else 'ended'}"
    if step in (state.get("exits") or {}):
        return f"the step {step} already has an exit stamp in the run '{state['run_id']}'"
    return None


def load_parts(out_root: str, script_sha: str, state: dict | None = None) -> tuple[dict, dict]:
    """({step: part or None}, {step: status}). A part is used only when this script version wrote it, its run_id is
    the id on the last begin line of logs/latency.stamps, and that run stamped 'exit=0' for its step."""
    state = read_run_state(out_root) if state is None else state
    parts, status = {}, {}
    for step in PART_STEPS:
        p = os.path.join(out_root, PART_DIRNAME, f"{step}.json")
        if not os.path.isfile(p):
            parts[step], status[step] = None, "not run"
            continue
        j = read_json(p)
        if j.get("script_sha256") != script_sha:
            parts[step], status[step] = None, f"not run (the part was written by another script version, " \
                                              f"{str(j.get('script_sha256'))[:12]})"
            continue
        if state.get("run_id") is None or j.get("run_id") != state["run_id"]:
            parts[step], status[step] = None, "not run (part from another run)"
            continue
        if (state.get("exits") or {}).get(step) != 0:
            parts[step], status[step] = None, "not run (the run's stamps record no exit=0 for this step)"
            continue
        parts[step], status[step] = j, "ok"
        j["_part"] = {"path": rel(p), "sha256": sha256_file(p)}
    return parts, status


def build_result(parts: dict, status: dict, *, script_sha: str, host: dict, gpu_now: dict | None,
                 run: dict | None = None) -> dict:
    """The merged study record (latency.json)."""
    L, H, D = parts.get("logs"), parts.get("heads"), parts.get("dinov2")
    per_crop, notes, checks = {}, [], []
    if D:
        per_crop["preprocess_cpu_s"] = {a: D["preprocess"][a]["per_item_s"]["median"] for a in D["preprocess"]}
        per_crop["preprocess_bytes_mean"] = {a: D["preprocess"][a]["bytes_per_crop"]["mean"] for a in D["preprocess"]}
        per_crop["dinov2_gpu_s"] = {bs: v["per_item_s"]["median"] for bs, v in D["model_time"].items()}
        per_crop["dinov2_gpu_batch_latency_s"] = {bs: v["call_s"]["median"] for bs, v in D["model_time"].items()}
        per_crop["dinov2_gpu_img_per_s"] = {bs: v["items_per_s"] for bs, v in D["model_time"].items()}
        per_crop["dinov2_gpu_peak_memory_bytes"] = {bs: v["peak_memory_bytes"] for bs, v in D["model_time"].items()}
        per_crop["end_to_end_bs1_s"] = {a: v["per_item_s"]["median"] for a, v in D["end_to_end_bs1"].items()}
        per_crop["end_to_end_bs1_p90_call_s"] = {a: v["call_s"]["p90"] for a, v in D["end_to_end_bs1"].items()}
        checks.append({"what": "timed DINOv2 features equal the registered features",
                       "max_rel_l2": max(v["max_rel_l2"] for v in D["reproduction"]["checks"].values()),
                       "rule": D["reproduction"]["rule"], "ok": True})
        gr = D.get("gpu_rule") or {}
        if gr.get("utilisation_before_pct") is not None:
            checks.append({"what": "GPU idle around the benchmark (no blocking compute process; an Ollama process "
                                   "always blocks)",
                           "utilisation_before_pct": gr.get("utilisation_before_pct"),
                           "utilisation_after_pct": gr.get("utilisation_after_pct"),
                           "rule": f"utilisation of GPU 0 at most {GPU_UTIL_MAX_PCT:g} % before (else refused) "
                                   f"and after (else a note)",
                           "ok": bool(gr.get("after_ok")) and bool(_get(D, "gpu_check_after", "ok", default=False))})
        if not _get(D, "gpu_check_after", "ok", default=True):
            notes.append("A GPU process that blocks appeared during the benchmark: "
                         + ", ".join(_get(D, "gpu_check_after", "blocking", default=[])))
        notes.extend(str(n) for n in D.get("notes") or [])
    if H:
        per_crop["head_cpu_s"] = {k: v["per_crop_s_over_models"]["median"] for k, v in H["summary"].items()}
        checks.append({"what": "timed head probabilities equal the registered simulator predictions",
                       "max_abs_prob_diff": max(r["check"]["max_abs_prob_diff"] for m in H["results"].values()
                                                for r in m.values()), "rule": H["check_rule"], "ok": True})
    vlm = {}
    if L:
        for s in L["vlm"]:
            vlm[s["source"]] = {"n_used": s["n_records_used"], "n_cold": s["n_cold"],
                                "warm_wall_median_s": _get(s, "warm", "wall_s", "median"),
                                "warm_wall_p90_s": _get(s, "warm", "wall_s", "p90"),
                                "warm_server_median_s": _get(s, "warm", "server_s", "median"),
                                "cold_wall_max_s": _get(s, "cold", "wall_s", "max"),
                                "cold_load_max_s": _get(s, "cold", "load_s", "max"),
                                "prompt_eval_count": s["prompt_eval_count"]}
        per_crop["vlm"] = vlm
        checks.append({"what": f"VLM records used ({FLOOR_USED} crops only) carry their run log's model digest, "
                               f"prompt and config, and every record of a run lies within that run's time window",
                       "other_config": int(sum(s["n_records_other_config"] for s in L["vlm"])),
                       "outside_run_window": int(sum(s["n_run_records_outside_run_window"] for s in L["vlm"])),
                       "rule": "both 0, else the logs step stops", "ok": True})
        checks.append({"what": "the simulator feature runs of the offline cost are exactly the three registered sets, "
                               "each sidecar naming its frozen feature file",
                       "sets": ", ".join(sorted(L.get("sim_feature_check") or {})), "ok": True})
    # the headline comparison: DINOv2 end to end (slowest arm) + one head (1 thread, batch 1) vs the VLM (warm)
    pipe = None
    if D and H:
        e2e_max = max(per_crop["end_to_end_bs1_s"].values())
        head1 = per_crop["head_cpu_s"].get("threads1_bs1")
        if head1 is not None:
            pipe = e2e_max + head1
            per_crop["dinov2_head_bs1_s"] = pipe
            per_crop["dinov2_9heads_bs1_s"] = e2e_max + 9 * head1
    vlm_real = _get(vlm, "real", "warm_wall_median_s")
    if pipe and vlm_real:
        per_crop["vlm_over_dinov2_head"] = vlm_real / pipe
    budget = {}
    if L:
        for floor, F in L["robot"]["floors"].items():
            rows = []
            for t in F["tours"]:
                row = {"tour": t["tour"], "drive_s": t["time_s"], "n_captured": t["n_captured"]}
                if pipe:
                    row["dinov2_head_s"] = t["n_captured"] * pipe
                    row["dinov2_head_share"] = row["dinov2_head_s"] / t["time_s"]
                if vlm_real:
                    row["vlm_s"] = t["n_captured"] * vlm_real
                    row["vlm_share"] = row["vlm_s"] / t["time_s"]
                rows.append(row)
            budget[floor] = rows
    offline = {}
    if L:
        sg = L["simulator_generation"]
        sim_feats = [r for r in L["feature_runs"] if r["set"] in SIM_SETS]      # exactly these (sim_feature_check)
        if sorted(r["set"] for r in sim_feats) != sorted(SIM_SETS) or sorted(L.get("sim_feature_check") or {}) \
                != sorted(SIM_SETS):
            raise InputError(f"the logs part does not hold exactly one checked feature run of each of {SIM_SETS}")
        offline = {"simulator_generation_s": sg["wall_s"], "simulator_workers": sg["workers"],
                   "sim_feature_sets": list(SIM_SETS),
                   "sim_feature_extraction_s": float(sum(r["infer_s"] or 0 for r in sim_feats)),
                   "sim_feature_images": int(sum(r["n"] or 0 for r in sim_feats)),
                   "sim_feature_images_computed": int(sum(r["n_computed"] or 0 for r in sim_feats)),
                   "head_training_s": L["head_training"]["total_train_seconds"],
                   "head_train_all_wall_s": L["head_training"]["train_all_wall_s"],
                   "twin_training_s": {t["version"]: t["total_seconds"] for t in L["twin_training"]}}
        offline["bim_side_total_s"] = (offline["simulator_generation_s"] + offline["sim_feature_extraction_s"]
                                       + (offline["head_train_all_wall_s"] or offline["head_training_s"]))
    hw = {"cpu": host.get("cpu"), "ram_bytes": host.get("ram_bytes"), "os": host.get("os"),
          "python": host.get("python"), "numpy": host.get("numpy")}
    gpus = (_get(D, "gpu_state_before", "gpus") or (gpu_now or {}).get("gpus") or [])
    hw["gpu"] = {"nvidia_smi": gpus[0] if gpus else None, "torch_device": _get(D, "model", "device_properties"),
                 "cuda_runtime": _get(D, "model", "cuda_runtime"), "cudnn": _get(D, "model", "cudnn"),
                 "torch": _get(D, "model", "torch") or _get(H, "torch"), "pillow": _get(D, "pillow")}
    for step, part in (("heads", H), ("dinov2", D), ("logs", L)):
        if part and _get(part, "host", "cpu", "name") not in (None, _get(host, "cpu", "name")):
            notes.append(f"the {step} part was written on another CPU ({_get(part, 'host', 'cpu', 'name')})")
    return {
        "study": "E6 compute and latency", "protocol": "work/out/cmp728/protocol.md Section 27, D59 (and D61)",
        "descriptive": True, "tests": "nothing (D59)", "written": now_iso(),
        "script": {"path": rel(SCRIPT), "sha256": script_sha},
        "run": {"run_id": (run or {}).get("run_id"), "stamps": (run or {}).get("path"),
                "rule": "a part is used only when its run_id is the id on the last begin line of the stamps and "
                        "that run stamped exit=0 for its step"},
        "status": status, "hardware": hw,
        "fixed_batch": (D or H or {}).get("batch"),
        "timing_protocol": {"warmup_passes": WARMUP, "timed_passes": REPEATS, "clock": "time.perf_counter",
                            "reported": "median over the timed passes of pass time / batch size n",
                            "gc": "off during timed passes", "cuda_sync": "before and inside each timed pass"},
        "per_crop": per_crop,
        "compute": {"dinov2": {k: _get(D, "model", k) for k in ("params", "param_bytes", "macs", "model_load_s",
                                                                 "cuda_init_s", "flags")} if D else None,
                    "head": ({**(H.get("head") or {}), "load_s_median": _get(H, "load_s_summary", "median")}
                             if H else None)},
        "vlm": L["vlm"] if L else None,
        "recorded": {"feature_runs": L["feature_runs"], "simulator_generation": L["simulator_generation"],
                     "head_training": L["head_training"], "twin_training": L["twin_training"]} if L else None,
        "robot": L["robot"] if L else None, "perception_budget": budget, "offline": offline,
        "checks": checks, "notes": notes,
        "parts": {k: (v or {}).get("_part") for k, v in parts.items()},
    }


def _ms(s, nd=2):
    return "n/a" if s is None else f"{1000 * s:.{nd}f} ms"


def _us(s, nd=1):
    return "n/a" if s is None else f"{1e6 * s:.{nd}f} µs"


def _sec(s, nd=1):
    return "n/a" if s is None else f"{s:.{nd}f} s"


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _pct(x, nd=1):
    return "n/a" if x is None else f"{100 * x:.{nd}f} %"


def _mmss(s):
    if s is None:
        return "n/a"
    m, r = divmod(int(round(s)), 60)
    return f"{m} min {r:02d} s"


def twin_label(name: str) -> str:
    """'twin' -> 'twin v1', 'twin_v1f_s2' -> 'twin v1f_s2' (the protocol's names)."""
    return "twin v1" if name == "twin" else "twin " + name[len("twin_"):] if name.startswith("twin_") else name


def render_md(R: dict) -> str:
    """The readable report (latency.md)."""
    P = R.get("per_crop") or {}
    st = R.get("status") or {}
    L = []
    L.append("# E6: compute and latency")
    L.append("")
    L.append(f"Protocol D59 (Section 27). Descriptive: this study tests nothing. Written {R['written']} by "
             f"{R['script']['path']} (sha256 {R['script']['sha256'][:16]}...).")
    L.append("")
    L.append("Steps: " + ", ".join(f"{k} {v}" for k, v in st.items()) + ".")
    run = R.get("run") or {}
    if run.get("run_id"):
        L.append(f"Run '{run['run_id']}' (the last begin line of {run.get('stamps')}); a part from another run, or "
                 f"whose step did not exit with 0 in this run, is not used.")
    hw = R.get("hardware") or {}
    g = _get(hw, "gpu", "nvidia_smi") or {}
    L += ["", "## Hardware and software", "", "| item | value |", "|---|---|"]
    sms = _get(hw, "gpu", "torch_device", "multi_processor_count")
    if g:
        L.append(f"| GPU | {g.get('name')}, {g.get('memory.total')} MiB, driver {g.get('driver_version')}, compute "
                 f"capability {g.get('compute_cap')}{f', {sms} SMs' if sms else ''}, power limit "
                 f"{g.get('power.limit')} W |")
    else:
        L.append("| GPU | not queried |")
    cpu = hw.get("cpu") or {}
    ram = hw.get("ram_bytes")
    L.append(f"| CPU | {cpu.get('name')}, {cpu.get('physical_cores') or 'n/a'} cores / {cpu.get('logical_cpus')} "
             f"logical, RAM {ram / 2 ** 30:.0f} GiB |" if ram else f"| CPU | {cpu.get('name')} |")
    L.append(f"| OS | {hw.get('os')} |")
    gg = hw.get("gpu") or {}
    cudnn = gg.get("cudnn")
    if isinstance(cudnn, int):                         # cuDNN >= 9: M*10000 + m*100 + p; before: M*1000 + m*100 + p
        cudnn_s = (f"{cudnn // 10000}.{(cudnn % 10000) // 100}.{cudnn % 100}" if cudnn >= 10000
                   else f"{cudnn // 1000}.{(cudnn % 1000) // 100}.{cudnn % 100}")
    else:
        cudnn_s = "n/a"
    L.append(f"| software | Python {hw.get('python')}, numpy {hw.get('numpy')}, torch {gg.get('torch') or 'n/a'}, "
             f"CUDA runtime {gg.get('cuda_runtime') or 'n/a'}, cuDNN {cudnn_s}, Pillow {gg.get('pillow') or 'n/a'} |")
    fb = R.get("fixed_batch") or {}
    L += ["", "## Per-crop inference cost", ""]
    if fb:
        cc = fb.get("class_counts") or {}
        L.append(f"Fixed batch: {fb.get('n')} simulator validation crops (seed {fb.get('seed')}; "
                 + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in cc.items())
                 + f"; ids sha256 {str(fb.get('ids_sha256'))[:12]}...). No real crop is read. One untimed warm-up "
                   f"pass, then {REPEATS} timed passes; the value is the median over the passes of pass time / "
                   f"{fb.get('n')}.")
        L.append("")
    L += ["| stage | device | batch | time per crop | notes |", "|---|---|---|---|---|"]
    pre = P.get("preprocess_cpu_s")
    if pre:
        by = P.get("preprocess_bytes_mean") or {}
        L.append("| JPEG decode + resize to 392x518 (features.preprocess) | CPU, 1 thread | 1 | "
                 + " / ".join(f"{_ms(pre[a])}" for a in pre) + " | " + " / ".join(pre) + " arm; mean JPEG "
                 + " / ".join(f"{by[a] / 1024:.0f} KiB" for a in by) + " |")
    gpu_t = P.get("dinov2_gpu_s") or {}
    for bs, v in gpu_t.items():
        mem = (P.get("dinov2_gpu_peak_memory_bytes") or {}).get(bs)
        L.append(f"| DINOv2 ViT-S/14 fp32: copy in, forward, copy out | GPU | {bs} | {_ms(v, 3)} | "
                 f"{_f((P.get('dinov2_gpu_img_per_s') or {}).get(bs), 0)} img/s; batch latency "
                 f"{_ms((P.get('dinov2_gpu_batch_latency_s') or {}).get(bs))}; peak memory "
                 f"{'n/a' if mem is None else f'{mem / 2 ** 20:.0f} MiB'} |")
    e2e = P.get("end_to_end_bs1_s")
    if e2e:
        L.append("| DINOv2 end to end (bytes to feature) | CPU + GPU | 1 | " + " / ".join(_ms(e2e[a]) for a in e2e)
                 + " | " + " / ".join(e2e) + " arm; 90th percentile of single calls "
                 + " / ".join(_ms(v) for v in (P.get("end_to_end_bs1_p90_call_s") or {}).values()) + " |")
    for k, v in (P.get("head_cpu_s") or {}).items():
        m = re.fullmatch(r"threads(\d+)_bs(\d+)", k)
        th, bs = (m.group(1), m.group(2)) if m else ("?", "?")
        L.append(f"| MLP head (train_head.predict_proba) | CPU, {th} thread{'s' if th != '1' else ''} | {bs} | "
                 f"{_us(v)} | median over the 9 registered heads |")
    vr = _get(P, "vlm", "real")
    if vr:
        L.append(f"| VLM qwen2.5vl:7b (Ollama, recorded) | GPU | 1 | {_ms(vr['warm_wall_median_s'], 0)} | warm calls "
                 f"on {FLOOR_USED} crops (n {vr['n_used'] - vr['n_cold']}), 90th percentile "
                 f"{_ms(vr['warm_wall_p90_s'], 0)}; Ollama's own time {_ms(vr['warm_server_median_s'], 0)} |")
    for name, v in (P.get("vlm") or {}).items():
        if name == "real":
            continue
        L.append(f"| VLM on {twin_label(name)} renders (recorded) | GPU | 1 | {_ms(v['warm_wall_median_s'], 0)} | "
                 f"warm calls on {FLOOR_USED} rows (n {v['n_used'] - v['n_cold']}) |")
    L.append("")
    if P.get("dinov2_head_bs1_s") is not None:
        L.append(f"DINOv2 end to end (slowest arm) plus one head at batch 1: {_ms(P['dinov2_head_bs1_s'])} per crop "
                 f"(all 9 heads: {_ms(P.get('dinov2_9heads_bs1_s'))}).")
    if P.get("vlm_over_dinov2_head") is not None:
        L.append(f"The VLM's warm time per crop is {P['vlm_over_dinov2_head']:.0f} times that. The VLM figure comes "
                 f"from the run logs of 2026-11-28 (HTTP round trip to the local Ollama server), the others from "
                 f"this benchmark.")
    if vr and vr.get("n_cold"):
        L.append(f"Cold start: the first call of an Ollama session loads the model ({_sec(vr['cold_load_max_s'])} "
                 f"load, {_sec(vr['cold_wall_max_s'])} for that call).")
    comp = R.get("compute") or {}
    d = comp.get("dinov2") or {}
    h = comp.get("head") or {}
    macs = d.get("macs") or {}
    if d:
        L.append("")
        L.append(f"Compute: DINOv2 ViT-S/14 has {d.get('params', 0) / 1e6:.1f} M parameters "
                 f"({(d.get('param_bytes') or 0) / 2 ** 20:.0f} MiB fp32) and "
                 + (f"{macs['total'] / 1e9:.1f} GMAC per crop at {macs['height']}x{macs['width']} "
                    f"({macs['n_tokens']} tokens; attention {100 * macs['attention'] / macs['total']:.0f} %)"
                    if macs.get("total") else "an uncounted number of MACs")
                 + f"; CUDA start-up {_sec(d.get('cuda_init_s'), 2)}, model load {_sec(d.get('model_load_s'), 2)}.")
    if h:
        L.append(f"The head has {h.get('params')} parameters and {h.get('macs_per_crop')} MAC per crop; loading one "
                 f"head takes {_ms(h.get('load_s_median'))}.")
    rec = R.get("recorded") or {}
    if rec:
        L += ["", "## Recorded runs (from the logs; nothing re-run)", "",
              "### DINOv2 feature extraction (features.py; its CLI defaults are batch 64 and 8 loader workers; the "
              "sidecars do not record them)", "",
              "| set | images computed | inference | overall img/s | steady img/s | first batch |", "|---|---|---|---|---|---|"]
        for r in rec["feature_runs"]:
            L.append(f"| {r['set']} | {r['n_computed']} | {_sec(r['infer_s'])} | {_f(r['img_per_s'], 1)} | "
                     f"{_f(r['steady_img_per_s'], 1)} | {_sec(r['first_batch_s'])} |")
        sg = rec["simulator_generation"]
        L += ["", "### Simulator generation", "",
              f"{sg['samples']:,} poses x {len(sg['arms'])} arms = {sg['renders']:,} crops in {_sec(sg['wall_s'])} "
              f"({_mmss(sg['wall_s'])}) on {sg['workers']} CPU worker processes: {_f(sg['rate_overall'], 2)} poses/s "
              f"overall, {_f(sg['renders_per_s'], 1)} crops/s. Worker time per pose (time.perf_counter in each "
              f"worker; sim_dataset's log calls it cpu s per sample): "
              + ", ".join(f"{k} {_f(v, 3)} s" for k, v in sg["worker_s_per_sample"].items())
              + f" ({_f(sg['worker_s_per_sample_total'], 3)} s in all, {_f(sg['worker_s_total'] / 3600, 2)} "
                f"worker-hours; workers busy {_pct(sg.get('workers_busy_share'))} of the time). Log line agrees: "
                f"{sg['log_agrees']}."]
        ht = rec["head_training"]
        L += ["", "### Training", "",
              f"MLP heads (CPU, 1 thread, {ht['items'][0]['epochs']} epochs on {ht['items'][0]['n_train']:,} "
              f"features): {_sec(ht['train_seconds']['median'], 2)} per head (median; range "
              f"{_sec(ht['train_seconds']['min'], 2)}-{_sec(ht['train_seconds']['max'], 2)}), "
              f"{_sec(ht['total_train_seconds'])} for the 9 registered heads; train-all wall time "
              f"{_sec(ht['train_all_wall_s'], 0)} (logs/train.stamps)."]
        if rec["twin_training"]:
            L += ["", "| twin (Brush 3D Gaussian splatting) | Kat_1 | Kat_2 | steps |", "|---|---|---|---|"]
            for t in rec["twin_training"]:
                f1, f2 = t["floors"].get("Kat_1", {}), t["floors"].get("Kat_2", {})
                L.append(f"| {twin_label(t['version'])} | {_mmss(f1.get('seconds'))} | {_mmss(f2.get('seconds'))} | "
                         f"{f1.get('steps') or f2.get('steps') or 'n/a'} |")
            L += ["", "Brush training alone: the time from the stamp before each Brush stamp of a twin queue to it "
                      "(prep, rendering and feature extraction excluded). The twins train no head."]
    rb = R.get("robot")
    if rb:
        L += ["", "## Robot tours (simulated; both floors; label-free)", "",
              "| floor | tour | drive time | driven path | captured | per column | mean speed | turning in place |",
              "|---|---|---|---|---|---|---|---|"]
        for floor, F in rb["floors"].items():
            for t in F["tours"]:
                L.append(f"| {floor} | {t['tour']} | {_sec(t['time_s'])} ({_mmss(t['time_s'])}) | {t['path_m']:.1f} m | "
                         f"{t['n_captured']} | {_sec(t['s_per_captured'])} | {_f(t['mean_speed_m_s'], 3)} m/s | "
                         f"{_pct(t['share_time_turning_in_place'], 0)} |")
        L.append("")
        for floor, F in rb["floors"].items():
            L.append(f"- {floor}: mean drive time {_sec(F['time_s']['mean'])}, mean path {F['path_m']['mean']:.1f} m, "
                     f"median leg {_sec(F['leg_time_s']['median'])} (max {_sec(F['leg_time_s']['max'])}), "
                     f"{F['columns_per_hour']['mean']:.0f} columns per hour.")
        gap = rb["largest_source_gap"]
        L.append(f"- {rb['note'][0].upper() + rb['note'][1:]}. tours.json, robot_stats.json and the trajectories "
                 + ("agree exactly." if gap == 0 else f"agree within {gap:.1g}."))
    bud = R.get("perception_budget") or {}
    if any("dinov2_head_s" in r or "vlm_s" in r for rows in bud.values() for r in rows):
        L += ["", "### Perception time per tour", "",
              "| floor | tour | drive time | crops | DINOv2 + head | share | VLM (warm) | share |",
              "|---|---|---|---|---|---|---|---|"]
        for floor, rows in bud.items():
            for r in rows:
                L.append(f"| {floor} | {r['tour']} | {_sec(r['drive_s'])} | {r['n_captured']} | "
                         f"{_sec(r.get('dinov2_head_s'), 2)} | {_pct(r.get('dinov2_head_share'), 2)} | "
                         f"{_sec(r.get('vlm_s'))} | {_pct(r.get('vlm_share'))} |")
        L += ["", "Perception time = captured crops x the per-crop time above (DINOv2 end to end on the slowest arm "
                  "plus one head, batch 1; the VLM's warm median); share = that time / the drive time."]
    off = R.get("offline") or {}
    if off:
        L += ["", "## Offline cost of the simulator route", "",
              f"Simulator {_mmss(off['simulator_generation_s'])} (CPU) + DINOv2 features of "
              f"{off['sim_feature_images']:,} crops ({off['sim_feature_images_computed']:,} computed, the others "
              f"byte-identical and taken from the cache) {_mmss(off['sim_feature_extraction_s'])} (GPU) + 9 heads "
              f"{_mmss(off['head_train_all_wall_s'] or off['head_training_s'])} (CPU) = "
              f"{_mmss(off['bim_side_total_s'])}, without any site image."]
        if off.get("twin_training_s"):
            L += ["", "The twins (Brush 3D Gaussian splatting) serve only the secondary twin-fidelity metric and train "
                      "no head; their Brush training alone (prep, rendering and features excluded) took "
                  + "; ".join(f"{twin_label(k)} {_mmss(v)}" for k, v in off["twin_training_s"].items())
                  + " for the two floors (GPU), from the site walk's images."]
    chk = R.get("checks") or []
    L += ["", "## Checks", ""]
    for c in chk:
        L.append(f"- {c['what']}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                                for k, v in c.items() if k not in ("what",)) + ".")
    L.append(f"- VLM: per-crop statistics use only the calls on {FLOOR_USED} crops; the registered part of each "
             f"calls.jsonl is the prefix that matches the cache sha256 recorded by its last run log.")
    for n in R.get("notes") or []:
        L.append(f"- Note: {n}")
    L += ["", "## Limits", "",
          "- One machine (Windows, WDDM driver model); desktop programs share the GPU. Times vary from run to run; "
          "min and max over the passes are in latency.json.",
          "- The VLM times are re-read from the run logs, not re-measured; they include the HTTP round trip and "
          "the image upload, and exclude the GPU check that vlm_baseline.py runs before every call.",
          "- The model-time benchmark uses the plain arm (JPEG quality 90, as the real crops); decoding cost depends "
          "on the JPEG content, so decode and end-to-end times are given for every arm. File reading is excluded.",
          "- The robot's times are simulated (kinematic limits of D3); a real robot would add stops for capture.", ""]
    return "\n".join(L)


def step_report(out_root: str = OUT, *, nvidia_smi: str = "nvidia-smi", log=print, gpu_query=None) -> dict:
    """Merge the parts into analysis/latency.json and analysis/latency.md."""
    own = sha256_file(SCRIPT)
    state = read_run_state(out_root)
    parts, status = load_parts(out_root, own, state)
    gpu_now = None if parts.get("dinov2") else (gpu_query or (lambda: nvidia_query(nvidia_smi)))()
    R = build_result(parts, status, script_sha=own, host=host_info(), gpu_now=gpu_now, run=state)
    md = render_md(R)
    jp = os.path.join(out_root, "analysis", "latency.json")
    mp = os.path.join(out_root, "analysis", "latency.md")
    atomic_json(jp, R)
    atomic_text(mp, md)
    log(f"[report] wrote {rel(jp)} and {rel(mp)}; steps: {status}")
    return R


# ------------------------------------------------------------------------------------------------ run-all
def preflight(out_root: str = OUT) -> dict[str, str]:
    """The frozen inputs run-all relies on: {path: sha256}. Any mismatch, or a missing freeze record, is an error."""
    index = load_freeze_index(out_root)
    paths = [os.path.join(HERE, n) for n in FROZEN_IMPORTS]
    paths += [os.path.join(out_root, "sim", a, "manifest.csv") for a in ARMS]
    paths += [os.path.join(out_root, "features", f"sim_{a}.npz") for a in ARMS]
    paths += [os.path.join(out_root, "models", f"{a}_seed{s}.{e}") for a in ARMS for s in SEEDS for e in ("pt", "json")]
    paths += [os.path.join(out_root, p) for p in ("sim/dataset.json", "real/tours.json", "real/crops_manifest.csv",
                                                  "preds_sim/matrix.json", "vlm/run_noise.json", "vlm/run_zero.json")]
    out = {}
    for p in paths:
        out[rel(p)] = check_input(p, out_root, index, required=True)["sha256"]
    return out


def run_all_steps(gpu_allow=(), nvidia_smi: str | None = None) -> list[tuple[str, list[str], bool]]:
    """(name, arguments, may see the GPU) of every step, in order."""
    steps = []
    for s in STEPS:
        args = [s]
        if s == "dinov2":
            for a in gpu_allow:
                args += ["--gpu-allow", a]
            if nvidia_smi:
                args += ["--nvidia-smi", nvidia_smi]
        steps.append((s, args, s in GPU_STEPS))
    return steps


def _subprocess_runner(args: list[str], env: dict, log_path: str) -> int:
    with open(log_path, "ab") as lf:
        lf.write(("=== %s %s\n" % (" ".join(args[:1]), now_stamp())).encode("utf-8"))
        lf.flush()
        return subprocess.call([sys.executable, "-B", SCRIPT] + args, cwd=ROOT, env=env, stdout=lf,
                               stderr=subprocess.STDOUT)


def run_all(confirm: str, *, out_root: str = OUT, gpu_allow=(), nvidia_smi: str | None = None, runner=None,
            preflight_fn=None) -> int:
    """Every step in order, each as its own process; refuses unless `confirm` is this file's sha256."""
    own = sha256_file(SCRIPT)
    c = str(confirm).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", c) or c != own:
        print("refused: --confirm-sha256 does not equal the sha256 of %s; nothing was run" % rel(SCRIPT))
        return 2
    bad_allow = ollama_allowed(gpu_allow)
    if bad_allow:
        print(f"refused: --gpu-allow names an Ollama process ({', '.join(bad_allow)}), which may not share the GPU "
              f"with the dinov2 step: {OLLAMA_STOP_HINT}; nothing was run")
        return 3
    try:
        frozen = (preflight_fn or preflight)(out_root)
    except (InputError, OSError) as e:
        print(f"refused: {e}")
        return 1
    stamps = stamps_path(out_root)
    os.makedirs(os.path.dirname(stamps), exist_ok=True)

    def stamp(line):
        with open(stamps, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    run_id = f"{now_stamp()} pid {os.getpid()}"
    stamp("# latency (E6, D59) run-all, started %s" % now_stamp())
    stamp("%s *%s" % (own, rel(SCRIPT)))
    for path, sha in sorted(frozen.items()):
        stamp("%s *%s" % (sha, path))
    stamp("begin %s" % run_id)
    run = runner or _subprocess_runner
    extra = [] if os.path.abspath(out_root) == os.path.abspath(OUT) else ["--out-root", out_root]
    for name, args, gpu in run_all_steps(gpu_allow, nvidia_smi):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE")
        if gpu:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        log_path = os.path.join(out_root, "logs", f"{STUDY}_{name}.log")
        rc = run(args + ["--expect-sha256", own, "--run-id", run_id] + extra, env, log_path)
        stamp("%s exit=%d %s" % (name, rc, now_stamp()))
        if rc != 0:
            stamp("STOP %s failed (see %s)" % (name, rel(log_path)))
            return rc
    for p in (os.path.join(out_root, "analysis", "latency.json"), os.path.join(out_root, "analysis", "latency.md")):
        if os.path.isfile(p):
            stamp("%s *%s" % (sha256_file(p), rel(p)))
    stamp("end %s" % now_stamp())
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def write_part(out_root: str, step: str, part: dict, own: str, run_id: str) -> str:
    part = dict(part, script_sha256=own, run_id=str(run_id), written=now_iso(), host=host_info())
    p = os.path.join(out_root, PART_DIRNAME, f"{step}.json")
    atomic_json(p, part)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--expect-sha256", required=True, help="this file's sha256 (run-all passes it)")
    common.add_argument("--run-id", required=True, help="the run id on run-all's begin line (run-all passes it)")
    common.add_argument("--out-root", default=None, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("logs", parents=[common])
    sub.add_parser("heads", parents=[common])
    g = sub.add_parser("dinov2", parents=[common])
    g.add_argument("--gpu-allow", action="append", default=[], help="an allowed GPU process file name (recorded)")
    g.add_argument("--nvidia-smi", default="nvidia-smi")
    rp = sub.add_parser("report", parents=[common])
    rp.add_argument("--nvidia-smi", default="nvidia-smi")
    r = sub.add_parser("run-all")
    r.add_argument("--confirm-sha256", required=True)
    r.add_argument("--gpu-allow", action="append", default=[])
    r.add_argument("--nvidia-smi", default=None)
    r.add_argument("--out-root", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.cmd != "dinov2":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"     # CPU only (protocol rule 7); before torch can start
    out_root = os.path.abspath(a.out_root) if a.out_root else OUT
    if a.cmd == "run-all":
        return run_all(a.confirm_sha256, out_root=out_root, gpu_allow=a.gpu_allow, nvidia_smi=a.nvidia_smi)
    own = sha256_file(SCRIPT)
    if str(a.expect_sha256).strip().lower() != own:
        print("refused: --expect-sha256 does not equal the sha256 of %s (changed during the run?); nothing was run"
              % rel(SCRIPT))
        return 2
    why = run_guard(read_run_state(out_root), a.cmd, a.run_id)
    if why:
        print(f"refused: {why}; the steps run only inside run-all (run-all --confirm-sha256 HEX); nothing was run")
        return 3
    try:
        if a.cmd == "logs":
            p = write_part(out_root, "logs", step_logs(out_root), own, a.run_id)
        elif a.cmd == "heads":
            p = write_part(out_root, "heads", step_heads(out_root), own, a.run_id)
        elif a.cmd == "dinov2":
            p = write_part(out_root, "dinov2", step_dinov2(out_root, gpu_allow=a.gpu_allow,
                                                           nvidia_smi=a.nvidia_smi), own, a.run_id)
        else:
            step_report(out_root, nvidia_smi=a.nvidia_smi)
            return 0
    except InputError as e:
        print(f"input error: {e}")
        return 1
    except RefusedError as e:
        print(f"refused: {e}")
        return 3
    print(f"[{a.cmd}] wrote {rel(p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
