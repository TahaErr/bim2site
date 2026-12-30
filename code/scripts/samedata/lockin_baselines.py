"""lockin_baselines.py -- lock-in protocol v1, Section 1: zero-shot VLM and constant baselines on the 11 Nov test.

NEW file, written 2026-12-20 (night run, before any of these results). Protocol:
docs/superpowers/specs/2026-12-20-lockin-protocol.md, Section 1 (Baselines). Where the protocol is silent, the rulings
R1-R13 below decide; they were fixed before any baseline result existed.

Subcommands
  zeroshot --model qwen2.5vl:7b|qwen3-vl:8b-instruct --test bim_s<k> --variant window|mask
           [--host http://127.0.0.1:11434] [--calls-name STEM] [--resume-from CALLS.jsonl] [--limit N]
           [--force-gpu-check-off] [--gpu-allow NAME.exe ...] [--nvidia-smi PATH] [--allow-digest-mismatch]
      Sends every crop of the test folder (window: realtest/<test>/, mask: realtest/<test>_mask/) to the local Ollama
      with the first site's exact request (scripts/cmp728/vlm_baseline.py, imported read-only: PROMPT, SCHEMA,
      options, retry rule, transport rules, no proxy, local host only, GPU guard). Writes
      <test dir>[_<variant>]/pred3_zs_<tag>[_<variant>].json in the pred3 format, arm key = the model tag, one-hot
      probabilities in the order (dokulmus, kalipta, filiz), invalid = all zeros (counted and listed), plus a calls
      log lockin/baselines/zs_calls/<stem>.jsonl and a run log lockin/baselines/zs_runs/<stem>.json.
  constant --tests bim_s1,bim_s2,bim_s3
      Writes realtest/<test>/pred3_const.json per test with the arms const_dokulmus, const_kalipta, const_filiz.
  score --tests bim_s1,bim_s2,bim_s3 --out baselines_s123 [--trained scores3_s123]
      Scores the zero-shot predictions (both models, both variants) and the constants with the frozen scorer's
      functions (scripts/samedata/realtest_score3.py: labels_of, metrics, wilson, boot_bacc) into
      work/out/samedata/lockin/<out>.json, with the seed-0 trained models' pooled numbers from
      realtest/<trained>.json side by side.
  Exit codes: 0 done, 1 bad input, 2 transport failure, 3 refused by a guard (host, model digest, GPU, existing
  output), 4 unexpected error (traceback printed). A full run that writes results appends one line to LOG.md.

Rulings
  R1  Request. The /api/chat body is vlm_baseline.request_body(...) with only "model" replaced: vlm_baseline.ask_crop
      runs unchanged (its attempt options and its retry rule: up to 3 retries of an unparsable reply at temperature
      0.3 and seed 20261011 + k) through ModelClient, whose chat() swaps the model name in place (same key order,
      every other byte of the body as at the first site). The config is vlm_baseline.CONFIG with the model replaced;
      for qwen2.5vl:7b its sha256 equals vlm_baseline.CONFIG_SHA256.
  R2  Crops. The crop bytes are sent as stored (never decoded or re-encoded). The first site's crops were resized to
      576x768; these crops are the P0 windows at their native size (about 280 to 1,920 px wide, JPEG quality 95).
      The protocol fixes the request, not the pixels, so no resize is added. Each crop must exist, lie under
      <variant folder>/crops/ and have a JPEG header (PIL reads the header only); its sha256, byte count and size go
      into the calls log. Identical bytes are sent once. The variant folder's codes must equal the base folder's.
  R3  Model pinning. The digest from /api/tags must start with the protocol's digest (qwen2.5vl:7b 5ced39dfa4ba,
      qwen3-vl:8b-instruct 70e58e37beb1); otherwise the run refuses (exit 3) before any chat call, unless
      --allow-digest-mismatch, which records the deviation in the pred3 file and the run log (a protocol v2 note is
      then needed; only the user changes a rule).
  R4  Tag. A file-name-safe tag (qwen25vl7b, qwen3vl8b) is both the file name part and the arm key; the Ollama name
      and digest are in the pred3 file.
  R5  Invalid answers. An invalid answer (no attempt parses) is written as [0, 0, 0], counted and listed. In scoring
      it is a prediction of no class, the first site's score.py rule (NO_PRED): wrong for accuracy, against the
      recall of its true class, a false positive of no class. realtest_score3.metrics takes three columns only, so
      metrics4 adds a fourth column; with no invalid answer it returns realtest_score3.metrics unchanged (tested
      equal), and realtest_score3.boot_bacc is reused unchanged (index 3 never equals a class, so it counts wrong).
      A plain argmax would read [0, 0, 0] as dokulmus: pred3_zs files must only be scored here (the frozen scorer
      reads the families dino, jepa and vlm only, so it never reads them).
  R6  GPU guard. The first site's guard (vlm_baseline.GpuGuard over vlm_baseline.gpu_check) runs before every chat
      call, retries included; --force-gpu-check-off as there (recorded).
  R7  No overwrite, resume by a new name. The pred3 path is fixed; an existing pred3, calls log or run log is refused
      before any call. The calls log is append-only JSONL, one fsynced record per unique crop. A run stopped by a
      transport failure or a guard keeps its calls log and writes no pred3. It is resumed only into a new stem:
      --calls-name NEW --resume-from OLD.jsonl copies OLD's answers with the same model, digest, prompt sha256,
      config sha256 and crop sha256 into NEW (marked reused_from) without asking them again; a record of another
      model, digest, prompt or config is an error, never silently reused; a torn last line of OLD (no newline, not
      JSON) is skipped and counted; OLD is never changed. The run log is written before the pred3 file, so every
      pred3 file has its run log.
  R8  --limit N is a smoke test: the first N rows; its pred3, calls and run logs go to lockin/baselines/smoke/, never
      into a test folder, and score never reads them.
  R9  Constant. The constant answer does not depend on the crop, so it is variant-free: one file per base test
      folder, every row code gets the one-hot vector, scored once on the base labels (variant "all" in the table).
      Storey 1 holds only dokulmus labels and storey 3 only filiz, so per-storey numbers of the matching constant are
      1.0 by construction; the pooled numbers are the comparison.
  R10 Scoring input checks. Labels = realtest_score3.labels_of of the base folder (last answer; belirsiz and hatali
      left out and counted). A zero-shot or constant vector must be one-hot (zero-shot may also be all zeros); a pred
      file must hold exactly the base rows' codes and say its model, tag, test and variant; a smoke file (limit > 0)
      is an error. A model whose file is missing for a test is scored on what exists (as realtest_score3 does),
      listed in missing_predictions and flagged complete false.
  R11 Trained models. Every model entry of realtest/<trained>.json (the seed-0 heads and LoRA, all variants there) is
      copied with its pooled numbers, not recomputed; the file's sha256 is recorded and its tests, label counts and
      scored crops are compared with the current labels (a mismatch is flagged, not hidden).
  R12 Side by side. table = one row per model (zero-shot, constant, trained), ordered by variant (window, mask, tight,
      all) and then by balanced accuracy, highest first.
  R13 Agreement. A zero-shot run also logs its label-free agreement with the other variant's run of the same model and
      test when that file exists (first site's precedent).

Standard library, numpy and PIL (header read only). No torch import, so this process never takes a CUDA context.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import io
import json
import os
import platform
import re
import sys
import time
import traceback
from typing import Callable, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import realtest_score3 as SC  # noqa: E402  (frozen scorer, imported read-only)

_spec = importlib.util.spec_from_file_location("cmp728_vlm_baseline",
                                               os.path.join(ROOT, "scripts", "cmp728", "vlm_baseline.py"))
VB = importlib.util.module_from_spec(_spec)
sys.modules["cmp728_vlm_baseline"] = VB
_spec.loader.exec_module(VB)                                  # first site's request (frozen, read-only)

TEST = SC.TEST                                                # work/out/samedata/realtest
LOCKIN = os.path.join(ROOT, "work", "out", "samedata", "lockin")
OUT = os.path.join(LOCKIN, "baselines")
CLASSES = SC.CLASSES                                          # ('dokulmus', 'kalipta', 'filiz')
K = len(CLASSES)
NO_PRED = K                                                   # index of an invalid answer (first site's NO_PRED)
MODELS = {
    "qwen2.5vl:7b": {"tag": "qwen25vl7b", "digest": "5ced39dfa4ba", "role": "main (the proposal's baseline)"},
    "qwen3-vl:8b-instruct": {"tag": "qwen3vl8b", "digest": "70e58e37beb1", "role": "secondary"},
}
ZS_VARIANTS = ("window", "mask")
CLASS_MAP = {"concrete": "dokulmus", "formwork": "kalipta", "starter_bars": "filiz"}
CONST_ARMS = tuple(f"const_{c}" for c in CLASSES)
TABLE_ORDER = ("window", "mask", "tight", "all")
PLAIN = re.compile(r"[A-Za-z0-9_.-]+")
SCRIPT_SHA256 = VB.sha256_file(os.path.abspath(__file__))
SCORER_SHA256 = VB.sha256_file(os.path.abspath(SC.__file__))

InputError, TransportError, RefusedError = VB.InputError, VB.TransportError, VB.RefusedError


# ------------------------------------------------------------------------------------------------ small helpers
def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def rel(path: str) -> str:
    """A path relative to the project root with forward slashes (as logs name files), else the absolute path."""
    try:
        r = os.path.relpath(path, ROOT)
    except ValueError:
        return path.replace("\\", "/")
    return path.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def write_new(path: str, data: bytes) -> None:
    """Creates a new file (mode xb: an existing file is refused, never overwritten), flushed and fsynced."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError as e:
        raise RefusedError(f"{path} exists; outputs are never overwritten") from e


def append_line(path: str, rec: dict) -> None:
    line = (json.dumps(rec, ensure_ascii=True, sort_keys=True) + "\n").encode("ascii")
    with open(path, "ab") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def plain(name: str, what: str) -> str:
    if not isinstance(name, str) or not PLAIN.fullmatch(name) or name in (".", ".."):
        raise InputError(f"{what} {name!r}: only letters, digits, '_', '.' and '-' are allowed")
    return name


def check_test(test: str) -> str:
    plain(test, "test")
    if test.endswith(("_mask", "_tight", "_window")):
        raise InputError(f"test {test!r}: give the base test folder (the variant is a separate option)")
    return test


def test_dir(root: str, test: str, variant: str) -> str:
    return os.path.join(root, test if variant == "window" else f"{test}_{variant}")


def zs_pred_path(root: str, test: str, variant: str, tag: str) -> str:
    return os.path.join(test_dir(root, test, variant),
                        f"pred3_zs_{tag}" + ("" if variant == "window" else f"_{variant}") + ".json")


def const_pred_path(root: str, test: str) -> str:
    return os.path.join(test_dir(root, test, "window"), "pred3_const.json")


def config_of(model: str) -> dict:
    """The first site's config with only the model replaced (R1)."""
    return {**VB.CONFIG, "model": model}


def config_sha256(model: str) -> str:
    return VB.sha256_bytes(json.dumps(config_of(model), sort_keys=True).encode("utf-8"))


def one_hot(cls: str) -> list[float]:
    return [1.0 if c == cls else 0.0 for c in CLASSES]


def load_rows(folder: str) -> tuple[list[dict], str]:
    """(rows of <folder>/rows.json, sha256 of the bytes parsed). Codes must be unique and every row needs a path."""
    path = os.path.join(folder, "rows.json")
    try:
        with open(path, "rb") as f:
            data = f.read()
        js = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as e:
        raise InputError(f"{path}: cannot read: {e}") from e
    if not str(js.get("format", "")).startswith("realtest-rows/"):
        raise InputError(f"{path}: format {js.get('format')!r} is not realtest-rows")
    rows = js.get("rows")
    if not isinstance(rows, list) or not rows:
        raise InputError(f"{path}: no rows")
    codes = [r.get("code") for r in rows]
    if len(set(codes)) != len(codes) or any(not isinstance(c, str) or not c for c in codes):
        raise InputError(f"{path}: codes are not unique non-empty strings")
    if any(not r.get("path") for r in rows):
        raise InputError(f"{path}: a row has no crop path")
    return rows, VB.sha256_bytes(data)


def crop_bytes(row: dict, folder: str) -> tuple[bytes, tuple[int, int]]:
    """The crop file bytes as stored, checked (R2): under <folder>/crops/, JPEG header. No pixel is decoded."""
    from PIL import Image

    p = row["path"] if os.path.isabs(row["path"]) else os.path.join(folder, row["path"])
    crops = os.path.normcase(os.path.realpath(os.path.join(folder, "crops")))
    real = os.path.normcase(os.path.realpath(p))
    try:
        inside = os.path.commonpath([crops, real]) == crops
    except ValueError:                                        # another drive
        inside = False
    if not inside:
        raise InputError(f"{row['code']}: crop {p} is not under {folder}/crops")
    if not os.path.isfile(p):
        raise InputError(f"{row['code']}: crop file {p} not found")
    with open(p, "rb") as f:
        data = f.read()
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, size = im.format, im.size
    except Exception as e:                                    # noqa: BLE001  (any header failure is a bad crop)
        raise InputError(f"{row['code']}: {p} is not a readable image: {e}") from e
    if fmt != "JPEG":
        raise InputError(f"{row['code']}: {p} is {fmt}, not JPEG")
    return data, (int(size[0]), int(size[1]))


# ------------------------------------------------------------------------------------------------ the request
class ModelClient:
    """Wraps vlm_baseline.OllamaClient for vlm_baseline.ask_crop: chat() receives the first site's body (model
    qwen2.5vl:7b) and sends it with only the model name replaced, in place (R1)."""

    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def chat(self, body: dict) -> dict:
        if body.get("model") != VB.MODEL or set(body) != set(VB.request_body("", VB.attempt_options(0))):
            raise RuntimeError("ModelClient: the body is not the first site's request")
        return self.client.chat({**body, "model": self.model})


def read_previous(path: str) -> tuple[list[dict], dict]:
    """Records of an earlier calls log (R7), never changed. A torn last line (no newline, not JSON) is skipped and
    counted; an unparsable line anywhere else is an error."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise InputError(f"--resume-from {path}: cannot read: {e}") from e
    info = {"path": rel(path), "sha256": VB.sha256_bytes(data), "records": 0, "torn_tail_skipped": 0}
    if not data:
        return [], info
    ends = data.endswith(b"\n")
    lines = data.split(b"\n")
    if ends:
        lines = lines[:-1]
    recs = []
    for i, line in enumerate(lines):
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("not an object")
            recs.append(rec)
        except ValueError as e:
            if i == len(lines) - 1 and not ends:
                info["torn_tail_skipped"] = 1
                break
            raise InputError(f"--resume-from {path}: line {i + 1} is not a JSON object ({e})") from e
    info["records"] = len(recs)
    return recs, info


def _matching_previous(recs: list[dict], model: str, digest: str, cfg_sha: str, wanted: set[str],
                       info: dict) -> dict[str, dict]:
    """{crop sha256: record} of the previous records this run may reuse; any record of another model, digest, prompt
    or config is an error (R7)."""
    out: dict[str, dict] = {}
    unused = dup = 0
    for i, rec in enumerate(recs):
        key = rec.get("key") or {}
        want = {"model": model, "model_digest": digest, "prompt_sha256": VB.PROMPT_SHA256}
        bad = [k for k, v in want.items() if key.get(k) != v]
        if rec.get("config_sha256") != cfg_sha:
            bad.append("config_sha256")
        if rec.get("pred") not in (*VB.CLASSES, VB.INVALID):
            bad.append("pred")
        if bad:
            raise InputError(f"--resume-from {info['path']}: record {i + 1} differs in {bad}; it is never reused")
        sha = key.get("crop_sha256")
        if sha not in wanted:
            unused += 1
        elif sha in out:
            dup += 1
        else:
            out[sha] = rec
    info.update({"reusable": len(out), "unused": unused, "duplicates": dup})
    return out


def _agreement(mine: dict[str, int], other_path: str, tag: str) -> dict | None:
    """Label-free agreement with the other variant's run of the same model and test (R13)."""
    if not os.path.isfile(other_path):
        return None
    with open(other_path, "rb") as f:
        data = f.read()
    theirs = json.loads(data.decode("utf-8"))["pred"][tag]
    pairs = [(p, _index(theirs[c], True, other_path)) for c, p in mine.items() if c in theirs]
    agree = sum(a == b for a, b in pairs)
    return {"other": rel(other_path), "other_sha256": VB.sha256_bytes(data), "matched": len(pairs), "agree": agree,
            "share": round(agree / len(pairs), 4) if pairs else None}


def run_zeroshot(model: str, test: str, variant: str, *, root: str = TEST, out_dir: str = OUT,
                 host: str = VB.DEFAULT_HOST, calls_name: str | None = None, resume_from: str | None = None,
                 limit: int = 0, force_gpu_check_off: bool = False, gpu_allow: Sequence[str] = (),
                 nvidia_smi: str = "nvidia-smi", gpu_checker: Callable[[], dict] | None = None,
                 allow_digest_mismatch: bool = False, client=None, say: Callable[[str], None] = print) -> dict:
    """Asks the model for every crop of the test folder and writes the pred3 file, the calls log and the run log.
    Returns the run log. Raises InputError, TransportError or RefusedError (exit codes 1, 2, 3)."""
    t_start, started = time.perf_counter(), now()
    if model not in MODELS:
        raise InputError(f"model {model!r}: must be one of {list(MODELS)}")
    if variant not in ZS_VARIANTS:
        raise InputError(f"variant {variant!r}: must be one of {ZS_VARIANTS}")
    if limit < 0:
        raise InputError("--limit must be >= 0")
    check_test(test)
    spec = MODELS[model]
    tag = spec["tag"]
    base = test_dir(root, test, "window")
    if not os.path.isfile(os.path.join(base, "answers.jsonl")):
        raise InputError(f"{base} is not a base test folder (no answers.jsonl)")
    folder = test_dir(root, test, variant)
    rows, rows_sha = load_rows(folder)
    if variant != "window" and {r["code"] for r in rows} != {r["code"] for r in load_rows(base)[0]}:
        raise InputError(f"{folder}: its codes differ from the base folder's")
    if limit:
        rows = rows[:limit]
    stem = plain(calls_name or f"zs_{tag}_{test}_{variant}", "--calls-name")
    if limit:
        smoke = os.path.join(out_dir, "smoke")
        pred_path = os.path.join(smoke, f"pred3_zs_{tag}_{test}_{variant}.json")
        calls_path, run_path = os.path.join(smoke, stem + ".calls.jsonl"), os.path.join(smoke, stem + ".run.json")
    else:
        pred_path = zs_pred_path(root, test, variant, tag)
        calls_path = os.path.join(out_dir, "zs_calls", stem + ".jsonl")
        run_path = os.path.join(out_dir, "zs_runs", stem + ".json")
    for p, what in ((pred_path, "the prediction file"), (calls_path, "the calls log"), (run_path, "the run log")):
        if os.path.exists(p):
            hint = "" if p == pred_path else " (resume into a new --calls-name with --resume-from <old calls log>)"
            raise RefusedError(f"{what} {p} exists; outputs are never overwritten{hint}")

    crops, sizes, crop_sha = {}, {}, {}
    for r in rows:
        data, wh = crop_bytes(r, folder)
        crops[r["code"]], sizes[r["code"]], crop_sha[r["code"]] = data, wh, VB.sha256_bytes(data)
    unique: list[str] = []
    codes_of: dict[str, list[str]] = {}
    for r in rows:
        sha = crop_sha[r["code"]]
        if sha not in codes_of:
            unique.append(sha)
            codes_of[sha] = []
        codes_of[sha].append(r["code"])
    sha_bytes = {crop_sha[c]: b for c, b in crops.items()}
    sha_wh = {crop_sha[c]: wh for c, wh in sizes.items()}
    prev_recs, resume = ([], None) if not resume_from else read_previous(resume_from)

    client = client or VB.OllamaClient(host)
    version = client.version()
    digest = client.model_digest(model)
    if not digest:
        raise RefusedError(f"model {model} is not listed by {client.host}/api/tags")
    deviation = None
    if not str(digest).startswith(spec["digest"]):
        deviation = {"expected_prefix": spec["digest"], "found": digest}
        if not allow_digest_mismatch:
            raise RefusedError(f"model {model} has digest {digest}, not the protocol's {spec['digest']}...; nothing "
                               f"was asked (--allow-digest-mismatch records a deviation)")
        say(f"WARNING: digest deviation {deviation} (recorded)")
    cfg, cfg_sha = config_of(model), config_sha256(model)
    say(f"ollama {version}, {model} digest {digest}, prompt sha256 {VB.PROMPT_SHA256}, config {cfg_sha[:12]}")
    reused = {} if resume is None else _matching_previous(prev_recs, model, digest, cfg_sha, set(unique), resume)

    os.makedirs(os.path.dirname(calls_path), exist_ok=True)
    try:
        with open(calls_path, "xb"):
            pass
    except FileExistsError as e:
        raise RefusedError(f"the calls log {calls_path} exists; outputs are never overwritten") from e
    records: dict[str, dict] = {}
    for sha in unique:
        if sha in reused:
            rec = dict(reused[sha])
            rec["reused_from"] = [*rec.get("reused_from", []), {"path": resume["path"], "sha256": resume["sha256"]}]
            rec["codes"] = codes_of[sha]
            append_line(calls_path, rec)
            records[sha] = rec
    todo = [sha for sha in unique if sha not in records]
    say(f"{len(rows)} rows, {len(unique)} unique crops, {len(records)} reused, {len(todo)} to ask; "
        f"calls log {calls_path}")

    guard = VB.GpuGuard(gpu_checker or (lambda: VB.gpu_check(nvidia_smi, gpu_allow)))
    before_call = None if force_gpu_check_off else guard
    mclient = ModelClient(client, model)
    walls = []
    for i, sha in enumerate(todo):
        t0 = time.perf_counter()
        ans = VB.ask_crop(mclient, sha_bytes[sha], before_call)
        walls.append(time.perf_counter() - t0)
        rec = {"key": {"model": model, "model_digest": digest, "prompt_sha256": VB.PROMPT_SHA256, "crop_sha256": sha},
               "config_sha256": cfg_sha, "model": model, "tag": tag, "ollama_version": version,
               "script_sha256": SCRIPT_SHA256, "vlm_baseline_sha256": VB.SCRIPT_SHA256, "time": now(),
               "codes": codes_of[sha], "crop_bytes": len(sha_bytes[sha]), "crop_wh": list(sha_wh[sha]), **ans}
        append_line(calls_path, rec)
        records[sha] = rec
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            say(f"  asked {i + 1}/{len(todo)}")

    pred, idx = {}, {}
    counts = {c: 0 for c in (*CLASSES, "invalid")}
    answered_on: dict[str, int] = {}
    invalid_codes = []
    for r in rows:
        rec = records[crop_sha[r["code"]]]
        a = str(rec["answered_on_attempt"] or "never")
        answered_on[a] = answered_on.get(a, 0) + 1
        if rec["pred"] == VB.INVALID:
            pred[r["code"]], idx[r["code"]] = [0.0] * K, NO_PRED
            counts["invalid"] += 1
            invalid_codes.append(r["code"])
        else:
            cls = CLASS_MAP[rec["pred"]]
            pred[r["code"]], idx[r["code"]] = one_hot(cls), CLASSES.index(cls)
            counts[cls] += 1
    with open(calls_path, "rb") as f:
        calls_sha = VB.sha256_bytes(f.read())
    doc = {"format": "lockin-zs-pred3/1", "family": "zs", "variant": variant, "test": test, "limit": limit,
           "classes": list(CLASSES), "model": model, "tag": tag, "model_digest": digest,
           "expected_digest_prefix": spec["digest"], "digest_deviation": deviation, "ollama_version": version,
           "prompt_sha256": VB.PROMPT_SHA256, "config_sha256": cfg_sha, "class_map": CLASS_MAP,
           "invalid_vector": [0.0] * K, "counts": {"rows": len(rows), "pred": counts}, "invalid_codes": invalid_codes,
           "rows_json": rel(os.path.join(folder, "rows.json")), "rows_json_sha256": rows_sha,
           "calls_log": rel(calls_path), "calls_log_sha256": calls_sha, "run_log": rel(run_path),
           "script_sha256": SCRIPT_SHA256, "vlm_baseline_sha256": VB.SCRIPT_SHA256, "pred": {tag: pred}}
    data = json_bytes(doc)
    other = "mask" if variant == "window" else "window"
    gpu_log = {"skipped": True, "reason": "--force-gpu-check-off"} if force_gpu_check_off else (
        guard.first if guard.first is not None else {"skipped": True, "reason": "no call"})
    ws = [wh[0] for wh in sizes.values()]
    hs = [wh[1] for wh in sizes.values()]
    log = {
        "script": "scripts/samedata/lockin_baselines.py", "script_sha256": SCRIPT_SHA256,
        "vlm_baseline": "scripts/cmp728/vlm_baseline.py", "vlm_baseline_sha256": VB.SCRIPT_SHA256,
        "protocol": "docs/superpowers/specs/2026-12-20-lockin-protocol.md, Section 1", "started": started,
        "finished": now(), "python": platform.python_version(), "test": test, "variant": variant, "limit": limit,
        "rows_json": rel(os.path.join(folder, "rows.json")), "rows_json_sha256": rows_sha, "host": client.host,
        "ollama_version": version, "model": model, "tag": tag, "role": spec["role"], "model_digest": digest,
        "expected_digest_prefix": spec["digest"], "digest_deviation": deviation, "prompt": VB.PROMPT,
        "prompt_sha256": VB.PROMPT_SHA256, "schema": VB.SCHEMA, "options_first": VB.attempt_options(0),
        "options_retries": [VB.attempt_options(k) for k in range(1, 1 + VB.MAX_RETRIES)],
        "keep_alive": VB.KEEP_ALIVE, "config": cfg, "config_sha256": cfg_sha,
        "first_site_config_sha256": VB.CONFIG_SHA256, "class_map": CLASS_MAP,
        "gpu_check": gpu_log, "gpu_checks": guard.n_checks, "gpu_check_changes": guard.changes,
        "gpu_check_changes_total": guard.n_changes,
        "crops": {"width_min": min(ws), "width_max": max(ws), "height_min": min(hs), "height_max": max(hs),
                  "bytes_total": sum(len(b) for b in crops.values())},
        "counts": {"rows": len(rows), "unique_crops": len(unique), "called": len(todo),
                   "reused": len(unique) - len(todo), "pred": counts, "answered_on_attempt": answered_on},
        "resume": resume, "timing": {"wall_total_s": round(time.perf_counter() - t_start, 3),
                                     "per_called_crop_s": VB._quantiles(walls)},
        "pred3": rel(pred_path), "pred3_sha256": VB.sha256_bytes(data),
        "calls_log": rel(calls_path), "calls_log_sha256": calls_sha,
        "agreement_with_other_variant": None if limit else _agreement(idx, zs_pred_path(root, test, other, tag), tag),
    }
    write_new(run_path, json_bytes(log))                      # R7: the run log first, then the pred3 file
    write_new(pred_path, data)
    say(f"wrote {pred_path}; preds {counts}; run log {run_path}")
    return log


# ------------------------------------------------------------------------------------------------ constant
def run_constant(tests: Sequence[str], *, root: str = TEST, say: Callable[[str], None] = print) -> list[str]:
    """Writes <root>/<test>/pred3_const.json for every test (R9). Every target is checked before the first write."""
    tests = [check_test(t) for t in tests]
    paths = [const_pred_path(root, t) for t in tests]
    for p in paths:
        if os.path.exists(p):
            raise RefusedError(f"{p} exists; outputs are never overwritten")
    docs = []
    for t, p in zip(tests, paths):
        rows, rows_sha = load_rows(test_dir(root, t, "window"))
        docs.append((p, {"format": "lockin-const-pred3/1", "family": "const", "variant": "all", "test": t,
                         "classes": list(CLASSES), "rows_json_sha256": rows_sha, "script_sha256": SCRIPT_SHA256,
                         "note": "constant answers; variant-free (R9)",
                         "pred": {f"const_{c}": {r["code"]: one_hot(c) for r in rows} for c in CLASSES}}))
    for p, doc in docs:
        write_new(p, json_bytes(doc))
        say(f"wrote {p} ({len(next(iter(doc['pred'].values())))} codes)")
    return paths


# ------------------------------------------------------------------------------------------------ scoring
def _index(vec, allow_invalid: bool, where: str) -> int:
    """Class index of a one-hot vector; NO_PRED for all zeros when allowed (R5, R10); anything else is an error."""
    v = [float(x) for x in vec]
    if len(v) != K or any(x not in (0.0, 1.0) for x in v) or sum(v) > 1:
        raise InputError(f"{where}: {vec!r} is not a one-hot vector")
    if sum(v) == 0:
        if not allow_invalid:
            raise InputError(f"{where}: an all-zero vector is not allowed here")
        return NO_PRED
    return v.index(1.0)


def _metrics_no_pred(y: np.ndarray, p: np.ndarray) -> dict:
    """realtest_score3.metrics with a fourth confusion column for invalid answers (R5): rows true, columns predicted
    and then NO_PRED. The confusion written stays 3 x 3; the fourth column is invalid_by_true_class."""
    present = [c for c in range(K) if (y == c).any()]
    conf = np.zeros((K, K + 1), int)
    np.add.at(conf, (y, p), 1)
    rec = {CLASSES[c]: round(float(conf[c, c] / conf[c].sum()), 4) for c in present}
    f1 = []
    for c in present:
        tp, fp, fn = conf[c, c], conf[:, c].sum() - conf[c, c], conf[c].sum() - conf[c, c]
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    k = int((y == p).sum())
    return {"n": int(len(y)), "accuracy": round(k / len(y), 4) if len(y) else None,
            "accuracy_ci": SC.wilson(k, len(y)),
            "balanced_accuracy": round(float(np.mean(list(rec.values()))), 4) if rec else None,
            "macro_f1": round(float(np.mean(f1)), 4) if f1 else None, "recall": rec,
            "confusion": conf[:, :K].tolist(), "n_invalid": int(conf[:, K].sum()),
            "invalid_by_true_class": {CLASSES[c]: int(conf[c, K]) for c in range(K)}}


def metrics4(y, p) -> dict:
    """realtest_score3.metrics, unchanged when no prediction is invalid; with invalid answers the R5 rule."""
    y, p = np.asarray(y, int), np.asarray(p, int)
    if not (p == NO_PRED).any():
        return {**SC.metrics(y, p), "n_invalid": 0, "invalid_by_true_class": {c: 0 for c in CLASSES}}
    return _metrics_no_pred(y, p)


def read_labels(tests: Sequence[str], root: str) -> tuple[dict, dict, dict]:
    """(labels {(test, code): class index}, storey {(test, code): test}, counts per test), as realtest_score3.score."""
    lab, storey_of, counts = {}, {}, {}
    for t in tests:
        L = SC.labels_of(os.path.join(root, t))
        counts[t] = {k: sum(v == k for v in L.values()) for k in CLASSES + ("belirsiz", "hatali")}
        counts[t]["hatali"] += sum(v == "hatalı" for v in L.values())
        for code, v in L.items():
            if v in CLASSES:
                lab[(t, code)] = CLASSES.index(v)
                storey_of[(t, code)] = t
    return lab, storey_of, counts


def score_one(lab: dict, storey_of: dict, pc: dict, tests: Sequence[str], head: dict) -> dict:
    """Pooled and per-storey numbers of one model, as realtest_score3.score computes them (metrics4 for metrics)."""
    keys = [k for k in lab if k in pc]
    y = np.array([lab[k] for k in keys], int)
    p = np.array([pc[k] for k in keys], int)
    covered = {k[0] for k in pc}
    m = {**head, "storeys": sorted({storey_of[k] for k in keys}), **metrics4(y, p),
         "balanced_accuracy_ci": SC.boot_bacc(y, p),
         "n_labelled_without_prediction": sum(1 for k in lab if k[0] in covered and k not in pc), "per_storey": {}}
    for t in tests:
        sel = np.array([storey_of[k] == t for k in keys], bool)
        if sel.any():
            m["per_storey"][t] = metrics4(y[sel], p[sel])
    return m


def _read_json(path: str) -> tuple[dict, str]:
    with open(path, "rb") as f:
        data = f.read()
    try:
        return json.loads(data.decode("utf-8")), VB.sha256_bytes(data)
    except ValueError as e:
        raise InputError(f"{path}: not JSON: {e}") from e


def trained_section(path: str, tests: Sequence[str], counts: dict, scored: int) -> dict:
    """The seed-0 trained models' pooled numbers, copied from the frozen scorer's output (R11)."""
    if not os.path.isfile(path):
        return {"source": rel(path), "missing": True, "models": []}
    js, sha = _read_json(path)
    keep = ("variant", "family", "arm", "storeys", "n", "accuracy", "accuracy_ci", "balanced_accuracy",
            "balanced_accuracy_ci", "macro_f1", "recall", "confusion")
    return {"source": rel(path), "sha256": sha, "format": js.get("format"), "tests": js.get("tests"),
            "tests_match": js.get("tests") == list(tests), "label_counts_match": js.get("label_counts") == counts,
            "scored_crops": js.get("scored_crops"), "scored_crops_match": js.get("scored_crops") == scored,
            "note": "seed-0 heads and LoRA (seed0_bal3); copied, not recomputed",
            "models": [{k: m.get(k) for k in keep} for m in js.get("models", [])]}


def score_baselines(tests: Sequence[str], *, root: str = TEST, trained: str = "scores3_s123",
                    say: Callable[[str], None] = print) -> dict:
    tests = [check_test(t) for t in tests]
    lab, storey_of, counts = read_labels(tests, root)
    base_codes = {t: {r["code"] for r in load_rows(test_dir(root, t, "window"))[0]} for t in tests}
    zeroshot, constant, missing = [], [], []
    for model, spec in MODELS.items():
        tag = spec["tag"]
        for var in ZS_VARIANTS:
            pc, files = {}, {}
            for t in tests:
                f = zs_pred_path(root, t, var, tag)
                if not os.path.isfile(f):
                    missing.append(rel(f))
                    continue
                doc, sha = _read_json(f)
                want = {"format": "lockin-zs-pred3/1", "model": model, "tag": tag, "test": t, "variant": var,
                        "limit": 0, "classes": list(CLASSES)}
                bad = [k for k, v in want.items() if doc.get(k) != v]
                if bad or set(doc["pred"]) != {tag} or set(doc["pred"][tag]) != base_codes[t]:
                    raise InputError(f"{f}: not a full zero-shot prediction file of this test ({bad or 'codes'})")
                for code, vec in doc["pred"][tag].items():
                    pc[(t, code)] = _index(vec, True, f"{f} {code}")
                files[t] = {"path": rel(f), "sha256": sha, "model_digest": doc.get("model_digest"),
                            "digest_deviation": doc.get("digest_deviation"),
                            "n_invalid": doc["counts"]["pred"]["invalid"]}
            if pc:
                m = score_one(lab, storey_of, pc, tests, {"kind": "zeroshot", "variant": var, "family": "zs",
                                                          "arm": tag, "model": model, "role": spec["role"]})
                m["files"] = files
                m["complete"] = len(files) == len(tests) and m["n_labelled_without_prediction"] == 0
                zeroshot.append(m)
    cpc: dict[str, dict] = {a: {} for a in CONST_ARMS}
    cfiles = {}
    for t in tests:
        f = const_pred_path(root, t)
        if not os.path.isfile(f):
            missing.append(rel(f))
            continue
        doc, sha = _read_json(f)
        if doc.get("classes") != list(CLASSES) or set(doc.get("pred", {})) != set(CONST_ARMS):
            raise InputError(f"{f}: not a constant prediction file")
        for arm in CONST_ARMS:
            if set(doc["pred"][arm]) != base_codes[t]:
                raise InputError(f"{f}: arm {arm} does not hold exactly the test's codes")
            for code, vec in doc["pred"][arm].items():
                i = _index(vec, False, f"{f} {arm} {code}")
                if i != CLASSES.index(arm[len("const_"):]):
                    raise InputError(f"{f}: arm {arm} predicts {CLASSES[i]} for {code}")
                cpc[arm][(t, code)] = i
        cfiles[t] = {"path": rel(f), "sha256": sha}
    if cfiles:
        for arm in CONST_ARMS:
            m = score_one(lab, storey_of, cpc[arm], tests, {"kind": "constant", "variant": "all", "family": "const",
                                                            "arm": arm})
            m["files"] = cfiles
            m["complete"] = len(cfiles) == len(tests) and m["n_labelled_without_prediction"] == 0
            constant.append(m)
    tr = trained_section(os.path.join(root, plain(trained, "--trained") + ".json"), tests, counts, len(lab))
    table = []
    for m in zeroshot + constant:
        table.append({k: m.get(k) for k in ("kind", "variant", "family", "arm", "n", "accuracy", "balanced_accuracy",
                                            "balanced_accuracy_ci", "macro_f1", "n_invalid", "complete")})
    for m in tr["models"]:
        table.append({"kind": "trained_seed0", **{k: m.get(k) for k in ("variant", "family", "arm", "n", "accuracy",
                                                                         "balanced_accuracy", "balanced_accuracy_ci",
                                                                         "macro_f1")},
                      "n_invalid": None, "complete": m.get("storeys") == list(tests)})
    vo = {v: i for i, v in enumerate(TABLE_ORDER)}
    table.sort(key=lambda r: (vo.get(r["variant"], len(vo)), -(r["balanced_accuracy"] or 0.0), r["kind"], r["arm"]))
    return {"format": "lockin-baselines/1", "protocol": "docs/superpowers/specs/2026-12-20-lockin-protocol.md, "
            "Section 1", "script_sha256": SCRIPT_SHA256, "scorer": "scripts/samedata/realtest_score3.py",
            "scorer_sha256": SCORER_SHA256, "vlm_baseline_sha256": VB.SCRIPT_SHA256, "created": now(),
            "tests": list(tests), "classes": list(CLASSES), "label_counts": counts, "scored_crops": len(lab),
            "invalid_rule": "an all-zero zero-shot vector is a prediction of no class (R5)",
            "bootstrap": {"resamples": SC.BOOT, "seed": SC.SEED}, "missing_predictions": missing,
            "zeroshot": zeroshot, "constant": constant, "trained_seed0": tr, "table": table}


def run_score(tests: Sequence[str], out: str, *, root: str = TEST, lockin: str = LOCKIN,
              trained: str = "scores3_s123", say: Callable[[str], None] = print) -> dict:
    path = os.path.join(lockin, plain(out, "--out") + ".json")
    if os.path.exists(path):
        raise RefusedError(f"{path} exists; outputs are never overwritten")
    res = score_baselines(tests, root=root, trained=trained, say=say)
    write_new(path, json_bytes(res))
    for r in res["table"]:
        if r["kind"] == "trained_seed0" and r["variant"] != "window":
            continue
        ci = r["balanced_accuracy_ci"]
        say(f"  {r['kind']:<14} {r['variant']:<6} {r['family']:<5} {r['arm']:<20} n {r['n']} acc {r['accuracy']} "
            f"bacc {r['balanced_accuracy']} {ci} f1 {r['macro_f1']} invalid {r['n_invalid']}")
    tr = res["trained_seed0"]
    say(f"{len(res['zeroshot'])} zero-shot and {len(res['constant'])} constant models, {len(tr['models'])} trained "
        f"copied (label counts match: {tr.get('label_counts_match')}), {res['scored_crops']} scored crops, "
        f"{len(res['missing_predictions'])} prediction files missing; {path}")
    return res


# ------------------------------------------------------------------------------------------------ CLI
def _log_line(text: str) -> None:
    sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
    import paths                                              # noqa: E402  (the project's LOG.md writer)
    paths.log_line(text)


def main(argv: Sequence[str] | None = None, *, root: str = TEST, lockin: str = LOCKIN, client=None,
         gpu_checker: Callable[[], dict] | None = None, log: Callable[[str], None] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zeroshot", help="zero-shot VLM predictions of one test folder and variant")
    z.add_argument("--model", required=True, choices=list(MODELS))
    z.add_argument("--test", required=True)
    z.add_argument("--variant", required=True, choices=ZS_VARIANTS)
    z.add_argument("--host", default=VB.DEFAULT_HOST)
    z.add_argument("--calls-name", default=None, help="stem of the calls and run logs (a new one to resume)")
    z.add_argument("--resume-from", default=None, help="an earlier calls log whose answers are reused")
    z.add_argument("--limit", type=int, default=0, help="smoke test: first N rows; outputs under baselines/smoke/")
    z.add_argument("--force-gpu-check-off", action="store_true")
    z.add_argument("--gpu-allow", action="append", default=[], help="an extra allowed process file name")
    z.add_argument("--nvidia-smi", default="nvidia-smi")
    z.add_argument("--allow-digest-mismatch", action="store_true", help="deviation only (recorded)")
    c = sub.add_parser("constant", help="constant predictions per test folder")
    c.add_argument("--tests", required=True)
    s = sub.add_parser("score", help="score the baselines beside the trained seed-0 models")
    s.add_argument("--tests", required=True)
    s.add_argument("--out", required=True, help="output stem under work/out/samedata/lockin/ (no overwrite)")
    s.add_argument("--trained", default="scores3_s123", help="the frozen scorer's output stem under realtest/")
    a = ap.parse_args(argv)
    log = log or _log_line
    try:
        if a.cmd == "zeroshot":
            resume = a.resume_from
            if resume and not os.path.isabs(resume):
                resume = os.path.join(ROOT, resume)
            res = run_zeroshot(a.model, a.test, a.variant, root=root, out_dir=os.path.join(lockin, "baselines"),
                               host=a.host, calls_name=a.calls_name, resume_from=resume, limit=a.limit,
                               force_gpu_check_off=a.force_gpu_check_off, gpu_allow=a.gpu_allow,
                               nvidia_smi=a.nvidia_smi, gpu_checker=gpu_checker,
                               allow_digest_mismatch=a.allow_digest_mismatch, client=client)
            if not a.limit:
                log(f"samedata: lock-in baselines zero-shot {res['model']} ({res['variant']}) on {res['test']}: "
                    f"{res['counts']['pred']}, {res['counts']['called']} crops asked -> {res['pred3']}")
        elif a.cmd == "constant":
            written = run_constant(a.tests.split(","), root=root)
            log(f"samedata: lock-in baselines constant: {len(written)} pred3_const.json files written ({a.tests})")
        else:
            res = run_score(a.tests.split(","), a.out, root=root, lockin=lockin, trained=a.trained)
            log(f"samedata: lock-in baselines scored: {len(res['zeroshot'])} zero-shot and {len(res['constant'])} "
                f"constant models, {len(res['missing_predictions'])} prediction files missing, trained seed-0 copied "
                f"-> work/out/samedata/lockin/{a.out}.json")
    except InputError as e:
        print("input error:", e, file=sys.stderr)
        return 1
    except TransportError as e:
        print("transport error (no pred3 written; the calls log keeps the answers; resume with a new --calls-name "
              "and --resume-from):", e, file=sys.stderr)
        return 2
    except RefusedError as e:
        print("refused:", e, file=sys.stderr)
        return 3
    except Exception:                                         # noqa: BLE001
        traceback.print_exc()
        print("unexpected error (no pred3 written unless the traceback says so; the calls log is kept)",
              file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
