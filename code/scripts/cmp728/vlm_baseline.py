"""vlm_baseline.py -- CMP 728: the zero-shot VLM baseline on the real crops (protocol D9).

NEW file, written 2026-11-28. Contract: scripts/cmp728/CONTRACTS.md (v2). Decisions: work/out/cmp728/protocol.md D9.

What it does
  For every row of the real crops manifest with the requested variant (noise | zero), it sends the crop JPEG to
  qwen2.5vl:7b through the local Ollama server (POST /api/chat) with the fixed PROMPT below and the JSON schema
  {state: starter_bars | formwork | concrete}, and writes the contract prediction CSV
  work/out/cmp728/preds/<variant>/vlm_qwen25vl7b_seed0.csv plus a run log work/out/cmp728/vlm/run_<variant>.json.

The request (fixed here, before any real crop exists; D9)
  model 'qwen2.5vl:7b', stream false, format = SCHEMA (a JSON schema, so the decoder enforces the enum and the
  required key), options {temperature 0, seed 20261011, num_ctx 8192, num_predict 64}, keep_alive '30m', one user
  message: content = PROMPT, images = [base64 of the crop file bytes exactly as stored; never decoded or
  re-encoded]. No system message.

Parsing and retries
  A reply parses when message.content, stripped, is a JSON object whose "state" is one of the three class names
  (extra keys are ignored; nothing is extracted from prose or code fences: the schema-constrained decoder makes such
  replies a failure of the model, so they stay failures). Only a reply that does not parse is retried: up to 3
  retries, attempt k (k = 1..3) at temperature 0.3 and seed 20261011 + k, num_ctx and num_predict unchanged. If no
  attempt parses, the prediction is 'invalid' (scored as wrong by score.py), with all three probabilities 0.
  Transport failures are not model replies and are never counted as invalid: a refused or dropped connection, a
  timeout, a malformed HTTP response (http.client.HTTPException, e.g. IncompleteRead when the body is cut), an HTTP
  error status (e.g. 500 when the runner crashes), a body that is not UTF-8 JSON, a JSON body that is not an object,
  or a chat body without a "message" object. Connection, timeout and malformed-response errors are retried twice
  after 2 s and 4 s; then (or at once for an HTTP status or a bad body) the run stops with exit code 2, writes no CSV,
  and keeps every cached answer, so a rerun resumes.
  No proxy: the client uses its own urllib opener with an empty ProxyHandler, so HTTP_PROXY / http_proxy or a
  Windows Internet-settings proxy can never route a request (prompt and crop bytes) off this machine.

Probabilities
  The VLM gives one label, not a distribution: the CSV holds its one-hot vector (1.0 for the answered class, 0.0
  for the others); 'invalid' rows hold 0.0, 0.0, 0.0. model = vlm_qwen25vl7b, seed = 0 (D9 has one run).

Cache (work/out/cmp728/vlm/calls.jsonl)
  Append-only JSONL, one record per answered crop (all its attempts, raw replies and timings), keyed by
  (model digest from /api/tags, PROMPT sha256, crop sha256). Each record is written with one write call, flushed and
  fsynced. A crop whose key is in the cache is never sent again, so a rerun or the other variant (identical crop
  bytes give identical keys) makes no call for it; the same bytes twice in one manifest are sent once. Every record
  also stores CONFIG_SHA256 (model, prompt, schema, options, retry rule); a cached record with another config hash
  is an error, not a silent reuse. On load, a last line that does not parse (a torn write after a crash) is moved to
  calls.jsonl.torn.<n> and cut from the file, so the next append starts on a clean line; a last line that parses
  but lacks its newline gets the newline. An unparsable line anywhere else is corruption and stops the run. One
  writer at a time is assumed (the orchestrator runs one process).

Guards before any real call
  - The host must be http on 127.0.0.1 / localhost / ::1 and never port 8774 (no network beyond the local Ollama).
  - /api/version and the model digest from /api/tags are recorded; a model missing from /api/tags stops the run.
  - nvidia-smi --query-compute-apps: the run refuses (exit 3) when a listed compute process is not Ollama and is not
    a known desktop process. On Windows (WDDM) nvidia-smi lists every desktop app that touches the GPU (explorer,
    browsers, the Claude app, AMD software, ...), so a literal "anything but Ollama" rule would always refuse. The
    rule here, in this order: a process whose FILE NAME starts with a known GPU-job prefix (python*, torchrun*,
    brush*, colmap*, glomap*, lichtfeld*, ns-train*) BLOCKS, wherever it lives (an 'ollama' folder in its path does
    not help); else a process whose file name starts with 'ollama' (ollama.exe, 'ollama app.exe',
    ollama_llama_server.exe) is Ollama; else it is ALLOWED as desktop if its path is under C:\\Windows\\ or
    C:\\Program Files\\WindowsApps\\, or its file name is in DESKTOP_EXES, or it was named with --gpu-allow; anything
    else BLOCKS. A failing nvidia-smi, or output that cannot be parsed, also refuses (nvidia-smi bytes are decoded
    as UTF-8 with replacement, never with the console code page, which cannot decode some bytes). All of this is
    skipped with --force-gpu-check-off (recorded in the log). The check runs before EVERY real call (retries
    included; about 0.05 s against 0.5-1 s per call), so a GPU job that starts mid-run is seen before the next call;
    a block stops the run with exit 3 (the cache keeps the answers). The first result is logged in full, and every
    later result whose process list differs from the previous one is logged too.

Freeze (protocol rule 5, D12)
  preds/<variant>/vlm_qwen25vl7b_seed0.csv is a frozen output once it exists. A rerun that would write different
  bytes is refused (exit 3) unless --replace-frozen is given; it is refused early, before any call, when crops are
  not cached under the current key (a new model digest, prompt or crop, or a lost cache record), since those answers
  are new. --replace-frozen lets the run go on; if the new bytes are identical (e.g. a lost record asked again at
  temperature 0), nothing is moved and the log says 'identical'. Otherwise the old CSV and run log are first moved to <name>.replaced.<timestamp> and the move is recorded
  in the new log (the deviation itself must be appended to protocol.md by the user/orchestrator). Rewriting identical
  bytes is allowed, so a resume is idempotent. Before any run log is replaced, the old one is appended to
  vlm/run_<variant>.history.jsonl, so the log of the run that made the calls (timing, GPU check) is never lost.

Crop checks (no image is decoded)
  Each crop file must exist, its sha256 must equal the manifest's sha256, and its header must say JPEG 576x768
  (PIL reads the header only). crop_path is read relative to the project root unless absolute. Rows with another
  variant are skipped; crop_id must be unique and start with '<variant>_'.

Outputs (atomic: <path>.tmp, fsync, os.replace)
  preds CSV: crop_id, model, seed, pred, p_starter_bars, p_formwork, p_concrete, in manifest order. The CSV has only
  the contract columns; the prompt sha256, the script and input hashes and the CSV's own sha256 are in the run log.
  run log: script sha256, manifest sha256 (of the very bytes that were parsed: the manifest is read once), Ollama
  version, model digest, prompt text and sha256, schema, options, config sha256, host, GPU check results, counts
  (rows, unique crops, cached, called, per prediction, per answering attempt), the provenance of the cache records
  behind the CSV (counts of their ollama_version and script_sha256, since cached answers may come from earlier
  versions), timing, the cache's sha256 after the run, the freeze action, and the agreement with the other
  variant's CSV if it exists (matched by crop_id with the variant prefix swapped; label-free).
  --limit N (smoke test): only the first N rows; the CSV and log go to work/out/cmp728/dev/vlm_smoke/<variant>/, never
  to preds/, while answers still go to the shared cache (they are ordinary valid answers).

CLI
  python -B scripts/cmp728/vlm_baseline.py --manifest work/out/cmp728/real/crops_manifest.csv --variant noise|zero
      [--host http://127.0.0.1:11434] [--out-root work/out/cmp728] [--limit N] [--force-gpu-check-off]
      [--gpu-allow NAME.exe ...] [--nvidia-smi PATH] [--replace-frozen]
  Exit codes: 0 done, 1 bad input, 2 transport failure, 3 refused by a guard (host, model, GPU, freeze),
  4 unexpected error (traceback printed).

Standard library plus PIL (header read only). No torch import, so this process never takes a CUDA context.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime
import hashlib
import http.client
import io
import json
import ntpath
import os
import platform
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "work" / "out" / "cmp728"

MODEL = "qwen2.5vl:7b"
MODEL_COLUMN = "vlm_qwen25vl7b"          # contract baseline name (score.VLM)
SEED_COLUMN = 0                         # D9: one run, reported as seed 0
CLASSES = ("starter_bars", "formwork", "concrete")   # contract index order
INVALID = "invalid"
VARIANTS = ("noise", "zero")
PRED_FIELDS = ("crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete")
CROP_SIZE = (576, 768)                  # (width, height), contract

PROMPT = (
    "This image is a crop from a photo taken on a reinforced-concrete building construction site. The structural "
    "element in the centre of the crop is a column or a short concrete wall. What is its construction state?\n"
    "- starter_bars: only steel reinforcing bars stick up from the floor; there is no concrete column and no "
    "formwork yet.\n"
    "- formwork: the element is enclosed in formwork panels (plywood, timber or steel), so its concrete surface is "
    "not visible.\n"
    "- concrete: the formwork has been removed and the bare cast concrete surface of the element is visible.\n"
    "Answer with JSON: {\"state\": \"starter_bars\" | \"formwork\" | \"concrete\"}."
)
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
SCHEMA = {"type": "object",
          "properties": {"state": {"type": "string", "enum": list(CLASSES)}},
          "required": ["state"]}
BASE_SEED = 20261011                    # W1's seed (scripts/w1_ask_local.py SEED)
NUM_CTX = 8192
NUM_PREDICT = 64
KEEP_ALIVE = "30m"
MAX_RETRIES = 3                         # retries after the first attempt, only for an unparsable reply
RETRY_TEMPERATURE = 0.3
CONFIG = {"model": MODEL, "prompt_sha256": PROMPT_SHA256, "schema": SCHEMA, "keep_alive": KEEP_ALIVE,
          "first": {"temperature": 0.0, "seed": BASE_SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
          "retries": MAX_RETRIES, "retry_temperature": RETRY_TEMPERATURE, "retry_seed": "BASE_SEED + k"}
CONFIG_SHA256 = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode("utf-8")).hexdigest()

DEFAULT_HOST = "http://127.0.0.1:11434"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
FORBIDDEN_PORTS = {8774}
CHAT_TIMEOUT_S = 600.0                  # the first call loads the model
TRANSPORT_BACKOFF_S = (2.0, 4.0)        # waits before the 2nd and 3rd transport attempt
MAX_GPU_CHANGES_LOGGED = 200            # later GPU-check results that differ from the previous one, kept in the log

GPU_JOB_PREFIXES = ("python", "torchrun", "brush", "colmap", "glomap", "lichtfeld", "ns-train")
DESKTOP_EXES = {
    "explorer.exe", "dwm.exe", "csrss.exe", "msedge.exe", "msedgewebview2.exe", "chrome.exe", "brave.exe",
    "firefox.exe", "opera.exe", "claude.exe", "code.exe", "windowsterminal.exe", "notepad.exe", "snippingtool.exe",
    "radeonsoftware.exe", "amdrssrcext.exe", "avpui.exe", "applicationframehost.exe", "systemsettings.exe",
    "shellhost.exe", "textinputhost.exe", "searchhost.exe", "startmenuexperiencehost.exe",
    "shellexperiencehost.exe", "crossdeviceresume.exe", "lockapp.exe", "nvcontainer.exe", "nvidia overlay.exe",
    "nvidia app.exe", "steamwebhelper.exe", "discord.exe", "slack.exe", "teams.exe", "ms-teams.exe",
    "acrobat.exe", "acrord32.exe", "winword.exe", "excel.exe", "powerpnt.exe", "outlook.exe",
}
DESKTOP_DIRS = ("c:\\windows\\", "c:\\program files\\windowsapps\\")


class RefusedError(RuntimeError):
    """A guard refused to call the model (exit code 3)."""


class TransportError(RuntimeError):
    """The server could not be reached or answered with an error status (exit code 2)."""


class InputError(ValueError):
    """The manifest or a crop is not as the contract says (exit code 1)."""


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


SCRIPT_SHA256 = sha256_file(Path(__file__).resolve())


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """<path>.tmp, fsync, os.replace (contract)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_bytes(path, (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def check_host(host: str) -> str:
    """The server must be local http and never on port 8774 (standing rule). Returns the host without a trailing /."""
    u = urllib.parse.urlparse(host)
    if u.scheme != "http" or u.hostname not in LOCAL_HOSTS:
        raise RefusedError(f"host {host!r}: only http on 127.0.0.1 / localhost / ::1 is allowed")
    if u.port in FORBIDDEN_PORTS:
        raise RefusedError(f"host {host!r}: port {u.port} is forbidden")
    return host.rstrip("/")


# ------------------------------------------------------------------------------------------------ request and reply
def attempt_options(k: int) -> dict:
    """Options of attempt k: k = 0 is the first (temperature 0, BASE_SEED); k = 1..MAX_RETRIES are retries
    (temperature 0.3, BASE_SEED + k). num_ctx and num_predict never change."""
    if k == 0:
        return {"temperature": 0.0, "seed": BASE_SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}
    return {"temperature": RETRY_TEMPERATURE, "seed": BASE_SEED + k, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}


def request_body(image_b64: str, options: dict) -> dict:
    """The /api/chat body: one user message with the prompt and the one image; no system message."""
    return {"model": MODEL, "stream": False, "format": SCHEMA, "options": options, "keep_alive": KEEP_ALIVE,
            "messages": [{"role": "user", "content": PROMPT, "images": [image_b64]}]}


def parse_reply(content) -> tuple[str | None, str | None]:
    """(state, None) when the content is a JSON object with a valid "state", else (None, reason)."""
    if not isinstance(content, str):
        return None, "content not a string"
    try:
        obj = json.loads(content.strip())
    except json.JSONDecodeError as e:
        return None, f"JSON: {e}"
    if not isinstance(obj, dict):
        return None, "not an object"
    state = obj.get("state")
    if state not in CLASSES:
        return None, f"state {state!r} not allowed"
    return state, None


class OllamaClient:
    """Minimal urllib client of the three endpoints used. scripts/w1_ask_local.py is not imported: it reconfigures
    stdout and imports cv2 at import time and fixes its host to a module constant, which the tests must change."""

    def __init__(self, host: str = DEFAULT_HOST, timeout: float = CHAT_TIMEOUT_S,
                 backoff: Sequence[float] = TRANSPORT_BACKOFF_S):
        self.host = check_host(host)
        self.timeout = timeout
        self.backoff = tuple(backoff)
        # Own opener with an EMPTY proxy table: urlopen's global opener would honour HTTP_PROXY / the Windows
        # Internet-settings proxy (127.0.0.1 is not exempt there) and could send the crops to another host.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path: str, body: dict | None, timeout: float) -> dict:
        """One JSON request with the transport retry rule of the module docstring. Returns the JSON object."""
        data = None if body is None else json.dumps(body).encode("utf-8")
        err: Exception | None = None
        for k in range(1 + len(self.backoff)):
            if k:
                time.sleep(self.backoff[k - 1])
            req = urllib.request.Request(self.host + path, data=data, method="GET" if body is None else "POST",
                                         headers={"Content-Type": "application/json"})
            try:
                with self._opener.open(req, timeout=timeout) as r:
                    raw = r.read()
            except urllib.error.HTTPError as e:      # an answer with an error status: do not retry
                try:
                    detail = e.read()[:300].decode("utf-8", "replace")
                except (OSError, http.client.HTTPException):
                    detail = ""
                raise TransportError(f"{path}: HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, http.client.HTTPException, OSError) as e:   # dropped, refused, cut
                err = e
                continue
            try:
                obj = json.loads(raw)                # ValueError covers JSONDecodeError and UnicodeDecodeError
            except ValueError as e:
                raise TransportError(f"{path}: the response body is not UTF-8 JSON") from e
            if not isinstance(obj, dict):
                raise TransportError(f"{path}: the response body is JSON but not an object")
            return obj
        raise TransportError(f"{path}: transport failed {1 + len(self.backoff)} times: {err!r}")

    def version(self) -> str:
        return str(self._request("/api/version", None, 10.0).get("version"))

    def model_digest(self, model: str = MODEL) -> str | None:
        models = self._request("/api/tags", None, 10.0).get("models", [])
        if not isinstance(models, list):
            raise TransportError("/api/tags: 'models' is not a list")
        for m in models:
            if isinstance(m, dict) and (m.get("name") == model or m.get("model") == model):
                return m.get("digest")
        return None

    def chat(self, body: dict) -> dict:
        """One /api/chat call. A body without a "message" object is a server failure (TransportError), not a
        model reply, so it is never counted as an invalid answer."""
        t0 = time.perf_counter()
        o = self._request("/api/chat", body, self.timeout)
        if not isinstance(o.get("message"), dict):
            raise TransportError(f"/api/chat: the response has no message object: {json.dumps(o)[:300]}")
        o["_wall_s"] = time.perf_counter() - t0
        return o


def ask_crop(client: OllamaClient, image_bytes: bytes, before_call: Callable[[], None] | None = None) -> dict:
    """All attempts for one crop. before_call (the GPU guard) runs before every attempt and may raise RefusedError;
    the attempts of an interrupted crop are then not cached, so a rerun asks that crop again from attempt 1.
    Returns {pred, answered_on_attempt (1-based or None), attempts}."""
    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    attempts = []
    for k in range(1 + MAX_RETRIES):
        opts = attempt_options(k)
        if before_call is not None:
            before_call()
        o = client.chat(request_body(image_b64, opts))
        content = o["message"].get("content")
        state, why = parse_reply(content)
        attempts.append({"attempt": k + 1, "options": opts, "raw": content, "parse_error": why,
                         "done_reason": o.get("done_reason"), "eval_count": o.get("eval_count"),
                         "prompt_eval_count": o.get("prompt_eval_count"),
                         "total_duration_ns": o.get("total_duration"), "load_duration_ns": o.get("load_duration"),
                         "wall_s": round(o["_wall_s"], 4)})
        if state is not None:
            return {"pred": state, "answered_on_attempt": k + 1, "attempts": attempts}
    return {"pred": INVALID, "answered_on_attempt": None, "attempts": attempts}


# ------------------------------------------------------------------------------------------------ GPU guard
def parse_compute_apps(text: str) -> list[dict]:
    """Rows of `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`. The name may
    contain commas, so pid is the first field, memory the last, the name everything between."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("no running"):
            continue
        if line.count(",") < 2:
            rows.append({"pid": "", "name": line, "used_memory": ""})
        else:
            pid, rest = line.split(",", 1)
            name, mem = rest.rsplit(",", 1)
            rows.append({"pid": pid.strip(), "name": name.strip(), "used_memory": mem.strip()})
    return rows


def classify_process(name: str, allow: Sequence[str] = ()) -> str:
    """'ollama', 'desktop' or 'block' (rule in the module docstring). GPU-job prefixes are tested FIRST and Ollama is
    recognised by its file name only, so e.g. ...\\ollama-bench\\venv\\python.exe or D:\\ollama_models\\brush_app.exe
    block."""
    low = name.strip().lower()
    base = ntpath.basename(low.replace("/", "\\"))
    if base.startswith(GPU_JOB_PREFIXES):
        return "block"
    if base.startswith("ollama"):
        return "ollama"
    if base in DESKTOP_EXES or base in {a.lower() for a in allow} or low.startswith(DESKTOP_DIRS):
        return "desktop"
    return "block"


def gpu_check(nvidia_smi: str = "nvidia-smi", allow: Sequence[str] = ()) -> dict:
    """Runs nvidia-smi and classifies every compute process. Result: {ok, processes, blocking, error}.
    The output is read as bytes and decoded as UTF-8 with replacement: text=True would decode with the console code
    page (cp1254 here), which cannot decode some bytes (e.g. 0x9E in UTF-8 'S-cedilla') and then loses all output.
    Any failure fails closed (ok False with the error)."""
    cmd = [nvidia_smi, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return {"ok": False, "processes": [], "blocking": [], "error": f"nvidia-smi failed: {e!r}"}
    if r.returncode != 0:
        err = (r.stderr or b"").decode("utf-8", "replace").strip()[:300]
        return {"ok": False, "processes": [], "blocking": [], "error": f"nvidia-smi exit {r.returncode}: {err}"}
    try:
        procs = parse_compute_apps((r.stdout or b"").decode("utf-8", "replace"))
        for p in procs:
            p["class"] = classify_process(p["name"], allow)
    except Exception as e:                      # noqa: BLE001  (unparsable output fails closed)
        return {"ok": False, "processes": [], "blocking": [], "error": f"nvidia-smi output not parsed: {e!r}"}
    blocking = [p for p in procs if p["class"] == "block"]
    return {"ok": not blocking, "processes": procs, "blocking": blocking, "error": None}


def _gpu_signature(chk: dict) -> tuple:
    """What a GPU-check result says, without PIDs' memory figures: ok, error and the sorted (pid, name, class)."""
    return (bool(chk.get("ok")), chk.get("error"),
            tuple(sorted((str(p.get("pid")), str(p.get("name")), str(p.get("class")))
                         for p in chk.get("processes", []))))


class GpuGuard:
    """Runs the GPU check before every real call (protocol rule 7: never call Ollama while a GPU job runs).
    `first` is the first result (logged in full); `changes` keeps each later result whose signature differs from the
    previous one (at most MAX_GPU_CHANGES_LOGGED, with the total in `n_changes`). A failing check raises
    RefusedError, so no call is made after it."""

    def __init__(self, checker: Callable[[], dict]):
        self.checker = checker
        self.first: dict | None = None
        self.n_checks = 0
        self.n_changes = 0
        self.changes: list[dict] = []
        self._last: tuple | None = None
        self.calls_before = 0                    # real calls made before the current check

    def __call__(self) -> None:
        chk = self.checker()
        self.n_checks += 1
        sig = _gpu_signature(chk)
        if self.first is None:
            self.first = chk
        elif sig != self._last:
            self.n_changes += 1
            if len(self.changes) < MAX_GPU_CHANGES_LOGGED:
                self.changes.append({"after_calls": self.calls_before, "time": now(), "result": chk})
        self._last = sig
        if not chk.get("ok"):
            raise RefusedError(f"GPU check refused after {self.calls_before} calls: " + (chk.get("error") or (
                "compute processes " + ", ".join(f"{p['pid']} {p['name']}" for p in chk.get("blocking", [])))))
        self.calls_before += 1                   # the call this check allowed is about to be made


# ------------------------------------------------------------------------------------------------ cache
class CallCache:
    """Append-only JSONL cache keyed by (model digest, prompt sha256, crop sha256). See the module docstring."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.records: dict[tuple, dict] = {}
        self.duplicates = 0
        self.events: list[str] = []
        self._load()

    @staticmethod
    def key_of(rec: dict) -> tuple:
        k = rec["key"]
        return (k["model_digest"], k["prompt_sha256"], k["crop_sha256"])

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        if not data:
            return
        lines = data.split(b"\n")
        trailing_newline = data.endswith(b"\n")
        if trailing_newline:
            lines = lines[:-1]                 # the empty piece after the final newline
        parsed = []
        for i, line in enumerate(lines):
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(lines) - 1:
                    self._cut_torn_tail(data, line, trailing_newline)
                    break
                raise InputError(f"{self.path}: line {i + 1} is not JSON (corruption in the middle of the cache)")
        else:
            if not trailing_newline:            # complete last record whose newline was lost: add it
                with open(self.path, "ab") as f:
                    f.write(b"\n")
                    f.flush()
                    os.fsync(f.fileno())
                self.events.append("added the missing newline after the last record")
        for rec in parsed:
            key = self.key_of(rec)
            if rec.get("config_sha256") != CONFIG_SHA256:
                raise InputError(f"{self.path}: a record of crop {key[2]} has config {rec.get('config_sha256')}, "
                                 f"not this script's {CONFIG_SHA256}")
            if key in self.records:
                self.duplicates += 1           # the first record of a key wins
                continue
            self.records[key] = rec

    def _cut_torn_tail(self, data: bytes, fragment: bytes, trailing_newline: bool) -> None:
        cut = len(data) - len(fragment) - (1 if trailing_newline else 0)
        n = 0
        while self.path.with_name(f"{self.path.name}.torn.{n}").exists():
            n += 1
        side = self.path.with_name(f"{self.path.name}.torn.{n}")
        atomic_write_bytes(side, data[cut:])
        with open(self.path, "r+b") as f:
            f.truncate(cut)
            f.flush()
            os.fsync(f.fileno())
        self.events.append(f"moved a torn last line ({len(data) - cut} bytes) to {side.name}")

    def get(self, key: tuple) -> dict | None:
        return self.records.get(key)

    def append(self, rec: dict) -> None:
        line = (json.dumps(rec, ensure_ascii=True, sort_keys=True) + "\n").encode("ascii")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self.records.setdefault(self.key_of(rec), rec)


# ------------------------------------------------------------------------------------------------ manifest and CSV
def resolve(path_text: str) -> Path:
    p = Path(path_text)
    return p if p.is_absolute() else ROOT / p


def read_manifest(path: Path, variant: str) -> tuple[list[dict], str]:
    """(rows of the requested variant in file order, sha256 of the manifest bytes). The file is read ONCE and the
    hash is of the very bytes parsed, so a concurrent rewrite (real_frames.write_crops adding the other variant)
    cannot make the logged hash differ from the input used. Crop bytes are checked later by load_crop."""
    if variant not in VARIANTS:
        raise InputError(f"variant {variant!r}: must be one of {VARIANTS}")
    try:
        data = Path(path).read_bytes()
        text = data.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise InputError(f"{path}: cannot read the manifest: {e}") from e
    reader = csv.DictReader(io.StringIO(text, newline=""))
    missing = [c for c in ("crop_id", "variant", "crop_path", "sha256") if c not in (reader.fieldnames or [])]
    if missing:
        raise InputError(f"{path}: missing columns {missing}")
    rows = [r for r in reader if r["variant"] == variant]
    if not rows:
        raise InputError(f"{path}: no row with variant {variant!r}")
    seen = set()
    for r in rows:
        cid = r["crop_id"]
        if cid in seen:
            raise InputError(f"{path}: crop_id {cid!r} appears twice")
        if not cid.startswith(variant + "_"):
            raise InputError(f"{path}: crop_id {cid!r} does not start with {variant + '_'!r}")
        seen.add(cid)
    return rows, sha256_bytes(data)


def load_crop(row: dict) -> bytes:
    """The crop file bytes, checked: sha256 equal to the manifest's, JPEG header 576x768 (no pixel decoded)."""
    from PIL import Image

    p = resolve(row["crop_path"])
    if not p.is_file():
        raise InputError(f"{row['crop_id']}: crop file {p} not found")
    data = p.read_bytes()
    if sha256_bytes(data) != row["sha256"].strip().lower():
        raise InputError(f"{row['crop_id']}: sha256 of {p} differs from the manifest")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, size = im.format, im.size
    except Exception as e:                      # noqa: BLE001  (any header failure is a bad crop)
        raise InputError(f"{row['crop_id']}: {p} is not a readable image: {e}") from e
    if fmt != "JPEG" or size != CROP_SIZE:
        raise InputError(f"{row['crop_id']}: {p} is {fmt} {size}, not JPEG {CROP_SIZE}")
    return data


def one_hot(pred: str) -> list[str]:
    return ["1.0" if pred == c else "0.0" for c in CLASSES]


def preds_csv_bytes(rows: list[dict], preds: dict[str, str]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(PRED_FIELDS)
    for r in rows:
        pred = preds[r["crop_id"]]
        w.writerow([r["crop_id"], MODEL_COLUMN, SEED_COLUMN, pred, *one_hot(pred)])
    return buf.getvalue().encode("utf-8")


def read_preds_csv(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["crop_id"]: r["pred"] for r in csv.DictReader(f)}


def variant_agreement(mine: dict[str, str], variant: str, other_csv: Path) -> dict | None:
    """Label-free agreement with the other variant's predictions, matched by crop_id with the prefix swapped."""
    if not other_csv.is_file():
        return None
    other_variant = other_csv.parent.name
    theirs = read_preds_csv(other_csv)
    pairs = [(p, theirs.get(other_variant + cid[len(variant):])) for cid, p in mine.items()]
    pairs = [(a, b) for a, b in pairs if b is not None]
    agree = sum(a == b for a, b in pairs)
    return {"other_csv": str(other_csv), "other_sha256": sha256_file(other_csv), "matched": len(pairs),
            "agree": agree, "share": (agree / len(pairs)) if pairs else None}


def _quantiles(xs: list[float]) -> dict | None:
    if not xs:
        return None
    s = sorted(xs)

    def q(p):
        i = (len(s) - 1) * p
        lo = int(i)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (i - lo)
    return {"n": len(s), "mean": sum(s) / len(s), "p50": q(0.5), "p90": q(0.9), "max": s[-1]}


# ------------------------------------------------------------------------------------------------ freeze helpers
def _side_path(path: Path, tag: str) -> Path:
    """<path>.<tag>.<timestamp>[.<n>], not yet existing."""
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    side = path.with_name(f"{path.name}.{tag}.{stamp}")
    n = 1
    while side.exists():
        side = path.with_name(f"{path.name}.{tag}.{stamp}.{n}")
        n += 1
    return side


def _append_history(log_path: Path) -> str | None:
    """Appends the existing run log (one JSON line) to run_<variant>.history.jsonl, fsynced, before it is replaced.
    Returns the history path, or None when there was no old log."""
    if not log_path.is_file():
        return None
    old = log_path.read_bytes()
    try:
        line = json.dumps(json.loads(old), ensure_ascii=True, sort_keys=True)
    except ValueError:                           # keep even an unreadable old log, as text
        line = json.dumps({"unparsed_old_log": old.decode("utf-8", "replace")}, ensure_ascii=True)
    hist = log_path.with_name(log_path.stem + ".history.jsonl")
    with open(hist, "ab") as f:
        f.write((line + "\n").encode("ascii"))
        f.flush()
        os.fsync(f.fileno())
    return str(hist)


# ------------------------------------------------------------------------------------------------ run
def run(manifest: Path, variant: str, *, host: str = DEFAULT_HOST, out_root: Path = OUT, limit: int = 0,
        force_gpu_check_off: bool = False, gpu_allow: Sequence[str] = (), nvidia_smi: str = "nvidia-smi",
        gpu_checker: Callable[[], dict] | None = None, replace_frozen: bool = False,
        client: OllamaClient | None = None, say: Callable[[str], None] = print) -> dict:
    """Asks the VLM for every crop of the variant (cache first) and writes the CSV and the run log.
    Returns the run log. Raises InputError, TransportError or RefusedError (see the exit codes)."""
    t_start = time.perf_counter()
    started = now()
    manifest = Path(manifest)
    out_root = Path(out_root)
    client = client or OllamaClient(host)
    guard = GpuGuard(gpu_checker or (lambda: gpu_check(nvidia_smi, gpu_allow)))

    rows, manifest_sha = read_manifest(manifest, variant)
    if limit:
        rows = rows[:limit]
    crops = {r["crop_id"]: load_crop(r) for r in rows}
    crop_sha = {cid: sha256_bytes(b) for cid, b in crops.items()}

    frozen = not limit                           # smoke outputs under dev/ are not predictions
    if limit:
        dest = out_root / "dev" / "vlm_smoke" / variant
        csv_path, log_path = dest / f"{MODEL_COLUMN}_seed{SEED_COLUMN}.csv", dest / f"run_{variant}.json"
    else:
        csv_path = out_root / "preds" / variant / f"{MODEL_COLUMN}_seed{SEED_COLUMN}.csv"
        log_path = out_root / "vlm" / f"run_{variant}.json"
    cache = CallCache(out_root / "vlm" / "calls.jsonl")
    for e in cache.events:
        say("cache: " + e)

    version = client.version()
    digest = client.model_digest(MODEL)
    if not digest:
        raise RefusedError(f"model {MODEL} is not listed by {client.host}/api/tags")
    say(f"ollama {version}, {MODEL} digest {digest}, prompt sha256 {PROMPT_SHA256}")

    def key(cid):
        return (digest, PROMPT_SHA256, crop_sha[cid])

    todo = []                                    # unique crop hashes not cached, in manifest order
    for r in rows:
        k = key(r["crop_id"])
        if cache.get(k) is None and k not in todo:
            todo.append(k)
    sha_to_bytes = {crop_sha[cid]: b for cid, b in crops.items()}
    say(f"{len(rows)} rows, {len(sha_to_bytes)} unique crops, {len(todo)} to ask")

    if frozen and todo and csv_path.exists() and not replace_frozen:
        raise RefusedError(f"{csv_path} is frozen (sha256 {sha256_file(csv_path)}) but {len(todo)} crops are not "
                           f"cached under the current key (model digest {digest}, prompt {PROMPT_SHA256}): their "
                           f"answers would be new. Nothing was asked. Use --replace-frozen for a recorded deviation.")

    walls = []
    before_call = None if force_gpu_check_off else guard
    for i, k in enumerate(todo):
        t0 = time.perf_counter()
        ans = ask_crop(client, sha_to_bytes[k[2]], before_call)
        walls.append(time.perf_counter() - t0)
        cache.append({"key": {"model_digest": k[0], "prompt_sha256": k[1], "crop_sha256": k[2]},
                      "config_sha256": CONFIG_SHA256, "model": MODEL, "ollama_version": version,
                      "script_sha256": SCRIPT_SHA256, "time": now(), **ans})
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            say(f"  asked {i + 1}/{len(todo)}")

    preds, answered_on, used = {}, {}, {}
    prov_version: dict[str, int] = {}
    prov_script: dict[str, int] = {}
    for r in rows:
        k = key(r["crop_id"])
        rec = cache.get(k)
        preds[r["crop_id"]] = rec["pred"]
        a = str(rec["answered_on_attempt"] or "never")
        answered_on[a] = answered_on.get(a, 0) + 1
        if k not in used:                        # provenance per unique cache record behind the CSV
            used[k] = True
            v, s = str(rec.get("ollama_version")), str(rec.get("script_sha256"))
            prov_version[v] = prov_version.get(v, 0) + 1
            prov_script[s] = prov_script.get(s, 0) + 1
    data = preds_csv_bytes(rows, preds)

    freeze: dict = {"applies": frozen, "action": "new"}
    if csv_path.exists():
        old = csv_path.read_bytes()
        if old == data:
            freeze["action"] = "identical"
        elif not frozen:
            freeze["action"] = "overwrote smoke output"
        elif not replace_frozen:
            raise RefusedError(f"{csv_path} is frozen: its sha256 {sha256_bytes(old)} differs from the new CSV's "
                               f"{sha256_bytes(data)}. Nothing was written (the answers are cached). Use "
                               f"--replace-frozen for a recorded deviation.")
        else:
            moved = {"csv_from": str(csv_path), "csv_sha256": sha256_bytes(old)}
            side = _side_path(csv_path, "replaced")
            os.replace(csv_path, side)
            moved["csv_to"] = str(side)
            if log_path.is_file():
                lside = _side_path(log_path, "replaced")
                moved.update({"log_from": str(log_path), "log_sha256": sha256_file(log_path), "log_to": str(lside)})
                os.replace(log_path, lside)
            freeze.update({"action": "replaced (--replace-frozen)", "moved": moved})
            say(f"--replace-frozen: moved the old CSV to {side}")
    atomic_write_bytes(csv_path, data)

    counts = {c: 0 for c in (*CLASSES, INVALID)}
    for p in preds.values():
        counts[p] += 1
    other = VARIANTS[1 - VARIANTS.index(variant)]
    gpu_log = {"skipped": True, "reason": "--force-gpu-check-off"} if force_gpu_check_off else (
        guard.first if guard.first is not None else {"skipped": True, "reason": "every crop cached; no call"})
    log = {
        "script": "scripts/cmp728/vlm_baseline.py", "script_sha256": SCRIPT_SHA256, "started": started,
        "finished": now(), "python": platform.python_version(),
        "manifest": str(manifest), "manifest_sha256": manifest_sha, "variant": variant, "limit": limit,
        "host": client.host, "ollama_version": version, "model": MODEL, "model_digest": digest,
        "prompt": PROMPT, "prompt_sha256": PROMPT_SHA256, "schema": SCHEMA,
        "options_first": attempt_options(0), "options_retries": [attempt_options(k) for k in range(1, 1 + MAX_RETRIES)],
        "keep_alive": KEEP_ALIVE, "config_sha256": CONFIG_SHA256,
        "gpu_check": gpu_log, "gpu_checks": guard.n_checks, "gpu_check_changes": guard.changes,
        "gpu_check_changes_total": guard.n_changes,
        "counts": {"rows": len(rows), "unique_crops": len(sha_to_bytes), "called": len(todo),
                   "from_cache": len(sha_to_bytes) - len(todo), "pred": counts, "answered_on_attempt": answered_on,
                   "cache_duplicates": cache.duplicates},
        "csv_provenance": {"ollama_version": prov_version, "script_sha256": prov_script},
        "cache_events": cache.events,
        "timing": {"wall_total_s": round(time.perf_counter() - t_start, 3), "per_called_crop_s": _quantiles(walls)},
        "preds_csv": str(csv_path), "preds_csv_sha256": sha256_bytes(data), "freeze": freeze,
        "cache": str(cache.path), "cache_sha256": sha256_file(cache.path) if cache.path.exists() else None,
        "agreement_with_other_variant": None if limit else variant_agreement(
            preds, variant, out_root / "preds" / other / f"{MODEL_COLUMN}_seed{SEED_COLUMN}.csv"),
    }
    log["previous_log_history"] = _append_history(log_path)
    atomic_write_json(log_path, log)
    say(f"wrote {csv_path} and {log_path}; preds {counts}")
    return log


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CMP 728 VLM baseline (protocol D9)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--out-root", default=str(OUT))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N rows; outputs under dev/vlm_smoke/")
    ap.add_argument("--force-gpu-check-off", action="store_true")
    ap.add_argument("--gpu-allow", action="append", default=[], help="an extra allowed process file name")
    ap.add_argument("--nvidia-smi", default="nvidia-smi")
    ap.add_argument("--replace-frozen", action="store_true",
                    help="deviation only: replace a frozen preds CSV whose bytes would change (old one kept aside)")
    a = ap.parse_args(argv)
    try:
        run(resolve(a.manifest), a.variant, host=a.host, out_root=resolve(a.out_root), limit=a.limit,
            force_gpu_check_off=a.force_gpu_check_off, gpu_allow=a.gpu_allow, nvidia_smi=a.nvidia_smi,
            replace_frozen=a.replace_frozen)
    except InputError as e:
        print("input error:", e, file=sys.stderr)
        return 1
    except TransportError as e:
        print("transport error (no CSV written; cached answers kept):", e, file=sys.stderr)
        return 2
    except RefusedError as e:
        print("refused:", e, file=sys.stderr)
        return 3
    except Exception:                            # noqa: BLE001  (never exit 1 = 'bad input' for a bug or the unforeseen)
        traceback.print_exc()
        print("unexpected error (no CSV written unless the traceback is after the CSV write; cached answers kept)",
              file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
