"""test_vlm_baseline.py -- tests of scripts/cmp728/vlm_baseline.py against a mock Ollama server. Plain asserts.

Run (CPU only):  CUDA_VISIBLE_DEVICES=-1 python -B scripts/cmp728/test_vlm_baseline.py
Exits 0 when every test passes, 1 otherwise.

The real Ollama server is never called: every request goes to a mock http.server in a background thread on a free
port chosen by the OS (asserted to be neither 11434 nor 8774); the proxy test starts a second mock as the proxy and
runs the client in a fresh subprocess. The GPU check is replaced by a stub, except in the parser/classifier tests
(canned nvidia-smi text) and test_gpu_check_subprocess (a .bat stub in the throwaway folder that prints canned
bytes; the real nvidia-smi is not run). Crops are synthetic noise JPEGs (576x768) made here; no real image is read.
Files go to throwaway folders under work/out/cmp728/dev/, each removed when its test ends.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = ROOT / "work" / "out" / "cmp728" / "dev"
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
import vlm_baseline as V  # noqa: E402

DIGEST = "a" * 64
VERSION = "0.40.16-mock"
GPU_OK = {"ok": True, "processes": [], "blocking": [], "error": None}


# ------------------------------------------------------------------------------------------------ mock server
class Mock:
    """Canned replies by crop sha256. Behaviours: ('valid', state), ('retry', n_bad, state) = n_bad unparsable
    replies then the state, ('never',) = always unparsable, ('fence', state) = a valid object in a code fence
    (must not parse), ('http500',) = an error status; transport-level bodies with status 200: ('raw', bytes) = that
    body as is (not JSON, bad UTF-8, a JSON list, an object without "message"), ('cut',) = a body shorter than its
    Content-Length, then the connection closes (http.client.IncompleteRead)."""

    def __init__(self):
        self.behaviour: dict[str, tuple] = {}
        self.chat_bodies: list[dict] = []
        self.paths: list[str] = []
        self.lock = threading.Lock()
        self.tags_models = [{"name": V.MODEL, "model": V.MODEL, "digest": DIGEST}]

    def reply(self, body: dict) -> tuple[int, dict]:
        img = base64.b64decode(body["messages"][0]["images"][0])
        sha = hashlib.sha256(img).hexdigest()
        with self.lock:
            n_before = sum(1 for b in self.chat_bodies[:-1]
                           if hashlib.sha256(base64.b64decode(b["messages"][0]["images"][0])).hexdigest() == sha)
        beh = self.behaviour.get(sha, ("valid", "concrete"))
        if beh[0] == "http500":
            return 500, {"error": "runner crashed"}
        if beh[0] in ("raw", "cut"):
            return 200, beh
        if beh[0] == "valid":
            content = json.dumps({"state": beh[1]})
        elif beh[0] == "retry":
            content = '{"state": "conc' if n_before < beh[1] else json.dumps({"state": beh[2]})
        elif beh[0] == "fence":
            content = "```json\n" + json.dumps({"state": beh[1]}) + "\n```"
        else:
            content = '{"state": "cast"}' if n_before % 2 else "not json at all"
        return 200, {"model": V.MODEL, "message": {"role": "assistant", "content": content}, "done": True,
                     "done_reason": "stop", "total_duration": 1_000_000, "load_duration": 10, "eval_count": 7,
                     "prompt_eval_count": 400}


def start_mock(mock: Mock):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            if isinstance(obj, tuple) and obj[0] == "cut":
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "1000")
                self.end_headers()
                self.wfile.write(b'{"model": "qwen')
                self.wfile.flush()
                self.close_connection = True
                return
            data = obj[1] if isinstance(obj, tuple) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            mock.paths.append(self.path)
            if self.path == "/api/version":
                self._send(200, {"version": VERSION})
            elif self.path == "/api/tags":
                self._send(200, {"models": mock.tags_models})
            else:
                self._send(404, {"error": "no"})

        def do_POST(self):
            mock.paths.append(self.path)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with mock.lock:
                mock.chat_bodies.append(body)
            code, obj = mock.reply(body)
            self._send(code, obj)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    assert port not in (11434, 8774), port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


# ------------------------------------------------------------------------------------------------ fixtures
def make_jpeg(path: Path, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (768, 576, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    data = buf.getvalue()
    path.write_bytes(data)
    return data


def make_manifest(tmp: Path, specs, relative: bool = False) -> tuple[Path, dict]:
    """specs: list of (crop_id, variant, image seed). Same seed = same bytes. Returns (manifest, crop_id -> bytes).
    relative=True writes crop_path relative to the project root (as real manifests do; tmp is under dev/)."""
    img_dir = tmp / "crops"
    img_dir.mkdir(exist_ok=True)
    rows, blobs = [], {}
    for cid, variant, seed in specs:
        p = img_dir / f"{cid}.jpg"
        data = make_jpeg(p, seed)
        blobs[cid] = data
        rows.append({"crop_id": cid, "variant": variant, "floor": "Kat_2", "tour": "0", "column_id": cid[-8:],
                     "crop_path": p.relative_to(ROOT).as_posix() if relative else str(p),
                     "sha256": hashlib.sha256(data).hexdigest()})
    man = tmp / "crops_manifest.csv"
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return man, blobs


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(man, variant, host, out, **kw):
    kw.setdefault("gpu_checker", lambda: GPU_OK)
    return V.run(man, variant, host=host, out_root=out, say=lambda s: None, **kw)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def raises(exc, fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


# ------------------------------------------------------------------------------------------------ tests
SPEC_PROMPT = (       # the D9 task text, verbatim; any edit to vlm_baseline.PROMPT must fail here
    "This image is a crop from a photo taken on a reinforced-concrete building construction site. The structural "
    "element in the centre of the crop is a column or a short concrete wall. What is its construction state?\n"
    "- starter_bars: only steel reinforcing bars stick up from the floor; there is no concrete column and no "
    "formwork yet.\n"
    "- formwork: the element is enclosed in formwork panels (plywood, timber or steel), so its concrete surface is "
    "not visible.\n"
    "- concrete: the formwork has been removed and the bare cast concrete surface of the element is visible.\n"
    "Answer with JSON: {\"state\": \"starter_bars\" | \"formwork\" | \"concrete\"}."
)
PINNED_PROMPT_SHA256 = "6d5058f5efaabeed9327b7fb3924a88f46c57f94d5c9d3c51c757f7d308e8aea"
PINNED_CONFIG_SHA256 = "d097d9611340b8b00be3b0b07a56ee46b8b134dfcf37f897a8b066b94b7df392"   # rule 5 / D12


def test_prompt_and_options(tmp):
    assert V.PROMPT == SPEC_PROMPT
    assert V.PROMPT_SHA256 == PINNED_PROMPT_SHA256 == hashlib.sha256(SPEC_PROMPT.encode("utf-8")).hexdigest()
    assert V.CONFIG_SHA256 == PINNED_CONFIG_SHA256, V.CONFIG_SHA256
    assert V.SCHEMA == {"type": "object", "properties": {"state": {"type": "string",
                        "enum": ["starter_bars", "formwork", "concrete"]}}, "required": ["state"]}
    assert V.attempt_options(0) == {"temperature": 0.0, "seed": 20261011, "num_ctx": 8192, "num_predict": 64}
    for k in (1, 2, 3):
        assert V.attempt_options(k) == {"temperature": 0.3, "seed": 20261011 + k, "num_ctx": 8192, "num_predict": 64}
    assert V.parse_reply('{"state": "formwork"}') == ("formwork", None)
    assert V.parse_reply(' {"state": "concrete", "x": 1}\n')[0] == "concrete"
    for bad in ('{"state": "cast"}', "[1]", "nope", '```json\n{"state": "concrete"}\n```', None, '{"s": 1}'):
        assert V.parse_reply(bad)[0] is None, bad


def test_host_guard(tmp):
    assert raises(V.RefusedError, V.OllamaClient, "http://127.0.0.1:8774")
    assert raises(V.RefusedError, V.OllamaClient, "http://example.com:11434")
    assert raises(V.RefusedError, V.OllamaClient, "https://127.0.0.1:11434")
    assert V.OllamaClient("http://127.0.0.1:11434/").host == "http://127.0.0.1:11434"   # constructing makes no call


def test_valid_retry_invalid_and_bodies(tmp):
    mock = Mock()
    srv, host = start_mock(mock)
    try:
        man, blobs = make_manifest(tmp, [("noise_2d_S9001_tour0", "noise", 1), ("noise_2d_S9002_tour0", "noise", 2),
                                         ("noise_2d_S9003_tour0", "noise", 3), ("noise_2d_S9004_tour0", "noise", 4),
                                         ("noise_2d_S9005_tour0", "noise", 1),      # same bytes as S9001
                                         ("zero_2d_S9001_tour0", "zero", 9)])
        mock.behaviour[sha(blobs["noise_2d_S9001_tour0"])] = ("valid", "formwork")
        mock.behaviour[sha(blobs["noise_2d_S9002_tour0"])] = ("retry", 2, "starter_bars")
        mock.behaviour[sha(blobs["noise_2d_S9003_tour0"])] = ("never",)
        mock.behaviour[sha(blobs["noise_2d_S9004_tour0"])] = ("fence", "concrete")
        out = tmp / "out"
        log = run(man, "noise", host, out)

        # calls: S9001 1, S9002 3 (2 bad + 1), S9003 4, S9004 4; S9005 shares S9001's bytes; zero rows skipped
        assert len(mock.chat_bodies) == 1 + 3 + 4 + 4, len(mock.chat_bodies)
        assert "/api/version" in mock.paths and "/api/tags" in mock.paths
        by_crop: dict[str, list] = {}
        for b in mock.chat_bodies:
            assert set(b) == {"model", "stream", "format", "options", "keep_alive", "messages"}, set(b)
            assert b["model"] == "qwen2.5vl:7b" and b["stream"] is False and b["keep_alive"] == "30m"
            assert b["format"] == V.SCHEMA
            assert len(b["messages"]) == 1
            m = b["messages"][0]
            assert m["role"] == "user" and m["content"] == V.PROMPT and len(m["images"]) == 1
            by_crop.setdefault(sha(base64.b64decode(m["images"][0])), []).append(b)
        for cid in ("noise_2d_S9001_tour0", "noise_2d_S9002_tour0", "noise_2d_S9003_tour0"):
            bodies = by_crop[sha(blobs[cid])]
            assert bodies[0]["messages"][0]["images"][0] == base64.b64encode(blobs[cid]).decode("ascii")
            assert base64.b64decode(bodies[0]["messages"][0]["images"][0]) == Path(
                tmp / "crops" / f"{cid}.jpg").read_bytes()
            for k, b in enumerate(bodies):
                assert b["options"] == V.attempt_options(k), (cid, k, b["options"])
        assert sha(blobs["zero_2d_S9001_tour0"]) not in by_crop

        # CSV
        csv_path = out / "preds" / "noise" / "vlm_qwen25vl7b_seed0.csv"
        text = csv_path.read_text(encoding="utf-8")
        assert text.splitlines()[0] == "crop_id,model,seed,pred,p_starter_bars,p_formwork,p_concrete"
        rows = read_csv(csv_path)
        assert [r["crop_id"] for r in rows] == ["noise_2d_S9001_tour0", "noise_2d_S9002_tour0",
                                                "noise_2d_S9003_tour0", "noise_2d_S9004_tour0", "noise_2d_S9005_tour0"]
        want = {"noise_2d_S9001_tour0": ("formwork", "0.0", "1.0", "0.0"),
                "noise_2d_S9002_tour0": ("starter_bars", "1.0", "0.0", "0.0"),
                "noise_2d_S9003_tour0": ("invalid", "0.0", "0.0", "0.0"),
                "noise_2d_S9004_tour0": ("invalid", "0.0", "0.0", "0.0"),
                "noise_2d_S9005_tour0": ("formwork", "0.0", "1.0", "0.0")}
        for r in rows:
            assert r["model"] == "vlm_qwen25vl7b" and r["seed"] == "0"
            assert (r["pred"], r["p_starter_bars"], r["p_formwork"], r["p_concrete"]) == want[r["crop_id"]], r
        runs, notes = S.read_predictions(out / "preds" / "noise")
        assert list(runs) == [("vlm_qwen25vl7b", 0)] and not notes, (runs, notes)

        # run log
        rl = json.loads((out / "vlm" / "run_noise.json").read_text(encoding="utf-8"))
        assert rl == log
        assert rl["prompt_sha256"] == V.PROMPT_SHA256 and rl["model_digest"] == DIGEST
        assert rl["ollama_version"] == VERSION
        assert rl["counts"]["rows"] == 5 and rl["counts"]["unique_crops"] == 4 and rl["counts"]["called"] == 4
        assert rl["counts"]["pred"] == {"starter_bars": 1, "formwork": 2, "concrete": 0, "invalid": 2}
        assert rl["counts"]["answered_on_attempt"] == {"1": 2, "3": 1, "never": 2}
        assert rl["gpu_checks"] == len(mock.chat_bodies) == 12          # a GPU check before every call, retries too
        assert rl["gpu_check"] == GPU_OK and rl["gpu_check_changes"] == []
        assert rl["csv_provenance"] == {"ollama_version": {VERSION: 4}, "script_sha256": {V.SCRIPT_SHA256: 4}}
        assert rl["freeze"]["action"] == "new" and rl["previous_log_history"] is None
        assert rl["preds_csv_sha256"] == sha(csv_path.read_bytes())
        assert rl["manifest_sha256"] == sha(man.read_bytes())
        assert rl["script_sha256"] == sha((HERE / "vlm_baseline.py").read_bytes())
        assert rl["cache_sha256"] == sha((out / "vlm" / "calls.jsonl").read_bytes())

        # cache records
        recs = [json.loads(x) for x in (out / "vlm" / "calls.jsonl").read_text().splitlines()]
        assert len(recs) == 4
        for r in recs:
            assert r["key"]["model_digest"] == DIGEST and r["key"]["prompt_sha256"] == V.PROMPT_SHA256
            assert r["config_sha256"] == V.CONFIG_SHA256
        never = [r for r in recs if r["key"]["crop_sha256"] == sha(blobs["noise_2d_S9003_tour0"])][0]
        assert never["pred"] == "invalid" and len(never["attempts"]) == 4 and never["answered_on_attempt"] is None

        # resume: a second run makes no chat call and writes the same CSV
        n = len(mock.chat_bodies)
        csv_before = csv_path.read_bytes()
        log2 = run(man, "noise", host, out, gpu_checker=lambda: (_ for _ in ()).throw(AssertionError("no check")))
        assert len(mock.chat_bodies) == n
        assert csv_path.read_bytes() == csv_before
        assert log2["counts"]["called"] == 0 and log2["counts"]["from_cache"] == 4
        assert log2["gpu_check"]["skipped"] is True and log2["freeze"]["action"] == "identical"
        # the first run's log (the one that made the calls) is kept in the history, not lost
        hist = out / "vlm" / "run_noise.history.jsonl"
        assert log2["previous_log_history"] == str(hist)
        assert [json.loads(x) for x in hist.read_text().splitlines()] == [log]

        # zero variant: one new crop only; agreement with the noise CSV is reported
        log3 = run(man, "zero", host, out)
        assert len(mock.chat_bodies) == n + 1
        ag = log3["agreement_with_other_variant"]
        assert ag["matched"] == 1 and ag["agree"] == 0, ag      # zero S9001 'concrete' vs noise S9001 'formwork'

        # a new model digest means new keys; the zero CSV is frozen, so the run refuses BEFORE asking anything
        zcsv = out / "preds" / "zero" / "vlm_qwen25vl7b_seed0.csv"
        zlog = out / "vlm" / "run_zero.json"
        z_before, zlog_before = zcsv.read_bytes(), zlog.read_bytes()
        mock.tags_models = [{"name": V.MODEL, "model": V.MODEL, "digest": "b" * 64}]
        assert raises(V.RefusedError, run, man, "zero", host, out)
        assert len(mock.chat_bodies) == n + 1 and zcsv.read_bytes() == z_before and zlog.read_bytes() == zlog_before
        # --replace-frozen: asked again; the answer differs, so the old CSV and log are moved aside and recorded
        mock.behaviour[sha(blobs["zero_2d_S9001_tour0"])] = ("valid", "formwork")
        log4 = run(man, "zero", host, out, replace_frozen=True)
        assert log4["counts"]["called"] == 1 and len(mock.chat_bodies) == n + 2
        mv = log4["freeze"]["moved"]
        assert log4["freeze"]["action"].startswith("replaced")
        assert Path(mv["csv_to"]).read_bytes() == z_before and mv["csv_sha256"] == sha(z_before)
        assert Path(mv["csv_to"]).name.startswith("vlm_qwen25vl7b_seed0.csv.replaced.")
        assert Path(mv["log_to"]).read_bytes() == zlog_before
        assert read_csv(zcsv)[0]["pred"] == "formwork"

        # a frozen CSV whose bytes would change with no new call (a row dropped from the manifest) is refused too
        rows_m = [r for r in read_csv(man) if r["crop_id"] != "noise_2d_S9005_tour0"]
        with open(man, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_m[0]))
            w.writeheader()
            w.writerows(rows_m)
        mock.tags_models = [{"name": V.MODEL, "model": V.MODEL, "digest": DIGEST}]
        assert raises(V.RefusedError, run, man, "noise", host, out)
        assert csv_path.read_bytes() == csv_before
    finally:
        srv.shutdown()
        srv.server_close()


def test_torn_line_and_corruption(tmp):
    mock = Mock()
    srv, host = start_mock(mock)
    try:
        man, blobs = make_manifest(tmp, [("noise_1d_S9001_tour1", "noise", 11), ("noise_1d_S9002_tour1", "noise", 12)])
        out = tmp / "out"
        run(man, "noise", host, out)
        cache = out / "vlm" / "calls.jsonl"
        good = cache.read_bytes()
        assert len(mock.chat_bodies) == 2
        # torn tail without newline
        cache.write_bytes(good + b'{"key": {"model_dig')
        log = run(man, "noise", host, out)
        assert len(mock.chat_bodies) == 2 and log["counts"]["called"] == 0
        assert cache.read_bytes() == good, "torn tail not cut"
        assert (out / "vlm" / "calls.jsonl.torn.0").read_bytes() == b'{"key": {"model_dig'
        assert any("torn" in e for e in log["cache_events"])
        # a torn record: cut the last full record in half; that crop is asked again and appended cleanly. The CSV
        # exists (frozen), so the uncached crop is refused early unless --replace-frozen; the same answer gives
        # identical bytes, so nothing is moved aside.
        lines = good.split(b"\n")
        cache.write_bytes(lines[0] + b"\n" + lines[1][: len(lines[1]) // 2])
        assert raises(V.RefusedError, run, man, "noise", host, out) and len(mock.chat_bodies) == 2
        log = run(man, "noise", host, out, replace_frozen=True)
        assert log["counts"]["called"] == 1 and len(mock.chat_bodies) == 3
        assert log["freeze"]["action"] == "identical" and "moved" not in log["freeze"]
        assert len(cache.read_text().splitlines()) == 2
        assert all(json.loads(x) for x in cache.read_text().splitlines())
        # a valid last record missing only its newline: kept, newline added
        cache.write_bytes(cache.read_bytes().rstrip(b"\n"))
        log = run(man, "noise", host, out)
        assert log["counts"]["called"] == 0 and cache.read_bytes().endswith(b"}\n")
        # corruption in the middle is an error
        body = cache.read_bytes().split(b"\n")
        cache.write_bytes(b"garbage\n" + b"\n".join(body))
        assert raises(V.InputError, run, man, "noise", host, out)
        # a record with another config hash is an error
        rec = json.loads(body[0])
        rec["config_sha256"] = "0" * 64
        cache.write_bytes(json.dumps(rec).encode() + b"\n")
        assert raises(V.InputError, run, man, "noise", host, out)
    finally:
        srv.shutdown()
        srv.server_close()


def test_guards_and_transport(tmp):
    mock = Mock()
    srv, host = start_mock(mock)
    try:
        man, blobs = make_manifest(tmp, [("noise_1d_S9010_tour2", "noise", 21), ("noise_1d_S9011_tour2", "noise", 22),
                                         ("noise_1d_S9012_tour2", "noise", 23)])
        out = tmp / "out"
        blocked = {"ok": False, "processes": [], "error": None,
                   "blocking": [{"pid": "77", "name": "C:\\anaconda3\\python.exe", "used_memory": "[N/A]"}]}
        assert raises(V.RefusedError, run, man, "noise", host, out, gpu_checker=lambda: blocked)
        assert not mock.chat_bodies and not (out / "preds").exists()
        # --force-gpu-check-off skips the checker entirely
        log = run(man, "noise", host, out, gpu_checker=lambda: blocked, force_gpu_check_off=True, limit=1)
        assert len(mock.chat_bodies) == 1 and log["gpu_check"]["skipped"] is True
        # --limit writes under dev/vlm_smoke, never preds/
        assert (out / "dev" / "vlm_smoke" / "noise" / "vlm_qwen25vl7b_seed0.csv").is_file()
        assert not (out / "preds").exists() and not (out / "vlm" / "run_noise.json").exists()
        # a block appearing mid-run stops it; the answers so far stay cached
        state = {"n": 0}

        def flip():
            state["n"] += 1
            return GPU_OK if state["n"] == 1 else blocked
        assert raises(V.RefusedError, run, man, "noise", host, out, gpu_checker=flip)
        assert len(mock.chat_bodies) == 2 and len((out / "vlm" / "calls.jsonl").read_text().splitlines()) == 2
        # a GPU check before every call; a result that differs from the previous one is logged, a repeat is not
        desk = {"ok": True, "blocking": [], "error": None,
                "processes": [{"pid": "9", "name": "C:\\Windows\\explorer.exe", "used_memory": "", "class": "desktop"}]}
        (tmp / "m2").mkdir()
        man2, _ = make_manifest(tmp / "m2", [("noise_1d_S9030_tour2", "noise", 41),
                                                  ("noise_1d_S9031_tour2", "noise", 42),
                                                  ("noise_1d_S9032_tour2", "noise", 43)])
        seq = iter([GPU_OK, desk, desk])
        log = run(man2, "noise", host, out / "o2", gpu_checker=lambda: next(seq))
        assert log["gpu_checks"] == 3 and log["gpu_check_changes_total"] == 1, log["gpu_check_changes"]
        assert log["gpu_check_changes"][0]["after_calls"] == 1 and log["gpu_check_changes"][0]["result"] == desk
        assert log["gpu_check"] == GPU_OK and len(mock.chat_bodies) == 5
        # model missing from /api/tags
        mock.tags_models = []
        assert raises(V.RefusedError, run, man, "noise", host, out)
        mock.tags_models = [{"name": V.MODEL, "model": V.MODEL, "digest": DIGEST}]
        # HTTP 500 is a transport error: no CSV, nothing cached for that crop
        mock.behaviour[sha(blobs["noise_1d_S9012_tour2"])] = ("http500",)
        assert raises(V.TransportError, run, man, "noise", host, out)
        assert not (out / "preds").exists()
        assert len((out / "vlm" / "calls.jsonl").read_text().splitlines()) == 2
        # bad manifest sha
        rows = read_csv(man)
        rows[0]["sha256"] = "0" * 64
        with open(man, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        assert raises(V.InputError, run, man, "noise", host, out)
        assert raises(V.InputError, run, man, "zero", host, out)        # no zero rows
    finally:
        srv.shutdown()
        srv.server_close()
    # connection refused after the server is gone (no backoff wait in the test)
    client = V.OllamaClient(host, backoff=(0.0, 0.0))
    assert raises(V.TransportError, client.version)


def test_gpu_classifier(tmp):
    text = (
        "16324, C:\\Windows\\explorer.exe, [N/A]\n"
        "8288, C:\\Program Files\\WindowsApps\\Claude_5_x64__abc\\app\\claude.exe, [N/A]\n"
        "16072, C:\\Program Files (x86)\\Microsoft\\EdgeWebView\\Application\\157.0\\msedgewebview2.exe, [N/A]\n"
        "3852, C:\\Program Files\\AMD\\CNext\\CNext\\RadeonSoftware.exe, [N/A]\n"
        "63144, C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe, [N/A]\n"
        "5000, C:\\Users\\x\\AppData\\Local\\Programs\\Ollama\\ollama.exe, 5200 MiB\n"
        "5001, C:\\Users\\x\\AppData\\Local\\Programs\\Ollama\\lib\\ollama\\ollama_llama_server.exe, [N/A]\n"
        "6001, C:\\Odd, Name\\tool.exe, [N/A]\n")
    rows = V.parse_compute_apps(text)
    assert len(rows) == 8 and rows[-1]["name"] == "C:\\Odd, Name\\tool.exe" and rows[5]["used_memory"] == "5200 MiB"
    cls = [V.classify_process(r["name"]) for r in rows]
    assert cls == ["desktop"] * 5 + ["ollama", "ollama", "block"], cls
    assert V.classify_process("C:\\Odd, Name\\tool.exe", allow=["TOOL.exe"]) == "desktop"
    for name in ("C:\\Users\\x\\anaconda3\\python.exe", "C:\\Program Files\\WindowsApps\\Py\\python3.13.exe",
                 "C:\\Windows\\py\\pythonw.exe", "/usr/bin/python3", "D:\\brush\\brush_app.exe",
                 "C:\\colmap\\COLMAP.exe", "C:\\tools\\torchrun.exe", "C:\\x\\unknown_trainer.exe",
                 # an 'ollama' folder in the path must not let a GPU job through (job prefixes are tested first)
                 "C:\\Users\\x\\ollama-bench\\venv\\Scripts\\python.exe", "D:\\ollama_models\\tools\\brush_app.exe",
                 "C:\\ollama\\tools\\unknown_trainer.exe"):
        assert V.classify_process(name) == "block", name
    for name in ("C:\\Users\\x\\AppData\\Local\\Programs\\Ollama\\ollama app.exe", "ollama.exe",
                 "C:\\Users\\x\\AppData\\Local\\Programs\\Ollama\\lib\\ollama\\runners\\ollama_llama_server.exe"):
        assert V.classify_process(name) == "ollama", name
    assert V.parse_compute_apps("No running processes found\n") == []
    # the real nvidia-smi is not needed: a missing binary refuses
    r = V.gpu_check(nvidia_smi=str(DEV / "no_such_nvidia_smi.exe"))
    assert r["ok"] is False and r["error"]


def _nvsmi_stub(tmp: Path, name: str, out: bytes, code: int = 0) -> str:
    """A .bat that prints `out` byte for byte (through this Python) and exits with `code`; args are ignored."""
    payload = tmp / f"{name}.bin"
    payload.write_bytes(out)
    bat = tmp / f"{name}.bat"
    bat.write_bytes((f'@echo off\r\n"{sys.executable}" -B -c "import sys; sys.stdout.buffer.write(open(r\'{payload}\','
                     f'\'rb\').read()); sys.stdout.flush(); sys.exit({code})"\r\nexit /b %errorlevel%\r\n')
                    .encode("utf-8"))
    return str(bat)


def test_gpu_check_subprocess(tmp):
    """gpu_check on real subprocess output. The text holds UTF-8 'S-cedilla' (bytes C5 9E): 0x9E is undefined in
    cp1254, so text=True decoding used to lose the whole output; it must now parse every row."""
    text = ("16324, C:\\Windows\\explorer.exe, [N/A]\r\n"
            "5000, C:\\Users\\\u015eule\\AppData\\Local\\Programs\\Ollama\\ollama.exe, 5200 MiB\r\n").encode("utf-8")
    assert b"\x9e" in text
    r = V.gpu_check(nvidia_smi=_nvsmi_stub(tmp, "ok", text))
    assert r["error"] is None and r["ok"] is True, r
    assert [p["class"] for p in r["processes"]] == ["desktop", "ollama"], r["processes"]
    assert "\u015eule" in r["processes"][1]["name"]
    blocked = text + "61612, C:\\Users\\\u015eule\\anaconda3\\python.exe, [N/A]\r\n".encode("utf-8")
    r = V.gpu_check(nvidia_smi=_nvsmi_stub(tmp, "blk", blocked))
    assert r["ok"] is False and [p["pid"] for p in r["blocking"]] == ["61612"], r
    r = V.gpu_check(nvidia_smi=_nvsmi_stub(tmp, "fail", b"", code=9))
    assert r["ok"] is False and "exit 9" in r["error"], r
    r = V.gpu_check(nvidia_smi=_nvsmi_stub(tmp, "none", b"No running processes found\r\n"))
    assert r["ok"] is True and r["processes"] == [], r


def test_cli_exit_codes(tmp):
    mock = Mock()
    srv, host = start_mock(mock)
    try:
        man, _ = make_manifest(tmp, [("zero_2d_S9020_tour0", "zero", 31)])
        out = tmp / "out"
        assert V.main(["--manifest", str(man), "--variant", "zero", "--host", "http://127.0.0.1:8774",
                       "--out-root", str(out)]) == 3
        assert V.main(["--manifest", str(man), "--variant", "noise", "--host", host, "--out-root", str(out),
                       "--force-gpu-check-off"]) == 1
        assert V.main(["--manifest", str(man), "--variant", "zero", "--host", host, "--out-root", str(out),
                       "--force-gpu-check-off"]) == 0
        assert (out / "preds" / "zero" / "vlm_qwen25vl7b_seed0.csv").is_file() and len(mock.chat_bodies) == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_transport_bodies(tmp):
    """200 replies that are not chat answers are transport errors (exit 2), never 'invalid'; a cut body
    (IncompleteRead, an HTTPException, not an OSError) is retried, then a transport error."""
    mock = Mock()
    srv, host = start_mock(mock)
    try:
        man, blobs = make_manifest(tmp, [("zero_1d_S9040_tour0", "zero", 51)])
        s = sha(blobs["zero_1d_S9040_tour0"])
        out = tmp / "out"
        cases = [("raw", b"<html>not json</html>"), ("raw", b'{"message": {"content": "\xff\xfe"}}'),
                 ("raw", b"[1, 2]"), ("raw", b'{"error": "no message here"}'), ("cut",)]
        for beh in cases:
            mock.behaviour[s] = beh
            n = len(mock.chat_bodies)
            assert raises(V.TransportError, run, man, "zero", host, out,
                          client=V.OllamaClient(host, backoff=(0.0, 0.0))), beh
            assert len(mock.chat_bodies) - n == (3 if beh[0] == "cut" else 1), (beh, len(mock.chat_bodies) - n)
            assert not (out / "preds").exists() and not (out / "vlm" / "calls.jsonl").exists(), beh
        mock.behaviour[s] = ("raw", b"<html>not json</html>")
        assert V.main(["--manifest", str(man), "--variant", "zero", "--host", host, "--out-root", str(out),
                       "--force-gpu-check-off"]) == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_no_proxy(tmp):
    """In a fresh process with HTTP_PROXY / http_proxy set to a second mock, every request goes to the target and
    none to the proxy. A plain urlopen in the same process does reach the proxy (the control: the env is live)."""
    target, proxy = Mock(), Mock()
    srv_t, host_t = start_mock(target)
    srv_p, host_p = start_mock(proxy)
    try:
        child = (f"import sys, urllib.request, urllib.error\n"
                 f"sys.path.insert(0, {str(HERE)!r})\n"
                 f"import vlm_baseline as V\n"
                 f"c = V.OllamaClient({host_t!r}, backoff=(0.0, 0.0))\n"
                 f"print('version', c.version(), 'digest', c.model_digest())\n"
                 f"try:\n"
                 f"    urllib.request.urlopen({host_t + '/api/version'!r}, timeout=10).read()\n"
                 f"except urllib.error.HTTPError as e:\n"
                 f"    print('control via proxy', e.code)\n")
        env = {k: v for k, v in os.environ.items() if k.lower() not in ("no_proxy", "http_proxy", "https_proxy")}
        env.update({"HTTP_PROXY": host_p, "http_proxy": host_p, "CUDA_VISIBLE_DEVICES": "-1"})
        r = subprocess.run([sys.executable, "-B", "-c", child], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        assert f"version {VERSION} digest {DIGEST}" in r.stdout, r.stdout
        assert target.paths == ["/api/version", "/api/tags"], target.paths
        assert "control via proxy 404" in r.stdout, r.stdout                  # the control reached the proxy...
        assert len(proxy.paths) == 1 and proxy.paths[0].startswith("http://"), proxy.paths   # ...and only it
    finally:
        for s in (srv_t, srv_p):
            s.shutdown()
            s.server_close()


def test_relative_crop_path_and_manifest_hash(tmp):
    """crop_path relative to the project root (as in real manifests) is resolved against ROOT; the logged manifest
    sha256 is of the bytes parsed, even when the file is rewritten during the run."""
    mock = Mock()
    srv, host = start_mock(mock)
    try:
        man, blobs = make_manifest(tmp, [("noise_2d_S9050_tour0", "noise", 61)], relative=True)
        assert not Path(read_csv(man)[0]["crop_path"]).is_absolute()
        assert read_csv(man)[0]["crop_path"].startswith("work/out/cmp728/dev/")
        parsed = man.read_bytes()

        def rewrite_then_ok():          # runs after the manifest was parsed, before the first call
            man.write_bytes(parsed + b"zero_2d_S9050_tour0,zero,Kat_2,0,S9050,x.jpg," + b"0" * 64 + b"\n")
            return GPU_OK
        log = run(man, "noise", host, tmp / "out", gpu_checker=rewrite_then_ok)
        assert log["counts"]["called"] == 1
        assert base64.b64decode(mock.chat_bodies[0]["messages"][0]["images"][0]) == blobs["noise_2d_S9050_tour0"]
        assert log["manifest_sha256"] == sha(parsed) != sha(man.read_bytes())
    finally:
        srv.shutdown()
        srv.server_close()


def test_unexpected_error_exit_code(tmp):
    """An exception outside the three error classes exits 4 (not 1 = bad input)."""
    real_run = V.run

    def boom(*a, **k):
        raise AttributeError("simulated bug")
    V.run = boom
    try:
        assert V.main(["--manifest", "x.csv", "--variant", "zero"]) == 4
    finally:
        V.run = real_run


TESTS = [test_prompt_and_options, test_host_guard, test_valid_retry_invalid_and_bodies, test_torn_line_and_corruption,
         test_guards_and_transport, test_gpu_classifier, test_gpu_check_subprocess, test_cli_exit_codes,
         test_transport_bodies, test_no_proxy, test_relative_crop_path_and_manifest_hash,
         test_unexpected_error_exit_code]


def main() -> int:
    DEV.mkdir(parents=True, exist_ok=True)
    failed = 0
    for t in TESTS:
        tmp = Path(tempfile.mkdtemp(prefix="vlm_test_", dir=DEV))
        try:
            t(tmp)
            print(f"PASS {t.__name__}")
        except Exception:                                  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
