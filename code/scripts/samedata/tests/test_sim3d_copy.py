"""Tests of the browser copy, scripts/samedata/sim3d (plan Task 5): its folders and ports, the plan files it serves and
accepts, what it refuses to write, the files it took from scripts/cmp728/sim3d and that original tree, unchanged.

Run from the project root: PYTHONIOENCODING=utf-8 python -B -m pytest -p no:cacheprovider scripts/samedata/tests -q
CPU only. Servers start on free 127.0.0.1 ports (never 8774, 8780, 8781, 8782 or 8792) and are stopped again. Every
file a test writes goes to pytest's tmp_path, and the copy's folders are pointed there (monkeypatch), so no test reads a
scene package, a dataset or a plan under work/out/.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
COPY = os.path.join(ROOT, "scripts", "samedata", "sim3d")
ORIGINAL = os.path.join(ROOT, "scripts", "cmp728", "sim3d")
ISAAC = os.path.join(ROOT, "scripts", "isaac")
BASELINE = os.path.join(ROOT, ".superpowers", "sdd", "2026-12-12-same-data-three-sims", "baseline-hashes.json")
BASE_SCENE, TWIN_SCENE = "e5127354c1703815", "c105edc105edc105"
# path words the binding rules never let this work open: a file of the original whose path holds one is checked by its
# name only (two replay table scripts and six three.js files named RectAreaLight* or UnrealBloomPass)
NOT_OPENED = ("replay", "kontrol", "ros2", "real", "closed_scores", "visit2", "main_finding", "w6_columns", "q7", "sfm",
              "p2_student", "closed_labels")
# the copy's own changes: every other copied file equals the original with LF line endings
CHANGED = {"server.py", "web/app.js", "web/datagen.js", "web/datagen_run.js", "web/clutter.test.mjs"}
NEW = {"web/datagen_plan.test.mjs", "web/datagen_autostart.test.mjs", "web/datagen_page.test.mjs"}
SCENE_DRAW = {"seeds": {"geometry": 1300802063, "plywood": 1889382428, "clutter": 3760390672},
              "sun_elevation": 74.59518847055733, "sun_azimuth": 261.1022325139493,
              "clutter_density": 1.6375134006142615, "requested": ["concrete"] * 6, "mixed": [None] * 6}


def _server():
    """The copy's server.py, imported by its module name 'server' as its child processes import it (the copy's folder
    first on sys.path). Fails when the copy is missing or another module holds the name."""
    path = os.path.join(COPY, "server.py")
    assert os.path.isfile(path), "the browser copy is missing: scripts/samedata/sim3d/server.py"
    if COPY not in sys.path:
        sys.path.insert(0, COPY)
    import server
    assert os.path.normcase(os.path.abspath(server.__file__)) == os.path.normcase(path), server.__file__
    return server


class _Running:
    """A copy server on a free 127.0.0.1 port (make_server(0)), stopped on exit."""

    def __init__(self, S):
        self.S = S

    def __enter__(self):
        self.httpd = self.S.make_server(0)
        self.port = int(self.httpd.server_address[1])
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)

    def request(self, method: str, route: str, body: bytes | None = None) -> tuple:
        """(status, body bytes, headers dict) of one request; http.client sends Host 127.0.0.1:<port>."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request(method, route, body=body)
            r = c.getresponse()
            return r.status, r.read(), dict(r.getheaders())
        finally:
            c.close()


def _plan(name: str = "plan-a", fmt: str = "samedata-plan/1") -> dict:
    """A small samedata-plan/1 plan in plan.py's shape: one draw {key, scene_draw, storeys}, a target frame on storey 1
    and a drone frame."""
    storeys = [{"index": k, "state": "concrete", "slab_above": True, "floor": True, "mixed": None} for k in range(6)]
    return {"format": fmt, "name": name, "scene_id": BASE_SCENE, "dataset": "gercekci-v2", "config_sha256": "ab" * 32,
            "draws": [{"key": "c000_d00", "scene_draw": SCENE_DRAW, "storeys": storeys}],
            "frames": [{"key": "c000_f0000", "draw": 0, "source": "dataset", "kind": "target", "camera_storey": 1,
                        "pose": {"x": 56.15, "y": 27.33, "z": 5.0769, "h": 1.4769, "yaw_deg": 84.0, "pitch_deg": 1.78,
                                 "roll_deg": -1.36}, "exposure": 1.004},
                       {"key": "c000_f0021", "draw": 0, "source": "dataset", "kind": "drone", "camera_storey": None,
                        "pose": {"x": 54.82, "y": 26.9, "z": 22.98, "h": None, "yaw_deg": 160.4, "pitch_deg": 26.1,
                                 "roll_deg": 0}, "exposure": 0.95}]}


def _write_new(path: str, data: bytes) -> None:
    with open(path, "xb") as fh:
        fh.write(data)


def _write_plan(folder: str, plan: dict, sidecar: bool = True) -> tuple:
    """plan as <folder>/<name>.json (LF bytes, written once) and, with sidecar, its sha256 in <name>.json.sha256;
    returns (the bytes, their sha256)."""
    data = json.dumps(plan, indent=1, ensure_ascii=False).encode("utf-8") + b"\n"
    sha = hashlib.sha256(data).hexdigest()
    _write_new(os.path.join(folder, plan["name"] + ".json"), data)
    if sidecar:
        _write_new(os.path.join(folder, plan["name"] + ".json.sha256"), (sha + "\n").encode("ascii"))
    return data, sha


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


# ------------------------------------------------------------------------------------------------ folders and ports
def test_folders_and_port():
    """The copy writes datasets to work/out/samedata/browser, reads plans from work/out/samedata/plans, serves on 8792,
    reads three.js from the original's vendor folder, refuses 8782 besides the other reserved ports, takes the replay
    kind 'plan' and serves only the base scene of the shared plans."""
    S = _server()
    import bim_scene
    samedata = os.path.join(ROOT, "work", "out", "samedata")
    assert _same(S.ROOT, ROOT) and _same(bim_scene.ROOT, ROOT)
    assert _same(S.WEB, os.path.join(COPY, "web"))
    assert _same(S.DATASETS, os.path.join(samedata, "browser"))
    assert _same(S.REPLAY, os.path.join(samedata, "plans"))
    assert _same(S.THREE, os.path.join(ORIGINAL, "vendor", "node_modules", "three"))
    assert os.path.isfile(os.path.join(S.THREE, "build", "three.module.js"))
    assert (S.HOST, S.DEFAULT_PORT) == ("127.0.0.1", 8792)
    assert set(S.RESERVED_PORTS) == {8774, 8780, 8781, 8782}
    assert set(S.REPLAY_KINDS) == {"twin", "mixed", "plan"}
    for port in (8782, 8774, 8780, 8781):
        with pytest.raises(SystemExit, match="refused"):
            S.make_server(port)
    with pytest.raises(SystemExit, match="refused: port 8782"):
        S.main(["--port", "8782"])
    if ISAAC not in sys.path:
        sys.path.append(ISAAC)                      # at the end: no Isaac module shadows another track's module
    import paths
    assert S.SCENE_IDS == frozenset({paths.SCENE_ID}) == frozenset({BASE_SCENE})
    assert paths.TWIN_SCENE_ID not in S.SCENE_IDS


# ------------------------------------------------------------------------------------------------ plan files
def test_plan_file_is_served_with_its_sha256(tmp_path, monkeypatch):
    """GET /api/datagen/replay/<name> serves a plan file of the plans folder byte for byte, so the sha256 of what it
    sends is the plan's own .sha256. A plan's name is plan.py's plain name (letters, digits, '_' and '-') of at most 40
    characters; a plan that is not there is 404 and any other name (a dot, a separator, 41 characters) 400."""
    S = _server()
    monkeypatch.setattr(S, "REPLAY", str(tmp_path))
    data, sha = _write_plan(str(tmp_path), _plan())
    data_n, sha_n = _write_plan(str(tmp_path), _plan("Night_12-a"))
    with open(os.path.join(str(tmp_path), "plan-a.json.sha256"), encoding="ascii") as fh:
        side = fh.read().split()[0]
    with _Running(S) as srv:
        code, body, headers = srv.request("GET", "/api/datagen/replay/plan-a")
        assert code == 200
        assert body == data
        assert hashlib.sha256(body).hexdigest() == sha == side
        assert headers["Content-Type"].startswith("application/json")
        code, body, _ = srv.request("GET", "/api/datagen/replay/Night_12-a")
        assert code == 200 and body == data_n and hashlib.sha256(body).hexdigest() == sha_n
        code, body, _ = srv.request("GET", "/api/datagen/replay/plan-b")
        assert code == 404 and json.loads(body)["ok"] is False
        for bad in ("plan.a", "x" * 41, "plan%2Fa", "..%5Cplan-a"):
            code, body, _ = srv.request("GET", "/api/datagen/replay/" + bad)
            assert code == 400 and json.loads(body)["ok"] is False, bad
    assert S.replay_path("Night_12-a") == os.path.join(str(tmp_path), "Night_12-a.json")
    assert S.replay_path("x" * 40) is not None and S.replay_path("x" * 41) is None and S.replay_path("a.b") is None


def test_plan_start_accepts_samedata_plan_files(tmp_path, monkeypatch):
    """A start whose config names a plan {table, sha256, kind: 'plan'} goes through when the file is a samedata-plan/1
    file whose bytes give that sha256 and match its .sha256 file. It is refused when the bytes differ from the config's
    digest, when the .sha256 file is missing or names other bytes, and when the file is no plan. config.json is LF."""
    S = _server()
    plans, datasets = tmp_path / "plans", tmp_path / "browser"
    plans.mkdir()
    monkeypatch.setattr(S, "REPLAY", str(plans))
    monkeypatch.setattr(S, "DATASETS", str(datasets))
    monkeypatch.setattr(S, "_datagen_free", lambda: 1 << 50)
    _, sha = _write_plan(str(plans), _plan())
    cfg = {"version": 1, "replay": {"table": "plan-a", "sha256": sha, "kind": "plan"}, "scene": BASE_SCENE, "seed": 0,
           "framesPerCombination": 2, "combinations": [["plan"]], "estimateBytes": 9e6}

    def named(table: str, digest: str) -> dict:
        return {**cfg, "replay": {"table": table, "sha256": digest, "kind": "plan"}}
    assert S._datagen_config(cfg) == cfg
    assert S._replay_refusal(cfg) is None
    assert S._replay_refusal(named("plan-a", "0" * 64)) == S.MSG_REPLAY_CHANGED
    assert S._replay_refusal(named("plan-z", sha)) == S.MSG_NO_REPLAY
    _, sha_b = _write_plan(str(plans), _plan("plan-b"), sidecar=False)          # no .sha256 beside it
    assert S._replay_refusal(named("plan-b", sha_b)) == S.MSG_PLAN_SHA
    _, sha_c = _write_plan(str(plans), _plan("plan-c"), sidecar=False)          # a .sha256 of other bytes
    _write_new(str(plans / "plan-c.json.sha256"), ("1" * 64 + "  plan-c.json\n").encode("ascii"))
    assert S._replay_refusal(named("plan-c", sha_c)) == S.MSG_PLAN_SHA
    _, sha_e = _write_plan(str(plans), _plan("plan-e"), sidecar=False)          # sha256sum's form: '<hex>  <name>'
    _write_new(str(plans / "plan-e.json.sha256"), (sha_e + "  plan-e.json\n").encode("ascii"))
    assert S._replay_refusal(named("plan-e", sha_e)) is None
    _, sha_d = _write_plan(str(plans), _plan("plan-d", fmt="cmp728-replay/1"))  # a replay table named as a plan
    assert S._replay_refusal(named("plan-d", sha_d)) == S.MSG_NOT_PLAN
    with pytest.raises(S.BadRequest):                                           # a plan config has one combination
        S._datagen_config({**cfg, "combinations": [["plan"], ["plan"]]})
    with _Running(S) as srv:
        code, body, _ = srv.request("POST", "/api/datagen/start",
                                    json.dumps({"name": "plan-a-run", "config": cfg}).encode("utf-8"))
        assert code == 200, body
        reply = json.loads(body)
        assert reply["ok"] is True and reply["resumed"] is False
        code, body, _ = srv.request("POST", "/api/datagen/start",
                                    json.dumps({"name": "plan-b-run", "config": named("plan-b", sha_b)}).encode("utf-8"))
        assert code == 400 and json.loads(body)["error"] == S.MSG_PLAN_SHA
    raw = (datasets / "plan-a-run" / "config.json").read_bytes()
    assert b"\r" not in raw
    stored = json.loads(raw)
    assert stored["replay"] == cfg["replay"] and set(stored["codeHashes"]) >= {"server.py", "web/datagen.js"}
    assert not (datasets / "plan-b-run").exists()


# ------------------------------------------------------------------------------------------------ nothing under cmp728
def test_copy_writes_nothing_under_cmp728(tmp_path, monkeypatch):
    """The copy never writes under work/out/cmp728: uploads, analyses and builds are refused (403) and no model is
    offered. Of the scene packages it serves only the base scene of the shared plans, never the twin scene."""
    S = _server()
    import bim_scene
    for mod, name in ((S, "UPLOADS"), (S, "BIM"), (bim_scene, "CACHE")):
        monkeypatch.setattr(mod, name, str(tmp_path / name.lower()))
    scenes = tmp_path / "scenes"
    for sid in (BASE_SCENE, TWIN_SCENE):
        (scenes / sid).mkdir(parents=True)
        _write_new(str(scenes / sid / "scene.json"), b'{"id": "%s"}' % sid.encode("ascii"))
    monkeypatch.setattr(bim_scene, "SCENES", str(scenes))
    assert S.models() == []
    with _Running(S) as srv:
        for route, body in (("/api/upload", b"ISO-10303-21;\nEND-ISO-10303-21;\n"),
                            ("/api/analyse", b'{"model": "work/out/rvt_model_ifc4x3.ifc"}'),
                            ("/api/build", b'{"model": "work/out/rvt_model_ifc4x3.ifc", "storeys": ["Level 2"]}')):
            code, reply, _ = srv.request("POST", route, body)
            assert code == 403, (route, code, reply)
            assert json.loads(reply) == {"ok": False, "error": S.MSG_READ_ONLY}
        code, reply, _ = srv.request("GET", "/api/models")
        assert code == 200 and json.loads(reply) == {"ok": True, "models": []}
        code, reply, _ = srv.request("GET", "/scenes/%s/scene.json" % BASE_SCENE)
        assert code == 200 and reply == b'{"id": "%s"}' % BASE_SCENE.encode("ascii")
        code, _, _ = srv.request("GET", "/scenes/%s/scene.json" % TWIN_SCENE)
        assert code == 404
    for name in ("uploads", "bim", "cache"):
        assert not (tmp_path / name).exists(), name


# ------------------------------------------------------------------------------------------------ the copied files
def _copied_names() -> list:
    """The files the copy took from the original, as posix paths: server.py, bim_scene.py and every file of web/."""
    names = ["server.py", "bim_scene.py"]
    for dirpath, dirnames, filenames in os.walk(os.path.join(ORIGINAL, "web")):
        dirnames.sort()
        names += [os.path.relpath(os.path.join(dirpath, n), ORIGINAL).replace(os.sep, "/") for n in sorted(filenames)]
    return names


def _files(folder: str) -> set:
    """The posix paths of every file under folder, __pycache__ folders left out."""
    out = set()
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        out |= {os.path.relpath(os.path.join(dirpath, n), folder).replace(os.sep, "/") for n in filenames}
    return out


def test_copied_files_match_the_original():
    """server.py, bim_scene.py and every file of web/ (its fixtures included) are in the copy, with no CR anywhere. The
    files the copy did not change (all but CHANGED) equal the original with CR LF made LF, bim_scene.py byte for byte;
    the copy holds no other file than NEW."""
    names = _copied_names()
    assert len(names) == 25 and "web/fixtures/crop_windows.json" in names
    for rel in names:
        dst = os.path.join(COPY, *rel.split("/"))
        assert os.path.isfile(dst), "not copied: " + rel
        with open(os.path.join(ORIGINAL, *rel.split("/")), "rb") as fh:
            a = fh.read()
        with open(dst, "rb") as fh:
            b = fh.read()
        assert b"\r" not in b, "a CR in the copy: " + rel
        if rel not in CHANGED:
            assert b == a.replace(b"\r\n", b"\n"), "differs from the original: " + rel
        if rel == "bim_scene.py":
            assert b == a
    extra = _files(COPY) - set(names) - NEW
    assert not extra, sorted(extra)


# ------------------------------------------------------------------------------------------------ the original tree
def _hashes(folder: str) -> dict:
    """{posix path under folder: sha256 hex} of every file under folder, __pycache__ folders left out as in the
    baseline. A file whose path holds a NOT_OPENED word, or that lies in a folder named labels, maps to None: it is
    listed, never opened."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for n in sorted(filenames):
            full = os.path.join(dirpath, n)
            rel = os.path.relpath(full, folder).replace(os.sep, "/")
            low = rel.lower()
            if any(w in low for w in NOT_OPENED) or "labels" in low.split("/")[:-1]:
                out[rel] = None
                continue
            h = hashlib.sha256()
            with open(full, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
            out[rel] = h.hexdigest()
    return out


def _unchanged(now: dict, before: dict) -> list:
    """What differs between two _hashes results, by path: 'missing: <path>', 'added: <path>' or 'changed: <path>' (a
    file listed but never opened is compared by its presence only); [] when nothing does."""
    out = []
    for rel in sorted(set(before) | set(now)):
        if rel not in now:
            out.append("missing: " + rel)
        elif rel not in before:
            out.append("added: " + rel)
        elif now[rel] is not None and now[rel] != before[rel]:
            out.append("changed: " + rel)
    return out


def test_original_tree_unchanged():
    """Every file under scripts/cmp728/sim3d is the one hashed before the copy (baseline-hashes.json, 1122 files): the
    same names, and the same sha256 for every file this work may open; the eight it may not are checked by name."""
    with open(BASELINE, encoding="utf-8") as fh:
        before = json.load(fh)["scripts/cmp728/sim3d"]
    assert len(before) == 1122
    now = _hashes(ORIGINAL)
    assert _unchanged(now, before) == []
    assert sorted(r for r, h in now.items() if h is None) == [
        "replay_table.py", "test_replay_table.py",
        "vendor/node_modules/three/examples/jsm/helpers/RectAreaLightHelper.js",
        "vendor/node_modules/three/examples/jsm/lights/RectAreaLightTexturesLib.js",
        "vendor/node_modules/three/examples/jsm/lights/RectAreaLightUniformsLib.js",
        "vendor/node_modules/three/examples/jsm/postprocessing/UnrealBloomPass.js",
        "vendor/node_modules/three/src/lights/RectAreaLight.js",
        "vendor/node_modules/three/src/nodes/lighting/RectAreaLightNode.js"]


def test_tree_check_catches_a_change(tmp_path):
    """_hashes and _unchanged find a file that is gone, one that was added and one whose bytes changed; __pycache__ is
    left out and a file named with a NOT_OPENED word is listed unopened."""
    _write_new(str(tmp_path / "a.txt"), b"a\n")
    (tmp_path / "sub").mkdir()
    _write_new(str(tmp_path / "sub" / "b.js"), b"b\n")
    _write_new(str(tmp_path / "replay_x.py"), b"x\n")
    (tmp_path / "__pycache__").mkdir()
    _write_new(str(tmp_path / "__pycache__" / "c.pyc"), b"c")
    before = _hashes(str(tmp_path))
    assert sorted(before) == ["a.txt", "replay_x.py", "sub/b.js"] and before["replay_x.py"] is None
    assert before["a.txt"] == hashlib.sha256(b"a\n").hexdigest()
    assert _unchanged(_hashes(str(tmp_path)), before) == []
    with open(tmp_path / "sub" / "b.js", "ab") as fh:
        fh.write(b"more\n")
    _write_new(str(tmp_path / "e.txt"), b"e\n")
    os.remove(tmp_path / "a.txt")
    assert _unchanged(_hashes(str(tmp_path)), before) == ["missing: a.txt", "added: e.txt", "changed: sub/b.js"]
