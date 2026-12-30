"""Tests of the CMP 728 3D simulator's Python side: bim_scene.py (analysis and scene packages) and server.py.

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/test_sim3d_server.py   (also runs under pytest)
CPU only. Reads the site IFC (work/out/rvt_model_ifc4x3.ifc). The site-model tests use bim_scene's own analysis
cache (written only when it is missing) and build their scenes in a temporary folder, so they never race a live
server building the same scene in the real scenes/. Every test that uploads or analyses a file of its own uses
temporary folders too (tempfile, removed at the end), and so does every data generation test (its datasets/).
Starts servers on free 127.0.0.1 ports and stops them again. The server runs every analysis and build in a child
process; the jobs below named in S.JOBS run there, imported from this file by its module name (so this file imports
cv2 only inside the tests that need it).
"""
from __future__ import annotations

import atexit
import base64
import contextlib
import errno
import hashlib
import http.client
import io
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

import ifcopenshell
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bim_scene as B  # noqa: E402
import server as S  # noqa: E402

SITE = os.path.join(B.ROOT, "work", "out", "rvt_model_ifc4x3.ifc")
LEVELS = ["Level 2", "Level 3", "Level 4"]
AP214 = (b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('a','2020',(''),(''),'','','');\n"
         b"FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
         b"#1=CARTESIAN_POINT('',(0.,0.,0.));\nENDSEC;\nEND-ISO-10303-21;\n")    # a STEP file that is not IFC
IFC4 = (b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition [DesignTransferView]'),'2;1');\n"
        b"FILE_NAME('kesik.ifc','2026-11-29T00:00:00',(''),(''),'test','test','');\nFILE_SCHEMA(('IFC4'));\n"
        b"ENDSEC;\nDATA;\n#1=IFCPROJECT('0abcdefghijklmnopqrstu',$,'Proje',$,$,$,$,$,$);\nENDSEC;\n"
        b"END-ISO-10303-21;\n")
CUT = IFC4[:IFC4.index(b"0abcdefg") + 5]           # cut inside a quoted string: ifcopenshell.open() crashes on it
END = b"\nENDSEC;\nEND-ISO-10303-21;\n"
CHILD_JOB = "test_sim3d_server"                     # the module the server's child process imports a test job from


def _step(fill: bytes) -> bytes:
    """A body that passes the upload checks: the STEP header, then fill, then the STEP end marker."""
    return b"ISO-10303-21;\n" + fill + b"\nEND-ISO-10303-21;\n"


_SITE_SCENES: list = []


def _site_scenes() -> str:
    """One temporary scenes/ folder for the site-model tests of this run, removed at exit."""
    if not _SITE_SCENES:
        _SITE_SCENES.append(tempfile.mkdtemp(prefix="sim3d_scenes_"))
        atexit.register(shutil.rmtree, _SITE_SCENES[0], True)
    return _SITE_SCENES[0]


def _scene():
    with _patched(B, SCENES=_site_scenes()):
        sid = B.build(SITE, 0, 0, LEVELS)
        with open(os.path.join(B.SCENES, sid, "scene.json"), encoding="utf-8") as fh:
            sc = json.load(fh)
        geo = np.fromfile(os.path.join(B.SCENES, sid, "geometry.bin"), "<f4").reshape(-1, 8)
        stamp = os.stat(os.path.join(B.SCENES, sid, "scene.json")).st_mtime_ns
        reused = B.build(SITE, 0, 0, LEVELS) == sid and \
            os.stat(os.path.join(B.SCENES, sid, "scene.json")).st_mtime_ns == stamp
    return sid, sc, geo, reused


# jobs for the server's child process (S.JOBS entries name them; the leading arguments come from the entry) ---------
def _job_raise(exc, *args):
    raise exc


def _job_exit(code, *args):
    os._exit(code)                                  # ends without an answer, as a native crash does


def _job_sleep(seconds, *args):
    time.sleep(seconds)


def _job_where(*args):
    return {"pid": os.getpid(), "cache": B.CACHE, "scenes": B.SCENES, "args": list(args)}


def test_analysis_finds_two_copies():
    a = B.public(B.analyse(SITE))
    assert len(a["buildings"]) == 1
    b = a["buildings"][0]
    assert [c["kind"] for c in b["clusters"]] == ["structural", "architectural"]
    assert len(b["storeys"]) == 17 and b["storeys"][0]["name"] == "BODRUM KAT"
    assert b["copies"] and abs(abs(b["copies"][0]["offset"][0]) - 104.0) < 0.05
    assert all("ids" not in c and "floor_slabs" not in c for c in b["clusters"])


def test_scene_package():
    sid, sc, geo, reused = _scene()
    assert sc["format"] == B.FORMAT and len(sc["storeys"]) == 3
    assert [s["name"] for s in sc["storeys"]] == LEVELS
    assert len(geo) == sc["geometry"]["vertex_count"] and len(geo) % 3 == 0
    for el in sc["elements"]:
        a, n = el["geom"]
        assert 0 <= a and a + n <= len(geo)
        if el["role"] == "slab":
            assert el["footprint"] and el["obb"] is None
        else:
            o = el["obb"]
            assert abs(o["ux"] ** 2 + o["uy"] ** 2 - 1) < 1e-4 and o["a"] >= o["b"] > 0
    per = {}
    for el in sc["elements"]:
        per[(el["storey"], el["role"])] = per.get((el["storey"], el["role"]), 0) + 1
    for k in range(3):
        assert per[(k, "column")] == 55, "duplicate columns must be dropped"
        assert per[(k, "slab")] >= 1, "every storey needs its floor slab (borrowed from the copy)"
    assert per.get((3, "slab"), 0) >= 1 and per.get((3, "column"), 0) == 0, "only the ceiling above the top"
    assert sc["notes"]["borrowed_floor_slabs"] and sc["notes"]["duplicate_vertical_elements_dropped"] > 0
    lo, hi = np.array(sc["bounds"]["min"]), np.array(sc["bounds"]["max"])
    assert np.all(geo[:, :3].min(0) >= lo - 1e-3) and np.all(geo[:, :3].max(0) <= hi + 1e-3)
    assert abs(lo[0]) < 1e-3 and abs(lo[1]) < 1e-3, "the plan starts at (0, 0)"
    nrm = np.linalg.norm(geo[:, 3:6], axis=1)
    assert np.all(np.abs(nrm - 1) < 1e-3)
    for s in sc["storeys"]:
        assert abs(s["floor_top"] - s["elevation"]) < 0.05
    st = sc["start"]
    assert lo[0] <= st["x"] <= hi[0] and lo[1] <= st["y"] <= hi[1]
    assert reused, "a scene is reused, not rebuilt"


def _request(port, method, path, body=None, host=None, origin=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    h = {"Host": host or ("127.0.0.1:%d" % port)}
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        h["Content-Type"] = "application/json"
    if origin:
        h["Origin"] = origin
    h.update(headers or {})
    conn.request(method, path, body=data, headers=h)
    r = conn.getresponse()
    out = r.status, r.read(), r.getheader("Content-Type")
    conn.close()
    return out


def test_server():
    up = tempfile.mkdtemp(prefix="sim3d_test_")
    saved_up, S.UPLOADS = S.UPLOADS, up                 # the refused upload below never touches the real uploads/
    saved_scenes, B.SCENES = B.SCENES, _site_scenes()   # nor does the build touch the real scenes/
    httpd = S.make_server(0)
    port = int(httpd.server_address[1])
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        st, body, ct = _request(port, "GET", "/")
        assert st == 200 and b"BIM sim" in body and ct.startswith("text/html")
        assert _request(port, "GET", "/web/app.js")[0] == 200
        assert _request(port, "GET", "/web/stages.test.mjs")[0] == 404
        assert _request(port, "GET", "/vendor/three/build/three.module.js")[0] == 200
        assert _request(port, "GET", "/vendor/three/examples/jsm/postprocessing/GTAOPass.js")[0] == 200
        assert _request(port, "GET", "/vendor/three/package.json")[0] == 404
        assert _request(port, "GET", "/vendor/three/../../package.json")[0] == 404
        assert _request(port, "GET", "/web/../server.py")[0] == 404
        st, body, _ = _request(port, "GET", "/api/models")
        ids = [m["id"] for m in json.loads(body)["models"]]
        assert st == 200 and "work/out/rvt_model_ifc4x3.ifc" in ids
        st, body, _ = _request(port, "POST", "/api/analyse", {"model": "work/out/rvt_model_ifc4x3.ifc"})
        assert st == 200 and json.loads(body)["analysis"]["buildings"][0]["clusters"][0]["kind"] == "structural"
        assert _request(port, "POST", "/api/analyse", {"model": "../../secret.ifc"})[0] == 400
        st, body, _ = _request(port, "POST", "/api/build", {"model": "work/out/rvt_model_ifc4x3.ifc", "building": 0,
                                                             "cluster": 0, "storeys": LEVELS})
        sid = json.loads(body)["scene"]
        assert st == 200 and len(sid) == 16
        st, body, _ = _request(port, "GET", "/scenes/%s/geometry.bin" % sid)
        assert st == 200 and len(body) % 32 == 0
        assert _request(port, "GET", "/scenes/../scene.json")[0] == 404
        assert _request(port, "POST", "/api/build", {"model": "work/out/rvt_model_ifc4x3.ifc", "storeys": []})[0] == 400
        assert _request(port, "POST", "/api/upload", b"not an ifc", headers={"X-File-Name": "x.ifc"})[0] == 400
        assert os.listdir(up) == []
        assert _request(port, "GET", "/", host="evil.example:%d" % port)[0] == 403
        assert _request(port, "POST", "/api/analyse", {"model": "x"}, origin="http://evil.example")[0] == 403
        try:
            S.make_server(port)
        except SystemExit as e:
            assert "in use" in str(e)
        else:
            raise AssertionError("a second server bound the same port")
    finally:
        httpd.shutdown()
        httpd.server_close()
        S.UPLOADS, B.SCENES = saved_up, saved_scenes
        shutil.rmtree(up, ignore_errors=True)
    class Boom:
        def __init__(self, *a, **k):
            raise AssertionError("bound a reserved port")

    saved = S._ExclusiveServer
    S._ExclusiveServer = Boom                          # a regression fails here without touching the port
    try:
        for p in (8774, 8780, 8781):
            try:
                S.make_server(p)
            except SystemExit as e:
                assert "refused" in str(e)
            else:
                raise AssertionError("port %d was not refused" % p)
    finally:
        S._ExclusiveServer = saved


# ------------------------------------------------------------------------------------------------ server fixes
@contextlib.contextmanager
def _patched(obj, **values):
    saved = {k: getattr(obj, k) for k in values}
    for k, v in values.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(obj, k, v)


@contextlib.contextmanager
def _served(extra_hosts=()):
    """A server on a free port whose uploads/, bim/, datasets/, cache/ and scenes/ are temporary folders (the site
    model stays on offer; datasets/ is not made until a dataset is). extra_hosts: make_server's extra Host names.
    Yields (httpd, port)."""
    tmp = tempfile.mkdtemp(prefix="sim3d_test_")
    up = os.path.join(tmp, "uploads")
    os.makedirs(up)
    try:
        with _patched(S, UPLOADS=up, BIM=os.path.join(tmp, "bim"), DATASETS=os.path.join(tmp, "datasets")), \
                _patched(B, CACHE=os.path.join(tmp, "cache"), SCENES=os.path.join(tmp, "scenes")):
            httpd = S.make_server(0, extra_hosts) if extra_hosts else S.make_server(0)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                yield httpd, int(httpd.server_address[1])
            finally:
                httpd.shutdown()
                httpd.server_close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _wait(cond, limit=10.0) -> bool:
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


def _parts() -> list:
    return sorted(p for p in os.listdir(S.UPLOADS) if ".part" in p)


def _upload_head(port, n, name) -> bytes:
    return ("POST /api/upload HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Length: %d\r\nX-File-Name: %s\r\n\r\n"
            % (port, n, name)).encode("ascii")


def _raw(port, head: bytes, parts, timeout=30.0):
    """One request over a raw socket, sent like a browser sends an upload: all of the body first, then the reply is
    read. `parts` are bytes to send or callables to call in between (to pause). Returns (status, JSON), or
    (None, None) when the server closed without a reply."""
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        s.sendall(head)
        for p in parts:
            p() if callable(p) else s.sendall(p)
        data = b""
        while True:
            b = s.recv(1 << 16)
            if not b:
                break
            data += b
    finally:
        s.close()
    if not data:
        return None, None
    head_, _, body = data.partition(b"\r\n\r\n")
    return int(head_.split(b" ", 2)[1]), json.loads(body.decode("utf-8"))


def _upload(port, body, name="m.ifc", parts=None):
    return _raw(port, _upload_head(port, len(body), name), parts or [body])


def _read(name) -> bytes:
    with open(os.path.join(S.UPLOADS, name), "rb") as fh:
        return fh.read()


def _wrapped_part(write):
    """S._new_part whose file object sends every write through write(real_file, data)."""
    real = S._new_part

    def new_part():
        fh, path = real()

        class W:
            def write(self, b):
                return write(fh, b)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                fh.close()
        return W(), path
    return new_part


def test_upload_same_name_overlap():
    """Two uploads of one name at the same time: each writes its own temp file, the names are claimed without ever
    replacing a file, both clients get a JSON reply and no .part file is left. One server takes one upload at a time
    and says so; the same bytes again return the earlier model."""
    a = _step(b"a" * (3 << 20))
    b = _step(b"b" * (1 << 20))
    c = _step(b"c" * (3 << 20))
    with _served() as (httpd, port):
        def overlap(body_a, body_b):
            got, go_on = {}, threading.Event()

            def run_a():                                # pauses after 1 MB until upload B has its reply
                got["a"] = _upload(port, body_a, "same.ifc", [body_a[:1 << 20], lambda: go_on.wait(30),
                                                              body_a[1 << 20:]])
            th = threading.Thread(target=run_a)
            th.start()
            assert _wait(_parts), "upload A never started"
            got["b"] = _upload(port, body_b, "same.ifc")
            go_on.set()
            th.join(60)
            return got["a"], got["b"]

        httpd.RequestHandlerClass.upload_slot = threading.BoundedSemaphore(2)     # as two servers on one uploads/
        ra, rb = overlap(a, b)
        assert rb[0] == 200 and rb[1]["name"] == "same.ifc" and rb[1]["duplicate"] is False, rb
        assert ra[0] == 200 and ra[1]["name"] == "same_2.ifc", ra
        assert _read("same.ifc") == b and _read("same_2.ifc") == a and not _parts()
        httpd.RequestHandlerClass.upload_slot = threading.BoundedSemaphore(1)
        ra, rb = overlap(c, b + b"x")
        assert rb == (503, {"ok": False, "error": S.MSG_UPLOAD_BUSY}), rb
        assert ra[0] == 200 and ra[1]["name"] == "same_3.ifc" and _read("same_3.ifc") == c and not _parts(), ra
        st, j = _upload(port, b, "again.ifc")
        assert st == 200 and j["duplicate"] is True and j["name"] == "same.ifc", (st, j)
        assert j["model"] == B.rel(os.path.join(S.UPLOADS, "same.ifc"))
        assert sorted(os.listdir(S.UPLOADS)) == ["same.ifc", "same_2.ifc", "same_3.ifc"]
        src = os.path.join(S.UPLOADS, "upload_x.part")
        with open(src, "wb") as fh:
            fh.write(b"new")
        assert S._claim(src, os.path.join(S.UPLOADS, "same")) == os.path.join(S.UPLOADS, "same_4.ifc")
        assert _read("same.ifc") == b and _read("same_4.ifc") == b"new" and not os.path.exists(src)
        cls, free = httpd.RequestHandlerClass, []
        real_send = cls._send

        def send(self, *a, **k):                        # is the slot already free when the reply goes out?
            ok = cls.upload_slot.acquire(blocking=False)
            if ok:
                cls.upload_slot.release()
            free.append(ok)
            return real_send(self, *a, **k)
        with _patched(cls, _send=send):                 # else the next upload, sent at once, could get a false 503
            for i in range(5):
                assert _upload(port, _step((b"%d " % i) * 50), "seq.ifc")[0] == 200, i
                assert _upload(port, b"X" * 100)[0] == 400, i
                assert _upload(port, _step((b"%d " % i) * 50), "seq.ifc")[1]["duplicate"], i
        assert len(free) == 15 and all(free), free
        assert not _parts()


def test_upload_refusals_reach_the_client():
    """Every refused upload gets its JSON reply although the client sends the whole body before it reads (closing
    with unread data would reset the connection under the reply), and nothing is left in uploads/."""
    big = _step(b"z" * (16 << 20))
    with _served() as (httpd, port):
        with _patched(S, MAX_UPLOAD=1 << 20):           # declared size over the limit: answered at once
            assert _upload(port, big) == (413, {"ok": False, "error": "Dosya boş ya da çok büyük (en çok 1 MB)."})
        for cut in (CUT, IFC4[:-40], _step(b"y" * (2 << 20))[:-30]):     # cut short: no end marker in the last 1 KB
            assert _upload(port, cut, "kesik.ifc") == (400, {"ok": False, "error": S.MSG_CUT}), len(cut)
        assert os.listdir(S.UPLOADS) == []
        edge = b"ISO-10303-21;\n" + b"e" * ((1 << 20) - 24) + b"END-ISO-10303-21;\n"   # marker across two reads
        assert edge.index(b"END-ISO") < (1 << 20) < edge.index(b"END-ISO") + 17
        st, j = _upload(port, edge, "kenar.ifc")
        assert st == 200 and j["name"] == "kenar.ifc", (st, j)
        os.remove(os.path.join(S.UPLOADS, "kenar.ifc"))
        written = []
        with _patched(S, _new_part=_wrapped_part(lambda fh, d: written.append(len(d)) or fh.write(d))):
            st, j = _upload(port, b"X" * (8 << 20))
        assert (st, j["error"]) == (400, "Bu bir IFC (STEP) dosyası değil.") and sum(written) == 0, (st, j)
        s = socket.create_connection(("127.0.0.1", port), timeout=30)
        try:                                            # refused on the first chunk, answered only after the body
            junk = b"X" * (4 << 20)
            s.sendall(_upload_head(port, len(junk), "early.ifc") + junk[:2 << 20])
            s.settimeout(0.5)
            try:
                early = s.recv(1 << 16)
            except (socket.timeout, TimeoutError):
                early = b""
            assert early == b"", "answered before the body was read: %r" % early[:60]
            s.settimeout(30)
            s.sendall(junk[2 << 20:])
            reply = b""
            while True:
                part = s.recv(1 << 16)
                if not part:
                    break
                reply += part
        finally:
            s.close()
        assert reply.startswith(b"HTTP/1.0 400") and "STEP".encode() in reply, reply[:80]
        with _patched(S, UPLOAD_FREE_MARGIN=1 << 62):
            st, j = _upload(port, big)
        assert st == 507 and "boş yer" in j["error"], (st, j)
        with _patched(S, UPLOAD_TOTAL_MAX=8 << 20):
            st, j = _upload(port, big)
        assert st == 413 and "ayrılan yer" in j["error"], (st, j)
        slot = httpd.RequestHandlerClass.upload_slot
        slot.acquire()                                  # another upload is running
        try:
            assert _upload(port, big) == (503, {"ok": False, "error": S.MSG_UPLOAD_BUSY})
        finally:
            slot.release()

        def full(fh, d):
            if fh.tell() + len(d) > (1 << 20):
                raise OSError(errno.ENOSPC, "No space left on device")
            return fh.write(d)
        err = io.StringIO()
        with _patched(S, _new_part=_wrapped_part(full)), contextlib.redirect_stderr(err):
            assert _upload(port, big) == (500, {"ok": False, "error": S.MSG_SAVE_FAILED})
        assert "No space left on device" in err.getvalue()
        assert os.listdir(S.UPLOADS) == []

        def finished():                                 # the upload handler has returned
            ok = slot.acquire(timeout=10)
            if ok:
                slot.release()
            return ok
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(_upload_head(port, 50 << 20, "reset.ifc") + big[:2 << 20])
        assert _wait(_parts)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("HH" if os.name == "nt" else "ii", 1, 0))
        s.close()                                       # a TCP reset in the middle of the body
        assert finished() and os.listdir(S.UPLOADS) == []
        with _patched(httpd.RequestHandlerClass, timeout=0.5):
            assert _upload(port, big[:5 << 20], "stall.ifc", [big[:(1 << 20) + 14]]) == (None, None)
        assert finished() and os.listdir(S.UPLOADS) == []


def _post(port, route, body):
    st, raw, _ = _request(port, "POST", route, body)
    return st, json.loads(raw)


def _job(kind, name, *lead):
    """S.JOBS with JOBS[kind] replaced by a job of this file (run in the server's child process)."""
    return {**S.JOBS, kind: (CHILD_JOB, name) + lead}


def test_api_errors_and_busy_lock():
    """Bad input is refused before the heavy lock; a busy lock answers 503 within HEAVY_WAIT, in words that name no
    model; only bim_scene's UserError text reaches the page; an unreadable IFC gets its own message; anything else
    is a 500 whose detail goes to the console only. The errors are raised in the child process, as in use."""
    with _served() as (httpd, port):
        path = os.path.join(S.UPLOADS, "m.ifc")
        with open(path, "wb") as fh:
            fh.write(_step(b""))
        mid = B.rel(path)

        def post(route, body):
            return _post(port, route, body)
        lock = httpd.RequestHandlerClass.heavy
        assert "model" not in S.MSG_HEAVY_BUSY.lower(), "the running job may be on the same model"
        with _patched(S, HEAVY_WAIT=0.2):
            lock.acquire()                              # another analysis or build is running
            try:
                for bad, msg in (({"building": "abc"}, "Geçersiz bina seçimi."),
                                 ({"building": True}, "Geçersiz bina seçimi."),
                                 ({"cluster": -1}, "Geçersiz bina parçası seçimi."),
                                 ({"cluster": 1.0}, "Geçersiz bina parçası seçimi."),
                                 ({"storeys": ["Kat 0", 1]}, "Kat seçimi geçersiz."),
                                 ({"storeys": "Kat 0"}, "En az bir kat seçmelisin."),
                                 ({"model": 5}, "Model seçilmedi.")):
                    t0 = time.perf_counter()
                    assert post("/api/build", {"model": mid, "storeys": ["Kat 0"], **bad}) == \
                        (400, {"ok": False, "error": msg}), bad
                    assert time.perf_counter() - t0 < 1.0
                for route in ("/api/analyse", "/api/build"):
                    t0 = time.perf_counter()
                    assert post(route, {"model": mid, "storeys": ["Kat 0"]}) == \
                        (503, {"ok": False, "error": S.MSG_HEAVY_BUSY})
                    assert time.perf_counter() - t0 < 1.5
            finally:
                lock.release()
        with _patched(S, JOBS=_job("build", "_job_raise", B.UserError("Bina bulunamadı."))):
            assert post("/api/build", {"model": mid, "storeys": ["Kat 0"]}) == \
                (400, {"ok": False, "error": "Bina bulunamadı."})
        for exc in (ValueError("zero-size array to reduction operation minimum which has no identity"),
                    KeyError("floor_slabs"), TypeError("unhashable type: 'list'"), RuntimeError("Instance #7")):
            err = io.StringIO()
            with _patched(S, JOBS=_job("analyse", "_job_raise", exc)), contextlib.redirect_stderr(err):
                assert post("/api/analyse", {"model": mid}) == (500, {"ok": False, "error": "Sunucu hatası."})
            assert type(exc).__name__ in err.getvalue() and str(exc).strip("'") in err.getvalue()
            assert "_job_raise" in err.getvalue(), "the child's own traceback reaches the console"
        exc = ifcopenshell.SchemaError("Unsupported schema: AUTOMOTIVE_DESIGN")
        with _patched(S, JOBS=_job("analyse", "_job_raise", exc)):
            assert post("/api/analyse", {"model": mid}) == (400, {"ok": False, "error": S.MSG_NOT_IFC})
        assert lock.acquire(blocking=False), "the heavy lock is released after every failure"
        lock.release()
        st, j = _upload(port, AP214, "ap214.ifc")       # a STEP file that is not IFC, through the real analysis
        assert st == 200, (st, j)
        st, j = post("/api/analyse", {"model": j["model"]})
        assert (st, j) == (400, {"ok": False, "error": S.MSG_NOT_IFC}), (st, j)


def test_jobs_run_in_a_child_process():
    """Analysis and build run in a child process with the server's cache and scene folders: an IFC that crashes
    ifcopenshell, or any child that ends without an answer, gets the unreadable-IFC message and the server lives on;
    a child that runs too long is stopped (504); a file cut short is refused before any child is started."""
    with _served() as (httpd, port):
        lock = httpd.RequestHandlerClass.heavy
        path = os.path.join(S.UPLOADS, "m.ifc")
        with open(path, "wb") as fh:
            fh.write(_step(b""))
        mid = B.rel(path)
        with _patched(S, JOBS=_job("analyse", "_job_where")):
            st, j = _post(port, "/api/analyse", {"model": mid})
        assert st == 200 and j["model"] == mid, (st, j)
        assert j["analysis"]["pid"] != os.getpid(), "the job ran in the server's own process"
        assert j["analysis"]["cache"] == B.CACHE and j["analysis"]["scenes"] == B.SCENES
        assert j["analysis"]["args"] == [os.path.join(B.ROOT, mid)]
        with _patched(S, JOBS=_job("build", "_job_where")):
            st, j = _post(port, "/api/build", {"model": mid, "building": 2, "cluster": 1, "storeys": ["Kat 0"]})
        assert st == 200 and j["scene"]["args"] == [os.path.join(B.ROOT, mid), 2, 1, ["Kat 0"]], (st, j)
        err = io.StringIO()
        with _patched(S, JOBS=_job("analyse", "_job_exit", 3)), contextlib.redirect_stderr(err):
            assert _post(port, "/api/analyse", {"model": mid}) == (400, {"ok": False, "error": S.MSG_NOT_IFC})
        assert "exit code 0x00000003" in err.getvalue(), err.getvalue()
        err = io.StringIO()                             # a child that never got to the job: the server's fault
        with _patched(S, _CHILD="import os; os._exit(5)"), contextlib.redirect_stderr(err):
            assert _post(port, "/api/analyse", {"model": mid}) == (500, {"ok": False, "error": S.MSG_INTERNAL})
        assert "before it could start" in err.getvalue() and "0x00000005" in err.getvalue(), err.getvalue()
        with _patched(S, _CHILD=S._CHILD.replace("os._exit(0)", "os._exit(7)"), JOBS=_job("analyse", "_job_where")):
            st, j = _post(port, "/api/analyse", {"model": mid})   # an answer written in full stands
        assert st == 200 and j["analysis"]["args"] == [os.path.join(B.ROOT, mid)], (st, j)
        st, j = _upload(port, CUT + END, "bozuk.ifc")   # passes the end-marker check, still kills ifcopenshell
        assert st == 200, (st, j)
        bad = j["model"]
        with contextlib.redirect_stderr(io.StringIO()):
            for route in ("/api/analyse", "/api/build", "/api/analyse"):
                assert _post(port, route, {"model": bad, "storeys": ["Kat 0"]}) == \
                    (400, {"ok": False, "error": S.MSG_NOT_IFC}), route
        st, body, _ = _request(port, "GET", "/api/models")
        assert st == 200 and bad in [m["id"] for m in json.loads(body)["models"]]
        err = io.StringIO()
        with _patched(S, JOB_SECONDS=1.0, JOBS=_job("analyse", "_job_sleep", 60)), contextlib.redirect_stderr(err):
            t0 = time.perf_counter()
            assert _post(port, "/api/analyse", {"model": mid}) == (504, {"ok": False, "error": S.MSG_TOO_LONG})
            assert time.perf_counter() - t0 < 15
        assert "stopped" in err.getvalue() and lock.acquire(blocking=False)
        lock.release()
        for name, data in (("kesik.ifc", CUT), ("yarim.ifc", IFC4[:-25])):   # placed by hand, no end marker
            with open(os.path.join(S.UPLOADS, name), "wb") as fh:
                fh.write(data)
            cid = B.rel(os.path.join(S.UPLOADS, name))
            with _patched(S, JOBS={k: (CHILD_JOB, "_job_exit", 3) for k in S.JOBS}):   # a child would answer 400
                for route in ("/api/analyse", "/api/build"):
                    t0 = time.perf_counter()
                    assert _post(port, route, {"model": cid, "storeys": ["Kat 0"]}) == \
                        (400, {"ok": False, "error": S.MSG_CUT}), (name, route)
                    assert time.perf_counter() - t0 < 1.0


def _fetch(port, method, path, host=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request(method, path, body=body, headers={"Host": host or ("127.0.0.1:%d" % port)})
    r = conn.getresponse()
    out = r.status, r.headers, r.read()
    conn.close()
    return out


def test_page_csp_and_nosniff():
    """The page's CSP allows exactly the importmap served (hash of the bytes served, no 'unsafe-inline'), and every
    response, the base class's own errors too, carries X-Content-Type-Options: nosniff."""
    httpd = S.make_server(0)
    port = int(httpd.server_address[1])
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        st, hd, body = _fetch(port, "GET", "/")
        assert st == 200
        m = re.search(rb'<script type="importmap">(.*?)</script>', body, re.S)
        assert m, "the page has its importmap"
        h = base64.b64encode(hashlib.sha256(m.group(1).replace(b"\r\n", b"\n")).digest()).decode("ascii")
        csp = dict(d.strip().split(" ", 1) for d in hd["Content-Security-Policy"].split(";") if d.strip())
        src = csp["script-src"].split()
        assert src[0] == "'self'" and "'sha256-%s'" % h in src, (h, src)
        assert "'unsafe-inline'" not in src and "'unsafe-eval'" not in src
        assert csp["default-src"] == "'self'" and csp["object-src"] == "'none'" and csp["base-uri"] == "'none'"
        assert csp["frame-ancestors"] == "'none'" and csp["style-src"] == "'self' 'unsafe-inline'"
        assert csp["img-src"] == "'self' data: blob:"
        assert _fetch(port, "GET", "/index.html")[1]["Content-Security-Policy"] == hd["Content-Security-Policy"]
        for method, path, host in (("GET", "/", None), ("GET", "/web/app.js", None), ("GET", "/api/models", None),
                                   ("GET", "/nothing", None), ("GET", "/", "evil.example"),
                                   ("POST", "/api/analyse", None), ("PUT", "/", None)):
            st, hd, _ = _fetch(port, method, path, host, b"{}" if method != "GET" else None)
            assert hd.get_all("X-Content-Type-Options") == ["nosniff"], (method, path, st)
    finally:
        httpd.shutdown()
        httpd.server_close()
    crlf = b'<html><script type="importmap">\r\n{ "imports": {} }\r\n</script><script src="/a.js"></script></html>'
    want = base64.b64encode(hashlib.sha256(b'\n{ "imports": {} }\n').digest()).decode("ascii")
    assert "'sha256-%s'" % want in S.csp_for(crlf), "the browser hashes the text with LF line ends"
    assert S.csp_for(b"<p>no script</p>").startswith("default-src 'self'; script-src 'self'; ")


def test_models_skip_temp_and_partial_files():
    tmp = tempfile.mkdtemp(prefix="sim3d_test_")
    try:
        bim, up = os.path.join(tmp, "bim"), os.path.join(tmp, "uploads")
        os.makedirs(bim)
        os.makedirs(up)
        for d, names in ((bim, ["site_structural.ifc.tmp.ifc", "site_structural.ifc", "x.part.ifc"]),
                         (up, ["a.ifc", "upload_k2j3.part", "b.ifc.part", "c.TMP.ifc", "d.Part.ifc"])):
            for nm in names:
                open(os.path.join(d, nm), "wb").close()
        with _patched(S, BIM=bim, UPLOADS=up):
            offered = [(os.path.basename(m["id"]), m["kind"]) for m in S.models() if m["id"].startswith(B.rel(tmp))]
        assert offered == [("site_structural.ifc", "tek binalı statik model"), ("a.ifc", "yüklenen model")], offered
        assert S.clean_name("Kat%201.tmp.ifc") == "Kat_1_tmp.ifc" and S.clean_name("x.PART.IFC") == "x_PART.ifc"
        assert S.clean_name("../../ev il.ifc") == "ev_il.ifc" and S.clean_name("") == "model.ifc"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_allow_host_values():
    """--allow-host takes a DNS name or IPv4 address with its port 1-65535 (required: with one port per entry, the
    scheme the Origin check ignores cannot join two origins), lowercased; nothing else."""
    assert S.allow_host("Machine.tail1234.ts.net:8782") == "machine.tail1234.ts.net:8782"
    assert S.allow_host(" sim.example.ts.net:8782 ") == "sim.example.ts.net:8782"
    assert S.allow_host("100.64.0.7:8782") == "100.64.0.7:8782"
    for bad in ("", " ", "*", "*.ts.net", "a b", "http://x.ts.net", "x.ts.net/", "x.ts.net:", ":8782", "x.ts.net:0",
                "x.ts.net:65536", "x.ts.net:08782", "x.ts.net:87a", "x.ts.net:²", "-x.ts.net", "x-.ts.net",
                "x..ts.net", ".x.ts.net", "x.ts.net.", "[::1]:8782", "x.ts.net:8782:1", "x_y.ts.net", "a" * 64 + ".net",
                "ı.ts.net", "x.ts.net", "100.64.0.7", "null", "NULL", "localhost", "x.ts.net:8782/",
                "x.ts.net:443", "x.ts.net:80"):      # browsers leave a scheme's default port out of Host and Origin
        try:
            S.allow_host(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted %r" % bad)
    for bad, says in (("a b", "not a HOST:PORT: 'a b'"), ("x.ts.net", "not a HOST:PORT: 'x.ts.net'"),
                      ("x.ts.net:443", "--https=8782")):
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                S.main(["--port", "0", "--allow-host", bad])  # refused while the arguments are read, before any bind
        except SystemExit as e:
            assert e.code == 2, e.code
        else:
            raise AssertionError("main() took --allow-host %r" % bad)
        assert says in err.getvalue(), err.getvalue()


def test_allow_host_reaches_the_server():
    """main() hands every --allow-host value to make_server, which checks them before it binds and keeps them
    lowercased."""
    calls = []

    class Stub:
        def serve_forever(self):
            raise KeyboardInterrupt                         # main() returns as after Ctrl+C

        def server_close(self):
            calls.append("closed")

    def fake_make_server(port, extra_hosts=()):
        calls.append((port, list(extra_hosts)))
        return Stub()

    with _patched(S, make_server=fake_make_server), contextlib.redirect_stdout(io.StringIO()):
        S.main(["--port", "8782", "--allow-host", "Desk.Tail.ts.net:8782", "--allow-host", "100.64.0.7:8782"])
    assert calls == [(8782, ["desk.tail.ts.net:8782", "100.64.0.7:8782"]), "closed"], calls

    class Boom:
        def __init__(self, *a, **k):
            raise AssertionError("bound before the bad name was refused")

    with _patched(S, _ExclusiveServer=Boom):
        try:
            S.make_server(0, ["sim.example.ts.net:8782", "a b"])
        except ValueError:
            pass
        else:
            raise AssertionError("make_server took a bad name")
    httpd = S.make_server(0, ["Sim.Example.ts.net:8782"])
    try:
        assert "sim.example.ts.net:8782" in httpd.RequestHandlerClass.hosts
        assert "Sim.Example.ts.net:8782" not in httpd.RequestHandlerClass.hosts
    finally:
        httpd.server_close()


def test_allow_host_is_answered():
    """A server made with an extra Host name answers it (GET, and a POST with a matching Origin, as a private proxy
    such as `tailscale serve` passes them on) and still refuses every other name; without it nothing changes."""
    name = "sim.example.ts.net:8782"
    with _served([name]) as (httpd, port):
        assert _request(port, "GET", "/", host=name)[0] == 200
        assert _request(port, "GET", "/", host=name.upper())[0] == 403     # browsers send the name lowercased
        assert _request(port, "GET", "/")[0] == 200                         # 127.0.0.1 still answered
        assert _request(port, "GET", "/", host="evil.example:8782")[0] == 403
        assert _request(port, "GET", "/", host="sim.example.ts.net")[0] == 403     # the port is part of the name
        bad_model = {"model": "../../secret.ifc"}                           # refused by the body check: 400
        assert _request(port, "POST", "/api/analyse", bad_model, host=name, origin="https://" + name)[0] == 400
        assert _request(port, "POST", "/api/analyse", bad_model, host=name)[0] == 400
        assert _request(port, "POST", "/api/analyse", bad_model, host=name, origin="https://evil.example")[0] == 403
        for other in ("https://sim.example.ts.net", "http://sim.example.ts.net", "https://sim.example.ts.net:8443"):
            assert _request(port, "POST", "/api/analyse", bad_model, host=name, origin=other)[0] == 403, other
        assert _request(port, "POST", "/api/analyse", bad_model, origin="https://" + name)[0] == 400
    with _served() as (httpd, port):
        assert _request(port, "GET", "/", host=name)[0] == 403
        assert _request(port, "POST", "/api/analyse", {"model": "x"}, origin="https://" + name)[0] == 403


# ------------------------------------------------------------------------------------------------ data generation
GEN_CONFIG = {"version": 1, "scene": "e5127354c1703815", "chosen": [2, 3], "list": "realistic",
              "combinations": [["concrete", "stripping"], ["concrete", "concrete"], ["stripping", "starter_bars"]],
              "framesPerCombination": 4, "modeShares": {"target": 0.6, "walk": 0.3, "drone": 0.1},
              "ranges": {"mixedShare": [0.1, 0.9]}, "seed": 7, "estimateBytes": 1000}
DEPTH_CASES = ((0.0, 0), (1.2345, 1235), (70.0, 65535), (float("nan"), 0), (float("inf"), 0), (float("-inf"), 0),
               (-1.0, 0), (1e-9, 1), (0.0004, 1), (0.0006, 1), (2.5, 2500), (65.5, 65500), (65.534, 65534),
               (65.535, 65535))                     # (depth in metres, sent as float32; its value in depth.png)


def _gen_start(port, name, config=GEN_CONFIG):     # GEN_CONFIG is never changed in place
    return _post(port, "/api/datagen/start", {"name": name, "config": config})


def _gen_status(port, name):
    st, raw, _ = _request(port, "GET", "/api/datagen/status/" + name)
    return st, json.loads(raw)


def _depth_mm(d) -> int:
    """depth.png's value for a float32 depth in metres: 0 for sky (not finite, or not above 0), 65535 from 65.535 m on,
    else round(d x 1000) (half to even, in float64) clipped to 1-65534."""
    d = float(d)
    if not math.isfinite(d) or d <= 0:
        return 0
    if d >= 65.535:
        return 65535
    return min(max(round(d * 1000), 1), 65534)


def _frame_arrays(seed=0):
    """Top-down test images of S.FRAME_W x S.FRAME_H: rgba with a brightness ramp down the rows and one chroma (so
    JPEG keeps it closely, and a red-blue swap shows), random classes (255 = sky) and instance ids (0, 1, 256 and
    65535 among them), and depths with DEPTH_CASES first."""
    w, h = S.FRAME_W, S.FRAME_H
    rng = np.random.default_rng(seed)
    base = np.repeat((40 + 150 * np.arange(h) // max(h - 1, 1))[:, None], w, 1)
    rgba = np.stack([base + 60, base, base - 10, np.full_like(base, 255)], -1).astype(np.uint8)
    sem = rng.integers(0, 13, (h, w)).astype(np.uint8)
    sem[0, :3] = 255
    inst = rng.integers(0, 1 << 16, (h, w)).astype(np.uint16)
    inst.flat[:4] = (0, 1, 256, 65535)
    depth = rng.uniform(0.3, 60.0, (h, w)).astype(np.float32)
    depth.flat[:len(DEPTH_CASES)] = [d for d, _ in DEPTH_CASES]
    return rgba, sem, inst, depth


def _frame_body(head: dict, rgba, sem, inst, depth) -> bytes:
    """A frame body as the page sends it: the uint32 LE head length, the UTF-8 JSON head, then rgb (RGBA8), sem
    (uint8), inst (uint16 LE) and depth (float32 LE), each with its rows bottom-up (WebGL order). The arrays given
    are top-down, as the files must hold them."""
    h = json.dumps(head, ensure_ascii=False).encode("utf-8")
    bufs = (np.flipud(a).astype(dt).tobytes() for a, dt in ((rgba, "u1"), (sem, "u1"), (inst, "<u2"), (depth, "<f4")))
    return struct.pack("<I", len(h)) + h + b"".join(bufs)


def _frame_head(port, n, origin=None, host=None) -> bytes:
    return ("POST /api/datagen/frame HTTP/1.1\r\nHost: %s\r\nContent-Type: application/octet-stream\r\n"
            "Content-Length: %d\r\n%s\r\n" % (host or "127.0.0.1:%d" % port, n,
                                              "Origin: %s\r\n" % origin if origin else "")).encode("ascii")


def _send_frame(port, body, origin=None, host=None):
    """POST body to /api/datagen/frame over a raw socket, all of it before the reply is read (as a browser sends
    it): (status, JSON)."""
    return _raw(port, _frame_head(port, len(body), origin, host), [body])


def _files_of(folder) -> dict:
    out = {}
    for n in sorted(os.listdir(folder)):
        with open(os.path.join(folder, n), "rb") as fh:
            out[n] = fh.read()
    return out


def _temp_left(root) -> list:
    return [os.path.join(d, n) for d, dirs, files in os.walk(root) for n in dirs + files if n.endswith(".tmp")]


def test_datagen_start_creates_resumes_and_refuses():
    """POST /api/datagen/start writes datasets/<name>/config.json once: the posted config plus the server's code
    hashes (web/*.js and server.py). The same config resumes the dataset (key order and a codeHashes sent by the page
    do not count); a resume under changed code says so and is logged in resumes.jsonl, and config.json is never
    rewritten. A different config under the same name, a bad name, a bad config, and a run that would leave less than
    DATAGEN_FREE_MARGIN free are refused, with nothing written."""
    with _served() as (httpd, port):
        with _patched(S, DATAGEN_FREE_MARGIN=1 << 62):              # datasets/ does not exist yet: the disk of OUT
            st, j = _gen_start(port, "deneme01")
        assert st == 507 and j["ok"] is False and "boş yer" in j["error"], (st, j)
        assert not os.path.exists(S.DATASETS)
        created = {"ok": True, "name": "deneme01", "resumed": False, "codeChanged": False}
        assert _gen_start(port, "deneme01") == (200, created)
        folder = os.path.join(S.DATASETS, "deneme01")
        assert os.listdir(folder) == ["config.json"]
        with open(os.path.join(folder, "config.json"), "rb") as fh:
            raw = fh.read()
        stored = json.loads(raw.decode("utf-8"))
        hashes = stored.pop("codeHashes")
        assert stored == GEN_CONFIG, stored
        web = ["web/" + n for n in os.listdir(S.WEB) if n.endswith(".js")]
        assert sorted(hashes) == sorted(web + ["server.py"]) and "web/app.js" in hashes, hashes
        for key in ("server.py", "web/app.js"):
            with open(os.path.join(S.HERE, *key.split("/")), "rb") as fh:
                assert hashes[key] == hashlib.sha256(fh.read()).hexdigest()[:16], key
        resumed = {"ok": True, "name": "deneme01", "resumed": True, "codeChanged": False}
        same = dict(reversed(list(GEN_CONFIG.items())), codeHashes={"web/app.js": "0" * 16})
        assert _gen_start(port, "deneme01", same) == (200, resumed)
        for change in ({"seed": 8}, {"framesPerCombination": 5}, {"combinations": GEN_CONFIG["combinations"][:2]},
                       {"ranges": {}}, {"note": "x"}):
            assert _gen_start(port, "deneme01", {**GEN_CONFIG, **change}) == \
                (400, {"ok": False, "error": "Bu adla ayarları farklı bir veri seti var; başka bir ad seç."}), change
        log = os.path.join(folder, "resumes.jsonl")
        assert not os.path.exists(log)
        new = {**hashes, "server.py": "f" * 16}
        with _patched(S, code_hashes=lambda: dict(new)):
            assert _gen_start(port, "deneme01") == (200, {**resumed, "codeChanged": True})
        assert _gen_start(port, "deneme01") == (200, resumed)              # the code of config.json again
        with open(log, encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh.read().splitlines()]
        assert len(lines) == 1 and lines[0]["codeHashes"] == new and lines[0]["time"].startswith("20"), lines
        with open(os.path.join(folder, "config.json"), "rb") as fh:
            assert fh.read() == raw, "config.json is never rewritten"
        bad_name = (400, {"ok": False, "error": S.MSG_BAD_DATASET_NAME})
        for bad in ("../x", "A B", "", "-x", "_x", "x" * 49, "deneme01\n", "deneme/01", "çatı", "con", "nul", "com1",
                    5, None, ["deneme01"]):
            assert _gen_start(port, bad) == bad_name, bad
        assert _gen_start(port, "x" * 48)[0] == 200
        for bad in (None, [], "x", {**GEN_CONFIG, "version": 2}, {**GEN_CONFIG, "version": True},
                    {k: v for k, v in GEN_CONFIG.items() if k != "combinations"}, {**GEN_CONFIG, "combinations": []},
                    {**GEN_CONFIG, "combinations": [["concrete"], "concrete"]}, {**GEN_CONFIG, "combinations": [[]]},
                    {**GEN_CONFIG, "combinations": [["concrete", 1]]},
                    {**GEN_CONFIG, "combinations": [["empty"]] * 1001},
                    {**GEN_CONFIG, "framesPerCombination": 0}, {**GEN_CONFIG, "framesPerCombination": 10001},
                    {**GEN_CONFIG, "framesPerCombination": 4.0}, {**GEN_CONFIG, "framesPerCombination": True},
                    {**GEN_CONFIG, "estimateBytes": -1}, {**GEN_CONFIG, "estimateBytes": "1000"},
                    {k: v for k, v in GEN_CONFIG.items() if k != "estimateBytes"}):
            assert _gen_start(port, "yeni01", bad) == (400, {"ok": False, "error": S.MSG_BAD_CONFIG}), bad
        free = shutil.disk_usage(S.DATASETS).free
        with _patched(S, DATAGEN_FREE_MARGIN=0):                     # the estimate counts too
            st, j = _gen_start(port, "yeni02", {**GEN_CONFIG, "estimateBytes": 2 * free})
        assert st == 507 and "boş yer" in j["error"], (st, j)
        with _patched(S, DATAGEN_FREE_MARGIN=1 << 62):              # and on a resume
            assert _gen_start(port, "deneme01")[0] == 507
        assert sorted(os.listdir(S.DATASETS)) == ["deneme01", "x" * 48]


def test_datagen_frame_writes_every_file_once():
    """POST /api/datagen/frame turns the page's bottom-up buffers into top-down files: rgb.jpg (JPEG quality 92),
    sem.png (uint8) and inst.png (uint16), both exact, and depth.png (uint16 millimetres: 0 for sky, 65535 from
    65.535 m on). meta.json, the head's meta plus the sha256 of each file, is written last inside a temp folder that
    is then renamed into place. The same frame again is refused (409) and nothing is overwritten; with verify the
    frame goes to verify/. The frame slot is free again before each reply; the rename waits for a file held open
    for a moment (a virus scanner on Windows); and cv2 is imported only when a frame is written (the jobs' child
    processes import the server)."""
    import cv2
    with _served() as (httpd, port), _patched(S, FRAME_W=8, FRAME_H=6):
        assert _gen_start(port, "kare01")[0] == 200
        rgba, sem, inst, depth = arrays = _frame_arrays()
        meta = {"mode": "target", "camera": {"x": 1.5, "pitch": 3.0}, "note": "kalıp sökülüyor",
                "instances": [{"id": 3, "state": "stripping_partial", "open_faces": ["+u"]}]}
        head = {"name": "kare01", "combo": 1, "frame": 2, "verify": False, "meta": meta}
        body = _frame_body(head, *arrays)
        assert len(body) == 4 + struct.unpack_from("<I", body)[0] + 8 * 6 * (4 + 1 + 2 + 4)
        final = os.path.join(S.DATASETS, "kare01", "frames", "c001", "f0002")
        seen, cls, free = [], httpd.RequestHandlerClass, []
        real_write, real_send = B._write_json, cls._send

        def write_json(path, obj, **kw):                # meta.json: last, in the temp folder, before the rename
            d = os.path.dirname(path)
            seen.append((os.path.basename(path), os.path.basename(d), sorted(os.listdir(d)), os.path.exists(final)))
            return real_write(path, obj, **kw)

        def send(self, *a, **k):                        # is the frame slot free when the reply goes out?
            ok = cls.datagen_slot.acquire(blocking=False)
            if ok:
                cls.datagen_slot.release()
            free.append(ok)
            return real_send(self, *a, **k)
        with _patched(B, _write_json=write_json), _patched(cls, _send=send):
            assert _send_frame(port, body) == (200, {"ok": True, "frame": "c001/f0002", "verify": False})
            assert _send_frame(port, body) == (409, {"ok": False, "error": "Bu kare zaten kaydedilmiş."})
        assert len(seen) == 1 and seen[0][0] == "meta.json" and re.fullmatch(r"f0002\..+\.tmp", seen[0][1]), seen
        assert seen[0][2:] == (["depth.png", "inst.png", "rgb.jpg", "sem.png"], False), seen
        assert free == [True, True], free
        files = _files_of(final)
        assert sorted(files) == ["depth.png", "inst.png", "meta.json", "rgb.jpg", "sem.png"], sorted(files)
        sha = {n: hashlib.sha256(b).hexdigest() for n, b in files.items() if n != "meta.json"}
        assert json.loads(files["meta.json"].decode("utf-8")) == {**meta, "files": sha}

        def png(name, dtype):
            a = cv2.imdecode(np.frombuffer(files[name], np.uint8), cv2.IMREAD_UNCHANGED)
            assert a.dtype == dtype and a.shape == (6, 8), (name, a.dtype, a.shape)
            return a
        assert np.array_equal(png("sem.png", np.uint8), sem)
        assert np.array_equal(png("inst.png", np.uint16), inst)
        mm = png("depth.png", np.uint16)
        assert [int(v) for v in mm.flat[:len(DEPTH_CASES)]] == [v for _, v in DEPTH_CASES], mm
        assert np.array_equal(mm, np.array([_depth_mm(d) for d in depth.flat], np.uint16).reshape(6, 8))
        bgr = cv2.imdecode(np.frombuffer(files["rgb.jpg"], np.uint8), cv2.IMREAD_COLOR)
        err = np.abs(bgr.astype(int) - rgba[..., 2::-1].astype(int))     # rows top-down, channels B, G, R
        assert bgr.shape == (6, 8, 3) and err.max() <= 6 and err.mean() <= 2, err
        ok, q92 = cv2.imencode(".jpg", np.ascontiguousarray(rgba[..., 2::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        assert ok and files["rgb.jpg"] == q92.tobytes(), "rgb.jpg is the image at JPEG quality 92"
        other = _frame_body({**head, "meta": {"mode": "walk"}}, 255 - rgba, sem, inst ^ 1, depth)
        assert _send_frame(port, other) == (409, {"ok": False, "error": "Bu kare zaten kaydedilmiş."})
        assert _files_of(final) == files, "a frame is never overwritten"
        vbody = _frame_body({**head, "verify": True}, *arrays)
        assert _send_frame(port, vbody) == (200, {"ok": True, "frame": "c001/f0002", "verify": True})
        vdir = os.path.join(S.DATASETS, "kare01", "verify", "c001_f0002")
        assert _files_of(vdir) == files, "the same buffers give the same files"
        assert _send_frame(port, vbody)[0] == 409
        assert sorted(os.listdir(os.path.join(S.DATASETS, "kare01"))) == ["config.json", "frames", "verify"]
        assert os.listdir(os.path.dirname(final)) == ["f0002"] and _temp_left(S.DATASETS) == []
    tmp = tempfile.mkdtemp(prefix="sim3d_test_")
    src, dest = os.path.join(tmp, "f0000.x.tmp"), os.path.join(tmp, "f0000")
    os.makedirs(src)
    with open(os.path.join(src, "rgb.jpg"), "wb") as fh:
        fh.write(b"x")
    held = open(os.path.join(src, "rgb.jpg"), "rb")       # Windows refuses to rename a folder with an open file
    timer = threading.Timer(0.3, held.close)
    try:
        timer.start()
        S._rename_dir(src, dest)
        assert os.path.isdir(dest) and not os.path.exists(src)
        os.makedirs(src)
        try:
            S._rename_dir(src, dest)
        except FileExistsError:
            pass
        else:
            raise AssertionError("a frame folder was replaced")
    finally:
        timer.cancel()
        held.close()
        shutil.rmtree(tmp, ignore_errors=True)
    code = "import sys; sys.path.insert(0, %r); import server; print(sorted({'cv2'} & set(sys.modules)))" % HERE
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and out.stdout.strip() == "[]", (out.returncode, out.stdout, out.stderr[-2000:])


def test_datagen_frame_refusals():
    """A frame is refused, with nothing written and the frame slot free again: a framing, head or length that does
    not fit FRAME_W x FRAME_H (400), an unknown dataset (404), a combination or frame outside the config (400),
    another frame being written (503), a body over MAX_FRAME (413), too little disk (507), a foreign Host or Origin
    (403). A failure while writing leaves no temp folder and no frame (500), and so does a client that drops the
    connection, or stalls, in the middle of the body."""
    with _served() as (httpd, port), _patched(S, FRAME_W=8, FRAME_H=6):
        assert _gen_start(port, "red01")[0] == 200
        arrays = _frame_arrays()

        def body_for(**change):
            return _frame_body({"name": "red01", "combo": 0, "frame": 0, "verify": False, "meta": {}, **change},
                               *arrays)
        good = body_for()
        h = struct.unpack_from("<I", good)[0]
        bufs = good[4 + h:]

        def framed(head: bytes, rest=bufs):
            return struct.pack("<I", len(head)) + head + rest
        bad = (400, {"ok": False, "error": "Geçersiz kare."})
        for body in (b"", b"\x05\x00\x00", good[:-1], good + b"\0", framed(good[4:4 + h], bufs[:-4]),
                     struct.pack("<I", h + 1) + good[4:], struct.pack("<I", len(good)) + good[4:],
                     struct.pack("<I", 0) + good[4:], framed(b"{bozuk"), framed(b"[1, 2]"), framed(b"\xff\xfe{}"),
                     framed(json.dumps({"name": "red01", "combo": 0, "frame": 0}).encode("utf-8")),
                     body_for(combo="0"), body_for(combo=True), body_for(frame=1.0), body_for(frame=None),
                     body_for(verify="evet"), body_for(meta=[1]), body_for(name=5), body_for(name="A B"),
                     body_for(name="../red01")):
            assert _send_frame(port, body) == bad, body[:60]
        # a head over MAX_FRAME_HEAD (1 MiB) is refused before it is decoded, though its framing and JSON are right
        assert S.MAX_FRAME_HEAD == 1024 ** 2
        big = body_for(meta={"pad": "x" * S.MAX_FRAME_HEAD})
        assert _send_frame(port, big) == bad
        edge = json.dumps({"name": "red01", "combo": 0, "frame": 0, "verify": False, "meta": {}}).encode("utf-8")
        edge += b" " * (S.MAX_FRAME_HEAD - len(edge))   # exactly at the limit: taken (JSON may end in spaces)
        assert S.parse_frame(framed(edge))["name"] == "red01"

        def decoded(*a, **kw):
            raise AssertionError("a head over the limit must not be decoded")
        with _patched(S.json, loads=decoded):
            assert S.parse_frame(framed(edge + b" ")) is None and S.parse_frame(big) is None
        assert _send_frame(port, body_for(name="yok01")) == (404, {"ok": False, "error": "Veri seti bulunamadı."})
        for combo, frame in ((3, 0), (-1, 0), (0, 4), (0, -1), (1000, 0), (0, 10000)):
            assert _send_frame(port, body_for(combo=combo, frame=frame)) == \
                (400, {"ok": False, "error": S.MSG_BAD_INDEX}), (combo, frame)
        slot = httpd.RequestHandlerClass.datagen_slot
        slot.acquire()                                  # another frame is being written
        try:
            assert _send_frame(port, good) == \
                (503, {"ok": False, "error": "Şu anda başka bir kare kaydediliyor; bitmesini bekle."})
        finally:
            slot.release()
        with _patched(S, MAX_FRAME=len(good) - 1):      # declared size over the limit: answered at once
            st, j = _send_frame(port, good)
        assert st == 413 and j["ok"] is False and "büyük" in j["error"], (st, j)
        with _patched(S, DATAGEN_FREE_MARGIN=1 << 62):
            st, j = _send_frame(port, good)
        assert st == 507 and j["ok"] is False and "boş yer" in j["error"], (st, j)
        refused = (403, {"ok": False, "error": "İstek reddedildi."})
        assert _send_frame(port, good, origin="http://evil.example") == refused
        assert _send_frame(port, good, host="evil.example:%d" % port) == refused

        def full(path, obj, **kw):
            raise OSError(errno.ENOSPC, "No space left on device")
        err = io.StringIO()
        with _patched(B, _write_json=full), contextlib.redirect_stderr(err):
            assert _send_frame(port, good) == (500, {"ok": False, "error": S.MSG_SAVE_FAILED})
        assert "No space left on device" in err.getvalue()

        def finished():                                 # the frame handler has returned
            ok = slot.acquire(timeout=10)
            if ok:
                slot.release()
            return ok
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(_frame_head(port, len(good)) + good[:len(good) // 2])
        time.sleep(0.3)                                 # the server is reading the body
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("HH" if os.name == "nt" else "ii", 1, 0))
        s.close()                                       # a TCP reset in the middle of the body
        assert finished()
        with _patched(httpd.RequestHandlerClass, timeout=0.5):     # a client that stops sending
            assert _raw(port, _frame_head(port, len(good)), [good[:len(good) // 2]]) == (None, None)
        assert finished()
        root = os.path.join(S.DATASETS, "red01")
        assert sorted(os.listdir(root)) == ["config.json", "frames"], os.listdir(root)
        assert os.listdir(os.path.join(root, "frames")) == ["c000"], "the write failed: no frame, no temp folder"
        assert os.listdir(os.path.join(root, "frames", "c000")) == []
        assert sorted(os.listdir(S.DATASETS)) == ["red01"] and _temp_left(S.DATASETS) == []
        assert slot.acquire(blocking=False), "the frame slot is free after every refusal"
        slot.release()
        assert _send_frame(port, good) == (200, {"ok": True, "frame": "c000/f0000", "verify": False})


def test_datagen_status_lists_done_frames_and_resume_removes_temp():
    """GET /api/datagen/status/<name> gives the stored config, the done frames per combination (folders with their
    final name whose meta.json exists) and the done verify frames; temp folders are never listed. A resumed start
    removes the server's own leftover temp folders of that dataset, under frames/ and verify/, and nothing else; it
    first waits for a frame being written, so that frame's temp folder is never removed under it."""
    with _served() as (httpd, port), _patched(S, FRAME_W=8, FRAME_H=6):
        assert _gen_start(port, "dur01")[0] == 200
        root = os.path.join(S.DATASETS, "dur01")
        with open(os.path.join(root, "config.json"), encoding="utf-8") as fh:
            config = json.load(fh)
        assert _gen_status(port, "dur01") == (200, {"ok": True, "name": "dur01", "config": config, "done": {},
                                                    "verify": []})
        arrays = _frame_arrays()
        for combo, frame, verify in ((0, 2, False), (0, 0, False), (2, 3, False), (2, 3, True), (0, 0, True)):
            body = _frame_body({"name": "dur01", "combo": combo, "frame": frame, "verify": verify, "meta": {}},
                               *arrays)
            assert _send_frame(port, body)[0] == 200, (combo, frame, verify)
        own = [os.path.join(root, "frames", "c000", "f0001.x.tmp"),
               os.path.join(root, "frames", "c001", "f0000.k2j3l4m5.tmp"),
               os.path.join(root, "verify", "c002_f0001.x.tmp")]
        kept = [os.path.join(root, "frames", "c000", "f0003"),           # no meta.json: not done, not a temp folder
                os.path.join(root, "frames", "c000", "keep.tmp"), os.path.join(root, "frames", "keep.tmp"),
                os.path.join(root, "verify", "keep.tmp"),
                os.path.join(S.DATASETS, "baska01", "frames", "c000", "f0001.x.tmp")]     # another dataset's
        for p in own + kept:
            os.makedirs(p)
        for p in own:                                   # a complete-looking temp folder is still not done
            with open(os.path.join(p, "meta.json"), "w", encoding="utf-8") as fh:
                fh.write("{}")
        stray = os.path.join(root, "frames", "c000", "f0002.y.tmp")      # a file, not a folder
        with open(stray, "wb"):
            pass
        want = (200, {"ok": True, "name": "dur01", "config": config, "done": {"c000": [0, 2], "c002": [3]},
                      "verify": ["c000_f0000", "c002_f0003"]})
        assert _gen_status(port, "dur01") == want
        slot = httpd.RequestHandlerClass.datagen_slot
        slot.acquire()                                  # a frame is being written: its temp folder must survive
        try:
            with _patched(S, DATAGEN_WAIT=0.2):
                t0 = time.perf_counter()
                assert _gen_start(port, "dur01") == (503, {"ok": False, "error": S.MSG_FRAME_BUSY})
                assert time.perf_counter() - t0 < 2.0
        finally:
            slot.release()
        assert all(os.path.isdir(p) for p in own)
        assert _gen_start(port, "dur01") == (200, {"ok": True, "name": "dur01", "resumed": True, "codeChanged": False})
        assert not any(os.path.exists(p) for p in own), [p for p in own if os.path.exists(p)]
        assert all(os.path.isdir(p) for p in kept) and os.path.isfile(stray)
        assert _gen_status(port, "dur01") == want
        for bad in ("yok01", "baska01", "A%20B", "..%2Fdur01", "dur01%0A", "dur01/", "", "con"):
            assert _gen_status(port, bad) == (404, {"ok": False, "error": "Veri seti bulunamadı."}), bad
        assert _request(port, "GET", "/api/datagen/status/dur01", host="evil.example:%d" % port)[0] == 403
        assert _request(port, "POST", "/api/datagen/status/dur01", {})[0] == 404


# ------------------------------------------------------------------------------------------------ replay tables
REPLAY_TABLE = {"format": "cmp728-replay/1", "name": "kat9-twin", "kind": "twin", "floor": "Kat_9",
                "scene": "e5127354c1703815", "seed": 1, "note": "çağrı",
                "rows": [{"row": k, "frame": "Kat_9d_%04d.jpg" % k, "t_s": 0.5 * k} for k in range(3)]}


@contextlib.contextmanager
def _replay_folder():
    """A temporary replay folder as S.REPLAY, holding kat9-twin.json and its .sha256 file (the pair replay_table.py
    writes). Yields (folder, the table's bytes, their sha256)."""
    tmp = tempfile.mkdtemp(prefix="sim3d_replay_")
    try:
        raw = json.dumps(REPLAY_TABLE, ensure_ascii=False, indent=1).encode("utf-8")
        sha = hashlib.sha256(raw).hexdigest()
        with open(os.path.join(tmp, "kat9-twin.json"), "wb") as fh:
            fh.write(raw)
        with open(os.path.join(tmp, "kat9-twin.json.sha256"), "w", encoding="utf-8") as fh:
            fh.write(sha)
        with _patched(S, REPLAY=tmp):
            yield tmp, raw, sha
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _replay_config(sha, **change):
    return {"version": 1, "replay": {"table": "kat9-twin", "sha256": sha, "kind": "twin", **change},
            "scene": "e5127354c1703815", "seed": 1, "framesPerCombination": 3, "combinations": [["replay"]],
            "estimateBytes": 1000}


def test_datagen_replay_table_is_served_read_only():
    """GET /api/datagen/replay/<name> serves replay/<name>.json byte for byte as JSON; a table that is not there is
    404 and a name outside ^[a-z0-9-]{1,40}$ is 400, whatever file it would point at. Nothing in the replay folder
    is written, and no other file of it is served."""
    assert S.REPLAY == os.path.join(S.OUT, "replay") and S.REPLAY_NAME.pattern == r"[a-z0-9-]{1,40}"
    with _served() as (httpd, port), _replay_folder() as (folder, raw, sha):
        with open(os.path.join(folder, "gizli.txt"), "w", encoding="utf-8") as fh:
            fh.write("x")
        os.makedirs(os.path.join(folder, "klasor.json"))
        before = sorted(os.listdir(folder))
        st, body, ctype = _request(port, "GET", "/api/datagen/replay/kat9-twin")
        assert (st, body, ctype) == (200, raw, "application/json; charset=utf-8"), (st, ctype)
        assert hashlib.sha256(body).hexdigest() == sha and json.loads(body.decode("utf-8")) == REPLAY_TABLE
        assert _request(port, "GET", "/api/datagen/replay/kat9-twin?x=1")[:2] == (200, raw)
        missing = (404, {"ok": False, "error": "Yeniden oynatma tablosu bulunamadı."})
        for name in ("kat9-mixed", "yok", "0", "x" * 40, "klasor", "gizli"):
            st, body, _ = _request(port, "GET", "/api/datagen/replay/" + name)
            assert (st, json.loads(body)) == missing, name
        bad = (400, {"ok": False, "error": S.MSG_BAD_REPLAY_NAME})
        for name in ("", "Kat9-twin", "kat9_twin", "kat9-twin.json", "kat9-twin.json.sha256", "gizli.txt", "x" * 41,
                     "..%2Fkat9-twin", "%2e%2e/kat9-twin", "kat9-twin/", "a/b", "kat9-twin%0A", "kat9%20twin",
                     "%C3%A7at%C4%B1", "..", "%2e%2e%2f%2e%2e%2fdatasets%2fx%2fconfig", "kat9-twin%00"):
            st, body, _ = _request(port, "GET", "/api/datagen/replay/" + name)
            assert (st, json.loads(body)) == bad, name
        assert _request(port, "GET", "/api/datagen/replay")[0] == 404
        assert _request(port, "GET", "/api/datagen/replay/kat9-twin", host="evil.example:%d" % port)[0] == 403
        for method in ("POST", "PUT", "DELETE"):                    # read-only: no way to write a table
            assert _request(port, method, "/api/datagen/replay/kat9-twin", {"x": 1})[0] in (404, 405, 501), method
        assert sorted(os.listdir(folder)) == before
        with open(os.path.join(folder, "kat9-twin.json"), "rb") as fh:
            assert fh.read() == raw


def test_datagen_start_checks_the_replay_table():
    """A start whose config names a replay table {table, sha256, kind} is taken only when replay/<table>.json is
    there and its bytes have that sha256, on a first start and on a resume; else 400 with the Turkish reason and
    nothing written. A malformed replay entry is a bad config."""
    with _served() as (httpd, port), _replay_folder() as (folder, raw, sha):
        good = _replay_config(sha)
        other = "0" * 64
        assert other != sha
        changed = (400, {"ok": False, "error": "Yeniden oynatma tablosu değişmiş."})
        missing = (400, {"ok": False, "error": "Yeniden oynatma tablosu bulunamadı."})
        assert _gen_start(port, "ikiz01", _replay_config(other)) == changed
        assert _gen_start(port, "ikiz01", _replay_config(sha, table="kat9-mixed")) == missing
        assert not os.path.exists(S.DATASETS), "a refused start writes nothing"
        created = {"ok": True, "name": "ikiz01", "resumed": False, "codeChanged": False}
        assert _gen_start(port, "ikiz01", good) == (200, created)
        with open(os.path.join(S.DATASETS, "ikiz01", "config.json"), encoding="utf-8") as fh:
            stored = json.load(fh)
        assert stored["replay"] == {"table": "kat9-twin", "sha256": sha, "kind": "twin"}, stored
        assert stored["combinations"] == [["replay"]] and stored["framesPerCombination"] == 3
        resumed = (200, {"ok": True, "name": "ikiz01", "resumed": True, "codeChanged": False})
        assert _gen_start(port, "ikiz01", good) == resumed
        st, j = _gen_status(port, "ikiz01")
        assert st == 200 and j["config"]["replay"] == stored["replay"] and j["done"] == {}
        # the same dataset under another table digest or kind is another config
        exists = (400, {"ok": False, "error": S.MSG_DATASET_EXISTS})
        assert _gen_start(port, "ikiz01", _replay_config(other)) == exists
        assert _gen_start(port, "ikiz01", _replay_config(sha, kind="mixed")) == exists
        assert _gen_start(port, "karma01", _replay_config(sha, kind="mixed"))[0] == 200
        # the table changes after the run began: the resume is refused, and goes through again with the old bytes
        path = os.path.join(folder, "kat9-twin.json")
        with open(path, "wb") as fh:
            fh.write(raw + b"\n")
        assert _gen_start(port, "ikiz01", good) == changed
        assert _gen_start(port, "yeni01", good) == changed
        os.remove(path)
        assert _gen_start(port, "ikiz01", good) == missing
        os.makedirs(path)                                           # a folder of that name is no table
        assert _gen_start(port, "ikiz01", good) == missing
        os.rmdir(path)
        with open(path, "wb") as fh:
            fh.write(raw)
        assert _gen_start(port, "ikiz01", good) == resumed
        assert sorted(os.listdir(S.DATASETS)) == ["ikiz01", "karma01"]
        assert os.listdir(os.path.join(S.DATASETS, "ikiz01")) == ["config.json"]
        # a malformed replay entry: a bad config, before any file is looked at
        bad_config = (400, {"ok": False, "error": S.MSG_BAD_CONFIG})
        for rp in (None, "kat9-twin", [], {}, {"table": "kat9-twin", "sha256": sha},
                   {"table": "kat9-twin", "kind": "twin"}, {"sha256": sha, "kind": "twin"},
                   {"table": "kat9-twin", "sha256": sha, "kind": "rows"},
                   {"table": "kat9-twin", "sha256": sha, "kind": None},
                   {"table": "kat9-twin", "sha256": sha, "kind": ["twin"]},
                   {"table": "kat9-twin", "sha256": sha.upper(), "kind": "twin"},
                   {"table": "kat9-twin", "sha256": sha[:63], "kind": "twin"},
                   {"table": "kat9-twin", "sha256": sha + "\n", "kind": "twin"},
                   {"table": "kat9-twin", "sha256": 5, "kind": "twin"},
                   {"table": "../kat9-twin", "sha256": sha, "kind": "twin"},
                   {"table": "kat9-twin.json", "sha256": sha, "kind": "twin"},
                   {"table": "Kat9-twin", "sha256": sha, "kind": "twin"},
                   {"table": "kat9-twin\n", "sha256": sha, "kind": "twin"},
                   {"table": "", "sha256": sha, "kind": "twin"}, {"table": "x" * 41, "sha256": sha, "kind": "twin"},
                   {"table": 7, "sha256": sha, "kind": "twin"}):
            assert _gen_start(port, "yeni02", {**good, "replay": rp}) == bad_config, rp
        # a replay run has one combination (the folder c000)
        assert _gen_start(port, "yeni02", {**good, "combinations": [["replay"], ["replay"]]}) == bad_config
        assert sorted(os.listdir(S.DATASETS)) == ["ikiz01", "karma01"]
        # a config without a replay entry is as before, whatever the replay folder holds
        assert _gen_start(port, "duz01")[0] == 200
        # frames of a replay dataset are stored as c000/f<row:04d>; a row past the table is refused
        with _patched(S, FRAME_W=8, FRAME_H=6):
            rgba, sem, inst, depth = _frame_arrays(3)
            head = {"name": "ikiz01", "combo": 0, "frame": 2, "verify": False,
                    "meta": {"mode": "replay", "replay": {"row": 2}}}
            st, reply = _send_frame(port, _frame_body(head, rgba, sem, inst, depth))
            assert st == 200 and reply["frame"] == "c000/f0002", (st, reply)
            assert os.path.isfile(os.path.join(S.DATASETS, "ikiz01", "frames", "c000", "f0002", "meta.json"))
            st, reply = _send_frame(port, _frame_body({**head, "frame": 3}, rgba, sem, inst, depth))
            assert (st, reply) == (400, {"ok": False, "error": S.MSG_BAD_INDEX}), (st, reply)


def _main() -> None:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("PASS", name, flush=True)
    print("%d of %d tests passed" % (len(tests), len(tests)))


if __name__ == "__main__":
    _main()
