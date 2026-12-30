"""server.py -- the samedata copy of the CMP 728 3D simulator's local server (http://127.0.0.1:8792/).

Copied on 12 Dec 2026 from scripts/cmp728/sim3d/server.py, which stays as it is, so that the browser simulator renders
the frames of a shared plan (docs/superpowers/plans/2026-12-12-same-data-three-sims.md, Task 5). What the copy changes:
- Datasets go to work/out/samedata/browser/<name>/, and replay tables are read from work/out/samedata/plans/, where the
  shared plans (format samedata-plan/1, scripts/samedata/plan.py) lie. 'plan' is a replay kind besides 'twin' and
  'mixed'; a plan start is refused unless the file is a samedata-plan/1 plan whose bytes give the config's sha256 and
  the one in the plan's own <name>.json.sha256 file.
- The default port is 8792; 8782 (the original and its tailnet share) is refused besides 8774, 8780 and 8781.
- three.js is read from the original's vendor folder, scripts/cmp728/sim3d/vendor/node_modules/three.
- Nothing is written under work/out/cmp728: uploads, analyses and builds are refused (403) and no model is offered.
  Of the scene packages only the base scene of the shared plans (SCENE_IDS) is served, never the twin scene.
- config.json and resumes.jsonl are written with LF line endings.
The rest of this text is the original's; where it names a folder or a port, the copy's is given.

The original: written 2026-11-29 for the 3D simulator that the user asked for (protocol Section 36). A tool, not a
study. Review fixes, 2026-11-29: private upload temp files and limits, Turkish-only errors, busy replies, page CSP.
Second round the same day: the STEP end-marker check, and a child process for every analysis and build. 2026-11-30:
the data generation's dataset endpoints (DATAGEN_PLAN.md Task 6).

What it serves
- `/`: the page, web/index.html. Its Content-Security-Policy allows the inline importmap by the sha256 of the bytes
  served, computed per request.
- `/web/<name>`: the page's own files (.js, .css, .html), with tests excluded.
- `/vendor/three/<path>`: three.js 0.170.0 (the original's vendor/node_modules/three), its build/ and examples/jsm/
  folders only.
- `/scenes/<id>/scene.json` and `/scenes/<id>/geometry.bin`: scene packages built by bim_scene.py (the copy: only
  the ids in SCENE_IDS).

The API (JSON)
- The copy refuses `POST /api/upload`, `/api/analyse` and `/api/build` (403) and offers no model; the original:
- `GET /api/models`: the IFC files on offer (a name containing .tmp or .part is never offered):
  - the original site model (work/out/rvt_model_ifc4x3.ifc);
  - the single-building structural model (work/out/cmp728/sim3d/bim/*.ifc);
  - uploaded models (work/out/cmp728/sim3d/uploads/*.ifc).
- `POST /api/upload`: the body is the IFC file. The header X-File-Name carries its URL-encoded name.
  - Only STEP files (ISO-10303-21) are accepted, up to 800 MB, one upload at a time. The last 1 KB must hold the
    STEP end marker END-ISO-10303-21; so a file cut short is refused (reading one can crash ifcopenshell).
  - Refused before anything is written when the disk would keep less than 2 GB free, or uploads/ would pass 6 GB.
  - The body goes to a private temp file (uploads/upload_*.part). It is then renamed to the cleaned name, or to
    name_2.ifc, name_3.ifc and so on; an existing file is never replaced. A body with the same sha256 as an earlier
    upload returns that model instead ("duplicate": true).
- `POST /api/analyse {model}`: buildings, plan clusters and storeys (bim_scene.analyse).
- `POST /api/build {model, building, cluster, storeys}`: builds or reuses a scene package and returns its id.
- Both refuse a model whose last 1 KB lacks the end marker (a file placed by hand). Each runs in a child process of
  its own (python -B), stopped after 20 minutes, so a native crash or hang inside ifcopenshell cannot take the server
  down: a child that dies during the job gets the unreadable-IFC message (400), one that runs too long 504, and one
  that cannot even start the job 500.
- Data generation (CONTRACT.md, Dataset endpoints), into work/out/samedata/browser/<name>/:
  - `POST /api/datagen/start {name, config}`: writes config.json once (the config plus the code hashes), or
    resumes a dataset with the same config; refuses a run that would leave less than 20 GB free.
  - `POST /api/datagen/frame`: one frame's raw buffers (binary, up to 64 MB, one frame at a time). The server
    encodes them with OpenCV into a private temp folder, writes meta.json last and renames the folder into place;
    an existing frame is never replaced (409).
  - `GET /api/datagen/status/<name>`: the config and the frames done, for resuming.
  - `GET /api/datagen/replay/<name>`: the replay table or plan work/out/samedata/plans/<name>.json, read-only (name:
    ^[A-Za-z0-9_-]{1,40}$, plan.py's plain names; the original takes ^[a-z0-9-]{1,40}$). A start whose config names
    a replay table {table, sha256, kind} is refused when the table
    file is missing or its sha256 differs (TWIN_DESIGN.md 8.2); of kind 'plan' also when it is no samedata-plan/1
    file or its <name>.json.sha256 file is missing or names other bytes.
- A refusal is {"ok": false, "error": <plain Turkish>}. Only the server's own refusals and bim_scene.UserError
  messages reach the page; an unreadable IFC gets one fixed message; anything else is 500 'Sunucu hatası.', with
  the traceback on the console.

Safety
- Binds 127.0.0.1 only and takes the port exclusively.
- Refuses ports 8774 (the PhD blind-check page), 8780 (the Kat_1 label page), 8781 (the 2D walk viewer) and 8782
  (the original 3D simulator).
- Answers only requests whose Host names this address, or a HOST:PORT given with --allow-host (for a private proxy
  on an explicit port in front of the server that passes the browser's Host on, such as
  `tailscale serve --https=8782`); a POST that carries an Origin header must name one of them too.
- Serves only allow-listed paths; every response carries X-Content-Type-Options: nosniff.
- Runs one analysis or build at a time; another request waits at most 2 s, then gets 503.
- A refused request body is read away (for a few seconds at most) around the reply, so the reply is not lost to
  the TCP reset that closing a socket with unread data causes.
- Threaded, with a 60 s socket timeout.

Reads (the copy): its own web files, the original's vendored three.js, the scene packages of SCENE_IDS and the plans
of work/out/samedata/plans/.
Writes (the copy): only under work/out/samedata/browser/.

CLI: PYTHONIOENCODING=utf-8 python -B scripts/samedata/sim3d/server.py [--port 8792] [--allow-host HOST:PORT ...]
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import importlib
import json
import math
import mimetypes
import os
import pickle
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import ifcopenshell

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bim_scene  # noqa: E402

ROOT = bim_scene.ROOT
WEB = os.path.join(HERE, "web")
# the copy reads three.js from the original's vendor folder (scripts/cmp728/sim3d stays as it is)
THREE = os.path.join(ROOT, "scripts", "cmp728", "sim3d", "vendor", "node_modules", "three")
OUT = bim_scene.OUT                                 # the original's folder: the copy writes nothing there
UPLOADS = os.path.join(OUT, "uploads")
BIM = os.path.join(OUT, "bim")
SAMEDATA = os.path.join(ROOT, "work", "out", "samedata")
DATASETS = os.path.join(SAMEDATA, "browser")        # the copy's datasets: <name>/config.json, frames/, verify/
REPLAY = os.path.join(SAMEDATA, "plans")            # shared plans (scripts/samedata/plan.py): <name>.json, read-only here
SITE_IFC = os.path.join(ROOT, "work", "out", "rvt_model_ifc4x3.ifc")
HOST, DEFAULT_PORT = "127.0.0.1", 8792
RESERVED_PORTS = {8774: "the PhD blind-check page", 8780: "the Kat_1 label page", 8781: "the 2D walk viewer",
                  8782: "the original 3D simulator and its tailnet share"}
SCENE_IDS = frozenset({"e5127354c1703815"})         # the scenes the copy serves: the shared plans' base scene only
READ_ONLY_POSTS = ("/api/upload", "/api/analyse", "/api/build")    # they would write under work/out/cmp728: refused
MAX_JSON, MAX_UPLOAD = 64 * 1024, 800 * 1024 * 1024
MAX_FRAME = 64 * 1024 ** 2                          # a data generation frame body (about 23 MB at 1920 x 1080)
MAX_FRAME_HEAD = 1024 ** 2                          # its JSON head (the page's meta.json is some hundred KB at most)
UPLOAD_FREE_MARGIN = 2 * 1024 ** 3                  # an upload must leave at least this much free on the disk
UPLOAD_TOTAL_MAX = 6 * 1024 ** 3                    # every file in uploads/ together, the new upload included
DATAGEN_FREE_MARGIN = 20 * 1024 ** 3                # a dataset run, and each of its frames, must leave this much free
DATAGEN_WAIT = 5.0                                  # a dataset start waits this long for a frame being written
DATAGEN_MAX_COMBOS, DATAGEN_MAX_FRAMES = 1000, 10000    # per dataset, so the folder names stay c%03d and f%04d
FRAME_W, FRAME_H = 1920, 1080                       # the pixels of each frame buffer (croprule's frame)
FRAME_BUFFERS = (("rgb", 4, 1, "u1"), ("sem", 1, 1, "u1"), ("inst", 1, 2, "<u2"), ("depth", 1, 4, "<f4"))
JPEG_QUALITY = 92                                   # rgb.jpg; FRAME_BUFFERS: (name, channels, bytes each, dtype)
DRAIN_SECONDS = 5.0                                 # a refused body is read away this long before and after the reply
HEAVY_WAIT = 2.0                                    # an analysis or build waits this long for the running one
JOB_SECONDS = 20 * 60                               # an analysis or build child process is stopped after this
SOCKET_TIMEOUT = 60.0
STEP_MAGIC = b"ISO-10303-21"
STEP_END, STEP_TAIL = b"END-ISO-10303-21;", 1024    # the end marker of a STEP file, looked for in its last 1 KB
JOBS = {"analyse": ("server", "_job_analyse"),      # what the child process runs: (module, function, leading args)
        "build": ("server", "_job_build")}
WEB_NAME = re.compile(r"^[a-z0-9_-]+\.(js|css|html)$")
THREE_PATH = re.compile(r"^(build|examples/jsm)/[A-Za-z0-9_./-]+\.js$")
SCENE_PATH = re.compile(r"^([0-9a-f]{16})/(scene\.json|geometry\.bin)$")
DATASET_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
# a replay table's or plan's name (fullmatch): the copy takes plan.py's plain names (letters, digits, '_' and '-'), at
# most 40 characters; still no dot and no separator, so no path can be made of it
REPLAY_NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
REPLAY_KINDS = ("twin", "mixed", "plan")
PLAN_FORMAT = "samedata-plan/1"                         # a shared plan (scripts/samedata/plan.py), replay kind 'plan'
DEVICE_NAME = re.compile(r"con|prn|aux|nul|com[0-9]|lpt[0-9]")    # names Windows keeps for devices, never folders
COMBO_DIR, FRAME_DIR = re.compile(r"c[0-9]{3}"), re.compile(r"f[0-9]{4}")     # a dataset's folders, and its
VERIFY_DIR = re.compile(r"c[0-9]{3}_f[0-9]{4}")                               # temp folders (tempfile.mkdtemp)
FRAME_TMP, VERIFY_TMP = re.compile(r"f[0-9]{4}\..*\.tmp"), re.compile(r"c[0-9]{3}_f[0-9]{4}\..*\.tmp")
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
ALLOW_HOST = re.compile(r"(%s(?:\.%s)*):([1-9][0-9]{0,4})" % (_LABEL, _LABEL))
INLINE_SCRIPT = re.compile(rb"<script\b([^>]*)>(.*?)</script\s*>", re.S | re.I)
SRC_ATTR = re.compile(rb"\bsrc\s*=", re.I)
CSP_REST = ("style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; object-src 'none'; base-uri 'none'; "
            "frame-ancestors 'none'")
CTYPE = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".html": "text/html; charset=utf-8", ".json": "application/json; charset=utf-8",
         ".bin": "application/octet-stream"}
MSG_UPLOAD_BUSY = "Şu anda başka bir yükleme sürüyor; bitmesini bekle."
MSG_HEAVY_BUSY = "Sunucu şu anda başka bir işlem yapıyor; biraz sonra yeniden dene."
MSG_SAVE_FAILED = "Dosya kaydedilemedi: diskte yer kalmamış olabilir."
MSG_NOT_IFC = "Bu dosya IFC olarak okunamadı ya da şeması desteklenmiyor."
MSG_CUT = "Dosya yarım görünüyor: IFC dosyasının sonu eksik; dosyayı yeniden kaydedip yükle."
MSG_TOO_LONG = "İşlem %d dakikada bitmediği için durduruldu." % (JOB_SECONDS // 60)
MSG_INTERNAL = "Sunucu hatası."
MSG_BAD_DATASET_NAME = ("Veri seti adı geçersiz: en çok 48 karakter; yalnız küçük harf (ç, ğ, ı, ö, ş, ü olmadan), "
                        "rakam, - ve _; ilk karakter harf ya da rakam olmalı. con, nul gibi aygıt adları kullanılamaz.")
MSG_BAD_CONFIG = "Veri seti ayarları geçersiz."
MSG_DATASET_EXISTS = "Bu adla ayarları farklı bir veri seti var; başka bir ad seç."
MSG_DATASET_SPACE = "Diskte yeterli boş yer yok: bu veri seti yaklaşık %s tutacak ve diskte en az %s boş kalmalı."
MSG_NO_DATASET = "Veri seti bulunamadı."
MSG_BAD_REPLAY_NAME = "Yeniden oynatma tablosunun adı geçersiz."
MSG_NO_REPLAY = "Yeniden oynatma tablosu bulunamadı."
MSG_REPLAY_CHANGED = "Yeniden oynatma tablosu değişmiş."
MSG_NOT_PLAN = "Bu dosya paylaşılan bir plan değil (samedata-plan/1 bekleniyordu)."
MSG_PLAN_SHA = "Planın .sha256 dosyası yok ya da planın baytlarına uymuyor."
MSG_READ_ONLY = ("Bu kopya yalnız var olan sahneleri yükler ve paylaşılan planları çalıştırır; model yükleme, inceleme "
                 "ve sahne kurma kapalı.")
MSG_FRAME_BUSY = "Şu anda başka bir kare kaydediliyor; bitmesini bekle."
MSG_FRAME_TOO_BIG = "Kare verisi çok büyük (en çok %s)."
MSG_FRAME_SPACE = "Diskte yeterli boş yer yok; kare kaydedilmedi (diskte en az %s boş kalmalı)."
MSG_BAD_FRAME = "Geçersiz kare."
MSG_BAD_INDEX = "Bu veri setinde böyle bir kombinasyon ya da kare yok."
MSG_FRAME_EXISTS = "Bu kare zaten kaydedilmiş."
IFC_ERRORS = tuple(e for e in (getattr(ifcopenshell, "Error", None), getattr(ifcopenshell, "SchemaError", None))
                   if isinstance(e, type) and issubclass(e, Exception))   # unreadable file or unsupported schema


class BadRequest(ValueError):
    """A refused request; the message is plain Turkish for the page."""


class _ClientGone(Exception):
    """Reading the request body failed (reset, abort or timeout): nobody is left to answer."""


def _offered(name: str) -> bool:
    """An IFC name that may be offered: *.ifc, never a temp or partial file (.tmp or .part anywhere in the name)."""
    low = name.lower()
    return low.endswith(".ifc") and ".tmp" not in low and ".part" not in low


def models() -> list[dict]:
    """The IFC files on offer: none in the copy, which analyses and builds nothing (READ_ONLY_POSTS) and so lists no
    folder under work/out. (The original offers the site model, the structural model and the uploads, as
    [{id, name, kind, size_mb}].)"""
    return []


def model_path(model_id) -> str:
    if not isinstance(model_id, str):
        raise BadRequest("Model seçilmedi.")
    for m in models():
        if m["id"] == model_id:
            return os.path.join(ROOT, model_id)
    raise BadRequest("Model bulunamadı.")


def clean_name(name: str) -> str:
    """The saved name of an upload: [A-Za-z0-9._-], at most 80 characters before .ifc, never containing .tmp or
    .part (models() would hide it)."""
    base = os.path.basename(urllib.parse.unquote(name or "")).strip()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(base)[0])[:80].strip("._") or "model"
    return re.sub(r"\.(?=tmp|part)", "_", stem, flags=re.I) + ".ifc"


def _index(v, msg: str) -> int:
    """A building or cluster index from the request: an int (not a bool), >= 0."""
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise BadRequest(msg)
    return v


def _storeys(v) -> list[str]:
    if not isinstance(v, list) or not v:
        raise BadRequest("En az bir kat seçmelisin.")
    if not all(isinstance(s, str) for s in v):
        raise BadRequest("Kat seçimi geçersiz.")
    return v


def _check_complete(path: str) -> None:
    """Refuse an IFC whose last STEP_TAIL bytes lack the STEP end marker: a file cut short (ifcopenshell can crash
    on one that ends inside a quoted string, and reads one cut elsewhere as a partial model)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, fh.seek(0, os.SEEK_END) - STEP_TAIL))
            tail = fh.read()
    except FileNotFoundError:
        raise BadRequest("Model bulunamadı.") from None
    if STEP_END not in tail:
        raise BadRequest(MSG_CUT)


def csp_for(html: bytes) -> str:
    """The Content-Security-Policy of a page. Its inline scripts (the importmap) are allowed by the sha256 of their
    text, taken from the bytes served. The browser hashes the text after the HTML parser has turned CR LF and CR
    into LF, so that form is hashed too."""
    hashes = []
    for m in INLINE_SCRIPT.finditer(html):
        if SRC_ATTR.search(m.group(1)):
            continue
        text = m.group(2)
        for t in (text.replace(b"\r\n", b"\n").replace(b"\r", b"\n"), text):
            h = "'sha256-%s'" % base64.b64encode(hashlib.sha256(t).digest()).decode("ascii")
            if h not in hashes:
                hashes.append(h)
    return "default-src 'self'; script-src %s; %s" % (" ".join(["'self'"] + hashes), CSP_REST)


# ------------------------------------------------------------------------------------------------ child process
# Every analysis and build runs in a child process of its own, so a native crash or hang inside ifcopenshell (a cut
# or broken IFC can kill the process that reads it) ends only that child. The child is a plain `python -B -c` that
# imports this module by name: it never imports the parent's main script, whatever that is. It ends with os._exit
# once its outcome is written, so nothing at interpreter shutdown can turn a finished job into a failed one.
_CHILD = ("import os, sys; sys.path.insert(0, %r); import server; server._child_main(); sys.stderr.flush(); "
          "os._exit(0)" % HERE)
_STARTED = b"S"                                     # written by the child just before it runs the job


def _job_analyse(ifc: str) -> dict:
    return bim_scene.public(bim_scene.analyse(ifc))


def _job_build(ifc: str, building: int, cluster: int, storeys: list) -> str:
    return bim_scene.build(ifc, building, cluster, storeys)


def _child_main() -> None:
    """The child: reads one pickled job (a JOBS entry, its arguments, bim_scene's cache and scene folders) from
    stdin. Writes _STARTED to stdout just before running it, then one pickled outcome: ("ok", result), ("user",
    UserError message), ("ifc", None) for an unreadable IFC or schema, or ("error", traceback text)."""
    out = os.fdopen(os.dup(1), "wb")               # the outcome's own copy of stdout ...
    try:
        os.dup2(2, 1)                               # ... and any other output to stdout goes to the console
    except OSError:
        nul = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nul, 1)
        os.close(nul)
    sys.stdout = sys.stderr
    if os.name == "nt":                             # a crash ends the child at once, with no error dialog
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x0003)  # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX
    try:
        spec, args, bim_scene.CACHE, bim_scene.SCENES = pickle.loads(sys.stdin.buffer.read())
        mod, name, *lead = spec
        job = getattr(importlib.import_module(mod), name)
        out.write(_STARTED)
        out.flush()
        res = ("ok", job(*lead, *args))
    except bim_scene.UserError as e:
        res = ("user", str(e))
    except IFC_ERRORS:
        res = ("ifc", None)
    except Exception:
        res = ("error", traceback.format_exc())
    try:
        data = pickle.dumps(res)
    except Exception:                               # a result that cannot be sent back
        data = pickle.dumps(("error", traceback.format_exc()))
    out.write(data)
    out.flush()


def _run_child(spec: tuple, args: tuple) -> tuple:
    """Run one JOBS job in a child process for at most JOB_SECONDS. Returns the child's outcome (see _child_main);
    ("died", exit code) when it ended during the job without one; ("broken", exit code) when it ended before the
    job started (it could not start Python or import the server); or ("timeout", None) when it was stopped."""
    payload = pickle.dumps((spec, args, bim_scene.CACHE, bim_scene.SCENES))
    p = subprocess.Popen([sys.executable, "-B", "-c", _CHILD], cwd=HERE, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE)
    try:
        out, _ = p.communicate(payload, timeout=JOB_SECONDS)
    except subprocess.TimeoutExpired:
        return "timeout", None
    finally:
        if p.poll() is None:                        # stopped: over time, or the wait itself failed
            p.kill()
            p.communicate()
    started = out.startswith(_STARTED)              # a pickle of protocol 2 and up starts with 0x80, never with it
    try:
        res = pickle.loads(out[len(_STARTED):] if started else out)
        if isinstance(res, tuple) and len(res) == 2:
            return res                              # written in full: the exit code no longer matters
    except Exception:
        pass
    return ("died" if started else "broken"), p.returncode


# ------------------------------------------------------------------------------------------------ upload storage
_DIGESTS: dict = {}                                 # path -> ((size, mtime_ns), sha256) of uploads already hashed


def _size_text(nbytes: int) -> str:
    gb = nbytes / 1024 ** 3
    return ("%g GB" % round(gb, 1)) if gb >= 1 else ("%g MB" % round(nbytes / 1024 ** 2, 1))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _space_refusal(n: int):
    """(code, Turkish message) when an upload of n bytes must be refused for disk space, else None."""
    if shutil.disk_usage(UPLOADS).free < n + UPLOAD_FREE_MARGIN:
        return 507, "Diskte yeterli boş yer yok; dosya kaydedilemedi."
    used = 0
    with os.scandir(UPLOADS) as it:
        for e in it:
            if e.is_file(follow_symlinks=False):
                used += e.stat(follow_symlinks=False).st_size
    if used + n > UPLOAD_TOTAL_MAX:
        return 413, "Yüklenen modeller için ayrılan yer doldu (en çok %s)." % _size_text(UPLOAD_TOTAL_MAX)
    return None


def _new_part():
    """A private temp file in uploads/ for one upload: (open binary file, path). Its name ends in .part."""
    fd, path = tempfile.mkstemp(dir=UPLOADS, prefix="upload_", suffix=".part")
    try:
        return os.fdopen(fd, "wb"), path
    except BaseException:
        os.close(fd)
        os.remove(path)
        raise


def _same_upload(size: int, sha: str) -> str | None:
    """An earlier upload with the same bytes (same size and sha256), or None. Digests are kept per (size, mtime)."""
    for p in sorted(os.listdir(UPLOADS)):
        path = os.path.join(UPLOADS, p)
        try:
            st = os.stat(path)
            if not _offered(p) or not stat.S_ISREG(st.st_mode) or st.st_size != size:
                continue
            key = (st.st_size, st.st_mtime_ns)
            hit = _DIGESTS.get(path)
            if hit is None or hit[0] != key:
                hit = _DIGESTS[path] = (key, _sha256_file(path))
        except OSError:
            continue
        if hit[1] == sha:
            return path
    return None


def _rename_new(src: str, dest: str) -> None:
    """Rename the file src to dest, claimed atomically: FileExistsError when dest exists, which is never replaced,
    even when another writer claims it at the same moment."""
    if os.name == "nt":
        os.rename(src, dest)                        # Windows: FileExistsError when dest exists, never replaces it
    else:
        os.link(src, dest)                          # POSIX rename would replace dest; a hard link fails instead
        try:
            os.remove(src)
        except OSError:
            pass


def _claim(src: str, stem: str) -> str:
    """Rename src to stem.ifc, or stem_2.ifc, stem_3.ifc and so on: the first free name, claimed atomically. An
    existing file is never replaced, even when another upload claims names at the same moment."""
    for k in range(1, 10000):
        dest = stem + (".ifc" if k == 1 else "_%d.ifc" % k)
        try:
            _rename_new(src, dest)
            return dest
        except FileExistsError:
            continue
    raise OSError("no free name for the upload")


# ------------------------------------------------------------------------------------------------ data generation
# The data generation mode's datasets (CONTRACT.md, Dataset endpoints). DATASETS/<name>/ holds config.json (written
# once), resumes.jsonl (one line per resume under changed code), frames/c%03d/f%04d/ and verify/c%03d_f%04d/. A frame
# folder is written as a private temp folder next to it (<leaf>.*.tmp), meta.json last, and then renamed into place:
# a frame is done exactly when its folder, and so its meta.json, exists. cv2 and numpy are imported only where a frame
# is encoded, since the analysis and build child processes import this module.
def dataset_name_ok(name) -> bool:
    """A dataset name: DATASET_NAME in full (no trailing newline), and not a device name Windows keeps (nul, con,
    com1, ...), which can name no folder."""
    return isinstance(name, str) and DATASET_NAME.fullmatch(name) is not None and not DEVICE_NAME.fullmatch(name)


def code_hashes() -> dict:
    """sha256[:16] of the generating code, keyed by the path under sim3d/: every web/*.js (the *.test.mjs tests are
    not .js) and server.py."""
    out = {"web/" + n: _sha256_file(os.path.join(WEB, n))[:16]
           for n in sorted(os.listdir(WEB)) if n.endswith(".js") and os.path.isfile(os.path.join(WEB, n))}
    out["server.py"] = _sha256_file(os.path.abspath(__file__))[:16]
    return out


def _datagen_config(config) -> dict:
    """The posted dataset config, checked for what the server uses: version 1; 1 to DATAGEN_MAX_COMBOS combinations,
    each a non-empty list of state keys; framesPerCombination 1 to DATAGEN_MAX_FRAMES; estimateBytes >= 0. The rest is
    kept as sent; a codeHashes of the page's own is dropped (the server writes its own).
    A replay run (TWIN_DESIGN.md 8.2) also sends replay {table, sha256, kind}: a table name (REPLAY_NAME), the 64
    lowercase hex digits of the table file's sha256 and 'twin' or 'mixed'; it then has exactly one combination, the
    folder c000, whose frames are the table's rows. A replay entry of any other shape is a bad config."""
    def whole(v, lo, hi) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi
    if not isinstance(config, dict):
        raise BadRequest(MSG_BAD_CONFIG)
    combos, est = config.get("combinations"), config.get("estimateBytes")
    if not (whole(config.get("version"), 1, 1) and whole(config.get("framesPerCombination"), 1, DATAGEN_MAX_FRAMES)
            and isinstance(combos, list) and 1 <= len(combos) <= DATAGEN_MAX_COMBOS
            and all(isinstance(c, list) and c and all(isinstance(s, str) for s in c) for c in combos)
            and (whole(est, 0, math.inf) or (isinstance(est, float) and math.isfinite(est) and est >= 0))):
        raise BadRequest(MSG_BAD_CONFIG)
    if "replay" in config:
        rp = config["replay"]
        if not (isinstance(rp, dict) and isinstance(rp.get("table"), str) and REPLAY_NAME.fullmatch(rp["table"])
                and isinstance(rp.get("sha256"), str) and SHA256_HEX.fullmatch(rp["sha256"])
                and isinstance(rp.get("kind"), str) and rp["kind"] in REPLAY_KINDS and len(combos) == 1):
            raise BadRequest(MSG_BAD_CONFIG)
    return {k: v for k, v in config.items() if k != "codeHashes"}


def replay_path(name) -> str | None:
    """The file of the replay table `name`, REPLAY/<name>.json, or None when name is not a table name (REPLAY_NAME
    in full: lowercase letters, digits and '-', so no path can be made of it). The file need not exist."""
    if not isinstance(name, str) or REPLAY_NAME.fullmatch(name) is None:
        return None
    return os.path.join(REPLAY, name + ".json")


def _replay_refusal(config: dict) -> str | None:
    """Why a checked config's replay table cannot be used, as a Turkish message, or None (also for a config without a
    replay entry): the table file is missing, or the sha256 of its bytes is not the config's, so the table changed
    after the config was made. A plan (kind 'plan') must also be a samedata-plan/1 file whose sha256 is the one its
    own <name>.json.sha256 file gives (_plan_refusal). The table is only read."""
    rp = config.get("replay")
    if rp is None:
        return None
    path = replay_path(rp["table"])
    try:
        if path is None or not os.path.isfile(path):
            return MSG_NO_REPLAY
        digest = _sha256_file(path)
        if digest != rp["sha256"]:
            return MSG_REPLAY_CHANGED
        return _plan_refusal(path, digest) if rp["kind"] == "plan" else None
    except OSError:
        return MSG_NO_REPLAY


def _plan_refusal(path: str, digest: str) -> str | None:
    """Why the file at path (whose bytes give digest) is no usable shared plan, or None: it is not a JSON object of
    format PLAN_FORMAT (MSG_NOT_PLAN), or path + '.sha256' is missing or its first word is not digest (MSG_PLAN_SHA;
    plans are compared by the sha256 of their bytes, so a plan with no matching .sha256 was rewritten or is not one)."""
    try:
        with open(path, "rb") as fh:
            plan = json.loads(fh.read().decode("utf-8"))
    except (ValueError, RecursionError):            # UnicodeDecodeError and JSONDecodeError are ValueErrors
        return MSG_NOT_PLAN
    if not isinstance(plan, dict) or plan.get("format") != PLAN_FORMAT:
        return MSG_NOT_PLAN
    try:
        with open(path + ".sha256", "rb") as fh:
            words = fh.read(4096).decode("ascii", "replace").split()
    except FileNotFoundError:
        return MSG_PLAN_SHA
    return None if words and words[0].lower() == digest else MSG_PLAN_SHA


def _canonical(config: dict) -> str:
    """A config as a resume compares it: JSON with sorted keys, without codeHashes."""
    return json.dumps({k: v for k, v in config.items() if k != "codeHashes"}, sort_keys=True)


def _datagen_free() -> int:
    """The free bytes on the disk of DATASETS (of ROOT until DATASETS exists; the copy never asks about OUT)."""
    return shutil.disk_usage(DATASETS if os.path.isdir(DATASETS) else ROOT).free


def _read_config(folder: str):
    """A dataset folder's config.json, or None when it has none."""
    try:
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _write_new_json(path: str, obj) -> None:
    """Write JSON into a file that must not exist yet: a temp file in the same folder, flushed and fsynced, then
    renamed onto path with _rename_new (FileExistsError when path exists; it is never replaced)."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:     # LF on Windows too (the copy)
            json.dump(obj, fh, ensure_ascii=False, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        _rename_new(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass


def _names(folder: str) -> list:
    """The sorted entry names of a folder; [] when it does not exist."""
    try:
        return sorted(os.listdir(folder))
    except (FileNotFoundError, NotADirectoryError):
        return []


def _remove_temp(folder: str) -> None:
    """Remove the server's own leftover temp folders of a dataset, frames never finished: frames/c###/f####.*.tmp
    and verify/c###_f####.*.tmp. Nothing else is touched (rmtree never follows a link or junction)."""
    frames = os.path.join(folder, "frames")
    places = [(os.path.join(frames, c), FRAME_TMP) for c in _names(frames) if COMBO_DIR.fullmatch(c)]
    places.append((os.path.join(folder, "verify"), VERIFY_TMP))
    for parent, pattern in places:
        for n in _names(parent):
            p = os.path.join(parent, n)
            if pattern.fullmatch(n) and os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p, ignore_errors=True)


def _done(folder: str) -> tuple:
    """A dataset's done frames, {'c000': [0, 1, ...]} for each combination with at least one, and its done verify
    frames, ['c000_f0001', ...]: the folders with their final name (a temp folder never counts) whose meta.json
    exists."""
    frames, verify = os.path.join(folder, "frames"), os.path.join(folder, "verify")
    done = {}
    for c in _names(frames):
        if COMBO_DIR.fullmatch(c):
            got = [int(f[1:]) for f in _names(os.path.join(frames, c))
                   if FRAME_DIR.fullmatch(f) and os.path.isfile(os.path.join(frames, c, f, "meta.json"))]
            if got:
                done[c] = got
    return done, [v for v in _names(verify)
                  if VERIFY_DIR.fullmatch(v) and os.path.isfile(os.path.join(verify, v, "meta.json"))]


def start_dataset(name: str, config: dict) -> tuple:
    """Create or resume the dataset `name` (a checked name and config): returns (HTTP code, reply).
    - A new name gets its folder and config.json: the config plus codeHashes, written once.
    - The same config as the stored one (compared by _canonical) resumes the dataset: the server's leftover temp
      folders are removed; when the code hashes now differ from config.json's, the reply says codeChanged and
      resumes.jsonl gets a line {time, codeHashes}. config.json is never rewritten.
    - A different config is refused (400), and so is a run that would leave less than DATAGEN_FREE_MARGIN free
      (507).
    - A replay config (config.replay) is refused (400) when its table file is missing or its sha256 is not the
      config's (_replay_refusal), on a first start and on every resume.
    The caller holds the frame slot, so no frame of this server is being written meanwhile."""
    folder = os.path.join(DATASETS, name)

    def same(stored) -> bool:
        return isinstance(stored, dict) and _canonical(stored) == _canonical(config)
    stored = _read_config(folder)
    if stored is not None and not same(stored):
        return 400, {"ok": False, "error": MSG_DATASET_EXISTS}
    refused = _replay_refusal(config)
    if refused:
        return 400, {"ok": False, "error": refused}
    if _datagen_free() < config["estimateBytes"] + DATAGEN_FREE_MARGIN:
        sizes = (_size_text(config["estimateBytes"]), _size_text(DATAGEN_FREE_MARGIN))
        return 507, {"ok": False, "error": MSG_DATASET_SPACE % sizes}
    hashes = code_hashes()
    if stored is None:
        os.makedirs(folder, exist_ok=True)
        try:
            _write_new_json(os.path.join(folder, "config.json"), {**config, "codeHashes": hashes})
            return 200, {"ok": True, "name": name, "resumed": False, "codeChanged": False}
        except FileExistsError:                     # another server wrote it a moment ago: compare with that one
            stored = _read_config(folder)
            if not same(stored):
                return 400, {"ok": False, "error": MSG_DATASET_EXISTS}
    _remove_temp(folder)
    changed = stored.get("codeHashes") != hashes
    if changed:
        line = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "codeHashes": hashes}
        with open(os.path.join(folder, "resumes.jsonl"), "a", encoding="utf-8", newline="") as fh:   # LF (the copy)
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return 200, {"ok": True, "name": name, "resumed": True, "codeChanged": changed}


def frame_bytes() -> int:
    """The bytes of a frame body's buffers: FRAME_BUFFERS at FRAME_W x FRAME_H."""
    return FRAME_W * FRAME_H * sum(ch * nb for _, ch, nb, _ in FRAME_BUFFERS)


def parse_frame(body):
    """The head of a frame body, or None when the body does not fit the framing: a uint32 little-endian head length
    H, 0 < H <= MAX_FRAME_HEAD (a longer head is refused before it is decoded), H bytes of UTF-8 JSON head, then
    exactly frame_bytes() of buffers (FRAME_BUFFERS in order). The head must be {name: str, combo: int, frame: int,
    verify: bool (false when left out), meta: {...}}; it is returned with verify set."""
    if len(body) < 4:
        return None
    h = int.from_bytes(body[:4], "little")
    if h == 0 or h > MAX_FRAME_HEAD or 4 + h + frame_bytes() != len(body):
        return None
    try:
        head = json.loads(bytes(body[4:4 + h]).decode("utf-8"))
    except (ValueError, RecursionError):            # UnicodeDecodeError and JSONDecodeError are ValueErrors
        return None
    if not isinstance(head, dict):
        return None
    head.setdefault("verify", False)
    ok = (isinstance(head.get("name"), str) and isinstance(head["verify"], bool) and isinstance(head.get("meta"), dict)
          and all(isinstance(head.get(k), int) and not isinstance(head.get(k), bool) for k in ("combo", "frame")))
    return head if ok else None


def encode_frame(body, offset: int) -> dict:
    """The four image files of a frame, from its buffers at body[offset:] (FRAME_BUFFERS at FRAME_W x FRAME_H, rows
    bottom-up as WebGL reads them), every one flipped to top-down: {file name: encoded bytes}.
    - rgb.jpg: RGBA to BGR, JPEG quality JPEG_QUALITY;
    - sem.png: the uint8 class; inst.png: the uint16 id + 1;
    - depth.png: uint16 millimetres, computed in float64: 0 for sky (a depth not finite, or not above 0), 65535 from
      65.535 m on, else round(d x 1000) (half to even) clipped to 1-65534; so a float32 1.2345 m gives 1235."""
    import cv2                                      # here, not at the top (see the section comment)
    import numpy as np
    a = {}
    for name, ch, nb, dtype in FRAME_BUFFERS:
        count = FRAME_W * FRAME_H * ch
        img = np.frombuffer(body, dtype, count, offset)
        a[name] = np.ascontiguousarray(np.flipud(img.reshape((FRAME_H, FRAME_W, ch) if ch > 1 else (FRAME_H, FRAME_W))))
        offset += count * nb
    d = a["depth"].astype(np.float64)
    mm = np.zeros(d.shape, np.uint16)
    hit = np.isfinite(d) & (d > 0)
    mm[hit] = np.clip(np.round(d[hit] * 1000.0), 1, 65534).astype(np.uint16)
    mm[hit & (d >= 65.535)] = 65535

    def encode(ext: str, img, *params) -> bytes:
        ok, buf = cv2.imencode(ext, img, list(params))
        if not ok:
            raise RuntimeError("cv2.imencode(%r) failed" % ext)
        return buf.tobytes()
    return {"rgb.jpg": encode(".jpg", cv2.cvtColor(a["rgb"], cv2.COLOR_RGBA2BGR), cv2.IMWRITE_JPEG_QUALITY,
                              JPEG_QUALITY),
            "sem.png": encode(".png", a["sem"]),
            "inst.png": encode(".png", a["inst"].astype(np.uint16)),
            "depth.png": encode(".png", mm)}


def _rename_dir(src: str, dest: str) -> None:
    """Rename the folder src to dest: FileExistsError when dest exists, which is never replaced. Windows refuses to
    rename a folder while a file in it is open (a virus scanner reading a new file), so that is retried for up to
    2 s."""
    for k in range(40):
        try:
            os.rename(src, dest)
            return
        except FileExistsError:
            raise
        except OSError as e:
            if os.path.lexists(dest):               # POSIX: ENOTEMPTY or EEXIST for an existing folder
                raise FileExistsError(dest) from e
            if not isinstance(e, PermissionError) or k == 39:
                raise
            time.sleep(0.05)


def write_frame(parent: str, leaf: str, files: dict, meta: dict) -> bool:
    """Write the frame folder parent/leaf: the files, then meta.json (meta plus files: {name: sha256}, with
    bim_scene's atomic JSON writer), in a private temp folder parent/<leaf>.*.tmp that is renamed to parent/leaf at
    the end. Returns False when parent/leaf exists: it is never replaced. No temp folder is left when it returns
    or raises."""
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=parent, prefix=leaf + ".", suffix=".tmp")
    try:
        for name, data in files.items():
            with open(os.path.join(tmp, name), "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        bim_scene._write_json(os.path.join(tmp, "meta.json"),
                              {**meta, "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}})
        try:
            _rename_dir(tmp, os.path.join(parent, leaf))
        except FileExistsError:
            return False
        tmp = None
        return True
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    hosts: frozenset = frozenset()
    heavy: threading.Lock                           # one analysis or build at a time (per server, see make_server)
    upload_slot: threading.Semaphore                # one upload at a time (per server, see make_server)
    datagen_slot: threading.Semaphore               # one frame, or one dataset start, at a time (per server)
    timeout = SOCKET_TIMEOUT
    server_version = "sim3d"
    sys_version = ""

    def log_message(self, format, *args) -> None:  # noqa: A002 (the base class's parameter name)
        return

    # responses ----------------------------------------------------------------------------------
    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")      # every response, the base class's errors too
        super().end_headers()

    def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            self.close_connection = True

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), CTYPE[".json"])

    def _fail(self, code: int, msg: str) -> None:
        self._json(code, {"ok": False, "error": msg})

    def _file(self, path: str) -> None:
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            return self._fail(404, "Bulunamadı.")
        ext = os.path.splitext(path)[1].lower()
        self._send(200, data, CTYPE.get(ext, mimetypes.guess_type(path)[0] or "application/octet-stream"),
                   {"Content-Security-Policy": csp_for(data)} if ext == ".html" else None)

    def _host_ok(self) -> bool:
        return (self.headers.get("Host") or "") in self.hosts

    # refusing a request whose body is still unread ---------------------------------------------------
    # Closing a socket with unread data sends a TCP reset. A Windows client that is still sending then loses the
    # reply, and the page shows a network failure instead of the message.
    def _restore_timeout(self) -> None:
        try:
            self.connection.settimeout(self.timeout)
        except OSError:
            pass

    def _discard(self, unread: int) -> int:
        """Read and drop up to `unread` body bytes for at most DRAIN_SECONDS. Returns the bytes still unread: 0 when
        all came or the client closed, more when the time ran out."""
        end = time.monotonic() + DRAIN_SECONDS
        try:
            while unread > 0:
                rest = end - time.monotonic()
                if rest <= 0:
                    return unread
                self.connection.settimeout(min(rest, self.timeout or rest))
                b = self.rfile.read1(min(unread, 1 << 16))
                if not b:
                    return 0
                unread -= len(b)
            return 0
        except TimeoutError:
            return unread
        except OSError:
            return 0
        finally:
            self._restore_timeout()

    def _linger(self) -> None:
        """After the reply: half-close, then read away what the client still sends for at most DRAIN_SECONDS."""
        self.close_connection = True
        try:
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            return
        end = time.monotonic() + DRAIN_SECONDS
        try:
            while True:
                rest = end - time.monotonic()
                if rest <= 0:
                    return
                self.connection.settimeout(rest)
                if not self.connection.recv(1 << 16):
                    return
        except OSError:
            return

    def _refuse(self, code: int, msg: str, unread: int, read_first: bool = True) -> None:
        """Refuse with `unread` body bytes not read yet: read them away first (bounded), then answer; if some are
        still coming, or read_first is False (a body too large to wait for), answer and then linger."""
        self.close_connection = True
        if read_first and unread > 0:
            unread = self._discard(unread)
        self._fail(code, msg)
        if unread > 0 or not read_first:
            self._linger()

    # GET ----------------------------------------------------------------------------------------
    def do_GET(self) -> None:
        if not self._host_ok():
            return self._fail(403, "İstek reddedildi.")
        try:
            return self._get(urllib.parse.unquote(self.path.split("?", 1)[0]))
        except Exception:
            traceback.print_exc()
            return self._fail(500, MSG_INTERNAL)

    def _get(self, path: str) -> None:
        if path in ("/", "/index.html"):
            return self._file(os.path.join(WEB, "index.html"))
        if path.startswith("/web/"):
            name = path[len("/web/"):]
            if WEB_NAME.match(name) and ".test." not in name:
                return self._file(os.path.join(WEB, name))
            return self._fail(404, "Bulunamadı.")
        if path.startswith("/vendor/three/"):
            sub = path[len("/vendor/three/"):]
            if THREE_PATH.match(sub) and ".." not in sub.split("/"):
                return self._file(os.path.join(THREE, *sub.split("/")))
            return self._fail(404, "Bulunamadı.")
        if path.startswith("/scenes/"):
            m = SCENE_PATH.match(path[len("/scenes/"):])
            if m and m.group(1) in SCENE_IDS:      # the copy: the shared plans' base scene only, never the twin scene
                return self._file(os.path.join(bim_scene.SCENES, m.group(1), m.group(2)))
            return self._fail(404, "Bulunamadı.")
        if path == "/api/models":
            return self._json(200, {"ok": True, "models": models()})
        if path.startswith("/api/datagen/status/"):
            return self._datagen_status(path[len("/api/datagen/status/"):])
        if path.startswith("/api/datagen/replay/"):
            return self._datagen_replay(path[len("/api/datagen/replay/"):])
        return self._fail(404, "Bulunamadı.")

    # POST ---------------------------------------------------------------------------------------
    def do_POST(self) -> None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        origin = self.headers.get("Origin")
        if not self._host_ok() or (origin is not None and origin.split("://", 1)[-1] not in self.hosts):
            return self._refuse(403, "İstek reddedildi.", max(n, 0), read_first=0 <= n <= MAX_JSON)
        if n < 0:
            return self._refuse(400, "Geçersiz istek.", 0, read_first=False)
        path = self.path.split("?", 1)[0]
        if path in READ_ONLY_POSTS:                     # the copy writes nothing under work/out/cmp728
            return self._refuse(403, MSG_READ_ONLY, n, read_first=n <= MAX_JSON)
        if path == "/api/upload":
            return self._upload(n)
        if path == "/api/datagen/frame":
            return self._datagen_frame(n)
        if n > MAX_JSON:
            return self._refuse(413, "İstek çok büyük.", n, read_first=False)
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:
            return self._fail(400, "Geçersiz istek.")
        if not isinstance(body, dict):
            return self._fail(400, "Geçersiz istek.")
        try:
            if path == "/api/analyse":
                model = body.get("model")
                ifc = model_path(model)
                _check_complete(ifc)
                return self._heavy("analyse", (ifc,), lambda a: {"ok": True, "model": model, "analysis": a})
            if path == "/api/build":
                ifc = model_path(body.get("model"))
                _check_complete(ifc)
                building = _index(body.get("building", 0), "Geçersiz bina seçimi.")
                cluster = _index(body.get("cluster", 0), "Geçersiz bina parçası seçimi.")
                storeys = _storeys(body.get("storeys"))
                t0 = time.perf_counter()

                def built(sid):
                    return {"ok": True, "scene": sid, "seconds": round(time.perf_counter() - t0, 1)}
                return self._heavy("build", (ifc, building, cluster, storeys), built)
            if path == "/api/datagen/start":
                return self._datagen_start(body)
            return self._fail(404, "Bulunamadı.")
        except (BadRequest, bim_scene.UserError) as e:  # the only messages written for the page
            return self._fail(400, str(e) or "Geçersiz istek.")
        except Exception:
            traceback.print_exc()
            return self._fail(500, MSG_INTERNAL)

    def _heavy(self, kind: str, args: tuple, reply) -> None:
        """Run JOBS[kind](*args) in a child process under the server's one heavy lock (waiting at most HEAVY_WAIT),
        then answer: reply(result), or the refusal that the child's outcome calls for."""
        if not self.heavy.acquire(timeout=HEAVY_WAIT):
            return self._fail(503, MSG_HEAVY_BUSY)
        try:
            what, value = _run_child(JOBS[kind], args)
        finally:
            self.heavy.release()
        if what == "ok":
            return self._json(200, reply(value))
        if what == "user":                              # bim_scene.UserError: written for the page
            return self._fail(400, value or "Geçersiz istek.")
        if what == "ifc":                               # not IFC, or a schema ifcopenshell cannot read
            return self._fail(400, MSG_NOT_IFC)
        if what == "died":                              # a native crash while reading the IFC, most likely
            print("sim3d: the %s child process ended without an answer (exit code 0x%08X)"
                  % (kind, (value or 0) & 0xFFFFFFFF), file=sys.stderr, flush=True)
            return self._fail(400, MSG_NOT_IFC)
        if what == "broken":                            # the server's fault, not the file's
            print("sim3d: the %s child process ended before it could start the job (exit code 0x%08X)"
                  % (kind, (value or 0) & 0xFFFFFFFF), file=sys.stderr, flush=True)
            return self._fail(500, MSG_INTERNAL)
        if what == "timeout":
            print("sim3d: the %s child process ran over %g s and was stopped" % (kind, JOB_SECONDS),
                  file=sys.stderr, flush=True)
            return self._fail(504, MSG_TOO_LONG)
        sys.stderr.write(value if isinstance(value, str) else "sim3d: child outcome %r\n" % (what,))
        sys.stderr.flush()                              # "error": the child's traceback, on the console only
        return self._fail(500, MSG_INTERNAL)

    # upload -------------------------------------------------------------------------------------
    def _upload(self, n: int) -> None:
        if n <= 0 or n > MAX_UPLOAD:
            return self._refuse(413, "Dosya boş ya da çok büyük (en çok %s)." % _size_text(MAX_UPLOAD), n,
                                read_first=False)
        if not self.upload_slot.acquire(blocking=False):
            return self._refuse(503, MSG_UPLOAD_BUSY, n)
        try:
            out = self._receive(n, clean_name(self.headers.get("X-File-Name") or "model.ifc"))
        finally:
            self.upload_slot.release()                  # before the reply: the next upload may follow at once
        if out is None:                                 # the client is gone: just close
            self.close_connection = True
            return None
        code, reply, unread = out
        if code != 200:
            return self._refuse(code, reply, unread)
        return self._json(200, reply)

    def _body(self, k: int) -> bytes:
        try:
            return self.rfile.read(k)
        except OSError as e:                            # reset, abort or timeout: the client is gone
            raise _ClientGone() from e

    def _receive(self, n: int, name: str):
        """Write the body to a private temp file (hashing it), check it, then claim the final name. Answers nothing:
        returns (200, reply, 0) or (code, Turkish message, body bytes still unread), or None when the client is gone.
        The temp file is gone by the time it returns."""
        unread, tmp, refusal, dest, duplicate = n, None, None, None, False
        try:
            os.makedirs(UPLOADS, exist_ok=True)
            refusal = _space_refusal(n)
            if refusal is None:
                fh, tmp = _new_part()
                digest, step, tail = hashlib.sha256(), None, b""
                with fh:
                    while unread > 0:
                        chunk = self._body(min(unread, 1 << 20))
                        if not chunk:
                            break
                        unread -= len(chunk)
                        if step is None:                # the STEP header, checked before anything is written
                            step = chunk[:64].lstrip().startswith(STEP_MAGIC)
                            if not step:
                                break
                        fh.write(chunk)
                        digest.update(chunk)
                        tail = (tail + chunk[-STEP_TAIL:])[-STEP_TAIL:]
                if step is False:
                    refusal = (400, "Bu bir IFC (STEP) dosyası değil.")
                elif unread > 0:                        # the client stopped before the declared length
                    refusal = (400, "Yükleme yarım kaldı; yeniden dene.")
                elif STEP_END not in tail:              # cut short when it was saved or copied
                    refusal = (400, MSG_CUT)
                else:
                    sha = digest.hexdigest()
                    dest = _same_upload(n, sha)
                    duplicate = dest is not None
                    if not duplicate:
                        dest = _claim(tmp, os.path.join(UPLOADS, name[:-4]))     # clean_name ends in .ifc
                        tmp = None
                        try:
                            st = os.stat(dest)
                            _DIGESTS[dest] = ((st.st_size, st.st_mtime_ns), sha)
                        except OSError:
                            pass
        except _ClientGone:
            return None
        except OSError:                                 # a file error: disk full, permissions
            traceback.print_exc()
            refusal = (500, MSG_SAVE_FAILED)
        finally:
            if tmp is not None:                         # refused, failed or duplicate; after a rename it is None
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        if refusal is not None:
            return refusal[0], refusal[1], unread
        return 200, {"ok": True, "model": bim_scene.rel(dest), "name": os.path.basename(dest),
                     "duplicate": duplicate}, 0

    # data generation ------------------------------------------------------------------------------
    def _datagen_start(self, body: dict) -> None:
        """POST /api/datagen/start {name, config} (see start_dataset). It takes the frame slot, waiting at most
        DATAGEN_WAIT, so that a resume never removes the temp folder of a frame being written."""
        name = body.get("name")
        if not dataset_name_ok(name):
            raise BadRequest(MSG_BAD_DATASET_NAME)
        config = _datagen_config(body.get("config"))
        if not self.datagen_slot.acquire(timeout=DATAGEN_WAIT):
            return self._fail(503, MSG_FRAME_BUSY)
        try:
            code, reply = start_dataset(name, config)
        except OSError:                                 # a file error: disk full, permissions
            traceback.print_exc()
            code, reply = 500, {"ok": False, "error": MSG_SAVE_FAILED}
        finally:
            self.datagen_slot.release()
        return self._json(code, reply)

    def _datagen_frame(self, n: int) -> None:
        """POST /api/datagen/frame: one frame at a time, as _upload takes one upload."""
        if n > MAX_FRAME:
            return self._refuse(413, MSG_FRAME_TOO_BIG % _size_text(MAX_FRAME), n, read_first=False)
        if not self.datagen_slot.acquire(blocking=False):
            return self._refuse(503, MSG_FRAME_BUSY, n)
        try:
            out = self._frame(n)
        finally:
            self.datagen_slot.release()                 # before the reply: the next frame may follow at once
        if out is None:                                 # the client is gone: just close
            self.close_connection = True
            return None
        code, reply, unread = out
        if code != 200:
            return self._refuse(code, reply, unread)
        return self._json(200, reply)

    def _frame(self, n: int):
        """Read one frame body (in 1 MiB chunks), check it and write its folder (encode_frame, write_frame). Answers
        nothing: returns (200, reply, 0) or (code, Turkish message, body bytes still unread), or None when the client
        is gone. No temp folder is left when it returns."""
        unread = n
        try:
            if _datagen_free() < n + DATAGEN_FREE_MARGIN:
                return 507, MSG_FRAME_SPACE % _size_text(DATAGEN_FREE_MARGIN), unread
            body = bytearray()
            while len(body) < n:
                chunk = self._body(min(n - len(body), 1 << 20))
                if not chunk:
                    break
                body += chunk
            unread = n - len(body)
            head = parse_frame(body) if unread == 0 else None
            if head is None or not dataset_name_ok(head["name"]):
                return 400, MSG_BAD_FRAME, unread
            folder = os.path.join(DATASETS, head["name"])
            config = _read_config(folder)
            if config is None:
                return 404, MSG_NO_DATASET, 0
            combo, frame = head["combo"], head["frame"]
            if not (0 <= combo < len(config["combinations"]) and 0 <= frame < config["framesPerCombination"]):
                return 400, MSG_BAD_INDEX, 0
            if head["verify"]:
                parent, leaf = os.path.join(folder, "verify"), "c%03d_f%04d" % (combo, frame)
            else:
                parent, leaf = os.path.join(folder, "frames", "c%03d" % combo), "f%04d" % frame
            if os.path.lexists(os.path.join(parent, leaf)) or \
                    not write_frame(parent, leaf, encode_frame(body, n - frame_bytes()), head["meta"]):
                return 409, MSG_FRAME_EXISTS, 0
            return 200, {"ok": True, "frame": "c%03d/f%04d" % (combo, frame), "verify": head["verify"]}, 0
        except _ClientGone:
            return None
        except OSError:                                 # a file error: disk full, permissions
            traceback.print_exc()
            return 500, MSG_SAVE_FAILED, unread
        except Exception:
            traceback.print_exc()
            return 500, MSG_INTERNAL, unread

    def _datagen_status(self, name: str) -> None:
        """GET /api/datagen/status/<name>: {ok, name, config, done, verify} (see _done); an unknown or invalid name
        is 404."""
        folder = os.path.join(DATASETS, name) if dataset_name_ok(name) else None
        config = _read_config(folder) if folder else None
        if config is None:
            return self._fail(404, MSG_NO_DATASET)
        done, verify = _done(folder)
        return self._json(200, {"ok": True, "name": name, "config": config, "done": done, "verify": verify})

    def _datagen_replay(self, name: str) -> None:
        """GET /api/datagen/replay/<name>: the replay table REPLAY/<name>.json, byte for byte (the page computes the
        sha256 of what it gets). A name that is not a table name is 400, a table that is not there 404. Read-only:
        no request writes into REPLAY."""
        path = replay_path(name)
        if path is None:
            return self._fail(400, MSG_BAD_REPLAY_NAME)
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            return self._fail(404, MSG_NO_REPLAY)
        return self._send(200, data, CTYPE[".json"])


class _ExclusiveServer(ThreadingHTTPServer):
    """One server per port, never silently shared (no SO_REUSEADDR; SO_EXCLUSIVEADDRUSE on Windows)."""
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def allow_host(value: str) -> str:
    """One --allow-host value: a Host the server answers besides 127.0.0.1 and localhost, for a private proxy in
    front of it that passes the browser's Host and Origin on (such as `tailscale serve --https=8782`). HOST:PORT: a
    DNS name or an IPv4 address, ASCII, and the port 1-65535 that the browser's address shows. The port is required:
    the Origin check ignores the scheme, and one port serves one scheme, so a name with its port names one origin
    (and 'null' can never match). Ports 80 and 443 are refused: browsers leave a scheme's default port out of Host
    and Origin, so such an entry could never match. Returned lowercased, as browsers send it. Raises ValueError for
    anything else."""
    v = str(value).strip()
    m = ALLOW_HOST.fullmatch(v.lower()) if v.isascii() else None
    if m is None or len(m.group(1)) > 253 or int(m.group(2)) > 65535:
        raise ValueError("not a HOST:PORT: %r" % (value,))
    if m.group(2) in ("80", "443"):
        raise ValueError("port %s is a browser default and never appears in Host or Origin: put the proxy on another "
                         "port (for example tailscale serve --https=8782) and pass that: %r" % (m.group(2), value))
    return v.lower()


def _allow_host_arg(value: str) -> str:
    """allow_host() for argparse, which shows only an ArgumentTypeError's own message."""
    try:
        return allow_host(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def make_server(port: int, extra_hosts=()) -> ThreadingHTTPServer:
    """The server on 127.0.0.1:port. extra_hosts: allow_host() values it answers besides 127.0.0.1 and localhost."""
    if port in RESERVED_PORTS:
        raise SystemExit("refused: port %d is %s" % (port, RESERVED_PORTS[port]))
    extra = frozenset(allow_host(h) for h in extra_hosts)          # checked before anything binds
    handler = type("Sim3dHandler", (Handler,), {"heavy": threading.Lock(),
                                                "upload_slot": threading.BoundedSemaphore(1),
                                                "datagen_slot": threading.BoundedSemaphore(1)})
    try:
        httpd = _ExclusiveServer((HOST, port), handler)
    except OSError as e:
        raise SystemExit("refused: port %d is already in use (%s)" % (port, e))
    p = int(httpd.server_address[1])
    handler.hosts = frozenset({"127.0.0.1:%d" % p, "localhost:%d" % p}) | extra
    return httpd


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="CMP 728 3D simulator server, the samedata copy (shared plans)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--allow-host", action="append", default=[], type=_allow_host_arg, metavar="HOST:PORT",
                    help="also answer this Host (and a POST's Origin), exactly as the browser's address shows it, "
                         "port included, for a private proxy on an explicit port that passes them on, such as "
                         "`tailscale serve --https=8782 http://127.0.0.1:8782`; the server still binds 127.0.0.1 "
                         "only")
    a = ap.parse_args(argv)
    if a.port in RESERVED_PORTS:
        raise SystemExit("refused: port %d is %s" % (a.port, RESERVED_PORTS[a.port]))
    if not 1024 <= a.port <= 65535:
        raise SystemExit("refused: the port must lie in 1024..65535")
    httpd = make_server(a.port, a.allow_host)
    print("sim3d (samedata copy): ready at http://%s:%d/ (Ctrl+C stops it)" % (HOST, a.port), flush=True)
    for h in a.allow_host:
        print("sim3d: also answers requests for %s (through a private proxy)" % h, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
