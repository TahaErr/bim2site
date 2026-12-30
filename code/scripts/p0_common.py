"""p0_common.py -- P0 (crop pool): the shared constants, JSON/hash helpers, the freeze guards and the W6 test set.

NEW file. It imports no W6 module, no numpy and no pandas, so p0_faces, p0_folds and p0_record can import it
without pulling in w6_zoom, which pins BLAS to one thread.
Run from the repo: this is a library; scripts/p0_pool.py, p0_faces.py, p0_folds.py and p0_record.py import it.

What is here:
  paths      REPO, OUT (work/out/p0_pool), RECORD (OUT/record.json; module level, read at call time), W6_ITEMS
  FROZEN     repo-relative path -> sha1 of every script P0 imports and must not change (measured 31 Oct 2026)
  guards     check_frozen, guard_unfrozen, stage (wraps only the cmd_* stage functions of a P0 script)
  I/O, hash  say, read_json, read_json_sha1, write_json, sha1_bytes, sha1_file, sha1_json, sha1_list, rel_path
  provenance loaded_code_sha1 / recheck_code (the code_sha1 of every stage output: hashed at the start of the stage,
             rechecked at its end), files_sha1 / recheck_files (input files), selection_sha1 (cut -> items.json)
  names      item_name / parse_item (W6's item name), group_of
  test set   load_w6_items, test_crop_keys, test_column_keys (the 103 W6 Kat_2 column crops = the K2LAB test crops)
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import re
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.dont_write_bytecode = True
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):                              # a captured / replaced stdout without reconfigure
    pass

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "work", "out", "p0_pool")
RECORD = os.path.join(OUT, "record.json")                         # read at call time by guard_unfrozen (tests patch it)
W6_ITEMS = os.path.join(REPO, "work", "out", "w6_columns", "zoom", "items.json")

# The list of the frozen scripts of the doctoral work is left out of this copy.
FROZEN = {}

N_W6_ITEMS = 547                                                  # W6 items.json: 274 column crops + 273 decoys
N_TEST_CROPS = 103                                                # W6 Kat_2 column items = the K2LAB test crops
N_TEST_COLUMNS = 46                                               # distinct columns among them


def say(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------- I/O

def _plain(o):
    """json `default`: numpy scalars and arrays (anything with tolist) become plain Python values."""
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError("not JSON serialisable: %s" % type(o).__name__)


def read_json(path):
    with io.open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_json_sha1(path):
    """(the parsed JSON, the sha1 of the file's bytes), from one read: the sha1 is of the very bytes parsed."""
    with open(path, "rb") as fh:
        raw = fh.read()
    return json.loads(raw.decode("utf-8")), sha1_bytes(raw)


def write_json(obj, path):
    """utf-8, LF line endings (binary mode), indent=1, ensure_ascii=False; creates the folder; numpy types allowed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    txt = json.dumps(obj, indent=1, ensure_ascii=False, default=_plain)
    with open(path, "wb") as fh:
        fh.write(txt.encode("utf-8"))


# ----------------------------------------------------------------------------------------------- hashes

def sha1_bytes(b):
    return hashlib.sha1(b).hexdigest()


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_json(obj):
    return sha1_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_plain).encode("utf-8"))


def sha1_list(sha1s):
    return sha1_bytes("\n".join(sorted(sha1s)).encode("utf-8"))


def rel_path(path):
    """Repo-relative path with forward slashes: the key of every {path: sha1} map P0 writes."""
    return os.path.relpath(os.path.abspath(path), REPO).replace(os.sep, "/")


def files_sha1(paths):
    """{repo-relative path: sha1} of these files."""
    return {rel_path(p): sha1_file(p) for p in paths}


def recheck_files(sha1s, what="input file"):
    """SystemExit naming every file of `sha1s` ({repo-relative path: sha1}) that is missing now or hashes otherwise."""
    changed = []
    for rel, want in sorted(sha1s.items()):
        path = os.path.join(REPO, *rel.split("/"))
        if not os.path.isfile(path) or sha1_file(path) != want:
            changed.append(rel)
    if changed:
        raise SystemExit("%s changed during this run: %s" % (what, ", ".join(changed)))


# ----------------------------------------------------------------------------------------------- provenance

def loaded_code_sha1():
    """{repo-relative path: sha1} of every module in sys.modules whose file lies under REPO: the code this process has
    loaded (the P0 scripts, the frozen W6 chain and what it imported from scripts/ and src/). Every stage hashes this
    at its start and passes it to recheck_code at its end; the result is the stage output's code_sha1."""
    root = os.path.normcase(os.path.abspath(REPO)) + os.sep
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        f = os.path.abspath(f)
        if os.path.normcase(f).startswith(root) and os.path.isfile(f):
            out[rel_path(f)] = sha1_file(f)
    return dict(sorted(out.items()))


def recheck_code(code):
    """The end of a stage (or the end of its setup): SystemExit naming every file of `code` (loaded_code_sha1 taken
    earlier in this run) that changed or vanished since it was hashed; otherwise `code` plus the modules this process
    loaded since (hashed now), sorted. A stage writes its JSON only after this passed."""
    recheck_files(code, "code")
    later = {rel: sha for rel, sha in loaded_code_sha1().items() if rel not in code}
    return dict(sorted({**code, **later}.items()))


def selection_sha1(selection):
    """The content sha1 of selection.json's views: sha1_json({floor: views} over every floor). `made` and the run's
    counts do not enter, so a byte-identical rerun of select keeps it. cut writes it into items.json."""
    return sha1_json({fk: selection["floors"][fk]["views"] for fk in sorted(selection["floors"])})


# ----------------------------------------------------------------------------------------------- guards

def check_frozen():
    """Every script in FROZEN must still hash to its recorded sha1; exits naming the first one that does not."""
    for rel, want in FROZEN.items():
        path = os.path.join(REPO, rel)
        if not os.path.isfile(path):
            raise SystemExit("frozen script missing: %s" % rel)
        got = sha1_file(path)
        if got != want:
            raise SystemExit("frozen script changed: %s (sha1 %s, expected %s)" % (rel, got, want))


def guard_unfrozen():
    """P0 is frozen once record.json exists: no stage may run (or overwrite anything) after that."""
    if os.path.exists(RECORD):
        raise SystemExit("P0 is frozen: record.json exists")


def stage(fn):
    """Decorator for the cmd_* stage functions only: refuse when frozen, then run fn."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        guard_unfrozen()
        return fn(*a, **kw)
    wrapper._p0_stage = True
    return wrapper


# ----------------------------------------------------------------------------------------------- names

_ITEM_RE = re.compile(r"^(1d|2d)_(.+)_t(\d{4}\.\d{2})$")


def item_name(floor, key, t):
    """W6's item name (w6_zoom.all_items): '2d_S9021@23_t0002.67'."""
    return "%s_%s_t%07.2f" % (floor, key, t)


def parse_item(item):
    """(floor, key, t) of an item name; ValueError when it does not have W6's form."""
    m = _ITEM_RE.fullmatch(item)
    if not m:
        raise ValueError("not an item name: %r" % (item,))
    return m.group(1), m.group(2), float(m.group(3))


def group_of(floor, key):
    return "col_%s_%s" % (floor, key)


# ----------------------------------------------------------------------------------------------- W6 items, test set

def load_w6_items():
    """The 547 items of W6's items.json (aspect 3:4, 576x768), or SystemExit when the file is not that."""
    doc = read_json(W6_ITEMS)
    if doc.get("aspect") != [3, 4] or doc.get("out_wh") != [576, 768]:
        raise SystemExit("W6 items.json is not 3:4 at 576x768: aspect %s, out_wh %s" % (doc.get("aspect"),
                                                                                      doc.get("out_wh")))
    items = doc["items"]
    if len(items) != N_W6_ITEMS:
        raise SystemExit("W6 items.json holds %d items, expected %d" % (len(items), N_W6_ITEMS))
    return items


def test_crop_keys(items):
    """The test crops: (floor, frame, key) of the Kat_2 column items. SystemExit unless 103 crops of 46 columns."""
    keys = {(i["floor"], i["frame"], i["key"]) for i in items if i["floor"] == "2d" and i["kind"] == "column"}
    cols = {k for _, _, k in keys}
    if len(keys) != N_TEST_CROPS or len(cols) != N_TEST_COLUMNS:
        raise SystemExit("test set is %d crops of %d columns, expected %d of %d"
                         % (len(keys), len(cols), N_TEST_CROPS, N_TEST_COLUMNS))
    return keys


def test_column_keys(items):
    """The 46 test columns."""
    return {k for _, _, k in test_crop_keys(items)}
