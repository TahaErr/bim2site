"""Places of the Isaac Sim research tool, the read guard, the log line and the shared file helpers.

check_allowed(path) is the read guard: every reader in scripts/isaac passes each path through it before it opens the
path. It works on the string only (it opens nothing) and compares the lower-case forward-slash form of the absolute
path. It refuses the sealed and twin places by name, accepts the places this tool may read, and refuses all other
places. Under DATASETS_DIR, <name>/config.json is always accepted and anything else only once DATASETS_DIR/<name> is
in CONFIRMED, which frame_ref's confirm_base_dataset fills after it has read that config.json.

check_writable(path) is the write guard of write_new, make_folder and log_line, on the string only as well. The refusal
marks apply, and only OUT_DIR, ISX_OUT and pytest's temp root are accepted, so these never write into the scene
package, scripts/isaac or the datasets folder, which the read guard accepts. The other writers of the modules (the USD
export of scene_usd.py and the report folders of compare.py) pass it directly. tests/test_guarded_io.py checks by an
AST scan that every file access of the modules passes the guard of its kind (a write check_writable, a read either
guard) and that no module deletes a file or a folder or saves a stage.

The scripts in scripts/isaac share the file helpers here. read_bytes opens a path only after check_allowed.
decode_json, decode_npy and decode_npz decode bytes that were read already, from memory (numpy without pickles), and
name the file when the bytes are not valid JSON, not a .npy array or not an .npz archive; read_json, load_npy and
load_npz read a file once with read_bytes and decode it with them. sha256 gives the hex digest of bytes. encode.py and
compare.py read a file that they hash and decode only once, with read_bytes, and hash and decode those same bytes;
other scripts may hash a file from a read of its own, as render_frames, frame_ref and state_check hash config.json
after frame_ref.confirm_base_dataset has read it. write_new creates a new file and never overwrites one, and
make_folder makes a folder only after check_writable. json_bytes, npy_bytes and npz_bytes give the bytes of a JSON
record, a .npy array and a compressed .npz archive, which write_new then writes. shown gives a path as LOG.md names
files, posix gives an absolute path with forward slashes as M2's records and stages name files, folder_name checks that
a command-line value is one folder name, is_plain checks that a key, a draw, a dataset or a mode is a plain name
(PLAIN), joined lists names in a sentence, and rename_text words the instruction with which a script stops instead of
replacing an output.

At import this module appends scripts/cmp728 and scripts/cmp728/sim3d to sys.path (when absent), so that scripts run
from any folder can import the frozen CMP 728 modules croprule and datagen_post read-only. It needs the standard
library and numpy only, so the Isaac environment can import it too.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import zipfile
import zlib

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCENE_ID = "e5127354c1703815"                  # the base BIM scene package
TWIN_SCENE_ID = "c105edc105edc105"             # the twin scene: never opened
SCENES_DIR = os.path.join(PROJECT, "work", "out", "cmp728", "sim3d", "scenes")
DATASETS_DIR = os.path.join(PROJECT, "work", "out", "cmp728", "sim3d", "datasets")
OUT_DIR = os.path.join(PROJECT, "work", "out", "isaac")
ISX = "D:/isaac"
ISX_OUT = "D:/isaac/out"
KIT_ROOT = "D:/isaac/kit"
CONFIRMED: set[str] = set()                    # absolute dataset folders confirmed as base datasets
PLAIN = re.compile(r"[A-Za-z0-9_-]+")          # a plain name: letters, digits, '_' and '-' (is_plain)

for _folder in (os.path.join(PROJECT, "scripts", "cmp728"), os.path.join(PROJECT, "scripts", "cmp728", "sim3d")):
    if _folder not in sys.path:
        sys.path.append(_folder)

_CODE_DIR = os.path.join(PROJECT, "scripts", "isaac")
try:                                           # pytest's own fallback when no user name can be found
    _USER = getpass.getuser()
except (ImportError, KeyError, OSError):
    _USER = "unknown"
# pytest's temp root; the rest of the temp folder holds other sessions' scratch files
_PYTEST_ROOT = os.path.join(tempfile.gettempdir(), "pytest-of-" + _USER)
# sealed, label and twin places, refused wherever they appear in a path
_REFUSED = ("c105edc105edc105", "/replay/", "closed_scores", "/kontrol/", "closed_labels", "closed_keys",
            "main_finding/closed", "p2_student/runs", "/visit2/", "w6_columns/zoom/items.json", "cmp728/labels/",
            "closed-page-1", "closed_page_2", "cmp728/ros2")
# what numpy raises on bytes that it cannot read as a .npy array or an .npz archive
_NP_ERRORS = (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error)


def _form(path: str) -> str:
    """The lower-case forward-slash form of the absolute path."""
    return os.path.abspath(path).replace("\\", "/").lower()


def _under(form: str, root: str) -> bool:
    root = _form(root)
    return form == root or form.startswith(root + "/")


def _refuse_marked(form: str, full: str) -> None:
    """PermissionError naming the mark when a mark of _REFUSED appears in form, the path's lower-case form."""
    for mark in _REFUSED:
        if mark in form:
            raise PermissionError(f"refused ({mark}): {full}")


def check_allowed(path: str) -> str:
    """The normalised absolute path when this tool may read it; PermissionError otherwise."""
    full = os.path.abspath(path)
    form = _form(full)
    _refuse_marked(form, full)
    if any(_under(form, root) for root in (os.path.join(SCENES_DIR, SCENE_ID), OUT_DIR, ISX_OUT, _CODE_DIR,
                                           _PYTEST_ROOT)):
        return full
    datasets = _form(DATASETS_DIR)
    if form.startswith(datasets + "/"):
        name, _, rest = form[len(datasets) + 1:].partition("/")
        if rest == "config.json" or _form(os.path.join(DATASETS_DIR, name)) in {_form(c) for c in CONFIRMED}:
            return full
        raise PermissionError(f"dataset {name} is not confirmed as a base dataset: {full}")
    raise PermissionError(f"outside the places this tool may read: {full}")


def check_writable(path: str) -> str:
    """The normalised absolute path when this tool may write it; PermissionError otherwise. The refusal marks apply,
    and only OUT_DIR, ISX_OUT and pytest's temp root are accepted, read at call time."""
    full = os.path.abspath(path)
    form = _form(full)
    _refuse_marked(form, full)
    if any(_under(form, root) for root in (OUT_DIR, ISX_OUT, _PYTEST_ROOT)):
        return full
    raise PermissionError(f"outside the places this tool may write: {full}")


def make_folder(path: str) -> str:
    """The folder path, made with its parents when missing (os.makedirs, exist_ok), once path passes check_writable;
    returns check_writable's normalised absolute path. PermissionError, before anything is made, for a path outside
    OUT_DIR, ISX_OUT and pytest's temp root or under a refusal mark; FileExistsError when a file has that path."""
    full = check_writable(path)
    os.makedirs(full, exist_ok=True)
    return full


def log_line(text: str) -> None:
    """Append `<YYYY-MM-DD HH:MM> text` as a line to OUT_DIR/LOG.md (append-only). The path passes check_writable and,
    since the last byte is read, check_allowed."""
    path = check_allowed(check_writable(os.path.join(OUT_DIR, "LOG.md")))
    line = (time.strftime("%Y-%m-%d %H:%M") + " " + text + "\n").encode("utf-8")
    with open(path, "ab+") as f:               # writes always go to the end of the file
        f.seek(0, os.SEEK_END)
        if f.tell():
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                line = b"\n" + line            # the last entry lacks its newline
        f.write(line)


def code_hashes(*names: str) -> dict[str, str]:
    """{file name: first 16 hex digits of its sha256} for files in scripts/isaac."""
    out = {}
    for name in names:
        out[name] = hashlib.sha256(read_bytes(os.path.join(_CODE_DIR, name))).hexdigest()[:16]
    return out


def sha256(data: bytes) -> str:
    """The hex sha256 of the bytes data."""
    return hashlib.sha256(data).hexdigest()


def read_bytes(path: str) -> bytes:
    """The bytes of the file at path, opened after check_allowed."""
    with open(check_allowed(path), "rb") as f:
        return f.read()


def read_json(path: str):
    """The JSON content of the file at path: its bytes, read once with read_bytes (after check_allowed), decoded by
    decode_json, which names the file (path) when they are not valid JSON."""
    return decode_json(read_bytes(path), path)


def decode_json(data: bytes, name: str):
    """The JSON content of the bytes data of the file name (utf-8); ValueError naming the file when they are not
    valid JSON, chained from the error of json or of the utf-8 decoding."""
    try:
        return json.loads(data.decode("utf-8"))
    except ValueError as e:                    # json.JSONDecodeError, UnicodeDecodeError
        raise ValueError(f"{name}: not valid JSON ({e})") from e


def write_new(path: str, data: bytes) -> None:
    """Write data to the new file path, flushed to disk, once path passes check_writable; FileExistsError when path
    exists (never overwritten)."""
    with open(check_writable(path), "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def json_bytes(obj, allow_nan: bool = False) -> bytes:
    """obj as the JSON files of this tool hold it: json.dumps(obj, indent=1, allow_nan=allow_nan) and a newline, in
    utf-8. ValueError for a NaN or an infinity in obj unless allow_nan is true."""
    return (json.dumps(obj, indent=1, allow_nan=allow_nan) + "\n").encode("utf-8")


def npy_bytes(array) -> bytes:
    """array as the bytes of a .npy file: np.save into memory."""
    buf = io.BytesIO()
    np.save(buf, array)
    return buf.getvalue()


def npz_bytes(**arrays) -> bytes:
    """The arrays, under their names, as the bytes of a compressed .npz archive: np.savez_compressed into memory."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def load_npy(path: str) -> np.ndarray:
    """The array of the .npy file at path: its bytes, read once with read_bytes (after check_allowed), decoded by
    decode_npy (pickles refused; ValueError naming the file)."""
    return decode_npy(read_bytes(path), path)


def load_npz(path: str) -> dict:
    """{array name: array} of the .npz archive at path: its bytes, read once with read_bytes (after check_allowed),
    decoded by decode_npz (pickles refused; ValueError naming the file)."""
    return decode_npz(read_bytes(path), path)


def decode_npy(data: bytes, name: str) -> np.ndarray:
    """The array that the bytes data of the .npy file name hold, decoded from memory, pickles refused; ValueError
    naming the file when numpy cannot read them or they hold an .npz archive."""
    loaded = _np_bytes(data, name)
    if not isinstance(loaded, np.ndarray):
        loaded.close()
        raise ValueError(f"{name}: an .npz archive, not a .npy array")
    return loaded


def decode_npz(data: bytes, name: str) -> dict:
    """{array name: array} of the .npz archive that the bytes data of the file name hold, decoded from memory as
    decode_npy decodes; ValueError naming the file when numpy cannot read them or they hold a .npy array."""
    loaded = _np_bytes(data, name)
    if isinstance(loaded, np.ndarray):
        raise ValueError(f"{name}: a .npy array, not an .npz archive")
    try:
        with loaded as archive:
            return {key: archive[key] for key in archive.files}
    except _NP_ERRORS as e:
        raise ValueError(f"{name}: numpy cannot read it ({e})") from e


def _np_bytes(data: bytes, name: str):
    """np.load of the bytes data of the file name, from memory and with allow_pickle False; ValueError naming the file
    when numpy cannot read them."""
    try:
        return np.load(io.BytesIO(data), allow_pickle=False)
    except _NP_ERRORS as e:
        raise ValueError(f"{name}: numpy cannot read it ({e})") from e


def shown(path: str) -> str:
    """path relative to PROJECT with forward slashes when it lies under PROJECT, as LOG.md names files; else the
    absolute path."""
    full = os.path.abspath(path)
    root = PROJECT + os.sep
    return full[len(root):].replace(os.sep, "/") if full.startswith(root) else full


def posix(path: str) -> str:
    """The absolute path with forward slashes, as M2's records and stages name files (draw manifests, sublayers and
    texture files)."""
    return os.path.abspath(path).replace("\\", "/")


def folder_name(text: str, what: str) -> str:
    """text when it is one folder name, not a path; otherwise argparse.ArgumentTypeError, whose message names what,
    the kind of folder (for example "dataset"). Mains use it for an argument that names their output folder."""
    if text in ("", ".", "..") or os.path.basename(text) != text:
        raise argparse.ArgumentTypeError(f"{text!r} is not a {what} folder name (one name, no path)")
    return text


def is_plain(text) -> bool:
    """True when text is a str of one or more letters, digits, '_' and '-' (PLAIN): a key, a draw, a dataset or a mode
    that names a folder or a file and cannot leave the folder it is joined to ("../x", a path and "" are not plain)."""
    return isinstance(text, str) and PLAIN.fullmatch(text) is not None


def joined(items: list) -> str:
    """The items (str) as "a", "a and b" or "a, b and c"."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def rename_text(path: str) -> str:
    """The instruction that ends a stop on an existing output, path written as the caller gives it:
    "rename <path> to <path>.<YYYYmmdd-HHMM> first"."""
    return f"rename {path} to {path}.<YYYYmmdd-HHMM> first"


# The milestone roots (M3 Task 1). M1 and M2 wrote their records under OUT_DIR/<milestone>/ and their stages, raw and
# encoded frames under ISX_OUT/<milestone>/<kind>/<dataset>; from M3 on a render variant sits between the milestone and
# the kind, ISX_OUT/<milestone>/<variant>/<kind>/<dataset>, and the report under
# OUT_DIR/<milestone>/<dataset>/<variant>/.
MILESTONE = "m3"                               # the milestone whose folders the pipeline uses by default
VARIANTS = ("carryover", "full")               # M3's render variants: browser look and no added kind, or everything on
RUN_KINDS = ("stages", "raw", "encoded")       # the per-dataset folders of a render under ISX_OUT
MILESTONE_NAME = re.compile(r"m[0-9]+")        # a milestone: "m" and digits


def _milestone_number(milestone) -> int:
    """The number of milestone ("m3" gives 3); ValueError unless it is a str of "m" and digits."""
    if not isinstance(milestone, str) or MILESTONE_NAME.fullmatch(milestone) is None:
        raise ValueError(f"{milestone!r} is not a milestone ('m' and digits, for example 'm3')")
    return int(milestone[1:])


def _check_variant(variant, milestone: str) -> None:
    """ValueError when variant does not fit milestone: M1 and M2 have none (variant None), and from M3 on it is one of
    VARIANTS."""
    if _milestone_number(milestone) <= 2:
        if variant is not None:
            raise ValueError(f"milestone {milestone} has no render variant, but {variant!r} was given")
    elif variant not in VARIANTS:
        raise ValueError(f"{variant!r} is not a render variant of {milestone} ({joined(list(VARIANTS))})")


def _check_dataset(dataset) -> None:
    if not is_plain(dataset):
        raise ValueError(f"{dataset!r} is not a plain dataset name")


def milestone_out(milestone: str = MILESTONE) -> str:
    """OUT_DIR/<milestone>, the folder of the milestone's small records (OUT_DIR read at call time); ValueError for a
    milestone that is not "m" and digits."""
    _milestone_number(milestone)
    return os.path.join(OUT_DIR, milestone)


def milestone_isx(milestone: str = MILESTONE) -> str:
    """ISX_OUT/<milestone> with forward slashes, the folder of the milestone's large outputs (ISX_OUT read at call
    time); ValueError for a milestone that is not "m" and digits."""
    _milestone_number(milestone)
    return f"{ISX_OUT}/{milestone}"


def run_folder(kind: str, dataset: str, variant, milestone: str = MILESTONE) -> str:
    """The folder of a render's kind ("stages", "raw" or "encoded") for dataset: ISX_OUT/<milestone>/<kind>/<dataset>
    for M1 and M2 (variant None) and ISX_OUT/<milestone>/<variant>/<kind>/<dataset> from M3 on (variant one of
    VARIANTS), with forward slashes. ValueError for an unknown kind, a dataset that is not a plain name, a milestone
    that is not "m" and digits, a variant given for M1 or M2 and a variant missing or unknown from M3 on."""
    if kind not in RUN_KINDS:
        raise ValueError(f"{kind!r} is not a render folder ({joined(list(RUN_KINDS))})")
    _check_dataset(dataset)
    _check_variant(variant, milestone)
    root = milestone_isx(milestone)
    return f"{root}/{kind}/{dataset}" if variant is None else f"{root}/{variant}/{kind}/{dataset}"


def frames_json(dataset: str, milestone: str = MILESTONE) -> str:
    """OUT_DIR/<milestone>/<dataset>/frames.json, the milestone's reference frame list (OUT_DIR read at call time);
    ValueError for a dataset that is not a plain name or a milestone that is not "m" and digits."""
    _check_dataset(dataset)
    return os.path.join(milestone_out(milestone), dataset, "frames.json")


def report_folder(dataset: str, variant, milestone: str = MILESTONE) -> str:
    """The comparison report's folder: OUT_DIR/<milestone>/<dataset>/report for M1 and M2 (variant None) and
    OUT_DIR/<milestone>/<dataset>/<variant>/report from M3 on; ValueError as run_folder for the dataset, the
    milestone and the variant."""
    _check_dataset(dataset)
    _check_variant(variant, milestone)
    base = os.path.join(milestone_out(milestone), dataset)
    return os.path.join(base, "report") if variant is None else os.path.join(base, variant, "report")
