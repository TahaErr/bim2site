"""M5's places and records: where milestone M5 writes its assets, stages, layers, captures, encoded frames and records,
and the bytes of a record (M5 Task 1; the sets and variants of design 5.12, M5 Task 25).

Interface:
    M5 = 'm5'
    M5_KINDS = ('assets', 'stages', 'layers', 'raw', 'encoded', 'records')
    SETS = ('varied', 'single', 'even')
    VARIANTS = ('site', 'nosite')
    NOSITE_SUFFIX = '_nosite'
    LABEL_PASSES = ('flat', 'tie')
    NOSITE_SETS = ('varied_nosite', 'single_nosite', 'even_nosite')
    NOSITE_LABEL_PASSES = ('flat_nosite', 'tie_nosite')
    COLOUR_SETS = SETS + NOSITE_SETS
    variant_name(name: str, variant: str) -> str
        the name of the render set or label pass name in variant: name for 'site', name + NOSITE_SUFFIX for 'nosite';
        ValueError for another variant, a name that check_name refuses and a no-site name.
    m5_folder(kind: str, *parts: str) -> str
        paths.OUT_DIR/m5/records/<parts...> for 'records' and paths.ISX_OUT/m5/<kind>/<parts...> for every other kind,
        with the roots read at call time; ValueError for another kind, for a part that check_name refuses and for
        parts that hold a refusal mark together.
    check_name(part: str) -> str
        part when it may name an M5 folder, render set or label pass; ValueError for a part that is not a plain name
        (paths.PLAIN), that holds a refusal mark of paths._REFUSED or of the samedata comparison (SAMEDATA_MARKS) or
        that is the folder name 'labels' (SAMEDATA_FOLDERS).
    record_bytes(obj: dict) -> bytes
        obj as the bytes of its JSON record: paths.json_bytes, whose lines end in LF.
    BUILD_NAME = 'build.json', DRAW_KEYS = ('key', 'scene_draw', 'storeys')
    stages_root() -> str
        m5_folder('stages'), the root of M5's draw stages (D:/isaac/out/m5/stages).
    check_stages_root(root: str) -> str
        root made absolute; ValueError for a root in paths.ISX_OUT or paths.OUT_DIR outside their m5 folder.
    draw_folder(dataset: str, key: str, root: str | None = None) -> str
        <root>/<dataset>/<key>, the folder of a draw's M5 build (root check_stages_root's, stages_root() for None).
    plan_draw_key(plan_draw) -> str
        the key of a plan draw; TypeError for a value that is not a dict, ValueError for a draw without its fields.
    read_record(path: str, key: str, what: str) -> dict
        {"path", "sha256", "content"} of a JSON object file of draw key; ValueError naming the draw otherwise.
    plan_mismatch(key: str, recorded, plan_draw: dict) -> str | None
        why the plan draw is not the draw that a build record recorded (Review Focus 1), or None.
    read_build(dataset: str, plan_draw: dict, root: str | None = None) -> dict
        {"key", "folder", "rename", "build"}: the build record of a plan draw, read and checked against the plan draw.

D:/isaac/out/m5 holds assets/, stages/<dataset>/<draw>/, layers/<set>/<draw>/, raw/<plan>/<pass or set>/<key>/ and
encoded/<plan>/<set>/<key>/, and work/out/isaac/m5/records holds the asset list, the run records and the check reports
(design 5.1). The render sets (SETS) are varied (realistic stage, people, material and sky variety, the S25 camera and
the HLG chain), single (the same, every frame lit by one fixed sky and sun; design 5.12 (1)) and even (the same stage,
people and materials under even light). Each is rendered in the variants of VARIANTS (design 5.12 (2)): site, with the
browser's site items, and nosite, without them; a no-site set or label pass is named after its with-site twin with
NOSITE_SUFFIX (variant_name), so that the colour sets (COLOUR_SETS) are varied, single, even, varied_nosite,
single_nosite and even_nosite. The label passes are flat (the flat stage) and tie (the inset stage, merged by M4's tie
rule), which label the sets with site content, and flat_nosite and tie_nosite (NOSITE_LABEL_PASSES), which label the
no-site sets. The plain set (the realistic stage with the browser's own site-item parts, design 5.10) left the render
sets on the user's decision of 13 December 2026 and stays readable as a record: its name passes check_name and its
folders are m5_folder's, while render_list keeps its passes selectable by name and no default names it.
paths.MILESTONE stays 'm3' and m4_paths.M4_KINDS stays as it is, so the M1 to M4 helpers keep their folders.

M5's folder names must pass the guards that read and write M5's outputs: paths.check_allowed and paths.check_writable,
which refuse the marks of paths._REFUSED, and the read guard of scripts/samedata/compare.py, which refuses its
REFUSED_MARKS anywhere in the lower-case path and a folder named in its REFUSED_FOLDERS. SAMEDATA_MARKS and
SAMEDATA_FOLDERS copy those two tuples, since this module imports nothing from scripts/samedata. The marks are looked
for in the names that M5 chooses, not in the roots paths.OUT_DIR and paths.ISX_OUT.

A draw's M5 build (m5_stages, M5 Task 5) lies in draw_folder(dataset, key): its site layer, its inset and flat stages
and, written last, its build record BUILD_NAME, which records the plan draw that it was built for ({"key",
"scene_draw", "storeys"}). read_build holds the checks with which m5_stages.load_built begins: the folder and its
build record exist, the record is a JSON object of the dataset's draw, and the plan draw's scene_draw and storey
records are those that it records (plan_mismatch, Review Focus 1); each refusal is a ValueError naming the draw. They
live here, and not in m5_stages, because they need no pxr: render_list.main makes them before start() in Isaac's
environment, where pxr loads only after start() and m5_stages, whose writers import pxr, cannot be imported, while
load_built makes them through the same function, so that the two cannot drift apart. A stages root other than
stages_root() must not lie in paths.ISX_OUT or paths.OUT_DIR outside their m5 folders (check_stages_root), so that M5
never writes its stages into M3's or M4's places.

This module writes no file and makes no folder; it reads JSON records (read_record, read_build) through
paths.read_bytes, which passes paths.check_allowed, and it imports only the standard library and paths.
"""
from __future__ import annotations

import os

import paths

M5 = "m5"
M5_KINDS = ("assets", "stages", "layers", "raw", "encoded", "records")
SETS = ("varied", "single", "even")            # the render sets (design 5.12: single took the plain set's place)
VARIANTS = ("site", "nosite")                  # with and without site content (design 5.12 (2))
NOSITE_SUFFIX = "_nosite"                      # a no-site set or label pass: its with-site twin's name and this
LABEL_PASSES = ("flat", "tie")                 # the label passes of the sets with site content
NOSITE_SETS = ("varied_nosite", "single_nosite", "even_nosite")    # the sets without site content (variant_name's)
NOSITE_LABEL_PASSES = ("flat_nosite", "tie_nosite")                # their label passes (variant_name's)
COLOUR_SETS = SETS + NOSITE_SETS               # the colour sets: each render set in each variant
CODE_FILES = ("m5_paths.py", "paths.py")       # this module and the scripts/isaac modules it imports
_PROJECT_KINDS = ("records",)                  # written under paths.OUT_DIR; the others under paths.ISX_OUT
# the read guard of scripts/samedata/compare.py, copied: REFUSED_MARKS (refused anywhere in the lower-case path) and
# REFUSED_FOLDERS (refused as a folder name)
SAMEDATA_MARKS = ("c105edc105edc105", "replay", "kontrol", "ros2", "real", "closed_scores", "visit2", "main_finding",
                  "w6_columns", "q7", "sfm", "p2_student", "closed_labels", "closed_keys", "docs/reports")
SAMEDATA_FOLDERS = ("labels",)
BUILD_NAME = "build.json"                      # a draw's M5 build record, beside its site layer and stages
DRAW_KEYS = ("key", "scene_draw", "storeys")   # a plan draw's fields (samedata plan.DRAW_KEYS)


def _mark(form: str) -> str | None:
    """The first refusal mark in form, a lower-case path with forward slashes that starts and ends with '/': a mark of
    paths._REFUSED or of SAMEDATA_MARKS that it holds, or a name of SAMEDATA_FOLDERS that one of its folders has; None
    when it holds none."""
    for mark in paths._REFUSED + SAMEDATA_MARKS:
        if mark in form:
            return mark
    for folder in form.split("/"):
        if folder in SAMEDATA_FOLDERS:
            return folder
    return None


def check_name(part: str) -> str:
    """part when it may name an M5 folder, render set or label pass: a plain name (paths.PLAIN: letters, digits, '_'
    and '-') that, as a folder in lower case, holds no mark of paths._REFUSED or of SAMEDATA_MARKS and is not a name of
    SAMEDATA_FOLDERS ('labels'). ValueError naming the part, and the mark when it holds one, otherwise."""
    if not paths.is_plain(part):
        raise ValueError(f"{part!r} is not a plain name (letters, digits, '_' and '-')")
    mark = _mark("/" + part.lower() + "/")
    if mark is not None:
        raise ValueError(f"{part!r} holds the refusal mark {mark!r}")
    return part


def variant_name(name: str, variant: str) -> str:
    """The name of the render set or label pass name in variant (design 5.12): name itself for "site" and name +
    NOSITE_SUFFIX for "nosite" (varied_nosite, flat_nosite). ValueError naming the variant for one that VARIANTS does
    not hold, check_name's for a name that it refuses, and ValueError for a name that ends in NOSITE_SUFFIX already (a
    no-site name has no variant of its own)."""
    if variant not in VARIANTS:
        raise ValueError(f"M5 has no variant {variant!r}; the variants are {paths.joined(list(VARIANTS))}")
    check_name(name)
    if name.endswith(NOSITE_SUFFIX):
        raise ValueError(f"{name!r} is a no-site name already")
    return check_name(name + NOSITE_SUFFIX) if variant == "nosite" else name


def m5_folder(kind: str, *parts: str) -> str:
    """The folder of an M5 output: paths.OUT_DIR/m5/records/<parts...> for 'records' and paths.ISX_OUT/m5/<kind>/
    <parts...> for the other kinds of M5_KINDS, with the roots read at call time. ValueError naming the kind when it is
    not one of M5_KINDS, naming the part when check_name refuses a part, and naming the mark when the parts hold one
    only together (such as 'docs/reports' across two parts)."""
    if kind not in M5_KINDS:
        raise ValueError(f"M5 has no output kind {kind!r}; the kinds are {paths.joined(list(M5_KINDS))}")
    for part in parts:
        check_name(part)
    tail = "/".join((M5, kind) + parts)
    mark = _mark("/" + tail.lower() + "/")
    if mark is not None:
        raise ValueError(f"{tail!r} holds the refusal mark {mark!r}")
    root = paths.OUT_DIR if kind in _PROJECT_KINDS else paths.ISX_OUT
    return os.path.join(root, M5, kind, *parts)


def record_bytes(obj: dict) -> bytes:
    """obj, an M5 record, as the bytes of its JSON file: paths.json_bytes (indent 1, utf-8, one newline at the end;
    ValueError for a NaN or an infinity), whose lines end in LF on every system, since the bytes are written as they
    are. TypeError when obj is not a dict."""
    if not isinstance(obj, dict):
        raise TypeError(f"an M5 record is a dict, not a {type(obj).__name__}")
    return paths.json_bytes(obj)


# ------------------------------------------------------------------------------------------------ a draw's build

def stages_root() -> str:
    """The root of M5's draw stages, m5_folder("stages") (D:/isaac/out/m5/stages, read at call time)."""
    return m5_folder("stages")


def _form(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/").lower()


def _under(form: str, root_form: str) -> bool:
    return form == root_form or form.startswith(root_form + "/")


def check_stages_root(root: str) -> str:
    """root, a root of M5's draw stages, made absolute. ValueError for a root in paths.ISX_OUT or paths.OUT_DIR outside
    their m5 folder (the write guard alone would let M3's and M4's places pass)."""
    root = os.path.abspath(root)
    form = _form(root)
    for top in (paths.ISX_OUT, paths.OUT_DIR):
        m5 = os.path.join(top, M5)
        if _under(form, _form(top)) and not _under(form, _form(m5)):
            raise ValueError(f"{paths.posix(root)}: M5 writes its stages only under {paths.posix(m5)} in "
                             f"{paths.posix(top)}, never in another milestone's place")
    return root


def draw_folder(dataset: str, key: str, root: str | None = None) -> str:
    """<root>/<dataset>/<key>, the folder of a draw's M5 build, with root check_stages_root's of the root given
    (stages_root() for None). ValueError for a dataset or a key that check_name refuses and for a root outside M5's
    places."""
    for part in (dataset, key):
        check_name(part)
    return os.path.join(check_stages_root(stages_root() if root is None else root), dataset, key)


def plan_draw_key(plan_draw) -> str:
    """The key of a plan draw (a samedata plan's draw record); TypeError when plan_draw is not a dict (a key alone
    carries no records), ValueError when it lacks a plain key, a scene_draw dict or a storeys list."""
    if not isinstance(plan_draw, dict):
        raise TypeError(f"a plan draw is the plan's draw record {{{', '.join(DRAW_KEYS)}}}, not a "
                        f"{type(plan_draw).__name__}: its scene_draw and storeys are what a build must equal")
    key = plan_draw.get("key")
    if not (paths.is_plain(key) and isinstance(plan_draw.get("scene_draw"), dict)
            and isinstance(plan_draw.get("storeys"), list)):
        raise ValueError(f"plan draw {key!r}: it needs a plain key, a scene_draw dict and a storeys list")
    return key


def read_record(path: str, key: str, what: str) -> dict:
    """{"path" (absolute, forward slashes), "sha256", "content"} of the JSON object file path, the record what of draw
    key, read once through paths.read_bytes; ValueError naming the draw when it is missing, not valid JSON or not an
    object."""
    try:
        data = paths.read_bytes(path)
    except FileNotFoundError:
        raise ValueError(f"draw {key}: its {what} {paths.posix(path)} is missing") from None
    try:
        content = paths.decode_json(data, paths.posix(path))
    except ValueError as error:
        raise ValueError(f"draw {key}: {error}") from None
    if not isinstance(content, dict):
        raise ValueError(f"draw {key}: its {what} {paths.posix(path)} is not a JSON object")
    return {"path": paths.posix(path), "sha256": paths.sha256(data), "content": content}


def plan_mismatch(key: str, recorded, plan_draw: dict) -> str | None:
    """Why the plan draw is not the draw that a build record's plan_draw recorded (Review Focus 1), or None: its key,
    its scene_draw fields or its storey records (by index) differ."""
    recorded = recorded if isinstance(recorded, dict) else {}
    if recorded.get("key") != key:
        return f"{BUILD_NAME} records the draw {recorded.get('key')!r}"
    old, new = recorded.get("scene_draw"), plan_draw["scene_draw"]
    if old != new:
        old = old if isinstance(old, dict) else {}
        fields = sorted(name for name in {*old, *new} if old.get(name) != new.get(name))
        return f"the plan draw's scene_draw differs from the one the stages were built for in {paths.joined(fields)}"
    old, new = recorded.get("storeys"), plan_draw["storeys"]
    if old != new:
        old = old if isinstance(old, list) else []
        changed = [str(k) for k in range(max(len(old), len(new)))
                   if (old[k] if k < len(old) else None) != (new[k] if k < len(new) else None)]
        return (f"the plan draw's storey records differ from those the stages were built for in storey "
                f"{paths.joined(changed)}")
    return None


def without_draws(plan: dict, draws) -> tuple:
    """(a copy of plan without the frames of the named draws, those frames' keys in the plan's order): the user's
    decision of 17 Dec 2026 left a draw that Isaac could not render repeat-equal out of all ten arms. The draws
    list is kept, so the frames' draw indices stay valid. ValueError naming a draw the plan does not have, and when no
    frame is left."""
    names = list(draws)
    if not names:
        return {**plan}, []
    keys = [draw["key"] for draw in plan.get("draws", [])]
    unknown = [name for name in names if name not in keys]
    if unknown:
        raise ValueError(f"plan {plan.get('name')} has no draw {paths.joined(unknown)}")
    drop = {keys.index(name) for name in names}
    kept = [frame for frame in plan["frames"] if frame["draw"] not in drop]
    if not kept:
        raise ValueError(f"no frame of plan {plan.get('name')} is left without the draws {paths.joined(names)}")
    return {**plan, "frames": kept}, [frame["key"] for frame in plan["frames"] if frame["draw"] in drop]


def read_build(dataset: str, plan_draw: dict, root: str | None = None) -> dict:
    """The build record of the plan draw plan_draw (a samedata plan's draw record) of dataset, checked before a
    session: {"key", "folder" (draw_folder's, with root as it takes it), "rename" (paths.rename_text of the folder),
    "build" (read_record of the folder's BUILD_NAME)}. ValueError naming the draw (TypeError for a plan draw that is
    not a dict) when the folder or its build record is missing, the record is not a JSON object or is the build of
    another dataset's or draw's, or the plan draw is not the draw that it records (plan_mismatch, Review Focus 1).
    Nothing is written."""
    key = plan_draw_key(plan_draw)
    folder = draw_folder(dataset, key, root)
    rename = paths.rename_text(folder)
    if not os.path.isdir(folder):
        raise ValueError(f"draw {key}: no M5 build in {paths.posix(folder)}; build it with m5_stages.py --plan")
    path = os.path.join(folder, BUILD_NAME)
    if not os.path.isfile(path):
        raise ValueError(f"draw {key}: {paths.posix(folder)} holds no {BUILD_NAME}, an unfinished build; {rename}")
    build = read_record(path, key, BUILD_NAME)
    record = build["content"]
    if (record.get("dataset"), record.get("draw")) != (dataset, key):
        raise ValueError(f"draw {key}: {build['path']} is the build of {record.get('dataset')!r}'s draw "
                         f"{record.get('draw')!r}")
    reason = plan_mismatch(key, record.get("plan_draw"), plan_draw)
    if reason is not None:
        raise ValueError(f"draw {key}: {reason}; build it again for this plan draw: {rename}")
    return {"key": key, "folder": folder, "rename": rename, "build": build}
