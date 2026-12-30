"""M5's asset intake rules (M5 Task 7): the record of a downloaded asset, the check that every file which a USD layer
or a Wavefront MTL file refers to is local, and the asset list.

Every downloaded file (a sky, the maps of a texture set, a character and its textures) is stored under
D:/isaac/out/m5/assets/<kind>/ with its sha256, its size, its source URL and its licence recorded, and no file refers to
the network at render time (design 3 and 5.1). An asset that refers to a network path or to a missing file is refused
with the reference named, and nothing is written for it (Review Focus 2): check_local and record raise before anything
is written, and the asset list holds only records that record made.

check_local(usd_or_mtl_path) gives every asset path that a USD layer (LAYER_SUFFIXES) or an MTL file refers to, as a
sorted list without repeats: the absolute path, with forward slashes, of each file it names, and a name of
RENDERER_MDL as it is written. A relative reference is resolved against the folder of the file that holds it, as USD's
default resolver anchors it. A reference that names one of RENDERER_MDL exactly, with no folder, and that no file
beside the referring layer answers, is accepted as local: Isaac's renderer supplies these core MDL modules from its
own library (Isaac Sim 6.2's kit/mdl/core/Base and kit/mdl/rtx hold every one of them), and the downloaded NVIDIA
characters' OmniPBR shaders name OmniPBR.mdl (the controller's ruling of 13 Dec 2026). It raises ValueError naming the
file that holds the reference and the reference as written for:
- a network reference: a scheme of NETWORK_SCHEMES (http, https, omniverse or s3, in any case) before ':';
- any other URL scheme (two or more letters before ':', such as file: or ftp:; a drive letter is not a scheme);
- a reference to a place that paths.check_allowed refuses (outside its places, a network share among them, or under
  one of its refusal marks), with the guard's reason;
- a reference to a missing file, or to a folder;
- a layer that pxr cannot open, and an MTL texture statement that names no file or has an unknown option.
In a USD layer the references are its sublayers, the references and payloads of every prim spec and of every variant
(pxr gives a variant's path as an Sdf.VariantSpec, whose prim spec holds the arcs that the variant authors; deleted
list items refer to nothing), and every asset value (an Sdf.AssetPath alone, in an array, a dictionary or a
list) of an asset attribute's default and time samples and of the metadata of any spec and of the layer itself
(customData, assetInfo, clips and the others); an empty asset path refers to nothing, and the targets of connections
and relationships are paths, not asset paths (pxr hands them to Python as no spec). The layers that composition
opens (sublayers, references and payloads) are followed, each once, so the list also holds what they refer to; every
other file is checked to exist and is not opened. In an MTL file the references are the file names of its texture
statements (MTL_MAPS), after their options (MTL_OPTIONS); a name may hold spaces; a line that starts with '#' is a
comment. The file given to check_local itself passes paths.check_allowed (PermissionError) and must exist
(FileNotFoundError).

record(kind, name, files, source_url, licence) gives the record of an asset of kind (ASSET_KINDS) named name (a plain
name that m5_paths.check_name accepts): {"kind", "name", "source_url", "licence", "files": {label: {"path", "bytes",
"sha256"}}, "refers_to": {label: check_local of that file}} with a label for each USD layer and MTL file among files
(RECORD_KEYS). files maps a label of the caller's choice (a role such as "colour", or the file's name) to the file's
path; every file must exist under m5_folder("assets", kind), and every local file that a USD layer or an MTL file among
them refers to must be one of them, so that each file used at render time has its sha256 recorded. source_url is the
https URL the asset came from (TLS was never turned off) and licence its licence text. ValueError for any of these
rules and for what check_local refuses, before any file is hashed; record writes nothing.

write_asset_list(records) writes the asset list, m5_folder("records")/assets.json (asset_list_path), as the new file
{"format": LIST_FORMAT, "code": paths.code_hashes(*CODE_FILES), "assets": {kind: {name: record}}}, with the kinds in
the order of ASSET_KINDS and the names sorted, as m5_paths.record_bytes gives it (LF); ValueError for no records, a
record whose keys are not RECORD_KEYS, an unknown kind, a name that check_name refuses and two records of one kind and
name; FileExistsError with the rename instruction (paths.rename_text) when the list exists. asset_list() reads it back
(paths.read_json) and returns it; ValueError naming the file when it is not such a list or a record does not stand
under its own kind and name, FileNotFoundError when no list has been written.

The module reads through paths.check_allowed (paths.read_bytes, paths.read_json and pxr's Sdf.Layer.FindOrOpen), writes
only the asset list through paths.check_writable (paths.make_folder, paths.write_new), and imports paths and m5_paths;
pxr only inside check_local's USD branch.
"""
from __future__ import annotations

import os
import re

import m5_paths
import paths

# m5_assets.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("m5_assets.py", "m5_paths.py", "paths.py")
ASSET_KINDS = ("skies", "textures", "people")
NETWORK_SCHEMES = ("http", "https", "omniverse", "s3")
# the core MDL modules that Isaac Sim 6.2's renderer supplies from its own library, accepted as local by name (the
# controller's ruling, 13 Dec 2026): the surface materials of kit/mdl/core/Base and kit/mdl/rtx's UsdPreviewSurface
RENDERER_MDL = ("OmniPBR.mdl", "OmniPBR_Opacity.mdl", "OmniPBR_ClearCoat.mdl", "OmniPBR_ClearCoat_Opacity.mdl",
                "OmniSurface.mdl", "OmniSurfaceLite.mdl", "OmniGlass.mdl", "OmniGlass_Opacity.mdl", "OmniEmissive.mdl",
                "UsdPreviewSurface.mdl")
LAYER_SUFFIXES = (".usd", ".usda", ".usdc")    # the USD layers that check_local reads; .usdz packages are not read
MTL_SUFFIX = ".mtl"
# the MTL statements that name a texture file (lower case)
MTL_MAPS = ("map_ka", "map_kd", "map_ks", "map_ke", "map_ns", "map_d", "map_tr", "map_bump", "bump", "disp", "decal",
            "refl", "norm", "map_pr", "map_pm", "map_ps", "map_rma", "map_orm")
# the MTL texture options and the fewest and most arguments that each one takes (the -o, -s and -t offsets take one to
# three numbers)
MTL_OPTIONS = {"-blendu": (1, 1), "-blendv": (1, 1), "-boost": (1, 1), "-cc": (1, 1), "-clamp": (1, 1),
               "-bm": (1, 1), "-imfchan": (1, 1), "-texres": (1, 1), "-type": (1, 1), "-mm": (2, 2), "-o": (1, 3),
               "-s": (1, 3), "-t": (1, 3)}
LIST_NAME = "assets.json"
LIST_FORMAT = "m5-assets/1"
RECORD_KEYS = ("kind", "name", "source_url", "licence", "files", "refers_to")
FILE_KEYS = ("path", "bytes", "sha256")
_SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.-]+):")     # a URL scheme: two or more characters (a drive letter has one)
# spec metadata not searched for asset values: the composition arcs, read through the layer's subLayerPaths and the
# list ops of the prim specs and of the variants' prim specs, and the sublayers' offsets (numbers, which pxr cannot
# hand to Python as metadata)
_ARC_KEYS = ("subLayers", "subLayerOffsets", "references", "payload")


def _local(ref: str, holder: str, where: str) -> tuple:
    """(the reference ref, checked: the absolute path with forward slashes of the file it names, or ref itself for a
    name of RENDERER_MDL that no file beside holder answers; whether it names a file). holder is the file that holds
    ref and where names it in a refusal. ValueError naming where and ref for a URL scheme, a place that
    paths.check_allowed refuses and a missing file or a folder."""
    told = f"{where} refers to {ref!r}"
    scheme = _SCHEME.match(ref)
    if scheme is not None:
        name = scheme.group(1).lower()
        if name in NETWORK_SCHEMES:
            raise ValueError(f"{told}, a network reference ({name}); every file of an asset must be local")
        raise ValueError(f"{told}, a {name} URL, not a local file path")
    target = os.path.join(os.path.dirname(holder), ref)
    try:
        full = paths.check_allowed(target)
    except PermissionError as e:
        raise ValueError(f"{told}, a place that paths.check_allowed refuses: {e}") from e
    if os.path.isfile(full):
        return paths.posix(full), True
    if ref in RENDERER_MDL:
        return ref, False
    raise ValueError(f"{told}, which is missing ({paths.posix(full)})")


def _asset_values(value, Sdf) -> list:
    """The paths of the Sdf.AssetPath values in value: an asset path, an array of them, or a dictionary, list or tuple
    that holds them at any depth. Other values (strings, numbers, numeric arrays, list ops) hold none."""
    if isinstance(value, Sdf.AssetPath):
        return [value.path]
    if isinstance(value, Sdf.AssetPathArray):
        return [item.path for item in value]
    if isinstance(value, dict):
        return [ref for item in value.values() for ref in _asset_values(item, Sdf)]
    if isinstance(value, (list, tuple)):
        return [ref for item in value for ref in _asset_values(item, Sdf)]
    return []


def _authored(layer, Sdf, where: str) -> list:
    """[(reference, whether composition opens it as a layer)] of every non-empty asset path that layer authors (module
    docstring), in the layer's order. ValueError naming where (the layer) for metadata that pxr cannot hand to Python,
    whose asset paths could not be checked."""
    found = [(ref, True) for ref in layer.subLayerPaths]
    asset_types = (str(Sdf.ValueTypeNames.Asset), str(Sdf.ValueTypeNames.AssetArray), "")

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if spec is None:                                 # a connection's or a relationship's target: a path, no asset
            return
        # a variant's path gives an Sdf.VariantSpec, which is no Sdf.PrimSpec: its prim spec holds the arcs it authors
        prim = spec.primSpec if isinstance(spec, Sdf.VariantSpec) else spec
        if isinstance(prim, Sdf.PrimSpec) and not isinstance(prim, Sdf.PseudoRootSpec):
            for arcs in (prim.referenceList, prim.payloadList):
                for items in (arcs.explicitItems, arcs.addedItems, arcs.prependedItems, arcs.appendedItems,
                              arcs.orderedItems):
                    found.extend((item.assetPath, True) for item in items)
        # an attribute of another type holds no asset value, and its default may be a large array
        valued = not isinstance(spec, Sdf.AttributeSpec) or str(spec.typeName) in asset_types
        for key in spec.ListInfoKeys():
            if key in _ARC_KEYS or (not valued and key in ("default", "timeSamples")):
                continue
            try:
                value = spec.GetInfo(key)
            except TypeError as e:                       # no converter: refused, never passed over
                raise ValueError(f"{where}: pxr cannot hand the metadata {key!r} of {path} to Python, so its asset "
                                 f"paths cannot be checked") from e
            found.extend((ref, False) for ref in _asset_values(value, Sdf))

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return [(ref, opens) for ref, opens in found if ref]


def _layer_references(start: str) -> set:
    """The checked references (_local) of the USD layer start and of every layer that composition opens from it, each
    layer read once through pxr's Sdf.Layer.FindOrOpen after paths.check_allowed; ValueError for what _local refuses
    and for a layer that pxr cannot open."""
    from pxr import Sdf, Tf

    found, seen, todo = set(), set(), [(start, None, None)]
    while todo:
        path, holder, ref = todo.pop()
        if os.path.normcase(os.path.abspath(path)) in seen:
            continue
        seen.add(os.path.normcase(os.path.abspath(path)))
        try:
            layer = Sdf.Layer.FindOrOpen(paths.check_allowed(path))
            error = None
        except Tf.ErrorException as e:
            layer, error = None, e
        if layer is None:
            told = (f"{paths.posix(path)}: pxr cannot open it as a USD layer" if holder is None else
                    f"{paths.posix(holder)} refers to {ref!r} as a layer, which pxr cannot open ({paths.posix(path)})")
            raise ValueError(told) from error
        for authored, opens in _authored(layer, Sdf, paths.posix(path)):
            checked, is_file = _local(authored, path, paths.posix(path))
            found.add(checked)
            if opens and is_file:
                todo.append((checked, path, authored))
    return found


def _number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _mtl_name(words: list, where: str) -> str:
    """The file name of an MTL texture statement split into words (the statement first): the words after its options
    (MTL_OPTIONS and their arguments), joined by single spaces. ValueError naming where for an unknown option, an
    option without its arguments and a statement that names no file."""
    i = 1
    while i < len(words) and words[i].startswith("-"):
        option = words[i].lower()
        if option not in MTL_OPTIONS:
            raise ValueError(f"{where}: unknown texture option {words[i]!r} in {words[0]}")
        low, high = MTL_OPTIONS[option]
        taken = 0
        while taken < high and i + 1 + taken < len(words) and (taken < low or _number(words[i + 1 + taken])):
            taken += 1
        if taken < low:
            count = "1 argument" if high == 1 else f"{low} arguments" if low == high else f"{low} to {high} arguments"
            raise ValueError(f"{where}: the option {words[i]!r} of {words[0]} takes {count}")
        i += 1 + taken
    if i >= len(words):
        raise ValueError(f"{where}: {words[0]} names no file")
    return " ".join(words[i:])


def _mtl_references(full: str) -> set:
    """The checked references (_local) of the texture statements of the MTL file full, read through paths.read_bytes
    as UTF-8; ValueError naming the file and the line."""
    data = paths.read_bytes(full)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"{paths.posix(full)}: an MTL file is read as UTF-8 text ({e})") from e
    found = set()
    for number, line in enumerate(text.splitlines(), start=1):
        words = line.split()
        if words and words[0].lower() in MTL_MAPS:
            where = f"{paths.posix(full)}:{number}"
            found.add(_local(_mtl_name(words, where), full, where)[0])
    return found


def check_local(usd_or_mtl_path) -> list:
    """Every asset path that the USD layer or MTL file usd_or_mtl_path refers to, sorted, each once (module
    docstring); ValueError for a network reference, a missing file and the other refusals, naming the reference."""
    full = paths.check_allowed(os.fspath(usd_or_mtl_path))
    if not os.path.isfile(full):
        raise FileNotFoundError(f"{paths.posix(full)}: no such file")
    suffix = os.path.splitext(full)[1].lower()
    if suffix == MTL_SUFFIX:
        return sorted(_mtl_references(full))
    if suffix in LAYER_SUFFIXES:
        return sorted(_layer_references(full))
    raise ValueError(f"{paths.posix(full)} is neither a USD layer ({paths.joined(list(LAYER_SUFFIXES))}) nor an MTL "
                     f"file ({MTL_SUFFIX})")


def _inside(path: str, root: str) -> bool:
    """True when path lies under the folder root (case as the system compares it)."""
    form, base = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(root))
    return form.startswith(base.rstrip(os.sep) + os.sep)


def record(kind, name, files, source_url, licence) -> dict:
    """The record of an asset (module docstring): the path, size and sha256 of each of its files, its source URL and
    licence, and what each of its USD layers and MTL files refers to. ValueError before any file is hashed for an
    unknown kind, a name that m5_paths.check_name refuses, files that is not a non-empty dict of labels to paths, a
    file that is missing or lies outside m5_folder("assets", kind), a source that is not an https URL, an empty
    licence, a reference that check_local refuses and a local reference that is not among files; PermissionError from
    paths.check_allowed for a file under one of its refusal marks. Writes nothing."""
    if kind not in ASSET_KINDS:
        raise ValueError(f"{kind!r} is not an asset kind ({paths.joined(list(ASSET_KINDS))})")
    m5_paths.check_name(name)
    if not isinstance(files, dict) or not files:
        raise ValueError(f"the files of {kind} {name} must be a non-empty dict of labels to paths")
    if (not isinstance(source_url, str) or source_url[:8].lower() != "https://" or len(source_url) <= 8
            or any(c.isspace() for c in source_url)):
        raise ValueError(f"the source of {kind} {name} must be an https URL without spaces, not {source_url!r}")
    if not isinstance(licence, str) or not licence.strip():
        raise ValueError(f"the licence of {kind} {name} must be given as text, not {licence!r}")
    root = m5_paths.m5_folder("assets", kind)
    found = {}
    for label, path in files.items():
        try:
            path = os.fspath(path)
        except TypeError:
            path = None
        if not isinstance(label, str) or not label or not isinstance(path, str):
            raise ValueError(f"the files of {kind} {name} map labels to paths; {label!r}: {files[label]!r} does not")
        if not _inside(path, root):
            raise ValueError(f"{label}: {paths.posix(path)} lies outside {paths.posix(root)}, the {kind} assets")
        full = paths.check_allowed(path)
        if not os.path.isfile(full):
            raise ValueError(f"{label}: {paths.posix(full)} is missing")
        found[label] = full
    recorded = {os.path.normcase(full) for full in found.values()}
    refers_to = {}
    for label, full in found.items():
        if os.path.splitext(full)[1].lower() in (*LAYER_SUFFIXES, MTL_SUFFIX):
            refers_to[label] = check_local(full)
            for ref in refers_to[label]:
                if ref not in RENDERER_MDL and os.path.normcase(os.path.abspath(ref)) not in recorded:
                    raise ValueError(f"{label}: {paths.posix(full)} refers to {ref}, which is not among the files of "
                                     f"{kind} {name}; every file used at render time is recorded")
    hashed = {}
    for label, full in found.items():
        data = paths.read_bytes(full)
        hashed[label] = {"path": paths.posix(full), "bytes": len(data), "sha256": paths.sha256(data)}
    return {"kind": kind, "name": name, "source_url": source_url, "licence": licence, "files": hashed,
            "refers_to": refers_to}


def asset_list_path() -> str:
    """m5_folder("records")/assets.json, the asset list (paths.OUT_DIR read at call time)."""
    return os.path.join(m5_paths.m5_folder("records"), LIST_NAME)


def _check_record(rec, where: str) -> None:
    """ValueError naming where unless rec has the shape of a record that record makes: the keys of RECORD_KEYS, a kind
    of ASSET_KINDS, a name that m5_paths.check_name accepts, files a non-empty dict of entries with the keys of
    FILE_KEYS and refers_to a dict of lists."""
    if not isinstance(rec, dict) or set(rec) != set(RECORD_KEYS):
        raise ValueError(f"{where}: an asset record has the keys {paths.joined(list(RECORD_KEYS))}")
    if rec["kind"] not in ASSET_KINDS:
        raise ValueError(f"{where}: {rec['kind']!r} is not an asset kind")
    try:
        m5_paths.check_name(rec["name"])
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from e
    if (not isinstance(rec["files"], dict) or not rec["files"]
            or any(not isinstance(entry, dict) or set(entry) != set(FILE_KEYS) for entry in rec["files"].values())
            or not isinstance(rec["refers_to"], dict)
            or any(not isinstance(refs, list) for refs in rec["refers_to"].values())):
        raise ValueError(f"{where}: the files or references of {rec['kind']} {rec['name']} are not as record gives "
                         f"them")


def write_asset_list(records) -> str:
    """Write the asset list of records (each made by record) as the new file asset_list_path() and return its path
    (module docstring); each record's keys and its files' keys are written in the order of RECORD_KEYS and FILE_KEYS.
    Every check comes before anything is written."""
    if not isinstance(records, (list, tuple)) or not records:
        raise ValueError("the asset list needs at least one record")
    listed = {kind: {} for kind in ASSET_KINDS}
    for i, rec in enumerate(records):
        _check_record(rec, f"record {i}")
        if rec["name"] in listed[rec["kind"]]:
            raise ValueError(f"record {i}: {rec['kind']} {rec['name']} is listed twice")
        listed[rec["kind"]][rec["name"]] = {
            **{key: rec[key] for key in RECORD_KEYS},
            "files": {label: {key: entry[key] for key in FILE_KEYS} for label, entry in rec["files"].items()}}
    data = m5_paths.record_bytes({"format": LIST_FORMAT, "code": paths.code_hashes(*CODE_FILES),
                                  "assets": {kind: dict(sorted(listed[kind].items())) for kind in ASSET_KINDS}})
    path = asset_list_path()
    if os.path.lexists(paths.check_writable(path)):
        raise FileExistsError(f"{paths.posix(path)} exists; {paths.rename_text(paths.posix(path))}")
    paths.make_folder(os.path.dirname(path))
    paths.write_new(path, data)
    return path


def asset_list() -> dict:
    """The asset list, read from asset_list_path() (module docstring); ValueError naming the file unless it holds
    LIST_FORMAT with every kind of ASSET_KINDS, in that order, and each record under its own kind and name;
    FileNotFoundError when no list has been written."""
    path = asset_list_path()
    listed = paths.read_json(path)
    where = paths.posix(path)
    if (not isinstance(listed, dict) or listed.get("format") != LIST_FORMAT
            or not isinstance(listed.get("assets"), dict) or tuple(listed["assets"]) != ASSET_KINDS):
        raise ValueError(f"{where} is not an M5 asset list ({LIST_FORMAT}, with the kinds "
                         f"{paths.joined(list(ASSET_KINDS))})")
    for kind, named in listed["assets"].items():
        if not isinstance(named, dict):
            raise ValueError(f"{where}: the {kind} of the asset list are not a dict of names to records")
        for name, rec in named.items():
            _check_record(rec, f"{where}, {kind} {name}")
            if rec["kind"] != kind or rec["name"] != name:
                raise ValueError(f"{where}: the record of {rec['kind']} {rec['name']} stands under {kind} {name}")
    return listed
