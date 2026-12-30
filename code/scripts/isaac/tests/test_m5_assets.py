"""M5 Task 7: the asset intake rules (m5_assets.py).

Every downloaded asset (a sky, a texture set, a character) is stored under D:/isaac/out/m5/assets/<kind> with the sha256
and the size of each of its files, its source URL and its licence (record), and no file of it may refer to the network
or to a missing file (check_local, Review Focus 2): the intake refuses such an asset with the reference named, and
nothing is written for it. check_local reads a USD layer or a Wavefront MTL file and gives every asset path that it
refers to; the controller's ruling of 13 Dec 2026 accepts a short list of MDL modules that Isaac's renderer supplies
(OmniPBR.mdl, which the downloaded NVIDIA characters name, among them) as local. write_asset_list and asset_list write
and read the asset list, work/out/isaac/m5/records/assets.json.

The layers here are small .usda texts written by the tests; the expected paths, sizes and sha256 values come from the
files as the tests wrote them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import pytest

import m5_assets as A
import m5_paths as M
import paths as P
from conftest import ISAAC_DIR, import_closure

NETWORK = {"http": "http://example.com/assets/tex.png", "https": "https://example.com/assets/tex.png",
           "omniverse": "omniverse://localhost/NVIDIA/Assets/tex.png", "s3": "s3://bucket/assets/tex.png",
           "HTTPS": "HTTPS://EXAMPLE.COM/ASSETS/TEX.PNG"}
LICENCE = "CC0 (Poly Haven, https://polyhaven.com/license)"
SOURCE = "https://example.com/assets/worker/"
# a character's material, as the downloaded NVIDIA characters author it: an OmniPBR shader with three textures;
# {orm} stands for the ORM texture's reference (str.replace, since the text holds braces)
CHARACTER = """#usda 1.0
def Xform "Character"
{
    def Material "Looks"
    {
        def Shader "Shader"
        {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
            asset inputs:diffuse_texture = @./textures/base.png@ (
                customData = {
                    asset default = @@
                }
            )
            asset inputs:normalmap_texture = @textures/normal.png@
            asset inputs:ORM_texture = @{orm}@
            asset inputs:opacity_texture = @@
        }
    }
}
"""
# a layer that refers to {ref} in one place each: a texture input, a sublayer, a reference, a payload, customData, a
# time sample, an asset array, a variant's shader, a variant's own reference and payload (pxr gives a variant's path as
# an Sdf.VariantSpec, not an Sdf.PrimSpec) and an MDL source
PLACES = {
    "texture": '#usda 1.0\ndef Shader "S"\n{{\n    asset inputs:diffuse_texture = @{ref}@\n}}\n',
    "sublayer": "#usda 1.0\n(\n    subLayers = [@{ref}@]\n)\n",
    "reference": '#usda 1.0\ndef Xform "A" (\n    references = @{ref}@\n)\n{{\n}}\n',
    "payload": '#usda 1.0\ndef Xform "A" (\n    payload = @{ref}@\n)\n{{\n}}\n',
    "custom data": '#usda 1.0\ndef Xform "A" (\n    customData = {{\n        asset a = @{ref}@\n    }}\n)\n{{\n}}\n',
    "time sample": '#usda 1.0\ndef Xform "A"\n{{\n    asset t.timeSamples = {{\n        0: @{ref}@,\n    }}\n}}\n',
    "asset array": '#usda 1.0\ndef Xform "A"\n{{\n    asset[] t = [@./ok.png@, @{ref}@]\n}}\n',
    "variant": ('#usda 1.0\ndef Xform "A" (\n    variantSets = "v"\n    variants = {{\n'
                '        string v = "one"\n    }}\n)\n'
                '{{\n    variantSet "v" = {{\n        "one" {{\n            def Shader "S"\n            {{\n'
                '                asset inputs:file = @{ref}@\n            }}\n        }}\n    }}\n}}\n'),
    "variant reference": ('#usda 1.0\ndef Xform "A" (\n    variantSets = "v"\n    variants = {{\n'
                          '        string v = "one"\n    }}\n)\n'
                          '{{\n    variantSet "v" = {{\n        "one" (\n            prepend references = @{ref}@\n'
                          '        ) {{\n        }}\n    }}\n}}\n'),
    "variant payload": ('#usda 1.0\ndef Xform "A" (\n    variantSets = "v"\n    variants = {{\n'
                        '        string v = "one"\n    }}\n)\n'
                        '{{\n    variantSet "v" = {{\n        "one" (\n            prepend payload = @{ref}@\n'
                        '        ) {{\n        }}\n    }}\n}}\n'),
    "mdl source": '#usda 1.0\ndef Shader "S"\n{{\n    uniform asset info:mdl:sourceAsset = @{ref}@\n}}\n',
}
# the places where composition opens a layer
LAYER_PLACES = ("sublayer", "reference", "payload", "variant reference", "variant payload")
# a character whose two variants each author an arc themselves: the variant "boots" holds boots.usda as a payload and
# the variant "vest" references vest.usda
OUTFIT = """#usda 1.0
def Xform "Worker" (
    variantSets = "outfit"
    variants = {
        string outfit = "vest"
    }
)
{
    variantSet "outfit" = {
        "boots" (
            prepend payload = @boots.usda@
        ) {
        }
        "vest" (
            prepend references = @./vest.usda@
        ) {
        }
    }
}
"""
MTL = ("# a material file\r\nnewmtl concrete\r\nKd 0.8 0.8 0.8\r\n"
       "map_Kd -s 1 1 1 -o 0.5 0.5 textures/concrete diff.png\r\n"
       "map_Bump -bm 0.5 textures/normal.png\r\n\r\n   # an indented comment\r\nbump textures/normal.png\r\n"
       "map_Ks -clamp on -imfchan r ./textures/spec.png\r\nrefl -type sphere -mm 0 1 textures/sky.png\r\n")


def write(path, text) -> str:
    """Write text (utf-8, as given) to the new file path, with its folders; its path as a str."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(text.encode("utf-8") if isinstance(text, str) else text)
    return str(path)


def snapshot(root) -> dict:
    """{relative path: bytes} of every file under root, and every folder with None."""
    found = {}
    for folder, dirs, names in os.walk(root):
        for name in dirs:
            found[os.path.relpath(os.path.join(folder, name), root)] = None
        for name in names:
            path = os.path.join(folder, name)
            with open(path, "rb") as f:
                found[os.path.relpath(path, root)] = f.read()
    return found


@pytest.fixture
def places(tmp_path, monkeypatch):
    """M5's roots under tmp_path (paths.OUT_DIR tmp_path/out, paths.ISX_OUT tmp_path/isx); the assets folder."""
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    return tmp_path / "isx" / "m5" / "assets"


def worker(assets, orm="../worker/textures/orm.png") -> dict:
    """A character in assets/people/worker: worker.usda (CHARACTER, its ORM texture named orm) and its three textures,
    each with bytes of its own; {label: path}."""
    folder = assets / "people" / "worker"
    files = {"usd": write(folder / "worker.usda", CHARACTER.replace("{orm}", orm))}
    for label in ("base", "normal", "orm"):
        files[label] = write(folder / "textures" / f"{label}.png", f"the {label} texture".encode())
    return files


def file_entry(path) -> dict:
    with open(path, "rb") as f:
        data = f.read()
    return {"path": P.posix(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def test_record_hashes_every_file(places):
    files = worker(places)
    record = A.record("people", "worker", files, SOURCE, "NVIDIA Isaac Sim Additional Software and Materials License")
    assert record == {"kind": "people", "name": "worker", "source_url": SOURCE,
                      "licence": "NVIDIA Isaac Sim Additional Software and Materials License",
                      "files": {label: file_entry(path) for label, path in files.items()},
                      "refers_to": {"usd": sorted([P.posix(files[k]) for k in ("base", "normal", "orm")]
                                                  + ["OmniPBR.mdl"])}}
    assert json.loads(M.record_bytes(record).decode("utf-8")) == record         # plain JSON
    # a sky (one Radiance file) and a texture set (three JPEGs) refer to nothing
    sky = write(places / "skies" / "field_4k.hdr", b"#?RADIANCE\n" + bytes(range(256)) * 9)
    record = A.record("skies", "field", {"hdr": sky}, "https://example.com/field_4k.hdr", LICENCE)
    assert record["files"] == {"hdr": file_entry(sky)} and record["refers_to"] == {}
    maps = {kind: write(places / "textures" / "slab" / f"slab_{kind}_2k.jpg", f"jpeg of {kind}".encode() * 1000)
            for kind in ("diff", "rough", "nor_gl")}
    record = A.record("textures", "slab", maps, "https://example.com/slab/", LICENCE)
    assert record["files"] == {kind: file_entry(path) for kind, path in maps.items()}
    assert len({entry["sha256"] for entry in record["files"].values()}) == 3


def test_intake_refuses_network_references(places, tmp_path):
    # Review Focus 2: a layer with an https asset path and one with a missing texture both raise ValueError naming
    # the path, and nothing is written for that asset
    remote = worker(places, orm="https://example.com/assets/orm.png")
    for check in (lambda: A.check_local(remote["usd"]),
                  lambda: A.record("people", "worker", remote, SOURCE, LICENCE)):
        before = snapshot(tmp_path)
        with pytest.raises(ValueError, match=re.escape("'https://example.com/assets/orm.png'")) as caught:
            check()
        assert "network" in str(caught.value) and P.posix(remote["usd"]) in str(caught.value)
        assert snapshot(tmp_path) == before
    missing = {"usd": write(places / "people" / "lost" / "lost.usda",
                            CHARACTER.replace("{orm}", "./textures/orm.png"))}
    for label in ("base", "normal"):                       # the ORM texture was never downloaded
        missing[label] = write(places / "people" / "lost" / "textures" / f"{label}.png", label.encode())
    for check in (lambda: A.check_local(missing["usd"]),
                  lambda: A.record("people", "lost", missing, SOURCE, LICENCE)):
        before = snapshot(tmp_path)
        with pytest.raises(ValueError, match=re.escape("'./textures/orm.png'")) as caught:
            check()
        assert "missing" in str(caught.value)
        assert P.posix(places / "people" / "lost" / "textures" / "orm.png") in str(caught.value)
        assert snapshot(tmp_path) == before
    assert not os.path.exists(A.asset_list_path())


# Beyond the brief


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("scheme", NETWORK)
def test_network_reference_refused_in_every_place(tmp_path, place, scheme):
    write(tmp_path / "ok.png", b"ok")
    ref = NETWORK[scheme]
    layer = write(tmp_path / "asset.usda", PLACES[place].format(ref=ref))
    with pytest.raises(ValueError, match=re.escape(repr(ref)) + ".*network"):
        A.check_local(layer)
    # the same reference in a layer that a local layer references
    parent = write(tmp_path / "parent.usda", PLACES["reference"].format(ref="./asset.usda"))
    with pytest.raises(ValueError, match=re.escape(P.posix(layer)) + ".*" + re.escape(repr(ref))):
        A.check_local(parent)


@pytest.mark.parametrize("place", PLACES)
def test_missing_file_refused_in_every_place(tmp_path, place):
    write(tmp_path / "ok.png", b"ok")
    ref = "./missing.usda" if place in LAYER_PLACES else "./textures/missing.png"
    layer = write(tmp_path / "asset.usda", PLACES[place].format(ref=ref))
    with pytest.raises(ValueError, match=re.escape(repr(ref)) + ".*missing"):
        A.check_local(layer)


def test_check_local_lists_every_reference(tmp_path):
    files = worker(tmp_path / "assets")                    # its ORM texture named through '..'
    folder = tmp_path / "assets" / "people" / "worker"
    write(folder / "textures" / "extra.png", b"extra")
    write(folder / "extra.usda", PLACES["texture"].format(ref="textures/extra.png"))
    assert A.check_local(files["usd"]) == sorted([P.posix(files[k]) for k in ("base", "normal", "orm")]
                                                 + ["OmniPBR.mdl"])
    # a layer whose sublayers are a layer with one more texture, the character and a layer that sublayers it again (a
    # cycle): every layer is followed once, and the list holds every file reached, the first layer among them
    main = write(folder / "main.usda",
                 "#usda 1.0\n(\n    subLayers = [@./extra.usda@, @worker.usda@, @./loop.usda@]\n)\n")
    loop = write(folder / "loop.usda", "#usda 1.0\n(\n    subLayers = [@./main.usda@]\n)\n")
    expected = sorted([P.posix(folder / "extra.usda"), P.posix(folder / "textures" / "extra.png"),
                       P.posix(files["usd"]), *(P.posix(files[k]) for k in ("base", "normal", "orm")), "OmniPBR.mdl",
                       P.posix(main), P.posix(loop)])
    assert A.check_local(main) == expected and A.check_local(loop) == expected
    # a layer that refers to nothing (empty asset paths and internal references only)
    empty = write(tmp_path / "empty.usda", '#usda 1.0\ndef Xform "A" (\n    references = </B>\n)\n{\n'
                                           '    asset a = @@\n}\ndef Xform "B"\n{\n}\n')
    assert A.check_local(empty) == []
    # connections and relationships, as the characters' materials and skeletons have them: their targets are paths
    # (which pxr hands to Python as no spec), not asset paths
    bound = write(folder / "bound.usda", '#usda 1.0\ndef Material "M"\n{\n'
                                         '    token outputs:mdl:surface.connect = </M/Shader.outputs:out>\n'
                                         '    def Shader "Shader"\n    {\n'
                                         '        uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@\n'
                                         '        asset inputs:diffuse_texture = @./textures/base.png@\n'
                                         '        token outputs:out\n    }\n}\n'
                                         'def Mesh "Body"\n{\n    rel material:binding = </M>\n'
                                         '    rel skel:skeleton = [</Skel>, </M>]\n}\n')
    assert A.check_local(bound) == sorted([P.posix(files["base"]), "OmniPBR.mdl"])


def test_variant_arcs_are_listed_and_followed(places, tmp_path):
    # pxr gives a variant's path as an Sdf.VariantSpec, not an Sdf.PrimSpec: the references and payloads that a
    # variant authors itself are listed and followed like a prim's, and record needs every layer that they open
    folder = places / "people" / "outfit"
    files = {"outfit": write(folder / "outfit.usda", OUTFIT)}
    for label in ("vest", "boots"):
        files[label] = write(folder / f"{label}.usda", PLACES["texture"].format(ref=f"textures/{label}.png"))
        files[f"{label} texture"] = write(folder / "textures" / f"{label}.png", f"the {label} texture".encode())
    reached = sorted(P.posix(path) for label, path in files.items() if label != "outfit")
    assert A.check_local(files["outfit"]) == reached
    assert A.record("people", "outfit", files, SOURCE, LICENCE)["refers_to"]["outfit"] == reached
    for label in ("vest", "boots"):                        # a layer that only a variant's arc opens
        fewer = {key: path for key, path in files.items() if key != label}
        with pytest.raises(ValueError, match=re.escape(P.posix(files[label])) + ".*not among the files"):
            A.record("people", "outfit", fewer, SOURCE, LICENCE)
    # the review's case: a variant that references a remote layer; check_local and record refuse it with the
    # reference named, and nothing is written for that asset
    remote = write(places / "people" / "vested" / "vested.usda",
                   PLACES["variant reference"].format(ref="https://example.com/vest.usda"))
    told = re.escape(P.posix(remote)) + ".*" + re.escape("'https://example.com/vest.usda'") + ".*network"
    for check in (lambda: A.check_local(remote),
                  lambda: A.record("people", "vested", {"usd": remote}, SOURCE, LICENCE)):
        before = snapshot(tmp_path)
        with pytest.raises(ValueError, match=told):
            check()
        assert snapshot(tmp_path) == before
    assert not os.path.exists(A.asset_list_path())


def test_renderer_mdl_names_only_as_written(tmp_path):
    assert "OmniPBR.mdl" in A.RENDERER_MDL and len(A.RENDERER_MDL) == len(set(A.RENDERER_MDL))
    assert all(name.endswith(".mdl") and "/" not in name and "\\" not in name for name in A.RENDERER_MDL)
    for name in A.RENDERER_MDL:                            # each one stands as written
        layer = write(tmp_path / f"{name}.usda", PLACES["mdl source"].format(ref=name))
        assert A.check_local(layer) == [name]
    for i, ref in enumerate(("./OmniPBR.mdl", "mdl/OmniPBR.mdl", "omnipbr.mdl", "OmniPBR", "Custom.mdl",
                             "nvidia/core.mdl")):
        layer = write(tmp_path / f"case_{i}.usda", PLACES["mdl source"].format(ref=ref))
        with pytest.raises(ValueError, match=re.escape(repr(ref)) + ".*missing"):
            A.check_local(layer)
    # a module of that name beside the layer is a local file like any other
    folder = tmp_path / "own"
    own = write(folder / "OmniPBR.mdl", b"mdl 1.7;")
    layer = write(folder / "asset.usda", PLACES["mdl source"].format(ref="OmniPBR.mdl"))
    assert A.check_local(layer) == [P.posix(own)]


def test_other_schemes_and_places_refused(tmp_path):
    outside = os.path.join(os.path.dirname(ISAAC_DIR), "samedata", "plan.py")
    assert os.path.isfile(outside)                         # it exists, outside the places that this tool may read
    write(tmp_path / "textures" / "x.png", b"x")           # ./textures is a folder, not a file
    for i, (ref, why) in enumerate((("file:///C:/assets/tex.png", "file"), ("ftp://example.com/tex.png", "ftp"),
                                    (P.posix(outside), "outside the places"), ("./textures", "missing"))):
        layer = write(tmp_path / f"case_{i}.usda", PLACES["texture"].format(ref=ref))
        with pytest.raises(ValueError, match=re.escape(repr(ref)) + ".*" + why):
            A.check_local(layer)
    # a drive letter is not a scheme: an absolute local path is a local file
    local = write(tmp_path / "abs" / "tex.png", b"tex")
    layer = write(tmp_path / "abs.usda", PLACES["texture"].format(ref=P.posix(local)))
    assert A.check_local(layer) == [P.posix(local)]


def test_check_local_refuses_what_it_cannot_read(tmp_path, monkeypatch):
    write(tmp_path / "x.png", b"x")
    bad = write(tmp_path / "bad.usda", '#usda 1.0\ndef "A" {\n')
    with pytest.raises(ValueError, match=re.escape(P.posix(bad)) + ".*cannot open"):
        A.check_local(bad)
    image_as_layer = write(tmp_path / "image.usda", PLACES["sublayer"].format(ref="./x.png"))
    with pytest.raises(ValueError, match=re.escape("'./x.png'") + ".*cannot open"):
        A.check_local(image_as_layer)
    with pytest.raises(ValueError, match="neither a USD layer"):
        A.check_local(str(tmp_path / "x.png"))
    with pytest.raises(FileNotFoundError):
        A.check_local(str(tmp_path / "missing.usda"))
    with pytest.raises(PermissionError):                   # the guard's refusal of a place it may not read
        A.check_local(os.path.join(os.path.dirname(ISAAC_DIR), "samedata", "plan.usda"))
    # metadata that pxr cannot hand to Python is refused, never passed over: the sublayers' offsets are such metadata,
    # which check_local skips only because they hold numbers
    write(tmp_path / "sub.usda", "#usda 1.0\n")
    with_sub = write(tmp_path / "with_sub.usda", PLACES["sublayer"].format(ref="./sub.usda"))
    assert A.check_local(with_sub) == [P.posix(tmp_path / "sub.usda")]
    monkeypatch.setattr(A, "_ARC_KEYS", tuple(key for key in A._ARC_KEYS if key != "subLayerOffsets"))
    with pytest.raises(ValueError, match=re.escape(P.posix(with_sub)) + ".*'subLayerOffsets'.*cannot be checked"):
        A.check_local(with_sub)


def test_mtl_references(tmp_path):
    folder = tmp_path / "set"
    for name in ("concrete diff.png", "normal.png", "spec.png", "sky.png"):
        write(folder / "textures" / name, name.encode())
    mtl = write(folder / "set.mtl", MTL)
    assert A.check_local(mtl) == sorted(P.posix(folder / "textures" / name)
                                        for name in ("concrete diff.png", "normal.png", "spec.png", "sky.png"))
    for i, (line, match) in enumerate((
            ("map_Kd https://example.com/x.png", re.escape("'https://example.com/x.png'") + ".*network"),
            ("map_Kd textures/lost.png", re.escape("'textures/lost.png'") + ".*missing"),
            ("norm -bm 1 s3://bucket/n.png", "network"),
            ("map_Kd -zz 1 textures/normal.png", "unknown texture option '-zz'"),
            ("map_Kd -s 1 1 1", "names no file"),
            ("map_Kd -bm", "takes 1 argument"),
            ("map_Kd -mm 0", "takes 2 arguments"))):
        bad = write(folder / f"bad_{i}.mtl", f"newmtl x\n{line}\n")
        with pytest.raises(ValueError, match=re.escape(f"{P.posix(bad)}:2") + ".*" + match):
            A.check_local(bad)
    latin = write(folder / "latin.mtl", "map_Kd textures/caf\u00e9.png\n".encode("latin-1"))
    with pytest.raises(ValueError, match="UTF-8"):
        A.check_local(latin)


def test_record_needs_every_local_reference(places):
    files = worker(places)
    del files["orm"]
    with pytest.raises(ValueError, match=re.escape(P.posix(places / "people" / "worker" / "textures" / "orm.png"))
                       + ".*not among the files"):
        A.record("people", "worker", files, SOURCE, LICENCE)


def test_record_refuses_bad_arguments(places):
    sky = write(places / "skies" / "field.hdr", b"#?RADIANCE\n")
    elsewhere = write(places / "people" / "x" / "field.hdr", b"#?RADIANCE\n")
    cases = {"unknown kind": dict(kind="sky"), "marked name": dict(name="real_sky"), "path as name": dict(name="a/b"),
             "no files": dict(files={}), "files as a list": dict(files=[sky]), "number as path": dict(files={"a": 3}),
             "empty label": dict(files={"": sky}), "file of another kind": dict(files={"hdr": elsewhere}),
             "missing file": dict(files={"hdr": str(places / "skies" / "lost.hdr")}),
             "http source": dict(source_url="http://example.com/field.hdr"), "no source": dict(source_url=""),
             "ftp source": dict(source_url="ftp://example.com/field.hdr"), "source with a space":
             dict(source_url="https://example.com/a field.hdr"), "number as source": dict(source_url=7),
             "no licence": dict(licence=""), "blank licence": dict(licence="  "), "licence None": dict(licence=None)}
    for case, over in cases.items():
        args = {"kind": "skies", "name": "field", "files": {"hdr": sky}, "source_url": "https://example.com/f.hdr",
                "licence": LICENCE, **over}
        with pytest.raises(ValueError):
            A.record(**args)
    recorded = A.record("skies", "field", {"hdr": sky}, "https://example.com/f.hdr", LICENCE)
    assert recorded["files"]["hdr"]["bytes"] == 11                     # the same arguments, each one right


def test_asset_list_round_trip(places, tmp_path):
    sky = write(places / "skies" / "field_4k.hdr", b"#?RADIANCE\nsky")
    records = [A.record("people", "worker", worker(places), SOURCE, LICENCE),
               A.record("skies", "field", {"hdr": sky}, "https://example.com/field_4k.hdr", LICENCE)]
    path = A.write_asset_list(records)
    assert path == A.asset_list_path() == os.path.join(str(tmp_path / "out"), "m5", "records", "assets.json")
    listed = {"format": "m5-assets/1", "code": P.code_hashes(*A.CODE_FILES),
              "assets": {"skies": {"field": records[1]}, "textures": {}, "people": {"worker": records[0]}}}
    with open(path, "rb") as f:
        assert f.read() == M.record_bytes(listed)                      # LF, kinds in ASSET_KINDS order
    assert A.asset_list() == listed
    with open(path, "rb") as f:
        before = f.read()
    with pytest.raises(FileExistsError, match=re.escape(P.rename_text(P.posix(path)))):
        A.write_asset_list(records)
    with open(path, "rb") as f:
        assert f.read() == before                                     # never overwritten
    os.rename(path, path + ".20261213-0300")
    for bad in ([], [records[0], records[0]], [{**records[1], "kind": "sky"}], [{**records[1], "extra": 1}],
                [{**records[1], "files": {"hdr": {"path": sky, "bytes": 14}}}], "records"):
        with pytest.raises(ValueError):
            A.write_asset_list(bad)
        assert not os.path.exists(path)
    # a record whose keys come in another order is written in the order of RECORD_KEYS and FILE_KEYS
    shuffled = {key: records[1][key] for key in reversed(A.RECORD_KEYS)}
    shuffled["files"] = {"hdr": {key: records[1]["files"]["hdr"][key] for key in reversed(A.FILE_KEYS)}}
    A.write_asset_list([shuffled, records[0]])
    with open(path, "rb") as f:
        assert f.read() == before
    os.rename(path, path + ".20261213-0301")
    with open(path, "xb") as f:
        f.write(M.record_bytes({**listed, "format": "m5-assets/0"}))
    with pytest.raises(ValueError, match="asset list"):
        A.asset_list()


def test_asset_list_refuses_a_record_under_another_name(places, tmp_path):
    sky = write(places / "skies" / "field_4k.hdr", b"#?RADIANCE\nsky")
    record = A.record("skies", "field", {"hdr": sky}, "https://example.com/field_4k.hdr", LICENCE)
    os.makedirs(tmp_path / "out" / "m5" / "records")
    for i, assets in enumerate(({"skies": {"meadow": record}, "textures": {}, "people": {}},
                                {"skies": {}, "textures": {"field": record}, "people": {}},
                                {"skies": {"field": record}, "people": {}})):
        path = A.asset_list_path()
        if os.path.exists(path):
            os.rename(path, f"{path}.{i}")
        with open(path, "xb") as f:
            f.write(M.record_bytes({"format": "m5-assets/1", "code": {}, "assets": assets}))
        with pytest.raises(ValueError):
            A.asset_list()


def test_code_files_are_the_import_closure():
    assert len(A.CODE_FILES) == len(set(A.CODE_FILES))
    assert set(A.CODE_FILES) == import_closure("m5_assets.py") == {"m5_assets.py", "m5_paths.py", "paths.py"}
    assert A.ASSET_KINDS == ("skies", "textures", "people")
    assert A.NETWORK_SCHEMES == ("http", "https", "omniverse", "s3")
    for kind in A.ASSET_KINDS:                             # each kind names an M5 assets folder
        assert M.check_name(kind) == kind and M.m5_folder("assets", kind)
