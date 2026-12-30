"""M2 Task 10: the texture bake (textures, node/three_hook.mjs and node/bake_textures.mjs).

The bake runs the frozen materials.js under Node. Its RGBA buffers are pinned by the first 16 hex digits of their
sha256, which recon/look.md section 6 computed with a verbatim Node copy of the browser's generator.
"""
import os
import pathlib
import platform
import subprocess

import cv2
import numpy as np
import pytest

import paths as P
import textures as T
from conftest import import_closure, needs_node

SHA16 = {  # first 16 hex digits of sha256 of each RGBA buffer, look.md section 6 (map, rough, normal)
    "concrete": ("5662a6949d11a14f", "422eab89437f55ce", "f46e06236446857e"),
    "beam": ("63e6f20ad44c1996", "0c838a096dd2a33e", "a534a76e0887de13"),
    "slab": ("def227263a5fe8b6", "9f2ab8c4d1ab71bf", "994d146b52a92c7a"),
    "film": ("891eb47730744035", "4f39cb02f9f4b7c6", "6da690faed2aaca8"),
    "raw": ("d89a7956d9e2fa08", "ccd8424fcbd84f3e", "098a318bfe9fe894"),
    "timber": ("d51f20ad22882ef4", "d622f1a6fd4e0f22", "d9e084b2866d0cdc"),
    "steel": ("5cd1bf19d6f9fe97", "64ce0edfd463d978", "c844ff76262bf800"),
    "rebar": ("7f13671abe757314", "0f4fcb26fee3c0aa", "da7e4d5436df007a"),
    "soil": ("2c384bec74cfdd4f", "3a6f2c9d9ceb2bb4", "f23efa5768f29661"),
}
MAPS = ("map", "rough", "normal")
# makeMaterials' texture sets (materials.js:114-282 and 326-334) in its order: (set, seed, n, tile in metres)
SETS = (("concrete", 11, 1024, 2.4), ("beam", 23, 1024, 2.4), ("slab", 31, 1024, 4.0), ("film", 41, 1024, 2.5),
        ("raw", 43, 1024, 2.5), ("timber", 51, 512, 1.0), ("steel", 61, 256, 0.5), ("rebar", 71, 256, 0.2),
        ("soil", 81, 1024, 6.0))
# makeMaterials' materials (materials.js:336-351) in its order, each with its texture set
MATERIAL_SETS = {"concrete": "concrete", "beam": "beam", "slab": "slab", "stair": "beam", "plywoodFilm": "film",
                 "plywoodRaw": "raw", "deckFilm": "film", "deckRaw": "raw", "timber": "timber", "steel": "steel",
                 "rebar": "rebar", "kicker": "concrete", "soil": "soil"}
# sha256 of the frozen scripts/cmp728/sim3d/web/materials.js, computed once from that file by the lead. Its first 16
# hex digits equal the codeHashes entry for web/materials.js in gercekci-v2's config.json. paths.check_allowed refuses
# scripts/cmp728, so no test reads the file; test_texture_bytes compares the bake's materials_sha256 with this value.
MATERIALS_SHA256 = "3fc096c6d502373d79fd3adf8c8fa831d9784392e5e46c20c48075cbabc54698"
FROZEN = os.path.join(P.PROJECT, "scripts", "cmp728", "sim3d")
THREE_DIR = os.path.join(FROZEN, "vendor", "node_modules", "three")


def node_version() -> str:
    """`node --version`, as process.version gives it (v24.19.0)."""
    done = subprocess.run(["node", "--version"], capture_output=True, check=True, timeout=60)
    return done.stdout.decode("utf-8").strip()


def bake_names(suffix: str) -> list:
    """The file names <set>_<map><suffix> of the nine sets in SETS order, each with map, rough and normal."""
    return [f"{name}_{kind}{suffix}" for name, *_ in SETS for kind in MAPS]


@needs_node
def test_texture_bytes(tmp_path):
    # the bake into tmp_path gives exactly these prefixes; bake.json lists the nine sets in makeMaterials' order with
    # their seeds, sizes and tiles, and names node's version, the vendored three.js's and the sha256 of materials.js
    bake_dir = P.make_folder(os.path.join(tmp_path, "bake"))
    T.run_bake(bake_dir)
    assert sorted(os.listdir(bake_dir)) == sorted(bake_names(".rgba") + ["bake.json"])
    bake = P.read_json(os.path.join(bake_dir, "bake.json"))
    assert [(s["set"], s["seed"], s["n"], s["tile_m"]) for s in bake["sets"]] == list(SETS)
    got = {}
    for name, _, n, _ in SETS:
        data = [P.read_bytes(os.path.join(bake_dir, f"{name}_{kind}.rgba")) for kind in MAPS]
        assert [len(d) for d in data] == [n * n * 4] * 3
        got[name] = tuple(P.sha256(d)[:16] for d in data)
    assert got == SHA16
    assert bake["materials_sha256"] == MATERIALS_SHA256
    assert bake["three"] == "0.170.0" and bake["node"] == node_version()


@needs_node
def test_png_round_trip_and_index(tmp_path, monkeypatch, capsys):
    # each PNG decodes to its RGBA bytes; the concrete map's mean bytes / 255 are (0.5475, 0.5390, 0.5133) to 5e-4;
    # textures.json marks map "sRGB" and rough and normal "raw"; steel has metalness 0.08 and colour white, rebar
    # 0.12, the rest 0. The PNG files are written in SETS order and textures.json last, and nothing else is written
    # beside the bake folder.
    out = os.path.join(tmp_path, "textures")
    written, write_new = [], P.write_new

    def recording(path, data):
        written.append(os.path.basename(path))
        write_new(path, data)

    monkeypatch.setattr(P, "write_new", recording)
    T.main(["--out", out])
    assert capsys.readouterr().out == "baked 27 maps of 9 sets\n"
    assert written == bake_names(".png") + ["textures.json"]
    assert sorted(os.listdir(out)) == sorted(bake_names(".png") + ["bake", "textures.json"])
    index = P.read_json(os.path.join(out, "textures.json"))
    assert list(index) == ["sets", "materials", "versions", "code"]
    assert [(s["set"], s["seed"], s["n"], s["tile_m"]) for s in index["sets"]] == list(SETS)
    rgba_of = {}
    for entry in index["sets"]:
        name, n = entry["set"], entry["n"]
        assert list(entry["maps"]) == list(MAPS)
        for kind, record in entry["maps"].items():
            assert list(record) == ["png", "sha256_rgba", "sha256_png", "colour_space"]
            assert record["png"] == f"{name}_{kind}.png"
            assert record["colour_space"] == ("sRGB" if kind == "map" else "raw")
            png = P.read_bytes(os.path.join(out, record["png"]))
            rgba = P.read_bytes(os.path.join(out, "bake", f"{name}_{kind}.rgba"))
            assert record["sha256_png"] == P.sha256(png) and record["sha256_rgba"] == P.sha256(rgba)
            image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
            assert image.dtype == np.uint8 and image.shape == (n, n, 4)
            rgba_of[name, kind] = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
            assert rgba_of[name, kind].tobytes() == rgba
    mean = rgba_of["concrete", "map"][..., :3].reshape(-1, 3).mean(axis=0) / 255
    assert mean == pytest.approx([0.5475, 0.5390, 0.5133], abs=5e-4)
    materials = index["materials"]
    assert list(materials) == list(MATERIAL_SETS)
    assert all(list(m) == ["set", "metalness", "color"] for m in materials.values())
    assert {key: m["set"] for key, m in materials.items()} == MATERIAL_SETS
    assert {key: m["metalness"] for key, m in materials.items()} == {**dict.fromkeys(MATERIAL_SETS, 0), "steel": 0.08,
                                                                       "rebar": 0.12}
    # white: steel's colour 0xffffff and every other material's default
    assert {key: m["color"] for key, m in materials.items()} == dict.fromkeys(MATERIAL_SETS, [1, 1, 1])
    bake = P.read_json(os.path.join(out, "bake", "bake.json"))
    assert index["versions"] == {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__,
                                 "node": bake["node"], "three": bake["three"]}
    assert index["code"] == P.code_hashes(*T.CODE_FILES, *T.NODE_SCRIPTS)


@pytest.mark.parametrize("kind", ["folder", "file"])
def test_refuses_existing_out(tmp_path, monkeypatch, kind):
    # an existing out folder (or file) stops with rename_text before node runs, and nothing is written into it
    runs = []
    monkeypatch.setattr(T.subprocess, "run", lambda *args, **kwargs: runs.append(args))
    out = os.path.join(tmp_path, "textures")
    if kind == "folder":
        P.make_folder(out)
    else:
        P.write_new(out, b"kept")
    with pytest.raises(SystemExit) as stop:
        T.main(["--out", out])
    assert str(stop.value) == P.rename_text(out) and runs == []
    if kind == "folder":
        assert os.listdir(out) == []
    else:
        assert P.read_bytes(out) == b"kept"


# Beyond the brief's list: the lead's rulings on the record's code, the node command and its failures, the 'wx' flag
# of the bake and the hook's two mappings.

def test_code_files_cover_the_imports():
    # textures.json hashes textures.py and every scripts/isaac module that it imports, directly or through another
    # module, and the two Node scripts of the bake command, which runs from the project root
    assert len(T.CODE_FILES) == len(set(T.CODE_FILES)) and set(T.CODE_FILES) == import_closure("textures.py") == {
        "textures.py", "paths.py"}
    assert T.NODE_SCRIPTS == ("node/three_hook.mjs", "node/bake_textures.mjs")
    assert T.NODE_COMMAND == ("node", "--import", "./scripts/isaac/node/three_hook.mjs",
                              "scripts/isaac/node/bake_textures.mjs")


def test_bake_command_and_failure(tmp_path, monkeypatch):
    # run_bake runs the fixed argument list with the bake folder last, from the project root and without a shell;
    # a non-zero exit stops the run naming node's exit status and the last line of its stderr
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        stderr = b"Error: boom\n    at main\nbake_textures.mjs stopped: boom\n\n"      # a blank line last
        return subprocess.CompletedProcess(args, 3, b"", stderr)

    monkeypatch.setattr(T.subprocess, "run", fake_run)
    bake_dir = P.make_folder(os.path.join(tmp_path, "bake"))
    with pytest.raises(SystemExit) as stop:
        T.run_bake(bake_dir)
    assert str(stop.value) == "the bake failed: node exited with status 3: bake_textures.mjs stopped: boom"
    assert [args for args, _ in calls] == [[*T.NODE_COMMAND, bake_dir]]
    assert calls[0][1]["cwd"] == P.PROJECT and not calls[0][1].get("shell")


@needs_node
def test_bake_never_overwrites(tmp_path):
    # the bake opens each output with 'wx': an existing first output stays as it was and nothing else is written,
    # and run_bake stops with node's exit status and the last line of its stderr, which names the refusal
    bake_dir = P.make_folder(os.path.join(tmp_path, "bake"))
    first = os.path.join(bake_dir, "concrete_map.rgba")
    P.write_new(first, b"kept")
    with pytest.raises(SystemExit) as stop:
        T.run_bake(bake_dir)
    message = str(stop.value)
    assert message.startswith("the bake failed: node exited with status 1: bake_textures.mjs stopped: ")
    assert "EEXIST" in message
    assert os.listdir(bake_dir) == ["concrete_map.rgba"] and P.read_bytes(first) == b"kept"


@needs_node
def test_hook_maps_three_and_addons():
    # three_hook.mjs resolves 'three' to the vendored build/three.module.js and 'three/addons/<path>' to the vendored
    # examples/jsm/<path>, as the page's import map does
    code = ("console.log(import.meta.resolve('three'));"
            "console.log(import.meta.resolve('three/addons/objects/Sky.js'));")
    done = subprocess.run(["node", "--import", "./scripts/isaac/node/three_hook.mjs", "--input-type=module", "-e",
                           code], cwd=P.PROJECT, capture_output=True, check=True, timeout=60)
    expected = [pathlib.Path(THREE_DIR, "build", "three.module.js").as_uri(),
                pathlib.Path(THREE_DIR, "examples", "jsm", "objects", "Sky.js").as_uri()]
    assert done.stdout.decode("utf-8").split() == expected
