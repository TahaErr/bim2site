"""The texture bake: the browser's procedural textures as PNG files with their index textures.json (M2 Task 10).

The browser draws every texture of its materials on a canvas from seeded noise (scripts/cmp728/sim3d/web/materials.js,
frozen): nine texture sets, each with a colour map ("map"), a roughness map ("rough") and a normal map ("normal").
main runs that code itself under Node, so the bytes are the browser's own:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/textures.py --out D:/isaac/out/m2/textures

It stops with the rename instruction (paths.rename_text) when <out> exists, before anything else; it makes <out>/bake
with paths.make_folder and runs NODE_COMMAND with that folder as its last argument (run_bake: a fixed argument list, no
shell, the project root as the working folder), and a non-zero exit of node stops the run with node's exit status and
the last line of its stderr. node/three_hook.mjs resolves materials.js's import of 'three' to the vendored three.js,
and node/bake_textures.mjs calls makeMaterials with a canvas stand-in and writes into <out>/bake each map's n x n RGBA
bytes (row 0 the canvas top) as <set>_<map>.rgba and last bake.json, the index of the sets and the materials (the
header of bake_textures.mjs names its fields). Then write_textures converts each map to <out>/<set>_<map>.png
(png_bytes) and writes <out>/textures.json last:

    {"sets": [{"set", "seed", "n", "tile_m", "maps": {map: {"png", "sha256_rgba", "sha256_png", "colour_space"}}}],
     "materials": bake.json's {key: {"set", "metalness", "color"}}, "versions": {"python", "numpy", "cv2", "node",
     "three"}, "code"}

colour_space is the sourceColorSpace of a UsdUVTexture that reads the map as three reads it (COLOUR_SPACES): "sRGB" for
a map whose colorSpace is SRGBColorSpace (the colour maps) and "raw" for NoColorSpace (the roughness and normal maps).
versions takes node and three from bake.json (three is the vendored package.json's version), and code holds the hashes
(paths.code_hashes) of CODE_FILES and of the two Node scripts, NODE_SCRIPTS. Under <out>, node writes bake/ only, and
this module writes the PNG files and textures.json, each created new (paths.write_new); every read passes
paths.check_allowed (read through paths). The module needs numpy and cv2 besides paths, and node on the PATH.
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess

import cv2
import numpy as np

import paths

# textures.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("textures.py", "paths.py")
NODE_SCRIPTS = ("node/three_hook.mjs", "node/bake_textures.mjs")     # NODE_COMMAND's scripts, in scripts/isaac
# the bake's command line, run from the project root; the bake folder is its last argument
NODE_COMMAND = ("node", "--import", "./scripts/isaac/node/three_hook.mjs", "scripts/isaac/node/bake_textures.mjs")
MAPS = ("map", "rough", "normal")              # the maps of a texture set: colour, roughness and normal
COLOUR_SPACES = {"srgb": "sRGB", "": "raw"}    # three's colorSpace of a map: the sourceColorSpace of USD's UsdUVTexture


def run_bake(bake_dir: str) -> None:
    """Run NODE_COMMAND with bake_dir as its last argument, from the project root and without a shell, its output
    captured and its time limited to 600 s; SystemExit naming node's exit status and the last line of its stderr when
    node exits non-zero."""
    done = subprocess.run([*NODE_COMMAND, bake_dir], cwd=paths.PROJECT, capture_output=True, timeout=600)
    if done.returncode:
        lines = [line.strip() for line in done.stderr.decode("utf-8", "replace").splitlines() if line.strip()]
        raise SystemExit(f"the bake failed: node exited with status {done.returncode}: "
                         f"{lines[-1] if lines else 'nothing on stderr'}")


def png_bytes(rgba: bytes, n: int) -> bytes:
    """The PNG of the n x n RGBA bytes rgba (row 0 at the top) as cv2 encodes it: the channels turned from RGBA to
    BGRA, which cv2 writes as RGBA again, 8 bits each, and row 0 the PNG's top row."""
    bgra = cv2.cvtColor(np.frombuffer(rgba, np.uint8).reshape(n, n, 4), cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("cv2.imencode('.png') failed")
    return buf.tobytes()


def write_textures(out: str) -> dict:
    """Convert the bake in out/bake (bake.json and the .rgba files) to the PNG files in out, write out/textures.json
    last and return its content (the module docstring gives it). Every PNG is made before the first is written."""
    bake_dir = os.path.join(out, "bake")
    bake = paths.read_json(os.path.join(bake_dir, "bake.json"))
    sets, pngs = [], {}
    for entry in bake["sets"]:
        name, n = entry["set"], entry["n"]
        maps = {}
        for kind in MAPS:
            rgba = paths.read_bytes(os.path.join(bake_dir, f"{name}_{kind}.rgba"))
            png = pngs[f"{name}_{kind}.png"] = png_bytes(rgba, n)
            maps[kind] = {"png": f"{name}_{kind}.png", "sha256_rgba": paths.sha256(rgba),
                          "sha256_png": paths.sha256(png),
                          "colour_space": COLOUR_SPACES[entry["maps"][kind]["colour_space"]]}
        sets.append({"set": name, "seed": entry["seed"], "n": n, "tile_m": entry["tile_m"], "maps": maps})
    index = {"sets": sets, "materials": bake["materials"],
             "versions": {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__,
                          "node": bake["node"], "three": bake["three"]},
             "code": paths.code_hashes(*CODE_FILES, *NODE_SCRIPTS)}
    for file_name, png in pngs.items():
        paths.write_new(os.path.join(out, file_name), png)
    paths.write_new(os.path.join(out, "textures.json"), paths.json_bytes(index))
    return index


def main(argv: list[str] | None = None) -> None:
    """Bake the textures into the new folder --out as the module docstring says and print "baked <maps> maps of <sets>
    sets"; SystemExit with the rename instruction when --out exists, before node runs."""
    ap = argparse.ArgumentParser(description="Bake the browser's procedural textures (materials.js, run by Node) as "
                                             "PNG files with their index textures.json.")
    ap.add_argument("--out", required=True, help="a new folder, e.g. D:/isaac/out/m2/textures")
    out = ap.parse_args(argv).out
    if os.path.exists(paths.check_writable(out)):
        raise SystemExit(paths.rename_text(out))
    run_bake(paths.make_folder(os.path.join(out, "bake")))
    index = write_textures(out)
    print(f"baked {sum(len(s['maps']) for s in index['sets'])} maps of {len(index['sets'])} sets")


if __name__ == "__main__":
    main()
