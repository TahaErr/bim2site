"""The 2.5-D copy's command line: render the frames of a shared plan in the non-realistic style (plan Task 4, 5.2).

render_frame(plan, frame, rule=None, site=True) renders one frame of a plan (plan.read_plan or plan.build_plan): the
triangles of its draw (scene25d.build of plan["draws"][frame["draw"]], which stops on a draw whose effective states
are not its storey records', and without its site items, scene25d.without_site, when site is False), one ray per
pixel centre from the frame's pose (kernel25d.cast with R = croprule.cam_matrix of the pose's yaw, pitch and roll in
radians, C = (x, y, z) and the label rule rule, one of kernel25d.RULES, or kernel25d.DEFAULT_RULE when rule is None)
and the flat style lit by the draw's sun (style25d.shade). It returns {"rgb": uint8 (1080, 1920, 3) RGB, "sem": uint8
class codes (labels.SKY for sky), "inst": uint16 instance values (id + 1, 0 for the ground and the sky), "depth":
float32 metres along the optical axis (inf for sky)}.

main(argv) renders the plan's frames (or those of --keys) under the label rule of --rule (kernel25d.RULES; default
kernel25d.DEFAULT_RULE, both read at call time) into OUT_ROOT/<plan>/sim25d/<key>/ (plan.OUT_ROOT, read at call time):
rgb.png (BGR, as cv2 writes it), sem.png, inst.png and depth.png in Isaac's encodings (encode.png_bytes; depth.png by
encode.encode_depth, uint16 millimetres) and meta.json last, with the sha256 of the four images and the rule as
"labels" {"rule": its name, "tie_m": kernel25d.TIE_M, "text": RULE_TEXTS[rule]}. With --site without (M5 design 5.12:
every view with and without site content) the scene has no site items, the key folders are
OUT_ROOT/<plan>/sim25d_nosite/<key>/ and meta.json holds "site": false after "draw", its scene counts showing no
clutter triangle; the default, --site with, renders as before, into sim25d with no "site" field:

    PYTHONIOENCODING=utf-8 python -B scripts/samedata/sim25d/render25d.py --plan <name> [--keys k1 k2 ...] [--rule r]
        [--site with|without]

Outputs are never overwritten: before anything is rendered, main stops (SystemExit naming them) when a key is not in
the plan, comes twice or already has a key folder, and when a draw of the keys has effective states that are not its
storey records' (scene25d.effective); each file is created with mode "xb" (plan.write_new). Before anything is read or
written, argparse stops main on a --rule outside kernel25d.RULES (exit status 2), and plan.read_plan refuses a --plan
path that is not a file directly in plan.PLANS_DIR (PermissionError). Text is written as LF bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SAMEDATA = os.path.dirname(_HERE)
for _folder in (_SAMEDATA, _HERE):
    if _folder not in sys.path:
        sys.path.append(_folder)

import plan  # noqa: E402  (it puts scripts/isaac on sys.path)
import kernel25d  # noqa: E402
import scene25d  # noqa: E402
import style25d  # noqa: E402
import camera  # noqa: E402
import croprule  # noqa: E402  (frozen CMP 728 code, on sys.path through Isaac's paths)
import encode  # noqa: E402
import paths  # noqa: E402

SIMULATOR = "sim25d"
NOSITE_FOLDER = SIMULATOR + "_nosite"          # the renders without site content (--site without)
SITE_CHOICES = ("with", "without")             # --site: the draw's site items drawn or left out (design 5.12)
IMAGE_FILES = ("rgb.png", "sem.png", "inst.png", "depth.png")
META_FILE = "meta.json"
CODE_FILES = (os.path.join(_SAMEDATA, "plan.py"), os.path.join(_HERE, "scene25d.py"),
              os.path.join(_HERE, "kernel25d.py"), os.path.join(_HERE, "style25d.py"),
              os.path.join(_HERE, "render25d.py"))
_TRIS: dict = {}                               # the last draw's triangles: {(draw key, draw sha256, site): Tris}
# meta.json's one-sentence text of each label rule of kernel25d.RULES, as kernel25d's docstring describes it
RULE_TEXTS = {
    "window": "The rule as spec 5.2 restates it, in which the face with the smallest tie tier among the hits within "
              "tie_m of the nearest hit takes the label (within one tier the nearer hit, on an exact tie the lower "
              "triangle index); depth stays the nearest hit.",
    "m4": "The M4 tie rule as scripts/isaac/tie_rule.py applies it, in which each face counts at its depth plus its "
          "tie tier in metres over |n . d| (n its unit normal, d the pixel's ray with camera z 1), as Isaac's inset "
          "stage moves faces away from the camera, and the nearest such face takes the label where it lies within "
          "tie_m of the nearest hit, the nearest hit elsewhere; depth stays the nearest hit.",
}


def camera_of(pose: dict) -> tuple[np.ndarray, np.ndarray]:
    """(R, C) of a plan pose: croprule.cam_matrix(radians(yaw_deg), radians(pitch_deg), radians(roll_deg)) and
    (x, y, z)."""
    R = croprule.cam_matrix(math.radians(pose["yaw_deg"]), math.radians(pose["pitch_deg"]),
                            math.radians(pose["roll_deg"]))
    return R, np.array([pose["x"], pose["y"], pose["z"]], np.float64)


def draw_tris(draw: dict, site: bool = True) -> scene25d.Tris:
    """scene25d.build of a plan draw record, without its site items (scene25d.without_site) when site is False, kept
    for the next frame of the same draw and flag. TypeError for a site other than True or False."""
    if not isinstance(site, bool):
        raise TypeError(f"site must be True or False, not {site!r}")
    key = (draw["key"], hashlib.sha256(json.dumps(draw, sort_keys=True).encode("utf-8")).hexdigest(), site)
    if key not in _TRIS:
        _TRIS.clear()
        tris = scene25d.build(scene25d.load_package(), draw)
        _TRIS[key] = tris if site else scene25d.without_site(tris)
    return _TRIS[key]


def render_frame(plan_: dict, frame: dict, rule: str | None = None, site: bool = True) -> dict:
    """The rgb, sem, inst and depth images of one plan frame (module docstring) under the label rule rule, one of
    kernel25d.RULES (None for kernel25d.DEFAULT_RULE, read at call time), without site content when site is False."""
    draw = plan_["draws"][frame["draw"]]
    tris = draw_tris(draw, site)
    R, C = camera_of(frame["pose"])
    out = kernel25d.cast(tris, R, C, rule=kernel25d.DEFAULT_RULE if rule is None else rule)
    sd = draw["scene_draw"]
    rgb = style25d.shade(out, sd["sun_elevation"], sd["sun_azimuth"])
    return {"rgb": rgb, "sem": out["cls"], "inst": out["inst"], "depth": out["depth"]}


def json_bytes(obj) -> bytes:
    """obj as indented JSON with a newline, utf-8, LF only; ValueError for NaN or infinity."""
    return (json.dumps(obj, indent=1, allow_nan=False) + "\n").encode("utf-8")


def write_key(key_dir: str, rendered: dict, meta: dict) -> dict:
    """Write rendered's images into the folder key_dir in Isaac's encodings (rgb.png in BGR, sem.png uint8,
    inst.png uint16, depth.png encode.encode_depth) and then meta.json, meta with "files" {image: sha256}; return
    that dict. Every file is created new (FileExistsError when one exists)."""
    data = {"rgb.png": encode.png_bytes(np.ascontiguousarray(np.asarray(rendered["rgb"], np.uint8)[..., ::-1])),
            "sem.png": encode.png_bytes(np.asarray(rendered["sem"], np.uint8)),
            "inst.png": encode.png_bytes(np.asarray(rendered["inst"], np.uint16)),
            "depth.png": encode.png_bytes(encode.encode_depth(rendered["depth"]))}
    hashes = {name: hashlib.sha256(data[name]).hexdigest() for name in IMAGE_FILES}
    record = json_bytes({**meta, "files": hashes})
    for name in IMAGE_FILES:
        plan.write_new(os.path.join(key_dir, name), data[name])
    plan.write_new(os.path.join(key_dir, META_FILE), record)
    return hashes


def code_hashes() -> dict:
    """{file name: the first 16 hex digits of its sha256} of the 2.5-D copy's modules."""
    out = {}
    for path in CODE_FILES:
        with open(path, "rb") as f:
            out[os.path.basename(path)] = hashlib.sha256(f.read()).hexdigest()[:16]
    return out


def versions() -> dict:
    import cv2
    import numba
    return {"python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
            "cv2": cv2.__version__}


def frame_meta(plan_: dict, frame: dict, seconds: float, rule: str | None = None, site: bool = True) -> dict:
    """meta.json of one rendered frame, without its "files"; rule and site as render_frame takes them. Without site
    content it holds "site": false after "draw", and the scene counts are those of the triangles without site items;
    with it, the record has no "site" field, as before the no-site variant."""
    rule = kernel25d.DEFAULT_RULE if rule is None else rule
    draw = plan_["draws"][frame["draw"]]
    pkg = scene25d.load_package()
    head = {"simulator": SIMULATOR, "plan": plan_["name"], "plan_sha256": plan.sha256(plan.plan_bytes(plan_)),
            "key": frame["key"], "draw": draw["key"]}
    if not site:
        head["site"] = False
    return {**head, "frame": frame,
            "camera": {"pose": frame["pose"], "intrinsics": dict(camera.INTRINSICS), "near": kernel25d.NEAR,
                       "far": kernel25d.FAR,
                       "rays": "croprule.cam_matrix, one ray per pixel centre (i + 0.5, j + 0.5)"},
            "labels": {"rule": rule, "tie_m": kernel25d.TIE_M, "text": RULE_TEXTS[rule]},
            "scene": {"scene_id": pkg.scene_id, "scene_sha256": pkg.sha256,
                      **scene25d.counts(draw_tris(draw, site))},
            "style": style25d.style_record(), "sun": {"elevation": draw["scene_draw"]["sun_elevation"],
                                                      "azimuth": draw["scene_draw"]["sun_azimuth"]},
            "render_s": round(seconds, 3), "code": code_hashes(), "versions": versions()}


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Render a shared plan's frames with the 2.5-D copy.")
    ap.add_argument("--plan", required=True, help="a plan name in work/out/samedata/plans or the path of its .json "
                                                  "there; a path elsewhere is refused")
    ap.add_argument("--keys", nargs="+", help="the frame keys to render (default: every frame of the plan)")
    ap.add_argument("--rule", choices=kernel25d.RULES, default=kernel25d.DEFAULT_RULE,
                    help="the label rule of kernel25d.cast (default: %(default)s)")
    ap.add_argument("--site", choices=SITE_CHOICES, default="with",
                    help="with: the draws' site items, into <plan>/sim25d (the default); without: none of them "
                         "(scene25d.without_site), into <plan>/sim25d_nosite, with \"site\": false in meta.json")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Render the plan's frames (module docstring); 0 when every key is written."""
    args = parse_args(argv)
    p = plan.read_plan(args.plan)
    frames = {f["key"]: f for f in p["frames"]}
    keys = list(args.keys) if args.keys else [f["key"] for f in p["frames"]]
    unknown = [k for k in keys if k not in frames]
    if unknown:
        raise SystemExit(f"plan {p['name']} has no frame {', '.join(unknown)}; nothing written")
    if len(set(keys)) != len(keys):
        raise SystemExit(f"a key comes twice in {keys}; nothing written")
    site = args.site == "with"
    root = os.path.join(plan.OUT_ROOT, p["name"], SIMULATOR if site else NOSITE_FOLDER)
    existing = [k for k in keys if os.path.lexists(os.path.join(root, k))]
    if existing:
        raise SystemExit(f"{root}: the key folders {', '.join(existing)} exist and are never overwritten; nothing "
                         f"written")
    pkg = scene25d.load_package()
    for index in sorted({frames[k]["draw"] for k in keys}):
        try:
            scene25d.effective(pkg, p["draws"][index])
        except ValueError as e:
            raise SystemExit(f"plan {p['name']}: {e}; nothing rendered") from e
    os.makedirs(root, exist_ok=True)
    for key in keys:
        start = time.perf_counter()
        rendered = render_frame(p, frames[key], args.rule, site)
        seconds = time.perf_counter() - start
        key_dir = os.path.join(root, key)
        os.mkdir(key_dir)
        write_key(key_dir, rendered, frame_meta(p, frames[key], seconds, args.rule, site))
        sky = float((rendered["sem"] == 255).mean())
        print(f"{key}: written to {paths.shown(key_dir)} in {seconds:.1f} s (sky {sky:.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
