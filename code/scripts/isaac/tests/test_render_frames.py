"""render_frames without Isaac Sim (ruling R24), as M2 Tasks 9 and 14 changed it.

The logic that needs no Isaac runs on synthetic inputs: the argument and input checks (frames.json, the dataset's
config.json, the stage of each draw and its base), the key states of each pass, the summary and stop texts, the
meta.json and flat.json records, the file bytes, the repeat-equal comparison and the stale-frame guard. The session
flow runs with stand-ins for Kit (the app, isaacsim's open_stage and isaac_app's render calls, the rgb product's
among them), on usd-core stages of the draws and the camera.
"""
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import subprocess
import sys
import types
import zipfile

import numpy as np
import pytest

import camera as C
import compare as K
import encode as E
import isaac_app as A
import paths as P
import render_frames as RF
from conftest import ISAAC_DIR, import_closure, keep_temp_settings, raise_

DATASET = "gercekci-v2"
# the synthetic frame list: two scene draws of two frames each, in the order of frames.json
DRAWS = {"c000_d00": ("c000_f0000", "c000_f0001"), "c052_d09": ("c052_f0045", "c052_f0048")}
FIRST, SECOND = DRAWS
OTHER_SCENE = "0123456789abcdef"
H, W = 4, 6
REGION = np.s_[1:3, 2:4]                          # the element's pixels: rows 1-2 by columns 2-3
# HDR sizes for the outlier share (M2 Task 14, fix round 2): a tenth of the camera's image in each direction, 108 x 192
# = 20736 pixels, of which HDR_OUTLIER_SHARE allows 2 outside the tolerance, and the camera's 1080 x 1920 = 2073600
# pixels, of which it allows 207 (of the 24 pixels of a 4 x 6 capture it allows none)
TENTH, FULL = (108, 192), (1080, 1920)
ELEMENT = "/World/Building/Storey_1/E0000"
CODE = {"render_frames.py": "1" * 16, "paths.py": "2" * 16}
STAGE_CODE = ("labels.py", "look.py", "paths.py")       # the modules whose hashes the synthetic draw manifests record
BASE_CODE = ("scene_usd.py", "look.py", "paths.py")     # and the synthetic base manifest
SITE_CODE = ("labels.py", "look.py", "paths.py")        # and the synthetic site.json
PBR_CODE = ("look.py", "paths.py")                      # and the synthetic pbr.json
# M3 Task 18: the site content of the synthetic stages. The slab mesh of the dirt record of site.json, and the scopes
# of its groups and kinds: a browser kind with items, an added kind with items (cone); the browser's bucket has none
SLAB_MESH = "/World/Building/Storey_1/E0002"
SITE_SCOPES = ("/World/Site/Browser", "/World/Site/Browser/debris", "/World/Site/Added", "/World/Site/Added/cone")
LOOKS = {"path": "/World/Looks", "set": "look", "values": ["browser", "realistic"]}
CARRYOVER = {"look": "browser", "added": [], "dirt": False}            # site_usd.VARIANT_SETTINGS["carryover"]
# write_usda's site authoring of a draw stage, as the carryover's site layer composes it: the browser look selected,
# the added kind's scope invisible, no scope left out, the slab mesh bound to the clean slab material
STAGE_SITE = {"look": "browser", "hidden": ("/World/Site/Added/cone",), "absent": (), "bound": "/World/Looks/slab"}
# M3 Task 18 (minor 245): the rule of the two compared HDR captures that meta.json's hdr_repeat records
HDR_RULE = {"rtol": 0.01, "atol": 0.002, "allowed_share": 0.0001}


def repeated(pixels, max_abs, outside, total=24):
    """hdr_repeat's record of two compared HDR captures of total pixels (H x W by default): the pixels that differ,
    the largest difference, the pixels outside the tolerance, their share of total (M3 Task 18) and HDR_RULE."""
    return dict(pixels=pixels, max_abs=max_abs, outside=outside, share_outside=outside / total, **HDR_RULE)
# a draw manifest's recorded calibration (M2 Task 13), which meta.json copies
CALIBRATION = {"sun": 0.99874, "dome": 1.05095, "dome_type": "DomeLight", "dome_rotate_xyz": [90.0, 0.0, 0.0],
               "dome_flip": False, "ground": "invisibleToSecondaryRays"}
ISAAC = {"version": "6.2.0.0", "build": "6.2.0-rc.14+test"}
VERSIONS = {"python": "3.11.0", "numpy": "2.0.0", "usd": "0.25.11", "isaacsim": "6.2.0.0", "isaac_build": "x"}
AFTER_RESET = {"/rtx/rendermode": "RealTimePathTracing", "/rtx/post/aa/op": 0, "/rtx/post/dlss/execMode": 0}
ROLES = ("rgba", "sem", "inst", "depth")         # attach_annotators' annotators
MAKE_CAMERA, SET_CAMERA_POSE = A.make_camera, A.set_camera_pose      # isaac_app's own, before any stand-in
REQUIRE_RENDER_SETTINGS = A.require_render_settings


@pytest.fixture(autouse=True)
def keep_argv(monkeypatch):
    """main cuts sys.argv to the script name; the teardown puts pytest's sys.argv back."""
    monkeypatch.setattr(sys, "argv", list(sys.argv))


def pose(x):
    """A pose of frames.json at x, with the extra key "h" null, as frames.json may hold it."""
    return {"x": x, "y": 0.5, "z": 1.5, "h": None, "yaw_deg": 30.0, "pitch_deg": 2.0, "roll_deg": -1.0}


def scene_draw(draw):
    """A draw's scene_draw (a few of frames.json's fields), with a geometry seed and a sun of its own."""
    return {"seeds": {"geometry": 1000 * int(draw[1:4]) + int(draw[-2:]), "plywood": 1, "clutter": 2},
            "sun_elevation": 30.0 + int(draw[-2:]), "sun_azimuth": 100.0 + int(draw[1:4]),
            "requested": ["concrete", "concrete"]}


def sun_of(draw):
    """The sun of the draw's scene_draw, as meta.json copies it from the draw manifest."""
    return {name: scene_draw(draw)[name] for name in ("sun_elevation", "sun_azimuth")}


def exposure(n):
    """The exposure of frames.json's n-th record (from 1)."""
    return 0.5 + 0.125 * n


def frames_doc(draws=DRAWS, dataset=DATASET, scene=P.SCENE_ID, config_sha256="0" * 64):
    """M2's frames.json content: a record per key of draws, in order, at the poses pose(1.0), pose(2.0) and so on,
    with the exposures exposure(1), exposure(2) and so on."""
    records = []
    for draw, keys in draws.items():
        for key in keys:
            n = len(records) + 1
            records.append({"dataset": dataset, "key": key, "draw": draw, "mode": "target", "pose": pose(float(n)),
                            "exposure": exposure(n), "scene_draw": scene_draw(draw)})
    return {"dataset": dataset, "scene": scene, "config_sha256": config_sha256, "frames": records,
            "draws": list(draws)}


def rgb_choice():
    """The rgb product that the inset pass renders, as isaac_app.RGB_PRODUCT names it: {"option", "rt_subframes",
    "settings" (the option of isaac_app.RGB_OPTIONS)}."""
    name = A.RGB_PRODUCT["option"]
    return {"option": name, "rt_subframes": A.RGB_PRODUCT["rt_subframes"], "settings": A.RGB_OPTIONS[name]}


def as_json(value):
    """value as a JSON record holds it (tuples become lists)."""
    return json.loads(json.dumps(value))


def keys_of(records):
    return [r["key"] for r in records]


def capture(depth_m, sem_map=None, inst_map=None):
    """A 4 x 6 capture as isaac_app.capture returns it: the element ("column", semantic id 2; instance id 7, ELEMENT)
    at REGION with the depth depth_m, on background (ids 0, depth inf); rgba (200, 100, 50, 255). sem_map and inst_map
    replace the idToLabels maps."""
    region = np.zeros((H, W), bool)
    region[REGION] = True
    rgba = np.empty((H, W, 4), np.uint8)
    rgba[...] = (200, 100, 50, 255)
    return {"rgba": rgba,
            "sem": (np.where(region, 2, 0).astype(np.uint32),
                    {"0": {"class": "BACKGROUND"}, "2": {"class": "column"}} if sem_map is None else sem_map),
            "inst": (np.where(region, 7, 0).astype(np.uint32),
                     {"0": "BACKGROUND", "7": ELEMENT} if inst_map is None else inst_map),
            "depth": np.where(region, depth_m, np.inf).astype(np.float32)}


def hdr(value, size=(H, W)):
    """An HdrColor capture of the rgb product, 4 x 6 unless size gives its (rows, columns): float16 (value, value / 2,
    value / 4, 1) on every pixel."""
    image = np.empty((*size, 4), np.float16)
    image[...] = (value, value / 2, value / 4, 1.0)
    return image


def nudged(value, changes=(), size=(H, W)):
    """hdr(value, size) with each (row, column, channel, delta) of changes added to that value (as float16)."""
    image = hdr(value, size)
    for row, col, channel, delta in changes:
        image[row, col, channel] = np.float16(float(image[row, col, channel]) + delta)
    return image


def write_usda(path, scene_id, note="", light=False, site=None):
    """A scene file at path (crate for .usdc): an Xform /World with cmp:sceneId scene_id, note as the layer's
    documentation (so that two files can differ) and, when light is true, a DistantLight /World/Lights/Sun, as the
    inset stages carry their sun; with site (STAGE_SITE's form, M3 Task 18), what a draw stage composes from its base
    and site layers: the Scope /World/Looks with the variant set "look" (browser and realistic, each defining the
    Materials slab and slab_dirt_0) selecting site["look"], the Xform scopes SITE_SCOPES but those of site["absent"],
    those of site["hidden"] invisible, and the Mesh SLAB_MESH with MaterialBindingAPI bound to site["bound"]. Returns
    path as a string."""
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    world.GetPrim().CreateAttribute("cmp:sceneId", Sdf.ValueTypeNames.String).Set(scene_id)
    if light:
        UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    if site is not None:
        looks = UsdGeom.Scope.Define(stage, LOOKS["path"]).GetPrim()
        variants = looks.GetVariantSets().AddVariantSet(LOOKS["set"])
        for value in LOOKS["values"]:
            variants.AddVariant(value)
            variants.SetVariantSelection(value)
            with variants.GetVariantEditContext():
                for name in ("slab", "slab_dirt_0"):
                    UsdShade.Material.Define(stage, f"{LOOKS['path']}/{name}")
        variants.SetVariantSelection(site["look"])
        for scope in SITE_SCOPES:
            if scope not in site["absent"]:
                xform = UsdGeom.Xform.Define(stage, scope)
                if scope in site["hidden"]:
                    xform.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        mesh = UsdGeom.Mesh.Define(stage, SLAB_MESH).GetPrim()
        UsdShade.MaterialBindingAPI.Apply(mesh).GetDirectBindingRel().SetTargets([Sdf.Path(site["bound"])])
    stage.GetRootLayer().documentation = note
    stage.GetRootLayer().Save()
    return str(path)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_json(path, obj):
    """obj as JSON in the file path, its folder made when missing; returns path as a string."""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return str(path)


def edit_json(path, change):
    """Read the JSON file at path, apply change(content) and write the content back."""
    with open(path, encoding="utf-8") as f:
        content = json.load(f)
    change(content)
    write_json(path, content)


def posix(path):
    return str(path).replace("\\", "/")


def site_doc(draw, settings=CARRYOVER):
    """A synthetic site.json of draw (site_usd.py's fields that render_frames reads, M3 Task 18), its layer and
    pbr.json left to write_inputs: settings, the groups (the browser group on, with debris, which has items, and bucket,
    which has none; the added group, on when settings add a kind, with cone, on when settings add it), the dirt record
    of SLAB_MESH, the looks and today's code hashes of SITE_CODE. The settings are copied, so that a test may change
    them in the result."""
    settings = {"look": settings["look"], "added": list(settings["added"]), "dirt": settings["dirt"]}
    added = settings["added"]
    return {"dataset": DATASET, "draw": draw, "variant": "carryover", "settings": settings,
            "groups": {"browser": {"path": SITE_SCOPES[0], "label": "browser items", "on": True, "kinds": {
                           "debris": {"path": SITE_SCOPES[1], "label": "debris", "count": 1, "on": True},
                           "bucket": {"path": None, "label": "bucket", "count": 0, "on": True}}},
                       "added": {"path": SITE_SCOPES[2], "label": "added items", "on": bool(added), "kinds": {
                           "cone": {"path": SITE_SCOPES[3], "label": "cone", "count": 1, "on": "cone" in added}}}},
            "dirt": {"label": "floor dirt", "meshes": {SLAB_MESH: {"off": "/World/Looks/slab",
                                                                   "on": "/World/Looks/slab_dirt_0"}},
                     "default": settings["dirt"], "slabs": {"2": 0}},
            "looks": LOOKS, "code": P.code_hashes(*SITE_CODE)}


def write_inputs(tmp_path, monkeypatch, draws=DRAWS, config=None):
    """Synthetic inputs, with paths.OUT_DIR, paths.ISX_OUT and paths.DATASETS_DIR at tmp_path / "isaac", "isx" and
    "datasets": the dataset's config.json (scene SCENE_ID, or config); frames.json (frames_doc(draws)) with the
    sha256 of that config.json; a textures.json in ISX_OUT/m2/textures and a pbr.json in ISX_OUT/m3/pbr with today's
    code hashes of PBR_CODE (M3 Task 18); the base scene: scene.usdc and scene_flat.usdc (write_usda) and a
    manifest.json that names them with the native separators, as M1's does, with today's code hashes of BASE_CODE,
    textures.json, pbr.json and CALIBRATION (M2 Task 13); per draw a site folder with site.usdc (write_usda) and
    site.json (site_doc, with its layer and pbr.json, each with its sha256); and per draw and flavour a stage folder
    with stage.usdc (write_usda with STAGE_SITE; the inset stage with its sun light), in the inset flavour a dome.hdr,
    and a manifest.json with forward slashes, as draw_usd.py writes it: its dataset, draw and flavour, the look
    (browser), the base entry, the site entry (site.json and site.usdc with their sha256), the stage file, their
    sha256 values, the draw's scene_draw, an empty path_value, textures.json, the dome texture (None in the flat
    flavour), CALIBRATION and today's code hashes of STAGE_CODE. Returns {"frames": frames.json, "config":
    config.json, "textures": textures.json, "pbr": pbr.json, "base": the base manifest, "site": {draw: site.json},
    "site_usd": {draw: site.usdc}, "stage": {(draw, flavour): stage file}, "dome": {draw: dome.hdr}, "manifest":
    {(draw, flavour): draw manifest}}."""
    out, isx, datasets = tmp_path / "isaac", tmp_path / "isx", tmp_path / "datasets"
    monkeypatch.setattr(P, "OUT_DIR", str(out))
    monkeypatch.setattr(P, "ISX_OUT", str(isx))
    monkeypatch.setattr(P, "DATASETS_DIR", str(datasets))
    config_path = write_json(datasets / DATASET / "config.json", {"scene": P.SCENE_ID} if config is None else config)
    made = {"config": config_path, "stage": {}, "dome": {}, "manifest": {}, "site": {}, "site_usd": {},
            "frames": write_json(out / "m3" / DATASET / "frames.json",
                                 frames_doc(draws, config_sha256=sha(config_path))),
            "textures": write_json(isx / "m2" / "textures" / "textures.json", {"sets": []}),
            "pbr": write_json(isx / "m3" / "pbr" / "pbr.json", {"sets": [], "code": P.code_hashes(*PBR_CODE)})}
    textures = {"path": posix(made["textures"]), "sha256": sha(made["textures"])}
    pbr = {"path": posix(made["pbr"]), "sha256": sha(made["pbr"])}
    scene = out / "scenes" / P.SCENE_ID
    scene.mkdir(parents=True)
    usd = write_usda(scene / "scene.usdc", P.SCENE_ID, "inset")
    flat = write_usda(scene / "scene_flat.usdc", P.SCENE_ID, "flat")
    made["base"] = write_json(scene / "manifest.json", {
        "scene_id": P.SCENE_ID, "usd": usd, "usd_sha256": sha(usd), "usd_flat": flat, "usd_flat_sha256": sha(flat),
        "path_value": {ELEMENT: 1, "/World/Ground": 0}, "code": P.code_hashes(*BASE_CODE), "textures": textures,
        "pbr": pbr, "calibration": CALIBRATION})
    for draw in draws:
        folder = isx / "m3" / "carryover" / "stages" / DATASET / draw / "site"
        folder.mkdir(parents=True)
        layer = made["site_usd"][draw] = write_usda(folder / "site.usdc", P.SCENE_ID, f"{draw} site")
        made["site"][draw] = write_json(folder / "site.json", dict(
            site_doc(draw), usd=posix(layer), usd_sha256=sha(layer), pbr=pbr, textures=textures))
        site = {"manifest": posix(made["site"][draw]), "manifest_sha256": sha(made["site"][draw]),
                "usd": posix(layer), "usd_sha256": sha(layer)}
        for flavour, base_usd in (("inset", usd), ("flat", flat)):
            folder = isx / "m3" / "carryover" / "stages" / DATASET / draw / flavour
            folder.mkdir(parents=True)
            stage = made["stage"][draw, flavour] = write_usda(folder / "stage.usdc", P.SCENE_ID, f"{draw} {flavour}",
                                                              light=flavour == "inset", site=STAGE_SITE)
            dome = None
            if flavour == "inset":
                made["dome"][draw] = str(folder / "dome.hdr")
                (folder / "dome.hdr").write_bytes(f"the dome of {draw}".encode())
                dome = {"path": posix(made["dome"][draw]), "sha256": sha(made["dome"][draw])}
            made["manifest"][draw, flavour] = write_json(folder / "manifest.json", {
                "dataset": DATASET, "draw": draw, "flavour": flavour, "look": "browser",
                "base": {"manifest": posix(made["base"]), "manifest_sha256": sha(made["base"]), "usd": posix(base_usd),
                         "usd_sha256": sha(base_usd)},
                "site": site, "usd": posix(stage), "usd_sha256": sha(stage), "scene_draw": scene_draw(draw),
                "path_value": {}, "textures": textures, "dome": dome, "calibration": CALIBRATION,
                "code": P.code_hashes(*STAGE_CODE)})
    return made


STAGE_MODULES = ("isaacsim", "isaacsim.core", "isaacsim.core.experimental", "isaacsim.core.experimental.utils",
                 "isaacsim.core.experimental.utils.stage")


def stand_in_open_stage(monkeypatch, open_stage):
    """Install isaacsim.core.experimental.utils.stage, with its parent packages, in sys.modules; its open_stage is
    the given function."""
    modules = [types.ModuleType(name) for name in STAGE_MODULES]
    for parent, child in zip(modules, modules[1:]):
        setattr(parent, child.__name__.rsplit(".", 1)[1], child)
    modules[-1].open_stage = open_stage
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)


def camera_x(stage):
    """The x of the world position of the camera /World/Cam on stage."""
    from pxr import Usd, UsdGeom
    world = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Cam")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return float(world[3][0])


def seen(stage, n):
    """What the camera sees: a capture whose depth is the camera's x."""
    return capture(camera_x(stage))


def seen_hdr(stage, n):
    """What the rgb product sees: the HDR of the camera's x."""
    return hdr(camera_x(stage))


def lagging(latency):
    """The captures of a label product that lags as M2 Task 14's diagnosis found: on every stage after the first one
    that it captures, its first `latency` captures after a camera move still show the view before the move (the
    capture of the camera's x before it), and later ones the new view; on the first stage it never lags. The rgb
    product (seen_hdr) shows the new pose at once."""
    state = {"stages": [], "x": None, "shown": None, "behind": 0}

    def captures(stage, n):
        if not state["stages"] or state["stages"][-1] is not stage:
            state["stages"].append(stage)
        x = camera_x(stage)
        if x != state["x"]:                                # the camera moved since the last capture
            state["x"], state["behind"] = x, latency if len(state["stages"]) > 1 else 0
        if state["behind"]:
            state["behind"] -= 1
        else:
            state["shown"] = x
        return capture(state["shown"])

    return captures


class Product:
    """A render product stand-in: its path /Render/<name>_<n>, and destroy() logged."""

    def __init__(self, log, n, name="RP"):
        self.log, self.path = log, f"/Render/{name}_{n}"

    def __str__(self):
        return self.path

    def destroy(self):
        self.log.append(("destroy", self.path))


class Annotator:
    """An annotator stand-in whose detach is logged."""

    def __init__(self, log, role):
        self.log, self.role = log, role

    def detach(self, render_products=None):
        self.log.append(("detach", self.role, [rp.path for rp in render_products]))


class Kit:
    """Stand-ins for Kit in render_frames' session, logged in order into log. isaac_app.start records sys.argv in argv
    and gives an app whose update, reset_render_settings and close(exit_code) are logged; isaacsim's open_stage opens
    the file with usd-core (or fails when open_ok is false), and stages keeps every stage opened; isaac_app's
    effective_render_settings reads AFTER_RESET with the aa op `op`; attach_annotators gives a new Product
    (/Render/RP_<n> at its n-th call) and the four Annotators; require_render_settings gives {"call": n} at its n-th
    call, or raises isaac_app.Refusal at the call `refuse`; capture gives captures(stage, n) at the n-th capture of
    either kind; make_camera and set_camera_pose are isaac_app's own, logged. The rgb product (M2 Task 14):
    attach_rgb_product gives a new Product (/Render/RgbHdr_<n> at its n-th call), an Annotator of the role "hdr" and
    the two products' paths, and options keeps the option of each call; set_fixed_exposure is logged with the camera's
    path; require_rgb_settings gives {"path", "rgb_call": n} at its n-th call, or raises isaac_app.Refusal at the call
    `refuse_rgb`; capture_products gives captures(stage, n) with "hdr": hdrs(stage, n) at the n-th capture of either
    kind, logged with its subframes and reset. RF.isaac_release gives ISAAC. TMP, TEMP and tempfile.tempdir, which
    isaac_app.run_session sets, are restored at the teardown (keep_temp_settings)."""

    def __init__(self, monkeypatch, captures=seen, op=0, open_ok=True, refuse=None, hdrs=seen_hdr, refuse_rgb=None):
        self.log, self.stages, self.stage, self.argv = [], [], None, None
        self.captures, self.calls, self.products, self.refuse = 0, 0, 0, refuse
        self.rgb_products, self.rgb_calls, self.refuse_rgb, self.options = 0, 0, refuse_rgb, []
        keep_temp_settings(monkeypatch)
        kit = self

        class App:
            def update(self):
                kit.log.append("update")

            def reset_render_settings(self):
                kit.log.append("reset_render_settings")

            def close(self, exit_code=0):
                kit.log.append(("close", exit_code))

        def start(config=None):
            kit.argv = list(sys.argv)
            kit.log.append("start")
            return App()

        def open_stage(path):
            from pxr import Usd
            kit.log.append(("open_stage", path))
            kit.stage = Usd.Stage.Open(path) if open_ok else None
            kit.stages.append(kit.stage)
            return open_ok, kit.stage

        def capture_n(annotators, rt_subframes=1):
            kit.captures += 1
            kit.log.append("capture")
            return captures(kit.stage, kit.captures)

        def attach(camera_path, resolution=(1920, 1080)):
            kit.products += 1
            kit.log.append(("attach", camera_path, resolution))
            return Product(kit.log, kit.products), {role: Annotator(kit.log, role) for role in ROLES}

        def capture_products(label_annotators, rgb_annotator, rt_subframes, dlss_reset):
            kit.captures += 1
            kit.log.append(("capture_products", rt_subframes, dlss_reset))
            return dict(captures(kit.stage, kit.captures), hdr=hdrs(kit.stage, kit.captures))

        def attach_rgb(camera_path, option, label_product):
            kit.rgb_products += 1
            kit.options.append(option)
            kit.log.append(("attach_rgb", camera_path, label_product.path))
            product = Product(kit.log, kit.rgb_products, "RgbHdr")
            return product, Annotator(kit.log, "hdr"), {"label": label_product.path, "rgb": product.path}

        stand_in_open_stage(monkeypatch, open_stage)
        monkeypatch.setattr(RF, "isaac_release", lambda: dict(ISAAC))
        monkeypatch.setattr(A, "start", start)
        monkeypatch.setattr(A, "effective_render_settings", lambda: kit.log.append("effective_render_settings")
                            or dict(AFTER_RESET, **{"/rtx/post/aa/op": op}))
        monkeypatch.setattr(A, "make_camera", lambda stage, path="/World/Cam": kit.log.append(("make_camera", path))
                            or MAKE_CAMERA(stage, path))
        monkeypatch.setattr(A, "set_camera_pose", lambda prim, p: kit.log.append(("pose", p["x"]))
                            or SET_CAMERA_POSE(prim, p))
        monkeypatch.setattr(A, "attach_annotators", attach)
        monkeypatch.setattr(A, "require_render_settings", self.require)
        monkeypatch.setattr(A, "capture", capture_n)
        monkeypatch.setattr(A, "attach_rgb_product", attach_rgb)
        monkeypatch.setattr(A, "set_fixed_exposure", lambda prim: kit.log.append(("exposure", str(prim.GetPath()))))
        monkeypatch.setattr(A, "require_rgb_settings", self.require_rgb)
        monkeypatch.setattr(A, "capture_products", capture_products)

    def require(self, render_product):
        self.calls += 1
        self.log.append("settings")
        if self.calls == self.refuse:
            raise A.Refusal(f"render product {render_product}: omni:rtx:post:aa:op reads 'dlss'")
        return {"call": self.calls}

    def require_rgb(self, render_product, option):
        assert option is self.options[-1]                  # the settings of the option the product was made with
        self.rgb_calls += 1
        self.log.append("rgb settings")
        if self.rgb_calls == self.refuse_rgb:
            raise A.Refusal(f"rgb product {render_product}: omni:rtx:rendermode reads 'RealTimePathTracing'")
        return {"path": render_product.path, "rgb_call": self.rgb_calls}


def released(n, name="RP", roles=ROLES):
    """The log of the release of the render product /Render/<name>_<n>: its annotators (roles) detached, then the
    product destroyed."""
    return [("detach", role, [f"/Render/{name}_{n}"]) for role in roles] + [("destroy", f"/Render/{name}_{n}")]


def one_open(path, warm_x):
    """The log of open_draw's sequence for the stage file path, the camera posed at warm_x."""
    return ([("open_stage", os.path.abspath(path)), "update", "reset_render_settings", "effective_render_settings",
             ("make_camera", "/World/Cam"), ("pose", warm_x), ("attach", "/World/Cam", (1920, 1080))]
            + ["capture"] * RF.WARM_UP_CAPTURES)


def both_captured():
    """The log of one capture of both products: isaac_app.RGB_PRODUCT's subframes, and its option's reset."""
    return ("capture_products", rgb_choice()["rt_subframes"], rgb_choice()["settings"]["dlss_reset"])


def one_rgb(n):
    """The log of the inset pass's rgb product after the n-th open: the product made beside /Render/RP_<n>, the
    camera's fixed exposure and the warm-up captures of both products."""
    return ([("attach_rgb", "/World/Cam", f"/Render/RP_{n}"), ("exposure", "/World/Cam")]
            + [both_captured()] * RF.WARM_UP_CAPTURES)


def session_log(opens, usd="inset"):
    """The log of a complete run of the pass usd that opens, in order, each (stage file, camera x values of its
    records, warm-up x) of opens, the render products of an open released before the next open: in the inset pass
    the rgb product first, then the label product. In the inset pass each pose is followed by SETTLE_CAPTURES settle
    captures of both products, without a read-back (M2 Task 14, fix round 1); the flat pass has none. Each record's two
    compared captures come right after the read-back of the label product's settings, and in the inset pass of the
    rgb product's too."""
    log = ["start"]
    frame = ["settings", "rgb settings", both_captured()] if usd == "inset" else ["settings", "capture"]
    settle = [both_captured()] * RF.SETTLE_CAPTURES if usd == "inset" else []
    for n, (path, xs, warm_x) in enumerate(opens, start=1):
        if n > 1:
            log += (released(n - 1, "RgbHdr", ("hdr",)) if usd == "inset" else []) + released(n - 1)
        log += one_open(path, warm_x) + (one_rgb(n) if usd == "inset" else [])
        for x in xs:
            log += [("pose", x)] + settle + frame * 2
    return log + ["update"] * 5 + [("close", 0)]


def spec_paths(layer):
    """The prim paths that layer holds specs for, sorted."""
    from pxr import Sdf
    found = []
    layer.Traverse(Sdf.Path.absoluteRootPath, lambda path: found.append(str(path)) if path.IsPrimPath() else None)
    return sorted(found)


# the constants and texts

def test_the_code_files_cover_the_imports():
    # every record's code hashes render_frames.py and every scripts/isaac module that it imports, directly or through
    # another module, imports inside functions included, paths.py among them
    closure = import_closure("render_frames.py")
    assert len(RF.CODE_FILES) == len(set(RF.CODE_FILES)) and set(RF.CODE_FILES) == closure == {
        "render_frames.py", "isaac_app.py", "frame_ref.py", "camera.py", "paths.py"}


def test_the_files_of_each_pass_and_the_places():
    # M2 Task 14: the inset pass writes hdr.npy beside raw.npz
    assert RF.PASSES == {"inset": ("raw.npz", "hdr.npy", "labels.json", "meta.json"),
                         "flat": ("depth_flat.npy", "flat.json")}
    assert RF.FILES == ("raw.npz", "hdr.npy", "labels.json", "meta.json", "depth_flat.npy", "flat.json")  # json last
    assert RF.SUN_FIELDS == E.SUN_FIELDS == ("sun_elevation", "sun_azimuth")       # the sun that meta.json copies
    assert RF.raw_folder(DATASET, "carryover") == "D:/isaac/out/m3/carryover/raw/gercekci-v2"
    assert RF.stage_folder(DATASET, SECOND, "flat", "carryover") == (
        "D:/isaac/out/m3/carryover/stages/gercekci-v2/c052_d09/flat")
    assert RF.frames_path(DATASET) == os.path.join(P.OUT_DIR, "m3", DATASET, "frames.json")
    assert RF.ISAAC_VERSION == "6.2.0.0" and (RF.STAGE_NAME, RF.MANIFEST_NAME) == ("stage.usdc", "manifest.json")


def test_the_summary_line():
    assert RF.summary(2, 0) == "rendered 2 frames (2 repeat-equal)"
    assert RF.summary(48, 2) == "rendered 48 frames (48 repeat-equal), 2 skipped"
    assert RF.summary(0, 2) == "rendered 0 frames (0 repeat-equal), 2 skipped"


def test_the_stop_texts():
    assert A.stop_line("c000_f0001", RF.STALE) == "STOP c000_f0001: the frame equals the previous one"
    assert A.stop_line(None, "open_stage could not open x") == "STOP: open_stage could not open x"
    assert P.rename_text(RF.raw_folder("gercekci-v2", "carryover")) == (
        "rename D:/isaac/out/m3/carryover/raw/gercekci-v2 to "
        "D:/isaac/out/m3/carryover/raw/gercekci-v2.<YYYYmmdd-HHMM> first")
    stop = A.Refusal("why", "c000_f0002")                              # render_frames' Stop until M2
    assert isinstance(stop, RuntimeError) and not isinstance(stop, SystemExit)
    assert (stop.key, stop.reason) == ("c000_f0002", "why") and A.Refusal("why").key is None


def test_frame_stats():
    assert RF.frame_stats([1.0, 2.0, 4.0]) == {"min": 1.0, "mean": 2.33, "max": 4.0}
    assert RF.frame_stats([0.5]) == {"min": 0.5, "mean": 0.5, "max": 0.5}


def test_render_frames_uses_isaac_app_and_paths_helpers_without_copies():
    for name in ("say", "seconds", "read_json", "read_bytes", "write_new", "shown", "folder_name", "_say", "_seconds",
                 "_read_json", "_read_bytes", "_write_new", "_shown", "Stop", "stop_line", "Refusal", "run_session",
                 "rename_text", "json_bytes", "make_folder", "npy_bytes", "npz_bytes", "confirm_base_dataset"):
        assert not hasattr(RF, name), name


def test_importing_render_frames_loads_no_isaac_and_no_label_module():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import render_frames; print(sorted(name for name in "
            "('carb', 'draw_usd', 'encode', 'inset', 'isaacsim', 'labels', 'look', 'meshes', 'omni', 'parts', 'pxr', "
            "'scene_usd', 'states') if name in sys.modules))")
    r = subprocess.run([sys.executable, "-B", "-c", code, ISAAC_DIR], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == "[]\n", r.stderr


# the arguments and the inputs

def test_the_arguments():
    args = RF.parse_args([])
    assert (args.dataset, args.usd, args.draws, args.keys, args.limit) == ("gercekci-v2", "inset", None, None, None)
    args = RF.parse_args(["--dataset", "other-v1", "--usd", "flat", "--draws", "c000_d00,c052_d09", "--keys",
                          "c000_f0003,c000_f0005", "--limit", "2"])
    assert (args.dataset, args.usd, args.draws, args.keys, args.limit) == (
        "other-v1", "flat", "c000_d00,c052_d09", "c000_f0003,c000_f0005", 2)


@pytest.mark.parametrize("argv", [["--limit", "0"], ["--limit", "-1"], ["--limit", "two"], ["--usd", "both"],
                                  ["--dataset", "a/b"], ["--dataset", ".."], ["--dataset", ""], ["--draws"]])
def test_arguments_that_are_refused(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        RF.parse_args(argv)
    assert stop.value.code == 2 and "error" in capsys.readouterr().err


def test_argv_cut(tmp_path, monkeypatch, capsys):
    # SimulationApp passes sys.argv to Kit, so start() must see the script's name alone, whatever main parsed
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["scripts/isaac/render_frames.py", "--usd", "flat", "--limit", "1"])
    assert RF.main() == 0
    assert kit.argv == ["scripts/isaac/render_frames.py"] and sys.argv == ["scripts/isaac/render_frames.py"]
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 1 frames (1 repeat-equal)"]
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET
    assert sorted(os.listdir(raw / "c000_f0000")) == ["depth_flat.npy", "flat.json"]


def test_check_frames():
    RF.check_frames(frames_doc(), DATASET)
    with pytest.raises(SystemExit, match="'gercekci-v3'"):            # frames.json of another dataset
        RF.check_frames(frames_doc(dataset="gercekci-v3"), DATASET)
    with pytest.raises(SystemExit, match=OTHER_SCENE):                 # frames.json of another scene
        RF.check_frames(frames_doc(scene=OTHER_SCENE), DATASET)
    with pytest.raises(SystemExit, match="twice"):
        RF.check_frames(frames_doc({FIRST: ("c000_f0000", "c000_f0001", "c000_f0000")}), DATASET)
    records = frames_doc()["frames"]
    for broken in ({"dataset": DATASET, "scene": P.SCENE_ID}, [], dict(frames_doc(), frames=[{"key": "c000_f0000"}]),
                   *(dict(frames_doc(), frames=[{k: v for k, v in records[0].items() if k != name}])
                     for name in ("key", "pose", "draw", "scene_draw"))):
        with pytest.raises(SystemExit):
            RF.check_frames(broken, DATASET)
    # M2 Task 14: meta.json copies each record's exposure, which must be a finite number above 0
    for value in (None, True, 0, -0.5, "0.9", float("inf"), float("nan"), "missing"):
        doc = frames_doc()
        doc["frames"][1]["exposure"] = value
        if value == "missing":
            del doc["frames"][1]["exposure"]
        with pytest.raises(SystemExit, match="exposure"):
            RF.check_frames(doc, DATASET)
    apart = dict(frames_doc(), frames=[records[0], records[2], records[1], records[3]])
    with pytest.raises(SystemExit, match="c000_d00"):                  # the records of a draw lie apart
        RF.check_frames(apart, DATASET)


@pytest.mark.parametrize("bad", ["../x", os.path.abspath("x"), ""])
def test_keys_plain(bad, tmp_path, monkeypatch):
    # a key or a draw names a folder (RAW_ROOT/<dataset>/<key>, the stages' <draw>/<flavour>): "../x" stays inside
    # D:/isaac/out, where the guards allow it, and an absolute key would make os.path.join drop the raw folder
    doc = frames_doc()
    doc["frames"][1]["key"] = bad
    with pytest.raises(SystemExit, match="plain folder names"):
        RF.check_frames(doc, DATASET)
    doc = frames_doc()
    doc["frames"][0]["draw"] = doc["frames"][1]["draw"] = bad
    with pytest.raises(SystemExit, match="plain folder names"):
        RF.check_frames(doc, DATASET)
    made = write_inputs(tmp_path, monkeypatch)
    edit_json(made["frames"], lambda content: content["frames"][0].update(key=bad))
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit, match="plain folder names"):       # before start(): nothing is made or started
        RF.main([])
    assert kit.log == [] and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


def test_replay_config_refused(tmp_path, monkeypatch):
    # frame_ref.confirm_base_dataset refuses a replay dataset, and config.json must be the one that frames.json names
    write_inputs(tmp_path / "a", monkeypatch, config={"scene": P.SCENE_ID, "replay": {"walk": "w1"}})
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit, match="replay"):
        RF.main([])
    made = write_inputs(tmp_path / "b", monkeypatch)
    write_json(made["config"], {"scene": P.SCENE_ID, "note": "another config.json"})
    with pytest.raises(SystemExit, match="config_sha256"):
        RF.main([])
    write_json(made["config"], {"scene": OTHER_SCENE})                 # a dataset of another scene
    with pytest.raises(SystemExit, match=OTHER_SCENE):
        RF.main([])
    os.remove(made["config"])
    with pytest.raises(SystemExit, match="config.json"):
        RF.main([])
    assert kit.log == []


def test_select_records():
    records = frames_doc()["frames"]
    assert RF.select_records(records, None, None, None) == records
    assert keys_of(RF.select_records(records, None, None, 2)) == ["c000_f0000", "c000_f0001"]
    assert keys_of(RF.select_records(records, SECOND, None, None)) == ["c052_f0045", "c052_f0048"]
    # --draws, --keys and --limit keep frames.json's order, --limit last
    assert keys_of(RF.select_records(records, f"{SECOND},{FIRST}", None, 3)) == ["c000_f0000", "c000_f0001",
                                                                                 "c052_f0045"]
    assert keys_of(RF.select_records(records, None, "c052_f0048,c000_f0001", None)) == ["c000_f0001", "c052_f0048"]
    assert keys_of(RF.select_records(records, FIRST, "c052_f0048,c000_f0001", None)) == ["c000_f0001"]
    for draws, keys in ((f"{FIRST},c001_d00", None), (None, "c000_f0001,c000_f0099"), (None, "c000_f0001, c000_f0002"),
                        (None, ""), ("", None)):               # an unknown draw or key, a space, an empty name
        with pytest.raises(SystemExit, match="frames.json lacks"):
            RF.select_records(records, draws, keys, None)
    with pytest.raises(SystemExit, match="no record"):                 # the options select nothing
        RF.select_records(records, FIRST, "c052_f0048", None)
    with pytest.raises(SystemExit):
        RF.select_records(records, None, None, 0)


def test_records_grouped_by_draw(tmp_path, monkeypatch, capsys):
    # the draws in frames.json's order, each rendered from one stage opened once, its records in frames.json's order
    records = frames_doc()["frames"]
    assert [(draw, keys_of(group)) for draw, group in RF.group_by_draw(records)] == [
        (FIRST, ["c000_f0000", "c000_f0001"]), (SECOND, ["c052_f0045", "c052_f0048"])]
    made = write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    assert RF.main([]) == 0
    assert kit.log == session_log([(made["stage"][FIRST, "inset"], [1.0, 2.0], 1.0),
                                   (made["stage"][SECOND, "inset"], [3.0, 4.0], 3.0)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[2:] == ["rendered 4 frames (4 repeat-equal)"]
    timings = json.loads(lines[1][len("TIMINGS "):])
    assert list(timings) == ["start_s", "draws", "frames", "frame_s", "total_s"] and timings["frames"] == 4
    assert [row["draw"] for row in timings["draws"]] == [FIRST, SECOND]
    # the inset pass also times the rgb product's release, its attach and its warm-ups
    assert [sorted(row) for row in timings["draws"]] == [
        ["attach_s", "draw", "frames", "open_s", "rgb_attach_s", "rgb_warm_up_s", "warm_up_s"],
        ["attach_s", "draw", "frames", "open_s", "release_s", "rgb_attach_s", "rgb_release_s", "rgb_warm_up_s",
         "warm_up_s"]]
    assert [(row["frames"], len(row["warm_up_s"]), len(row["rgb_warm_up_s"])) for row in timings["draws"]] == [
        (2, 3, 3), (2, 3, 3)]
    for draw, keys in DRAWS.items():
        for key in keys:
            meta_path = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET / key / "meta.json"
            meta = json.loads(meta_path.read_text("utf-8"))
            assert (meta["draw"], meta["usd_sha256"]) == (draw, sha(made["stage"][draw, "inset"]))


# the stages

def test_load_stage(tmp_path, monkeypatch):
    made = write_inputs(tmp_path, monkeypatch)
    records = [r for r in frames_doc()["frames"] if r["draw"] == SECOND]
    bases = {}
    for flavour in ("inset", "flat"):
        stage = RF.load_stage(DATASET, SECOND, flavour, records, bases)
        assert stage == {"draw": SECOND, "path": f"{RF.stage_folder(DATASET, SECOND, flavour, 'carryover')}/stage.usdc",
                         "usd_sha256": sha(made["stage"][SECOND, flavour]),
                         "manifest_sha256": sha(made["manifest"][SECOND, flavour]), "scene_id": P.SCENE_ID,
                         "calibration": CALIBRATION, "sun": sun_of(SECOND), "expect": EXPECT}
        assert os.path.samefile(stage["path"], made["stage"][SECOND, flavour])
    # the base manifest is read once for all draws, and from M3 Task 18 so are pbr.json and each draw's site.json
    assert sorted(os.path.basename(path) for path in bases) == ["manifest.json", "pbr.json", "site.json"]


def test_a_stage_without_a_sun_is_refused(tmp_path, monkeypatch):
    # M2 Task 14: meta.json copies the draw's sun from the draw manifest's scene_draw; a manifest whose scene_draw
    # (equal to its frames.json records') holds no sun stops the run before start()
    made = write_inputs(tmp_path, monkeypatch)
    for path in made["manifest"].values():
        edit_json(path, lambda m: m["scene_draw"].pop("sun_azimuth"))
    edit_json(made["frames"], lambda f: [record["scene_draw"].pop("sun_azimuth") for record in f["frames"]])
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit, match=f"{FIRST}.*sun_azimuth"):
        RF.main([])
    assert kit.log == [] and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


def base_usd(made, flavour):
    """The base USD file of the flavour that write_inputs wrote."""
    return os.path.join(os.path.dirname(made["base"]), "scene.usdc" if flavour == "inset" else "scene_flat.usdc")


@pytest.mark.parametrize("change", ["code", "no code", "scene_draw", "a record's scene_draw", "stage file",
                                    "base manifest", "base USD file", "base of another scene"])
def test_stale_stage_refused(tmp_path, monkeypatch, change):
    # a stage written by other code, from another draw record or over another base stops the run before start(),
    # naming the draw and its stage folder to rename; a change of the base makes the first draw's stage stale first
    made = write_inputs(tmp_path, monkeypatch)
    draw = FIRST if change.startswith("base") else SECOND
    manifest = made["manifest"][SECOND, "inset"]
    if change == "code":
        edit_json(manifest, lambda m: m["code"].update({"paths.py": "0" * 16}))
    elif change == "no code":
        edit_json(manifest, lambda m: m.pop("code"))
    elif change == "scene_draw":
        edit_json(manifest, lambda m: m["scene_draw"]["seeds"].update(geometry=7))
    elif change == "a record's scene_draw":                           # the draw's second record in frames.json
        edit_json(made["frames"], lambda f: f["frames"][3]["scene_draw"]["seeds"].update(geometry=7))
    elif change == "stage file":
        with open(made["stage"][SECOND, "inset"], "ab") as f:
            f.write(b"\n")
    elif change == "base manifest":
        with open(made["base"], "ab") as f:
            f.write(b"\n")
    elif change == "base USD file":
        with open(base_usd(made, "inset"), "ab") as f:
            f.write(b"\n")
    else:                                              # every draw manifest names the base's new sha256
        edit_json(made["base"], lambda m: m.update(scene_id=OTHER_SCENE))
        for path in made["manifest"].values():
            edit_json(path, lambda m: m["base"].update(manifest_sha256=sha(made["base"])))
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        RF.main([])
    folder = f"{P.ISX_OUT}/m3/carryover/stages/{DATASET}/{draw}"
    assert str(stop.value).startswith(f"{draw}: its inset stage is stale: ")
    assert str(stop.value).endswith(f"; rename {folder} to {folder}.<YYYYmmdd-HHMM> first")
    assert kit.log == [] and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


def edit_base(made, change):
    """Apply change to the base manifest's content, then give every draw manifest the base manifest's new sha256, so
    that the base entry stays consistent and a later check meets the change."""
    edit_json(made["base"], change)
    for path in made["manifest"].values():
        edit_json(path, lambda m: m["base"].update(manifest_sha256=sha(made["base"])))


def edit_site(made, draw, change):
    """Apply change to the content of draw's site.json, then give both stage manifests of the draw its new sha256, so
    that their site entries stay consistent and a later check meets the change."""
    edit_json(made["site"][draw], change)
    for flavour in ("inset", "flat"):
        edit_json(made["manifest"][draw, flavour], lambda m: m["site"].update(manifest_sha256=sha(made["site"][draw])))


def edit_pbr(made, change):
    """Apply change to pbr.json's content, then give the base manifest and every site.json pbr.json's new sha256 (and
    the stage manifests the new sha256 of both)."""
    edit_json(made["pbr"], change)
    edit_base(made, lambda m: m["pbr"].update(sha256=sha(made["pbr"])))
    for draw in made["site"]:
        edit_site(made, draw, lambda s: s["pbr"].update(sha256=sha(made["pbr"])))


def rewrite_stage(made, draw, flavour, **site):
    """Write the stage file of draw's flavour anew, its site authoring STAGE_SITE with the values of site, and give its
    manifest the file's new sha256, so that only the composed content differs from the manifest and site.json."""
    path = made["stage"][draw, flavour]
    os.remove(path)
    write_usda(path, P.SCENE_ID, f"{draw} {flavour} rewritten", light=flavour == "inset", site=dict(STAGE_SITE, **site))
    edit_json(made["manifest"][draw, flavour], lambda m: m.update(usd_sha256=sha(path)))


@pytest.mark.parametrize("change, named", [
    ("look.py in the draw manifest", "look.py"), ("other code in the draw manifest", "labels.py"),
    ("look.py in the base manifest", "look.py"), ("no base code", "no code hashes"),
    ("textures sha256", "textures.json"), ("textures.json changed", "textures.json"),
    ("base textures sha256", "textures.json"), ("no textures", "textures.json"), ("dome sha256", "dome texture"),
    ("dome.hdr changed", "dome texture"), ("dome.hdr missing", "dome texture"), ("another dome", "dome texture"),
    ("no dome", "dome texture"), ("no calibration", "calibration")])
def test_stale_look_refused(tmp_path, monkeypatch, change, named):
    # M2 Task 13: a stage whose draw or base manifest names other code than today's files (look.py's hash among them,
    # which a change of CALIBRATION changes), whose textures.json or dome.hdr has another sha256 than its manifest
    # records, whose inset manifest names no dome.hdr beside its stage, or whose manifest records no calibration stops
    # the run before start(), naming the draw and its stage folder to rename; a change of the base or of textures.json
    # makes the first draw's stage stale first
    made = write_inputs(tmp_path, monkeypatch)
    manifest = made["manifest"][SECOND, "inset"]
    draw = SECOND
    if change == "look.py in the draw manifest":
        edit_json(manifest, lambda m: m["code"].update({"look.py": "0" * 16}))
    elif change == "other code in the draw manifest":
        edit_json(manifest, lambda m: m["code"].update({"labels.py": "0" * 16}))
    elif change == "look.py in the base manifest":
        edit_base(made, lambda m: m["code"].update({"look.py": "0" * 16}))
        draw = FIRST
    elif change == "no base code":
        edit_base(made, lambda m: m.pop("code"))
        draw = FIRST
    elif change == "textures sha256":
        edit_json(manifest, lambda m: m["textures"].update(sha256="0" * 64))
    elif change == "textures.json changed":
        with open(made["textures"], "ab") as f:
            f.write(b"\n")
        draw = FIRST
    elif change == "base textures sha256":
        edit_base(made, lambda m: m["textures"].update(sha256="0" * 64))
        draw = FIRST
    elif change == "no textures":
        edit_json(manifest, lambda m: m.pop("textures"))
    elif change == "dome sha256":
        edit_json(manifest, lambda m: m["dome"].update(sha256="0" * 64))
    elif change == "dome.hdr changed":
        with open(made["dome"][SECOND], "ab") as f:
            f.write(b"\n")
    elif change == "dome.hdr missing":
        os.rename(made["dome"][SECOND], made["dome"][SECOND] + ".moved")
    elif change == "another dome":                     # the first draw's dome.hdr, with its sha256
        edit_json(manifest, lambda m: m.update(dome={"path": posix(made["dome"][FIRST]),
                                                     "sha256": sha(made["dome"][FIRST])}))
    elif change == "no dome":
        edit_json(manifest, lambda m: m.update(dome=None))
    else:
        edit_json(manifest, lambda m: m.pop("calibration"))
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        RF.main([])
    folder = f"{P.ISX_OUT}/m3/carryover/stages/{DATASET}/{draw}"
    assert str(stop.value).startswith(f"{draw}: its inset stage is stale: ") and named in str(stop.value)
    assert str(stop.value).endswith(f"; rename {folder} to {folder}.<YYYYmmdd-HHMM> first")
    assert kit.log == [] and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


@pytest.mark.parametrize("change, named", [
    ("site.usdc changed", "site layer"), ("site.json changed", "site manifest"), ("no site entry", "site manifest"),
    ("site code", "labels.py"), ("site look", "look"), ("manifest look", "look"), ("pbr.json changed", "pbr.json"),
    ("pbr sha256 in the base", "pbr.json"), ("no pbr in the base", "pbr.json"), ("pbr sha256 in site.json", "pbr.json"),
    ("pbr code", "look.py"), ("an unknown look in both", "not a look of the stages"),
    ("another pbr.json in site.json", "not its base manifest's")])
def test_stale_site_refused(tmp_path, monkeypatch, change, named):
    # M3 Task 18: a stage whose site manifest or site.usdc has another sha256 than its flavour manifest names, whose
    # site manifest names other code than today's files or another look than the stage manifest, whose pbr.json has
    # another sha256 than the base and site manifests name or names other code than today's files stops the run before
    # start(), naming the draw and its stage folder to rename; a change of pbr.json or of the base makes the first
    # draw's stage stale first
    made = write_inputs(tmp_path, monkeypatch)
    manifest = made["manifest"][SECOND, "inset"]
    draw = SECOND
    if change == "site.usdc changed":
        with open(made["site_usd"][SECOND], "ab") as f:
            f.write(b"\n")
    elif change == "site.json changed":
        with open(made["site"][SECOND], "ab") as f:
            f.write(b"\n")
    elif change == "no site entry":
        edit_json(manifest, lambda m: m.pop("site"))
    elif change == "site code":
        edit_site(made, SECOND, lambda s: s["code"].update({"labels.py": "0" * 16}))
    elif change == "site look":
        edit_site(made, SECOND, lambda s: s["settings"].update(look="realistic"))
    elif change == "manifest look":
        edit_json(manifest, lambda m: m.update(look="plain"))
    elif change == "pbr.json changed":
        with open(made["pbr"], "ab") as f:
            f.write(b"\n")
        draw = FIRST
    elif change == "pbr sha256 in the base":
        edit_base(made, lambda m: m["pbr"].update(sha256="0" * 64))
        draw = FIRST
    elif change == "no pbr in the base":
        edit_base(made, lambda m: m.pop("pbr"))
        draw = FIRST
    elif change == "pbr sha256 in site.json":
        edit_site(made, SECOND, lambda s: s["pbr"].update(sha256="0" * 64))
    elif change == "an unknown look in both":                        # site.json agrees with the manifest's look
        edit_json(manifest, lambda m: m.update(look="plain"))
        edit_site(made, SECOND, lambda s: s["settings"].update(look="plain"))
    elif change == "another pbr.json in site.json":                  # a copy of the same content, current itself
        copy = os.path.join(os.path.dirname(made["pbr"]), "pbr_copy.json")
        with open(made["pbr"], "rb") as f, open(copy, "wb") as g:
            g.write(f.read())
        edit_site(made, SECOND, lambda s: s.update(pbr={"path": posix(copy), "sha256": sha(copy)}))
    else:
        edit_pbr(made, lambda p: p["code"].update({"look.py": "0" * 16}))
        draw = FIRST
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        RF.main([])
    folder = f"{P.ISX_OUT}/m3/carryover/stages/{DATASET}/{draw}"
    assert str(stop.value).startswith(f"{draw}: its inset stage is stale: ") and named in str(stop.value)
    assert str(stop.value).endswith(f"; rename {folder} to {folder}.<YYYYmmdd-HHMM> first")
    assert kit.log == [] and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


# the read-back of the synthetic stages as write_inputs writes them (the carryover's settings), and what it must find
READ_BACK = {"look": "browser",
             "visibility": {SITE_SCOPES[0]: "inherited", SITE_SCOPES[1]: "inherited", SITE_SCOPES[3]: "invisible"},
             "bindings": {SLAB_MESH: "/World/Looks/slab"}}
EXPECT = {"looks": {"path": "/World/Looks", "set": "look"}, "look": "browser", "visibility": READ_BACK["visibility"],
          "bindings": READ_BACK["bindings"]}


def test_site_expect():
    # M3 Task 18: what the read-back of a stage must find, from its manifest's look and site.json: the look; a kind
    # scope with items "inherited" when its group and the kind are on, else "invisible"; a group that is on
    # "inherited", while a group that is off carries no rule (site_usd never hides a group scope; its kinds are
    # hidden); a kind without items (no path) nothing; each slab mesh of the dirt record bound to its "on" material
    # when the settings lay the dirt, else to its "off" material
    import scene_usd
    assert RF.LOOKS == scene_usd.LOOKS and (LOOKS["path"], LOOKS["set"]) == (scene_usd.LOOKS_PATH, scene_usd.LOOK_SET)
    assert RF.site_expect("browser", site_doc(FIRST)) == EXPECT
    full = RF.site_expect("realistic", site_doc(FIRST, {"look": "realistic", "added": ["cone"], "dirt": True}))
    assert full == {"looks": {"path": "/World/Looks", "set": "look"}, "look": "realistic",
                    "visibility": {scope: "inherited" for scope in SITE_SCOPES},
                    "bindings": {SLAB_MESH: "/World/Looks/slab_dirt_0"}}
    shown = site_doc(FIRST, {"look": "browser", "added": [], "dirt": False})
    shown["groups"]["browser"]["kinds"]["debris"]["on"] = False
    assert RF.site_expect("browser", shown)["visibility"][SITE_SCOPES[1]] == "invisible"
    shown["groups"]["added"]["kinds"]["cone"]["on"] = True                 # a kind that is on in a group that is off
    assert RF.site_expect("browser", shown)["visibility"][SITE_SCOPES[3]] == "invisible"
    for broken in (lambda s: s.pop("groups"), lambda s: s["dirt"].pop("meshes"), lambda s: s.pop("looks"),
                   lambda s: s["settings"].update(dirt="yes")):
        site = site_doc(FIRST)
        broken(site)
        with pytest.raises(ValueError):
            RF.site_expect("browser", site)


@pytest.mark.parametrize("usd, change, named", [
    ("inset", {"look": "realistic"}, "the look variant reads 'realistic', not the manifest's 'browser'"),
    ("inset", {"hidden": ()}, f"{SITE_SCOPES[3]} computes 'inherited', not 'invisible'"),
    ("inset", {"hidden": (SITE_SCOPES[3], SITE_SCOPES[1])}, f"{SITE_SCOPES[1]} computes 'invisible', not 'inherited'"),
    ("inset", {"hidden": (SITE_SCOPES[3], SITE_SCOPES[0])}, f"{SITE_SCOPES[0]} computes 'invisible', not 'inherited'"),
    ("inset", {"absent": (SITE_SCOPES[1],)}, f"{SITE_SCOPES[1]} is missing"),
    ("inset", {"bound": "/World/Looks/slab_dirt_0"},
     f"{SLAB_MESH} binds '/World/Looks/slab_dirt_0', not '/World/Looks/slab'"),
    ("flat", {"bound": "/World/Looks/slab_dirt_0"},
     f"{SLAB_MESH} binds '/World/Looks/slab_dirt_0', not '/World/Looks/slab'")])
def test_read_back_refused(tmp_path, monkeypatch, capsys, usd, change, named):
    # M3 Task 18: after each stage's open the composed look, the visibility of the site scopes and the slab meshes'
    # bindings are read back; one that is not the manifest's look and site.json's settings stops the run with the
    # draw's first new key before any capture of that draw is kept; the draws before it keep their frames
    made = write_inputs(tmp_path, monkeypatch)
    rewrite_stage(made, SECOND, usd, **change)
    kit = Kit(monkeypatch)
    RF.main([] if usd == "inset" else ["--usd", "flat"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith(f"STOP {DRAWS[SECOND][0]}: the stage's read-back differs from its manifest and "
                               "site.json: ") and named in lines[1] and len(lines) == 2
    opened = ("open_stage", os.path.abspath(made["stage"][SECOND, usd]))
    assert kit.log[-1] == ("close", 1) and kit.log.count(opened) == 1 and kit.log.index(opened) > kit.log.index(
        ("open_stage", os.path.abspath(made["stage"][FIRST, usd])))
    assert sorted(os.listdir(tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET)) == list(DRAWS[FIRST])


def test_the_flat_pass_needs_no_dome(tmp_path, monkeypatch, capsys):
    # M2 Task 13: the flat stages have no light and no dome.hdr (dome None), and the flat pass renders them; their
    # textures.json and code are checked as in the inset pass
    made = write_inputs(tmp_path, monkeypatch)
    Kit(monkeypatch)
    assert RF.main(["--usd", "flat", "--limit", "1"]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 1 frames (1 repeat-equal)"]
    with open(made["textures"], "ab") as f:
        f.write(b"\n")
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit, match=f"{FIRST}: its flat stage is stale: .*textures.json"):
        RF.main(["--usd", "flat"])
    assert kit.log == []


@pytest.mark.parametrize("change", ["dataset", "draw", "flavour", "usd", "no manifest", "not json"])
def test_a_manifest_of_another_stage_stops_the_run(tmp_path, monkeypatch, change):
    made = write_inputs(tmp_path, monkeypatch)
    manifest = made["manifest"][SECOND, "inset"]
    if change == "usd":                                               # a manifest naming a stage file elsewhere
        edit_json(manifest, lambda m: m.update(usd=posix(made["stage"][FIRST, "inset"])))
    elif change == "no manifest":
        os.remove(manifest)
    elif change == "not json":
        with open(manifest, "w", encoding="utf-8") as f:
            f.write("{")
    else:
        other_value = {"dataset": "other", "draw": FIRST, "flavour": "flat"}[change]
        edit_json(manifest, lambda m: m.update({change: other_value}))
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit, match=SECOND if change != "not json" else "not valid JSON"):
        RF.main([])
    assert kit.log == []


def test_isaac_release(tmp_path, monkeypatch):
    (tmp_path / "VERSION").write_text("6.2.0-rc.14+release.52805\n", encoding="utf-8")
    real_find, real_version = importlib.util.find_spec, importlib.metadata.version
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *rest: types.SimpleNamespace(
        submodule_search_locations=[str(tmp_path)]) if name == "isaacsim" else real_find(name, *rest))

    def installed(version):
        def read(name):
            if name != "isaacsim":
                return real_version(name)
            if version is None:
                raise importlib.metadata.PackageNotFoundError(name)
            return version
        monkeypatch.setattr(importlib.metadata, "version", read)

    installed("6.2.0.0")
    assert RF.isaac_release() == {"version": "6.2.0.0", "build": "6.2.0-rc.14+release.52805"}
    installed("6.1.0.0")
    with pytest.raises(SystemExit, match="6.1.0.0"):
        RF.isaac_release()
    installed(None)
    with pytest.raises(SystemExit, match="isaacsim"):
        RF.isaac_release()


# the key states

STAGE = {"draw": FIRST, "path": "stage.usdc", "usd_sha256": "a" * 64, "manifest_sha256": "b" * 64,
         "scene_id": P.SCENE_ID, "calibration": CALIBRATION, "sun": sun_of(FIRST)}


def expected(key="c000_f0000", **over):
    """The values that a key's pass json must hold to be skipped: the key, STAGE's draw and sha256 values and CODE."""
    return dict({"key": key, "draw": STAGE["draw"], "usd_sha256": STAGE["usd_sha256"],
                 "manifest_sha256": STAGE["manifest_sha256"], "code": CODE}, **over)


def write_pass(folder, usd, **over):
    """The files of the pass usd in folder (made when missing), its json holding expected(folder's name) updated
    with over."""
    os.makedirs(folder, exist_ok=True)
    *data, last = RF.PASSES[usd]
    for name in data:
        with open(os.path.join(folder, name), "wb") as f:
            f.write(b"data")
    with open(os.path.join(folder, last), "w", encoding="utf-8") as f:
        json.dump(dict(expected(os.path.basename(folder)), **over), f)


def other(usd):
    return "flat" if usd == "inset" else "inset"


@pytest.mark.parametrize("usd", ["inset", "flat"])
def test_a_key_is_new_when_none_of_its_pass_files_exists(tmp_path, usd):
    folder = tmp_path / "c000_f0000"
    assert RF.key_state(str(folder), usd, expected()) == "new"                  # no folder
    folder.mkdir()
    assert RF.key_state(str(folder), usd, expected()) == "new"                  # an empty folder
    write_pass(folder, other(usd))                                             # the other pass's files
    assert RF.key_state(str(folder), usd, expected()) == "new"


@pytest.mark.parametrize("usd", ["inset", "flat"])
def test_a_key_is_skipped_when_its_pass_finished_with_the_same_values(tmp_path, usd):
    folder = tmp_path / "c000_f0000"
    write_pass(folder, usd)
    assert RF.key_state(str(folder), usd, expected()) == "skip"
    write_pass(folder, other(usd), key="c000_f0009", code={})          # the other pass's files are ignored
    assert RF.key_state(str(folder), usd, expected()) == "skip"


@pytest.mark.parametrize("usd", ["inset", "flat"])
@pytest.mark.parametrize("change", ["no json", "a data file missing", "key", "draw", "usd_sha256", "manifest_sha256",
                                    "code", "not json", "not a dict", "stray file", "stray folder",
                                    "folder named like a file"])
def test_a_key_stops_the_run_on_anything_else(tmp_path, usd, change):
    folder = tmp_path / "c000_f0000"
    *data, last = RF.PASSES[usd]
    values = {"key": "c000_f0001", "draw": SECOND, "usd_sha256": "c" * 64, "manifest_sha256": "d" * 64,
              "code": dict(CODE, **{"render_frames.py": "0" * 16})}
    write_pass(folder, usd, **({change: values[change]} if change in values else {}))
    if change == "no json":
        os.remove(folder / last)
    elif change == "a data file missing":
        os.remove(folder / data[0])
    elif change == "not json":
        (folder / last).write_text("{", encoding="utf-8")
    elif change == "not a dict":
        (folder / last).write_text("[]", encoding="utf-8")
    elif change == "stray file":
        (folder / "note.txt").write_bytes(b"")
    elif change == "stray folder":
        (folder / "tmp").mkdir()
    elif change == "folder named like a file":
        os.remove(folder / data[0])
        (folder / data[0]).mkdir()
    state = RF.key_state(str(folder), usd, expected())
    assert isinstance(state, str) and state not in ("new", "skip") and state
    if change in values:                                               # the state names the value that differs
        assert state == f"its {last} holds another {change}"


@pytest.mark.parametrize("usd", ["inset", "flat"])
def test_a_stray_file_stops_the_run_even_when_the_pass_has_no_file(tmp_path, usd):
    folder = tmp_path / "c000_f0000"
    folder.mkdir()
    (folder / "rgb.png").write_bytes(b"")
    state = RF.key_state(str(folder), usd, expected())
    assert state not in ("new", "skip") and "rgb.png" in state


def test_a_key_path_that_is_a_file_stops_the_run(tmp_path):
    (tmp_path / "c000_f0000").write_bytes(b"")
    assert RF.key_state(str(tmp_path / "c000_f0000"), "inset", expected()) not in ("new", "skip")


def test_skip_needs_current_stage(tmp_path, monkeypatch, capsys):
    # a key rendered from another stage (another usd_sha256) is not skipped: it stops the run, before start()
    folder = tmp_path / "c000_f0000"
    write_pass(folder, "inset", usd_sha256="c" * 64)
    assert RF.key_state(str(folder), "inset", expected()) == "its meta.json holds another usd_sha256"
    made = write_inputs(tmp_path / "run", monkeypatch)
    Kit(monkeypatch)
    RF.main(["--limit", "1"])
    capsys.readouterr()
    stage = made["stage"][FIRST, "inset"]
    with open(stage, "ab") as f:                       # the draw's stage written again, and its manifest with it
        f.write(b"\n")
    edit_json(made["manifest"][FIRST, "inset"], lambda m: m.update(usd_sha256=sha(stage)))
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        RF.main(["--limit", "1"])
    raw = f"{P.ISX_OUT}/m3/carryover/raw/{DATASET}"
    assert str(stop.value) == (f"c000_f0000: its meta.json holds another usd_sha256 and manifest_sha256; rename {raw} "
                               f"to {raw}.<YYYYmmdd-HHMM> first")
    assert kit.log == []


def test_classify_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    records = frames_doc()["frames"]
    groups = RF.group_by_draw(records)
    stages = {FIRST: STAGE, SECOND: dict(STAGE, draw=SECOND)}
    root = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET
    assert RF.classify_keys(groups, stages, DATASET, "inset", CODE) == (
        [dict(STAGE, new=records[:2]), dict(stages[SECOND], new=records[2:])], 0)
    write_pass(root / "c000_f0000", "inset")
    write_pass(root / "c000_f0001", "inset")
    write_pass(root / "c052_f0048", "flat", draw=SECOND)
    assert RF.classify_keys(groups, stages, DATASET, "inset", CODE) == ([dict(stages[SECOND], new=records[2:])], 2)
    assert RF.classify_keys(groups, stages, DATASET, "flat", CODE) == (
        [dict(STAGE, new=records[:2]), dict(stages[SECOND], new=records[2:3])], 1)
    (root / "c052_f0045").mkdir()
    (root / "c052_f0045" / "meta.json").write_text("{}", encoding="utf-8")    # a json of other values
    with pytest.raises(SystemExit) as stop:
        RF.classify_keys(groups, stages, DATASET, "inset", CODE)
    raw = f"{tmp_path / 'isx'}/m3/carryover/raw/{DATASET}"        # the dataset's raw folder, written literally
    assert str(stop.value).startswith("c052_f0045: ")
    assert str(stop.value).endswith(f"; rename {raw} to {raw}.<YYYYmmdd-HHMM> first")


def test_classify_keys_stops_when_the_dataset_folder_is_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    (tmp_path / "isx" / "m3" / "carryover" / "raw").mkdir(parents=True)
    (tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET).write_bytes(b"")
    with pytest.raises(SystemExit) as stop:
        RF.classify_keys(RF.group_by_draw(frames_doc()["frames"]), {FIRST: STAGE, SECOND: STAGE}, DATASET, "inset",
                         CODE)
    raw = f"{tmp_path / 'isx'}/m3/carryover/raw/{DATASET}"
    assert str(stop.value) == f"{DATASET}: its raw folder is not a folder; rename {raw} to {raw}.<YYYYmmdd-HHMM> first"


# the records and the files

META_FIELDS = ["key", "draw", "variant", "frames_json_sha256", "pose", "exposure", "sun", "usd_sha256",
               "manifest_sha256", "calibration", "read_back", "isaac", "isaac_build", "settings", "instance_annotator",
               "rgb_product", "products", "hdr_sha256", "repeat_equal", "settle", "hdr_repeat", "code", "versions",
               "seconds"]


def test_meta_record():
    # M2 Task 13: meta.json copies the stage's recorded calibration from the draw manifest (load_stage's); M2 Task 14:
    # the frame's exposure as frames.json holds it, the draw's sun (load_stage's), the rgb product (its option, the
    # paths of both products, the sha256 of hdr.npy); fix round 1: the settle record (the settle captures and how the
    # first one's labels compared) and hdr_repeat (the pixels where the two compared HDR captures differ in red, green
    # or blue, and the largest absolute difference), in place of whether the two HDR captures were equal; fix round 2:
    # hdr_repeat's pixels outside the tolerance
    settings = {"launch": A.launch_config(), "after_reset": AFTER_RESET, "before_capture": {"call": 2},
                "rgb_before_capture": {"rgb_call": 2}}
    rgb = {"rgb_product": rgb_choice(), "products": {"label": "/Render/RP_1", "rgb": "/Render/RgbHdr_1"},
           "hdr_sha256": "c" * 64, "hdr_repeat": {"pixels": 3, "max_abs": 0.000244140625, "outside": 0}}
    settle = {"captures": 1, "labels": "previous"}
    frame = frames_doc()["frames"][0]
    record = RF.meta_record(STAGE, frame, ISAAC, settings, rgb, settle, CODE, VERSIONS, 1.23,
                            frames_json_sha256="f" * 64, variant="carryover", read_back=READ_BACK)
    assert record == {"key": "c000_f0000", "draw": FIRST, "variant": "carryover", "frames_json_sha256": "f" * 64,
                      "pose": pose(1.0), "exposure": exposure(1),
                      "sun": sun_of(FIRST), "usd_sha256": "a" * 64, "manifest_sha256": "b" * 64,
                      "calibration": CALIBRATION, "read_back": READ_BACK, "isaac": "6.2.0.0",
                      "isaac_build": "6.2.0-rc.14+test",
                      "settings": settings, "instance_annotator": A.INSTANCE_ANNOTATOR, "rgb_product": rgb_choice(),
                      "products": rgb["products"], "hdr_sha256": "c" * 64, "repeat_equal": True,
                      "settle": {"captures": 1, "labels": "previous"},
                      "hdr_repeat": {"pixels": 3, "max_abs": 0.000244140625, "outside": 0}, "code": CODE,
                      "versions": VERSIONS, "seconds": 1.23}
    assert list(record) == META_FIELDS
    assert "h" in record["pose"] and record["pose"]["h"] is None       # the pose exactly as frames.json holds it


def test_flat_record():
    settings = {"launch": A.launch_config(), "after_reset": AFTER_RESET, "before_capture": {"call": 2}}
    record = RF.flat_record("c000_f0000", STAGE, CODE, VERSIONS, settings, 0.5, frames_json_sha256="f" * 64,
                            variant="full", read_back=READ_BACK)
    assert record == {
        "key": "c000_f0000", "draw": FIRST, "variant": "full", "frames_json_sha256": "f" * 64, "usd_sha256": "a" * 64,
        "manifest_sha256": "b" * 64, "read_back": READ_BACK, "code": CODE, "versions": VERSIONS, "repeat_equal": True,
        "settings": settings, "seconds": 0.5}
    assert list(record)[:7] == ["key", "draw", "variant", "frames_json_sha256", "usd_sha256", "manifest_sha256",
                                "read_back"]


def test_frames_json_sha_recorded(tmp_path, monkeypatch):
    # M3 Task 16 (pipeline-1): meta.json and flat.json name the variant and the sha256 of the frames.json that the run
    # read, so that compare can refuse a raw render of another frame list
    write_inputs(tmp_path, monkeypatch)
    Kit(monkeypatch)
    frames_sha = sha(RF.frames_path(DATASET))
    assert RF.main(["--limit", "1"]) == 0
    assert RF.main(["--usd", "flat", "--limit", "1"]) == 0
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET / "c000_f0000"
    for name in ("meta.json", "flat.json"):
        record = json.loads((raw / name).read_text("utf-8"))
        assert (record["variant"], record["frames_json_sha256"]) == ("carryover", frames_sha), name


def test_versions():
    from pxr import Usd
    assert RF.versions(ISAAC) == {"python": platform.python_version(), "numpy": np.__version__,
                                  "usd": ".".join(str(n) for n in Usd.GetVersion()), "isaacsim": "6.2.0.0",
                                  "isaac_build": "6.2.0-rc.14+test"}


def test_json_bytes():
    obj = {"key": "c000_f0000", "pose": pose(1.0), "n": [1, 2]}                # paths.json_bytes since M2
    assert P.json_bytes(obj) == (json.dumps(obj, indent=1) + "\n").encode("utf-8")


def test_the_files_of_the_inset_pass():
    cap = dict(capture(2.5), hdr=hdr(2.5))
    hdr_npy = P.npy_bytes(cap["hdr"])
    files = RF.frame_files("inset", cap, {"key": "c000_f0000"}, hdr_npy)
    assert list(files) == list(RF.PASSES["inset"])                     # in the order written, meta.json last
    assert files["hdr.npy"] is hdr_npy                                  # the bytes whose sha256 meta.json holds
    stored = np.load(io.BytesIO(files["hdr.npy"]))
    assert stored.dtype == np.float16 and stored.shape == (H, W, 4) and stored.tobytes() == cap["hdr"].tobytes()
    with np.load(io.BytesIO(files["raw.npz"])) as raw:
        assert sorted(raw.files) == ["depth", "inst", "rgba", "sem"]
        for name, want in (("rgba", cap["rgba"]), ("sem", cap["sem"][0]), ("inst", cap["inst"][0]),
                           ("depth", cap["depth"])):
            assert raw[name].dtype == want.dtype and raw[name].shape == want.shape
            assert raw[name].tobytes() == want.tobytes()
    with zipfile.ZipFile(io.BytesIO(files["raw.npz"])) as z:              # np.savez_compressed
        assert {info.compress_type for info in z.infolist()} == {zipfile.ZIP_DEFLATED}
    assert json.loads(files["labels.json"]) == {"semantic": cap["sem"][1], "instance": cap["inst"][1]}
    assert files["labels.json"] == P.json_bytes({"semantic": cap["sem"][1], "instance": cap["inst"][1]})
    assert files["meta.json"] == P.json_bytes({"key": "c000_f0000"})


def test_the_inset_pass_needs_the_hdr_bytes(tmp_path, monkeypatch):
    # fix round 1 of M2 Task 14: frame_files of the inset pass refuses a record without hdr.npy's bytes before any
    # file is built, so that write_frame never leaves a key folder that holds raw.npz without hdr.npy
    cap = dict(capture(2.5), hdr=hdr(2.5))
    for given in ((), (None,)):
        with pytest.raises(ValueError, match="hdr.npy"):
            RF.frame_files("inset", cap, {"key": "c000_f0000"}, *given)
    monkeypatch.setattr(P, "npz_bytes", lambda **arrays: pytest.fail("a file was built"))
    with pytest.raises(ValueError, match="hdr.npy"):
        RF.frame_files("inset", cap, {"key": "c000_f0000"})
    assert list(RF.frame_files("flat", capture(2.5), {"key": "c000_f0000"})) == list(RF.PASSES["flat"])


def test_the_files_of_the_flat_pass():
    cap = capture(2.5)
    files = RF.frame_files("flat", cap, {"key": "c000_f0000"})
    assert list(files) == list(RF.PASSES["flat"])
    depth = np.load(io.BytesIO(files["depth_flat.npy"]))
    assert depth.dtype == np.float32 and depth.shape == (H, W) and depth.tobytes() == cap["depth"].tobytes()
    assert files["flat.json"] == P.json_bytes({"key": "c000_f0000"})


def test_write_frame_writes_in_order_and_never_overwrites(tmp_path, monkeypatch):
    written, write_new = [], P.write_new
    monkeypatch.setattr(P, "write_new",
                        lambda path, data: written.append(os.path.basename(path)) or write_new(path, data))
    folder = tmp_path / "raw" / DATASET / "c000_f0000"
    RF.write_frame(str(folder), {"raw.npz": b"1", "labels.json": b"2", "meta.json": b"3"})
    RF.write_frame(str(folder), {"depth_flat.npy": b"4", "flat.json": b"5"})     # the other pass, same folder
    assert written == ["raw.npz", "labels.json", "meta.json", "depth_flat.npy", "flat.json"]
    with pytest.raises(FileExistsError):
        RF.write_frame(str(folder), {"raw.npz": b"x"})
    assert (folder / "raw.npz").read_bytes() == b"1"


# the repeat-equal comparison and the stale-frame guard

def test_equal_captures_are_repeat_equal():
    for usd in ("inset", "flat"):
        assert RF.repeat_difference(capture(2.5), capture(2.5), usd) is None
    changed = capture(2.5)
    changed["rgba"][0, 0] = (0, 0, 0, 0)                               # rgba is never compared
    assert RF.repeat_difference(capture(2.5), changed, "inset") is None


@pytest.mark.parametrize("change,named", [
    ("sem", "semantic ids (1 of 24 values)"), ("inst", "instance ids (1 of 24 values)"),
    ("depth", "depth (1 of 24 values)"), ("sem map", "the semantic idToLabels"),
    ("inst map", "the instance idToLabels"), ("sem dtype", "semantic ids (shape (4, 6) uint32 against (4, 6) int32)")])
def test_an_inset_difference_is_named(change, named):
    second = capture(2.5)
    if change == "sem":
        second["sem"][0][0, 0] = 2
    elif change == "inst":
        second["inst"][0][3, 5] = 7
    elif change == "depth":
        second["depth"][1, 2] = np.float32(2.5001)                    # one pixel of the element
    elif change == "sem map":
        second["sem"][1]["3"] = {"class": "beam"}
    elif change == "inst map":
        second["inst"][1]["7"] = "/World/Building/Storey_1/E0001"
    elif change == "sem dtype":
        second["sem"] = (second["sem"][0].astype(np.int32), second["sem"][1])
    assert RF.repeat_difference(capture(2.5), second, "inset") == "the two captures differ in " + named


def test_several_differences_are_named_together():
    second = capture(2.6, inst_map={"0": "BACKGROUND"})
    assert RF.repeat_difference(capture(2.5), second, "inset") == \
        "the two captures differ in depth (4 of 24 values), the instance idToLabels"


def test_the_flat_pass_compares_depth_only():
    second = capture(2.5, sem_map={"0": {"class": "BACKGROUND"}}, inst_map={})
    second["sem"][0][0, 0] = 9
    assert RF.repeat_difference(capture(2.5), second, "flat") is None
    second["depth"][0, 0] = np.float32(1.0)
    assert RF.repeat_difference(capture(2.5), second, "flat") == "the two captures differ in depth (1 of 24 values)"


def test_arrays_holding_nan_compare_by_bytes():
    first, second = capture(2.5), capture(2.5)
    first["depth"][0, 0] = second["depth"][0, 0] = np.nan
    assert not np.array_equal(first["depth"], second["depth"])          # NaN != NaN element by element
    assert RF.repeat_difference(first, second, "flat") is None and RF.is_stale(first["depth"], second["depth"])
    third = capture(2.5)
    third["depth"][0, 0] = np.frombuffer(np.uint32(0x7FC00001).tobytes(), np.float32)[0]    # another NaN
    assert RF.repeat_difference(first, third, "flat") == "the two captures differ in depth (1 of 24 values)"
    zero, negative = capture(0.0), capture(-0.0)                       # equal as numbers, not as bytes
    assert np.array_equal(zero["depth"], negative["depth"])
    assert RF.repeat_difference(zero, negative, "flat") == "the two captures differ in depth (4 of 24 values)"


def test_the_stale_frame_guard():
    depth = capture(2.5)["depth"]
    assert not RF.is_stale(None, depth)                                # the first record has no previous depth
    assert RF.is_stale(depth, depth.copy())
    assert not RF.is_stale(depth, capture(2.6)["depth"])
    assert not RF.is_stale(depth, depth.astype(np.float64))
    assert RF.STALE == "the frame equals the previous one"


def test_the_hdr_tolerance():
    # fix round 1 of M2 Task 14: the HDR of one pose repeats only within a tolerance on the draw stages, so the two
    # compared HDR captures must agree within numpy.isclose(second, first, rtol 0.01, atol 0.002) over red, green and
    # blue, the float16 values read as float32; alpha is never compared. hdr_repeat records the pixels where red, green
    # or blue differs and the largest absolute difference. Fix round 2: hdr_repeat also records the pixels outside the
    # tolerance, of which HDR_OUTLIER_SHARE allows none in these 24 pixels (test_the_hdr_outlier_share), and a stop
    # names the number allowed; compare states the same rule in report.md
    assert (RF.HDR_RTOL, RF.HDR_ATOL, RF.HDR_OUTLIER_SHARE) == (0.01, 0.002, 0.0001)
    assert H * W == 24 and not hasattr(K, "HDR_RTOL")   # M3 Task 18: compare reads the rule from meta.json's hdr_repeat
    first = hdr(1.0)                                    # red 1.0, green 0.5, blue 0.25 on each of the 24 pixels
    assert RF.hdr_repeat(first, first.copy()) == repeated(0, 0.0, 0)
    assert RF.hdr_difference(first, first.copy()) is None
    # at 1.0 the tolerance is 0.002 + 0.01 x 1.0 = 0.012: float16's 1.01171875 lies inside it and 1.0126953125 outside
    inside = nudged(1.0, [(0, 0, 0, 0.01171875)])
    assert RF.hdr_difference(first, inside) is None
    assert RF.hdr_repeat(first, inside) == repeated(1, 0.01171875, 0)
    outside = nudged(1.0, [(0, 0, 0, 0.0126953125), (2, 3, 1, 2.0 ** -11)])      # the second change lies inside
    assert RF.hdr_difference(first, outside) == (
        "the two captures differ in the HDR on 1 of 24 pixels beyond rtol 0.01 and atol 0.002, more than the 0 allowed "
        "(a share of 0.0001), by at most 0.0126953125")
    assert RF.hdr_repeat(first, outside) == repeated(2, 0.0126953125, 1)
    # on black the tolerance is atol alone: 2 ** -9 = 0.001953125 lies inside it, float16's 0.0021 outside
    black = hdr(0.0)
    assert RF.hdr_difference(black, nudged(0.0, [(1, 1, 2, 2.0 ** -9)])) is None
    assert RF.hdr_difference(black, nudged(0.0, [(1, 1, 2, 0.0021), (3, 5, 0, 0.5)])).startswith(
        "the two captures differ in the HDR on 2 of 24 pixels beyond rtol 0.01 and atol 0.002, more than the 0 allowed "
        "(a share of 0.0001), by at most 0.5")
    # red, green and blue of one pixel count once; alpha is not compared
    several = nudged(1.0, [(0, 0, 0, 2.0 ** -10), (0, 0, 1, -(2.0 ** -11)), (3, 5, 2, 2.0 ** -12), (1, 1, 3, 0.5)])
    assert RF.hdr_repeat(first, several) == repeated(2, 2.0 ** -10, 0)
    assert RF.hdr_difference(first, several) is None
    # a value that is not a number is never close, not even to itself; equal infinities differ by nothing
    for value, pixels, close in ((np.nan, 1, False), (np.inf, 0, True)):
        a, b = hdr(1.0), hdr(1.0)
        a[2, 2, 1] = b[2, 2, 1] = value
        assert (RF.hdr_difference(a, b) is None) == close and RF.hdr_repeat(a, b)["pixels"] == pixels
        assert RF.hdr_repeat(a, b)["outside"] == pixels


def test_the_hdr_outlier_share():
    # fix round 2 of M2 Task 14: the path tracer leaves rare outlier pixels beyond the tolerance (the full run 3 stopped
    # on 1 pixel of 2073600 that differed by 0.016357421875), while a lag shows another view and changes a large share
    # of the pixels. So two HDR captures are close when at most HDR_OUTLIER_SHARE of the image's pixels lie outside
    # numpy.isclose(second, first, rtol 0.01, atol 0.002) in red, green or blue, the count compared with the share
    # times the number of pixels: 207 of the camera's 2073600 pixels. The compared captures must be close, and the kept
    # HDR is stale when it is close to the previous record's by the same rule
    assert [RF.hdr_allowed(n) for n in (24, 9999, 10000, 20736, 2073600)] == [0, 0, 1, 2, 207]
    first = hdr(1.0, FULL)
    run_3 = first.copy()
    run_3[540, 960, 2] = 0.25 + 0.016357421875                         # blue 0.25, beyond 0.002 + 0.01 x 0.25
    assert RF.hdr_difference(first, run_3) is None and RF.hdr_close(run_3, first)
    assert RF.hdr_repeat(first, run_3) == dict(HDR_RULE, pixels=1, max_abs=0.016357421875, outside=1,
                                               share_outside=1 / 2073600)
    for outliers, close in ((207, True), (208, False)):
        second = first.copy()
        second[0, :outliers, 0] = 1.0 + 2.0 ** -6                      # red beyond 0.002 + 0.01 x 1.0
        second[1, 0, 1] = 0.5 + 2.0 ** -9                              # green within 0.002 + 0.01 x 0.5
        assert RF.hdr_outside(second, first) == outliers
        assert RF.hdr_repeat(first, second) == dict(HDR_RULE, pixels=outliers + 1, max_abs=2.0 ** -6,
                                                    outside=outliers, share_outside=outliers / 2073600)
        assert RF.hdr_close(second, first) == close and (RF.hdr_difference(first, second) is None) == close
        assert RF.hdr_stale(first, second) == close                    # the previous record's HDR and the kept one
    # the stop of the last case names the pixels outside, the number allowed, the share and the largest difference
    assert RF.hdr_difference(first, second) == (
        "the two captures differ in the HDR on 208 of 2073600 pixels beyond rtol 0.01 and atol 0.002, more than the "
        "207 allowed (a share of 0.0001), by at most 0.015625")
    # a value that is not a number, or an infinity against another value, stops the run whatever the share: no noise
    # of the path tracer explains it, and hdr_repeat's max_abs, which meta.json records, would not be a finite number
    # (paths.json_bytes refuses it); equal infinities differ by nothing
    base = hdr(1.0, TENTH)
    assert RF.hdr_allowed(TENTH[0] * TENTH[1]) == 2                    # one pixel outside lies within the share
    for value, where in ((np.nan, "second"), (np.nan, "both"), (np.inf, "second"), (-np.inf, "first")):
        a, b = base.copy(), base.copy()
        for image in {"first": (a,), "second": (b,), "both": (a, b)}[where]:
            image[50, 90, 0] = value
        assert RF.hdr_outside(b, a) == 1
        assert RF.hdr_difference(a, b) == (
            "the two captures differ in the HDR by a value that is not a finite number on 1 of 20736 pixels")
    a = base.copy()
    a[50, 90, 0] = np.inf
    assert RF.hdr_difference(a, a.copy()) is None and RF.hdr_repeat(a, a.copy())["max_abs"] == 0.0


def test_hdr_share_recorded():
    # M3 Task 18 (minor 245): hdr_repeat records, beside the pixels outside the tolerance, their share of the image's
    # pixels and the rule of the two compared HDR captures (HDR_RTOL, HDR_ATOL and the share HDR_OUTLIER_SHARE that
    # may lie outside), so that compare's report.md takes the rule from the records
    first = hdr(1.0, FULL)
    second = first.copy()
    second[0, :3, 0] = 1.0 + 2.0 ** -6                                  # red beyond 0.002 + 0.01 x 1.0
    repeat = RF.hdr_repeat(first, second)
    assert repeat == dict(HDR_RULE, pixels=3, max_abs=2.0 ** -6, outside=3, share_outside=3 / 2073600)
    assert list(repeat) == ["pixels", "max_abs", "outside", "share_outside", "rtol", "atol", "allowed_share"]
    assert RF.hdr_repeat(first, first.copy())["share_outside"] == 0.0
    assert (RF.HDR_RTOL, RF.HDR_ATOL, RF.HDR_OUTLIER_SHARE) == tuple(HDR_RULE.values())


def test_the_stale_hdr_guard():
    # fix round 1 of M2 Task 14: the kept HDR is stale when it lies within the HDR tolerance of the previous record's
    # kept HDR (numpy.isclose(kept, previous)), not only when the bytes are equal; fix round 2: within the tolerance on
    # all but at most HDR_OUTLIER_SHARE of the pixels (hdr_close), none of these 24 pixels
    previous = hdr(1.0)
    assert not RF.hdr_stale(None, previous)                            # the first record has no previous HDR
    assert RF.hdr_stale(previous, previous.copy())
    assert RF.hdr_stale(previous, hdr(1.0 + 2.0 ** -10))               # close in every value, other bytes
    assert RF.hdr_stale(previous, nudged(1.0, [(0, 0, 0, 0.01171875), (1, 1, 3, 0.5)]))     # alpha is not compared
    assert not RF.hdr_stale(previous, nudged(1.0, [(0, 0, 0, 0.0126953125)]))  # one pixel outside of 24: a new view
    assert not RF.hdr_stale(previous, hdr(2.0))
    # in 108 x 192 pixels the share allows 2 outside the tolerance: a kept HDR equal to the previous one except for
    # two noisy pixels still shows the previous view, while three make it another view
    previous = hdr(1.0, TENTH)
    noisy = [(50, 90, 0, 2.0 ** -6), (0, 0, 1, 2.0 ** -5), (107, 191, 2, -(2.0 ** -6))]
    assert RF.hdr_stale(previous, nudged(1.0, noisy[:2], TENTH))
    assert not RF.hdr_stale(previous, nudged(1.0, noisy, TENTH))
    assert not RF.hdr_stale(previous, hdr(2.0, TENTH))
    assert RF.STALE_RGB == "the rgb product's HDR is close to the previous frame's"


def test_settle_labels():
    # fix round 1 of M2 Task 14: meta.json's settle.labels says whether the settle capture's labels (repeat_difference's
    # parts of the inset pass: semantic and instance ids and maps, depth) equal the kept capture's ("kept"), else the
    # previous record's kept capture in this run ("previous", the label latency), else neither ("other")
    assert RF.SETTLE_CAPTURES == 1
    assert RF.SETTLE_LABELS == K.SETTLE_LABELS == ("kept", "previous", "other")      # compare counts them
    kept, previous = capture(2.5), capture(1.5)
    assert RF.settle_labels(capture(2.5), kept, previous) == "kept"
    assert RF.settle_labels(capture(1.5), kept, previous) == "previous"
    assert RF.settle_labels(capture(1.5), kept, None) == "other"      # the run's first record has no previous one
    assert RF.settle_labels(capture(3.5), kept, previous) == "other"
    assert RF.settle_labels(capture(2.5, inst_map={"0": "BACKGROUND"}), kept, previous) == "other"    # a map counts
    unlike = capture(2.5)
    unlike["rgba"][0, 0] = (0, 0, 0, 0)                                # rgba is not a label
    assert RF.settle_labels(unlike, kept, previous) == "kept"


# the session pieces on usd-core stages

def test_open_scene(tmp_path, monkeypatch):
    from pxr import Usd
    path = write_usda(tmp_path / "scene.usda", P.SCENE_ID)
    other_file = write_usda(tmp_path / "other.usda", P.SCENE_ID)
    stand_in_open_stage(monkeypatch, lambda p: (True, Usd.Stage.Open(p)))
    stage = RF.open_scene(path, P.SCENE_ID)
    assert os.path.normcase(stage.GetRootLayer().realPath) == os.path.normcase(path)
    assert os.path.normcase(RF.open_scene(path.replace("\\", "/"), P.SCENE_ID).GetRootLayer().realPath) == \
        os.path.normcase(path)                                         # another form of the same path
    with pytest.raises(A.Refusal, match="cmp:sceneId") as stop:
        RF.open_scene(path, OTHER_SCENE)
    assert stop.value.key is None
    from pxr import UsdGeom
    no_id = Usd.Stage.CreateNew(str(tmp_path / "no_id.usda"))         # /World without cmp:sceneId
    UsdGeom.Xform.Define(no_id, "/World")
    no_id.GetRootLayer().Save()
    with pytest.raises(A.Refusal, match="cmp:sceneId"):
        RF.open_scene(str(tmp_path / "no_id.usda"), P.SCENE_ID)
    stand_in_open_stage(monkeypatch, lambda p: (True, Usd.Stage.Open(other_file)))      # Kit opened another file
    with pytest.raises(A.Refusal, match="other.usda"):
        RF.open_scene(path, P.SCENE_ID)
    stand_in_open_stage(monkeypatch, lambda p: (False, None))
    with pytest.raises(A.Refusal) as stop:
        RF.open_scene(path, P.SCENE_ID)
    assert stop.value.reason == f"open_stage could not open {path}" and stop.value.key is None
    stand_in_open_stage(monkeypatch, lambda p: pytest.fail(f"open_stage was called with {p}"))
    with pytest.raises(PermissionError):                               # the read guard comes before open_stage
        RF.open_scene(os.path.join(P.PROJECT, "docs", "no_such.usda"), P.SCENE_ID)


def test_pose_camera_requires_the_matrix_of_the_pose():
    from pxr import Gf, Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World")
    cam = A.make_camera(stage, "/World/Cam")
    record = {"key": "c000_f0003", "pose": pose(2.0)}
    RF.pose_camera(cam, record)
    matrix = UsdGeom.Xformable(cam.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert np.array_equal(np.array(matrix), C.usd_camera_matrix(record["pose"])) and record["pose"] == pose(2.0)
    world.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1e-6))              # a transform above the camera moves it
    with pytest.raises(A.Refusal) as stop:
        RF.pose_camera(cam, record)
    assert stop.value.key == "c000_f0003" and "usd_camera_matrix" in stop.value.reason


def test_release_detaches_every_annotator_before_it_destroys_the_product():
    log = []
    seconds = RF.release(Product(log, 1), {role: Annotator(log, role) for role in ROLES})
    assert isinstance(seconds, float) and log == released(1)


def test_open_draw_releases_the_previous_product_and_opens_the_next_stage(tmp_path, monkeypatch):
    # the per-open sequence that render() and probe_states share, the release of the previous open's product first
    path = write_usda(tmp_path / "stage.usdc", P.SCENE_ID)
    kit = Kit(monkeypatch)
    app = A.start()
    record = {"key": "c000_f0000", "pose": pose(1.0)}
    first = RF.open_draw(app, path, P.SCENE_ID, record, {})
    assert set(first) == {"stage", "after_reset", "open_s", "camera", "render_product", "annotators", "attach_s",
                          "warm_up_s"}
    assert first["stage"] is kit.stages[0] and first["after_reset"] == AFTER_RESET
    assert str(first["render_product"]) == "/Render/RP_1" and sorted(first["annotators"]) == sorted(ROLES)
    assert len(first["warm_up_s"]) == RF.WARM_UP_CAPTURES and camera_x(kit.stage) == 1.0
    opened = {}
    second = RF.open_draw(app, path, P.SCENE_ID, {"key": "c000_f0001", "pose": pose(2.0)}, opened, first)
    assert second is opened and isinstance(second["release_s"], float) and "release_s" not in first
    assert kit.log == ["start"] + one_open(path, 1.0) + released(1) + one_open(path, 2.0)


def test_open_draw_keeps_what_it_did_when_a_check_refuses(tmp_path, monkeypatch):
    path = write_usda(tmp_path / "stage.usdc", P.SCENE_ID)
    kit = Kit(monkeypatch, op=3)
    opened = {}
    with pytest.raises(A.Refusal) as stop:
        RF.open_draw(A.start(), path, P.SCENE_ID, {"key": "c000_f0000", "pose": pose(1.0)}, opened)
    assert (stop.value.key, stop.value.reason) == ("c000_f0000",
                                                   "/rtx/post/aa/op reads 3 after reset_render_settings(), not 0")
    assert set(opened) == {"stage", "after_reset", "open_s"} and opened["stage"] is kit.stage


# the session flow with stand-ins

def test_the_two_passes_write_the_raw_folders_that_encode_reads(tmp_path, monkeypatch, capsys):
    made = write_inputs(tmp_path, monkeypatch)
    code = P.code_hashes(*RF.CODE_FILES)
    kit = Kit(monkeypatch)
    RF.main(["--limit", "3"])
    lines = capsys.readouterr().out.splitlines()
    assert kit.log == session_log([(made["stage"][FIRST, "inset"], [1.0, 2.0], 1.0),
                                   (made["stage"][SECOND, "inset"], [3.0], 3.0)])
    # fix round 1: after each pose one settle capture of both products, without a read-back, then the two compared
    # captures, each right after the read-back of both products' settings
    second = kit.log.index(("pose", 2.0))
    assert kit.log[second:second + 8] == [("pose", 2.0), both_captured(), "settings", "rgb settings", both_captured(),
                                          "settings", "rgb settings", both_captured()]
    assert lines[0].startswith("STARTED after ") and lines[1].startswith("TIMINGS ")
    assert lines[2:] == ["rendered 3 frames (3 repeat-equal)"]
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET
    keys = ("c000_f0000", "c000_f0001", "c052_f0045")
    assert sorted(os.listdir(raw)) == list(keys)
    versions = RF.versions(ISAAC)
    for i, key in enumerate(keys):
        draw, n = (FIRST, 1) if i < 2 else (SECOND, 2)
        assert sorted(os.listdir(raw / key)) == ["hdr.npy", "labels.json", "meta.json", "raw.npz"]
        meta = json.loads((raw / key / "meta.json").read_text(encoding="utf-8"))
        assert isinstance(meta["seconds"], float) and meta == {
            "key": key, "draw": draw, "variant": "carryover", "frames_json_sha256": sha(made["frames"]),
            "pose": pose(i + 1.0), "exposure": exposure(i + 1), "sun": sun_of(draw),
            "usd_sha256": sha(made["stage"][draw, "inset"]), "manifest_sha256": sha(made["manifest"][draw, "inset"]),
            "calibration": CALIBRATION, "read_back": READ_BACK, "isaac": "6.2.0.0", "isaac_build": ISAAC["build"],
            "settings": {"launch": A.launch_config(), "after_reset": AFTER_RESET,
                         "before_capture": {"call": 2 * i + 2},
                         "rgb_before_capture": {"path": f"/Render/RgbHdr_{n}", "rgb_call": 2 * i + 2}},
            "instance_annotator": A.INSTANCE_ANNOTATOR, "rgb_product": as_json(rgb_choice()),
            "products": {"label": f"/Render/RP_{n}", "rgb": f"/Render/RgbHdr_{n}"},
            "hdr_sha256": sha(raw / key / "hdr.npy"), "repeat_equal": True,
            "settle": {"captures": 1, "labels": "kept"}, "hdr_repeat": repeated(0, 0.0, 0),
            "code": code, "versions": versions, "seconds": meta["seconds"]}
    # the camera in the root layer of each stage, nothing saved, and render_frames itself writes nothing into the
    # session layer (attach_annotators, which writes its render product's settings there, is a stand-in here)
    for stage, draw in zip(kit.stages, (FIRST, SECOND)):
        assert spec_paths(stage.GetSessionLayer()) == [] and "/World/Cam" in spec_paths(stage.GetRootLayer())
        with open(made["manifest"][draw, "inset"], encoding="utf-8") as f:
            assert sha(made["stage"][draw, "inset"]) == json.load(f)["usd_sha256"]

    flat_kit = Kit(monkeypatch)
    RF.main(["--usd", "flat", "--limit", "3"])
    assert flat_kit.log == session_log([(made["stage"][FIRST, "flat"], [1.0, 2.0], 1.0),
                                        (made["stage"][SECOND, "flat"], [3.0], 3.0)], "flat")
    second = flat_kit.log.index(("pose", 2.0))                         # the flat pass as in Task 9: no settle capture
    assert flat_kit.log[second - 5:second + 5] == [("pose", 1.0), "settings", "capture", "settings", "capture",
                                                   ("pose", 2.0), "settings", "capture", "settings", "capture"]
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 3 frames (3 repeat-equal)"]
    for i, key in enumerate(keys):
        draw = FIRST if i < 2 else SECOND
        assert sorted(os.listdir(raw / key)) == ["depth_flat.npy", "flat.json", "hdr.npy", "labels.json", "meta.json",
                                                 "raw.npz"]
        flat = json.loads((raw / key / "flat.json").read_text(encoding="utf-8"))
        assert flat == {"key": key, "draw": draw, "variant": "carryover", "frames_json_sha256": sha(made["frames"]),
                        "usd_sha256": sha(made["stage"][draw, "flat"]),
                        "manifest_sha256": sha(made["manifest"][draw, "flat"]), "read_back": READ_BACK, "code": code,
                        "versions": versions,
                        "repeat_equal": True,
                        "settings": {"launch": A.launch_config(), "after_reset": AFTER_RESET,
                                     "before_capture": {"call": 2 * i + 2}},
                        "seconds": flat["seconds"]}
    out = tmp_path / "isx" / "m3" / "carryover" / "encoded" / DATASET / "c052_f0045"
    enc = E.encode_render(str(raw / "c052_f0045"), E.load_draw(DATASET, SECOND, "carryover"), str(out))
    assert (enc["key"], enc["draw"], enc["class_pixels"]) == ("c052_f0045", SECOND, {"column": 4, "sky": 20})
    assert (enc["exposure"], enc["sun"]) == (exposure(3), sun_of(SECOND))       # the frame's and the draw's
    assert set(np.unique(E.read_png(str(out / "depth.png"))).tolist()) == {0, 3000}      # the camera's x, 3 m
    assert set(np.unique(E.read_png(str(out / "inst.png"))).tolist()) == {0, 1}

    monkeypatch.setattr(A, "start", lambda config=None: pytest.fail("Isaac Sim was started"))
    RF.main(["--limit", "3"])                                          # no key is new
    assert capsys.readouterr().out == "rendered 0 frames (0 repeat-equal), 3 skipped\n"
    RF.main(["--usd", "flat", "--keys", "c000_f0001"])
    assert capsys.readouterr().out == "rendered 0 frames (0 repeat-equal), 1 skipped\n"


def test_a_run_skips_finished_keys_and_warms_up_at_the_first_new_one(tmp_path, monkeypatch, capsys):
    made = write_inputs(tmp_path, monkeypatch)
    Kit(monkeypatch)
    RF.main(["--limit", "1"])
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 1 frames (1 repeat-equal)"]
    kit = Kit(monkeypatch)
    RF.main([])
    assert kit.log == session_log([(made["stage"][FIRST, "inset"], [2.0], 2.0),
                                   (made["stage"][SECOND, "inset"], [3.0, 4.0], 3.0)])
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 3 frames (3 repeat-equal), 1 skipped"]


def test_a_draw_without_a_new_key_is_not_opened(tmp_path, monkeypatch, capsys):
    made = write_inputs(tmp_path, monkeypatch)
    Kit(monkeypatch)
    RF.main(["--draws", FIRST])
    capsys.readouterr()
    kit = Kit(monkeypatch)
    RF.main([])
    assert kit.log == session_log([(made["stage"][SECOND, "inset"], [3.0, 4.0], 3.0)])
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 2 frames (2 repeat-equal), 2 skipped"]


def test_keys_are_rendered_in_the_order_of_frames_json(tmp_path, monkeypatch, capsys):
    made = write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    RF.main(["--keys", "c052_f0048,c000_f0000"])
    assert kit.log == session_log([(made["stage"][FIRST, "inset"], [1.0], 1.0),
                                   (made["stage"][SECOND, "inset"], [4.0], 4.0)])
    assert sorted(os.listdir(tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET)) == ["c000_f0000", "c052_f0048"]


def test_no_session_lights_in_either_pass(tmp_path, monkeypatch, capsys):
    # M1 added a sun and a dome in the session layer; M2's inset stages carry their own sun and sky (Task 13) and the
    # flat stages no light, so neither pass authors one. isaac_app writes into the session layer, where Replicator
    # defines the render products: attach_annotators the label product's post anti-aliasing, attach_rgb_product the
    # rgb product's settings and set_fixed_exposure the camera's exposure. The stand-ins here do the same, so the test
    # pins the absence of light prims, not an empty session layer: in both passes no prim spec of a stage's session
    # layer is a light, and the lights of each stage are those of its stage file
    from pxr import Sdf, Usd, UsdLux
    write_inputs(tmp_path, monkeypatch)
    types_of = {bool: Sdf.ValueTypeNames.Bool, float: Sdf.ValueTypeNames.Float, str: Sdf.ValueTypeNames.Token}

    def author(kit, path, values, kind=None):
        """values ({name: value}) on the prim at path of kit's stage, in its session layer: a prim of kind when kind
        is given, else an override of the prim there."""
        stage = kit.stage
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            prim = stage.DefinePrim(path, kind) if kind else stage.OverridePrim(path)
            for name, value in values.items():
                prim.CreateAttribute(name, types_of[type(value)]).Set(value)

    for usd, lights in (("inset", ["/World/Lights/Sun"]), ("flat", [])):
        kit = Kit(monkeypatch)
        attach, attach_rgb = A.attach_annotators, A.attach_rgb_product

        def attach_writing_settings(camera_path, resolution=(1920, 1080), kit=kit, attach=attach):
            product, annotators = attach(camera_path, resolution)
            author(kit, product.path, {A.AA_ATTR: A.AA_OFF, A.AA_LIMITED_OPS: False}, "RenderProduct")
            return product, annotators

        def attach_rgb_writing_settings(camera_path, option, label_product, kit=kit, attach_rgb=attach_rgb):
            made = attach_rgb(camera_path, option, label_product)
            author(kit, made[0].path, {A.RENDER_MODE_ATTR: option["render_mode"], A.AA_ATTR: option["aa_op"]},
                   "RenderProduct")
            return made

        def fix_exposure(prim, kit=kit):
            kit.log.append(("exposure", str(prim.GetPath())))
            author(kit, str(prim.GetPath()), A.FIXED_EXPOSURE)

        monkeypatch.setattr(A, "attach_annotators", attach_writing_settings)
        monkeypatch.setattr(A, "attach_rgb_product", attach_rgb_writing_settings)
        monkeypatch.setattr(A, "set_fixed_exposure", fix_exposure)
        assert RF.main(["--usd", usd]) == 0
        assert len(kit.stages) == 2
        for n, stage in enumerate(kit.stages, start=1):
            session = stage.GetSessionLayer()
            written = ["/Render", f"/Render/RP_{n}"] + ([f"/Render/RgbHdr_{n}", "/World", "/World/Cam"]
                                                        if usd == "inset" else [])
            assert spec_paths(session) == sorted(written)              # the products' and the camera's settings
            assert [path for path in spec_paths(session) if "Light" in session.GetPrimAtPath(path).typeName] == []
            assert [str(prim.GetPath()) for prim in stage.TraverseAll()
                    if prim.HasAPI(UsdLux.LightAPI) or "Light" in prim.GetTypeName()] == lights
    for name in ("add_lights", "author_lights", "SUN_PATH", "DOME_PATH", "SUN_INTENSITY", "SUN_ROTATE_XYZ",
                 "DOME_INTENSITY", "look"):
        assert not hasattr(RF, name), name


def test_a_stale_frame_stops_the_run_with_its_key(tmp_path, monkeypatch, capsys):
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch, captures=lambda stage, n: capture(5.0))    # the view never changes
    RF.main([])
    assert capsys.readouterr().out.splitlines()[1:] == ["STOP c000_f0001: the frame equals the previous one"]
    assert kit.log[-6:] == ["update"] * 5 + [("close", 1)]
    assert sorted(os.listdir(tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET)) == ["c000_f0000"]


def test_unequal_captures_stop_the_run_with_their_key(tmp_path, monkeypatch, capsys):
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch, captures=lambda stage, n: capture(float(n)))    # every capture differs
    RF.main([])
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0000: the two captures differ in depth (4 of 24 values)"]
    assert kit.log[-1] == ("close", 1) and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


def test_an_aa_op_other_than_0_stops_the_run_with_the_first_key_of_the_draw(tmp_path, monkeypatch, capsys):
    made = write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch, op=3)
    RF.main([])
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0000: /rtx/post/aa/op reads 3 after reset_render_settings(), not 0"]
    assert kit.log == ["start", ("open_stage", os.path.abspath(made["stage"][FIRST, "inset"])), "update",
                       "reset_render_settings", "effective_render_settings"] + ["update"] * 5 + [("close", 1)]


def test_the_first_stop_line_names_the_first_key(tmp_path, monkeypatch, capsys):
    # the docstring's first STOP line: the warm-up pose of a stage's open is checked for the draw's first record
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    monkeypatch.setattr(A, "set_camera_pose", lambda prim, p: kit.log.append(("pose", p["x"]))
                        or SET_CAMERA_POSE(prim, dict(p, x=p["x"] + 1.0)))       # the camera lands 1 m off
    RF.main([])
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0000: the camera's world transform differs from camera.usd_camera_matrix(pose) by 1.0"]
    assert kit.log[-1] == ("close", 1) and "capture" not in kit.log


def test_a_refused_render_setting_stops_the_run_with_its_key(tmp_path, monkeypatch, capsys):
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch, refuse=3)                       # before the second record's first compared capture
    RF.main([])
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0001: render product /Render/RP_1: omni:rtx:post:aa:op reads 'dlss'"]
    assert kit.log[-1] == ("close", 1)
    assert sorted(os.listdir(tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET)) == ["c000_f0000"]


def test_refused_setting_is_a_stop_and_an_error_is_a_traceback(tmp_path, monkeypatch, capsys):
    # render_frames with stand-ins: require_render_settings refusing the anti-aliasing setting prints
    # "STOP <key>: ..." and exit code 1; a RuntimeError raised inside render_settings prints a traceback, exit code 1
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    monkeypatch.setattr(A, "require_render_settings", REQUIRE_RENDER_SETTINGS)     # isaac_app's own refusal
    monkeypatch.setattr(A, "render_settings", lambda rp: {"carb": AFTER_RESET, "render_product": {
        "path": "/Render/RP", A.AA_ATTR: "dlss", A.AA_LIMITED_OPS: False}})
    assert RF.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out.splitlines()[1:] == [
        "STOP c000_f0000: render product /Render/RP: omni:rtx:post:aa:op reads 'dlss' and omni:rtx:post:aa:limitedOps "
        f"reads False, not 'none' and False, so post anti-aliasing is on; carb settings {AFTER_RESET}"]
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw"
    assert "Traceback" not in captured.err and kit.log[-1] == ("close", 1) and not os.path.exists(raw)
    kit = Kit(monkeypatch)
    monkeypatch.setattr(A, "require_render_settings", REQUIRE_RENDER_SETTINGS)
    monkeypatch.setattr(A, "render_settings", lambda rp: raise_(RuntimeError("an error of pxr")))  # Tf.ErrorException
    assert RF.main([]) == 1
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1 and captured.out.startswith("STARTED after ")     # no STOP line
    assert "Traceback" in captured.err and "RuntimeError: an error of pxr" in captured.err
    assert kit.log[-1] == ("close", 1) and not os.path.exists(raw)


def test_a_failed_open_stops_the_run(tmp_path, monkeypatch, capsys):
    made = write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch, open_ok=False)
    RF.main([])
    path = f"{RF.stage_folder(DATASET, FIRST, 'inset', 'carryover')}/stage.usdc"
    assert capsys.readouterr().out.splitlines()[1:] == [f"STOP: open_stage could not open {path}"]
    assert kit.log == ["start", ("open_stage", os.path.abspath(made["stage"][FIRST, "inset"]))] + ["update"] * 5 + [
        ("close", 1)]


def test_an_exception_prints_its_traceback_and_finishes_with_1(tmp_path, monkeypatch, capsys):
    write_inputs(tmp_path, monkeypatch)

    def broken(stage, n):
        if n == 7:            # the first record's first capture, after three warm-ups of each product
            raise ValueError("annotator broke")
        return seen(stage, n)

    kit = Kit(monkeypatch, captures=broken)
    RF.main([])
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1 and captured.out.startswith("STARTED after ")    # no STOP, no summary
    assert "Traceback" in captured.err and "ValueError: annotator broke" in captured.err
    assert kit.log[-1] == ("close", 1) and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


def test_a_key_folder_that_stops_the_run_stops_it_before_start(tmp_path, monkeypatch):
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    folder = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET / "c000_f0001"
    folder.mkdir(parents=True)
    (folder / "raw.npz").write_bytes(b"")                              # the inset pass's file without meta.json
    with pytest.raises(SystemExit) as stop:
        RF.main([])
    raw = f"{P.ISX_OUT}/m3/carryover/raw/{DATASET}"
    assert str(stop.value).startswith("c000_f0001: ")
    assert str(stop.value).endswith(f"; rename {raw} to {raw}.<YYYYmmdd-HHMM> first")
    assert kit.log == []


def test_unknown_keys_and_draws_stop_the_run_before_start(tmp_path, monkeypatch):
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    with pytest.raises(SystemExit, match="c000_f0007"):
        RF.main(["--keys", "c000_f0001,c000_f0007"])
    with pytest.raises(SystemExit, match="c001_d00"):
        RF.main(["--draws", "c001_d00"])
    assert kit.log == []


# M2 Task 14: the rgb product of the inset pass

def test_inset_record_fields(tmp_path, monkeypatch, capsys):
    # the inset pass writes hdr.npy, the kept capture's HDR of the rgb product (float16 H x W x 4), beside raw.npz, and
    # meta.json gains its sha256, the paths of both render products, the rgb product's option and its settings read
    # back before the kept capture, the frame's exposure (frames.json), the draw's sun (the draw manifest's
    # scene_draw), the stage's calibration (the draw manifest's), the settle record and hdr_repeat (fix round 1), whose
    # pixels outside the tolerance came with fix round 2
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    assert RF.main(["--limit", "2"]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 2 frames (2 repeat-equal)"]
    assert kit.options == [A.RGB_OPTIONS[A.RGB_PRODUCT["option"]]]    # one rgb product of RGB_PRODUCT's option
    records = frames_doc()["frames"]
    for i, key in enumerate(("c000_f0000", "c000_f0001")):
        folder = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET / key
        assert sorted(os.listdir(folder)) == ["hdr.npy", "labels.json", "meta.json", "raw.npz"]
        data = (folder / "hdr.npy").read_bytes()
        stored = np.load(io.BytesIO(data))
        assert stored.dtype == np.float16 and stored.shape == (H, W, 4)
        assert stored.tobytes() == hdr(i + 1.0).tobytes()              # the kept (second) capture's
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert list(meta) == META_FIELDS
        assert meta["hdr_sha256"] == hashlib.sha256(data).hexdigest()
        assert (meta["exposure"], meta["sun"], meta["calibration"]) == (records[i]["exposure"], sun_of(FIRST),
                                                                        CALIBRATION)
        assert meta["products"] == {"label": "/Render/RP_1", "rgb": "/Render/RgbHdr_1"}
        assert meta["rgb_product"] == as_json(rgb_choice())
        assert meta["settings"]["rgb_before_capture"] == {"path": "/Render/RgbHdr_1", "rgb_call": 2 * i + 2}
        assert (meta["repeat_equal"], meta["settle"], meta["hdr_repeat"]) == (
            True, {"captures": 1, "labels": "kept"}, repeated(0, 0.0, 0))


# fix round 1 of M2 Task 14: the label latency after a camera move, and the HDR tolerance

LATENCY_DRAWS = {FIRST: ("c000_f0000", "c000_f0001"), "c000_d01": ("c000_f0005", "c000_f0006", "c000_f0007")}


def test_the_settle_capture_absorbs_the_label_latency(tmp_path, monkeypatch, capsys):
    # from the second draw of an inset session on, the label product's first capture after a camera move shows the
    # previous pose while the rgb product shows the new one: the settle capture takes it, so the inset pass renders
    # every record, each key keeps its own labels, and meta.json's settle.labels is "previous" on the records after a
    # move in the second draw and "kept" on the others (the first draw, and the second draw's first record, which is
    # posed before the warm-ups)
    write_inputs(tmp_path, monkeypatch, draws=LATENCY_DRAWS)
    Kit(monkeypatch, captures=lagging(1))
    assert RF.main([]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 5 frames (5 repeat-equal)"]
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET
    keys = [key for draw_keys in LATENCY_DRAWS.values() for key in draw_keys]
    assert sorted(os.listdir(raw)) == keys
    settled = []
    for i, key in enumerate(keys):
        with np.load(raw / key / "raw.npz") as kept:
            assert kept["depth"].tobytes() == capture(i + 1.0)["depth"].tobytes()       # the camera's own x
        meta = json.loads((raw / key / "meta.json").read_text(encoding="utf-8"))
        settled.append(meta["settle"]["labels"])
        assert meta["settle"]["captures"] == 1 and meta["hdr_repeat"] == repeated(0, 0.0, 0)
    assert settled == ["kept", "kept", "kept", "previous", "previous"]


def test_a_latency_of_two_captures_stops_the_run_with_its_key(tmp_path, monkeypatch, capsys):
    # one settle capture absorbs one capture of latency only: with two, the first compared capture still shows the
    # previous pose, the compared pair differs, and the run stops with the key and the repeat difference, writing no
    # folder of that key
    write_inputs(tmp_path, monkeypatch, draws=LATENCY_DRAWS)
    kit = Kit(monkeypatch, captures=lagging(2))
    assert RF.main([]) == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0006: the two captures differ in depth (4 of 24 values)"]
    assert kit.log[-1] == ("close", 1)
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET
    assert sorted(os.listdir(raw)) == ["c000_f0000", "c000_f0001", "c000_f0005"]


def test_hdr_noise_within_the_tolerance_passes_and_is_recorded(tmp_path, monkeypatch, capsys):
    # two compared HDR captures that differ within numpy.isclose's rtol 0.01 and atol 0.002 pass, and meta.json
    # records the pixels where red, green or blue differs and the largest absolute difference. Captures 7 to 9 are the
    # first record's settle, first and kept capture and 10 to 12 the second record's: here the first compared capture
    # of each carries noise, the second record's beyond atol at 2.0, within 0.002 + 0.01 x 2.015625
    write_inputs(tmp_path, monkeypatch)
    noise = {8: [(0, 0, 0, 2.0 ** -9), (0, 0, 1, -(2.0 ** -10)), (2, 3, 2, 2.0 ** -11)], 11: [(3, 5, 0, 2.0 ** -6)]}
    Kit(monkeypatch, hdrs=lambda stage, n: nudged(camera_x(stage), noise.get(n, ())))
    assert RF.main(["--limit", "2"]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 2 frames (2 repeat-equal)"]
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET
    found = [json.loads((raw / key / "meta.json").read_text(encoding="utf-8"))["hdr_repeat"]
             for key in ("c000_f0000", "c000_f0001")]
    assert found == [repeated(2, 2.0 ** -9, 0), repeated(1, 2.0 ** -6, 0)]
    for x, key in ((1.0, "c000_f0000"), (2.0, "c000_f0001")):       # hdr.npy holds the kept capture, not the first
        assert np.load(raw / key / "hdr.npy").tobytes() == hdr(x).tobytes()


def test_an_hdr_difference_beyond_the_tolerance_stops_the_run_with_its_key(tmp_path, monkeypatch, capsys):
    # the first record's first compared capture differs from the kept one by 2 ** -6 at red 1.0 on one pixel, beyond
    # 0.002 + 0.01 x 1.015625, and by 2 ** -11 on another pixel, within the tolerance: of the 24 pixels the share
    # allows none outside it, so the run stops with the key, the pixels outside, the number allowed and the largest
    # difference, before any key folder is written
    write_inputs(tmp_path, monkeypatch)
    noise = {8: [(1, 2, 0, 2.0 ** -6), (0, 0, 1, 2.0 ** -11)]}
    kit = Kit(monkeypatch, hdrs=lambda stage, n: nudged(camera_x(stage), noise.get(n, ())))
    assert RF.main([]) == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0000: the two captures differ in the HDR on 1 of 24 pixels beyond rtol 0.01 and atol 0.002, more "
        "than the 0 allowed (a share of 0.0001), by at most 0.015625"]
    assert kit.log[-1] == ("close", 1) and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


# fix round 2 of M2 Task 14: the HDR closeness rule as a share of the pixels. The HDR of these runs has 108 x 192
# pixels (TENTH), of which HDR_OUTLIER_SHARE allows 2 outside the tolerance; captures 7 to 9 are the first record's
# settle, first compared and kept capture, and 10 to 12 the second record's

def test_one_outlier_pixel_beyond_the_tolerance_passes_and_is_recorded(tmp_path, monkeypatch, capsys):
    # the full run 3 stopped on one pixel that the path tracer left beyond the tolerance in the two compared HDR
    # captures. Here the first record's first compared capture lies 2 ** -6 from the kept capture's red 1.0 on one
    # pixel, beyond 0.002 + 0.01 x 1.015625: the run renders both records, and meta.json records outside 1
    write_inputs(tmp_path, monkeypatch)
    noise = {8: [(50, 90, 0, 2.0 ** -6)]}
    Kit(monkeypatch, hdrs=lambda stage, n: nudged(camera_x(stage), noise.get(n, ()), TENTH))
    assert RF.main(["--limit", "2"]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == ["rendered 2 frames (2 repeat-equal)"]
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET
    found = [json.loads((raw / key / "meta.json").read_text(encoding="utf-8"))["hdr_repeat"]
             for key in ("c000_f0000", "c000_f0001")]
    assert found == [repeated(1, 2.0 ** -6, 1, 20736), repeated(0, 0.0, 0, 20736)]
    for x, key in ((1.0, "c000_f0000"), (2.0, "c000_f0001")):       # hdr.npy holds the kept capture, not the first
        assert np.load(raw / key / "hdr.npy").tobytes() == hdr(x, TENTH).tobytes()


def test_more_outliers_than_the_share_allows_stop_the_run_with_its_key(tmp_path, monkeypatch, capsys):
    # three pixels of the first record's first compared capture lie beyond the tolerance (red 1.015625, green 0.53125
    # and blue 0.234375 against the kept capture's 1.0, 0.5 and 0.25), where the share allows 2: the run stops with the
    # key, naming the pixels outside, the number allowed and the largest difference, before any key folder is written
    write_inputs(tmp_path, monkeypatch)
    noise = {8: [(50, 90, 0, 2.0 ** -6), (0, 0, 1, 2.0 ** -5), (107, 191, 2, -(2.0 ** -6))]}
    kit = Kit(monkeypatch, hdrs=lambda stage, n: nudged(camera_x(stage), noise.get(n, ()), TENTH))
    assert RF.main([]) == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0000: the two captures differ in the HDR on 3 of 20736 pixels beyond rtol 0.01 and atol 0.002, "
        "more than the 2 allowed (a share of 0.0001), by at most 0.03125"]
    assert kit.log[-1] == ("close", 1) and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


def test_a_stale_rgb_capture_with_a_few_noisy_pixels_stops_the_run_with_its_key(tmp_path, monkeypatch, capsys):
    # every capture of the second record shows the first record's HDR except for the same two noisy pixels beyond the
    # tolerance, while its labels and depth moved on: the kept HDR is close to the previous record's by the share's
    # rule, so the run stops with STALE_RGB (fix round 1's rule, close in every value, let it pass)
    write_inputs(tmp_path, monkeypatch)
    noisy = [(50, 90, 0, 2.0 ** -6), (0, 0, 1, 2.0 ** -5)]
    kit = Kit(monkeypatch, hdrs=lambda stage, n: nudged(1.0, noisy if n >= 10 else (), TENTH))
    assert RF.main(["--limit", "2"]) == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0001: the rgb product's HDR is close to the previous frame's"]
    assert kit.log[-1] == ("close", 1)
    assert sorted(os.listdir(tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET)) == ["c000_f0000"]


def test_an_hdr_value_that_is_not_finite_stops_the_run_whatever_the_share(tmp_path, monkeypatch, capsys):
    # one pixel of the first record's first compared capture is not a number: one pixel lies within the share, but no
    # noise of the path tracer explains it and meta.json's hdr_repeat could not record its difference, so the run
    # stops with the key (a STOP line, not a traceback of paths.json_bytes) before any key folder is written
    write_inputs(tmp_path, monkeypatch)
    noise = {8: [(50, 90, 0, np.nan)]}
    kit = Kit(monkeypatch, hdrs=lambda stage, n: nudged(camera_x(stage), noise.get(n, ()), TENTH))
    assert RF.main([]) == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0000: the two captures differ in the HDR by a value that is not a finite number on 1 of 20736 "
        "pixels"]
    assert kit.log[-1] == ("close", 1) and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")


def test_rgb_choice(tmp_path, monkeypatch):
    # the inset pass renders rgb with isaac_app.RGB_PRODUCT's option and subframe count; an unset or unknown choice
    # stops the inset pass before start(), while the flat pass needs none
    assert RF.rgb_choice() == rgb_choice()
    write_inputs(tmp_path, monkeypatch)
    for bad in (None, {"option": "dlss", "rt_subframes": 1}, {"option": "pathtracing", "rt_subframes": 8}, "x"):
        monkeypatch.setattr(A, "RGB_PRODUCT", bad)
        kit = Kit(monkeypatch)
        with pytest.raises(SystemExit, match="RGB_PRODUCT"):
            RF.main(["--limit", "1"])
        assert kit.log == []
    kit = Kit(monkeypatch)
    assert RF.main(["--usd", "flat", "--limit", "1"]) == 0 and kit.options == []


def test_a_stale_rgb_capture_stops_the_run_with_its_key(tmp_path, monkeypatch, capsys):
    # the kept HDR must not be close to the previous record's, as the kept depth must differ from the previous
    # record's: an rgb product that still shows the previous view stops the run, although the labels and the depth
    # moved on, whether its HDR repeats the previous bytes or only comes close to them in every value (fix round 1:
    # 2 ** -10 from one record to the next, within atol); fix round 2 adds a few noisy pixels
    # (test_a_stale_rgb_capture_with_a_few_noisy_pixels_stops_the_run_with_its_key)
    for case, hdrs in (("equal", lambda stage, n: hdr(1.0)),
                       ("close", lambda stage, n: hdr(1.0 + camera_x(stage) * 2.0 ** -10))):
        write_inputs(tmp_path / case, monkeypatch)
        kit = Kit(monkeypatch, hdrs=hdrs)
        assert RF.main([]) == 1
        assert capsys.readouterr().out.splitlines()[1:] == [
            "STOP c000_f0001: the rgb product's HDR is close to the previous frame's"]
        assert kit.log[-1] == ("close", 1)
        assert sorted(os.listdir(tmp_path / case / "isx" / "m3" / "carryover" / "raw" / DATASET)) == ["c000_f0000"]


def test_a_refused_rgb_setting_stops_the_run_with_its_key(tmp_path, monkeypatch, capsys):
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch, refuse_rgb=4)                                # before the second record's kept capture
    RF.main([])
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0001: rgb product /Render/RgbHdr_1: omni:rtx:rendermode reads 'RealTimePathTracing'"]
    assert kit.log[-1] == ("close", 1) and kit.log[-7] == "rgb settings"
    assert sorted(os.listdir(tmp_path / "isx" / "m3" / "carryover" / "raw" / DATASET)) == ["c000_f0000"]


def test_an_rgb_product_on_the_label_path_stops_the_run_with_the_first_key(tmp_path, monkeypatch, capsys):
    # isaac_app.attach_rgb_product refuses an rgb product that Replicator put on the label product's path; the STOP
    # line names the draw's first record, as the other checks of a stage's open do
    write_inputs(tmp_path, monkeypatch)
    kit = Kit(monkeypatch)
    monkeypatch.setattr(A, "attach_rgb_product", lambda camera_path, option, label: raise_(A.Refusal(
        f"the rgb product was made at {label.path}, the path of the label and depth product")))
    RF.main([])
    assert capsys.readouterr().out.splitlines()[1:] == [
        "STOP c000_f0000: the rgb product was made at /Render/RP_1, the path of the label and depth product"]
    assert kit.log[-1] == ("close", 1) and not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "raw")
