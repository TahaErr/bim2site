"""Launch helper for Isaac Sim 6.2: the licence gate, the launch settings, the camera prim and the annotators.

start() launches Isaac Sim (a SimulationApp) only when the licence record EULA_RECORD holds the user's acceptance,
{"accepted": true} with a non-empty "date" and "quote" (Task 1 wrote it after the user's yes in chat). Without it,
start() raises SystemExit before isaacsim is imported; with it, start() sets OMNI_KIT_ACCEPT_EULA=YES so that Kit does
not ask again. launch_config() gives the plan's launch settings: headless, anti_aliasing 0, 1920 x 1080 and kit_args(),
which puts Kit's cache, data and logs under the portable root D:/isaac/kit, turns off async throttling, multi-tick
rendering and anonymous usage data, and hides the camera gizmos (Isaac Sim 6.2 known issue: they can block RTX sensor
rendering). The script's own command line has no --portable-root, so SimulationApp adds --portable after these
arguments; --portable-root still sets the root (the warm-up launch found Kit's caches in D:/isaac/kit).

Kit applies its own render defaults when a stage is created or opened (the warm-up read /rtx/post/aa/op 3, DLSS,
after start), so a script calls app.reset_render_settings() after that and stops unless effective_render_settings()
reads /rtx/post/aa/op 0. That carb value alone does not decide how the frames are rendered. In smoke runs 1 and 2 it
read 0 after the reset but 3 again once the render product existed, and the rgb edges were anti-aliased. Isaac Sim
6.2 sets post anti-aliasing per render product in USD, through two properties of the API schema
OmniRtxPostDebugSettingsAPI_1 (AA_SCHEMA): omni:rtx:post:aa:op (AA_ATTR, fallback "dlss"), to which Kit maps the carb
setting /rtx/post/aa/op, and omni:rtx:post:aa:limitedOps (AA_LIMITED_OPS, fallback true). While limitedOps is true,
RTX does not honour the op "none" (AA_OFF). Task 9's fix round 2 found this with throwaway probes of smoke_cube's
scene. Probe 1: with the product reading "none" (Kit itself had written it into the root layer from the carb value 0),
the one-pixel ring around the centre box was blended in every capture, 411 or 412 of its 412 pixels differing from
the background. Probe 2 made one change at a time, on the render product or in carb: the carb op 0 before each
capture, limitedOps false, the new denoiser off, DLSS in manual mode at scale 1, a box pixel filter of radius 0.01,
or a sub-pixel filter radius of 0.01. Only limitedOps false gave a clean ring, in each of its four captures (the six
changes together did too). Probe 3: the smoke flow with that one change passed all eight checks.
Isaac's own CameraSensor sets only the op to "none", and only on its render products with a side under 300 pixels.
attach_annotators applies the schema and sets both, the op to "none" and limitedOps to False, on its render product
before it attaches the annotators. It authors them in the session layer, where Replicator defines the render product
and which no other layer overrides. render_settings(render_product) reads the carb values and both product values
back; require_render_settings(render_product) returns that reading and raises Refusal unless the product reads "none"
and False. Scripts call it immediately before every capture they keep or check, and record its reading: the carb
values do not describe the frames (in probe 2, carb read /rtx/post/aa/op 3 after every capture, the clean ones
included).

finish() makes five update() calls before close(); close() passes exit_code on, because Kit's fast shutdown ends the
process with status 0 otherwise. say() prints a line and flushes it at once, and seconds() gives the seconds since a
time.perf_counter() value, rounded to 0.01 s; the Isaac scripts print and time through them.

run_session(run, config) is the session of an Isaac script. It sets TMP and TEMP in os.environ and tempfile.tempdir to
TMP_DIR (D:/isaac/tmp), starts Isaac Sim with start(config) and runs run(app); then finish() ends the session with exit
code 0, or with 1 after a Refusal, which prints one line (stop_line: "STOP <key>: <reason>", or "STOP: <reason>"
without a key), or after any other exception, which prints its traceback. Refusal is the class of the checks that
refuse to go on after start(); it is a RuntimeError, while a RuntimeError of another class (pxr's Tf.ErrorException
included) is an error and gives a traceback. A SystemExit or KeyboardInterrupt raised inside run(app) prints a STOP
line naming it and ends with exit code 1 too (M3 Task 15, M2 minor 83). The licence gate's SystemExit leaves
run_session before run is called and finish is not called.

make_camera and set_camera_pose write camera.py's lens and pose as a UsdGeom.Camera with one xformOp:transform.
attach_annotators makes one render product, turns its post anti-aliasing off (op "none", limitedOps false) and
attaches the four annotators to it: rgb, semantic_segmentation (class labels only), INSTANCE_ANNOTATOR and
distance_to_image_plane. capture steps the renderer once and returns copies of their output keyed by role. Everything
that touches isaacsim, omni, carb or pxr is imported inside the function that uses it, after start(); at import the
module needs only numpy, paths and camera, so the project environment can import it too.

M2 (Task 12) adds a second render product on the same camera for linear colour, while labels and depth stay on M1's
product. attach_rgb_product(camera_path, option, label_product) makes it with Replicator's force_new and the name
RGB_PRODUCT_NAME, refuses it when Replicator hands back the label product's path, authors the option's settings on it
in the session layer and attaches the HdrColor annotator (float16 RGBA); a product whose settings or annotator fail is
destroyed before the error passes on. An option of RGB_OPTIONS gives the post anti-aliasing op and limitedOps, the
render mode and, for path tracing, the samples per pixel, which are also the samples per iteration so that one frame
renders them all, with the denoiser on (an option with "pt_denoiser" False turns it off; the look probe's diagnostic
of its check 2 uses one); every option gets a black background (omni:rtx:background:source:type "color", colour
(0, 0, 0)), so that sky pixels read 0 and the sky can be added in Python. Kit copies carb's /rtx/rendermode onto each
product it makes, and SimulationApp sets it to "RealTimePathTracing", the name REALTIME_MODE gives the real-time
options. set_fixed_exposure(camera_prim) authors the camera's exposure in the session layer: exposure 0, f-stop 1,
time 1, ISO 100, responsivity 1 and auto exposure off (Kit would otherwise copy its carb exposure values onto the
camera). require_rgb_settings(render_product, option) reads the product's settings and its camera's exposure back and
raises Refusal unless they hold the option's values. capture_products steps the renderer once for both products, with
a reset of the DLSS history and of the renderers' accumulation before the step when the option asks for one, and
returns M1's arrays and "hdr". RGB_PRODUCT is the option and subframe count that the probe's first run chose;
probe_look.py and the inset pass use it.

M3 (Task 15) adds attach_view_product(camera_path, resolution, option) for the viewer: a real-time product named
VIEW_PRODUCT_NAME at the viewer's resolution, with the option's settings in the session layer but no black
background (the dome shows), the HdrColor annotator attached, and the product destroyed when anything fails.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback
from collections.abc import Callable

import numpy as np

import camera
import paths

EULA_RECORD = os.path.join(paths.OUT_DIR, "m0", "eula_accepted.json")
TMP_DIR = "D:/isaac/tmp"                         # TMP, TEMP and tempfile.tempdir of an Isaac session (run_session)
INSTANCE_ANNOTATOR = "instance_segmentation"
RENDER_SETTINGS = ("/rtx/rendermode", "/rtx/post/aa/op", "/rtx/post/dlss/execMode")
# the render product's post anti-aliasing, as Isaac Sim 6.2's CameraSensor sets it
# (isaacsim.sensors.experimental.rtx, impl/camera_sensor.py)
AA_SCHEMA = "OmniRtxPostDebugSettingsAPI_1"
AA_ATTR = "omni:rtx:post:aa:op"
AA_OFF = "none"
# the limited-ops flag of the same schema (bool, fallback true), which CameraSensor leaves alone: while it is true,
# RTX does not honour AA_OFF (Task 9 fix round 2, probes 1 to 3; see the module docstring)
AA_LIMITED_OPS = "omni:rtx:post:aa:limitedOps"
# M2 Task 12: the rgb render product (attach_rgb_product). Its settings belong to Kit's RTX schemas
# (omni.usd.schema.render_settings.rtx): the render mode and the background to OmniRtxSettingsCommonAPI_1, the samples
# per pixel and the denoiser to OmniRtxSettingsPtAPI_1, the samples per iteration to OmniRtxSettingsPtAdvancedAPI_1
RESOLUTION = (camera.INTRINSICS["width"], camera.INTRINSICS["height"])     # both render products: 1920 x 1080
RGB_PRODUCT_NAME = "RgbHdr"
VIEW_PRODUCT_NAME = "ViewerRgb"                  # the viewer's real-time product (attach_view_product)
HDR_ANNOTATOR = "HdrColor"
COMMON_SCHEMA = "OmniRtxSettingsCommonAPI_1"
PT_SCHEMA = "OmniRtxSettingsPtAPI_1"
PT_ADVANCED_SCHEMA = "OmniRtxSettingsPtAdvancedAPI_1"
RENDER_MODE_ATTR = "omni:rtx:rendermode"
BACKGROUND_TYPE_ATTR = "omni:rtx:background:source:type"
BACKGROUND_COLOUR_ATTR = "omni:rtx:background:source:color"
PT_SPP_ATTR = "omni:rtx:pt:samplesPerPixel"
PT_ITERATION_ATTR = "omni:rtx:pt:samplesPerIteration"
PT_DENOISER_ATTR = "omni:rtx:pt:denoising:enabled"
REALTIME_MODE = "RealTimePathTracing"          # SimulationApp's carb /rtx/rendermode, which Kit copies onto products
# the camera's fixed exposure (set_fixed_exposure): UsdGeom.Camera's exposure attributes and the auto exposure switch of
# OmniRtxCameraAutoExposureAPI_1
AUTO_EXPOSURE_SCHEMA = "OmniRtxCameraAutoExposureAPI_1"
FIXED_EXPOSURE = {"exposure": 0.0, "exposure:fStop": 1.0, "exposure:time": 1.0, "exposure:iso": 100.0,
                  "exposure:responsivity": 1.0, "omni:rtx:autoExposure:enabled": False}
DLSS_RESET = "/rtx-transient/post/dlss/forceParamReset"    # carb: a one-shot reset of the DLSS history
# the rgb options of the look probe (probe_look.py, check 1), with the subframe counts it tries for each and whether
# capture_products resets before each step both the DLSS history and Kit's renderer accumulation (dlss_reset, whose
# name tells only the first)
RGB_OPTIONS = {
    "realtime": {"render_mode": REALTIME_MODE, "aa_op": AA_OFF, "limited_ops": False, "pt_spp": None,
                 "rt_subframes": (1, 8, 32), "dlss_reset": False},
    "dlaa": {"render_mode": REALTIME_MODE, "aa_op": "rtxaa", "limited_ops": False, "pt_spp": None,
             "rt_subframes": (8,), "dlss_reset": True},
    "pathtracing": {"render_mode": "PathTracing", "aa_op": AA_OFF, "limited_ops": False, "pt_spp": 64,
                    "rt_subframes": (1,), "dlss_reset": True},
}
# the option and subframe count that the look probe's first run chose, {"option": name, "rt_subframes": n}: the lowest
# grain among the options whose label and depth arrays stayed equal and that took at most 30 s per capture. Probe run 1
# (D:/isaac/out/m2/probe/look_run_1/report.json, 7 Dec 2026): path tracing 3.91 levels at 0.31 s per capture, DLAA 4.40
# at 0.26 s, the real-time product 29.26 to 29.44 at 0.08 to 0.69 s; every option kept the label and depth arrays equal.
# Run 1's record hashes an earlier probe_look.py (sha256 63d6d48bc872b6b8...); the run whose record hashes this
# probe_look.py (db6c609c92c55ebe...) is run 3 (D:/isaac/out/m2/probe/look_run_3/report.json, 7 Dec 2026), which took
# checks 2 to 8 with this product and did not run check 1 again
RGB_PRODUCT: dict | None = {"option": "pathtracing", "rt_subframes": 1}


def eula_accepted(path: str | None = None) -> bool:
    """True only when the licence record at path (EULA_RECORD when None) holds {"accepted": true} with a "date" and a
    "quote" that are non-empty strings (not blank); False for a missing record, a record that is not valid JSON and
    any other content. The record is read through paths.read_json."""
    try:
        record = paths.read_json(EULA_RECORD if path is None else path)
    except (FileNotFoundError, ValueError):
        return False
    return (isinstance(record, dict) and record.get("accepted") is True
            and all(isinstance(record.get(key), str) and record[key].strip() != "" for key in ("date", "quote")))


def kit_args(portable_root: str = paths.KIT_ROOT) -> list[str]:
    """The extra Kit arguments of the Global Constraints, in their order: the portable root, then the four settings."""
    return ["--portable-root", portable_root,
            "--/exts/isaacsim.core.throttling/enable_async=false",
            "--/rtx/hydra/supportMultiTickRate=false",
            "--/telemetry/enableAnonymousData=false",
            "--/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible=false"]


def launch_config(width: int = 1920, height: int = 1080, **over) -> dict:
    """SimulationApp's launch config: headless, anti_aliasing 0 (disabled), width x height and kit_args(); over adds
    or replaces keys (for example extra_args, renderer, minimal_shading_mode)."""
    return {"headless": True, "anti_aliasing": 0, "width": width, "height": height, "extra_args": kit_args(), **over}


def start(config: dict | None = None):
    """A SimulationApp launched with config (launch_config() when None). SystemExit, before isaacsim is imported,
    when eula_accepted() is false; otherwise OMNI_KIT_ACCEPT_EULA is set to YES first."""
    if not eula_accepted():
        raise SystemExit(f"the NVIDIA licence is not accepted: {paths.shown(EULA_RECORD)} must hold "
                         '{"accepted": true} with a non-empty "date" and "quote"; Isaac Sim was not started')
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    from isaacsim import SimulationApp
    return SimulationApp(launch_config() if config is None else config)


def finish(app, updates: int = 5, exit_code: int = 0) -> None:
    """updates app.update() calls, then app.close(exit_code=exit_code). Under Kit's fast shutdown (the default)
    close() ends the process, with exit_code as its status."""
    for _ in range(updates):
        app.update()
    app.close(exit_code=exit_code)


def say(text: str) -> None:
    """Print text as one line and flush it at once (print with flush=True)."""
    print(text, flush=True)


def seconds(began: float) -> float:
    """The seconds since began, a time.perf_counter() value, rounded to 0.01 s."""
    return round(time.perf_counter() - began, 2)


class Refusal(RuntimeError):
    """A check after start() refused to go on: run_session prints stop_line(key, reason) and finishes with exit code
    1. key is the record that the check belongs to, None for a check of no record."""

    def __init__(self, reason: str, key: str | None = None):
        super().__init__(reason)
        self.reason, self.key = reason, key


def stop_line(key: str | None, reason: str) -> str:
    """The line printed for a refusal after start(): "STOP <key>: <reason>", or "STOP: <reason>" without a key."""
    return f"STOP: {reason}" if key is None else f"STOP {key}: {reason}"


def run_session(run: Callable[[object], None], config: dict | None = None) -> int:
    """The exit code of an Isaac session that runs run(app). TMP and TEMP in os.environ and tempfile.tempdir are set to
    TMP_DIR, and app = start(config) is called before the try block, so that the licence gate's SystemExit passes on
    and finish is not called. In the try block run(app) runs; a Refusal prints stop_line(refusal.key, refusal.reason),
    a SystemExit or KeyboardInterrupt raised inside run(app) a STOP line naming it (M2 minor 83), and any other
    Exception its traceback; finish(app, exit_code=...) is always called, with 0 when run(app) returned and 1
    otherwise. Under Kit's fast shutdown finish ends the process, so run_session returns only when finish is a
    stand-in, and run(app) writes every record of the run itself."""
    os.environ["TMP"] = os.environ["TEMP"] = TMP_DIR
    tempfile.tempdir = TMP_DIR
    app = start(config)
    exit_code = 1
    try:
        run(app)
        exit_code = 0
    except Refusal as refusal:
        say(stop_line(refusal.key, refusal.reason))
    except (SystemExit, KeyboardInterrupt) as stop:
        say(stop_line(None, f"{type(stop).__name__} inside the run" + (f": {stop}" if str(stop) else "")))
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        finish(app, exit_code=exit_code)
    return exit_code


def effective_render_settings() -> dict:
    """The carb.settings values now in force of /rtx/rendermode, /rtx/post/aa/op and /rtx/post/dlss/execMode."""
    import carb.settings
    settings = carb.settings.get_settings()
    return {key: settings.get(key) for key in RENDER_SETTINGS}


def make_camera(stage, path: str = "/World/Cam"):
    """A UsdGeom.Camera defined at path on stage with every value of camera.usd_lens() (clippingRange as Gf.Vec2f)."""
    from pxr import Gf, UsdGeom
    cam = UsdGeom.Camera.Define(stage, path)
    for name, value in camera.usd_lens().items():
        cam.GetPrim().GetAttribute(name).Set(Gf.Vec2f(*value) if name == "clippingRange" else value)
    return cam


def set_camera_pose(prim, pose: dict) -> None:
    """Put the camera prim at pose {x, y, z, yaw_deg, pitch_deg, roll_deg}: its transform stack becomes one
    xformOp:transform holding camera.usd_camera_matrix(pose) as a Gf.Matrix4d (a later call replaces it)."""
    from pxr import Gf, UsdGeom
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(camera.usd_camera_matrix(pose).tolist()))


def _annotator_names() -> dict:
    """{role: (annotator name, init params)}; INSTANCE_ANNOTATOR is read at call time."""
    return {"rgba": ("rgb", None),
            "sem": ("semantic_segmentation", {"colorize": False, "semanticTypes": ["class"]}),
            "inst": (INSTANCE_ANNOTATOR, {"colorize": False}),
            "depth": ("distance_to_image_plane", None)}


def _usd_stage():
    """The stage of Kit's USD context, where Replicator puts its render products."""
    import omni.usd
    return omni.usd.get_context().get_stage()


def _author(stage, path, schemas: tuple, values: dict, what: str) -> None:
    """Author values ({attribute name: value}) on the prim at path of stage, in the session layer: each schema of
    schemas that the prim does not have yet is applied first, then every value is set in its order; the edit target is
    put back afterwards. what names the prim in errors: RuntimeError "no <what> prim at <path>" when the prim is
    missing, and RuntimeError naming what, the path and each attribute whose Set returned False."""
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError(f"no {what} prim at {path}")
    target = stage.GetEditTarget()
    stage.SetEditTarget(stage.GetSessionLayer())
    try:
        applied = prim.GetAppliedSchemas()
        for schema in schemas:
            if schema not in applied:
                prim.ApplyAPI(schema)
        refused = [(name, value) for name, value in values.items() if not prim.GetAttribute(name).Set(value)]
    finally:
        stage.SetEditTarget(target)
    if refused:
        raise RuntimeError(f"{what} {path}: "
                           + "; ".join(f"{name} could not be set to {value!r}" for name, value in refused))


def _post_aa_off(render_product) -> None:
    """Turn post anti-aliasing off on the render product's prim, in the session layer: AA_SCHEMA is applied when it is
    not, AA_ATTR is set to AA_OFF and AA_LIMITED_OPS to False; the edit target is put back afterwards. RuntimeError
    naming the path when the prim is missing, or naming the path and each property whose Set returned False."""
    _author(_usd_stage(), render_product.path, (AA_SCHEMA,), {AA_ATTR: AA_OFF, AA_LIMITED_OPS: False},
            "render product")


def attach_annotators(camera_path: str, resolution: tuple = (1920, 1080)):
    """(render product, {role: annotator}): one render product of the camera at camera_path with resolution (width,
    height), with post anti-aliasing turned off on its prim (AA_SCHEMA applied, AA_ATTR set to AA_OFF and
    AA_LIMITED_OPS to False, in the session layer), and then, attached to it, the annotators rgb ("rgba"),
    semantic_segmentation with {"colorize": False, "semanticTypes": ["class"]} ("sem"), INSTANCE_ANNOTATOR with
    {"colorize": False} ("inst") and distance_to_image_plane ("depth"). RuntimeError, before any annotator is attached,
    when the render product has no prim or AA_ATTR or AA_LIMITED_OPS cannot be set."""
    import omni.replicator.core as rep
    render_product = rep.create.render_product(camera_path, resolution)
    _post_aa_off(render_product)
    annotators = {}
    for role, (name, params) in _annotator_names().items():
        annotator = rep.AnnotatorRegistry.get_annotator(name, init_params=params)
        annotator.attach(render_product)
        annotators[role] = annotator
    return render_product, annotators


def render_settings(render_product) -> dict:
    """{"carb": effective_render_settings(), "render_product": {"path": the render product's path, AA_ATTR and
    AA_LIMITED_OPS: the values read back from its prim (None when the prim or the property is missing)}}."""
    prim = _usd_stage().GetPrimAtPath(render_product.path)
    values = {name: prim.GetAttribute(name).Get() if prim.IsValid() else None for name in (AA_ATTR, AA_LIMITED_OPS)}
    return {"carb": effective_render_settings(), "render_product": {"path": str(render_product.path), **values}}


def require_render_settings(render_product) -> dict:
    """render_settings(render_product) when the render product reads AA_ATTR AA_OFF and AA_LIMITED_OPS False;
    otherwise Refusal (key None) naming its path and the values read (None for a value that is missing). An error
    raised while reading passes unchanged. Scripts call it immediately before every capture that they keep or
    check."""
    reading = render_settings(render_product)
    product = reading["render_product"]
    if product[AA_ATTR] != AA_OFF or product[AA_LIMITED_OPS] is not False:
        raise Refusal(f"render product {product['path']}: {AA_ATTR} reads {product[AA_ATTR]!r} and "
                      f"{AA_LIMITED_OPS} reads {product[AA_LIMITED_OPS]!r}, not {AA_OFF!r} and False, so post "
                      f"anti-aliasing is on; carb settings {reading['carb']}")
    return reading


def capture(annotators: dict, rt_subframes: int = 1) -> dict:
    """One renderer step, rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True), and
    copies of the annotators' output: {"rgba": (H, W, 4) uint8, "sem": (uint32 ids (H, W), idToLabels), "inst":
    (uint32 ids (H, W), idToLabels), "depth": (H, W) float32}, keyed by role whatever INSTANCE_ANNOTATOR is.
    RuntimeError naming each annotator's shape and type when one of them returns anything else."""
    import omni.replicator.core as rep
    rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
    return _label_arrays(annotators)


def _label_arrays(annotators: dict) -> dict:
    """Copies of the output of the four annotators of attach_annotators, keyed by role, as capture returns them;
    RuntimeError naming each annotator's shape and type when one of them returns anything else."""
    raw = {role: annotators[role].get_data(do_array_copy=True) for role in ("rgba", "sem", "inst", "depth")}
    arrays = {role: np.asarray(value.get("data") if isinstance(value, dict) else value) for role, value in raw.items()}
    maps = {role: raw[role].get("info", {}).get("idToLabels") if isinstance(raw[role], dict) else None
            for role in ("sem", "inst")}
    rgba, size = arrays["rgba"], arrays["rgba"].shape[:2]
    if not (rgba.ndim == 3 and rgba.shape[2] == 4 and rgba.dtype == np.uint8
            and all(arrays[role].shape == size and arrays[role].dtype == kind
                    for role, kind in (("sem", np.uint32), ("inst", np.uint32), ("depth", np.float32)))
            and all(isinstance(m, dict) for m in maps.values())):
        names = {role: name for role, (name, _) in _annotator_names().items()}
        found = ", ".join(f"{names[role]} {a.shape} {a.dtype}" for role, a in arrays.items())
        raise RuntimeError(f"unexpected annotator output: {found}; idToLabels of type "
                           f"{type(maps['sem']).__name__} and {type(maps['inst']).__name__}; expected (H, W, 4) "
                           "uint8, (H, W) uint32 and (H, W) uint32 with idToLabels dicts, and (H, W) float32")
    return {"rgba": rgba, "sem": (arrays["sem"], dict(maps["sem"])), "inst": (arrays["inst"], dict(maps["inst"])),
            "depth": arrays["depth"]}


def _rgb_schemas(option: dict) -> tuple:
    """The RTX schemas that hold option's settings on the rgb product."""
    return (AA_SCHEMA, COMMON_SCHEMA) + ((PT_SCHEMA, PT_ADVANCED_SCHEMA) if option["pt_spp"] is not None else ())


def _rgb_values(option: dict) -> dict:
    """{attribute: value} of the rgb product for option: AA_ATTR, AA_LIMITED_OPS and RENDER_MODE_ATTR as option gives
    them, the black background (BACKGROUND_TYPE_ATTR "color", BACKGROUND_COLOUR_ATTR (0, 0, 0)) and, when option has
    pt_spp, PT_SPP_ATTR and PT_ITERATION_ATTR pt_spp and PT_DENOISER_ATTR the bool option["pt_denoiser"], True when
    the option has no such key (no option of RGB_OPTIONS has it; the look probe's diagnostic of its check 2 sets it
    False)."""
    values = {AA_ATTR: option["aa_op"], AA_LIMITED_OPS: option["limited_ops"], RENDER_MODE_ATTR: option["render_mode"],
              BACKGROUND_TYPE_ATTR: "color", BACKGROUND_COLOUR_ATTR: (0.0, 0.0, 0.0)}
    if option["pt_spp"] is not None:
        values.update({PT_SPP_ATTR: option["pt_spp"], PT_ITERATION_ATTR: option["pt_spp"],
                       PT_DENOISER_ATTR: bool(option.get("pt_denoiser", True))})
    return values


def attach_rgb_product(camera_path: str, option: dict, label_product) -> tuple:
    """(render product, HdrColor annotator, {"label": label_product's path, "rgb": the new product's path}): a second
    render product of the camera at camera_path, made after the label and depth product label_product with
    rep.create.render_product(camera_path, RESOLUTION, force_new=True, name=RGB_PRODUCT_NAME). Refusal, before
    anything is authored, when its path is the label product's (that product is left as it is). Then option's settings
    (_rgb_values, one of RGB_OPTIONS) are authored on it in the session layer, the schemas that hold them applied first
    when missing, and the HDR_ANNOTATOR annotator is attached to it. RuntimeError, before the annotator is attached,
    when a setting cannot be set. When authoring or attaching fails, the new product is destroyed (Replicator's
    HydraTexture.destroy) before the error passes on, so that no half-made product stays behind and renders."""
    import omni.replicator.core as rep
    render_product = rep.create.render_product(camera_path, RESOLUTION, force_new=True, name=RGB_PRODUCT_NAME)
    product_paths = {"label": str(label_product.path), "rgb": str(render_product.path)}
    if product_paths["rgb"] == product_paths["label"]:
        raise Refusal(f"the rgb product was made at {product_paths['rgb']}, the path of the label and depth product")
    try:
        _author(_usd_stage(), render_product.path, _rgb_schemas(option), _rgb_values(option), "render product")
        annotator = rep.AnnotatorRegistry.get_annotator(HDR_ANNOTATOR)
        annotator.attach(render_product)
    except Exception:
        render_product.destroy()
        raise
    return render_product, annotator, product_paths


def attach_view_product(camera_path: str, resolution: tuple, option: dict) -> tuple:
    """(render product, HdrColor annotator) of the viewer (M3 Task 15): a render product of the camera at camera_path
    made with rep.create.render_product(camera_path, resolution, force_new=True, name=VIEW_PRODUCT_NAME), option's
    settings (_rgb_values of one of RGB_OPTIONS, without the black background, so that the dome shows) authored on it
    in the session layer with their schemas applied first when missing, and the HDR_ANNOTATOR annotator attached.
    When authoring or attaching fails, the product is destroyed before the error passes on, as attach_rgb_product
    does."""
    import omni.replicator.core as rep
    render_product = rep.create.render_product(camera_path, resolution, force_new=True, name=VIEW_PRODUCT_NAME)
    values = {name: value for name, value in _rgb_values(option).items()
              if name not in (BACKGROUND_TYPE_ATTR, BACKGROUND_COLOUR_ATTR)}
    try:
        _author(_usd_stage(), render_product.path, _rgb_schemas(option), values, "render product")
        annotator = rep.AnnotatorRegistry.get_annotator(HDR_ANNOTATOR)
        annotator.attach(render_product)
    except Exception:
        render_product.destroy()
        raise
    return render_product, annotator


def set_fixed_exposure(camera_prim) -> None:
    """Author FIXED_EXPOSURE on the camera prim in the session layer (exposure 0, f-stop 1, time 1, ISO 100,
    responsivity 1, auto exposure off), with AUTO_EXPOSURE_SCHEMA applied first when missing. RuntimeError naming the
    camera's path when the prim is missing or a value cannot be set."""
    _author(camera_prim.GetStage(), camera_prim.GetPath(), (AUTO_EXPOSURE_SCHEMA,), FIXED_EXPOSURE, "camera")


def _plain(prim, name: str):
    """The value of prim's attribute name as plain Python (str, bool, int, float, or a tuple of floats for a vector
    such as Gf.Vec3f); None when the prim is missing or invalid or the attribute has no value."""
    if prim is None or not prim.IsValid():
        return None
    value = prim.GetAttribute(name).Get()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return tuple(float(part) for part in value)
    except TypeError:
        return str(value)


def require_rgb_settings(render_product, option: dict) -> dict:
    """The reading of the rgb product's settings and of its camera's exposure, {"path": the product's path,
    "render_product": {attribute: value read} for _rgb_values(option), "camera": {"path": the camera that the product's
    camera relationship targets, attribute: value read for FIXED_EXPOSURE}}, with values as plain Python (None when
    missing). Refusal (key None) naming the product's path and each attribute that does not read its value. Scripts
    call it immediately before every capture of the rgb product that they keep or check."""
    stage = _usd_stage()
    prim = stage.GetPrimAtPath(render_product.path)
    expected = _rgb_values(option)
    product = {name: _plain(prim, name) for name in expected}
    targets = prim.GetRelationship("camera").GetTargets() if prim.IsValid() else []
    camera_path = str(targets[0]) if targets else None
    camera_prim = stage.GetPrimAtPath(camera_path) if camera_path else None
    exposure = {name: _plain(camera_prim, name) for name in FIXED_EXPOSURE}
    reading = {"path": str(render_product.path), "render_product": product,
               "camera": {"path": camera_path, **exposure}}
    found = {**product, **exposure}                    # the product's and the camera's attribute names differ
    wrong = [f"{name} reads {found[name]!r}, not {want!r}" for name, want in {**expected, **FIXED_EXPOSURE}.items()
             if found[name] != want or isinstance(found[name], bool) != isinstance(want, bool)]
    if wrong:
        raise Refusal(f"rgb product {reading['path']} (camera {camera_path}): " + "; ".join(wrong))
    return reading


def _reset_history() -> None:
    """Reset the DLSS history (carb DLSS_RESET, a one-shot switch) and the accumulation of Kit's renderers
    (UsdContext.reset_renderer_accumulation), so that the next frames do not depend on the frames before."""
    import carb.settings
    import omni.usd
    carb.settings.get_settings().set(DLSS_RESET, True)
    omni.usd.get_context().reset_renderer_accumulation()


def capture_products(label_annotators: dict, rgb_annotator, rt_subframes: int, dlss_reset: bool) -> dict:
    """One renderer step for both products, rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0,
    wait_for_render=True), after _reset_history() when dlss_reset is true (it resets the DLSS history and Kit's
    renderer accumulation both, whatever its name says), and copies of the annotators' output:
    capture's arrays of the label annotators (attach_annotators') and "hdr", rgb_annotator's HdrColor as float16 (H, W,
    4) of the label product's height and width. RuntimeError when an annotator returns anything else, naming HdrColor's
    shape and type for the HDR."""
    import omni.replicator.core as rep
    if dlss_reset:
        _reset_history()
    rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
    arrays = _label_arrays(label_annotators)
    raw = rgb_annotator.get_data(do_array_copy=True)
    hdr = np.asarray(raw.get("data") if isinstance(raw, dict) else raw)
    if not (hdr.ndim == 3 and hdr.shape[2] == 4 and hdr.dtype == np.float16 and hdr.shape[:2] == arrays["depth"].shape):
        raise RuntimeError(f"unexpected {HDR_ANNOTATOR} output {hdr.shape} {hdr.dtype}; expected (H, W, 4) float16 "
                           f"with the label product's (H, W) {arrays['depth'].shape}")
    return {**arrays, "hdr": hdr}
