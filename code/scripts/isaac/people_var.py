"""Realistic people (M5 Task 9, design 5.9): NVIDIA's human characters posed into the browser workers' boxes.

The characters are used unchanged: their licence forbids modifying them and making derived works, and the user chose
on 13 December 2026 to pose them through a layer of M5's own. A character is referenced as it is,
posed by joint rotations in a SkelAnimation without time samples, placed by a transform and labelled by overrides; the
skinned points of the box check live in memory only, and no geometry derived from a character is ever written.

intake(src_dir, name, adds=None) reads the character in the folder src_dir, whose name is name (a plain name that
m5_paths.check_name accepts; the downloaded ones lie in m5_folder("assets", "people", name)), and returns its record
(CHARACTER_FORMAT); it writes nothing. The folder holds one USD layer at its top. m5_assets.check_local refuses a
reference to the network or to a missing file with the reference named (Review Focus 2), and every file that the layer
refers to must lie in the folder (Isaac's core MDL modules, m5_assets.RENDERER_MDL, aside); the record holds each
file's path, size and sha256. The character is then composed as the people layer composes it, its default prim
referenced at /Person/Character of a stage in memory, and it must hold one SkelRoot with one Skeleton that skins every
gprim under the default prim, each gprim a Mesh with static points, no instance and no semantic attribute or schema
anywhere (a label of the character's own would join the worker label). The skeleton's joints must list parents before
children, its rest transforms (restTransforms, or the local transforms of bindTransforms when none are authored) must
decompose into translations, rotations and positive uniform scales, and its joints must name the roles of ROLE_STEMS
on each side: the hip (upper leg), knee (lower leg), ankle, toe, shoulder (upper arm), elbow (lower arm) and wrist
joints, each a descendant of the one before (toe of ankle). A joint's name is read from the last part of its path
without a namespace ("mixamorig:") or the prefix CC_Base_: a side before it (L_, Left) or after it (_l), then the stem,
compared in lower case without separators; where several joints of one side match a role, the stem first in its
ROLE_STEMS entry wins and two joints of that stem are refused. The frame: up is the layer's upAxis (it must point from
the ankles to the shoulders within AXIS_TOL_DEG), left the direction from the right hip and shoulder to the left ones
snapped to the nearest axis across up (within AXIS_TOL_DEG), and forward = left x up, which both toes must point along
from their ankles. "axes" holds the rows forward, left and up in the character's coordinates: item = metersPerUnit x
axes @ character point gives the item frame's (u, v, z) in metres, u the facing, v across with the left side at +v,
z up. The height of the rest pose in metres must lie in HEIGHT_M (a check of metersPerUnit). "helmet" and "vest" list
the prim paths whose names hold HELMET_WORDS or VEST_WORDS, for the record only: a name tells neither that a model
wears a part (a helmet inside a body mesh lists nothing) nor that it lacks one (a material so named lists a path).

The added gear (design 5.9: M3's helmet and vest are added as separate meshes of M5's own, placed at the posed head
and torso joints, when a model has none). adds states which parts of GEAR_PARTS the people layer adds to the model,
as the controller's ruling names them, and the record keeps it as "adds", a list in GEAR_PARTS order ([] for a model
that wears both); None, the default, leaves it unstated, and pose, fit_item and fit_rate refuse such a record, so that
no fit and no layer is made before the statement. A str, another part or a part named twice is refused. The "helmet"
part is M3's helmet shell with its brim (the figure's key side.spec["helmet"]); the "vest" part is M3's vest
(side.spec["vest"]) with its two bands (BAND_KEY). A model that gets the helmet needs one joint without a side whose
stem is in HEAD_STEMS, the role "head" of "roles" (recorded whenever the skeleton names exactly one).

pose(character, joints, box, shrink=(1.0, 1.0)) poses a character to figures.standing_joints' targets joints in the
item frame and the item's box (site_models.item_bounds), with the depth and width factors shrink = (fu, fv) against the
height scale: the hip, knee, shoulder and elbow joints turn by the least rotation that brings their bone (to the knee,
ankle, elbow and wrist joint) along the target bone's direction (hip to knee, knee to ankle, shoulder to elbow and elbow
to wrist), taken into the skeleton's space through the inverse of the depth and width factors; the ankle joints keep
the world orientation of the rest pose, so the feet stay flat and forward; every other joint keeps its rest rotation.
The rotations are stored as float32 quaternions (w, x, y, z), and usd-core's UsdSkel skins the character with them in
memory. The height scale sz brings the posed figure's lowest point to the box's bottom and its highest point to the
box's top (the helmet's top of a model that wears one), or, for a model that gets M3's helmet, to CROWN_GAP under the
box's top, where M3's figure has its crown under the helmet whose top is the box's top; the item scale is (fu sz,
fv sz, sz); and the mean of the posed ankle joints sits at the mean of the target ankles across the floor. The record
must state its adds. The return holds the joints, the rest translations and scales, the rotations, "shrink",
"scale", "item_from_character" (the 4 x 4 matrix in USD's row-vector convention that takes the character's
coordinates to the item frame), "anchor", "points" ({mesh path under the default prim: (n, 3) float64 item-frame
points}), "joint_positions" ({role: item-frame point}), "top" and "bottom".

fit_item(item, side, seeds, characters) fits a browser worker (kind "worker"; M3's added kinds are never drawn): its
pose, arms and targets from figures.standing_arms and figures.standing_joints with seeds["geometry"] and
seeds["clutter"], the models tried in model_order; every character must state its adds. A model that gets gear
carries M3's parts of the item's own figure (figures.figure), moved and never scaled: the helmet across the floor
until its axis, the crown target's u and v, passes through the posed head joint, its top kept at the box's top; the
vest and its bands by the posed shoulder joints' midpoint less the target shoulders' midpoint (M3's neck, at the top
of M3's vest). A model is posed first with shrink (1, 1); while a skinned point or a point of its gear lies more than
BOX_TOL_M outside item_bounds (site_models.box_excess), the factors that bring those points across the floor inside
the box about the anchor are taken, floored to 1e-4 and held within SHRINK, and the model is posed again (its gear
follows the posed joints), SHRINK_TRIES times at most. BOX_TOL_M is the user's 5 cm since 13 Dec 2026 (it was
1 mm before): a pose within it is kept and its excess recorded, and the tolerance leaves pose's height scale alone,
so the helmet's top still meets the box's top. The first model that fits is kept; when none does, the item keeps
M3's figure, and the fallback is recorded with its tries. The record (JSON values only): "item", "kind", "path"
(the figure Xform, site_usd.item_path), "person" (its sibling PERSON_NAME), "gear_path" (its sibling GEAR_NAME),
"pose", "side", "z0", "floor_top" (z0 less the box's bottom), "box", "order", "tries" [{"model", "shrink",
"excess_m"}], "model" (a name, or None), "fallback", "scale", "shrink", "excess_m" (the kept pose's, or the least of
the tries), "transform" (character to world, row-vector convention: the item frame's yaw and floor as shapes.to_world
takes it after item_from_character), "animation" {"joints", "translations", "rotations", "scales"}, "character"
{"name", "usd", "default_prim", "skeleton", "meshes", "files"}, "adds" (the kept model's) and "gear" [{"part", "key",
"offset" (item frame), "world_offset", "site_points", "site_bounds" (the count and the [min, max] corners of the
float32 world points of the item's figure mesh of that key, as shapes.to_world gives them and site_usd writes them)}]
([] for a model that gets none). For a fallback "model", "scale", "shrink", "transform", "animation", "character",
"adds" and "gear" are None.

model_order(item_id, seeds, names) is the seeded order of the models: Fisher and Yates over the sorted names from
the end, swapping place i with jsnum.integer(rng, 0, i + 1) of rng = mulberry32(seed_for(seed_for(seed_for(seed_for(
seeds["geometry"], SEED_KEY), seeds["clutter"]), item_id), ORDER_KEY)).

write_layer(out_path, built, fits) writes the people layer of a draw as the new .usda file out_path (text, LF) from
m5_stages.load_built's built and fit_item's records, and returns its record. Every fit must be of a browser worker of
the draw's site.json, once, with its site item's side and z0. For each fitted item, in id order, the layer holds an
over of the figure Xform with visibility "invisible"; an Xform at the sibling path "person" with the fit's transform as
xformOp:transform; under it CHARACTER_NAME, a prim that references the character's file at its default prim (an
absolute local path), and ANIMATION_NAME, a SkelAnimation with the fit's joints, translations, rotations and scales as
default values (no time samples), bound by an over of the referenced Skeleton (skel:animationSource); and an over of
every referenced mesh that labels it "worker" (scene_usd.apply_class_label). A fitted item with gear also gets an
Xform at the sibling path "gear_path" without a transform, holding for each gear entry a copy (Sdf.CopySpec) of the
item's site mesh <key>_v<wear> from the build's site layer (built["site"]["usd"]): M3's faces, normals, st, label
"worker", cmp attributes and material binding as site_usd wrote them, its points moved by the entry's world offset
and its extent made again. That site mesh must be one of the item's site.json meshes and hold the count and, within
GEAR_TOL_M, the bounds of the fit's record of it. A fallback item gets nothing, so it keeps M3's figure. The layer
holds no sublayer, no flavour's content and no geometry derived from a character (the gear's is M3's), so the same
layer serves the inset and the flat stage; each character's files must still have the sha256 of their intake. The
record: {"format", "draw", "layer" {"path", "sha256", "bytes"}, "path_value" {mesh path: item id + 1}, "hidden" (the
figure Xforms), "people" [{"item", "model", "person", "pose", "scale", "shrink", "transform", "usd", "meshes" (the
character's meshes, then its gear's), "gear" (its gear's meshes)}], "kept" (the fallback items), "counts" {"fitted",
"kept", "meshes", "gear"}, "code", "versions"}.

fit_rate(plan_name, characters, draws=None) fits every browser worker of the plan's draws (or of the draw keys
draws) before any render: the plan through m5_stages.read_plan, each draw's layout by clutter.page_layout under the
effective states of draw_usd._effective, as m5_stages builds the draw's site layer; every character must state its
adds. It returns {"format", "plan", "plan_sha256", "dataset", "characters" [{"name", "usd", "sha256", "adds"}],
"items" [{"draw", "item", "pose", "model", "scale", "shrink", "excess_m", "fallback", "order", "tries"}], "total",
"fitted", "fallback", "rate", "by_model", "report_below" (FIT_REPORT_BELOW), "goes_to_user" (rate under it: whether to
relax BOX_TOL_M for people goes to the user), "box_tol_m", "shrink", "seconds", "code", "versions"}; it writes
nothing.

The module reads through paths.check_allowed (paths.read_bytes, os.listdir, Usd.Stage.Open, and Sdf.Layer.FindOrOpen
for the site layer whose meshes the gear copies; each character file passes the guard before a stage composes it) and
writes only the layer through paths.check_writable (paths.make_folder, paths.write_new). It runs in the project
environment (usd-core) or in a Python started with -I with scripts/isaac on sys.path, as downloaded files are read; it
loads nothing of Isaac Sim.
"""
from __future__ import annotations

import importlib.metadata
import math
import os
import platform
import re
import time

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

import clutter
import draw_usd
import figures
import jsnum
import m5_assets
import m5_paths
import m5_stages
import paths
import scene_pkg
import scene_usd
import shapes
import site_extra
import site_models
import site_usd

BOX_TOL_M = 0.05                               # m: a point may lie this far outside its item's box (the user's 5 cm)
SHRINK = (0.9, 1.0)                            # the depth and width scale against the height scale
FIT_REPORT_BELOW = 0.8                         # a fit rate under this share goes to the user
# people_var.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("people_var.py", "clutter.py", "draw_usd.py", "figures.py", "jsnum.py", "m5_assets.py", "m5_paths.py",
              "m5_stages.py", "paths.py", "scene_pkg.py", "scene_usd.py", "site_extra.py", "site_models.py",
              "site_usd.py", "parts.py", "render_frames.py", "states.py", "meshes.py", "labels.py", "inset.py",
              "look.py", "pbr.py", "shapes.py", "isaac_app.py", "frame_ref.py", "camera.py")
CHARACTER_FORMAT, LAYER_FORMAT, FIT_FORMAT = "m5-character/1", "m5-people/1", "m5-people-fit/1"
WORKER_KIND = WORKER_CLASS = "worker"          # the browser's workers; M3's worker_low is an added kind
PERSON_NAME = "Person_{:05d}"                  # the sibling of a figure Xform Item_<id> that holds the character
CHARACTER_NAME, ANIMATION_NAME = "Character", "M5Pose"
SEED_KEY, ORDER_KEY = "m5_people", "order"
SHRINK_TRIES = 4                               # poses of one model at most
SHRINK_STEP = 1e-4                             # the depth and width factors are floored to this step
HEIGHT_M = (1.2, 2.4)                          # m: a character's height at rest (a check of metersPerUnit)
AXIS_TOL_DEG = 20.0
UNIFORM_TOL = 1e-6                             # relative: a joint's rest scale is uniform within it
# the roles of a side's joints and the stems that name them, the first stem first
ROLE_STEMS = {"hip": ("upleg", "thigh", "upperleg", "hip"),
              "knee": ("loleg", "calf", "shin", "lowerleg", "knee", "leg"),
              "ankle": ("ankle", "foot"),
              "toe": ("ball", "toebase", "toe", "toes"),
              "shoulder": ("uparm", "upperarm", "arm"),
              "elbow": ("loarm", "forearm", "lowerarm", "elbow"),
              "wrist": ("wrist", "hand")}
CHAINS = (("hip", "knee"), ("knee", "ankle"), ("ankle", "toe"), ("shoulder", "elbow"), ("elbow", "wrist"))
BONES = (("hip", "knee"), ("knee", "ankle"), ("shoulder", "elbow"), ("elbow", "wrist"))     # posed by the targets
HELMET_WORDS = ("helmet", "hardhat", "hard_hat", "safetyhat", "safety_hat")
VEST_WORDS = ("vest",)
GEAR_PARTS = ("helmet", "vest")                # M3's parts that the layer adds to a model stated to lack them (5.9)
BAND_KEY = "worker_vest_band"                  # figures' key of the vest's two bands, added with the vest
HEAD_STEMS = ("head",)                         # the joint without a side through which an added helmet's axis passes
GEAR_NAME = "Gear_{:05d}"                      # the sibling of a figure Xform Item_<id> that holds its added gear
GEAR_TOL_M = 1e-4                              # m: a copied site mesh's bounds against those of its fit's record
RIG_PERSON = "/Person"                         # the in-memory stage of the box check
_NAMESPACE = re.compile(r"^(?:[A-Za-z0-9_]+:)+")
_SIDE_FIRST = re.compile(r"^(?:(?P<a>[LlRr])[_\-. ]|(?P<b>Left|Right|left|right|LEFT|RIGHT)(?=[A-Z_\-. ]))"
                         r"(?P<stem>.+)$")
_SIDE_LAST = re.compile(r"^(?P<stem>.+?)[_\-. ](?P<side>[LlRr]|[Ll]eft|[Rr]ight|LEFT|RIGHT)$")
_SEPARATORS = re.compile(r"[_\-. ]")
_RIGS: dict = {}                               # (usd, sha256): _Rig, the characters posed in this process
_RIG_CACHE = 8


def _versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__,
            "usd-core": importlib.metadata.version("usd-core")}


def _person_path(item_id: int) -> str:
    """The sibling path of a browser worker's figure Xform that holds its character."""
    return f"{site_usd.GROUP_PATHS['browser']}/{WORKER_KIND}/{PERSON_NAME.format(item_id)}"


def _gear_path(item_id: int) -> str:
    """The sibling path of a browser worker's figure Xform that holds the gear added to its character."""
    return f"{site_usd.GROUP_PATHS['browser']}/{WORKER_KIND}/{GEAR_NAME.format(item_id)}"


def _adds(adds) -> list | None:
    """The statement adds checked: None (not stated) or the parts of GEAR_PARTS that the layer adds, each once, as a
    list in GEAR_PARTS order; ValueError for a str, another part or a part named twice."""
    if adds is None:
        return None
    if isinstance(adds, (str, bytes)):
        raise ValueError(f"adds {adds!r}: a list of parts of GEAR_PARTS {GEAR_PARTS}, not a str")
    parts = list(adds)
    unknown = [part for part in parts if part not in GEAR_PARTS]
    if unknown:
        raise ValueError(f"adds names {unknown}, which are not parts of GEAR_PARTS {GEAR_PARTS}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"adds {parts} names a part twice")
    return [part for part in GEAR_PARTS if part in parts]


def _stated(character: dict) -> list:
    """The parts that the layer adds to the character (its record's "adds"); ValueError when they are not stated."""
    adds = character.get("adds")
    if adds is None:
        raise ValueError(f"character {character.get('name')}: its adds is not stated, the parts of M3's "
                         f"{' and '.join(GEAR_PARTS)} that the people layer adds (design 5.9 adds them where a model "
                         f"has none); take it in with intake(src_dir, name, adds=[...]) as the controller's ruling "
                         f"names them ([] for a model that wears both)")
    return list(_adds(adds))


# ------------------------------------------------------------------------------------------- rotations

def _matrix(q) -> np.ndarray:
    """The rotation matrix (column convention) of the quaternion (w, x, y, z), normalised."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _quat(m: np.ndarray) -> np.ndarray:
    """The unit quaternion (w, x, y, z), w >= 0, of the rotation matrix m (column convention)."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    q = np.array(q) / np.linalg.norm(q)
    return -q if q[0] < 0 else q


def _least_rotation(a, b) -> np.ndarray:
    """The rotation of least angle that turns the direction a onto the direction b (column convention)."""
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    b = np.asarray(b, np.float64) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, (1.0, 0.0, 0.0))    # a half turn about an axis across a
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, (0.0, 1.0, 0.0))
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = v / s
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * kx + (1.0 - c) * kx @ kx


def _rest_fk(parents: list, rest: dict) -> tuple:
    """(world rotations (n, 3, 3), world positions (n, 3), world uniform scales (n,)) of the rest pose in the
    skeleton's space (column convention), from the rest translations, rotations and uniform scales."""
    n = len(parents)
    rot, pos, lam = np.zeros((n, 3, 3)), np.zeros((n, 3)), np.ones(n)
    t = np.asarray(rest["translations"], np.float64)
    for i, p in enumerate(parents):
        rp, pp, lp = (rot[p], pos[p], lam[p]) if p >= 0 else (np.eye(3), np.zeros(3), 1.0)
        pos[i] = pp + lp * rp @ t[i]
        rot[i] = rp @ _matrix(rest["rotations"][i])
        lam[i] = lp * rest["scales"][i][0]
    return rot, pos, lam


def _solve(character: dict, posed: dict, flat: set) -> list:
    """The local rotations of a pose (module docstring) as float32-valued (w, x, y, z) lists: posed {joint: (the joint
    its bone ends at, the bone's direction in the skeleton's space)} turn by the least rotation after their parent's
    turn, flat joints keep their rest world rotation, every other joint its rest rotation."""
    parents, rest = character["parents"], character["rest"]
    rot0, pos0, _ = _rest_fk(parents, rest)
    rot = np.zeros_like(rot0)
    out = []
    for i, p in enumerate(parents):
        rp = rot[p] if p >= 0 else np.eye(3)
        r = rp @ _matrix(rest["rotations"][i])
        if i in posed:
            end, direction = posed[i]
            bone = rot0[i].T @ (pos0[end] - pos0[i])          # the bone in the joint's own axes
            r = _least_rotation(r @ bone, direction) @ r
        elif i in flat:
            r = rot0[i]
        rot[i] = r
        out.append([float(np.float32(v)) for v in _quat(rp.T @ r)])
    return out


# ------------------------------------------------------------------------------------------- the rig in memory

class _Rig:
    """A character composed as the people layer composes it, in a stage in memory: RIG_PERSON (no transform) holds
    the character's default prim referenced at CHARACTER_NAME; once attached, its skeleton is bound to the
    SkelAnimation RIG_PERSON/ANIMATION_NAME, whose rotations skin() sets before UsdSkel skins the meshes."""

    def __init__(self, usd: str, default_prim: str):
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(self.stage, RIG_PERSON)
        self.char = self.stage.DefinePrim(f"{RIG_PERSON}/{CHARACTER_NAME}")
        self.char.GetReferences().AddReference(Sdf.Reference(paths.posix(paths.check_allowed(usd)),
                                                             Sdf.Path(default_prim)))
        self.prefix = str(self.char.GetPath()) + "/"
        self.anim = self.skeleton = self.root = None
        self.points = {}

    def rel(self, path) -> str:
        return str(path)[len(self.prefix):]

    def attach(self, skeleton: str, meshes: list, joints: list, rest: dict) -> None:
        """Bind the skeleton at the path skeleton (under the default prim) to a new SkelAnimation holding joints and
        the rest values, and keep the meshes' points; ValueError when the composition differs from the record."""
        prim = self.stage.GetPrimAtPath(self.prefix + skeleton)
        if not prim or not prim.IsA(UsdSkel.Skeleton):
            raise ValueError(f"{self.prefix + skeleton} is not a Skeleton of the character")
        self.skeleton = UsdSkel.Skeleton(prim)
        if list(self.skeleton.GetJointsAttr().Get() or []) != list(joints):
            raise ValueError(f"the skeleton {prim.GetPath()} holds other joints than the character's record")
        root = prim.GetParent()
        while root and not root.IsA(UsdSkel.Root):
            root = root.GetParent()
        if not root:
            raise ValueError(f"the skeleton {prim.GetPath()} lies under no SkelRoot")
        self.root = UsdSkel.Root(root)
        self.anim = UsdSkel.Animation.Define(self.stage, f"{RIG_PERSON}/{ANIMATION_NAME}")
        self.anim.CreateJointsAttr(Vt.TokenArray(list(joints)))
        self.anim.CreateTranslationsAttr(Vt.Vec3fArray([Gf.Vec3f(*t) for t in rest["translations"]]))
        self.anim.CreateRotationsAttr(Vt.QuatfArray([Gf.Quatf(q[0], Gf.Vec3f(*q[1:])) for q in rest["rotations"]]))
        self.anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(*s) for s in rest["scales"]]))
        UsdSkel.BindingAPI.Apply(prim).CreateAnimationSourceRel().SetTargets([self.anim.GetPath()])
        for rel in meshes:
            mesh = self.stage.GetPrimAtPath(self.prefix + rel)
            points = UsdGeom.Mesh(mesh).GetPointsAttr().Get() if mesh and mesh.IsA(UsdGeom.Mesh) else None
            if points is None:
                raise ValueError(f"{self.prefix + rel} is not a Mesh with static points")
            self.points[rel] = points

    def skel_to_root(self) -> np.ndarray:
        """The skeleton's local-to-world transform under RIG_PERSON (row-vector convention): skeleton space to the
        character's coordinates."""
        return np.array(self.skeleton.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))

    def skin(self, rotations: list) -> tuple:
        """({mesh path: skinned points (n, 3) float64 in the skeleton's space}, the joints' skeleton-space transforms
        (n, 4, 4), row-vector convention) under the animation with rotations, by usd-core's UsdSkel."""
        self.anim.GetRotationsAttr().Set(Vt.QuatfArray([Gf.Quatf(q[0], Gf.Vec3f(*q[1:])) for q in rotations]))
        time_code = Usd.TimeCode.Default()
        cache = UsdSkel.Cache()
        cache.Populate(self.root, Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(self.skeleton)
        xforms = query.ComputeSkinningTransforms(time_code)
        joints = np.array([np.array(m) for m in query.ComputeJointSkelTransforms(time_code)])
        skinned = {}
        for binding in cache.ComputeSkelBindings(self.root, Usd.PrimDefaultPredicate):
            for target in binding.GetSkinningTargets():
                rel = self.rel(target.GetPrim().GetPath())
                if rel not in self.points:
                    continue
                points = Vt.Vec3fArray(self.points[rel])
                if not target.ComputeSkinnedPoints(xforms, points, time_code):
                    raise ValueError(f"UsdSkel could not skin {target.GetPrim().GetPath()}")
                skinned[rel] = np.asarray(points, np.float64)
        missing = sorted(set(self.points) - set(skinned))
        if missing:
            raise ValueError(f"the meshes {', '.join(missing)} are not skinned by the character's skeleton")
        return skinned, joints


def _rig(character: dict) -> _Rig:
    """The rig of a character from intake, made once per process; ValueError when its file's sha256 is no longer the
    one of its intake."""
    usd = character["usd"]
    sha256 = character["files"][usd]["sha256"]
    key = (os.path.normcase(usd), sha256)
    rig = _RIGS.get(key)
    if rig is None:
        if paths.sha256(paths.read_bytes(usd)) != sha256:
            raise ValueError(f"{usd} has changed since its intake")
        rig = _Rig(usd, character["default_prim"])
        rig.attach(character["skeleton"], character["meshes"], character["joints"], character["rest"])
        _keep(key, rig)
    return rig


def _keep(key: tuple, rig: _Rig) -> None:
    """Keep rig under key (a character's file and sha256), the oldest rigs dropped past _RIG_CACHE."""
    for old in [k for k in _RIGS if k[0] == key[0]]:
        del _RIGS[old]
    while len(_RIGS) >= _RIG_CACHE:
        del _RIGS[next(iter(_RIGS))]
    _RIGS[key] = rig


# ------------------------------------------------------------------------------------------- intake

def _inside(path: str, folder: str) -> bool:
    form, base = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(folder))
    return form.startswith(base.rstrip(os.sep) + os.sep)


def _side_stem(token: str) -> tuple:
    """(side "l", "r" or None, the stem in lower case without separators) of a joint's path token."""
    leaf = _NAMESPACE.sub("", token.rsplit("/", 1)[-1])
    if leaf.startswith("CC_Base_"):
        leaf = leaf[len("CC_Base_"):]
    match = _SIDE_FIRST.match(leaf)
    if match:
        side, stem = (match.group("a") or match.group("b"))[0].lower(), match.group("stem")
    else:
        match = _SIDE_LAST.match(leaf)
        side, stem = (match.group("side")[0].lower(), match.group("stem")) if match else (None, leaf)
    return side, _SEPARATORS.sub("", stem).lower()


def _roles(name: str, joints: list, parents: list) -> dict:
    """{"<role>_<side>": joint index} for every role of ROLE_STEMS on both sides (module docstring)."""
    parsed = [_side_stem(token) for token in joints]
    found, missing = {}, []
    for role, stems in ROLE_STEMS.items():
        for side in "lr":
            matches = sorted((stems.index(stem), i) for i, (s, stem) in enumerate(parsed)
                             if s == side and stem in stems)
            if not matches:
                missing.append(f"{role}_{side}")
                continue
            if len(matches) > 1 and matches[0][0] == matches[1][0]:
                raise ValueError(f"{name}: the joints {joints[matches[0][1]]} and {joints[matches[1][1]]} both name "
                                 f"the {role} of side {side}")
            found[f"{role}_{side}"] = matches[0][1]
    if missing:
        leaves = ", ".join(token.rsplit("/", 1)[-1] for token in joints)
        raise ValueError(f"{name}: its skeleton names no joint for {', '.join(missing)} (ROLE_STEMS); its joints are "
                         f"{leaves}")

    def below(child, ancestor) -> bool:
        while child >= 0:
            child = parents[child]
            if child == ancestor:
                return True
        return False

    for side in "lr":
        for upper, lower in CHAINS:
            if not below(found[f"{lower}_{side}"], found[f"{upper}_{side}"]):
                raise ValueError(f"{name}: its {lower} joint {joints[found[f'{lower}_{side}']]} does not lie below "
                                 f"its {upper} joint {joints[found[f'{upper}_{side}']]}")
    return found


def _head(name: str, joints: list, needed: bool) -> int | None:
    """The index of the one joint without a side whose stem is in HEAD_STEMS (role "head"), else None; ValueError
    when needed (an added helmet's axis passes through it) and the skeleton names none or several."""
    heads = [i for i, token in enumerate(joints) if _side_stem(token)[0] is None and _side_stem(token)[1] in HEAD_STEMS]
    if len(heads) == 1:
        return heads[0]
    if needed:
        found = ", ".join(joints[i] for i in heads) or "none"
        leaves = ", ".join(token.rsplit("/", 1)[-1] for token in joints)
        raise ValueError(f"{name}: an added helmet's axis passes through its head joint, a joint without a side whose "
                         f"stem is in HEAD_STEMS {HEAD_STEMS}, but its skeleton names {len(heads)} ({found}); its "
                         f"joints are {leaves}")
    return None


def _rest(name: str, skeleton) -> dict:
    """{"translations", "rotations" (w, x, y, z), "scales"} of the skeleton's rest transforms (restTransforms, or the
    local transforms of bindTransforms when none are authored), checked as the module docstring says."""
    joints = list(skeleton.GetJointsAttr().Get() or [])
    parents = list(UsdSkel.Topology(Vt.TokenArray(joints)).GetParentIndices())
    rest = skeleton.GetRestTransformsAttr().Get()
    if rest is None or len(rest) != len(joints):
        bind = skeleton.GetBindTransformsAttr().Get()
        if bind is None or len(bind) != len(joints):
            raise ValueError(f"{name}: its skeleton has neither rest nor bind transforms for its {len(joints)} joints")
        rest = [bind[i] * (bind[p].GetInverse() if p >= 0 else Gf.Matrix4d(1.0)) for i, p in enumerate(parents)]
    rest = Vt.Matrix4dArray(list(rest))
    translations, rotations, scales = UsdSkel.DecomposeTransforms(rest)
    again = UsdSkel.MakeTransforms(translations, rotations, scales)
    size = max(1.0, max(abs(v) for m in rest for v in (m[3][0], m[3][1], m[3][2])))
    for i, (m, back, s) in enumerate(zip(rest, again, scales)):
        if max(abs(m[r][c] - back[r][c]) for r in range(4) for c in range(4)) > 1e-4 * size:
            raise ValueError(f"{name}: the rest transform of {joints[i]} has a shear")
        s = [float(v) for v in s]
        if min(s) <= 0 or max(s) - min(s) > UNIFORM_TOL * max(s):
            raise ValueError(f"{name}: the rest scale {s} of {joints[i]} is not positive and uniform")
    return {"translations": [[float(v) for v in t] for t in translations],
            "rotations": [[float(q.GetReal()), *(float(v) for v in q.GetImaginary())] for q in rotations],
            "scales": [[float(v) for v in s] for s in scales]}


def _unit_axis(v: np.ndarray, across: np.ndarray, what: str, name: str) -> np.ndarray:
    """The axis (+-x, +-y or +-z) across the axis across that lies nearest the direction v, within AXIS_TOL_DEG."""
    v = v - np.dot(v, across) * across
    if np.linalg.norm(v) < 1e-9:
        raise ValueError(f"{name}: no {what} direction across its up axis")
    v = v / np.linalg.norm(v)
    axes = [s * e for e in np.eye(3) for s in (1.0, -1.0) if abs(np.dot(e, across)) < 0.5]
    best = max(axes, key=lambda e: float(np.dot(e, v)))
    if math.degrees(math.acos(min(1.0, float(np.dot(best, v))))) > AXIS_TOL_DEG:
        raise ValueError(f"{name}: its {what} direction {np.round(v, 3).tolist()} lies more than {AXIS_TOL_DEG} deg "
                         f"from every axis")
    return best


def _frame(name: str, up_axis: str, mpu: float, positions: np.ndarray, roles: dict) -> dict:
    """The record's "frame": {"up_axis", "meters_per_unit", "axes" (rows forward, left, up)} from the rest joint
    positions in the character's coordinates (module docstring)."""
    if up_axis not in ("Y", "Z"):
        raise ValueError(f"{name}: up axis {up_axis!r}, neither Y nor Z")
    up = np.array((0.0, 1.0, 0.0) if up_axis == "Y" else (0.0, 0.0, 1.0))
    at = {role: positions[i] for role, i in roles.items()}
    body = (at["shoulder_l"] + at["shoulder_r"] - at["ankle_l"] - at["ankle_r"]) / 2
    if np.dot(body, up) <= math.cos(math.radians(AXIS_TOL_DEG)) * np.linalg.norm(body):
        raise ValueError(f"{name}: its shoulders do not stand above its ankles along its up axis {up_axis}")
    left = _unit_axis((at["hip_l"] + at["shoulder_l"] - at["hip_r"] - at["shoulder_r"]) / 2, up, "left", name)
    forward = np.cross(left, up)
    for side in "lr":
        if np.dot(forward, at[f"toe_{side}"] - at[f"ankle_{side}"]) <= 0:
            raise ValueError(f"{name}: its {side} toe does not point forward ({forward.tolist()}) from its ankle; are "
                             f"its left and right joints swapped?")
    return {"up_axis": up_axis, "meters_per_unit": float(mpu), "axes": [forward.tolist(), left.tolist(), up.tolist()]}


def _to_item(points: np.ndarray, skel_to_root: np.ndarray, frame: dict) -> np.ndarray:
    """Skeleton-space points (n, 3) in the item frame's axes in metres, before the scale and the placement."""
    root = points @ skel_to_root[:3, :3] + skel_to_root[3, :3]
    return frame["meters_per_unit"] * root @ np.array(frame["axes"]).T


def intake(src_dir, name, adds=None) -> dict:
    """The record of the character in the folder src_dir named name, with the parts adds of GEAR_PARTS that the people
    layer adds to it, or None when they are not stated (module docstring); writes nothing. ValueError for a reference
    to the network or to a missing file (Review Focus 2), a file outside the folder and each refusal of the module
    docstring; FileNotFoundError when the folder is missing."""
    m5_paths.check_name(name)
    adds = _adds(adds)
    folder = paths.check_allowed(os.fspath(src_dir))
    if os.path.basename(os.path.normpath(folder)) != name:
        raise ValueError(f"{paths.posix(folder)}: the folder of a character is named after it ({name})")
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"{paths.posix(folder)}: no such folder")
    layers = sorted(entry for entry in os.listdir(paths.check_allowed(folder))
                    if os.path.splitext(entry)[1].lower() in m5_assets.LAYER_SUFFIXES
                    and os.path.isfile(os.path.join(folder, entry)))
    if len(layers) != 1:
        raise ValueError(f"{paths.posix(folder)}: {len(layers)} USD layers at its top ({', '.join(layers)}); a "
                         f"character's folder holds one")
    usd = paths.posix(os.path.join(folder, layers[0]))
    refers_to = m5_assets.check_local(usd)
    files = {}
    for path in [usd] + [ref for ref in refers_to if ref not in m5_assets.RENDERER_MDL]:
        if not _inside(path, folder):
            raise ValueError(f"{usd} refers to {path}, outside the character's folder {paths.posix(folder)}")
        data = paths.read_bytes(path)
        files[paths.posix(path)] = {"bytes": len(data), "sha256": paths.sha256(data)}
    own = Usd.Stage.Open(paths.check_allowed(usd))
    default = own.GetDefaultPrim()
    if not default:
        raise ValueError(f"{usd} names no default prim, which the people layer references")
    up_axis, mpu = str(UsdGeom.GetStageUpAxis(own)), float(UsdGeom.GetStageMetersPerUnit(own))
    rig = _Rig(usd, str(default.GetPath()))
    found = _discover(name, rig)
    joints = [str(token) for token in found["skeleton"].GetJointsAttr().Get()]
    parents = [int(p) for p in UsdSkel.Topology(Vt.TokenArray(joints)).GetParentIndices()]
    if any(p >= i for i, p in enumerate(parents)):
        raise ValueError(f"{name}: its skeleton lists a joint before its parent")
    rest = _rest(name, found["skeleton"])
    roles = _roles(name, joints, parents)
    head = _head(name, joints, adds is not None and "helmet" in adds)
    if head is not None:
        roles["head"] = head
    _, rest_positions, _ = _rest_fk(parents, rest)
    for side in "lr":
        for start, end in BONES:
            if np.linalg.norm(rest_positions[roles[f"{end}_{side}"]] - rest_positions[roles[f"{start}_{side}"]]) < 1e-6:
                raise ValueError(f"{name}: its {start} and {end} joints of side {side} stand at one point")
    skeleton = rig.rel(found["skeleton"].GetPrim().GetPath())
    rig.attach(skeleton, found["meshes"], joints, rest)
    skel_to_root = rig.skel_to_root()
    skinned, skel_joints = rig.skin(rest["rotations"])
    composed = skel_joints[:, 3, :3]
    if np.abs(composed - rest_positions).max() > 1e-4 * max(1.0, np.abs(rest_positions).max()):
        raise ValueError(f"{name}: its rest transforms do not compose as UsdSkel composes them")
    root_positions = rest_positions @ skel_to_root[:3, :3] + skel_to_root[3, :3]
    frame = _frame(name, up_axis, mpu, root_positions, roles)
    item = _to_item(np.concatenate(list(skinned.values())), skel_to_root, frame)
    extent = (item.max(axis=0) - item.min(axis=0)).tolist()
    if not HEIGHT_M[0] <= extent[2] <= HEIGHT_M[1]:
        raise ValueError(f"{name}: {extent[2]:.3f} m high at rest by its metersPerUnit {mpu}, outside {HEIGHT_M}")
    named = [rig.rel(p.GetPath()) for p in Usd.PrimRange(rig.char) if p != rig.char]
    _keep((os.path.normcase(usd), files[usd]["sha256"]), rig)
    return {"format": CHARACTER_FORMAT, "name": name, "folder": paths.posix(folder), "usd": usd,
            "default_prim": str(default.GetPath()), "files": files, "refers_to": refers_to,
            "skel_root": rig.rel(found["root"].GetPath()), "skeleton": skeleton, "meshes": found["meshes"],
            "joints": joints, "parents": parents, "roles": roles, "rest": rest, "frame": frame,
            "skel_to_root": skel_to_root.tolist(), "rest_extent_m": extent,
            "points": int(sum(len(p) for p in skinned.values())),
            "helmet": [p for p in named if any(w in p.rsplit("/", 1)[-1].lower() for w in HELMET_WORDS)],
            "vest": [p for p in named if any(w in p.rsplit("/", 1)[-1].lower() for w in VEST_WORDS)],
            "adds": adds, "code": paths.code_hashes(*CODE_FILES), "versions": _versions()}


def _discover(name: str, rig: _Rig) -> dict:
    """{"root" (the SkelRoot prim), "skeleton" (UsdSkel.Skeleton), "meshes" (paths under the default prim, sorted)}
    of the character composed in rig, checked as the module docstring says."""
    predicate = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    prims = list(Usd.PrimRange(rig.char, predicate))
    instanced = [str(p.GetPath()) for p in prims if p.IsInstance() or p.IsInstanceProxy()]
    if instanced:
        raise ValueError(f"{name}: it holds instances ({', '.join(instanced[:5])}), whose meshes cannot be labelled")
    marked = [str(p.GetPath()) for p in prims
              if any(a.GetName().lower().startswith("semantic") for a in p.GetAttributes())
              or any(s.lower().startswith("semantics") for s in p.GetAppliedSchemas())]
    if marked:
        raise ValueError(f"{name}: it carries semantic attributes or schemas on {', '.join(marked[:5])}, which would "
                         f"join the worker label")
    roots = [p for p in prims if p.IsA(UsdSkel.Root)]
    if len(roots) != 1:
        raise ValueError(f"{name}: {len(roots)} SkelRoots under its default prim; the people layer poses one")
    cache, root = UsdSkel.Cache(), UsdSkel.Root(roots[0])
    cache.Populate(root, Usd.PrimDefaultPredicate)
    bindings = [b for b in cache.ComputeSkelBindings(root, Usd.PrimDefaultPredicate) if b.GetSkinningTargets()]
    if len(bindings) != 1:
        raise ValueError(f"{name}: {len(bindings)} skeletons skin its meshes; the people layer poses one")
    skinned = {str(t.GetPrim().GetPath()) for t in bindings[0].GetSkinningTargets()}
    gprims = [p for p in prims if p.IsA(UsdGeom.Gprim)]
    other = [str(p.GetPath()) for p in gprims if not p.IsA(UsdGeom.Mesh)]
    if other:
        raise ValueError(f"{name}: its gprims {', '.join(other[:5])} are not meshes")
    loose = [str(p.GetPath()) for p in gprims if str(p.GetPath()) not in skinned]
    if loose:
        raise ValueError(f"{name}: its meshes {', '.join(loose[:5])} are not skinned by its skeleton")
    if not gprims:
        raise ValueError(f"{name}: it holds no mesh")
    return {"root": roots[0], "skeleton": bindings[0].GetSkeleton(),
            "meshes": sorted(rig.rel(p.GetPath()) for p in gprims)}


# ------------------------------------------------------------------------------------------- posing and fitting

def _shrink(shrink) -> tuple:
    fu, fv = (float(f) for f in shrink)
    if not (SHRINK[0] <= fu <= SHRINK[1] and SHRINK[0] <= fv <= SHRINK[1]):
        raise ValueError(f"the depth and width factors {shrink!r} lie outside SHRINK {SHRINK}")
    return fu, fv


def pose(character: dict, joints: dict, box: tuple, shrink=(1.0, 1.0)) -> dict:
    """The character posed to the standing targets joints in the item's box (module docstring); ValueError for a
    record whose adds is not stated or that adds the helmet without a head joint, targets that lack a joint of the
    posed bones and factors outside SHRINK."""
    fu, fv = _shrink(shrink)
    adds = _stated(character)
    roles, frame = character["roles"], character["frame"]
    if "helmet" in adds and "head" not in roles:
        raise ValueError(f"character {character['name']}: it gets M3's helmet but its record names no head joint")
    rig = _rig(character)
    skel_to_root = rig.skel_to_root()
    axes = np.array(frame["axes"])
    linear = skel_to_root[:3, :3].T                       # skeleton to character axes, column convention
    posed = {}
    for side in "lr":
        for start, end in BONES:
            try:
                d_item = np.subtract(joints[f"{end}_{side}"], joints[f"{start}_{side}"])
            except KeyError as e:
                raise ValueError(f"the targets name no joint {e.args[0]}; pose takes figures.standing_joints") from e
            direction = np.linalg.solve(linear, axes.T @ (d_item / np.array([fu, fv, 1.0])))
            posed[roles[f"{start}_{side}"]] = (roles[f"{end}_{side}"], direction)
    flat = {roles["ankle_l"], roles["ankle_r"]}
    rotations = _solve(character, posed, flat)
    skinned, skel_joints = rig.skin(rotations)
    items = {rel: _to_item(p, skel_to_root, frame) for rel, p in skinned.items()}
    z = np.concatenate([p[:, 2] for p in items.values()])
    top, bottom = float(z.max()), float(z.min())
    gap = site_extra.CROWN_GAP if "helmet" in adds else 0.0      # under M3's helmet, the top at M3's crown
    sz = (box[5] - gap - box[4]) / (top - bottom)
    scale = np.array([fu * sz, fv * sz, sz])
    ankles = _to_item(skel_joints[[roles["ankle_l"], roles["ankle_r"]], 3, :3], skel_to_root, frame) * scale
    anchor = ((joints["ankle_l"][0] + joints["ankle_r"][0]) / 2, (joints["ankle_l"][1] + joints["ankle_r"][1]) / 2)
    offset = np.array([anchor[0] - ankles[:, 0].mean(), anchor[1] - ankles[:, 1].mean(), box[4] - sz * bottom])
    matrix = np.eye(4)
    matrix[:3, :3] = (frame["meters_per_unit"] * axes.T) @ np.diag(scale)
    matrix[3, :3] = offset
    positions = _to_item(skel_joints[:, 3, :3], skel_to_root, frame) * scale + offset
    return {"joints": list(character["joints"]), "translations": character["rest"]["translations"],
            "rotations": rotations, "scales": character["rest"]["scales"], "shrink": [fu, fv],
            "scale": scale.tolist(), "item_from_character": matrix.tolist(), "anchor": list(anchor),
            "points": {rel: p * scale + offset for rel, p in items.items()},
            "joint_positions": {role: positions[i].tolist() for role, i in roles.items()},
            "top": top * sz + offset[2], "bottom": bottom * sz + offset[2]}


def _next_shrink(points: np.ndarray, box: tuple, anchor, shrink: tuple) -> tuple:
    """The depth and width factors that bring the points across the floor inside the box about the anchor (the
    points scale about it with the factors), floored to SHRINK_STEP and held within SHRINK and the factors tried."""
    out = []
    for axis, (lo, hi) in enumerate(((box[0], box[1]), (box[2], box[3]))):
        f = shrink[axis]
        d = points[:, axis] - anchor[axis]
        need = f
        if (d > 0).any():
            need = min(need, f * (hi - anchor[axis]) / d.max())
        if (d < 0).any():
            need = min(need, f * (lo - anchor[axis]) / d.min())
        need = math.floor(need / SHRINK_STEP) * SHRINK_STEP
        out.append(min(f, max(SHRINK[0], round(need, 10))))
    return out[0], out[1]


def _m3_gear(item: dict, side, seeds: dict) -> dict:
    """{part: [(key, item-frame Mesh)]} of M3's figure of the worker (figures.figure): "helmet" its shell and brim
    (key side.spec["helmet"]), "vest" its vest (side.spec["vest"]) and its two bands (BAND_KEY)."""
    models = {m.key: m.mesh for m in figures.figure(item, side, seeds["geometry"], seeds["clutter"])}
    keys = {"helmet": (side.spec["helmet"],), "vest": (side.spec["vest"], BAND_KEY)}
    missing = [key for part in GEAR_PARTS for key in keys[part] if key not in models]
    if missing:
        raise ValueError(f"item {item['id']}: M3's figure has no mesh of the keys {', '.join(missing)}")
    return {part: [(key, models[key]) for key in keys[part]] for part in GEAR_PARTS}


def _gear_offsets(posed: dict, targets: dict, adds: list) -> dict:
    """{part: the item-frame offset (3,) of M3's part} for the parts adds (module docstring): the helmet's axis, the
    crown target's u and v, onto the posed head joint, its height kept; the vest and its bands by the posed shoulder
    joints' midpoint less the target shoulders' midpoint (M3's neck)."""
    at, out = posed["joint_positions"], {}
    if "helmet" in adds:
        out["helmet"] = np.array([at["head"][0] - targets["crown"][0], at["head"][1] - targets["crown"][1], 0.0])
    if "vest" in adds:
        mid = (np.asarray(at["shoulder_l"], np.float64) + np.asarray(at["shoulder_r"], np.float64)) / 2
        out["vest"] = mid - (np.asarray(targets["shoulder_l"], np.float64)
                             + np.asarray(targets["shoulder_r"], np.float64)) / 2
    return out


def _fit_model(character: dict, targets: dict, box: tuple, side, gear: list) -> tuple:
    """((the kept pose, its gear offsets) or None, the tries [{"model", "shrink", "excess_m"}]) of one model with the
    parts gear [(part, key, item-frame Mesh)] of M3's figure added to it (module docstring)."""
    shrink, tries = (SHRINK[1], SHRINK[1]), []
    adds = _stated(character)
    for _ in range(SHRINK_TRIES):
        posed = pose(character, targets, box, shrink=shrink)
        offsets = _gear_offsets(posed, targets, adds)
        points = np.concatenate(list(posed["points"].values())
                                + [np.asarray(mesh.points, np.float64) + offsets[part] for part, _, mesh in gear])
        excess = site_models.box_excess(points, side)
        tries.append({"model": character["name"], "shrink": list(shrink), "excess_m": excess})
        if excess <= BOX_TOL_M:
            return (posed, offsets), tries
        nxt = _next_shrink(points, box, posed["anchor"], shrink)
        if nxt == tuple(shrink):
            break
        shrink = nxt
    return None, tries


def model_order(item_id, seeds: dict, names) -> list:
    """The seeded order in which an item tries the models names (module docstring)."""
    rng = jsnum.mulberry32(jsnum.seed_for(jsnum.seed_for(jsnum.seed_for(jsnum.seed_for(
        seeds["geometry"], SEED_KEY), seeds["clutter"]), item_id), ORDER_KEY))
    order = sorted(names)
    for i in range(len(order) - 1, 0, -1):
        j = jsnum.integer(rng, 0, i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def _world_matrix(side, floor_top: float) -> np.ndarray:
    """The item frame to the world (row-vector convention), as shapes.to_world takes it: js_cos and js_sin of the yaw,
    the item's point and its floor."""
    c, s = jsnum.js_cos(side.yaw), jsnum.js_sin(side.yaw)
    return np.array([[c, s, 0.0, 0.0], [-s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [side.x, side.y, floor_top, 1.0]])


def fit_item(item: dict, side, seeds: dict, characters) -> dict:
    """The fit of a browser worker (module docstring): the first model of model_order whose posed points, with the
    gear added to it, keep within BOX_TOL_M of item_bounds, or M3's figure as the recorded fallback. ValueError for
    another kind, no characters, two characters of one name and a character whose adds is not stated."""
    if item.get("kind") != WORKER_KIND:
        raise ValueError(f"item {item.get('id')}: people_var fits the browser's workers, not a {item.get('kind')!r}")
    by_name = {}
    for character in characters:
        if character["name"] in by_name:
            raise ValueError(f"two characters are named {character['name']}")
        by_name[character["name"]] = character
    if not by_name:
        raise ValueError("no characters to fit")
    stated = {name: _stated(character) for name, character in by_name.items()}
    pose_name, arms, _ = figures.standing_arms(item, side, seeds["geometry"], seeds["clutter"])
    targets = figures.standing_joints(pose_name, side.sizes, arms)
    box = site_models.item_bounds(side)
    m3_gear = _m3_gear(item, side, seeds) if any(stated.values()) else {}
    order = model_order(item["id"], seeds, list(by_name))
    tries, kept = [], None
    for name in order:
        gear = [(part, key, mesh) for part in stated[name] for key, mesh in m3_gear[part]]
        found, model_tries = _fit_model(by_name[name], targets, box, side, gear)
        tries += model_tries
        if found is not None:
            kept = (by_name[name], *found, gear)
            break
    floor_top = item["z0"] - box[4]
    record = {"item": item["id"], "kind": item["kind"], "path": site_usd.item_path("browser", WORKER_KIND, item["id"]),
              "person": _person_path(item["id"]), "gear_path": _gear_path(item["id"]), "pose": pose_name,
              "side": {"x": side.x, "y": side.y, "yaw": side.yaw}, "z0": item["z0"], "floor_top": floor_top,
              "box": list(box), "order": order, "tries": tries}
    if kept is None:
        record.update({"model": None, "fallback": True, "scale": None, "shrink": None,
                       "excess_m": min(t["excess_m"] for t in tries), "transform": None, "animation": None,
                       "character": None, "adds": None, "gear": None})
        return record
    character, posed, offsets, gear = kept
    world = _world_matrix(side, floor_top)
    transform = np.array(posed["item_from_character"]) @ world
    added = []
    for part, key, mesh in gear:
        site = np.asarray(shapes.to_world(mesh, side, floor_top).points, np.float32)   # as site_usd writes it
        added.append({"part": part, "key": key, "offset": offsets[part].tolist(),
                      "world_offset": (offsets[part] @ world[:3, :3]).tolist(), "site_points": int(len(site)),
                      "site_bounds": [site.min(axis=0).tolist(), site.max(axis=0).tolist()]})
    record.update({"model": character["name"], "fallback": False, "scale": posed["scale"], "shrink": posed["shrink"],
                   "excess_m": tries[-1]["excess_m"], "transform": transform.tolist(),
                   "animation": {"joints": posed["joints"], "translations": posed["translations"],
                                 "rotations": posed["rotations"], "scales": posed["scales"]},
                   "character": {key: character[key] for key in ("name", "usd", "default_prim", "skeleton", "meshes",
                                                                 "files")},
                   "adds": stated[character["name"]], "gear": added})
    return record


# ------------------------------------------------------------------------------------------- the layer

def _site_workers(built: dict) -> tuple:
    """(the draw key, {item id: site.json item} of the browser workers of built's site.json)."""
    try:
        draw, items = built["draw"], built["site"]["content"]["items"]
    except (KeyError, TypeError) as e:
        raise ValueError("built is m5_stages.load_built's record, with the draw and its site.json items") from e
    return draw, {it["id"]: it for it in items if it.get("group") == "browser" and it.get("kind") == WORKER_KIND
                  and it.get("kind") not in site_extra.ADDED_KINDS}


def _check_files(character: dict) -> None:
    """ValueError unless every file of the character still has the sha256 of its intake."""
    for path, entry in character["files"].items():
        if paths.sha256(paths.read_bytes(path)) != entry["sha256"]:
            raise ValueError(f"{path} has changed since its intake; the people layer references characters unchanged")


def _copy_gear(stage, site_layer, fit: dict, site_item: dict, draw: str) -> list:
    """Define the gear of a fit in stage's root layer (module docstring): the Xform fit["gear_path"] and under it a copy
    of the item's site mesh <key>_v<wear> of each gear entry, its points moved by the entry's world offset; returns
    the copies' paths. ValueError for a site mesh that site.json does not list for the item, that the site layer does
    not hold as a Mesh with points, that differs from the fit's record of it or that is not labelled worker alone."""
    layer = stage.GetRootLayer()
    spec = Sdf.CreatePrimInLayer(layer, fit["gear_path"])
    spec.specifier, spec.typeName = Sdf.SpecifierDef, "Xform"
    out = []
    for entry in fit["gear"]:
        name = f"{entry['key']}_v{site_item.get('wear')}"
        source = f"{fit['path']}/{name}"
        if source not in site_item.get("meshes", []):
            raise ValueError(f"draw {draw}: site.json lists no mesh {source} of item {fit['item']} for its added "
                             f"{entry['part']}")
        prim = site_layer.GetPrimAtPath(Sdf.Path(source))
        attr = site_layer.GetAttributeAtPath(Sdf.Path(source).AppendProperty("points"))
        if not prim or prim.typeName != "Mesh" or not attr or attr.default is None:
            raise ValueError(f"draw {draw}: the site layer {site_layer.identifier} holds no Mesh with points at "
                             f"{source}")
        points = np.asarray(attr.default, np.float32)
        bounds = np.stack([points.min(axis=0), points.max(axis=0)]) if len(points) else None
        if (len(points) != entry["site_points"] or bounds is None
                or np.abs(bounds - np.asarray(entry["site_bounds"], np.float64)).max() > GEAR_TOL_M):
            raise ValueError(f"draw {draw}: the site mesh {source} is not the {entry['key']} that the fit of item "
                             f"{fit['item']} placed ({len(points)} points, {entry['site_points']} in the fit)")
        target = f"{fit['gear_path']}/{name}"
        if not Sdf.CopySpec(site_layer, Sdf.Path(source), layer, Sdf.Path(target)):
            raise ValueError(f"draw {draw}: Sdf could not copy {source} to {target}")
        moved = (points.astype(np.float64) + np.asarray(entry["world_offset"], np.float64)).astype(np.float32)
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(target))
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(moved)))
        mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack([moved.min(axis=0), moved.max(axis=0)])))
        if scene_usd.class_label(mesh.GetPrim()) != [WORKER_CLASS]:
            raise ValueError(f"draw {draw}: the site mesh {source} is not labelled {WORKER_CLASS} alone")
        out.append(target)
    return out


def write_layer(out_path, built: dict, fits) -> dict:
    """Write the people layer of a draw as the new file out_path and return its record (module docstring).
    FileExistsError with the rename instruction when out_path exists, before anything is read; ValueError for an
    out_path that is not an .usda, a fit of no browser worker of the draw, a fit given twice or placed elsewhere than
    its site item, a changed character file, a character that composes otherwise than its record, a built without a
    site layer when a fit has gear and a gear's site mesh that _copy_gear refuses."""
    out_path = os.path.abspath(os.fspath(out_path))
    if not out_path.endswith(".usda"):
        raise ValueError(f"{out_path}: the people layer is written as an .usda")
    paths.check_writable(out_path)
    if os.path.lexists(out_path):
        raise FileExistsError(f"{out_path} exists; {paths.rename_text(out_path)}")
    draw, workers = _site_workers(built)
    fitted, kept, seen = [], [], set()
    for fit in fits:
        site = workers.get(fit.get("item"))
        if site is None:
            raise ValueError(f"draw {draw}: the fit of item {fit.get('item')!r} names no browser worker of its site")
        if fit["item"] in seen:
            raise ValueError(f"draw {draw}: item {fit['item']} is fitted twice")
        seen.add(fit["item"])
        if (fit["path"], fit["person"], fit.get("gear_path")) != (
                site_usd.item_path("browser", WORKER_KIND, fit["item"]), _person_path(fit["item"]),
                _gear_path(fit["item"])):
            raise ValueError(f"draw {draw}: the fit of item {fit['item']} names other paths than its figure's")
        if fit["side"] != site["side"] or fit["z0"] != site["z0"]:
            raise ValueError(f"draw {draw}: item {fit['item']} was fitted at another place than its site item's")
        (kept if fit["fallback"] else fitted).append(fit)
    fitted.sort(key=lambda f: f["item"])
    for usd in sorted({fit["character"]["usd"] for fit in fitted}):     # each character's files once
        _check_files(next(fit["character"] for fit in fitted if fit["character"]["usd"] == usd))
    site_layer = None
    if any(fit["gear"] for fit in fitted):
        site_usd_path = (built.get("site") or {}).get("usd")
        if not isinstance(site_usd_path, str):
            raise ValueError(f"draw {draw}: built names no site layer (site usd), whose meshes the added gear copies")
        site_layer = Sdf.Layer.FindOrOpen(paths.check_allowed(site_usd_path))
        if site_layer is None:
            raise ValueError(f"draw {draw}: the site layer {site_usd_path} does not open")
    stage = Usd.Stage.CreateInMemory()
    layer = stage.GetRootLayer()
    path_value, people = {}, []
    for fit in fitted:
        character, animation = fit["character"], fit["animation"]
        UsdGeom.Imageable(stage.OverridePrim(fit["path"])).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        char_path, anim_path = f"{fit['person']}/{CHARACTER_NAME}", f"{fit['person']}/{ANIMATION_NAME}"
        for path, type_name in ((fit["person"], "Xform"), (char_path, ""), (anim_path, "SkelAnimation")):
            spec = Sdf.CreatePrimInLayer(layer, path)          # its ancestors stay overs of the stage's prims
            spec.specifier = Sdf.SpecifierDef
            if type_name:                                       # the character prim takes its referenced type
                spec.typeName = type_name
        person = UsdGeom.Xform(stage.GetPrimAtPath(fit["person"]))
        person.AddTransformOp().Set(Gf.Matrix4d(*(float(v) for row in fit["transform"] for v in row)))
        stage.GetPrimAtPath(char_path).GetReferences().AddReference(
            Sdf.Reference(paths.posix(paths.check_allowed(character["usd"])), Sdf.Path(character["default_prim"])))
        anim = UsdSkel.Animation(stage.GetPrimAtPath(anim_path))
        anim.CreateJointsAttr(Vt.TokenArray(animation["joints"]))
        anim.CreateTranslationsAttr(Vt.Vec3fArray([Gf.Vec3f(*t) for t in animation["translations"]]))
        anim.CreateRotationsAttr(Vt.QuatfArray([Gf.Quatf(q[0], Gf.Vec3f(*q[1:])) for q in animation["rotations"]]))
        anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(*s) for s in animation["scales"]]))
        skeleton = stage.GetPrimAtPath(f"{char_path}/{character['skeleton']}")
        if not skeleton or not skeleton.IsA(UsdSkel.Skeleton):
            raise ValueError(f"draw {draw}: {char_path}/{character['skeleton']} is not the character's Skeleton")
        UsdSkel.BindingAPI.Apply(skeleton).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
        meshes = []
        for rel in character["meshes"]:
            prim = stage.GetPrimAtPath(f"{char_path}/{rel}")
            if not prim or not prim.IsA(UsdGeom.Mesh):
                raise ValueError(f"draw {draw}: {char_path}/{rel} is not a Mesh of the character")
            scene_usd.apply_class_label(prim, WORKER_CLASS)
            meshes.append(str(prim.GetPath()))
            path_value[meshes[-1]] = fit["item"] + 1
        gear = _copy_gear(stage, site_layer, fit, workers[fit["item"]], draw) if fit["gear"] else []
        for mesh in gear:
            path_value[mesh] = fit["item"] + 1
        for mesh in meshes + gear:
            ancestor = stage.GetPrimAtPath(mesh).GetParent()
            while not ancestor.IsPseudoRoot():
                if any(a.GetName().lower().startswith("semantic") for a in ancestor.GetAttributes()):
                    raise ValueError(f"draw {draw}: {ancestor.GetPath()}, an ancestor of {mesh}, carries a label")
                ancestor = ancestor.GetParent()
        people.append({"item": fit["item"], "model": fit["model"], "person": fit["person"], "pose": fit["pose"],
                       "scale": fit["scale"], "shrink": fit["shrink"], "transform": fit["transform"],
                       "usd": character["usd"], "meshes": meshes + gear, "gear": gear})
    text = layer.ExportToString().encode("utf-8")
    paths.make_folder(os.path.dirname(out_path))
    paths.write_new(out_path, text)
    return {"format": LAYER_FORMAT, "draw": draw,
            "layer": {"path": paths.posix(out_path), "sha256": paths.sha256(text), "bytes": len(text)},
            "path_value": dict(sorted(path_value.items())), "hidden": [fit["path"] for fit in fitted],
            "people": people, "kept": sorted(fit["item"] for fit in kept),
            "counts": {"fitted": len(fitted), "kept": len(kept), "meshes": len(path_value),
                       "gear": sum(len(entry["gear"]) for entry in people)},
            "code": paths.code_hashes(*CODE_FILES), "versions": _versions()}


# ------------------------------------------------------------------------------------------- the fit rate

def fit_rate(plan_name: str, characters, draws=None) -> dict:
    """The fit of every browser worker of a plan's draws (module docstring); writes nothing. ValueError for a
    character whose adds is not stated, draw keys that the plan lacks and a plan of another scene."""
    began = time.perf_counter()
    characters = list(characters)
    for character in characters:
        _stated(character)
    plan, plan_sha256 = m5_stages.read_plan(plan_name)
    keys = [d["key"] for d in plan["draws"]]
    if draws is not None:
        unknown = sorted(set(draws) - set(keys))
        if unknown:
            raise ValueError(f"plan {plan_name} has no draws {', '.join(unknown)}")
    if plan.get("scene_id") != paths.SCENE_ID:
        raise ValueError(f"plan {plan_name} is of the scene {plan.get('scene_id')!r}, not {paths.SCENE_ID}")
    pkg = scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, paths.SCENE_ID))
    rows = []
    for plan_draw in plan["draws"]:
        if draws is not None and plan_draw["key"] not in draws:
            continue
        record = m5_stages.draw_record(plan["dataset"], plan_draw)
        page = clutter.page_layout(pkg, draw_usd._effective(pkg, record), plan_draw["scene_draw"])
        seeds = plan_draw["scene_draw"]["seeds"]
        for it in page.layout.items:
            if it["kind"] != WORKER_KIND:
                continue
            fit = fit_item(it, page.layout.side[it["id"]], seeds, characters)
            rows.append({"draw": plan_draw["key"], "item": it["id"],
                         **{key: fit[key] for key in ("pose", "model", "scale", "shrink", "excess_m", "fallback",
                                                      "order", "tries")}})
    total = len(rows)
    fitted = sum(not row["fallback"] for row in rows)
    rate = fitted / total if total else None
    by_model = {c["name"]: sum(row["model"] == c["name"] for row in rows) for c in characters}
    return {"format": FIT_FORMAT, "plan": plan_name, "plan_sha256": plan_sha256, "dataset": plan["dataset"],
            "characters": [{"name": c["name"], "usd": c["usd"], "sha256": c["files"][c["usd"]]["sha256"],
                            "adds": c["adds"]} for c in characters],
            "items": rows, "total": total, "fitted": fitted, "fallback": total - fitted, "rate": rate,
            "by_model": by_model, "report_below": FIT_REPORT_BELOW,
            "goes_to_user": rate is not None and rate < FIT_REPORT_BELOW, "box_tol_m": BOX_TOL_M,
            "shrink": list(SHRINK), "seconds": round(time.perf_counter() - began, 3),
            "code": paths.code_hashes(*CODE_FILES), "versions": _versions()}
