"""The scene of one frame record as labelled triangles, for the 2.5-D copy's ray caster (plan Task 2, spec 5.2).

build(pkg, record) assembles what the browser's label pass draws for the scene draw of a frame record (a frame record
of frame_ref.select_draws or a plan draw record: scene_draw and the storey records), the way draw_usd.py assembles a
draw stage, with Isaac's engine-free ports (scene_pkg, states, parts, clutter, meshes, labels), none of them copied:
- the body of every element that states.body_drawn keeps (geometry.bin's triangles through scene_pkg), its role's
  class (labels.class_of_role) and the value id + 1;
- the parts of parts.draw_parts: the boxes of columns and walls by meshes.box_mesh and their bars by meshes.bar_mesh
  (labels.PART_CLASS of their part), the ceiling plywood (plates by meshes.plate_mesh, beam boxes by box_mesh; class
  panel) and the page's shoring props as parts.prop_parts places them (class prop); a part carries its host's id + 1,
  a page prop the value E + i + 1 (E elements, i its index);
- the clutter of clutter.page_layout without a vehicle disc (the generator's call): each item's boxes by box_mesh and
  its cylinders as the page draws them (clutter_cylinder: three.js's 8-sided unit bar under the item part's yaw,
  lying along the yaw for axis 'u'), with its class (KIND_CLS) and the value id + 1; the items' ids run from E + P (P
  page props) in layout order, and a prop field's props (clutter.PROP_PARTS parts each) take the ids of
  page.field_prop_ids, which follow every item's (clutter_part_ids);
- the ground of app.js makeGround: a GROUND_SIZE_M square at min(0, the first storey's floor_top) - GROUND_DROP_M
  about the plan centre of the bounds, class ground and value 0 (ground_triangles).
The draw's effective states come from states.effective_for_draw of the record's requested states, its storey
records' mixed settings and its geometry seed, and must give the storey records' state, slab_above and floor, as
draw_usd._effective requires; otherwise build stops (ValueError) and nothing is rendered.

Each triangle has a tie tier in millimetres (tier_mm), the inset that Isaac's inset stage gives its face (labels.py
and inset.py): a body's labels.inset_of_role (slab 0, column and wall 0.2, stair and other 0.4, beam 0.6), a column's
or wall's panel labels.PANEL_INSET_M (0.5) and every other face 0 (the ceiling plywood too, which neither Isaac's inset
stage nor the browser's label pass offsets). kernel25d settles coplanar faces with it.

without_site(tris) gives the scene without site content (M5 design 5.12, the user's decision of 13 Dec 2026): the
build without its KIND_CLUTTER rows, the site items of clutter.page_layout (its material items and workers, classes
material and worker, and any prop field, class prop). The bodies, their parts, the ceiling plywood, the page's
standing props and the ground stay, each triangle with its order, corners, class, instance value and tier, so the
surfaces behind a removed item are drawn, not masked.

Interface: Tris(v, cls, inst, tier_mm, kind=None); KIND_BODY, KIND_PART, KIND_DECK, KIND_PROP, KIND_CLUTTER,
KIND_GROUND; load_package() -> scene_pkg.ScenePackage (cached); effective(pkg, record) -> states.Effective;
build(pkg, record) -> Tris; without_site(tris) -> Tris; body_tier(role) -> float; clutter_part_ids(item,
field_prop_ids) -> list[int]; clutter_cylinder(part) -> (32, 3, 3); ground_triangles(meta) -> (2, 3, 3);
counts(tris) -> dict.
scene_usd.py holds the ground's constants but imports pxr, so they are copied here with their source named.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import os
import sys

import numpy as np

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.append(_SAMEDATA)

import plan  # noqa: E402,F401  (it puts scripts/isaac on sys.path)
import clutter  # noqa: E402
import labels  # noqa: E402
import meshes  # noqa: E402
import parts  # noqa: E402
import paths  # noqa: E402
import scene_pkg  # noqa: E402
import states  # noqa: E402

KIND_BODY, KIND_PART, KIND_DECK, KIND_PROP, KIND_CLUTTER, KIND_GROUND = range(6)
KIND_NAMES = ("body", "part", "deck", "prop", "clutter", "ground")
CODE = labels.CODE
PANEL_TIER_MM = round(labels.PANEL_INSET_M * 1000, 6)        # 0.5
# copied from scripts/isaac/scene_usd.py (lines 89-93; it imports pxr): app.js makeGround's 700 m soil square, 5 cm
# under min(0, the first storey's floor_top), its two triangles as corner signs about the plan centre of the bounds
GROUND_SIZE_M = 700.0
GROUND_DROP_M = 0.05
GROUND_CORNERS = ((-1, 1), (-1, -1), (1, 1), (-1, -1), (1, -1), (1, 1))
_BOX_UV = {"panel": "merged", "kicker": "merged"}           # draw_usd's uv rules (geometry only matters here)


@dataclasses.dataclass(frozen=True, eq=False)
class Tris:
    """The labelled triangles of a frame: v (N, 3, 3) float64 corners in scene axes (z up, metres), cls (N,) uint8
    class codes (labels.CODE), inst (N,) int32 values of inst.png (instance id + 1; 0 for the ground), tier_mm (N,)
    float32 tie tiers and kind (N,) uint8 (KIND_*) or None. The arrays are converted to these dtypes on creation;
    ValueError for other shapes or lengths."""
    v: np.ndarray
    cls: np.ndarray
    inst: np.ndarray
    tier_mm: np.ndarray
    kind: np.ndarray | None = None

    def __post_init__(self):
        v = np.ascontiguousarray(self.v, np.float64)
        if v.ndim != 3 or v.shape[1:] != (3, 3):
            raise ValueError(f"Tris.v must be (N, 3, 3), not {v.shape}")
        fields = {"v": v, "cls": np.ascontiguousarray(self.cls, np.uint8),
                  "inst": np.ascontiguousarray(self.inst, np.int32),
                  "tier_mm": np.ascontiguousarray(self.tier_mm, np.float32)}
        if self.kind is not None:
            fields["kind"] = np.ascontiguousarray(self.kind, np.uint8)
        for name, value in fields.items():
            if name != "v" and value.shape != (len(v),):
                raise ValueError(f"Tris.{name} must be ({len(v)},), not {value.shape}")
            object.__setattr__(self, name, value)


@functools.lru_cache(maxsize=1)
def load_package() -> scene_pkg.ScenePackage:
    """The base scene package (scene_pkg.load_scene of paths.SCENES_DIR/paths.SCENE_ID), read once."""
    return scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, paths.SCENE_ID))


def _name(record: dict) -> str:
    return str(record.get("draw", record.get("key")))


def effective(pkg: scene_pkg.ScenePackage, record: dict) -> states.Effective:
    """The draw's effective states, as draw_usd._effective gives and checks them: states.effective_for_draw(
    pkg.elements, n, scene_draw.requested, [s.mixed of the storey records], scene_draw.seeds.geometry) with n the
    number of storey records. ValueError when n is not the scene's storey count or when the storey records' state,
    slab_above and floor are not the port's."""
    storeys, draw = record["storeys"], record["scene_draw"]
    n = len(storeys)
    if n != len(pkg.meta["storeys"]):
        raise ValueError(f"draw {_name(record)}: {n} storey records for the {len(pkg.meta['storeys'])} storeys of the "
                         f"scene")
    eff = states.effective_for_draw(pkg.elements, n, draw["requested"], [s["mixed"] for s in storeys],
                                    draw["seeds"]["geometry"])
    if [(s["state"], s["slab_above"], s["floor"]) for s in storeys] != list(zip(eff.state, eff.slab_above, eff.floor)):
        raise ValueError(f"draw {_name(record)}: the storey records' states are not the port's "
                         f"({[s['state'] for s in storeys]} against {eff.state})")
    return eff


def body_tier(role: str) -> float:
    """The tie tier (mm) of an element body of role: labels.inset_of_role in millimetres (ValueError for a role that
    labels does not know)."""
    return round(labels.inset_of_role(role) * 1000, 6)


def _tris(mesh: meshes.Mesh) -> np.ndarray:
    return np.asarray(mesh.points, np.float64).reshape(-1, 3, 3)


def clutter_part_ids(item: dict, field_prop_ids: dict) -> list[int]:
    """The instance id of each part of a clutter item, as app.js buildClutter gives them: the item's id, except for a
    prop field, whose part j belongs to its prop j // clutter.PROP_PARTS with that prop's id of field_prop_ids."""
    n = len(item["parts"])
    if item["kind"] == "prop_field":
        ids = field_prop_ids[item["id"]]
        return [ids[j // clutter.PROP_PARTS] for j in range(n)]
    return [item["id"]] * n


def clutter_cylinder(part: dict) -> np.ndarray:
    """A clutter cylinder as app.js buildClutter draws it, (32, 3, 3) in scene axes: three.js's unit bar
    (meshes._UNIT_BAR, CylinderGeometry(0.5, 0.5, 1, 8, 1)) scaled (sx, sz, sy) and turned by R_y(yaw) for axis 'z',
    scaled (sz, sx, sy), turned by R_z(-pi/2) and then R_y(yaw) for axis 'u' (lying along the yaw), and moved to the
    part's centre; three.js (x, y, z) is the scene's (x, z, -y). The geometry of m4_checks.page_bar, written with
    matrices (m4_checks is not imported: its imports reach far beyond the engine-free ports)."""
    position, _, _, index = meshes._UNIT_BAR
    base = position.astype(np.float64)[index]
    yaw = float(part.get("yaw") or 0.0)
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])          # about three.js's y (the scene's z)
    if part["axis"] == "u":
        lie = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # about three.js's z by -pi/2
        m = turn @ lie @ np.diag((part["sz"], part["sx"], part["sy"]))
    else:
        m = turn @ np.diag((part["sx"], part["sz"], part["sy"]))
    three = base @ m.T + np.array([part["cx"], part["cz"], -part["cy"]])
    return np.column_stack((three[:, 0], -three[:, 2], three[:, 1])).reshape(-1, 3, 3)


def ground_triangles(meta: dict) -> np.ndarray:
    """app.js makeGround's soil as (2, 3, 3): a GROUND_SIZE_M square at min(0, storeys[0].floor_top, 0 when missing)
    - GROUND_DROP_M about the plan centre of meta["bounds"], its corners in GROUND_CORNERS order."""
    storeys = meta["storeys"]
    top = storeys[0].get("floor_top") if storeys else None
    z = min(0.0, 0.0 if top is None else float(top)) - GROUND_DROP_M
    low, high = meta["bounds"]["min"], meta["bounds"]["max"]
    cx, cy = (low[0] + high[0]) / 2, (low[1] + high[1]) / 2
    half = GROUND_SIZE_M / 2
    return np.array([(cx + sx * half, cy + sy * half, z) for sx, sy in GROUND_CORNERS], np.float64).reshape(-1, 3, 3)


def build(pkg: scene_pkg.ScenePackage, record: dict) -> Tris:
    """The labelled triangles of the scene draw of record (module docstring), in this order: bodies in element order,
    the columns' and walls' parts host by host (boxes, then bars), the ceiling plywood, the page's props, the clutter
    in layout order and the ground. ValueError from effective when the record's states are not the port's."""
    eff = effective(pkg, record)
    groups = []                                # (triangles (T, 3, 3), class code, inst value, tier mm, kind)
    for el in pkg.elements:
        if el.count > 0 and states.body_drawn(el, eff):
            tris = scene_pkg.element_vertices(pkg, el)[:, :3].astype(np.float64).reshape(-1, 3, 3)
            groups.append((tris, CODE[labels.class_of_role(el.role)], el.id + 1, body_tier(el.role), KIND_BODY))
    drawn = parts.draw_parts(pkg, eff)
    for host, vp in drawn.vertical.items():
        for b in vp.boxes:
            mesh = meshes.box_mesh(b.cx, b.cy, b.cz, b.sx, b.sy, b.sz, b.yaw, _BOX_UV.get(b.part, "instanced"))
            groups.append((_tris(mesh), CODE[labels.PART_CLASS[b.part]], host + 1,
                           PANEL_TIER_MM if b.part == "panel" else 0.0, KIND_PART))
        for r in vp.bars:
            groups.append((_tris(meshes.bar_mesh(r.x, r.y, r.z0, r.z1, r.size)), CODE[labels.PART_CLASS["bar"]],
                           host + 1, 0.0, KIND_PART))
    for host, items in drawn.deck.items():
        for it in items:
            mesh = (meshes.plate_mesh(it.ring, it.holes, it.z0, it.z1) if isinstance(it, parts.Plate)
                    else meshes.box_mesh(it.cx, it.cy, it.cz, it.sx, it.sy, it.sz, it.yaw, "merged"))
            groups.append((_tris(mesh), CODE[labels.PART_CLASS["deck"]], host + 1, 0.0, KIND_DECK))
    for prop in drawn.props:
        for pp in parts.prop_parts(prop):
            mesh = (meshes.bar_mesh(pp.x, pp.y, pp.z0, pp.z1, pp.size) if pp.shape == "cyl" else
                    meshes.box_mesh(pp.x, pp.y, (pp.z0 + pp.z1) / 2, pp.size, pp.size, pp.z1 - pp.z0, 0.0, "instanced"))
            groups.append((_tris(mesh), CODE[labels.PART_CLASS["prop"]], prop.id + 1, 0.0, KIND_PROP))
    page = clutter.page_layout(pkg, eff, record["scene_draw"])
    if page.first_id != len(pkg.elements) + len(drawn.props):
        raise ValueError(f"draw {_name(record)}: the clutter ids start at {page.first_id}, not after the "
                         f"{len(drawn.props)} page props")
    for it in page.layout.items:
        for p, ident in zip(it["parts"], clutter_part_ids(it, page.field_prop_ids)):
            tris = (_tris(meshes.box_mesh(p["cx"], p["cy"], p["cz"], p["sx"], p["sy"], p["sz"],
                                          float(p.get("yaw") or 0.0), "instanced"))
                    if p["shape"] == "box" else clutter_cylinder(p))
            groups.append((tris, CODE[it["cls"]], ident + 1, 0.0, KIND_CLUTTER))
    groups.append((ground_triangles(pkg.meta), CODE["ground"], 0, 0.0, KIND_GROUND))
    groups = [g for g in groups if len(g[0])]
    sizes = [len(g[0]) for g in groups]
    inst = np.repeat(np.array([g[2] for g in groups], np.int64), sizes)
    if inst.max() > 65535:
        raise ValueError(f"draw {_name(record)}: instance value {inst.max()} does not fit inst.png's 16 bits")
    return Tris(v=np.concatenate([g[0] for g in groups]),
                cls=np.repeat(np.array([g[1] for g in groups], np.uint8), sizes), inst=inst,
                tier_mm=np.repeat(np.array([g[3] for g in groups], np.float32), sizes),
                kind=np.repeat(np.array([g[4] for g in groups], np.uint8), sizes))


def without_site(tris: Tris) -> Tris:
    """tris without its site items (module docstring): the KIND_CLUTTER rows are dropped, and every other triangle
    keeps its order, corners, class, instance value, tier and kind. tris itself is not changed. ValueError when tris
    has no kinds (Tris.kind None), since its site rows cannot be told apart then."""
    if tris.kind is None:
        raise ValueError("without_site needs the triangles' kinds to find the site items, and Tris.kind is None")
    keep = tris.kind != KIND_CLUTTER
    return Tris(v=tris.v[keep], cls=tris.cls[keep], inst=tris.inst[keep], tier_mm=tris.tier_mm[keep],
                kind=tris.kind[keep])


def counts(tris: Tris) -> dict:
    """{"triangles": N, "by_kind": {kind name: triangles}} of a build, for the meta records."""
    out = {"triangles": int(len(tris.cls))}
    if tris.kind is not None:
        found = np.bincount(tris.kind, minlength=len(KIND_NAMES))
        out["by_kind"] = {name: int(found[k]) for k, name in enumerate(KIND_NAMES)}
    return out
