"""The scene package reader: scene.json and geometry.bin as scripts/cmp728/sim3d/CONTRACT.md defines them.

load_scene passes the folder and each file through paths.check_allowed before it opens them. It refuses (ValueError)
a package with six defects: another format string, a twin scene (a source.twin key), a geometry.bin that is not
32 x vertex_count bytes, an element id that differs from its position, an element vertex count that is not a multiple
of 3, and an element geom range past the end of geometry.bin.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os

import numpy as np

import paths

FORMAT = "cmp728-sim3d-scene/1"
FLOATS_PER_VERTEX = 8                          # position x y z, normal x y z, uv u v
BYTES_PER_VERTEX = 4 * FLOATS_PER_VERTEX       # little-endian float32


@dataclasses.dataclass(frozen=True)
class Element:
    """One scene.json element. first and count are its geom range in geometry.bin (count 0: a split slab's part).
    footprint and holes are a slab's plan polygon and openings as rings, tuples of (x, y) float tuples: footprint is
    one ring or None, holes a tuple of rings; scene.json gives them for slabs only, and None and () stand for a null
    or missing value."""
    id: int
    guid: str
    ifc: str
    role: str
    storey: int
    z0: float
    z1: float
    obb: dict | None
    first: int
    count: int
    footprint: tuple[tuple[float, ...], ...] | None = None
    holes: tuple[tuple[tuple[float, ...], ...], ...] = ()


@dataclasses.dataclass(frozen=True)
class ScenePackage:
    """A loaded package. meta is scene.json without "elements"; vertices are geometry.bin's rows, (N, 8) float32
    and read-only; sha256 holds the hex digests of scene.json and geometry.bin; bounds_min and bounds_max are
    scene.json's bounds, (x, y, z) floats."""
    scene_id: str
    folder: str
    meta: dict
    elements: tuple[Element, ...]
    vertices: np.ndarray
    sha256: dict[str, str]
    bounds_min: tuple[float, ...]
    bounds_max: tuple[float, ...]


def load_scene(folder: str) -> ScenePackage:
    """Read and check the scene package in folder; ValueError for one of the six defects of the module docstring."""
    folder = paths.check_allowed(folder)
    scene_path = os.path.join(folder, "scene.json")
    raw = paths.read_bytes(scene_path)
    scene = json.loads(raw.decode("utf-8"))
    if scene.get("format") != FORMAT:
        raise ValueError(f"{scene_path}: format {scene.get('format')!r}, expected {FORMAT!r}")
    if "twin" in (scene.get("source") or {}):
        raise ValueError(f"{scene_path}: a twin scene (source.twin); only base scenes are read")
    vertex_count = scene["geometry"]["vertex_count"]
    elements = tuple(_element(pos, rec, vertex_count, scene_path) for pos, rec in enumerate(scene["elements"]))
    geo_path = paths.check_allowed(os.path.join(folder, "geometry.bin"))
    size = os.path.getsize(geo_path)
    if size != BYTES_PER_VERTEX * vertex_count:
        raise ValueError(f"{geo_path}: {size} bytes, expected {BYTES_PER_VERTEX} x {vertex_count}")
    vertices = np.fromfile(paths.check_allowed(geo_path), "<f4").reshape(-1, FLOATS_PER_VERTEX)
    vertices.flags.writeable = False
    geo_sha256 = hashlib.sha256(paths.read_bytes(geo_path)).hexdigest()
    return ScenePackage(scene_id=os.path.basename(folder), folder=folder,
                        meta={k: v for k, v in scene.items() if k != "elements"}, elements=elements,
                        vertices=vertices,
                        sha256={"scene.json": hashlib.sha256(raw).hexdigest(), "geometry.bin": geo_sha256},
                        bounds_min=tuple(float(v) for v in scene["bounds"]["min"]),
                        bounds_max=tuple(float(v) for v in scene["bounds"]["max"]))


def _element(pos: int, rec: dict, vertex_count: int, scene_path: str) -> Element:
    first, count = rec["geom"]
    if rec["id"] != pos:
        raise ValueError(f"{scene_path}: the element at position {pos} has id {rec['id']}")
    if count % 3:
        raise ValueError(f"{scene_path}: element {pos} has {count} vertices, not a multiple of 3")
    if first < 0 or count < 0 or first + count > vertex_count:
        raise ValueError(f"{scene_path}: element {pos} geom [{first}, {count}] runs past {vertex_count} vertices")
    footprint = rec.get("footprint")
    return Element(id=pos, guid=rec["guid"], ifc=rec["ifc"], role=rec["role"], storey=rec["storey"],
                   z0=float(rec["z0"]), z1=float(rec["z1"]), obb=rec["obb"], first=first, count=count,
                   footprint=None if footprint is None else _ring(footprint),
                   holes=tuple(_ring(hole) for hole in rec.get("holes") or ()))


def _ring(points) -> tuple[tuple[float, ...], ...]:
    """A plan ring of scene.json, [[x, y], ...], as a tuple of (x, y) float tuples."""
    return tuple(tuple(float(c) for c in point) for point in points)


def element_vertices(pkg: ScenePackage, el: Element) -> np.ndarray:
    """The element's rows of geometry.bin, (count, 8) float32 (a read-only view)."""
    return pkg.vertices[el.first:el.first + el.count]
