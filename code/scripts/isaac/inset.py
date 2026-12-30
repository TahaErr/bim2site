"""The tie inset: the browser's order on coplanar faces for RTX, which has no polygon offset.

The browser's label pass settles coplanar faces with polygon offsets (sensors.js makeLabelMaterials and
datagen_render.js idMaterial): slab and ground none, stair and other (1, 2), beam (2, 6), column and wall (0, 16).
Here each non-slab element's faces move inward along their own stored normals by the element's tie tier x
labels.TIE_STEP_M (0.2 mm): slab 0, column and wall 1, stair and other 2, beam 3. On coplanar faces a slab then wins
over every other element, a column or wall over a stair, other element or beam, and a stair or other element over a
beam. That is the browser's order, except near head-on views, where the browser lets a beam or stair win over a
coplanar column or wall. Column against wall stays a tie, as in the browser.

A move along each face's own normal, unlike a scale about the obb centre, also moves inward the faces of non-convex
elements (stair risers) whose normals point toward the centre. It leaves gaps of at most eps at concave edges, through
which only the same element can be seen. Normals and uv are kept. An element's eps is capped at 0.25 x min(2a, 2b,
z1 - z0), its obb sizes and its height, so that a thin box keeps at least half of its thickness; in the base scene the
cap never binds (the smallest cap is 12.5 mm). The largest inset (0.6 mm) changes depth by up to
0.6 mm / cos(incidence), so Task 11 takes depth from an inset-free copy of the scene.
"""
from __future__ import annotations

import numpy as np

import labels
import scene_pkg


def inset_vertices(points: np.ndarray, normals: np.ndarray, eps: float) -> np.ndarray:
    """New (n, 3) float64 points, points - eps x normals: each point moves eps against its unit normal (inward for an
    outward normal). ValueError when eps is negative or NaN."""
    if not eps >= 0:                                   # also refuses NaN
        raise ValueError(f"inset eps {eps!r} must be >= 0")
    return np.asarray(points, dtype=np.float64) - eps * np.asarray(normals, dtype=np.float64)


def element_eps(el: scene_pkg.Element) -> float:
    """How far (m) the element's faces move inward: 0.0 for a slab, else labels.inset_of_role(el.role) capped at
    0.25 x min(2a, 2b, z1 - z0), with a and b the obb half-lengths. ValueError for a non-slab element without an obb
    (and, from labels.inset_of_role, for a role outside labels.TIE_TIER)."""
    if el.role == "slab":
        return 0.0
    if el.obb is None:
        raise ValueError(f"element {el.id} ({el.role}) has no obb to cap its inset")
    cap = 0.25 * min(2 * el.obb["a"], 2 * el.obb["b"], el.z1 - el.z0)
    return float(min(labels.inset_of_role(el.role), cap))


def inset_element(pkg: scene_pkg.ScenePackage, el: scene_pkg.Element) -> tuple[np.ndarray, float]:
    """(points, eps): the element's rows of geometry.bin moved by inset_vertices with their stored normals (columns 3
    to 5) and eps = element_eps(el); points is a new (count, 3) float64 array."""
    eps = element_eps(el)
    rows = scene_pkg.element_vertices(pkg, el)
    return inset_vertices(rows[:, :3], rows[:, 3:6], eps), eps
