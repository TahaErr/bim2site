"""Class names and codes of the browser's label pass, the class of each element role, and the tie tiers.

Class codes are positions in datagen_post.CLASSES (0 ground to 12 worker); sky is 255. An element's class follows the
browser (app.js groupKey and bodyClass, datagen_post.allowed_classes): a column, wall, beam or slab has its own class,
and a stair or other element has the class "stair" (code 5, the browser's class for stairs and other elements).

The tie tiers give the browser's order on coplanar faces (Task 4): slab 0, column and wall 1, stair and other 2,
beam 3. Each non-slab element's faces move inward along their own normals by tier x TIE_STEP_M.

PART_CLASS gives the class of each kind of part of the construction states (app.js buildParts): column and wall
panels and the ceiling plywood (deck) are "panel", soldiers and clamps "formwork", ties and bars "rebar", kickers
"kicker" and the shoring props "prop". In the inset flavour of a draw stage, each column and wall panel box is
PANEL_INSET_M smaller on each face, about its centre, so that a slab's top face wins over the coplanar panel tops as in
the browser, where the panels' polygon offset (1, 4) lies between the stair's (1, 2) and the beam's (2, 6): 0.5 mm lies
between the stair and beam insets, 0.4 mm and 0.6 mm.
"""
from __future__ import annotations

import paths  # noqa: F401  (first: it puts scripts/cmp728 and scripts/cmp728/sim3d on sys.path)
import datagen_post  # frozen CMP 728 code, imported read-only; needs paths first

CLASSES: tuple[str, ...] = tuple(datagen_post.CLASSES)
SKY = datagen_post.SKY
CODE: dict[str, int] = {name: code for code, name in enumerate(CLASSES)}
TIE_STEP_M = 0.0002
TIE_TIER = {"slab": 0, "column": 1, "wall": 1, "stair": 2, "other": 2, "beam": 3}
PART_CLASS = {"panel": "panel", "deck": "panel", "soldier": "formwork", "clamp": "formwork", "tie": "rebar",
              "bar": "rebar", "kicker": "kicker", "prop": "prop"}
PANEL_INSET_M = 0.0005                         # the inset of each face of a column's or wall's panel box (m)

_CLASS_OF_ROLE = {"slab": "slab", "beam": "beam", "column": "column", "wall": "wall", "stair": "stair",
                  "other": "stair"}


def class_of_role(role: str) -> str:
    """The label class name of an element role; ValueError for a role that CONTRACT.md does not define."""
    if role not in _CLASS_OF_ROLE:
        raise ValueError(f"unknown element role {role!r}")
    return _CLASS_OF_ROLE[role]


def inset_of_role(role: str) -> float:
    """How far (m) an element's faces move inward: its tier x TIE_STEP_M."""
    if role not in TIE_TIER:
        raise ValueError(f"unknown element role {role!r}")
    return TIE_TIER[role] * TIE_STEP_M
