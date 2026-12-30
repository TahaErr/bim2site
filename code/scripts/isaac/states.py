"""The construction states of the browser simulator: the model-2 logic of stages.js (scripts/cmp728/sim3d/web, frozen),
ported line by line for the Isaac Sim tool.

A scene draw gives each storey k one of the nine STOREY_STATES keys. resolve_storeys applies rule 1 (nothing stands
above the first storey whose slab above is not cast), is_valid_combination and enumerate_combinations give the two
lists of combinations ('rules' and 'realistic'), and assign_mixed gives each column and wall of a stripping or
erection storey its own state along the storey's front. effective_for_draw follows the page's applyStates (app.js
434-445): a stripping or erection storey without settings gets the page's defaults, and one assign_mixed per such
storey goes into the element map. is_vertical, state_of_element, open_faces_of, element_exists and ceiling_above
are the per-element rules of stages.js; body_drawn says whether the page draws an element's own body (app.js 429-430
and 448-454), and instance_state is the state of the instance records (datagen_run.js describeInstances, 646-676).

An element is any object with the attributes id, role, storey and obb (scene_pkg.Element, for one). Indices follow
JavaScript: an index outside 0 to n - 1 reads as undefined (None), never as Python's wraparound. Ranks use math.cos
and math.sin where stages.js uses Math.cos and Math.sin; they differ from V8's by an ulp at times, which changed no
rank in the comparisons with node in tests/test_states.py. Everything else follows node bit for bit (jsnum).

Left out: the legacy STATES and resolveStates (no caller outside stages.js's tests), overrideMap with the element
override (the replay draws), and the page's Turkish names and warnings; resolve_storeys records the storeys that rule
1 emptied instead of a warning. A value that JSON cannot give (a string where stages.js reads a number) raises
TypeError. The module needs the standard library and jsnum only.
"""
from __future__ import annotations

import dataclasses
import math
import numbers

import jsnum

STOREY_STATES = ("concrete", "stripping", "formwork_cast", "concrete_open", "formwork_open", "formwork_deck",
                 "erection", "starter_bars", "empty")
SLAB_CAST = ("concrete", "stripping", "formwork_cast")          # the slab above the storey is cast
STAIRS_EXIST = ("concrete", "concrete_open", "stripping", "formwork_cast")
SHORING_STATES = ("formwork_deck",)                              # props and the ceiling formwork under the slab above
MIXED_STATES = ("stripping", "erection")                         # storeys whose columns and walls differ (a front)
ELEMENT_STATES = ("concrete", "formwork", "starter_bars", "stripping_partial", "erection_partial")
FACES = ("+u", "-u", "+v", "-v")                                 # a column's or wall's side faces in its own frame
BODY_STATES = ("concrete", "stripping_partial")                  # the element states that keep the body (app.js 429)

_FORMS_UNDER_SLAB = ("stripping", "formwork_cast")               # rule 3: formwork standing under a cast slab
_STRIPPED_COLUMNS = ("concrete", "stripping", "concrete_open")   # rule 3: columns stripped, wholly or partly
_ELEMENT_OF_STOREY = {"concrete": "concrete", "concrete_open": "concrete", "formwork_cast": "formwork",
                      "formwork_open": "formwork", "formwork_deck": "formwork", "starter_bars": "starter_bars"}
_MIXED_ELEMENT = {"stripping": ("concrete", "formwork", "stripping_partial"),     # advanced, not yet, half
                  "erection": ("formwork", "starter_bars", "erection_partial")}
_HALF_STATES = ("stripping_partial", "erection_partial")
_FLOORS = ("slab", "beam")
_OBB_KEYS = ("ux", "uy", "a", "b", "cx", "cy")


@dataclasses.dataclass
class Effective:
    """The states of one scene draw: resolveStoreys' output with app.js's element map and scene seed (model 2).
    state[k] is storey k's STOREY_STATES key, slab_above[k] says whether the slab above storey k is cast and floor[k]
    whether storey k's floor slab exists; mixed[k] holds the settings object given for a stripping or erection storey,
    else None. element maps the id of a column or wall of a mixed storey to (its state, its open faces in FACES order),
    in rank order storey by storey; scene_seed is the draw's geometry seed, and emptied lists the storeys that rule 1
    emptied."""
    state: list[str]
    slab_above: list[bool]
    floor: list[bool]
    mixed: list[dict | None]
    element: dict[int, tuple[str, tuple[str, ...]]]
    scene_seed: int
    emptied: list[int]


def resolve_storeys(n: int, requested, mixed=()) -> Effective:
    """stages.js resolveStoreys for n storeys: requested[k] when it is a STOREY_STATES key, else "empty" (a missing or
    unknown key, the old "formwork" and "none" included); then rule 1 empties every storey above the first one whose
    state is not in SLAB_CAST, and emptied lists the storeys it changed. slab_above[k] = state[k] in SLAB_CAST,
    floor[k] = k == 0 or slab_above[k - 1], and mixed[k] is the very object given for a stripping or erection storey
    (None when none is given) and None for any other. element is empty and scene_seed 0."""
    state = [s if s in STOREY_STATES else "empty" for s in (jsnum.at(requested, k) for k in range(n))]
    cause = next((k for k, s in enumerate(state) if s not in SLAB_CAST), None)
    emptied = [k for k in range(n) if cause is not None and k > cause and state[k] != "empty"]
    for k in emptied:
        state[k] = "empty"
    slab_above = [s in SLAB_CAST for s in state]
    floor = [k == 0 or slab_above[k - 1] for k in range(n)]
    settings = [jsnum.at(mixed, k) if s in MIXED_STATES else None for k, s in enumerate(state)]
    return Effective(state=state, slab_above=slab_above, floor=floor, mixed=settings, element={}, scene_seed=0,
                     emptied=emptied)


def _realistic(list_name) -> bool:
    """False for 'rules', True for 'realistic'; ValueError for any other list name (stages.js isRealisticList)."""
    if list_name == "rules" or list_name == "realistic":
        return list_name == "realistic"
    raise ValueError(f"unknown combination list {list_name!r}: use 'rules' or 'realistic'")


def _breaks_at(seq, k: int, realistic: bool) -> bool:
    """stages.js breaksAt: whether storey k of seq breaks a rule, judged on the storeys below it: an unknown key; rule
    1 (support); in the realistic list also rule 3 (no stripped columns above formwork under a cast slab) and rule 4
    (storey 0 and a storey on a cast slab are not empty)."""
    s = seq[k]
    if s not in STOREY_STATES:
        return True
    if k > 0 and s != "empty" and seq[k - 1] not in SLAB_CAST:                         # rule 1
        return True
    if not realistic:
        return False
    if s in _STRIPPED_COLUMNS and any(seq[j] in _FORMS_UNDER_SLAB for j in range(k)):  # rule 3
        return True
    return s == "empty" and (k == 0 or seq[k - 1] in SLAB_CAST)                       # rule 4


def is_valid_combination(seq, list_name: str) -> bool:
    """stages.js isValidCombination: whether seq (one key per chosen storey, bottom to top) is in the list: no storey
    breaks a rule and one storey at least is not empty. False for a seq that is not a list or tuple; ValueError for a
    list name other than 'rules' and 'realistic', checked first."""
    realistic = _realistic(list_name)
    if not isinstance(seq, (list, tuple)):
        return False
    if any(_breaks_at(seq, k, realistic) for k in range(len(seq))):
        return False
    return any(s != "empty" for s in seq)


def enumerate_combinations(n: int, list_name: str) -> list[tuple[str, ...]]:
    """stages.js enumerateCombinations: every valid combination of n storeys in the list, in STOREY_STATES order with
    storey 0 most significant; a branch is left at its first broken storey. n = 0 gives none. ValueError for an
    unknown list name and for an n that is not a whole number >= 0 (an integral float counts, a bool does not)."""
    realistic = _realistic(list_name)
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
        raise ValueError(f"the storey count must be a whole number >= 0, not {n!r}")
    out = []
    seq = [None] * int(n)

    def walk(k: int) -> None:
        if k == len(seq):
            if is_valid_combination(seq, list_name):
                out.append(tuple(seq))
            return
        for s in STOREY_STATES:
            seq[k] = s
            if not _breaks_at(seq, k, realistic):
                walk(k + 1)

    walk(0)
    return out


def assign_mixed(elements, k, kind, *, share, front_dir, front_seed, half_share=0.15, jitter=0.1,
                 scene_seed=0) -> dict[int, tuple[str, tuple[str, ...]]]:
    """stages.js assignMixed: the states of the columns and walls of storey k (strictly equal, with a usable obb) while
    storey k is kind ('stripping' or 'erection'; ValueError otherwise), as {id: (state, open faces)} in rank order.

    Each element's key is the projection of its obb centre on (cos front_dir, sin front_dir) plus jitter x (max - min
    projection) x U(-1, 1), the draw from mulberry32(seed_for(seed_for(front_seed, k), id)); keys sort by (key, id).
    The m = Math.round(share x N) lowest ranks have advanced and the rest have not; when 0 < m < N, the h =
    Math.round(half_share x N) ranks from m - ceil(h / 2) to m + floor(h / 2) - 1 (clipped) take the half state, whose
    open faces come from mulberry32(seed_for(seed_for(scene_seed, id), "faces")). share and half_share are clipped to
    [0, 1]; a None or non-finite share, front_dir, half_share or jitter falls back to 0, 0, 0.15 and 0.1."""
    roles = _MIXED_ELEMENT.get(kind) if isinstance(kind, str) else None
    if roles is None:
        raise ValueError(f"assign_mixed: the storey state must be 'stripping' or 'erection', not {kind!r}")
    ahead, behind, half = roles
    direction = _number_or(front_dir, 0.0)
    dx, dy = math.cos(direction), math.sin(direction)
    ranked = []                                # (id, the projection of its obb centre), in input order
    for el in elements:
        if not is_vertical(el) or el.storey != k:
            continue
        centre = _obb_centre(el.obb)
        if centre is not None:
            ranked.append((el.id, centre[0] * dx + centre[1] * dy))
    out = {}
    count = len(ranked)
    if count == 0:
        return out
    lo, hi = math.inf, -math.inf
    for _, at in ranked:
        lo, hi = min(lo, at), max(hi, at)
    amp = _number_or(jitter, 0.1) * (hi - lo)
    stream = jsnum.seed_for(front_seed, k)
    keyed = sorted((at + amp * jsnum.uniform(jsnum.mulberry32(jsnum.seed_for(stream, i)), -1, 1), i)
                   for i, at in ranked)
    m = int(jsnum.js_round(_clip01(_number_or(share, 0.0)) * count))
    h = 0 if m in (0, count) else int(jsnum.js_round(_clip01(_number_or(half_share, 0.15)) * count))
    h0, h1 = max(0, m - (h + 1) // 2), min(count, m + h // 2)
    for r, (_, i) in enumerate(keyed):
        if h0 <= r < h1:
            out[i] = (half, _draw_open_faces(scene_seed, i))
        else:
            out[i] = (ahead if r < m else behind, ())
    return out


def _draw_open_faces(scene_seed, element_id) -> tuple[str, ...]:
    """stages.js drawOpenFaces: the count integer(1, 4), then a Fisher-Yates shuffle of FACES; the first count faces
    of the shuffle, in FACES order."""
    rng = jsnum.mulberry32(jsnum.seed_for(jsnum.seed_for(scene_seed, element_id), "faces"))
    count = jsnum.integer(rng, 1, 4)
    order = list(FACES)
    for i in range(len(order) - 1, 0, -1):
        j = jsnum.integer(rng, 0, i + 1)
        order[i], order[j] = order[j], order[i]
    return tuple(f for f in FACES if f in order[:count])


def effective_for_draw(elements, n: int, requested, mixed, scene_seed) -> Effective:
    """The states of a scene draw as app.js applyStates (434-445) builds them. A storey whose requested key is
    'stripping' or 'erection' keeps its settings mixed[k], or gets the page's mixedDefault(k) = {share 0.5, frontDir
    0, frontSeed k + 1, halfShare 0.15} when they are missing or falsy in JavaScript's sense (None, for one); any other
    storey's settings are dropped. resolve_storeys then gives the states, and for every storey still stripping or
    erecting one assign_mixed (its settings, with scene_seed) goes into the element map, storey by storey."""
    settings = []
    for k in range(n):
        given = jsnum.at(mixed, k)
        settings.append((given if jsnum.truthy(given) else _mixed_default(k))
                        if jsnum.at(requested, k) in MIXED_STATES else None)
    eff = resolve_storeys(n, requested, settings)
    eff.scene_seed = scene_seed
    for k in range(n):
        if eff.state[k] not in MIXED_STATES:
            continue
        opts = settings[k] if isinstance(settings[k], dict) else {}    # a spread of anything else holds no setting
        eff.element.update(assign_mixed(
            elements, k, eff.state[k], share=opts.get("share"), front_dir=opts.get("frontDir"),
            front_seed=opts.get("frontSeed"), half_share=opts.get("halfShare", 0.15), jitter=opts.get("jitter", 0.1),
            scene_seed=scene_seed))
    return eff


def _mixed_default(k: int) -> dict:
    """app.js mixedDefault(k): a storey set to stripping or erection starts half advanced, its front along +x."""
    return {"share": 0.5, "frontDir": 0, "frontSeed": k + 1, "halfShare": 0.15}


def is_vertical(el) -> bool:
    """stages.js isVertical: role column or wall."""
    return el is not None and el.role in ("column", "wall")


def state_of_element(el, eff: Effective) -> str | None:
    """stages.js stateOfElement: a column's or wall's state, or None when it does not stand. On a stripping or
    erection storey its element map entry, else the state not yet advanced; on any other storey its storey's
    (concrete and concrete_open: concrete; formwork_cast, formwork_open and formwork_deck: formwork; starter_bars:
    starter_bars; empty and a storey outside the storeys: None). Any other role gives None."""
    if not is_vertical(el) or eff is None:
        return None
    st = jsnum.at(eff.state, jsnum.js_number(el.storey))
    roles = _MIXED_ELEMENT.get(st)
    if roles is None:
        return _ELEMENT_OF_STOREY.get(st)
    own = eff.element.get(el.id)
    return own[0] if own is not None and own[0] in ELEMENT_STATES else roles[1]


def open_faces_of(el, eff: Effective) -> tuple[str, ...]:
    """stages.js openFacesOf: the open faces of a column or wall in a half state, from its element map entry, in
    FACES order; () in any other state."""
    if state_of_element(el, eff) not in _HALF_STATES:
        return ()
    faces = eff.element[el.id][1]
    return tuple(f for f in FACES if f in faces) if isinstance(faces, (list, tuple)) else ()


def element_exists(el, eff: Effective) -> bool:
    """stages.js elementExists (model 2): a slab or beam exists on storey 0 or below, on a storey that is no whole
    number, and where slab_above[storey - 1] holds; a column or wall while it has a state; any other element while its
    storey's state is in STAIRS_EXIST."""
    if el is None or eff is None:
        return False
    s = jsnum.js_number(el.storey)
    if el.role in _FLOORS:
        if not s.is_integer() or s <= 0:
            return True
        return bool(jsnum.at(eff.slab_above, s - 1))
    if is_vertical(el):
        return state_of_element(el, eff) is not None
    return jsnum.at(eff.state, s) in STAIRS_EXIST


def ceiling_above(eff: Effective, k) -> bool:
    """stages.js ceilingAbove: whether the slab above storey k stands, cast or as its formwork (a SHORING_STATES
    storey); the has_slab_above of the storey's column and wall parts, never their existence."""
    if eff is None:
        return False
    return bool(jsnum.at(eff.slab_above, k)) or jsnum.at(eff.state, k) in SHORING_STATES


def body_drawn(el, eff: Effective) -> bool:
    """Whether the page draws the element's own body: a column or wall while its state is in BODY_STATES (app.js
    bodyStands), any other element while it exists (app.js 451-453)."""
    if is_vertical(el):
        return state_of_element(el, eff) in BODY_STATES
    return element_exists(el, eff)


def instance_state(el, eff: Effective) -> str | None:
    """The state of the element's instance record (datagen_run.js describeInstances): a column's or wall's state; for
    a slab or beam of storey s above a formwork_deck storey (state[s - 1]) "formwork", since its formwork stands in
    its place; "concrete" for any other element that exists and None for one that does not."""
    if is_vertical(el):
        return state_of_element(el, eff)
    if el.role in _FLOORS and jsnum.at(eff.state, jsnum.js_number(el.storey) - 1) in SHORING_STATES:
        return "formwork"
    return "concrete" if element_exists(el, eff) else None


def _number_or(x, fallback: float) -> float:
    """stages.js numberOr: x as a finite number; fallback when x is None (undefined or null) or not finite."""
    v = math.nan if x is None else jsnum.js_number(x)
    return v if math.isfinite(v) else fallback


def _clip01(x: float) -> float:
    """stages.js clip01: Math.min(1, Math.max(0, x))."""
    return min(1.0, max(0.0, x))


def _obb_centre(obb) -> tuple[float, float] | None:
    """(cx, cy) when stages.js frameOf gives the element a frame: obb is a dict whose ux, uy, a, b, cx and cy are all
    finite numbers (a None reads as 0 and a missing key as NaN, as Number does); None otherwise."""
    if not isinstance(obb, dict):
        return None
    values = [jsnum.js_number(obb.get(key, jsnum.UNDEFINED)) for key in _OBB_KEYS]
    return (values[4], values[5]) if all(math.isfinite(v) for v in values) else None
