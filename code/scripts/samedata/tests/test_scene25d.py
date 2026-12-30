"""Plan Task 2: the scene triangles of a frame record for the 2.5-D copy (scripts/samedata/sim25d/scene25d.py).

The records are M3's frame list of gercekci-v2 (work/out/isaac/m3/gercekci-v2/frames.json, read through paths), whose
site lists hold the browser's own clutter instance records (meta.json's instances of kind clutter).
"""
from __future__ import annotations

import collections
import copy
import functools
import math
import os
import sys

import numpy as np
import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_SAMEDATA, os.path.join(_SAMEDATA, "sim25d")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scene25d as S  # noqa: E402  (it puts scripts/isaac on sys.path)
import clutter  # noqa: E402
import labels  # noqa: E402
import meshes  # noqa: E402
import parts  # noqa: E402
import paths  # noqa: E402
import states  # noqa: E402

CODE = labels.CODE
RICH = "c029_f0016"          # storey 3 stripping (bodies with panels), storey 4 formwork_deck (deck and props), clutter
PLAIN = "c000_f0001"         # every storey concrete


@functools.lru_cache(maxsize=1)
def m3_records() -> dict:
    content = paths.read_json(paths.frames_json("gercekci-v2"))
    return {r["key"]: r for r in content["frames"]}


def record(key: str) -> dict:
    return copy.deepcopy(m3_records()[key])


@functools.lru_cache(maxsize=4)
def _built(key: str) -> S.Tris:
    return S.build(S.load_package(), m3_records()[key])


def test_tris_layout():
    t = _built(PLAIN)
    n = len(t.cls)
    assert t.v.shape == (n, 3, 3) and t.v.dtype == np.float64
    assert t.cls.dtype == np.uint8 and t.inst.dtype == np.int32 and t.tier_mm.dtype == np.float32
    assert t.kind.shape == (n,) and t.inst.max() <= 65535
    assert S.load_package() is S.load_package()


def test_classes_and_instances_follow_the_browser():
    rec = record(RICH)
    pkg = S.load_package()
    t = _built(RICH)
    eff = S.effective(pkg, rec)
    E = len(pkg.elements)
    body = t.kind == S.KIND_BODY
    drawn_bodies = [el for el in pkg.elements if states.body_drawn(el, eff) and el.count > 0]
    assert 0 < len(drawn_bodies) < E
    count = collections.Counter(t.inst[body].tolist())
    assert count == {el.id + 1: el.count // 3 for el in drawn_bodies}
    for el in drawn_bodies[::7]:
        rows = t.inst == el.id + 1
        assert set(t.cls[rows & body].tolist()) == {CODE[labels.class_of_role(el.role)]}
        assert np.array_equal(t.v[rows & body].reshape(-1, 3),
                              np.asarray(pkg.vertices[el.first:el.first + el.count, :3], np.float64))
    drawn = parts.draw_parts(pkg, eff)
    part = t.kind == S.KIND_PART
    expected = collections.Counter()
    for host, vp in drawn.vertical.items():
        for b in vp.boxes:
            expected[(host + 1, CODE[labels.PART_CLASS[b.part]])] += 12
        expected[(host + 1, CODE["rebar"])] += 32 * len(vp.bars)
    got = collections.Counter(zip(t.inst[part].tolist(), t.cls[part].tolist()))
    assert got == +expected and len(drawn.vertical) > 0
    deck = t.kind == S.KIND_DECK
    assert set(t.inst[deck].tolist()) == {h + 1 for h in drawn.deck} and set(t.cls[deck].tolist()) == {CODE["panel"]}
    prop = t.kind == S.KIND_PROP
    P = len(drawn.props)
    assert P > 0 and set(t.cls[prop].tolist()) == {CODE["prop"]}
    assert collections.Counter(t.inst[prop].tolist()) == {E + i + 1: 2 * 32 + 2 * 12 for i in range(P)}
    page = clutter.page_layout(pkg, eff, rec["scene_draw"])
    items = page.layout.items
    assert page.first_id == E + P and [it["id"] for it in items] == list(range(E + P, E + P + len(items)))
    cl = t.kind == S.KIND_CLUTTER
    first = {}
    for k, v in enumerate(t.inst[cl].tolist()):
        first.setdefault(v, k)
    order = [i + 1 for it in items for i in (page.field_prop_ids[it["id"]] if it["kind"] == "prop_field"
                                             else [it["id"]])]
    assert sorted(first, key=first.get) == order
    by_id = {it["id"]: it for it in items}
    assert rec["site"], "the frame shows clutter"
    for s in rec["site"]:                               # the browser's own instance records of the frame
        it = by_id[s["id"]]
        assert (it["kind"], it["subkind"], it["storey"]) == (s["clutter_kind"], s["subkind"], s["storey"])
        assert math.isclose(it["obb"]["cx"], s["obb"]["cx"], abs_tol=1e-9)
        assert math.isclose(it["obb"]["cy"], s["obb"]["cy"], abs_tol=1e-9)
        assert set(t.cls[cl & (t.inst == s["id"] + 1)].tolist()) == {CODE[it["cls"]]}


def test_prop_field_parts_take_their_props_ids():
    item = {"id": 2000, "kind": "prop_field", "cls": "prop",
            "parts": [{"shape": "box", "cx": float(i), "cy": 0.0, "cz": 1.0, "sx": 0.1, "sy": 0.1, "sz": 2.0,
                       "yaw": 0.0, "mat": "steel_blue", "axis": None} for i in range(12)]}
    ids = S.clutter_part_ids(item, {2000: [3000, 3001, 3002]})
    assert ids == [3000] * 5 + [3001] * 5 + [3002] * 2
    assert S.clutter_part_ids({**item, "kind": "debris"}, {}) == [2000] * 12


def test_wrong_record_states_stop_the_build():
    pkg = S.load_package()
    rec = record(RICH)
    S.effective(pkg, rec)
    bad = copy.deepcopy(rec)
    bad["storeys"][3]["state"] = "concrete"              # the draw's requested states give stripping there
    with pytest.raises(ValueError, match="states"):
        S.build(pkg, bad)
    bad = copy.deepcopy(rec)
    bad["storeys"][4]["slab_above"] = True
    with pytest.raises(ValueError, match="states"):
        S.build(pkg, bad)
    bad = copy.deepcopy(rec)
    bad["storeys"] = bad["storeys"][:5]
    with pytest.raises(ValueError, match="storey records"):
        S.build(pkg, bad)
    bad = copy.deepcopy(rec)
    bad["scene_draw"]["requested"][4] = "formwork_open"
    with pytest.raises(ValueError, match="states"):
        S.build(pkg, bad)


def test_ground_lies_at_the_browser_height():
    pkg = S.load_package()
    t = _built(PLAIN)
    g = t.kind == S.KIND_GROUND
    assert g.sum() == 2 and set(t.cls[g].tolist()) == {CODE["ground"]} and set(t.inst[g].tolist()) == {0}
    z = min(0.0, float(pkg.meta["storeys"][0]["floor_top"])) - 0.05
    pts = t.v[g].reshape(-1, 3)
    assert np.all(pts[:, 2] == z)
    cx = (pkg.bounds_min[0] + pkg.bounds_max[0]) / 2
    cy = (pkg.bounds_min[1] + pkg.bounds_max[1]) / 2
    assert np.allclose([pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()],
                       [cx - 350, cx + 350, cy - 350, cy + 350])
    tri = t.v[g]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    assert np.isclose(area.sum(), 700.0 * 700.0)
    meta = {"bounds": {"min": [0, 0, 0], "max": [10, 20, 3]}, "storeys": [{"floor_top": 1.2}]}
    assert np.all(S.ground_triangles(meta)[..., 2] == -0.05)
    meta["storeys"] = [{"floor_top": -0.6}]
    assert np.allclose(S.ground_triangles(meta)[..., 2], -0.65)
    meta["storeys"] = [{}]
    assert np.all(S.ground_triangles(meta)[..., 2] == -0.05)


def test_tiers():
    assert [S.body_tier(r) for r in ("slab", "column", "wall", "stair", "other", "beam")] == [0, 0.2, 0.2, 0.4, 0.4,
                                                                                               0.6]
    t = _built(RICH)
    tier = t.tier_mm
    body = t.kind == S.KIND_BODY
    for name, mm in (("slab", 0.0), ("column", 0.2), ("wall", 0.2), ("stair", 0.4), ("beam", 0.6)):
        rows = body & (t.cls == CODE[name])
        if name != "wall":
            assert rows.any(), name
        assert np.all(tier[rows] == np.float32(mm)), name
    panel = (t.kind == S.KIND_PART) & (t.cls == CODE["panel"])
    assert panel.any() and np.all(tier[panel] == np.float32(0.5))
    others = ~body & ~panel
    assert np.all(tier[others] == 0)
    for kind in (S.KIND_PART, S.KIND_DECK, S.KIND_PROP, S.KIND_CLUTTER, S.KIND_GROUND):
        assert (t.kind == kind).any(), kind


def test_clutter_cylinders_follow_the_page():
    p = {"shape": "cyl", "cx": 1.0, "cy": 2.0, "cz": 0.5, "sx": 0.3, "sy": 0.3, "sz": 0.8, "yaw": 0.0, "axis": "z"}
    upright = S.clutter_cylinder(p)
    bar = np.asarray(meshes.bar_mesh(1.0, 2.0, 0.1, 0.9, 0.3).points, np.float64).reshape(-1, 3, 3)
    assert upright.shape == (32, 3, 3) and np.allclose(upright, bar, atol=1e-6)
    yaw = 0.7
    lying = S.clutter_cylinder({**p, "axis": "u", "sx": 1.2, "sy": 0.2, "sz": 0.2, "yaw": yaw})
    u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    rel = lying.reshape(-1, 3) - np.array([1.0, 2.0, 0.5])
    along = rel @ u
    radial = np.linalg.norm(rel - along[:, None] * u, axis=1)
    assert np.isclose(along.min(), -0.6) and np.isclose(along.max(), 0.6)
    assert radial.max() <= 0.1 + 1e-12 and np.isclose(radial.max(), 0.1)
    turned = S.clutter_cylinder({**p, "yaw": 0.3})          # an upright cylinder turns with its yaw, as the page's
    assert not np.allclose(turned, upright) and np.allclose(turned[..., 2], upright[..., 2])


FIELDS = ("v", "cls", "inst", "tier_mm", "kind")


def test_without_site_drops_only_clutter():
    t = _built(RICH)
    site = t.kind == S.KIND_CLUTTER
    assert site.any() and (t.kind == S.KIND_PROP).any()     # the frame has site items and standing page props
    before = {name: getattr(t, name).copy() for name in FIELDS}
    out = S.without_site(t)
    assert isinstance(out, S.Tris) and len(out.cls) == len(t.cls) - int(site.sum())
    for name in FIELDS:
        assert np.array_equal(getattr(out, name), getattr(t, name)[~site]), name    # order and ids kept
        assert np.array_equal(getattr(t, name), before[name]), name                  # the build is not changed
    assert S.counts(out) == {"triangles": len(out.cls), "by_kind": {**S.counts(t)["by_kind"], "clutter": 0}}
    site_values = set(t.inst[site].tolist())
    assert site_values and not site_values & set(out.inst.tolist())      # no site instance value is left
    assert not np.isin(out.cls, [CODE["material"], CODE["worker"]]).any()
    assert (out.cls[out.kind == S.KIND_PROP] == CODE["prop"]).all() and (out.kind == S.KIND_PROP).any()
    # every kind in a mixed order: only the clutter rows go, and the others keep their order and values
    kinds = [S.KIND_BODY, S.KIND_CLUTTER, S.KIND_PART, S.KIND_CLUTTER, S.KIND_PROP, S.KIND_DECK, S.KIND_GROUND]
    n = len(kinds)
    mixed = S.Tris(v=np.arange(n * 9).reshape(n, 3, 3), cls=np.arange(n), inst=np.arange(n) + 100,
                   tier_mm=np.arange(n) / 10, kind=kinds)
    kept = [0, 2, 4, 5, 6]
    small = S.without_site(mixed)
    for name in FIELDS:
        assert np.array_equal(getattr(small, name), getattr(mixed, name)[kept]), name
    assert small.inst.tolist() == [100, 102, 104, 105, 106]
    with pytest.raises(ValueError, match="kind"):          # without kinds the site rows cannot be told apart
        S.without_site(S.Tris(v=mixed.v, cls=mixed.cls, inst=mixed.inst, tier_mm=mixed.tier_mm))
