"""M2 Task 2: the construction states (states), the port of stages.js's model 2, checked against node's stages.js."""
import itertools
import os
import re
import subprocess

import numpy as np
import pytest

import paths as P
import scene_pkg
import states
from conftest import (NEEDS_SCENE, NODE_DIR, NODE_MAX_BYTES, NODE_VERSION, STAGES_SHA256_PREFIX, element, needs_node,
                      node_bytes, run_node)

COLUMN_OBB = {"cx": 2.0, "cy": 3.0, "ux": 1.0, "uy": 0.0, "a": 0.3, "b": 0.2}
ROLES = ("column", "wall", "beam", "slab", "stair", "other")


def js_element(el) -> dict:
    """el as the scene.json element that stages.js reads: id, role, storey, z0, z1 and obb."""
    return {"id": el.id, "role": el.role, "storey": el.storey, "z0": el.z0, "z1": el.z1, "obb": el.obb}


def js_effective(eff) -> dict:
    """eff as a model-2 effective object of stages.js, without its element Map."""
    return {"model": 2, "state": eff.state, "slabAbove": eff.slab_above, "floor": eff.floor, "mixed": eff.mixed}


def js_map(element_map) -> list:
    """An element map as node writes a Map of id -> {state, openFaces}: [id, {state, openFaces}] pairs in order."""
    return [[i, {"state": state, "openFaces": list(faces)}] for i, (state, faces) in element_map.items()]


def random_obb(rng) -> dict:
    """An obb with its centre in an 80 m square, a random unit axis and half-lengths of 0.1 to 3 m."""
    t = rng.uniform(0, 2 * np.pi)
    return {"cx": float(rng.uniform(-40, 40)), "cy": float(rng.uniform(-40, 40)), "ux": float(np.cos(t)),
            "uy": float(np.sin(t)), "a": float(rng.uniform(0.1, 3)), "b": float(rng.uniform(0.1, 3))}


def random_settings(rng) -> dict:
    """Front settings of a mixed storey: share in [0, 1], frontDir in [0, 2 pi), halfShare in [0, 0.3] and an integer
    frontSeed in [0, 2 ** 32)."""
    return {"share": float(rng.uniform(0, 1)), "frontDir": float(rng.uniform(0, 2 * np.pi)),
            "halfShare": float(rng.uniform(0, 0.3)), "frontSeed": int(rng.integers(0, 2 ** 32))}


def assign(els, k, kind, opts):
    """states.assign_mixed with the settings of a stages.js opts object; a missing halfShare or jitter takes its
    default, as assignMixed's destructuring does."""
    return states.assign_mixed(els, k, kind, share=opts.get("share"), front_dir=opts.get("frontDir"),
                               front_seed=opts.get("frontSeed"), half_share=opts.get("halfShare", 0.15),
                               jitter=opts.get("jitter", 0.1), scene_seed=opts.get("sceneSeed"))


def test_enumerate_counts():
    assert [len(states.enumerate_combinations(n, "rules")) for n in range(1, 7)] == [8, 32, 104, 320, 968, 2912]
    assert [len(states.enumerate_combinations(n, "realistic")) for n in range(1, 7)] == [8, 23, 46, 77, 116, 163]

@needs_node
def test_combinations_match_node(tmp_path):
    # for n = 1 to 6 and both lists, enumerate_combinations equals node's enumerateCombinations, order included, and
    # is_valid_combination equals node's isValidCombination on every sequence of 9 ** n for n <= 3
    lists = ("rules", "realistic")
    counts = [(n, name) for n in range(1, 7) for name in lists]
    seqs = [list(seq) for n in range(4) for seq in itertools.product(states.STOREY_STATES, repeat=n)]
    seqs += [["formwork"], ["concrete", "none"], [None], ["concrete", 3], "concrete", None]      # beyond the brief
    checks = [(seq, name) for seq in seqs for name in lists]
    cases = [{"fn": "enumerateCombinations", "args": [n, name]} for n, name in counts]
    cases += [{"fn": "isValidCombination", "args": [seq, name]} for seq, name in checks]
    ref = run_node("stages_ref.mjs", {"cases": cases}, tmp_path)["results"]
    assert [[list(c) for c in states.enumerate_combinations(n, name)] for n, name in counts] == ref[:len(counts)]
    assert [states.is_valid_combination(seq, name) for seq, name in checks] == ref[len(counts):]

def test_rule_one_empties_above():
    eff = states.resolve_storeys(4, ["concrete", "formwork_open", "concrete", "concrete"])
    assert eff.state == ["concrete", "formwork_open", "empty", "empty"] and eff.emptied == [2, 3]
    assert eff.slab_above == [True, False, False, False] and eff.floor == [True, True, False, False]

@needs_node
def test_assign_mixed_matches_node(tmp_path):
    # 780 cases from numpy seed 11: N in 1..80 synthetic columns and walls of storey 1 with random obb, share in
    # [0, 1], frontDir in [0, 2 pi), halfShare in [0, 0.3], integer frontSeed and sceneSeed in [0, 2 ** 32), kind
    # stripping or erection; each Python map equals node's, order included
    rng = np.random.default_rng(11)
    cases = []
    for _ in range(780):
        count = int(rng.integers(1, 81))
        els = [element(int(i), str(rng.choice(["column", "wall"])), 1, random_obb(rng)) for i in rng.permutation(count)]
        opts = {**random_settings(rng), "sceneSeed": int(rng.integers(0, 2 ** 32))}
        cases.append((els, str(rng.choice(["stripping", "erection"])), opts))
    # beyond the brief: 24 cases with elements that assign_mixed skips (other storeys and roles, no obb, an obb
    # without b), an obb whose null cx reads as 0, every other case with all centres in one point (equal keys go by
    # id), and settings that are missing, null, a jitter of 0 or 0.5, a full share or a full half share
    skipped = [element(900, "column", 0, COLUMN_OBB), element(901, "beam", 1, COLUMN_OBB),
               element(902, "stair", 1, COLUMN_OBB), element(903, "column", 1),
               element(904, "wall", 1, {k: v for k, v in COLUMN_OBB.items() if k != "b"}),
               element(905, "column", 2, COLUMN_OBB)]
    null_centre = element(906, "column", 1, {**COLUMN_OBB, "cx": None})
    extra = [{}, dict.fromkeys(("share", "frontDir", "frontSeed", "halfShare", "jitter", "sceneSeed")),
             {"share": 0.5, "jitter": 0.0}, {"share": 0.6, "jitter": 0.5, "frontSeed": 3, "sceneSeed": 4},
             {"share": 1.0}, {"share": 0.5, "halfShare": 1.0}]
    for i, opts in enumerate(extra * 4):
        centre = random_obb(rng)
        count = int(rng.integers(2, 30))
        els = [element(int(j) + 10, ("wall", "column")[int(j) % 2], 1, centre if i % 2 else random_obb(rng))
               for j in rng.permutation(count)]
        cases.append((skipped + els + [null_centre], ("stripping", "erection")[i // 2 % 2], opts))
    request = {"cases": [{"fn": "assignMixed", "args": [[js_element(e) for e in els], 1, kind, opts]}
                         for els, kind, opts in cases]}
    ref = run_node("stages_ref.mjs", request, tmp_path)["results"]
    assert [js_map(assign(els, 1, kind, opts)) for els, kind, opts in cases] == ref
    assert {entry[1]["state"] for r in ref for entry in r} == set(states.ELEMENT_STATES)

@needs_node
@NEEDS_SCENE
def test_effective_matches_node(tmp_path):
    # the real scene; requested = two "concrete" storeys followed by each of the 77 realistic combinations of 4
    # storeys (the dataset's rule), each with three mixed settings (none, and two random ones from numpy seed 12);
    # each case sends node only the columns and walls of its mixed storeys, the elements assignMixed reads (M2 minor
    # 97), while the port reads every element
    pkg = scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    n = len(pkg.meta["storeys"])
    assert n == 6
    rng = np.random.default_rng(12)
    cases = []
    for combo in states.enumerate_combinations(4, "realistic"):
        requested = ["concrete", "concrete", *combo]
        cases.append((requested, [], int(rng.integers(0, 2 ** 32))))                  # none: the page's defaults
        cases.append((requested, [random_settings(rng) if s in states.MIXED_STATES else None for s in requested],
                      int(rng.integers(0, 2 ** 32))))
        cases.append((requested, [random_settings(rng) for _ in requested],          # settings on every storey
                      int(rng.integers(0, 2 ** 32))))
    effs = [states.effective_for_draw(pkg.elements, n, requested, mixed, seed) for requested, mixed, seed in cases]
    vertical = [e for e in pkg.elements if e.role in ("column", "wall")]
    request = {"cases": [{"fn": "effective", "args": [[js_element(e) for e in vertical
                                                       if eff.state[e.storey] in states.MIXED_STATES],
                                                      n, requested, mixed, seed]}
                         for (requested, mixed, seed), eff in zip(cases, effs)]}
    ref = run_node("stages_ref.mjs", request, tmp_path)["results"]
    assert len(cases) == 231 and sum(len(r["element"]) for r in ref) > 0
    for eff, r in zip(effs, ref, strict=True):
        assert (eff.state, eff.slab_above, eff.floor, eff.mixed) == (r["state"], r["slabAbove"], r["floor"], r["mixed"])
        assert js_map(eff.element) == r["element"] and eff.scene_seed == r["sceneSeed"]
        assert eff.emptied == [] and r["warnings"] == []
    assert node_bytes(tmp_path) < NODE_MAX_BYTES                     # about 1.6 MB with minor 97, 27 MB before

def test_body_and_instance_state():
    # synthetic storeys 0 to 2 with storey 0 "formwork_deck": a storey-0 column has state "formwork" and no body;
    # a storey-1 slab does not exist and has instance_state "formwork". With storey 0 "stripping" and the element map
    # entry ("stripping_partial", ("+u",)) the column's body is drawn and open_faces_of gives ("+u",)
    column, slab = element(7, "column", 0, COLUMN_OBB), element(8, "slab", 1)
    deck = states.resolve_storeys(3, ["formwork_deck", "empty", "empty"])
    assert states.state_of_element(column, deck) == "formwork" and not states.body_drawn(column, deck)
    assert not states.element_exists(slab, deck) and states.instance_state(slab, deck) == "formwork"
    stripping = states.resolve_storeys(3, ["stripping", "concrete", "empty"])
    stripping.element[7] = ("stripping_partial", ("+u",))
    assert states.state_of_element(column, stripping) == "stripping_partial" and states.body_drawn(column, stripping)
    assert states.open_faces_of(column, stripping) == ("+u",)


# Beyond the brief's list: the oracle's own contract and the port's state lists against stages.js's constants;
# resolve_storeys and the per-element rules against node on every case that JSON can carry (a mixed storey without
# element entries); the rest of body_drawn and instance_state; and indices outside the storeys, which read as
# JavaScript's undefined.

@needs_node
def test_stages_ref_writes_one_new_file(tmp_path):
    # the response names node's version and stages.js's sha256, and a constant export comes back as it is; an
    # existing response file stays as it was (the 'wx' flag), and an unknown export stops node before it writes
    names = ("STOREY_STATES", "SLAB_CAST", "STAIRS_EXIST", "SHORING_STATES", "ELEMENT_STATES", "FACES")
    ref = run_node("stages_ref.mjs", {"cases": [{"fn": name} for name in names]}, tmp_path)
    assert ref["results"] == [list(getattr(states, name)) for name in names]
    assert ref["node"] == NODE_VERSION and re.fullmatch("[0-9a-f]{64}", ref["stages_sha256"])    # M2 minor 96
    assert ref["stages_sha256"].startswith(STAGES_SHA256_PREFIX)
    request, existing = tmp_path / "request.json", tmp_path / "response.json"
    request.write_text('{"cases": []}', encoding="utf-8")
    existing.write_text("kept", encoding="utf-8")
    done = subprocess.run(["node", os.path.join(NODE_DIR, "stages_ref.mjs"), str(request),
                           P.check_writable(str(existing))], capture_output=True, timeout=600)
    assert done.returncode != 0 and b"EEXIST" in done.stderr and existing.read_text(encoding="utf-8") == "kept"
    with pytest.raises(subprocess.CalledProcessError) as failed:
        run_node("stages_ref.mjs", {"cases": [{"fn": "noSuchExport", "args": []}]}, tmp_path)
    assert "stages.js has no export" in "".join(failed.value.__notes__)
    assert not (tmp_path / "response-1.json").exists() and (tmp_path / "request-1.json").exists()

@needs_node
def test_resolve_storeys_matches_node(tmp_path):
    # every sequence of the nine states for n = 0 to 3, then short, long and unknown requests, with settings given on
    # every storey: state, slab_above, floor and mixed equal node's resolveStoreys (an empty settings object stays),
    # emptied holds the storeys whose known key node emptied, and node warns once per unknown key and once for rule 1
    given = [{"share": 0.25, "frontSeed": k} for k in range(4)]
    cases = [(n, list(seq), given) for n in range(4) for seq in itertools.product(states.STOREY_STATES, repeat=n)]
    cases += [(3, ["stripping"], given), (2, ["stripping", "erection", "concrete"], given),
              (3, ["formwork", "concrete", None], given), (4, ["concrete", "none", "erection", "concrete"], [None, {}]),
              (3, ["erection", "stripping", "stripping"], []), (2, ["concrete", "erection"], [None, {}])]
    request = {"cases": [{"fn": "resolveStoreys", "args": [[{"index": k} for k in range(n)], requested,
                                                           {"mixed": mixed}]} for n, requested, mixed in cases]}
    ref = run_node("stages_ref.mjs", request, tmp_path)["results"]
    for (n, requested, mixed), r in zip(cases, ref, strict=True):
        eff = states.resolve_storeys(n, requested, mixed)
        assert (eff.state, eff.slab_above, eff.floor, eff.mixed) == (r["state"], r["slabAbove"], r["floor"], r["mixed"])
        given_keys = requested[:n] + [None] * (n - len(requested))
        known = [k for k, s in enumerate(given_keys) if s in states.STOREY_STATES and s != "empty"]
        assert eff.emptied == [k for k in known if r["state"][k] == "empty"]
        unknown = [k for k, s in enumerate(given_keys) if s is not None and s not in states.STOREY_STATES]
        assert len(r["warnings"]) == len(unknown) + bool(eff.emptied)
    assert states.resolve_storeys(2, ["concrete", "erection"], [None, {}]).mixed == [None, {}]

@needs_node
def test_effective_settings_match_node(tmp_path):
    # the page's settings rule on 3 synthetic storeys: settings that JavaScript reads as false (None, False, 0 and "")
    # give mixedDefault while {}, [] and "x" are kept as given; a storey that rule 1 emptied gets no assign_mixed; and
    # requested or mixed lists shorter or longer than the storeys read as undefined past their ends
    rng = np.random.default_rng(13)
    els = [element(i, ("column", "wall")[i % 2], i % 3, random_obb(rng)) for i in range(60)]
    els.append(element(60, "beam", 1, COLUMN_OBB))
    default = [{"share": 0.5, "frontDir": 0, "frontSeed": k + 1, "halfShare": 0.15} for k in range(3)]
    cases = [(["stripping", "stripping", "erection"], [{}, None, False], [{}, default[1], default[2]], []),
             (["stripping", "stripping", "stripping"], [0, "", []], [default[0], default[1], []], []),
             (["erection", "stripping"], ["x", {"share": 0.9}], ["x", None, None], [1]),
             (["stripping", "erection", "concrete", "erection"], [{"share": 0.2, "jitter": 0}, {"halfShare": None}],
              [{"share": 0.2, "jitter": 0}, {"halfShare": None}, None], [2]),
             (["stripping", "stripping", "stripping"], [], default, [])]
    request = {"cases": [{"fn": "effective", "args": [[js_element(e) for e in els], 3, requested, mixed, 7]}
                         for requested, mixed, _, _ in cases]}
    ref = run_node("stages_ref.mjs", request, tmp_path)["results"]
    for (requested, mixed, settings, emptied), r in zip(cases, ref, strict=True):
        eff = states.effective_for_draw(els, 3, requested, mixed, 7)
        assert (eff.state, eff.slab_above, eff.floor, eff.mixed) == (r["state"], r["slabAbove"], r["floor"], r["mixed"])
        assert js_map(eff.element) == r["element"] and eff.mixed == settings and eff.emptied == emptied

@needs_node
def test_element_functions_match_node(tmp_path):
    # the 104 combinations of the rules list for 3 storeys: state_of_element, open_faces_of and element_exists of
    # every role on storeys -1 to 3, None and 1.5, and ceiling_above for k = -1 to 3, equal node's stateOfElement,
    # openFacesOf, elementExists and ceilingAbove
    effs = [states.resolve_storeys(3, list(seq)) for seq in states.enumerate_combinations(3, "rules")]
    els = [element(i, role, storey, COLUMN_OBB)
           for i, (role, storey) in enumerate(itertools.product(ROLES, (-1, 0, 1, 2, 3, None, 1.5)))]
    port = {"stateOfElement": states.state_of_element, "elementExists": states.element_exists,
            "openFacesOf": lambda el, eff: list(states.open_faces_of(el, eff))}
    calls = [(fn, el, eff) for eff in effs for el in els for fn in port]
    ks = (-1, 0, 1, 2, 3)
    cases = [{"fn": fn, "args": [js_element(el), js_effective(eff)]} for fn, el, eff in calls]
    cases += [{"fn": "ceilingAbove", "args": [js_effective(eff), k]} for eff in effs for k in ks]
    ref = run_node("stages_ref.mjs", {"cases": cases}, tmp_path)["results"]
    got = [port[fn](el, eff) for fn, el, eff in calls] + [states.ceiling_above(eff, k) for eff in effs for k in ks]
    assert got == ref

def test_body_and_instance_state_of_every_role():
    column, wall = element(1, "column", 0, COLUMN_OBB), element(2, "wall", 1, COLUMN_OBB)
    others = [element(3, "slab", 0), element(4, "beam", 1), element(5, "stair", 0), element(6, "other", 1)]
    eff = states.resolve_storeys(3, ["stripping", "erection", "empty"], [None, {"share": 1.0}, {"share": 0.5}])
    assert eff.mixed == [None, {"share": 1.0}, None] and eff.emptied == []
    # a column or wall of a mixed storey without an entry has not advanced yet; its body stands only in BODY_STATES
    assert [states.instance_state(e, eff) for e in (column, wall)] == ["formwork", "starter_bars"]
    assert not states.body_drawn(column, eff) and not states.body_drawn(wall, eff)
    eff.element.update({1: ("concrete", ()), 2: ("erection_partial", ("-u", "+v"))})
    assert states.body_drawn(column, eff) and not states.body_drawn(wall, eff)
    assert states.open_faces_of(wall, eff) == ("-u", "+v") and states.open_faces_of(column, eff) == ()
    # the floor of storey 0 always stands, the slab and beams above a stripping storey are cast, and stairs and other
    # elements exist while their storey's state is in STAIRS_EXIST
    assert [states.instance_state(e, eff) for e in others] == ["concrete", "concrete", "concrete", None]
    assert [states.body_drawn(e, eff) for e in others] == [True, True, True, False]
    assert states.ceiling_above(eff, 0) and not states.ceiling_above(eff, 1)

def test_indices_outside_the_storeys_read_as_undefined():
    eff = states.resolve_storeys(3, ["concrete", "concrete", "formwork_deck"])
    assert states.instance_state(element(1, "slab", 0), eff) == "concrete"          # state[-1] is not the deck
    assert states.state_of_element(element(2, "column", -1, COLUMN_OBB), eff) is None
    assert states.instance_state(element(3, "beam", 4), eff) is None                 # past the storeys: undefined
    assert not states.ceiling_above(eff, -1) and not states.ceiling_above(eff, 3) and states.ceiling_above(eff, 2)
    full = states.resolve_storeys(3, ["concrete"] * 3)
    assert [states.element_exists(element(4, "stair", s), full) for s in (-1, 2, 3)] == [False, True, False]
    assert states.instance_state(element(7, "beam", 3), full) == "concrete"         # elements one past the last storey


@needs_node
def test_effective_case_validates(tmp_path):
    # n = -1, n = 1.5 and requested = "concrete" each make stages_ref.mjs exit non-zero and leave no response file
    # (M2 minor 95); n = 0 with an empty list is answered
    for n, requested in ((-1, ["concrete"]), (1.5, ["concrete"]), (1, "concrete")):
        with pytest.raises(subprocess.CalledProcessError) as failed:
            run_node("stages_ref.mjs", {"cases": [{"fn": "effective", "args": [[], n, requested, [], 1]}]}, tmp_path)
        assert "effective" in "".join(failed.value.__notes__)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["request-0.json", "request-1.json", "request-2.json"]
    assert len(run_node("stages_ref.mjs", {"cases": [{"fn": "effective", "args": [[], 0, [], [], 1]}]},
                        tmp_path)["results"]) == 1
