"""Drone policies in the Isaac Sim BIM storey (route A): Isaac storey-draws exported into the planar simulator.

Plan docs/superpowers/plans/2026-12-21-drone-isaac-test.md (Tasks 1 to 3); spec
docs/superpowers/specs/2026-12-21-drone-isaac-test-design.md (design 1 to 4 and 8, pass rule); protocol addendum C
change 4; ledger rulings in .superpowers/sdd/2026-12-21-drone-isaac-test/progress.md. Project environment, CPU only.
scripts/isaac and scripts/cmp728 are imported, never edited; the base dataset is read through frame_ref only
(confirm_base_dataset first, then iter_frames, which reads meta.json files and never an image); the scene package
through scene_pkg. Storey export and episodes write nothing; only the Task 3 CLI writes, under ISAAC_OUT
(work/out/samedata/drone/isaac), new files only.

Public API (plan frame = the scene's world x and y in metres):
    DATASET = "gercekci-v2", PACKAGE (the base scene package folder), STOREY_STATE = "formwork_deck",
    FLIGHT_H_M = 1.5, PIER_M = 1.0, LEVEL = "isaac", N_STOREYS = 40, SEED = 0
    draw_records(dataset) -> {draw key: scene_draw}, read once per process (treat as read-only)
    formwork_deck_storeys(dataset) -> [(draw key, storey)] sorted by key
    select_storeys(n=40, seed=0, dataset) -> [(draw key, storey)] stratified by storey (ledger ruling below)
    stage_status(key, dataset) -> {"m5": bool, "carryover": bool}; require_stages(key, carryover=False, dataset)
    slice_prisms(boxes, z) -> the boxes with z0 < z < z1; prism_corners(box) -> (4, 2) plan corners
    nearest_free_cell(grid, xy) -> (2,) centre of the nearest plan-free cell of the largest connected region
    IsaacStorey (dataclass); load_storey(draw, storey, dataset) -> IsaacStorey
    outline_ranges(outline, xy, angles) -> distance along each beam to its first contact with the outline (inf: none)
    plane_meshes(s) -> raycast.SceneMeshes of the ids whose box reaches the flight plane (cached per storey)
    mesh_scan(s, xy, n_beams=360, max_range=6.0) -> ranges in dr_world.scan's beam order (Task 2)
    run_episode(s, policy, model=None, deterministic=True, sample_seed=None, budget=None) -> dict (Task 2)
    episode_name(policy, draw, storey); write_new_json(path, obj, indent=None) -> bytes (Task 3)
    nav_run(out, policies, stochastic=False, workers=1, models_dir=None, root=None) -> NAME.json document (Task 3)
    score_docs(nav, planar, e2e=None) -> dict; score_path(name, e2e=None, root=None) -> NAME[_<e2e>]_score.json
    score_run(name, planar_path, e2e=None, root=None) -> the score document as written (Task 3)
    CLI: python -B scripts/samedata/dr_isaac.py nav --out NAME --policies oracle,greedy,hybrid,<e2e> [--stochastic]
             [--workers W] [--models DIR]
         python -B scripts/samedata/dr_isaac.py score --name NAME --planar VAL_JSON [--e2e POLICY]

Rules from the spec and the plan's Global Constraints:
- Flight height = floor_top + 1.5 m. The true grid is the draw's collision prisms (collision.build_world, profile
  "browser") with z0 < floor_top + 1.5 < z1, inside the outline of the storey's largest floor slab (outer ring only),
  as a robot.OccupancyGrid at 0.10 m with radius 0.25 m and margin 0.05 m (dr_world.grid_of). Slabs are not prisms
  and floor-slab holes are not obstacles: the drone flies over them; stairs that reach the plane are prisms.
- Columns: goals.targets of the storey with role "column", their GUID as column id and their state as truth. A pier
  is a column whose longest obb side (2 a) is longer than 1.0 m.
- Start: the plan-free cell nearest the centre of the storey's first stair landing (the storey's IfcSlab element of
  role "stair" with the lowest id, taken from the BIM whether or not the draw shows it); the outline's centroid when
  the storey has none.
- Storey-draws: the formwork_deck storeys of the dataset's draws (states.effective_for_draw of each draw's
  scene_draw; rule 1 leaves at most one per draw). Ledger ruling (21 Dec 2026): select_storeys(40, 0) takes 10 per
  storey (2 to 5); the formwork_deck draws with M3 carryover stages always come first (they are on storey 4) and the
  rest are drawn with the seed.

Builder choices (each listed in the task-1 report):
- Columns of the exported dr_world.Storey are their collision prisms (for a formwork column the obb grown by 0.12 m,
  parts.obstacle_of), so that dr_world's line of sight reaches the column's own cells; the BIM corners of
  goals.targets stay in storey.meta["bim_columns"] (as dr_twin's R9 keeps them), in column order. columns and
  obstacles together are exactly the prisms of the true grid, and the storey's grid cache holds that grid, so
  dr_world.true_grid(storey) is IsaacStorey.true. A column whose prism does not cross the plane (none on a
  formwork_deck storey) keeps its BIM corners and is not in the true grid.
- Obstacles are the other sliced prisms that meet the outline, in collision-world order (elements, then the page's
  props, then the browser's clutter).
- The start is restricted to the largest connected plan-free region (robot.py's 8-connected graph), as dr_world's
  draw_start and dr_twin's choose_start require; ties by row-major order. Storey.seed is 0 and level "isaac"; the
  key of a storey-draw is "<draw>_s<storey>".
- select_storeys orders its picks: the carryover draws by key, then the drawn picks of each storey (a permutation
  from numpy.random.default_rng([seed, storey]) of the storey's other draws in key order), interleaved so that each
  next pick goes to the storey with the fewest picks so far (ties: the lower storey). So select_storeys(n) is the
  first n of select_storeys(40) for n <= 40, every prefix is as balanced as the carryover draws allow, and the first
  six are the three carryover draws and one draw each of storeys 2, 3 and 5 (the render subset of the ledger).
- Stages: a draw has M5 stages when its M5 build record (m5_paths.draw_folder/build.json, written last) exists and
  M3 carryover stages when the flat and inset manifests of render_frames.stage_folder exist (variant carryover). A
  carryover folder with one manifest missing is a partial set and raises ValueError naming the draw. select_storeys
  refuses (ValueError naming the draw and storey) any pick without M5 stages before anything flies.

Task 2 (flight sensor and episodes; spec design 2 and its sensor edge rule):
- mesh_scan: beam k leaves xy at the flight height (floor_top + 1.5 m) horizontally at dr_world.beam_angles' angle k;
  its range is the nearest of the first drawn triangle (raycast.first_hit on the storey's SceneMeshes), the beam's
  first contact with the outline (a ray leaving the outline hits at the outline, as the planar sensor's occupied
  outside does) and max_range (no hit). Floor-slab holes are not in the outline and nothing is drawn over them at the
  flight height, so a beam crosses a hole. A pose not strictly inside the outline gets range 0 on every beam (the
  planar sensor's rule for a pose in an occupied cell).
- Builder choice (how the ray caster is wrapped): first_hit runs on plane_meshes(s), the ids whose bounding box spans
  the flight height (a horizontal ray at that height cannot meet any other id, so the result is first_hit's on the
  whole scene; about 453 of 1,194 ids, 0.034 s instead of 0.052 s a scan), with t_max = the outline distance (or
  max_range), which gives the same range as the minimum above.
- run_episode flies one dr_policies runner (oracle, greedy, a hybrid or an end-to-end arm; learned ones need the
  stable-baselines3 model) on s.storey with the runner's own budget (4 x dr_env.oracle_steps unless budget is
  given), through dr_policies' episode_kwargs hook: the Episode gets true = s.true and scan_fn = mesh_scan on s. Each
  scan is also compared with dr_world.scan on s.true at the same pose: scan_grid_disagreement is the share of all
  beams of the episode whose two ranges differ by more than SCAN_TOL_M = 0.2 m, split into scan_seen_not_collidable
  (mesh range shorter) and scan_collidable_not_seen (grid range shorter), a finding of the spec's sensor edge rule.
  A learned policy with sampled actions (deterministic False) first seeds torch with sample_seed (as dr_train's
  --stochastic evaluation does; required, so that sampled runs repeat); sample_seed is recorded only for such runs.

Task 3 (navigation batch, scoring and the pass rule; plan Task 3, protocol addendum C change 4):
- nav: every policy flies every storey-draw of select_storeys(40, 0), which refuses a pick without stages before any
  flight. One episode file per policy and storey-draw, ISAAC_OUT/NAME/<policy>_<draw>_s<storey>.json: the identity
  (IDENTITY), model {path, sha16}, seconds, code_sha16, the reachable and the pier column ids, and result (run_episode's
  dict). An existing file is kept and not flown again when its identity and model sha16 are this run's, and refused
  otherwise (ValueError naming it, before any flight: runs are never mixed). A new file is written once
  (write_new_json). An episode that raises does not stop the others; the run then names it and writes no NAME.json,
  and a rerun flies only the missing episodes. ISAAC_OUT/NAME.json, written once after every episode exists: rows in
  dr_train.eval_row form (level "isaac", seed 0 for learned policies and None otherwise, storey_seed = index in the
  select_storeys order, sample_seed = dr_train.sample_seed(policy, 0, "isaac", index) for sampled learned runs) plus
  ROW_EXTRAS, sorted by storey_seed and then dr_policies.POLICIES order; the storey list, models, dr_train.summarize
  of the rows and the code hashes. Learned policies use dr_train.model_paths(policy, 0) (the protocol's one training
  seed); --stochastic samples every learned policy's actions, as dr_train eval does.
- Refusals (ledger ruling of 21 Dec 2026): run_episode records every refused step: step, pose, heading, whether the
  step was free on the episode's own online map (mesh-fed, unknown = free, dr_env.segment_free) and on a grid-fed
  online map (the same prior, fed with dr_world.scan on the true grid at the same poses), and whether that heading
  had been refused at that pose before. refused_sensor_mismatch counts refused steps free on the mesh-fed map and not
  on the grid-fed one, the refusals that come from the sensor and collision mismatch. The pass rule's zero-refusal
  condition is unchanged. Builder choice: the record wraps the runner's Episode through dr_policies.watch_steps,
  swapped for the duration of the call (dr_policies and dr_env are not edited); RuntimeError when a runner bypasses
  it (records and refused steps must agree).
- score: dr_score.group_means at level "isaac" (its pooled "all" would repeat it, so it is left out),
  dr_score.paired (95 % percentile bootstrap over storey-draws, 2,000 resamples, seed 0) for e2e - greedy,
  e2e - hybrid and hybrid - greedy in SCORE_METRICS, the pier split (mean coverage of reachable piers and of the other
  reachable columns), and the pass rule: the end-to-end policy's mean coverage of reachable columns over the 40
  storey-draws (dr_score's coverage, columns viewed / reachable per storey-draw) is at least its mean coverage over
  the planar validation rows (storeys 2000-2019 at low, mid and high) - 0.10, and it has no refused step. The planar
  file must hold those 60 rows once each, the same evaluation mode (deterministic flag) and the same model sha16,
  else ValueError. A gap of exactly 0.10 passes; PASS_TOL = 1e-9 only absorbs float rounding.
- Builder choices: the CLI writes no LOG.md line (the controller logs the runs); episode files are compact JSON,
  NAME.json and NAME_score.json indented; workers > 1 fly in spawned processes (as dr_train eval), each process
  writing the episodes it flew; the end-to-end policy of the pass rule is the only dr_policies.E2E_ENV arm in the run
  unless --e2e names one, and then the score goes to NAME_<e2e>_score.json (score_path), so that a run holding both
  masked-arm finals (ledger) is scored once per arm against that arm's own planar validation file.
"""
from __future__ import annotations

import argparse
import collections
import copy
import functools
import json
import math
import os
import sys
import time
import weakref
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))
sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))

import dr_world as W  # noqa: E402

import collision  # noqa: E402  (scripts/isaac, imported read-only)
import frame_ref  # noqa: E402
import goals  # noqa: E402
import labels  # noqa: E402
import m5_paths  # noqa: E402
import paths  # noqa: E402
import raycast  # noqa: E402
import scene_pkg  # noqa: E402
import states  # noqa: E402

DATASET = "gercekci-v2"
PACKAGE = os.path.join(paths.SCENES_DIR, paths.SCENE_ID)
STOREY_STATE = "formwork_deck"
FLIGHT_H_M = 1.5
PIER_M = 1.0
LEVEL = "isaac"
N_STOREYS = 40
SEED = 0
CARRYOVER_PICKS = (("c029_d03", 4), ("c052_d02", 4), ("c052_d09", 4))   # Task 0, pinned (Task 1 review)
SCAN_TOL_M = 0.2                   # Task 2: mesh and grid ranges of a beam disagree beyond this
_EPS = 1e-12
CARRYOVER_VARIANT = "carryover"
CARRYOVER_FLAVOURS = ("flat", "inset")
MANIFEST = "manifest.json"


# ------------------------------------------------------------------------------------------------ inputs
@functools.lru_cache(maxsize=1)
def _package():
    return scene_pkg.load_scene(PACKAGE)


@functools.lru_cache(maxsize=4)
def draw_records(dataset: str = DATASET) -> dict:
    """{draw key: scene_draw (frame_ref.DRAW_FIELDS)} of every draw of the base dataset, from its frames' meta.json
    through frame_ref (confirm_base_dataset first). ValueError when two frames of one draw give other records."""
    folder = os.path.join(paths.DATASETS_DIR, dataset)
    frame_ref.confirm_base_dataset(folder)
    out: dict[str, dict] = {}
    for _combo, _frame, _dir, meta in frame_ref.iter_frames(folder):
        key = frame_ref.draw_key(meta)
        rec = {name: meta["scene_draw"][name] for name in frame_ref.DRAW_FIELDS}
        if out.setdefault(key, rec) != rec:
            raise ValueError(f"{dataset}: the frames of draw {key} give other scene_draw records")
    return dict(sorted(out.items()))


def _effective(scene_draw: dict):
    pkg = _package()
    return states.effective_for_draw(pkg.elements, len(pkg.meta["storeys"]), scene_draw["requested"],
                                     scene_draw["mixed"], scene_draw["seeds"]["geometry"])


@functools.lru_cache(maxsize=4)
def _formwork_deck(dataset: str) -> tuple:
    out = []
    for key, rec in draw_records(dataset).items():
        out += [(key, k) for k, s in enumerate(_effective(rec).state) if s == STOREY_STATE]
    return tuple(out)


def formwork_deck_storeys(dataset: str = DATASET) -> list[tuple[str, int]]:
    """Every (draw key, storey) of the dataset whose storey state is formwork_deck, sorted by draw key."""
    return list(_formwork_deck(dataset))


# ------------------------------------------------------------------------------------------------ stages
def m5_stage_folder(key: str, dataset: str = DATASET) -> str:
    """The folder of the draw's M5 build (m5_paths.draw_folder; paths.ISX_OUT read at call time)."""
    return m5_paths.draw_folder(dataset, key)


def carryover_stage_folder(key: str, dataset: str = DATASET) -> str:
    """The folder of the draw's M3 carryover stages (render_frames.stage_folder's form, paths.ISX_OUT at call time)."""
    return f"{paths.run_folder('stages', dataset, CARRYOVER_VARIANT)}/{key}"


def stage_status(key: str, dataset: str = DATASET) -> dict:
    """{"m5": the M5 build record exists, "carryover": both M3 carryover manifests exist}. ValueError naming the draw
    for a carryover folder with a manifest missing (a partial set is never used)."""
    m5 = os.path.isfile(paths.check_allowed(os.path.join(m5_stage_folder(key, dataset), m5_paths.BUILD_NAME)))
    folder = paths.check_allowed(carryover_stage_folder(key, dataset))
    carry = False
    if os.path.isdir(folder):
        missing = [f for f in CARRYOVER_FLAVOURS if not os.path.isfile(os.path.join(folder, f, MANIFEST))]
        if missing:
            raise ValueError(f"draw {key}: partial M3 carryover stages in {paths.posix(folder)} (no {missing[0]} "
                             f"{MANIFEST}); refused, a partial set is never flown or rendered")
        carry = True
    return {"m5": m5, "carryover": carry}


def require_stages(key: str, carryover: bool = False, dataset: str = DATASET) -> dict:
    """stage_status(key) when the draw has M5 stages (and M3 carryover stages when carryover is true); ValueError
    naming the draw otherwise."""
    st = stage_status(key, dataset)
    if not st["m5"]:
        raise ValueError(f"draw {key}: no finished M5 stages ({paths.posix(m5_stage_folder(key, dataset))}/"
                         f"{m5_paths.BUILD_NAME} missing); refused before any flight")
    if carryover and not st["carryover"]:
        raise ValueError(f"draw {key}: no M3 carryover stages ({carryover_stage_folder(key, dataset)}); refused "
                         f"before any flight")
    return st


# ------------------------------------------------------------------------------------------------ selection
def select_storeys(n: int = N_STOREYS, seed: int = SEED, dataset: str = DATASET) -> list[tuple[str, int]]:
    """n formwork_deck storey-draws stratified by storey, carryover draws first (module docstring); ValueError for
    n outside 1 to the number of storey-draws and, naming the draw, for a pick without M5 stages."""
    fd = formwork_deck_storeys(dataset)
    n = int(n)
    if not 1 <= n <= len(fd):
        raise ValueError(f"n must be 1 to {len(fd)}, got {n}")
    on_disk = [p for p in fd if stage_status(p[0], dataset)["carryover"]]
    forced = list(CARRYOVER_PICKS) if dataset == DATASET else on_disk   # pinned, so the 40 never shift silently
    extra = [p for p in on_disk if p not in forced]
    if extra:
        raise ValueError(f"formwork_deck storey-draws with M3 carryover stages beyond the pinned Task 0 list: "
                         f"{extra}; the selection would shift, refused")
    queue: dict[int, list] = {}
    for k in sorted({st for _, st in fd}):
        rest = [p for p in fd if p[1] == k and p not in forced]
        queue[k] = [rest[i] for i in np.random.default_rng([int(seed), k]).permutation(len(rest))]
    counts = collections.Counter(st for _, st in forced)
    order = list(forced[:n])
    while len(order) < n:
        k = min((k for k in queue if queue[k]), key=lambda k: (counts[k], k))
        order.append(queue[k].pop(0))
        counts[k] += 1
    for key, st in order:
        try:
            require_stages(key, carryover=(key, st) in forced, dataset=dataset)
        except ValueError as e:
            raise ValueError(f"selected storey-draw {key} storey {st} refused: {e}") from e
    return order


# ------------------------------------------------------------------------------------------------ geometry
def slice_prisms(boxes, z: float) -> list:
    """The boxes (collision prisms with z0 and z1) that the plane at height z cuts: z0 < z < z1, in order."""
    return [b for b in boxes if float(b.z0) < z < float(b.z1)]


def prism_corners(box) -> np.ndarray:
    """(4, 2) plan corners of a prism's obb (cx, cy, ux, uy, a, b), in goals' corner order."""
    cx, cy, ux, uy, a, b = (float(box.cx), float(box.cy), float(box.ux), float(box.uy), float(box.a),
                            float(box.b))
    return np.array([(cx + su * a * ux - sv * b * uy, cy + su * a * uy + sv * b * ux)
                     for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))], float)


def _ring_area(ring) -> float:
    r = np.asarray(ring, float)
    return 0.5 * abs(float(np.dot(r[:, 0], np.roll(r[:, 1], -1)) - np.dot(r[:, 1], np.roll(r[:, 0], -1))))


def nearest_free_cell(grid, xy) -> np.ndarray | None:
    """Centre of the plan-free cell nearest xy (Euclidean, ties by row-major order) among the cells of the largest
    connected plan-free region; None when the grid has no plan-free cell."""
    lab, sizes = W._components(grid)
    if len(sizes) == 0:
        return None
    _G, node = grid.free_graph()
    big = np.zeros(grid.shape, bool)
    ok = node >= 0
    big[ok] = lab[node[ok]] == int(np.argmax(sizes))
    rc = np.argwhere(big)
    P = grid.cell_to_world(rc)
    d = np.hypot(P[:, 0] - float(xy[0]), P[:, 1] - float(xy[1]))
    return P[int(np.argmin(d))].astype(float)


def _first_landing(storey: int):
    cands = [e for e in _package().elements if e.storey == storey and e.role == "stair" and e.ifc == "IfcSlab"
             and isinstance(e.obb, dict)]
    return min(cands, key=lambda e: e.id) if cands else None


@dataclass(eq=False)
class IsaacStorey:
    """One Isaac storey-draw in the planar simulator's types. key "<draw>_s<storey>"; storey a dr_world.Storey (see
    the module docstring); true its robot.OccupancyGrid; meshes the draw's raycast.SceneMeshes; truth and pier keyed
    by column id (GUID) in column order; scene_draw the draw's record and dataset its base dataset."""

    key: str
    draw: str
    storey_index: int
    floor_top: float
    storey: W.Storey
    true: object
    meshes: object
    truth: dict
    pier: dict
    scene_draw: dict = field(default_factory=dict)
    dataset: str = DATASET


def load_storey(draw: str, storey: int, dataset: str = DATASET) -> IsaacStorey:
    """The storey-draw (draw key, storey) of the base dataset as an IsaacStorey (module docstring). ValueError for a
    draw the dataset lacks, a storey outside the scene and a storey without a floor slab."""
    import shapely
    recs = draw_records(dataset)
    if draw not in recs:
        raise ValueError(f"{dataset} has no draw {draw}")
    scene_draw = copy.deepcopy(recs[draw])
    pkg = _package()
    n_st = len(pkg.meta["storeys"])
    if isinstance(storey, bool) or not isinstance(storey, (int, np.integer)) or not 0 <= int(storey) < n_st:
        raise ValueError(f"storey must be an index 0 to {n_st - 1}, got {storey!r}")
    storey = int(storey)
    eff = _effective(scene_draw)
    world = collision.build_world(PACKAGE, scene_draw, "browser")
    floor_top = float(world.floor_top(storey))
    z = floor_top + FLIGHT_H_M
    slabs = world.floor_slabs(storey)
    if not slabs:
        raise ValueError(f"draw {draw} storey {storey} has no floor slab")
    outline = np.asarray(max(slabs, key=lambda s: _ring_area(s[0]))[0], float)
    area = shapely.Polygon(outline)
    shapely.prepare(area)
    meshes = raycast.SceneMeshes(PACKAGE, scene_draw)
    targets = [t for t in goals.targets(meshes, PACKAGE, scene_draw, storey) if t["role"] == "column"]
    guid = {e.id: e.guid for e in pkg.elements}
    sliced = slice_prisms(world.boxes, z)
    col_box = {b.id: b for b in sliced if b.role == "column" and b.storey == storey}
    columns, ids, bim, eids, truth, pier, in_slice = [], [], [], [], {}, {}, []
    for t in targets:
        cid = str(guid[t["id"]])
        b = col_box.get(t["id"])
        columns.append(prism_corners(b) if b is not None else np.asarray(t["corners"], float))
        if b is not None:
            in_slice.append(columns[-1])
        ids.append(cid)
        bim.append(np.asarray(t["corners"], float))
        eids.append(int(t["id"]))
        truth[cid] = t["state"]
        pier[cid] = bool(2.0 * max(float(t["obb"]["a"]), float(t["obb"]["b"])) > PIER_M)
    used = {t["id"] for t in targets if t["id"] in col_box}
    rest = [b for b in sliced if b.id not in used]
    polys = [prism_corners(b) for b in rest]
    keep = [i for i, p in enumerate(polys) if area.intersects(shapely.Polygon(p))]
    obstacles = [polys[i] for i in keep]
    prop_ids = set(meshes.ids[meshes.classes == labels.CODE["prop"]].tolist())
    n_props = sum(rest[i].id in prop_ids for i in keep)
    true = W.grid_of(in_slice + obstacles, outline)
    landing = _first_landing(storey)
    if landing is not None:
        anchor, rule = np.array([landing.obb["cx"], landing.obb["cy"]], float), "stair_landing"
    else:
        c = area.centroid
        anchor, rule = np.array([c.x, c.y], float), "slab_centroid"
    start = nearest_free_cell(true, anchor)
    if start is None:
        raise ValueError(f"draw {draw} storey {storey}: no plan-free cell at the flight height")
    meta = {"source": "isaac", "dataset": dataset, "draw": draw, "storey": storey, "state": eff.state[storey],
            "floor_top": floor_top, "flight_z": z, "bim_columns": bim, "element_ids": eids,
            "columns_in_slice": len(in_slice), "n_obstacles": len(obstacles), "n_props": int(n_props),
            "holes": int(sum(len(h) for _, h in slabs)), "start_rule": rule,
            "start_anchor": [float(anchor[0]), float(anchor[1])],
            "landing_id": None if landing is None else int(landing.id),
            "grid_shape": [int(true.shape[0]), int(true.shape[1])],
            "plan_free_mean": float(true.plan_free.mean())}
    st = W.Storey(outline=outline, columns=columns, column_ids=ids, obstacles=obstacles, start=start, level=LEVEL,
                  seed=0, meta=meta)
    st._grid_cache = (W._geom_key(st), true)
    return IsaacStorey(key=f"{draw}_s{storey}", draw=draw, storey_index=storey, floor_top=floor_top, storey=st,
                       true=true, meshes=meshes, truth=truth, pier=pier, scene_draw=scene_draw, dataset=dataset)


# ------------------------------------------------------------------------------------------------ Task 2: sensor
def outline_ranges(outline, xy, angles) -> np.ndarray:
    """Distance along each beam (unit direction at angle a from +x) from xy to its first contact with the outline's
    boundary (segment intersection, the touching end points included); inf for a beam that meets none."""
    P = np.asarray(outline, float)[:, :2]
    e = np.roll(P, -1, axis=0) - P
    w = P - np.asarray(xy, float)[:2]
    a = np.asarray(angles, float)
    dx, dy = np.cos(a)[:, None], np.sin(a)[:, None]
    den = dx * e[None, :, 1] - dy * e[None, :, 0]                  # cross(d, e)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[None, :, 0] * e[None, :, 1] - w[None, :, 1] * e[None, :, 0]) / den     # cross(w, e) / cross(d, e)
        u = (w[None, :, 0] * dy - w[None, :, 1] * dx) / den                            # cross(w, d) / cross(d, e)
    ok = (np.abs(den) > _EPS) & (t >= 0.0) & (u >= -_EPS) & (u <= 1.0 + _EPS)
    return np.where(ok, t, np.inf).min(axis=1) if P.shape[0] else np.full(len(a), np.inf)


_PLANE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _plane(s: IsaacStorey) -> dict:
    """{"meshes": plane_meshes or None, "area": the prepared outline polygon, "z": flight height} of s, cached while
    s.meshes and s.storey.outline stay the same objects and s.floor_top the same value."""
    import shapely
    src = (id(s.meshes), float(s.floor_top), id(s.storey.outline))
    got = _PLANE.get(s)
    if got is not None and got["src"] == src:
        return got
    z = float(s.floor_top) + FLIGHT_H_M
    m = s.meshes
    keep = np.flatnonzero((m.boxes[:, 0, 2] <= z) & (m.boxes[:, 1, 2] >= z)) if len(m.ids) else []
    groups = []
    for k in keep:
        ident = int(m.ids[k])
        a, b = m.slices[ident]
        cls = m.tri_cls[a:b]
        cut = np.flatnonzero(np.diff(cls)) + 1
        for lo, hi in zip(np.r_[0, cut], np.r_[cut, b - a]):         # the id's class runs, in order
            groups.append((ident, int(cls[lo]), m.tri[a + lo:a + hi]))
    meshes = raycast.SceneMeshes.from_groups(groups, m.storeys, m.elements, m.ground_z) if groups else None
    area = shapely.Polygon(np.asarray(s.storey.outline, float)[:, :2])
    shapely.prepare(area)
    got = {"src": src, "meshes": meshes, "area": area, "z": z}
    _PLANE[s] = got
    return got


def plane_meshes(s: IsaacStorey):
    """raycast.SceneMeshes of the ids of s.meshes whose bounding box spans the flight height (floor_top + 1.5 m), with
    their triangles and classes unchanged; None when there is none. Cached per storey."""
    return _plane(s)["meshes"]


def mesh_scan(s: IsaacStorey, xy, n_beams: int = W.N_BEAMS, max_range: float = W.MAX_RANGE) -> np.ndarray:
    """Ranges (n_beams,) in m at the flight height on Isaac Sim's drawn triangles, in dr_world.scan's beam order: the
    nearest of the first triangle hit, the beam's first contact with the outline and max_range; zeros when xy is not
    strictly inside the outline (module docstring, Task 2)."""
    import shapely
    xy = np.asarray(xy, float)[:2]
    ang = W.beam_angles(n_beams)
    pl = _plane(s)
    if not bool(shapely.contains_xy(pl["area"], float(xy[0]), float(xy[1]))):
        return np.zeros(len(ang))
    out = np.minimum(outline_ranges(s.storey.outline, xy, ang), float(max_range))
    if pl["meshes"] is not None:
        o = (float(xy[0]), float(xy[1]), pl["z"])
        for k, a in enumerate(ang):
            t = raycast.first_hit(pl["meshes"], o, (math.cos(a), math.sin(a), 0.0), t_max=float(out[k]))[0]
            if t < out[k]:
                out[k] = t
    return out


# ------------------------------------------------------------------------------------------------ Task 2: episodes
def run_episode(s: IsaacStorey, policy: str, model=None, deterministic: bool = True, sample_seed=None,
                budget=None) -> dict:
    """One flight of a dr_policies policy on the storey-draw with the mesh sensor (module docstring, Task 2):
    dr_policies.result_of's fields with views as [{column, x, y, step}] in view order, plus key, draw, storey (index),
    level, fingerprint, deterministic, sample_seed, scans, scan_beams, scan_tol_m, scan_grid_disagreement,
    scan_seen_not_collidable and scan_collidable_not_seen; and (Task 3) refusals [{step, x, y, heading, online_free,
    grid_online_free, repeat}] with the counts refused_online_free, refused_grid_online_free and
    refused_sensor_mismatch. ValueError for an unknown policy, a learned policy without a model and sampled actions
    without a sample_seed."""
    import dr_env as E
    import dr_policies as P            # here, so that storey export alone needs no gymnasium
    learned = policy in P.LEARNED
    sampled = learned and model is not None and not deterministic
    if sampled:
        if sample_seed is None:
            raise ValueError(f"{policy}: sampled actions need a sample_seed, so that the run repeats")
        import torch
        torch.manual_seed(int(sample_seed))      # sampled actions draw from torch's generator (SB3 predict)
    stats = {"scans": 0, "beams": 0, "seen": 0, "unseen": 0}
    grid_online = W.OnlineMap(s.true, prior_occ=E._prior(s.storey, s.true))   # Task 3: the grid-fed counterpart

    def sense(xy):
        m = mesh_scan(s, xy)
        g = W.scan(s.true, xy)
        grid_online.update(xy, g)
        stats["scans"] += 1
        stats["beams"] += int(len(m))
        stats["seen"] += int(np.count_nonzero(m < g - SCAN_TOL_M))
        stats["unseen"] += int(np.count_nonzero(m > g + SCAN_TOL_M))
        return m

    refusals, episodes, watch_steps = [], [], P.watch_steps

    def watch(ep):                       # Task 3: wraps the runner's Episode once, outside dr_policies' step log
        log = watch_steps(ep)
        episodes.append(ep)
        inner = ep.step_move

        def step_move(heading):
            k, pos = int(heading), ep.pos.copy()
            repeat = k in ep.refused_here()
            parts = inner(heading)
            if parts["refused_step"]:    # a refused step neither moves nor scans: both maps are as they were
                q = pos + E.STEP_M * E.HEADINGS[k]
                refusals.append({"step": int(ep.steps), "x": float(pos[0]), "y": float(pos[1]), "heading": k,
                                 "online_free": bool(E.segment_free(ep.online.grid(), pos, q)),
                                 "grid_online_free": bool(E.segment_free(grid_online.grid(), pos, q)),
                                 "repeat": bool(repeat)})
            return parts

        ep.step_move = step_move
        return log

    P.watch_steps = watch
    try:
        res = P.run_policy(policy, s.storey, model, budget, deterministic,
                           episode_kwargs={"true": s.true, "scan_fn": sense})
    finally:
        P.watch_steps = watch_steps
    if len(episodes) != 1 or len(refusals) != int(res["refused"]):
        raise RuntimeError(f"{policy} on {s.key}: {len(episodes)} watched episodes and {len(refusals)} refusal records "
                           f"for {res['refused']} refused steps (the runner bypassed dr_policies.watch_steps)")
    out = dict(res)
    out["views"] = [{"column": str(c), "x": float(x), "y": float(y), "step": int(k)} for c, x, y, k in res["view_log"]]
    n = max(stats["beams"], 1)
    out.update(key=s.key, draw=s.draw, storey=int(s.storey_index), level=LEVEL,
               fingerprint=W.storey_fingerprint(s.storey), deterministic=bool(deterministic) if learned else True,
               sample_seed=int(sample_seed) if sampled else None, scans=int(stats["scans"]),
               scan_beams=int(stats["beams"]), scan_tol_m=SCAN_TOL_M,
               scan_grid_disagreement=(stats["seen"] + stats["unseen"]) / n,
               scan_seen_not_collidable=stats["seen"] / n, scan_collidable_not_seen=stats["unseen"] / n,
               refusals=refusals, refused_online_free=sum(r["online_free"] for r in refusals),
               refused_grid_online_free=sum(r["grid_online_free"] for r in refusals),
               refused_sensor_mismatch=sum(r["online_free"] and not r["grid_online_free"] for r in refusals))
    return out


# ------------------------------------------------------------------------------------------------ Task 3: batch
ISAAC_OUT = os.path.join(REPO, "work", "out", "samedata", "drone", "isaac")
PROTOCOL_REF = "docs/superpowers/specs/2026-12-21-lockin-protocol-addC-change4.md (sha256 9f5f2495d61f)"
EPISODE_FORMAT = "drone-isaac-episode/1"
EVAL_FORMAT = "drone-isaac-eval/1"
SCORE_FORMAT = "drone-isaac-score/1"
MODEL_SEED = 0                     # addendum C change 1: one training seed per learned policy (dr_train.TRAIN_SEEDS)
PASS_MARGIN = 0.10                 # change 4: e2e coverage at most 0.10 below its planar validation coverage
PASS_TOL = 1e-9                    # float rounding only: a gap of exactly 0.10 passes ("at most 0.10 below")
PLANAR_LEVELS = ("low", "mid", "high")
PLANAR_SEEDS = tuple(range(2000, 2020))
SCORE_METRICS = ("coverage", "columns_viewed", "path_m", "refused", "success")
IDENTITY = ("format", "dataset", "policy", "seed", "key", "draw", "storey", "storey_seed", "level", "deterministic",
            "sample_seed")
RESULT_EXTRAS = ("scan_grid_disagreement", "scan_seen_not_collidable", "scan_collidable_not_seen",
                 "refused_online_free", "refused_grid_online_free", "refused_sensor_mismatch")
ROW_EXTRAS = ("key", "draw", "storey") + RESULT_EXTRAS + ("pier_reachable", "pier_viewed", "square_reachable",
                                                          "square_viewed")


def episode_name(policy: str, draw: str, storey: int) -> str:
    """File name of one episode: <policy>_<draw>_s<storey>.json."""
    return f"{policy}_{draw}_s{int(storey)}.json"


def write_new_json(path: str, obj, indent=None) -> bytes:
    """Write obj as UTF-8 JSON (LF, finite numbers only, compact unless indent) to the new file path; returns the
    bytes. Never overwrites: FileExistsError when path exists. The bytes go to a process-unique part file ("xb") that
    is linked to path (os.link refuses an existing path) and then removed, so a crash leaves the whole file or none."""
    import dr_train as T
    sep = (",", ":") if indent is None else None
    data = (json.dumps(T._jsonable(obj), allow_nan=False, indent=indent, separators=sep) + "\n").encode("utf-8")
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; outputs are never overwritten")
    part = f"{path}.{os.getpid()}.{time.time_ns()}.part"
    with open(part, "xb") as fh:
        fh.write(data)
    try:
        os.link(part, path)
    finally:
        os.remove(part)
    return data


def _read_json(path: str):
    with open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def _code_hashes() -> dict:
    import dr_train as T
    return dict(T.code_hashes(), **{"dr_isaac.py": T.sha16(os.path.abspath(__file__))})


def _load_model(path: str):
    """The stable-baselines3 model at path, on the CPU (dr_train first: it imports the custom policy classes)."""
    __import__("dr_train")
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def _check_episode(task: dict) -> dict:
    """The existing episode file of task when it is this run's episode (IDENTITY fields and the model's sha16);
    ValueError naming the file otherwise: episodes are never overwritten and runs are never mixed."""
    path = task["path"]
    try:
        doc = _read_json(path)
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: unreadable episode file ({e}); refused, it is never overwritten") from e
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: not an episode document; refused, it is never overwritten")
    want = dict(task["ident"], model_sha16=(task["model"] or {}).get("sha16"))
    got = {k: doc.get(k) for k in IDENTITY}
    got["model_sha16"] = (doc.get("model") or {}).get("sha16")
    bad = [k for k in want if got[k] != want[k]] + ([] if "result" in doc else ["result"])
    if bad:
        k = bad[0]
        raise ValueError(f"{path}: the existing episode has {k} {got.get(k)!r}, this run {want.get(k)!r}; refused, "
                         f"episodes are never overwritten or mixed (another --out name keeps both)")
    return doc


def _row_of(doc: dict) -> dict:
    """dr_train.eval_row of one episode file (level "isaac", storey_seed = index in the selection order) plus
    ROW_EXTRAS: identity, the sensor and refusal counts, and reachable and viewed columns split into piers and the
    other columns."""
    import dr_train as T
    res = doc["result"]
    row = T.eval_row(res, doc["policy"], doc["seed"], LEVEL, doc["storey_seed"], res["fingerprint"], doc["seconds"],
                     sample_seed=doc["sample_seed"])
    row.update(key=doc["key"], draw=doc["draw"], storey=doc["storey"])
    row.update({k: res.get(k) for k in RESULT_EXTRAS})
    reach, pier = set(doc["reachable"]), set(doc["piers"])
    seen = {v["column"] for v in res["views"]} & reach
    row.update(pier_reachable=len(reach & pier), pier_viewed=len(seen & pier), square_reachable=len(reach - pier),
               square_viewed=len(seen - pier))
    return row


def _nav_episode(state: dict, task: dict) -> str:
    """Fly the episode of task and write its file; state caches the last storey-draw and the models."""
    import dr_env as E
    import dr_train as T
    ident = task["ident"]
    where = (ident["draw"], ident["storey"])
    if state.get("where") != where:
        state["where"] = state["storey"] = None          # the last storey-draw goes first
        state["storey"] = load_storey(ident["draw"], ident["storey"], ident["dataset"])
        state["where"] = where
    s = state["storey"]
    model = None
    if task["model"] is not None:
        mp = task["model"]["path"]
        if mp not in state["models"]:
            if T.sha16(mp) != task["model"]["sha16"]:
                raise ValueError(f"model {mp} changed after the run started (sha16 {task['model']['sha16']} then)")
            state["models"][mp] = _load_model(mp)
        model = state["models"][mp]
    t0 = time.time()
    res = run_episode(s, ident["policy"], model, deterministic=ident["deterministic"],
                      sample_seed=ident["sample_seed"])
    seconds = time.time() - t0
    reach = E.reachable_views(s.true, s.storey)
    ids = list(s.storey.column_ids)
    doc = dict(ident, model=task["model"], seconds=round(seconds, 2), code_sha16=_code_hashes(),
               reachable=[c for c in ids if reach[c]], piers=[c for c in ids if s.pier.get(c)], result=res)
    write_new_json(task["path"], doc)
    return task["path"]


_NAV_STATE: dict = {"where": None, "storey": None, "models": {}}


def _init_nav_worker() -> None:
    import torch
    torch.set_num_threads(1)


def _nav_worker_task(task: dict) -> str:
    return _nav_episode(_NAV_STATE, task)


def _fly(todo: list, workers: int, progress: bool) -> list:
    """Fly the episodes of todo, in this process for workers <= 1, else in spawned processes (each episode written by
    the process that flew it). Returns [(file name, error)] of the episodes that raised; KeyboardInterrupt and
    SystemExit are not caught (the episodes written so far stay and a rerun flies the rest)."""
    errors, t0 = [], time.time()

    def tick(k):
        if progress:
            print(f"{k}/{len(todo)} episodes, {time.time() - t0:.0f} s, {len(errors)} failed", flush=True)

    if int(workers) <= 1:
        state = {"where": None, "storey": None, "models": {}}
        for k, t in enumerate(todo, 1):
            try:
                _nav_episode(state, t)
            except Exception as e:
                errors.append((os.path.basename(t["path"]), f"{type(e).__name__}: {e}"))
            tick(k)
        return errors
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ex = ProcessPoolExecutor(max_workers=int(workers), mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_nav_worker)
    try:
        futs = {ex.submit(_nav_worker_task, t): t for t in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            e = fut.exception()
            if e is not None:
                errors.append((os.path.basename(futs[fut]["path"]), f"{type(e).__name__}: {e}"))
            tick(k)
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown()
    return errors


def nav_run(out: str, policies, stochastic: bool = False, workers: int = 1, models_dir=None, root=None,
            progress: bool = False) -> dict:
    """The navigation batch (module docstring, Task 3): every policy on every storey-draw of select_storeys(40, 0),
    one episode file each under root/out/ (existing files of this run are kept, never flown again), then root/out.json
    once every episode exists. Returns that document as written. Raises before any flight: ValueError for a bad name
    or policy list, a refused selection or an existing episode file of another run; FileExistsError when out.json
    exists; FileNotFoundError for a missing model. RuntimeError after the other episodes when some episode failed."""
    import dr_env as E
    import dr_policies as P
    import dr_train as T
    root = ISAAC_OUT if root is None else root
    out = str(out)
    if not T.PLAIN.fullmatch(out):
        raise ValueError(f"--out must be a plain name, got {out!r}")
    pols = [str(p) for p in policies]
    if not pols or len(set(pols)) != len(pols) or any(p not in P.POLICIES for p in pols):
        raise ValueError(f"policies must be distinct names of {P.POLICIES}, got {pols}")
    doc_path = os.path.join(root, out + ".json")
    if os.path.exists(doc_path):
        raise FileExistsError(f"{doc_path} exists; outputs are never overwritten")
    models_dir = T.MODELS if models_dir is None else models_dir
    models = {}
    for p in pols:
        if p in P.LEARNED:
            mp = T.model_paths(p, MODEL_SEED, models_dir)[0]
            if not os.path.isfile(mp):
                raise FileNotFoundError(f"no model {mp}")
            models[p] = {"path": mp.replace("\\", "/"), "sha16": T.sha16(mp)}
    picks = select_storeys(N_STOREYS, SEED)          # refuses a pick without stages, naming it, before any flight
    folder = os.path.join(root, out)
    tasks = []
    for i, (draw, st) in enumerate(picks):
        for p in pols:
            sampled = bool(stochastic) and p in P.LEARNED
            ident = {"format": EPISODE_FORMAT, "dataset": DATASET, "policy": p,
                     "seed": MODEL_SEED if p in P.LEARNED else None, "key": f"{draw}_s{int(st)}", "draw": draw,
                     "storey": int(st), "storey_seed": i, "level": LEVEL, "deterministic": not sampled,
                     "sample_seed": T.sample_seed(p, MODEL_SEED, LEVEL, i) if sampled else None}
            tasks.append({"path": os.path.join(folder, episode_name(p, draw, st)), "ident": ident,
                          "model": models.get(p)})
    reused = [t for t in tasks if os.path.exists(t["path"])]
    for t in reused:
        _check_episode(t)
    todo = [t for t in tasks if not os.path.exists(t["path"])]
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    errors = _fly(todo, workers, progress)
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(todo)} episodes failed and {out}.json was not written (a rerun "
                           f"flies them again): " + "; ".join(f"{n}: {e}" for n, e in errors))
    docs = [_check_episode(t) for t in tasks]
    code = _code_hashes()
    rows = sorted((_row_of(d) for d in docs), key=lambda r: (r["storey_seed"], P.POLICIES.index(r["policy"]),
                                                            -1 if r["seed"] is None else r["seed"]))
    doc = {"format": EVAL_FORMAT, "protocol": PROTOCOL_REF, "dataset": DATASET, "level": LEVEL, "policies": pols,
           "seeds": [MODEL_SEED],
           "storeys": [{"storey_seed": i, "draw": d, "storey": int(st), "key": f"{d}_s{int(st)}"}
                       for i, (d, st) in enumerate(picks)],
           "deterministic": not bool(stochastic), "budget_factor": E.BUDGET_FACTOR,
           "models": {f"{p}_seed{MODEL_SEED}": m for p, m in models.items()},
           "metric_keys": list(E.METRIC_KEYS), "row_keys": list(T.ROW_KEYS) + list(ROW_EXTRAS), "rows": rows,
           "summary": T.summarize(rows), "episodes": paths.posix(folder), "episodes_reused": len(reused),
           "episodes_flown": len(todo), "episode_code_mixed": any(d.get("code_sha16") != code for d in docs),
           "workers": int(workers), "seconds": round(time.time() - t0, 1), "code_sha16": code}
    return json.loads(write_new_json(doc_path, doc, indent=1).decode("utf-8"))


# ------------------------------------------------------------------------------------------------ Task 3: score
def _e2e_of(rows, e2e=None) -> str:
    import dr_policies as P
    names = sorted({r["policy"] for r in rows if r["policy"] in P.E2E_ENV})
    if e2e is not None:
        if e2e not in names:
            raise ValueError(f"no rows of {e2e!r}; the end-to-end policies here are {names}")
        return e2e
    if len(names) != 1:
        raise ValueError(f"the rows hold the end-to-end policies {names}; name the one the pass rule scores (--e2e)")
    return names[0]


def _split(rows) -> list:
    """Per policy the mean coverage of reachable piers and of the other reachable columns (rows with such columns)."""
    out = []
    for pol in dict.fromkeys(r["policy"] for r in rows):
        sel = [r for r in rows if r["policy"] == pol]
        for part in ("pier", "square"):
            if any(r.get(f"{part}_reachable") is None for r in sel):
                continue
            v = np.array([r[f"{part}_viewed"] / r[f"{part}_reachable"] for r in sel if r[f"{part}_reachable"]], float)
            out.append({"policy": pol, "part": part, "n": int(len(v)),
                        "coverage": float(v.mean()) if len(v) else None,
                        "coverage_sd": float(v.std(ddof=1)) if len(v) > 1 else (0.0 if len(v) else None)})
    return out


def score_docs(nav: dict, planar: dict, e2e=None) -> dict:
    """dr_score groups (level "isaac"), paired comparisons e2e - greedy, e2e - hybrid and hybrid - greedy over the
    storey-draws (SCORE_METRICS, 95 % bootstrap, 2,000 resamples, seed 0), the pier split and the change 4 pass rule
    of a nav document against the planar validation document (dr_train eval) of the same end-to-end model. ValueError
    when the e2e rows are not the 40 storey-draws once each, the planar rows not storeys 2000-2019 at the three levels
    once each, the evaluation modes differ or the model's sha16 differs."""
    import dr_score as S
    rows = list(nav["rows"])
    if any(r["level"] != LEVEL for r in rows):
        raise ValueError(f"every row of the Isaac run must have level {LEVEL!r}")
    name = _e2e_of(rows, e2e)
    mine = [r for r in rows if r["policy"] == name]
    if sorted(r["storey_seed"] for r in mine) != list(range(N_STOREYS)):
        raise ValueError(f"{name}: the pass rule needs the {N_STOREYS} storey-draws (storey_seed 0 to "
                         f"{N_STOREYS - 1}) once each, got {len(mine)} rows")
    flat = [r for r in planar["rows"] if r["policy"] == name]
    if sorted((r["level"], r["storey_seed"]) for r in flat) != sorted((v, k) for v in PLANAR_LEVELS
                                                                      for k in PLANAR_SEEDS):
        raise ValueError(f"{name}: the planar validation rows must be storeys {PLANAR_SEEDS[0]}-{PLANAR_SEEDS[-1]} "
                         f"at levels {', '.join(PLANAR_LEVELS)} once each, got {len(flat)} rows")
    if bool(nav["deterministic"]) != bool(planar["deterministic"]):
        raise ValueError(f"evaluation mode differs: Isaac run deterministic {bool(nav['deterministic'])}, planar "
                         f"validation deterministic {bool(planar['deterministic'])}; the pass rule needs the same mode")
    mkey = f"{name}_seed{MODEL_SEED}"
    a = ((nav.get("models") or {}).get(mkey) or {}).get("sha16")
    b = ((planar.get("models") or {}).get(mkey) or {}).get("sha16")
    if a is None or a != b:
        raise ValueError(f"{mkey}: model sha16 {a} in the Isaac run, {b} in the planar validation; the pass rule "
                         f"compares one model")
    e2e_cov = S.group_means(mine)[(name, "all")]["coverage"]
    planar_cov = S.group_means(flat)[(name, "all")]["coverage"]
    refused = int(sum(int(r["refused"]) for r in mine))
    mismatch = [r.get("refused_sensor_mismatch") for r in mine]
    gap = planar_cov - e2e_cov
    pass_rule = {"e2e": name, "deterministic": bool(nav["deterministic"]), "e2e_cov": e2e_cov,
                 "planar_cov": planar_cov, "margin": PASS_MARGIN, "threshold": planar_cov - PASS_MARGIN, "gap": gap,
                 "refused_total": refused,
                 "refused_sensor_mismatch_total": None if None in mismatch else int(sum(mismatch)),
                 "n_storey_draws": len(mine), "n_planar": len(flat),
                 "passed": bool(gap <= PASS_MARGIN + PASS_TOL and refused == 0)}
    groups = [dict(policy=p, level=lv, **g) for (p, lv), g in S.group_means(rows).items() if lv == LEVEL]
    comps = [dict(a=x, b=y, metric=m, level=LEVEL, **S.paired(rows, x, y, m, LEVEL))
             for x, y in ((name, "greedy"), (name, "hybrid"), ("hybrid", "greedy")) for m in SCORE_METRICS]
    return {"format": SCORE_FORMAT, "protocol": PROTOCOL_REF, "e2e": name, "deterministic": bool(nav["deterministic"]),
            "n_boot": S.N_BOOT, "boot_seed": S.BOOT_SEED, "groups": groups, "comparisons": comps,
            "split": _split(rows), "pass_rule": pass_rule}


def score_path(name: str, e2e=None, root=None) -> str:
    """root/<name>_score.json, or root/<name>_<e2e>_score.json when the end-to-end policy is named (a run holding
    both masked-arm finals is scored once per arm)."""
    import dr_train as T
    for v in (name,) if e2e is None else (name, e2e):
        if not T.PLAIN.fullmatch(str(v)):
            raise ValueError(f"names must be plain, got {v!r}")
    root = ISAAC_OUT if root is None else root
    return os.path.join(root, f"{name}_score.json" if e2e is None else f"{name}_{e2e}_score.json")


def score_run(name: str, planar_path: str, e2e=None, root=None) -> dict:
    """score_docs of root/name.json against the planar validation file, written once to score_path(name, e2e);
    returns that document as written."""
    dst = score_path(name, e2e, root)
    src = os.path.join(ISAAC_OUT if root is None else root, name + ".json")
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} exists; outputs are never overwritten")
    nav, planar = _read_json(src), _read_json(planar_path)
    out = score_docs(nav, planar, e2e)
    out.update(source=paths.posix(src), planar_source=paths.posix(planar_path), nav_code_sha16=nav.get("code_sha16"),
               models=nav.get("models"), planar_models=planar.get("models"))
    return json.loads(write_new_json(dst, out, indent=1).decode("utf-8"))


# ------------------------------------------------------------------------------------------------ Task 3: CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Drone policies on Isaac Sim storey-draws (route A): navigation batch "
                                             "and the change 4 score")
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("nav", help="fly the policies on the 40 storey-draws (resumes, never overwrites)")
    n.add_argument("--out", required=True, help="run name: work/out/samedata/drone/isaac/<out>/ and <out>.json")
    n.add_argument("--policies", required=True, help="comma list, e.g. oracle,greedy,hybrid,e2e_mask_ms")
    n.add_argument("--stochastic", action="store_true", help="sample the learned policies' actions")
    n.add_argument("--workers", type=int, default=1)
    n.add_argument("--models", default=None, help="default work/out/samedata/drone/models")
    s = sub.add_parser("score", help="groups, paired comparisons and the pass rule of a finished nav run")
    s.add_argument("--name", required=True)
    s.add_argument("--planar", required=True, help="the e2e model's planar validation file (dr_train eval JSON)")
    s.add_argument("--e2e", default=None, help="the end-to-end policy (needed when the run holds more than one); "
                                               "the score then goes to NAME_<e2e>_score.json")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "nav":
            pols = [p.strip() for p in args.policies.split(",") if p.strip()]
            doc = nav_run(args.out, pols, stochastic=args.stochastic, workers=args.workers, models_dir=args.models,
                          progress=True)
            print(f"dr_isaac nav {args.out}: {len(doc['rows'])} rows ({', '.join(pols)}; "
                  f"{'deterministic' if doc['deterministic'] else 'sampled'}; {len(doc['storeys'])} storey-draws; "
                  f"{doc['episodes_flown']} flown, {doc['episodes_reused']} reused) -> "
                  f"{paths.posix(os.path.join(ISAAC_OUT, args.out + '.json'))}")
        else:
            out = score_run(args.name, args.planar, args.e2e)
            pr = out["pass_rule"]
            print(f"dr_isaac score {args.name}: {pr['e2e']} coverage {pr['e2e_cov']:.3f} against planar "
                  f"{pr['planar_cov']:.3f} - {PASS_MARGIN:.2f}, refused {pr['refused_total']} -> pass rule "
                  f"{'PASS' if pr['passed'] else 'FAIL'} -> {paths.posix(score_path(args.name, args.e2e))}")
    except (ValueError, FileExistsError, FileNotFoundError, RuntimeError) as e:
        raise SystemExit(f"dr_isaac {args.cmd}: {e}")


if __name__ == "__main__":
    main()
