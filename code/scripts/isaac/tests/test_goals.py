"""M4 Task 5: robot goals from the BIM (goals.py): targets, candidate views, visibility, tours.py's pure functions as
ports, the seeded start and the goals of a storey."""
import json
import math
import os
import subprocess
import sys

import numpy as np

import collision as C
import frozen
import goals as GO
import paths as P
import profiles
import raycast as R
from conftest import ISAAC_DIR, NEEDS_SCENE
from test_collision import DEFAULT_DRAW, PACKAGE
from test_ground_tour import rect, room_grid


def test_pure_functions_equal_tours():
    tours = frozen.load("tours")
    rng = np.random.default_rng(8)
    grid = room_grid([rect(4, 2, 5, 6), rect(8, 0, 9, 4)])
    for i in range(200):
        view = {"x": float(rng.uniform(0, 12)), "y": float(rng.uniform(0, 8)),
                "heading_deg": float(rng.uniform(-400, 400)), "dist_m": float(rng.uniform(1.5, 9)),
                "vis_frac": float(rng.random())}
        center = (float(rng.uniform(0, 12)), float(rng.uniform(0, 8)))
        assert GO.bim_score(view, center) == tours.bim_score(view, center)
        k = (int(rng.integers(0, 5)), int(rng.integers(0, 3)), int(rng.integers(0, 60)))
        assert GO.jitter(*k) == tours.jitter(*k)
        jit = tours.jitter(*k)
        assert GO.resolve_goal(grid, view, jit) == tours.resolve_goal(grid, view, jit)
        assert GO.wrap_deg(view["heading_deg"]) == tours.wrap_deg(view["heading_deg"])


@NEEDS_SCENE
def test_candidate_views_free_and_facing():
    world = C.build_world(PACKAGE, DEFAULT_DRAW, "browser")
    meshes = R.SceneMeshes(PACKAGE, DEFAULT_DRAW)
    tg = GO.targets(meshes, PACKAGE, DEFAULT_DRAW, 1)
    assert tg and all(t["role"] in ("column", "wall") for t in tg) and [t["id"] for t in tg] == sorted(t["id"]
                                                                                                    for t in tg)
    for target in tg[:5]:
        views = GO.candidate_views(world, target, 1, 20261210)
        assert views == GO.candidate_views(world, target, 1, 20261210)
        assert 0 < len(views) <= 24
        for v in views:
            assert world.ground_free(v["x"], v["y"], 1, 0.5)
            assert 1.5 <= v["dist_m"] <= 9.0
            cx, cy = target["center"]
            assert abs(math.hypot(cx - v["x"], cy - v["y"]) - v["dist_m"]) <= 1e-9
            bearing = math.degrees(math.atan2(cy - v["y"], cx - v["x"]))
            assert abs(GO.wrap_deg(bearing - v["heading_deg"])) <= 1e-9


def test_visibility_simple_scene():
    # a 0.4 m square target 3.4 m high seen from 5 m: every sample visible; a thin wall 1.7 m high just in front of
    # it hides the 6 lower of the 12 levels on both silhouette edges
    target_box = R._box_tris(0.0, 0.0, 1.7, 0.4, 0.4, 3.4, 0.0)
    wall = R._box_tris(0.5, 0.0, 0.85, 0.05, 2.0, 1.7, 0.0)
    storeys = [{"floor_top": 0.0}]

    class El:
        def __init__(self, i):
            self.id, self.storey = i, 0

    els = [El(1), El(2)]
    target = {"id": 1, "center": (0.0, 0.0), "corners": GO._corners({"cx": 0.0, "cy": 0.0, "ux": 1.0, "uy": 0.0,
                                                                     "a": 0.2, "b": 0.2})}
    view = {"x": 5.0, "y": 0.0, "heading_deg": 180.0, "dist_m": 5.0}
    alone = R.SceneMeshes.from_groups([(1, 3, target_box)], storeys, els)
    both = R.SceneMeshes.from_groups([(1, 3, target_box), (2, 4, wall)], storeys, els)
    assert GO.visibility(alone, view, target, 1.43) == 1.0
    assert GO.visibility(both, view, target, 1.43) == 0.5


def test_start_cell():
    grid = room_grid([rect(4, 2, 5, 6)])
    a = GO.start_cell(grid, (0.0, 0.0, 3.0, 8.0), 20261210)
    assert a == GO.start_cell(grid, (0.0, 0.0, 3.0, 8.0), 20261210) != GO.start_cell(grid, (0.0, 0.0, 3.0, 8.0), 1)
    assert 0 <= a[0] <= 3 and grid.is_plannable(np.array(a[:2])) and -math.pi <= a[2] < math.pi


@NEEDS_SCENE
def test_goals_read_no_real_data():
    code = ("import json, os, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "opened = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], str):\n"
            "        opened.append(args[0])\n"
            "sys.addaudithook(hook)\n"
            "import numpy as np, collision, goals, raycast, profiles, frozen, paths as P\n"
            "pkg = os.path.join(P.SCENES_DIR, P.SCENE_ID)\n"
            "draw = json.loads(sys.argv[2])\n"
            "world = collision.build_world(pkg, draw, 'browser')\n"
            "meshes = raycast.SceneMeshes(pkg, draw)\n"
            "robot = frozen.load('robot')\n"
            "b = world.bounds\n"
            "box = [(b['min'][0] + 20, b['min'][1] + 20), (b['max'][0] - 20, b['min'][1] + 20),\n"
            "       (b['max'][0] - 20, b['max'][1] - 20), (b['min'][0] + 20, b['max'][1] - 20)]\n"
            "grid = robot.OccupancyGrid([], np.array(box), res=0.1)\n"
            "out = goals.goals_for_storey(world, grid, meshes, pkg, draw, 1, 20261210,\n"
            "                             profiles.profile('robot', 'device'), n_targets=3)\n"
            "print(json.dumps({'goals': len(out), 'opened': opened}))\n")
    done = subprocess.run([sys.executable, "-B", "-c", code, ISAAC_DIR, json.dumps(DEFAULT_DRAW)],
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["goals"] == 3
    work = os.path.abspath(os.path.join(P.PROJECT, "work")).replace("\\", "/").lower() + "/"
    scene = os.path.abspath(os.path.join(P.SCENES_DIR, P.SCENE_ID)).replace("\\", "/").lower() + "/"
    for path in result["opened"]:
        p = os.path.abspath(path).replace("\\", "/").lower()
        assert not p.startswith(work) or p.startswith(scene), path


@NEEDS_SCENE
def test_goals_for_storey_repeat():
    world = C.build_world(PACKAGE, DEFAULT_DRAW, "browser")
    meshes = R.SceneMeshes(PACKAGE, DEFAULT_DRAW)
    robot = frozen.load("robot")
    b = world.bounds
    box = [(b["min"][0] + 20, b["min"][1] + 20), (b["max"][0] - 20, b["min"][1] + 20),
           (b["max"][0] - 20, b["max"][1] - 20), (b["min"][0] + 20, b["max"][1] - 20)]
    grid = robot.OccupancyGrid([], np.array(box), res=0.1)
    prof = profiles.profile("robot", "device")
    a = GO.goals_for_storey(world, grid, meshes, PACKAGE, DEFAULT_DRAW, 1, 20261210, prof, n_targets=3)
    assert a == GO.goals_for_storey(world, grid, meshes, PACKAGE, DEFAULT_DRAW, 1, 20261210, prof, n_targets=3)
    assert len(a) == 3 and len({g["target"] for g in a}) == 3
    assert all(g["source"] in ("jittered", "jittered_snapped", "unjittered") for g in a)
