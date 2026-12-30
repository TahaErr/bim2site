"""M4 Task 4: the browser's vehicle steps for driving by keys (vehicles.py), ports of vehicles.js GroundVehicle and
Drone, checked against vehicles.js in node (node/vehicles_ref.mjs, fn 'drive') in the page's worlds of five draws.

They serve M7's driving by keys and the browser profile's carry-over check; tours are made by Tasks 5 and 6.
"""
import math

import numpy as np

import collision as C
import scene_pkg
import vehicles as V
from conftest import NEEDS_SCENE, NODE_MAX_BYTES, loaded_on_import, needs_node, node_bytes, run_node
from test_collision import DEFAULT_DRAW, PACKAGE, draw_for_cases, enc, node_draw, same, scene_json

GROUND_KEYS = ("fwd", "back", "left", "right", "up", "down")
DRONE_KEYS = ("fwd", "back", "left", "right", "up", "down", "yawLeft", "yawRight", "gimbalUp", "gimbalDown")
DTS = (0.016, 0.05, 0.1, 0.25, math.nan)


def script(keys: tuple, n: int, seed: int) -> list:
    """n steps of [keys, dt]: key sets held for 5 to 60 steps, forward held most of the time, dt from DTS."""
    rng = np.random.default_rng(seed)
    steps = []
    while len(steps) < n:
        held = {k: bool(rng.random() < 0.3) for k in keys}
        held["fwd"] = bool(rng.random() < 0.75)
        dt = DTS[int(rng.integers(len(DTS)))] if rng.random() < 0.3 else 0.05
        for _ in range(int(rng.integers(5, 61))):
            steps.append([dict(held), dt])
    return steps[:n]


def scene_start() -> dict:
    """The scene's start pose, scene.json's start record."""
    return scene_pkg.load_scene(PACKAGE).meta["start"]


def runs_for(world, seed: int) -> list:
    """Two runs of each vehicle: from the scene's start, and from inside an obstacle box (stuck)."""
    start = scene_start()
    box = world.summary()["boxes"][len(world.boxes) // 2]
    k = int(start.get("storey") or 0)
    ft = world.floor_top(k)
    out = [{"vehicle": "ground", "pose": {"x": start["x"], "y": start["y"], "psi": 0.3}, "storey": k,
            "steps": script(GROUND_KEYS, 600, seed)},
           {"vehicle": "ground", "pose": {"x": box[3], "y": box[4], "psi": -2.0}, "storey": box[2],
            "steps": script(GROUND_KEYS, 300, seed + 1)},
           {"vehicle": "drone", "pose": {"x": start["x"], "y": start["y"], "z": ft + 1.6, "yaw": 1.0},
            "steps": script(DRONE_KEYS, 600, seed + 2)},
           {"vehicle": "drone", "pose": {"x": box[3], "y": box[4], "z": 0.5 * (box[9] + box[10]), "yaw": 0.0},
            "steps": script(DRONE_KEYS, 300, seed + 3)}]
    return out


def drive(world, run) -> list:
    p = run["pose"]
    if run["vehicle"] == "ground":
        veh = V.GroundVehicle(p["x"], p["y"], p["psi"], run["storey"])
    else:
        veh = V.Drone(p["x"], p["y"], p["z"], p["yaw"])
    out = []
    for keys, dt in run["steps"]:
        r = veh.step(keys, dt, world)
        cam = veh.camera(world)
        if run["vehicle"] == "ground":
            out.append([veh.x, veh.y, veh.psi, veh.v, veh.w, veh.pitch, veh.floor_top, r["bumped"], r["stuck"],
                        cam["z"]])
        else:
            out.append([veh.x, veh.y, veh.z, veh.yaw, veh.vx, veh.vy, veh.vz, veh.wz, veh.gimbal, r["bumped"],
                        r["stuck"]])
    return out


def node_runs(runs) -> list:
    return [{**r, "steps": [[k, enc(dt)] for k, dt in r["steps"]]} for r in runs]


@needs_node
@NEEDS_SCENE
def test_drive_matches_node(tmp_path):
    draws = [DEFAULT_DRAW] + draw_for_cases(4, tmp_path)
    bumps = stucks = 0
    for i, draw in enumerate(draws):
        world = C.build_world(PACKAGE, draw, "browser")
        runs = runs_for(world, 20261211 + 10 * i)
        ref = run_node("vehicles_ref.mjs", {"fn": "drive", "package": scene_json(), "draw": node_draw(draw),
                                            "runs": node_runs(runs)}, tmp_path)["results"]
        for j, run in enumerate(runs):
            got = drive(C.build_world(PACKAGE, draw, "browser"), run)
            bad = [s for s, (g, w) in enumerate(zip(got, ref[j], strict=True)) if not same(g, w)]
            assert bad == [], f"draw {i} run {j}: step {bad[0]} differs: {got[bad[0]]} against {ref[j][bad[0]]}"
            bumps += sum(1 for g in got if g[-3 if run["vehicle"] == "ground" else -2])
            stucks += sum(1 for g in got if g[-2 if run["vehicle"] == "ground" else -1])
    assert bumps > 0 and stucks > 0
    assert node_bytes(tmp_path) < NODE_MAX_BYTES


@needs_node
def test_constants_match_node(tmp_path):
    ref = run_node("vehicles_ref.mjs", {"fn": "constants"}, tmp_path)["results"]
    assert dict(V.GROUND) == ref["GROUND"] and dict(V.DRONE) == ref["DRONE"] and V.DT_MAX == ref["DT_MAX"]


@NEEDS_SCENE
def test_stuck_vehicle_backs_out():
    world = C.build_world(PACKAGE, DEFAULT_DRAW, "browser")
    box = next(b for b in world.boxes if b.a > 0.4 and b.b > 0.2 and b.z1 - b.z0 > 1.0)
    car = V.GroundVehicle(box.cx, box.cy, 0.7, box.storey)
    depth = C._box_signed(box, car.x, car.y)
    moves = 0
    for i in range(400):
        keys = {"fwd": True, "left": i % 90 < 30}
        x, y = car.x, car.y
        assert car.step(keys, 0.05, world)["stuck"] or depth >= 0.30
        moves += (car.x, car.y) != (x, y)
        d = C._box_signed(box, car.x, car.y)
        assert d >= depth - C.SD_TOL                    # never deeper into the box it stands in
        depth = d
    assert moves > 0                                    # not frozen where it stands
    drone = V.Drone(box.cx, box.cy, 0.5 * (box.z0 + box.z1), 0.0)
    depth = C._prism_signed(C._box_signed(box, drone.x, drone.y), drone.z, box.z0, box.z1)
    for i in range(300):
        drone.step({"fwd": True, "up": i % 50 < 10}, 0.05, world)
        d = C._prism_signed(C._box_signed(box, drone.x, drone.y), drone.z, box.z0, box.z1)
        assert d >= depth - C.SD_TOL
        depth = d


def test_free_flight_and_zero_steps():
    drone = V.Drone(1.0, 2.0, 3.0, 0.5)
    assert drone.step({"fwd": True}, math.nan, None) == {"bumped": False, "stuck": False}
    assert (drone.x, drone.y, drone.z, drone.vx) == (1.0, 2.0, 3.0, 0)
    for _ in range(100):
        drone.step({"fwd": True, "left": True}, 0.1, None)
    assert math.hypot(drone.vx, drone.vy) <= V.DRONE["vHorizontal"] + 1e-12
    car = V.GroundVehicle(0.0, 0.0, 4.0, 2.5)
    assert car.storey == 0 and -math.pi <= car.psi < math.pi
    assert V.wrap_angle(math.inf) != V.wrap_angle(math.inf)            # NaN, as JavaScript's % gives


def test_vehicles_import_no_engine():
    assert loaded_on_import("vehicles", ["pxr", "isaacsim", "omni", "carb", "collision"]) == []
