"""M4 Task 18: the tour runs in Isaac Sim (replay.py), engine-free: the run's plan (flavour, camera samples and their
capture times, LiDAR sweeps, D455 frames), the order of events with stand-in engines, the poses set per render frame,
the folders, the element and class of a LiDAR return's prim, the pinned probe record and the stages the runs open."""
import math
import os

import numpy as np
import pytest

import m4_paths
import paths as P
import render_frames as RF
import replay as R
from conftest import import_closure, loaded_on_import, needs_stage

CHECK = {"dataset": "gercekci-v2", "draw": "c040_d02"}
STAGE = "D:/isaac/out/m3/{variant}/stages/gercekci-v2/c040_d02/{flavour}/stage.usdc"


def tour(camera_hz=20.0, rates=(("fast", 25.0), ("slow", 10.0)), window=0.6, duration=0.8, goal=0.123,
         kind="device", d455=True, still=(), cam_times=None):
    """A synthetic tour content: the vehicle moves along x at 1 m/s (x = t), camera samples at camera_hz and at the
    goal's time (or at cam_times), each LiDAR's sweeps as trajectory._sweeps stores them over the window; the samples
    at the times in still copy the pose of the sample before them."""
    cam_t = (sorted(cam_times) if cam_times is not None else
             sorted({k / camera_hz for k in range(int(math.floor(duration * camera_hz + 1e-9)) + 1)} | {goal}))
    poses = []
    for t in cam_t:
        row = [t, 0.0, 1.43, math.nan, 0.0, 0.0, 0.0]
        poses.append(list(poses[-1]) if (t in still and poses) else row)
    arrays = {"cam_sample_t": np.array(cam_t, np.float64), "cam_sample_pose": np.array(poses, np.float64)}
    if d455:
        arrays["d455_t"] = np.array(cam_t, np.float64)
        arrays["d455_pose"] = np.array([[p[0] + 0.2, 0.0, 0.3, math.nan, 0.0, 0.0, 0.0] for p in poses], np.float64)
    lidars = {}
    for name, rate in rates:
        spans, offsets, rows = [], [0], []
        i = 0
        while (i + 1) / rate <= window:
            t0, t1 = i / rate, (i + 1) / rate
            grid = [k / 200 for k in range(int(math.floor(t0 * 200)), int(math.ceil(t1 * 200)) + 1)
                    if t0 < k / 200 < t1]
            for t in [t0, *grid, t1]:
                rows.append([t, t + 0.1, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0])
            spans.append((t0, t1))
            offsets.append(len(rows))
            i += 1
        arrays[f"lidar_{name}_span"] = np.array(spans, np.float64).reshape(-1, 2)
        arrays[f"lidar_{name}_offsets"] = np.array(offsets, np.int64)
        arrays[f"lidar_{name}_poses"] = np.array(rows, np.float64).reshape(-1, 8)
        lidars[name] = {"rate_hz": rate, "mount": [0.1, 0.0, 0.75], "sweeps": i}
    meta = {"format": "m4-trajectory-1", "kind": kind, "vehicle": "robot", "tour": "test_tour", "seed": 7,
            "dataset": CHECK["dataset"], "draw": CHECK["draw"], "duration_s": duration, "lidars": lidars,
            "sampling": {"camera_hz": camera_hz, "lidar_window_s": window}}
    return {"meta": meta, "arrays": arrays}


def inside_a_sweep(plan, t) -> bool:
    return any(s["t0"] + 1e-9 < t < s["t1"] - 1e-9 for sweeps in plan["sweeps"].values() for s in sweeps)


# ---------------------------------------------------------------------------------------------------------- the plan

def test_plan_run():
    content = tour()
    plan = R.plan_run(content, "flat", "moving")
    assert plan["flavour"] == "flat" and plan["step_hz"] == 50 and plan["pass"] == "flat" and plan["mode"] == "moving"
    assert [s["t"] for s in plan["samples"]] == list(content["arrays"]["cam_sample_t"])
    assert [s["key"] for s in plan["samples"]] == [str(i) for i in range(len(plan["samples"]))]
    # every stored sweep runs whole: all of them, in order, each spanning whole render frames
    for name, rate in (("fast", 25.0), ("slow", 10.0)):
        sweeps = plan["sweeps"][name]
        assert len(sweeps) == content["meta"]["lidars"][name]["sweeps"] == int(round(0.6 * rate))
        assert [s["index"] for s in sweeps] == list(range(len(sweeps)))
        assert all(s["last_frame"] - s["first_frame"] == 50 / rate for s in sweeps)
        assert all(a["last_frame"] == b["first_frame"] for a, b in zip(sweeps, sweeps[1:]))
    assert plan["frames"] == 30
    for s in plan["samples"]:
        assert not inside_a_sweep(plan, s["capture_t"])               # captured when no sweep is in progress
        assert s["capture_t"] >= s["t"] - 1e-12
        if inside_a_sweep(plan, s["t"]):
            # the next time with no sweep in progress: the next boundary common to both LiDARs (every 0.2 s)
            assert s["capture_t"] == pytest.approx(math.ceil(s["t"] / 0.2 - 1e-9) * 0.2, abs=1e-12)
            assert s["boundary"] == round(s["capture_t"] * 50)
        elif s["t"] <= 0.6 + 1e-9:
            assert s["capture_t"] == s["t"] and s["boundary"] == round(s["t"] * 50)
        else:
            assert s["capture_t"] == s["t"] and s["boundary"] is None  # after the window
    goal = next(s for s in plan["samples"] if s["t"] == 0.123)
    assert goal["capture_t"] == pytest.approx(0.2) and goal["pose"]["x"] == 0.123    # posed at its own time
    assert [d["t"] for d in plan["d455"]] == [s["t"] for s in plan["samples"]]
    # static: the camera frames alone, each at its own time; the D455 stays in the flat pass
    static = R.plan_run(content, "flat", "static")
    assert static["sweeps"] == {} and static["frames"] == 0 and len(static["d455"]) == len(static["samples"])
    assert all(s["capture_t"] == s["t"] and s["boundary"] is None for s in static["samples"])
    # hold: the sweeps as in moving
    hold = R.plan_run(content, "flat", "hold")
    assert hold["sweeps"] == plan["sweeps"] and [s["capture_t"] for s in hold["samples"]] == [
        s["capture_t"] for s in plan["samples"]]
    # the colour pass: no LiDAR, no D455, the inset flavour
    for mode in ("moving", "static"):
        colour = R.plan_run(content, "colour", mode)
        assert colour["flavour"] == "inset" and colour["sweeps"] == {} and colour["d455"] == []
        assert [s["t"] for s in colour["samples"]] == [s["t"] for s in plan["samples"]]
    # a tour without a D455 gives no D455 frames; the browser profile steps 1/60 s
    browser = R.plan_run(tour(kind="browser", d455=False, rates=(("a", 15.0), ("b", 10.0))), "flat", "hold")
    assert browser["d455"] == [] and browser["step_hz"] == 60
    assert all(s["last_frame"] - s["first_frame"] == 4 for s in browser["sweeps"]["a"])


def test_plan_run_limit():
    content = tour()
    plan = R.plan_run(content, "flat", "repeat", limit=5)
    assert [s["t"] for s in plan["samples"]] == [0.0, 0.05, 0.1, 0.123, 0.15]
    last = plan["samples"][-1]["capture_t"]
    assert last == pytest.approx(0.2)
    for name, sweeps in plan["sweeps"].items():
        assert sweeps and all(s["t1"] <= last + 1e-9 for s in sweeps)
        full = R.plan_run(content, "flat", "moving")["sweeps"][name]
        assert sweeps == [s for s in full if s["t1"] <= last + 1e-9]
    assert plan["frames"] == 10 and len(plan["d455"]) == 5
    assert R.plan_run(content, "flat", "moving", limit=5)["sweeps"] == plan["sweeps"]
    with pytest.raises(ValueError, match="limit"):
        R.plan_run(content, "flat", "repeat")
    for bad in ((content, "flat", "fast"), (content, "grey", "moving")):
        with pytest.raises(ValueError):
            R.plan_run(*bad)
    with pytest.raises(ValueError, match="divide"):                    # 25 Hz does not divide a 1/60 s step
        R.plan_run(tour(kind="browser"), "flat", "moving")


def test_label_sources():
    """Depth and labels of the camera, the D455 and the LiDARs come from the flat pass (the true geometry), their labels
    on coplanar faces from the tie pass on the inset stage (the M4 addendum, 12 Dec 2026), colour from the inset."""
    content = tour()
    for mode in R.MODES:
        limit = 3 if mode == "repeat" else None
        flat = R.plan_run(content, "flat", mode, limit)
        tie = R.plan_run(content, "tie", mode, limit)
        colour = R.plan_run(content, "colour", mode, limit)
        assert flat["flavour"] == "flat" and tie["flavour"] == "inset" and colour["flavour"] == "inset"
        assert colour["sweeps"] == {} and colour["d455"] == []         # LiDAR and D455 only in the flat and tie passes
        assert tie["pass"] == "tie" and flat["pass"] == "flat"
    assert R.PASSES == ("flat", "colour", "tie")
    assert R.PASS_FILES["flat"] == ("labels.npz", "labels.json", "flat.json")
    assert R.PASS_FILES["tie"] == ("labels.npz", "labels.json", "tie.json")
    assert R.PASS_FILES["colour"] == RF.PASSES["inset"]
    assert R.FLAVOUR == {"flat": "flat", "colour": "inset", "tie": "inset"}


def test_tie_pass_plans_as_flat():
    """The tie pass plans as the flat pass in every mode: the same samples and capture times, D455 frames, sweeps and
    render frames, so that each of its frames, D455 frames and returns pairs with the flat pass's."""
    content = tour()
    for mode in R.MODES:
        limit = 3 if mode == "repeat" else None
        flat = R.plan_run(content, "flat", mode, limit)
        tie = R.plan_run(content, "tie", mode, limit)
        same = {k: v for k, v in flat.items() if k not in ("pass", "flavour")}
        assert {k: v for k, v in tie.items() if k not in ("pass", "flavour")} == same
        assert set(tie) == set(flat)
    browser = tour(kind="browser", d455=False, rates=(("a", 15.0), ("b", 10.0)))
    assert ({k: v for k, v in R.plan_run(browser, "tie", "hold").items() if k not in ("pass", "flavour")}
            == {k: v for k, v in R.plan_run(browser, "flat", "hold").items() if k not in ("pass", "flavour")})


def test_tie_pass_captures_as_flat():
    """The tie pass drives the stand-in engine as the flat pass does (the same calls in the same order), and
    take_sample keeps no HDR rule for it (no hdr_repeat in its results)."""
    flat_ops, flat_sampled, flat_swept, _ = run_stand_in(R.plan_run(tour(), "flat", "moving"))
    tie_ops, tie_sampled, tie_swept, _ = run_stand_in(R.plan_run(tour(), "tie", "moving"))
    assert tie_ops.calls == flat_ops.calls and tie_swept == flat_swept
    assert [k for k, _ in tie_sampled] == [k for k, _ in flat_sampled]
    assert all("hdr_repeat" not in res for _, res in tie_sampled)


def test_engine_captures_the_label_product_alone_in_the_tie_pass(monkeypatch):
    """Engine.settle and Engine.checked capture the label product alone in the flat and tie passes (isaac_app.capture,
    render_frames.checked_capture with 'flat' and no rgb product) and both products in the colour pass, with the
    render products stood in for."""
    seen = []
    monkeypatch.setattr(R.isaac_app, "capture", lambda annotators: seen.append(("label",)) or {})
    monkeypatch.setattr(R.render_frames, "capture_both", lambda opened, rgb: seen.append(("both", rgb)) or {})
    monkeypatch.setattr(R.render_frames, "checked_capture",
                        lambda opened, rgb, key, usd: (seen.append(("checked", rgb, usd)), ({}, {}))[1])
    rgb = {"rt_subframes": 1}
    for pass_, want in (("tie", [("label",), ("checked", None, "flat")]),
                        ("flat", [("label",), ("checked", None, "flat")]),
                        ("colour", [("both", rgb), ("checked", rgb, "inset")])):
        engine = R.Engine(None, {"plan": R.plan_run(tour(), pass_, "static"), "rgb": rgb if pass_ == "colour" else None})
        engine.opened = {"annotators": {}}
        seen.clear()
        engine.settle()
        engine.checked("0")
        assert seen == want, pass_


def test_sample_records():
    plan = R.plan_run(tour(), "flat", "moving")
    s = plan["samples"][3]
    rec = R.sample_record(s)
    assert rec == {"key": "3", "pose": s["pose"], "exposure": None}   # pre-flight M15: exposure is set by Task 19


# ------------------------------------------------------------------------------------------- the events and the poses

class StandIn:
    """A stand-in engine: it records each call, counts the render frames, delivers a sweep one frame after the frame
    that ends it (as RTX did in the probe), and gives captures whose depth follows the pose (or a fixed depth). As RTX
    did in diagnostic run 1, an update with the timeline held delivers every sweep that has ended, and a camera capture
    made before a sweep that has ended was delivered hands that sweep on with broken times ("broken": True)."""

    def __init__(self, plan, frozen_depth=False):
        self.plan, self.calls, self.frames_done, self.pending, self.frozen = plan, [], 0, [], frozen_depth
        self.pose_x = None
        self.sweep_frames = {name: int(round(plan["step_hz"] / rate))
                             for name, rate in plan["rates"].items()}

    def pose(self, record, d455):
        self.calls.append(("pose", record["key"], self.frames_done))
        self.pose_x = record["pose"]["x"]

    def _capture(self):
        depth = np.full((4, 6), 1.0 if self.frozen else 1.0 + self.pose_x, np.float32)
        ids = np.zeros((4, 6), np.uint32)
        cap = {"rgba": np.zeros((4, 6, 4), np.uint8), "sem": (ids, {"0": {"class": "ground"}}),
               "inst": (ids, {"0": "/World/Ground"}), "depth": depth}
        if self.plan["d455"]:
            cap["d455"] = {"rgba": cap["rgba"], "sem": cap["sem"], "inst": cap["inst"], "depth": depth + 0.5}
        if self.plan["pass"] == "colour":
            cap["hdr"] = np.full((4, 6, 4), 0.25 + (0 if self.frozen else self.pose_x), np.float16)
        return cap

    def _break_pending(self):
        self.pending = [(name, i, self.frames_done, True) for name, i, due, broken in self.pending]

    def settle(self):
        self.calls.append(("settle", None, self.frames_done))
        self._break_pending()
        return self._capture()

    def checked(self, key):
        self.calls.append(("checked", key, self.frames_done))
        self._break_pending()
        return self._capture(), {"before_capture": {}}

    def hold(self):
        self.calls.append(("hold", None, self.frames_done))
        self.pending = [(name, i, self.frames_done, broken) for name, i, due, broken in self.pending]

    def frame(self, f, poses):
        self.calls.append(("frame", f, self.frames_done))
        self.frames_done += 1
        ended = self.frames_done
        for name, n in self.sweep_frames.items():
            if ended % n == 0:
                self.pending.append((name, ended // n - 1, ended + 1, False))     # delivered after the next frame

    def received(self):
        out = [(name, {"timestamp_ns": int(round(i * 1e9 / self.plan["rates"][name])), "i": i, "broken": broken})
               for name, i, due, broken in self.pending if due <= self.frames_done]
        self.pending = [p for p in self.pending if p[2] > self.frames_done]
        return out

    def pause(self):
        self.calls.append(("pause", None, self.frames_done))


def run_stand_in(plan, frozen=False):
    ops = StandIn(plan, frozen)
    sampled, swept = [], []
    poses = R.frame_poses(plan, None, pose_at=lambda t: {"p": np.array([t, 0.0, 0.0]),
                                                         "q": np.array([1.0, 0.0, 0.0, 0.0])})
    out = R.drive(plan, ops, poses, on_sample=lambda s, res: sampled.append((s["key"], res)),
                  on_sweep=lambda name, i, sweep: swept.append((name, i, sweep["i"], sweep["broken"])))
    return ops, sampled, swept, out


def test_capture_order_with_stand_ins():
    plan = R.plan_run(tour(), "flat", "moving")
    ops, sampled, swept, out = run_stand_in(plan)
    calls = ops.calls
    # pose, settle, two captures for each camera sample, contiguous
    for s in plan["samples"]:
        at = [k for k, c in enumerate(calls) if c[0] == "pose" and c[1] == s["key"]]
        assert len(at) == 1
        k = at[0]
        assert [c[0] for c in calls[k:k + 4]] == ["pose", "settle", "checked", "checked"]
        assert calls[k + 2][1] == calls[k + 3][1] == s["key"]
        # captured when no sweep is in progress: the frames done so far end at a time outside every sweep
        t_now = calls[k][2] / plan["step_hz"]
        if s["boundary"] is not None:
            assert calls[k][2] == s["boundary"] and not inside_a_sweep(plan, t_now)
        else:
            assert calls[k][2] >= plan["frames"]                       # after every planned sweep has run
    # before the captures at a boundary that ends sweeps, the timeline is held until those sweeps have arrived
    for s in plan["samples"]:
        k = next(k for k, c in enumerate(calls) if c[0] == "pose" and c[1] == s["key"])
        if s["boundary"] and s["key"] == min((x for x in plan["samples"] if x["boundary"] == s["boundary"]),
                                             key=lambda x: x["index"])["key"]:
            assert calls[k - 1][0] == "hold" and calls[k - 1][2] == s["boundary"]
    assert out["holds"] == len({s["boundary"] for s in plan["samples"] if s["boundary"]})
    frames = [c[1] for c in calls if c[0] == "frame"]
    assert frames == list(range(plan["frames"]))                       # the last sweeps arrived through a hold
    assert [c[0] for c in calls].count("pause") == 1
    pause_at = next(k for k, c in enumerate(calls) if c[0] == "pause")
    assert all(c[0] != "frame" for c in calls[pause_at:])
    # every planned sweep arrived once, under its index; none beyond the plan was handed on
    for name, sweeps in plan["sweeps"].items():
        assert sorted(i for n, i, _, _ in swept if n == name) == [s["index"] for s in sweeps]
        assert all(i == j for n, i, j, _ in swept if n == name)
    assert not any(broken for *_, broken in swept)                     # every sweep arrived before a capture
    assert out["sweeps"] == {name: len(s) for name, s in plan["sweeps"].items()}
    assert [k for k, _ in sampled] == [s["key"] for s in sorted(plan["samples"], key=lambda s: (
        s["boundary"] if s["boundary"] is not None else 10 ** 9, int(s["key"])))]
    assert out["frames"]["t_start"][0] == 0.0 and len(out["frames"]["t_start"]) == plan["frames"]
    assert out["drain_frames"] == 0


def test_drain_when_no_sample_ends_the_window():
    """Without a sample at the window's end, frames run on after the last planned frame until its sweeps arrive."""
    plan = R.plan_run(tour(cam_times=(0.0, 0.1, 0.7, 0.75)), "flat", "moving")
    assert [s["boundary"] for s in plan["samples"]] == [0, 10, None, None]
    ops, sampled, swept, out = run_stand_in(plan)
    calls = ops.calls
    frames = [c[1] for c in calls if c[0] == "frame"]
    assert frames == list(range(plan["frames"] + 1)) and out["drain_frames"] == 1
    assert out["frames"]["drain"].tolist() == [False] * plan["frames"] + [True]
    pause_at = next(k for k, c in enumerate(calls) if c[0] == "pause")
    assert [c[0] for c in calls[pause_at + 1:]].count("pose") == 2 and not any(
        c[0] == "frame" for c in calls[pause_at:])
    assert not any(broken for *_, broken in swept)
    assert out["sweeps"] == {name: len(s) for name, s in plan["sweeps"].items()}


def test_stale_check_only_between_different_poses():
    # two samples with equal poses and equal captures pass (no stale check between them) ...
    still = tour(still=(0.7,), window=0.2, duration=0.75)
    plan = R.plan_run(still, "flat", "static")
    ops = StandIn(plan, frozen_depth=False)
    R.drive(plan, ops, {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)
    # ... while two samples with different poses and equal depth are stale
    with pytest.raises(R.isaac_app.Refusal, match="equals the previous"):
        R.drive(plan, StandIn(plan, frozen_depth=True), {}, on_sample=lambda s, r: None,
                on_sweep=lambda *a: None)
    colour = R.plan_run(still, "colour", "static")
    with pytest.raises(R.isaac_app.Refusal, match="previous"):
        R.drive(colour, StandIn(colour, frozen_depth=True), {}, on_sample=lambda s, r: None,
                on_sweep=lambda *a: None)


def test_flat_repeat_rule():
    """Pre-flight M28: the flat pass's two captures are compared as the inset pass compares them (ids, maps and depth),
    and the D455's too."""
    plan = R.plan_run(tour(window=0.2, duration=0.3), "flat", "static")

    class Lagging(StandIn):
        def checked(self, key):
            cap, readings = super().checked(key)
            if sum(1 for c in self.calls if c[0] == "checked") % 2 == 0:       # the kept capture's ids differ
                cap["inst"] = (cap["inst"][0] + 1, cap["inst"][1])
            return cap, readings

    with pytest.raises(R.isaac_app.Refusal, match="instance ids"):
        R.drive(plan, Lagging(plan), {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)

    class D455Lag(StandIn):
        def checked(self, key):
            cap, readings = super().checked(key)
            if sum(1 for c in self.calls if c[0] == "checked") % 2 == 0:
                cap["d455"] = dict(cap["d455"], depth=cap["d455"]["depth"] + 1)
            return cap, readings

    with pytest.raises(R.isaac_app.Refusal, match="D455"):
        R.drive(plan, D455Lag(plan), {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)


def losing(lost):
    class Losing(StandIn):
        def received(self):
            return [r for r in super().received() if (r[0], r[1]["i"]) != lost]
    return Losing


def test_missing_sweep_is_refused():
    # before the captures at the next boundary (0.4 s) after the sweep ends (0.3 s): held updates, then a refusal
    plan = R.plan_run(tour(), "flat", "moving")
    ops = losing(("slow", 2))(plan)
    with pytest.raises(R.isaac_app.Refusal, match="the LiDAR slow: sweeps 2"):
        R.drive(plan, ops, {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)
    assert sum(1 for c in ops.calls if c[0] == "frame") == 20
    assert [c[0] for c in ops.calls[-R.HOLD_MAX_UPDATES:]] == ["hold"] * R.HOLD_MAX_UPDATES
    # the last sweep, when no sample ends the window: after the drain
    plan = R.plan_run(tour(cam_times=(0.0, 0.1, 0.7, 0.75)), "flat", "moving")
    ops = losing(("slow", 5))(plan)
    with pytest.raises(R.isaac_app.Refusal, match="the LiDAR slow: sweeps 5"):
        R.drive(plan, ops, {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)
    assert sum(1 for c in ops.calls if c[0] == "frame") == plan["frames"] + R.DRAIN_MAX_FRAMES


def test_sweep_index():
    plan = R.plan_run(tour(), "flat", "moving")
    assert R.sweep_index(plan, "fast", 0) == 0 and R.sweep_index(plan, "fast", 40_000_000) == 1
    assert R.sweep_index(plan, "slow", 300_000_000) == 3
    with pytest.raises(R.isaac_app.Refusal, match="not at a sweep's start"):
        R.sweep_index(plan, "slow", 150_000_000)


def test_frame_poses():
    content = tour()
    plan = R.plan_run(content, "flat", "moving")

    def pose_at(t):
        return {"p": np.array([t, 2.0, 0.0]), "q": np.array([math.cos(t / 2), 0.0, 0.0, math.sin(t / 2)])}

    poses = R.frame_poses(plan, content, pose_at=pose_at)
    mount = np.array(content["meta"]["lidars"]["slow"]["mount"])
    for f in (0, 7, 29):
        t = (f + 0.5) / 50
        assert poses["slow"]["t_pose"][f] == t
        want = R.sensor_pose(pose_at(t), mount)
        np.testing.assert_array_equal(poses["slow"]["pose"][f], want)
        c, s = math.cos(t), math.sin(t)
        assert want[:3].tolist() == pytest.approx([t + c * 0.1, 2.0 + s * 0.1, 0.75])   # the mount turned by yaw
    assert poses["slow"]["pose"].shape == (30, 7)
    # hold: each LiDAR keeps its sweep's first stored row through the sweep
    hold = R.frame_poses(R.plan_run(content, "flat", "hold"), content, pose_at=pose_at)
    rows = content["arrays"]["lidar_fast_poses"]
    offsets = content["arrays"]["lidar_fast_offsets"]
    for f in range(30):
        i = f // 2
        assert hold["fast"]["t_pose"][f] == i / 25
        np.testing.assert_array_equal(hold["fast"]["pose"][f], rows[offsets[i], 1:8])
    assert R.frame_poses(R.plan_run(content, "flat", "static"), content, pose_at=pose_at) == {}


def test_frame_poses_of_a_check_tour():
    stem = "robot_device"
    folder = m4_paths.m4_folder("trajectories")
    if not os.path.isfile(os.path.join(folder, stem + ".json")):
        pytest.skip("the check tour is missing")
    import traj_read
    content = traj_read.read(stem)
    plan = R.plan_run(content, "flat", "repeat", limit=2)
    poses = R.frame_poses(plan, content)
    sweeps = traj_read.sweep_poses(content, "vlp16")
    # the middle of frame 0 (0.01 s) lies on the 200 Hz grid: the stored row of the first sweep at that time
    row = next(r for r in sweeps[0]["poses"] if r[0] == 0.01)
    np.testing.assert_allclose(poses["vlp16"]["pose"][0], row[1:8], rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------------- folders, prims and the record

def test_run_folders_distinct():
    folders = {(v, p, m): R.run_folder(v, "robot_device", p, m) for v in P.VARIANTS for p in R.PASSES
               for m in R.MODES}
    assert len(set(folders.values())) == len(folders)
    root = m4_paths.m4_folder("tour_runs")
    for (v, p, m), folder in folders.items():
        assert folder == os.path.join(root, v, "robot_device", f"{p}-{m}")
        assert "/replay/" not in folder.replace("\\", "/").lower() + "/"
    with pytest.raises(ValueError):
        R.run_folder("full", "../x", "flat", "moving")


def manifests():
    return {"path_value": {"/World/Building/Storey_1/E0005": 6, "/World/Parts/E0005/panel": 6,
                           "/World/Props/P0000": 936, "/World/Site/Added/litter/Item_01013/paper_white_v2": 1014,
                           "/World/Ground": 0, "/World/Parts/E0007/tie": 8},
            "classes": {"/World/Building/Storey_1/E0005": "wall", "/World/Parts/E0005/panel": "panel",
                        "/World/Props/P0000": "prop", "/World/Site/Added/litter/Item_01013/paper_white_v2": "material",
                        "/World/Ground": "ground"}}


def test_element_of():
    m = manifests()
    assert R.element_of("/World/Building/Storey_1/E0005", m) == (5, 4)          # an element: its id, wall
    assert R.element_of("/World/Parts/E0005/panel", m) == (5, 6)                # a part: its host's id, panel
    assert R.element_of("/World/Props/P0000", m) == (935, 9)                    # a page prop
    assert R.element_of("/World/Site/Added/litter/Item_01013/paper_white_v2", m) == (1013, 11)   # a site item
    assert R.element_of("/World/Ground", m) == (-1, 0)                          # the ground
    assert R.element_of("/World/Building/Storey_1/E0005/subset_1", m) == (5, 4)  # a prim below a known one
    for bad in ("/World/Nothing", "", "/World", "/World/Parts/E0007/tie"):     # unknown, or known without a class
        with pytest.raises(ValueError):
            R.element_of(bad, m)


def test_return_arrays():
    m = manifests()
    sweep = {"x": np.array([1.0, 0.0, 2.0, 3.0], np.float32), "y": np.zeros(4, np.float32),
             "z": np.zeros(4, np.float32), "hit": np.array([True, False, True, True]),
             "channel": np.array([1, 0, 0, 1]), "column": np.array([0, 1, 0, 1]),
             "time_offset_ns": np.array([5, 6, 7, 8]), "normal": np.tile([[-1.0, 0.0, 0.0]], (4, 1)),
             "prim": np.array(["/World/Ground", "", "/World/Parts/E0005/panel", ""])}
    out = R.return_arrays(sweep, m)
    import lidar_model
    assert R.RETURN_FIELDS == tuple(lidar_model.RETURN_ARRAYS)
    assert {k: str(v.dtype) for k, v in out.items()} == lidar_model.RETURN_ARRAYS
    # beam order: (channel, column) = (0, 0), (0, 1), (1, 0), (1, 1)
    assert out["channel"].tolist() == [0, 0, 1, 1] and out["column"].tolist() == [0, 1, 0, 1]
    assert out["hit"].tolist() == [True, False, True, True]
    assert out["element"].tolist() == [5, -1, -1, -1] and out["cls"].tolist()[:3] == [6, 255, 0]
    assert out["cls"][3] == R.NO_PRIM_CLASS                                     # a hit whose id has no prim
    assert np.isnan(out["ranges"][1]) and out["ranges"][0] == 2.0 and out["cos_incidence"][0] == 1.0
    assert out["time_offset_s"].tolist() == [7e-9, 6e-9, 5e-9, 8e-9]
    assert R.no_prim_share(sweep) == pytest.approx(1 / 3)


def test_probe_record_pinned():
    """Pre-flight M23: the run pins the probe record and its sha256, and the record holds both decisions."""
    assert R.PROBE_RECORD == "probe_run_15.json"           # run 14 until the final review of M4 (clockwise LiDARs)
    path = os.path.join(m4_paths.m4_folder("checks"), R.PROBE_RECORD)
    if not os.path.isfile(path):
        pytest.skip("the probe record is missing")
    assert P.sha256(P.read_bytes(path)) == R.PROBE_SHA256
    found = R.probe_decisions()
    assert found["decisions"] == {"motion": "frame_pose", "ids": "gmo"}
    assert found["path"] == path and found["sha256"] == R.PROBE_SHA256
    assert found["step_hz"] == 50.0 and found["kit_args"] == R.run_loop_args(50)


def test_run_loop_args():
    assert R.run_loop_args(60) == ["--/app/runLoops/main/rateLimitEnabled=true",
                                   "--/app/runLoops/main/rateLimitFrequency=60",
                                   "--/app/player/useFixedTimeStepping=true"]


def test_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path))
    folder = R.run_folder("full", "robot_device", "flat", "moving")
    R.check_new(folder)                                                        # a new folder passes
    os.makedirs(folder)
    with pytest.raises(SystemExit, match="rename"):
        R.check_new(folder)
    files = {"labels.npz": b"a", "labels.json": b"{}", "flat.json": b"{}"}
    target = os.path.join(folder, "camera", "0")
    RF.write_frame(target, files)
    with pytest.raises(FileExistsError):
        RF.write_frame(target, files)


def test_carryover_refuses_the_device_profile():
    with pytest.raises(SystemExit, match="device"):
        R.check_variant(tour(kind="device")["meta"], "carryover")
    R.check_variant(tour(kind="browser")["meta"], "carryover")
    R.check_variant(tour(kind="device")["meta"], "full")


def test_tour_words():
    assert R.tour_words({"vehicle": "robot", "kind": "device"}) == "the robot's device tour"
    assert R.tour_words({"vehicle": "drone", "kind": "browser"}) == "the drone's browser tour"


def test_replay_imports():
    assert loaded_on_import("replay", ["isaacsim", "omni", "carb", "pxr", "lidar_model", "probe_lidar",
                                       "trajectory", "depth_cam", "scene_usd"]) == []
    assert set(R.CODE_FILES) == import_closure("replay.py")


# ----------------------------------------------------------------------------------------------- the M3 draw stages

@needs_stage(STAGE.format(variant="full", flavour="flat"))
@needs_stage(STAGE.format(variant="carryover", flavour="flat"))
def test_check_stages_fresh():
    frames, _ = RF.load_frames(CHECK["dataset"])
    every = dict(RF.group_by_draw(frames["frames"]))[CHECK["draw"]]
    bases = {}
    for variant in P.VARIANTS:
        for flavour in ("flat", "inset"):
            stage = RF.load_stage(CHECK["dataset"], CHECK["draw"], flavour, every, bases, variant)
            assert stage["path"] == STAGE.format(variant=variant, flavour=flavour)


@needs_stage(STAGE.format(variant="full", flavour="flat"))
@needs_stage(STAGE.format(variant="carryover", flavour="flat"))
def test_flat_stage_has_labels():
    from pxr import Usd
    import scene_usd
    for variant in P.VARIANTS:
        inset = Usd.Stage.Open(P.check_allowed(STAGE.format(variant=variant, flavour="inset")))
        flat = Usd.Stage.Open(P.check_allowed(STAGE.format(variant=variant, flavour="flat")))
        labelled = {str(p.GetPath()): scene_usd.class_label(p) for p in inset.Traverse() if scene_usd.class_label(p)}
        assert len(labelled) > 1000
        for path, names in labelled.items():
            prim = flat.GetPrimAtPath(path)
            assert prim.IsValid(), path
            assert scene_usd.class_label(prim) == names, path


# ------------------------------------------------------------------------- the review's findings (wf_9c703efc-9d4)

class Recording(StandIn):
    """A stand-in that also keeps the poses handed to each frame and the D455 record handed to each pose."""

    def __init__(self, plan, frozen_depth=False):
        super().__init__(plan, frozen_depth)
        self.frame_poses, self.d455_records = [], []

    def frame(self, f, poses):
        self.frame_poses.append((f, None if poses is None else {k: np.array(v) for k, v in poses.items()}))
        super().frame(f, poses)

    def pose(self, record, d455):
        self.d455_records.append((record["key"], d455))
        super().pose(record, d455)


def moving_poses(plan):
    return R.frame_poses(plan, None, pose_at=lambda t: {"p": np.array([t, 0.5 * t, 0.0]),
                                                        "q": np.array([math.cos(t), 0.0, 0.0, math.sin(t)])})


def test_frame_gets_its_pose():
    """Each planned frame is posed with frame_poses' row of that frame, a drain frame keeps the poses, and frames.npz's
    rows are the poses that were set (review tests-1 and tests-9)."""
    plan = R.plan_run(tour(cam_times=(0.0, 0.1, 0.7, 0.75)), "flat", "moving")
    poses = moving_poses(plan)
    ops = Recording(plan)
    out = R.drive(plan, ops, poses, on_sample=lambda s, r: None, on_sweep=lambda *a: None)
    planned = [(f, p) for f, p in ops.frame_poses if f < plan["frames"]]
    assert [f for f, _ in planned] == list(range(plan["frames"]))
    for f, given in planned:
        for name in poses:
            np.testing.assert_array_equal(given[name], poses[name]["pose"][f])
            np.testing.assert_array_equal(out["frames"][f"{name}_pose"][f], poses[name]["pose"][f])
            assert out["frames"][f"{name}_t_pose"][f] == poses[name]["t_pose"][f]
    drains = [(f, p) for f, p in ops.frame_poses if f >= plan["frames"]]
    assert drains and all(p is None for _, p in drains)
    for k in range(plan["frames"], plan["frames"] + len(drains)):
        for name in poses:
            np.testing.assert_array_equal(out["frames"][f"{name}_pose"][k], poses[name]["pose"][-1])
    n = len(out["frames"]["t_start"])
    assert out["frames"]["t_end"].tolist() == [(f + 1) / 50 for f in range(n)]
    assert out["frames"]["t_start"].tolist() == [f / 50 for f in range(n)]


def test_d455_posed_with_its_own_sample():
    """The D455 is posed with its own sample's record, not the vehicle camera's (review tests-2)."""
    plan = R.plan_run(tour(window=0.2, duration=0.3), "flat", "static")
    ops = Recording(plan)
    R.drive(plan, ops, {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)
    want = {d["key"]: R.sample_record(d) for d in plan["d455"]}
    assert [k for k, _ in ops.d455_records] == [s["key"] for s in plan["samples"]]
    for key, given in ops.d455_records:
        assert given == want[key] and given["pose"] != next(s["pose"] for s in plan["samples"] if s["key"] == key)


def test_d455_repeat_rule_compares_ids():
    """The D455's two captures are compared in ids and maps too (pre-flight M28, review tests-2)."""
    plan = R.plan_run(tour(window=0.2, duration=0.3), "flat", "static")

    class D455Ids(StandIn):
        def checked(self, key):
            cap, readings = super().checked(key)
            if sum(1 for c in self.calls if c[0] == "checked") % 2 == 0:
                d = cap["d455"]
                cap["d455"] = dict(d, inst=(d["inst"][0] + 1, d["inst"][1]))
            return cap, readings

    with pytest.raises(R.isaac_app.Refusal, match="D455.*instance ids"):
        R.drive(plan, D455Ids(plan), {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)


def test_return_arrays_geometry():
    """Points, the misses' NaN points and |cos incidence| come out in beam order (review tests-3)."""
    m = manifests()
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, -8.0, 9.0], [0.0, 0.0, 0.0]], np.float32)
    normals = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], np.float64)
    sweep = {"x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2], "hit": np.array([True, True, True, False]),
             "channel": np.array([1, 0, 1, 0]), "column": np.array([1, 0, 0, 1]),
             "time_offset_ns": np.array([1, 2, 3, 4]), "normal": normals,
             "prim": np.array(["/World/Ground", "/World/Ground", "/World/Ground", ""])}
    out = R.return_arrays(sweep, m)
    order = [1, 3, 2, 0]                                   # (0, 0), (0, 1), (1, 0), (1, 1)
    want = pts[order].copy()
    want[1] = np.nan                                       # the miss
    np.testing.assert_array_equal(out["points"], want)
    for k, i in enumerate(order):
        if k == 1:
            assert math.isnan(out["cos_incidence"][k])
            continue
        p = pts[i].astype(np.float64)
        assert out["cos_incidence"][k] == pytest.approx(abs(float(normals[i] @ p)) / float(np.linalg.norm(p)))
        assert out["ranges"][k] == pytest.approx(float(np.linalg.norm(p)))


def beam_sweep(table, hits=True, drop=(), no_prim=0, unknown=False):
    """A sweep with one return per beam of table along its direction at 5 m, the first no_prim hits without a prim,
    the beams in drop left out."""
    el = np.radians(np.asarray(table["elevations_deg"], np.float64))
    az = np.radians(np.asarray(table["azimuths_deg"], np.float64))
    ch, col = np.meshgrid(np.arange(len(el)), np.arange(len(az)), indexing="ij")
    ch, col = ch.ravel(), col.ravel()
    keep = np.array([k not in drop for k in range(len(ch))])
    ch, col = ch[keep], col[keep]
    d = np.column_stack([np.cos(el[ch]) * np.cos(az[col]), np.cos(el[ch]) * np.sin(az[col]), np.sin(el[ch])]) * 5.0
    prim = np.array(["/World/Ground"] * len(ch), dtype=object)
    prim[:no_prim] = ""
    if unknown:
        prim[-1] = "/World/Elsewhere"
    return {"x": d[:, 0].astype(np.float32), "y": d[:, 1].astype(np.float32), "z": d[:, 2].astype(np.float32),
            "hit": np.full(len(ch), hits), "channel": ch, "column": col, "time_offset_ns": np.arange(len(ch)),
            "normal": -d / 5.0, "prim": prim.astype(str), "timestamp_ns": 0}


def test_check_sweep():
    """A stored sweep maps one to one onto its beams and at most NO_PRIM_SHARE of its hits lack a prim, else a
    Refusal naming the LiDAR in words (review tests-8)."""
    assert R.NO_PRIM_SHARE == 0.001
    table = {"elevations_deg": [0.0], "azimuths_deg": [-180.0 + 0.18 * k for k in range(2000)]}
    m = manifests()
    arrays, stats = R.check_sweep("vlp16", 3, beam_sweep(table, no_prim=2), table, m)
    assert stats["no_prim_share"] == pytest.approx(0.001) and stats["index"] == 3 and stats["hits"] == 2000
    assert int(np.sum(arrays["cls"] == R.NO_PRIM_CLASS)) == 2
    with pytest.raises(R.isaac_app.Refusal, match="hits have no prim") as caught:
        R.check_sweep("vlp16", 3, beam_sweep(table, no_prim=3), table, m)
    assert caught.value.key == "the VLP-16's sweep 3"
    with pytest.raises(R.isaac_app.Refusal, match="does not map one to one"):
        R.check_sweep("vlp16", 3, beam_sweep(table, drop=(7,)), table, m)
    with pytest.raises(R.isaac_app.Refusal, match="no prim of the draw"):
        R.check_sweep("vlp16", 3, beam_sweep(table, unknown=True), table, m)


def test_sweep_words():
    assert R.sweep_words({"lms111": 225, "vlp16": 90}) == "225 sweeps of the LMS111 and 90 sweeps of the VLP-16"
    assert R.sweep_words({"ugv_2d": 450, "ugv_3d": 300}) == ("450 sweeps of the browser's 2D LiDAR and 300 sweeps of "
                                                             "the browser's 3D LiDAR")
    assert R.sweep_words({"drone_3d": 128}) == "128 sweeps of the browser's drone LiDAR"
    assert R.sweep_words({}) == ""


def test_stop_words_name_no_codes():
    """A refused run's LOG.md line names the tour, the cause and the counts in words, without the Refusal's codes,
    prim paths or numbers dicts (review records-1)."""
    prep = {"meta": {"vehicle": "robot", "kind": "device", "dataset": "gercekci-v2"},
            "plan": {"pass": "flat", "mode": "moving", "limit": None}, "args": {"variant": "full"}}
    written = {"samples": 3, "d455": 3, "sweeps": {"lms111": 24, "vlp16": 9}}
    cases = [
        (R.isaac_app.Refusal("the sweep does not map one to one onto its beams: {'returns': 541}",
                             "the LMS111's sweep 24"), "did not map one to one onto its beams"),
        (R.isaac_app.Refusal("'/World/Building/Storey_3/E0447' is no prim of the draw's path values",
                             "the LMS111's sweep 24"), "outside the draw's labelled prims"),
        (R.isaac_app.Refusal("planned sweeps did not arrive before the captures at 1.0 s (the LiDAR lms111: sweeps "
                             "24)", "lidar"), "did not arrive before"),
        (R.isaac_app.Refusal(R.render_frames.STALE, "3"), "equalled the previous"),
        (R.isaac_app.Refusal("the two captures differ in instance ids (4 of 24 values)", "3"), "two captures"),
        (RuntimeError("boom"), "an error"),
    ]
    for error, phrase in cases:
        line = R.stop_words(prep, error, written, 53.48)
        assert line.startswith("The tour run of the robot's device tour on the check draw of gercekci-v2")
        assert phrase in line and "53.48 s" in line
        assert "3 camera frames, 3 D455 frames, 24 sweeps of the LMS111 and 9 sweeps of the VLP-16" in line
        for code in ("lms111", "vlp16", "{", "/World", "E0447", "Storey", "sweeps 24"):
            assert code not in line, (code, line)


def test_flat_files_use_the_pass_names():
    """The flat frame's files are PASS_FILES['flat'], with sem and inst uint32 and depth float32 (pre-flight M27,
    review tests-10); the tie pass's frame has the same files with tie.json last."""
    ids = np.arange(24, dtype=np.uint32).reshape(4, 6)
    kept = {"sem": (ids, {"0": {"class": "ground"}}), "inst": (ids + 1, {"1": "/World/Ground"}),
            "depth": np.full((4, 6), 2.5, np.float32)}
    tie = R._label_files({"kept": kept}, {"key": "0"}, "tie")
    assert tuple(tie) == R.PASS_FILES["tie"] and tuple(tie)[-1] == "tie.json"
    with pytest.raises(ValueError, match="colour"):
        R._label_files({"kept": kept}, {"key": "0"}, "colour")
    files = R._label_files({"kept": kept}, {"key": "0"}, "flat")
    assert tuple(files) == R.PASS_FILES["flat"]
    assert all(tie[name] == files[name] for name in ("labels.npz", "labels.json"))
    arr = P.decode_npz(files["labels.npz"], "labels.npz")
    assert (arr["sem"].dtype, arr["inst"].dtype, arr["depth"].dtype) == (np.uint32, np.uint32, np.float32)
    np.testing.assert_array_equal(arr["inst"], ids + 1)
    assert P.decode_json(files["labels.json"], "labels.json") == {"semantic": {"0": {"class": "ground"}},
                                                                  "instance": {"1": "/World/Ground"}}


class QueuedTimeline:
    """A stand-in timeline whose setters wait for the next update, as omni.timeline's do."""

    def __init__(self, rate):
        self.rate, self.queued, self.time, self.playing = 24.0, rate, 0.0, False

    def get_time_codes_per_second(self):
        return self.rate

    def get_current_time(self):
        return self.time

    def is_playing(self):
        return self.playing

    def play(self):
        self.playing = True

    def pause(self):
        self.playing = False


class StepApp:
    def __init__(self, timeline, step):
        self.timeline, self.step = timeline, step

    def update(self):
        self.timeline.rate = self.timeline.queued
        if self.timeline.playing:
            self.timeline.time += self.step


def test_timeline_rate_read_after_the_first_frame():
    """run.json's time codes per second are read after the first frame, when the timeline has applied its setters
    (review engine-1)."""
    plan = R.plan_run(tour(), "flat", "moving")
    timeline = QueuedTimeline(50.0)
    engine = R.Engine(StepApp(timeline, 1 / 50), {"plan": plan})
    engine.timeline = timeline
    engine.frame(0, None)
    assert engine.settings["time_codes_per_second"] == 50.0
    engine.frame(1, None)
    assert engine.frame_times == [1 / 50, 2 / 50]
    with pytest.raises(R.isaac_app.Refusal, match="not 0.06"):
        engine.timeline.time += 0.01
        engine.frame(2, None)


def test_public_docstrings():
    """Every public function and method of replay states its contract in a docstring (review records-9)."""
    import ast
    with open(os.path.join(os.path.dirname(R.__file__), "replay.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    nodes = list(tree.body) + [m for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body]
    missing = [node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.ClassDef))
               and not node.name.startswith("_") and ast.get_docstring(node) is None]
    assert missing == []


class Frozen(StandIn):
    """A stand-in whose camera depth, D455 depth or HDR can each stay the same from sample to sample."""

    def __init__(self, plan, cam=False, d455=False, hdr=False):
        super().__init__(plan)
        self.freeze = {"cam": cam, "d455": d455, "hdr": hdr}

    def _capture(self):
        cap = super()._capture()
        x = 0.0 if self.freeze["cam"] else self.pose_x
        cap["depth"] = np.full((4, 6), 1.0 + x, np.float32)
        if "d455" in cap:
            cap["d455"] = dict(cap["d455"], depth=np.full((4, 6), 1.5 + (0.0 if self.freeze["d455"] else self.pose_x),
                                                          np.float32))
        if "hdr" in cap:
            cap["hdr"] = np.full((4, 6, 4), 0.25 + (0.0 if self.freeze["hdr"] else self.pose_x), np.float16)
        return cap


def test_each_stale_rule_alone():
    """Each stale rule refuses on its own product with its own message (review tests-4 and logic-8)."""
    def drive(plan, ops):
        R.drive(plan, ops, {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)

    flat = R.plan_run(tour(window=0.2, duration=0.3, d455=False), "flat", "static")
    with pytest.raises(R.isaac_app.Refusal) as caught:
        drive(flat, Frozen(flat, cam=True))
    assert caught.value.reason == R.render_frames.STALE
    with_d455 = R.plan_run(tour(window=0.2, duration=0.3), "flat", "static")
    with pytest.raises(R.isaac_app.Refusal) as caught:
        drive(with_d455, Frozen(with_d455, d455=True))
    assert caught.value.reason == R.D455_STALE
    colour = R.plan_run(tour(window=0.2, duration=0.3), "colour", "static")
    with pytest.raises(R.isaac_app.Refusal) as caught:
        drive(colour, Frozen(colour, hdr=True))
    assert caught.value.reason == R.render_frames.STALE_RGB
    for plan in (flat, with_d455, colour):                      # nothing frozen: no refusal
        drive(plan, Frozen(plan))


def test_resent_sweep_is_refused_and_extra_sweeps_are_counted():
    """A sweep handed on twice is refused, a sweep beyond the plan is counted and not handed on (review tests-13,
    logic-8)."""
    plan = R.plan_run(tour(), "flat", "moving")

    class ReSending(StandIn):
        def __init__(self, plan):
            super().__init__(plan)
            self.last = None

        def received(self):
            out = super().received()
            if out:
                self.last = out[-1]
            if self.last is not None and self.calls and self.calls[-1][0] == "checked":
                out.append(self.last)
            return out

    with pytest.raises(R.isaac_app.Refusal, match="arrived twice"):
        R.drive(plan, ReSending(plan), {}, on_sample=lambda s, r: None, on_sweep=lambda *a: None)

    class Extra(StandIn):
        def received(self):
            out = super().received()
            if any(c[0] == "hold" for c in self.calls) and not getattr(self, "sent", False):
                self.sent = True
                n = len(self.plan["sweeps"]["slow"])
                out.append(("slow", {"timestamp_ns": int(round(n * 1e8)), "i": n, "broken": False}))
            return out

    handed = []
    out = R.drive(plan, Extra(plan), {}, on_sample=lambda s, r: None, on_sweep=lambda n, i, s: handed.append((n, i)))
    assert out["extra"] == {"fast": 0, "slow": 1}
    assert ("slow", len(plan["sweeps"]["slow"])) not in handed


def test_hold_poses_after_a_lidars_last_sweep():
    """In mode hold a LiDAR whose sweeps end before the plan's last frame keeps its last stored row, and the drain
    frames record the held pose and its time (review logic-8)."""
    content = tour(cam_times=(0.0, 0.1, 0.7, 0.75))           # no sample at the window's end: the run drains
    a = content["arrays"]
    keep = 3                                                  # the slow LiDAR keeps 3 of its 6 sweeps
    a["lidar_slow_span"] = a["lidar_slow_span"][:keep]
    a["lidar_slow_offsets"] = a["lidar_slow_offsets"][:keep + 1]
    a["lidar_slow_poses"] = a["lidar_slow_poses"][:a["lidar_slow_offsets"][-1]]
    a["lidar_slow_poses"][-1, 1] = 99.0                       # the last stored row, marked
    content["meta"]["lidars"]["slow"]["sweeps"] = keep
    plan = R.plan_run(content, "flat", "hold")
    assert plan["frames"] == 30 and plan["sweeps"]["slow"][-1]["last_frame"] == 15
    poses = R.frame_poses(plan, content)
    for f in range(15, 30):
        assert poses["slow"]["t_pose"][f] == plan["sweeps"]["slow"][-1]["t1"]
        np.testing.assert_array_equal(poses["slow"]["pose"][f], a["lidar_slow_poses"][-1, 1:8])
    ops = Recording(plan)
    out = R.drive(plan, ops, poses, on_sample=lambda s, r: None, on_sweep=lambda *a: None)
    drains = np.nonzero(out["frames"]["drain"])[0]
    assert len(drains) == out["drain_frames"] == 1
    for k in drains:                                          # drain rows hold the last pose and its time
        for name in poses:
            assert out["frames"][f"{name}_t_pose"][k] == poses[name]["t_pose"][-1]
            np.testing.assert_array_equal(out["frames"][f"{name}_pose"][k], poses[name]["pose"][-1])


def test_settle_labels_readings_and_between():
    """take_sample records the settle labels (kept, previous), the kept capture's readings, refuses with the sample's
    key and collects after each capture (review tests-18, logic-8)."""
    plan = R.plan_run(tour(window=0.2, duration=0.3), "flat", "static")
    results = []

    class Lagging(StandIn):
        """The settle capture shows the previous sample's view; the readings count the checked captures."""

        def __init__(self, plan):
            super().__init__(plan)
            self.shown, self.count = None, 0

        def settle(self):
            self.calls.append(("settle", None, self.frames_done))
            cap = self._capture() if self.shown is None else self.shown
            return cap

        def checked(self, key):
            self.count += 1
            cap, _ = super().checked(key)
            self.shown = cap
            return cap, {"before_capture": {"n": self.count}}

    R.drive(plan, Lagging(plan), {}, on_sample=lambda s, r: results.append(r), on_sweep=lambda *a: None)
    assert [r["settle"]["labels"] for r in results] == ["kept"] + ["previous"] * (len(results) - 1)
    assert [r["readings"]["before_capture"]["n"] for r in results] == [2 * k for k in range(1, len(results) + 1)]
    calls = []
    sample = plan["samples"][1]
    R.take_sample(StandIn(plan), sample, plan["d455"][1], "flat", None, between=lambda: calls.append(1))
    assert len(calls) == R.render_frames.SETTLE_CAPTURES + 2

    class Differing(StandIn):
        def checked(self, key):
            cap, readings = super().checked(key)
            cap["depth"] = cap["depth"] + sum(1 for c in self.calls if c[0] == "checked")
            return cap, readings

    with pytest.raises(R.isaac_app.Refusal) as caught:
        R.take_sample(Differing(plan), sample, plan["d455"][1], "flat", None)
    assert caught.value.key == sample["key"]


def test_sweep_index_tolerance():
    """A sweep's timestamp is taken to the nearest start within 1 us, at 15 Hz too (review tests-11)."""
    plan = R.plan_run(tour(kind="browser", d455=False, rates=(("a", 15.0), ("b", 10.0))), "flat", "hold")
    start = 4e9 / 15                                          # the start of sweep 4: 266666666.67 ns
    for stamp in (math.floor(start), math.ceil(start), round(start) + 999, round(start) - 999):
        assert R.sweep_index(plan, "a", stamp) == 4
    for stamp in (round(start) + 1001, round(start) - 1001, -66_666_667):
        with pytest.raises(R.isaac_app.Refusal, match="not at a sweep's start"):
            R.sweep_index(plan, "a", stamp)


def test_sweep_index_follows_whole_nanosecond_stamps():
    """RTX stamps a 15 Hz sweep i at i x 66666666 ns, 0.67 ns per sweep before i / rate; the tolerance grows to that
    drift once it passes 1 us, so a long tour's sweeps keep their indices (the known issue of Task 18, fixed before
    the data generation), and a stamp beyond it is still refused."""
    plan = R.plan_run(tour(kind="browser", d455=False, rates=(("a", 15.0), ("b", 10.0))), "flat", "hold")
    for i in (449, 1499, 1500, 1501, 3000, 54000):
        assert R.sweep_index(plan, "a", i * 66_666_666) == i
        assert R.sweep_index(plan, "b", i * 100_000_000) == i
    for stamp in (round(3000e9 / 15) + 2500, round(3000e9 / 15) - 2500, 54000 * 66_666_666 - 37_000):
        with pytest.raises(R.isaac_app.Refusal, match="not at a sweep's start"):
            R.sweep_index(plan, "a", stamp)


def test_frame_poses_of_the_drone_tour():
    """The drone's tilted body: frame poses at the frame middles equal the stored sweep rows (review tests-16)."""
    stem = "drone_device"
    if not os.path.isfile(os.path.join(m4_paths.m4_folder("trajectories"), stem + ".json")):
        pytest.skip("the check tour is missing")
    import traj_read
    content = traj_read.read(stem)
    plan = R.plan_run(content, "flat", "repeat", limit=2)
    poses = R.frame_poses(plan, content)
    sweeps = traj_read.sweep_poses(content, "os0_32")
    tilted = 0
    for f in range(plan["frames"]):
        t = (f + 0.5) / plan["step_hz"]
        rows = sweeps[f // 5]["poses"]
        row = rows[np.argmin(np.abs(rows[:, 0] - t))]
        assert row[0] == pytest.approx(t, abs=1e-12)
        np.testing.assert_allclose(poses["os0_32"]["pose"][f], row[1:8], rtol=0, atol=1e-12)
        tilted += abs(row[5]) > 1e-4 or abs(row[6]) > 1e-4
    assert tilted                                             # pitch or roll present in the rows compared


class Timeline(QueuedTimeline):
    def __init__(self, moves=False):
        super().__init__(50.0)
        self.moves = moves


class HeldApp(StepApp):
    def update(self):
        super().update()
        if self.timeline.moves and not self.timeline.playing:
            self.timeline.time += 0.005


def test_engine_checks_without_isaac():
    """Engine._set_pose edits the session layer and refuses a world transform off its pose; Engine.hold keeps the
    time and refuses when it moves (review tests-12)."""
    from pxr import Usd, UsdGeom, Gf
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    xf = UsdGeom.Xform.Define(stage, "/World/Lidar")
    translate = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    orient = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    plan = R.plan_run(tour(), "flat", "moving")
    engine = R.Engine(None, {"plan": plan})
    engine.opened = {"stage": stage}
    engine.lidars = {"x": {"prim": xf.GetPrim(), "translate": translate, "orient": orient}}
    c, s = math.cos(0.3), math.sin(0.3)
    engine._set_pose("x", [1.0, 2.0, 3.0, c, 0.0, 0.0, s])
    session = stage.GetSessionLayer().GetPropertyAtPath("/World/Lidar.xformOp:translate")
    root = stage.GetRootLayer().GetPropertyAtPath("/World/Lidar.xformOp:translate")
    assert session is not None and session.default == Gf.Vec3d(1.0, 2.0, 3.0)
    assert root is None or root.default is None
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(2.0, 2.0, 2.0))
    with pytest.raises(R.isaac_app.Refusal, match="world transform differs"):
        engine._set_pose("x", [1.0, 2.0, 3.0, c, 0.0, 0.0, s])
    timeline = Timeline()
    engine = R.Engine(HeldApp(timeline, 1 / 50), {"plan": plan})
    engine.timeline = timeline
    engine.frame(0, None)
    engine.hold()
    assert timeline.time == 1 / 50 and not timeline.playing
    timeline.moves = True
    with pytest.raises(R.isaac_app.Refusal, match="moved"):
        engine.hold()


def test_prepare_choices(tmp_path, monkeypatch):
    """prepare refuses a carry-over device run and an existing folder before any stage is read, takes the flat stage
    for the flat pass and the inset stage for the colour pass, and gives the run-loop arguments only to runs with
    sweeps (review tests-7)."""
    for stem in ("robot_device", "robot_browser"):
        if not os.path.isfile(os.path.join(m4_paths.m4_folder("trajectories"), stem + ".json")):
            pytest.skip("the check tours are missing")
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path))
    seen = []

    def load_stage(dataset, draw, flavour, records, bases, variant):
        seen.append((flavour, variant))
        return {"draw": draw, "path": "stage.usdc", "usd_sha256": "0", "manifest_sha256": "0", "scene_id": "s",
                "calibration": {}, "sun": {}, "expect": {}}

    monkeypatch.setattr(R.render_frames, "load_stage", load_stage)
    monkeypatch.setattr(R.render_frames, "isaac_release", lambda: {"version": "6.2.0.0", "build": "test"})

    def prep(*argv):
        return R.prepare(R.parse_args(["--tour", *argv]))

    with pytest.raises(SystemExit, match="device profile"):
        prep("robot_device", "--variant", "carryover", "--pass", "flat", "--mode", "moving")
    assert seen == []
    flat = prep("robot_device", "--variant", "full", "--pass", "flat", "--mode", "repeat", "--limit", "2")
    assert seen[-1] == ("flat", "full")
    assert flat["config"]["extra_args"][-3:] == R.run_loop_args(50)
    colour = prep("robot_device", "--variant", "full", "--pass", "colour", "--mode", "repeat", "--limit", "2")
    assert seen[-1] == ("inset", "full")
    assert not any("rateLimit" in a for a in colour["config"]["extra_args"])
    tie = prep("robot_device", "--variant", "full", "--pass", "tie", "--mode", "repeat", "--limit", "2")
    assert seen[-1] == ("inset", "full") and tie["rgb"] is None          # the inset stage, the label product alone
    assert tie["config"]["extra_args"][-3:] == R.run_loop_args(50)
    static = prep("robot_device", "--variant", "full", "--pass", "flat", "--mode", "static", "--limit", "2")
    assert not any("rateLimit" in a for a in static["config"]["extra_args"])
    hold = prep("robot_browser", "--variant", "carryover", "--pass", "flat", "--mode", "hold", "--limit", "2")
    assert hold["config"]["extra_args"][-3:] == R.run_loop_args(60)
    os.makedirs(R.run_folder("full", "robot_device", "flat", "moving"))
    count = len(seen)
    with pytest.raises(SystemExit, match="rename"):
        prep("robot_device", "--variant", "full", "--pass", "flat", "--mode", "moving")
    assert len(seen) == count
