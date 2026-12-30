"""CMP 728: checks the ROS 2 recordings written by ros2_export.py against the tour file, the trajectories, the crop
manifest, the predictions and the camera models, from the messages only.

Per recording: the MCAP file named in metadata.yaml exists and the latched topics are offered as transient local;
every message deserializes; log times equal header stamps and never go back within a topic; /tf, /odom and /cmd_vel
hold one message per trajectory row at the row's stamp, with its position and heading, and integrating /cmd_vel of row
i over one step gives the pose of row i + 1; the captured columns, their frames, floor, tour, capture stamps (the row
that holds the reached pose, heading included) and the not-reached columns match the tour file; each capture has a
frame (its sha256 equal to the file at the manifest's frame path and to export.json), camera info (the floor's camera
model), a crop (its sha256 equal to the manifest's), probabilities and a result, all on view_<column>_optical; the
bytes are hashed, never decoded; /tf_static grows by the two view frames of each capture and never changes an earlier
transform; the goals match the tour file; the answers match the predictions file; marker ids are unique and stable,
the answer markers grow by one per capture, and the repeats fall on the 5 s grid; message counts follow from the
trajectory and the tour file. A recording that cannot be read is reported as a failure. Prints counts and pass or fail
lines only, nothing about image content.
Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/ros2_verify.py work/out/cmp728/ros2/v<N>
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter

import numpy as np
import yaml
from rosbags.rosbag2 import Reader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import croprule  # noqa: E402
import ros2_export as X  # noqa: E402
import site_geom  # noqa: E402

STAMPED = {"/odom", "/robot/path", "/robot/goal", "/camera/image/compressed", "/camera/camera_info",
           "/inspection/crop/compressed"}
CAPTURE_TOPICS = ("/camera/image/compressed", "/camera/camera_info", "/inspection/crop/compressed",
                  "/inspection/probabilities", "/inspection/result")
LATCHED = ("/tf_static", "/bim/markers", "/inspection/markers")


def ns(st):
    return int(st.sec) * 10 ** 9 + int(st.nanosec)


def yaw_of(q):
    return 2.0 * math.atan2(q.z, q.w)


def tns(t):
    return X.T0_NS + int(round(float(t) * 1e9))


def tf_key(tr):
    q, p = tr.transform.rotation, tr.transform.translation
    return (tr.header.frame_id, tr.child_frame_id, ns(tr.header.stamp), round(p.x, 12), round(p.y, 12),
            round(p.z, 12), round(q.x, 12), round(q.y, 12), round(q.z, 12), round(q.w, 12))


def unicycle(xx, yy, pp, v, w, dt):
    if abs(w) < 1e-9:
        return xx + v * math.cos(pp) * dt, yy + v * math.sin(pp) * dt, pp
    return (xx + v / w * (math.sin(pp + w * dt) - math.sin(pp)), yy - v / w * (math.cos(pp + w * dt) - math.cos(pp)),
            pp + w * dt)


def path_publish_count(t):
    """The exporter's rule: publish when the time reaches the next 5 s mark, and at the last row."""
    n_pub, nxt = 0, 0.0
    for i in range(len(t)):
        if float(t[i]) >= nxt or i == len(t) - 1:
            n_pub += 1
            nxt += X.REPEAT_S
    return n_pub


def check_recording(folder, name, rec, tours, preds, manifest):
    fails = []

    def check(label, ok):
        if not ok:
            fails.append(label)

    floor = {"kat1": "Kat_1", "kat2": "Kat_2"}[name.split("_")[0]]
    code = site_geom.FLOORS[floor]["code"]
    k = int(name.split("tour")[1])
    info = rec["recordings"][name]
    tour = tours["floors"][floor]["tours"][f"tour{k}"]
    traj = np.load(X.abs_path(tour["trajectory"]["path"]))
    t, x, y, psi, v, w = (traj[n_] for n_ in ("t", "x", "y", "psi", "v", "omega"))
    n = len(t)
    check("trajectory is not empty", n > 1)
    cam = croprule.load_camera(code)
    cols = {c["key"]: c for c in tour["columns"].values()}
    want_capt = {kk for kk, c in cols.items() if c["status"] == "captured"}
    want_missing = {kk for kk, c in cols.items() if c["status"] != "captured"}
    capt_ns = sorted(tns(t[int(cols[kk]["traj_slice"][1])]) for kk in want_capt)
    repeats = [X.T0_NS + int(round(s * 1e9)) for s in np.arange(0.0, float(t[-1]) + 1e-9, X.REPEAT_S)]

    meta = yaml.safe_load(open(os.path.join(folder, name, "metadata.yaml"), encoding="utf-8"))
    info_meta = meta["rosbag2_bagfile_information"]
    check("storage is mcap", info_meta["storage_identifier"] == "mcap")
    check("the mcap file named in metadata.yaml exists", info_meta["relative_file_paths"] == [f"{name}.mcap"] and
          os.path.exists(os.path.join(folder, name, f"{name}.mcap")))
    qos = {tm["topic_metadata"]["name"]: tm["topic_metadata"]["offered_qos_profiles"]
           for tm in info_meta["topics_with_message_count"]}
    check("latched topics are transient local", all(
        qos.get(tp) and all(q.get("durability") == "transient_local" for q in qos[tp]) for tp in LATCHED))

    counts, last = Counter(), {}
    base_rows, odom_rows, cmd_rows, goals = [], [], [], []
    statics_msgs = []
    capt = {}
    ins_msgs, bim_times = [], []
    bim_last, path_last = None, None
    with Reader(os.path.join(folder, name)) as r:
        for c, t_ns, raw in r.messages():
            m = X.TS.deserialize_cdr(raw, c.msgtype)
            counts[c.topic] += 1
            check(f"time goes back on {c.topic}", t_ns >= last.get(c.topic, 0))
            last[c.topic] = t_ns
            if c.topic in STAMPED:
                check(f"stamp != log time on {c.topic}", ns(m.header.stamp) == t_ns)
            if c.topic == "/tf":
                for tr in m.transforms:
                    check("tf stamp", ns(tr.header.stamp) == t_ns)
                    check("tf parent/child", (tr.header.frame_id, tr.child_frame_id) == ("map", "base_link"))
                    base_rows.append((t_ns, tr.transform.translation.x, tr.transform.translation.y,
                                      yaw_of(tr.transform.rotation)))
            elif c.topic == "/tf_static":
                statics_msgs.append((t_ns, m.transforms))
            elif c.topic == "/odom":
                check("odom frames", (m.header.frame_id, m.child_frame_id) == ("map", "base_link"))
                odom_rows.append((t_ns, m.pose.pose.position.x, m.pose.pose.position.y,
                                  yaw_of(m.pose.pose.orientation), m.twist.twist.linear.x, m.twist.twist.angular.z))
            elif c.topic == "/cmd_vel":
                cmd_rows.append((t_ns, m.linear.x, m.angular.z))
            elif c.topic == "/robot/goal":
                goals.append((t_ns, m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation)))
            elif c.topic in CAPTURE_TOPICS:
                capt.setdefault(t_ns, {})[c.topic] = m
            elif c.topic == "/inspection/markers":
                ins_msgs.append((t_ns, m))
            elif c.topic == "/bim/markers":
                bim_last = m
                bim_times.append(t_ns)
                check("bim marker (ns, id) unique", len({(mk.ns, mk.id) for mk in m.markers}) == len(m.markers))
            elif c.topic == "/robot/path":
                path_last = m

    # message counts that follow from the trajectory and the tour file (and agree with export.json)
    expected = {"/tf": n, "/odom": n, "/cmd_vel": n, "/robot/goal": len(want_capt), "/tf_static": 1 + len(want_capt),
                "/bim/markers": len(repeats), "/inspection/markers": len(set(repeats) | set(capt_ns)),
                "/robot/path": path_publish_count(t)}
    expected.update({tp: len(want_capt) for tp in CAPTURE_TOPICS})
    check("counts follow from the trajectory and the tour file", dict(counts) == expected)
    check("counts match export.json", dict(counts) == info.get("messages"))

    # the drive
    if len(base_rows) == n and len(odom_rows) == n and len(cmd_rows) == n and n > 1:
        check("/tf stamps", all(r_[0] == tns(t_) for r_, t_ in zip(base_rows, t)))
        check("/tf positions", max(math.hypot(r_[1] - a, r_[2] - b) for r_, a, b in zip(base_rows, x, y)) < 1e-9)
        check("/tf headings", max(abs(X.wrap(r_[3] - p_)) for r_, p_ in zip(base_rows, psi)) < 1e-9)
        check("/odom stamps", all(o[0] == tns(t_) for o, t_ in zip(odom_rows, t)))
        check("/odom pose, heading and twist", all(
            abs(o[1] - a) < 1e-9 and abs(o[2] - b) < 1e-9 and abs(X.wrap(o[3] - p_)) < 1e-9 and abs(o[4] - vv) < 1e-12
            and abs(o[5] - ww) < 1e-12 for o, a, b, p_, vv, ww in zip(odom_rows, x, y, psi, v, w)))
        check("/cmd_vel stamps", all(cm[0] == tns(t_) for cm, t_ in zip(cmd_rows, t)))
        check("/cmd_vel ends with zero", cmd_rows[-1][1] == 0.0 and cmd_rows[-1][2] == 0.0)
        dt = float(np.median(np.diff(t)))
        err = 0.0
        for i in range(n - 1):            # independent of the exporter's indexing: integrate the command forward
            xi, yi, pi = unicycle(x[i], y[i], psi[i], cmd_rows[i][1], cmd_rows[i][2], dt)
            err = max(err, math.hypot(xi - x[i + 1], yi - y[i + 1]), abs(X.wrap(pi - psi[i + 1])))
        check("/cmd_vel of row i drives the robot to row i + 1", err < 1e-6)
    else:
        check("one /tf, /odom and /cmd_vel message per trajectory row", False)

    # captures
    results = {}
    for t_ns, v_ in capt.items():
        check("every capture is complete", set(v_) == set(CAPTURE_TOPICS))
        if "/inspection/result" in v_:
            res = json.loads(v_["/inspection/result"].data)
            results[res.get("column")] = (t_ns, res, v_)
    check("captured columns as in the tour file", set(results) == want_capt)
    frame_sha_rec = info.get("frame_sha256", {})
    frame_hashes = {}
    for key, (t_ns, res, v_) in results.items():
        c = cols.get(key)
        if c is None:
            check("unknown column", False)
            continue
        i1 = int(c["traj_slice"][1])
        check("capture stamp is the reached row", 0 <= i1 < n and t_ns == tns(t[i1]))
        check("reached pose at the capture row", math.hypot(x[i1] - c["reached"][0], y[i1] - c["reached"][1]) < 1e-3
              and abs(X.wrap(psi[i1] - math.radians(c["reached"][2]))) < 1e-6)
        check("result floor, tour and frame", (res.get("floor"), res.get("tour"), res.get("frame"))
              == (floor, k, c["frame"]))
        vf = f"view_{key}"
        for tp in ("/camera/image/compressed", "/camera/camera_info", "/inspection/crop/compressed"):
            m = v_.get(tp)
            check(f"{tp} frame id", m is not None and m.header.frame_id == vf + "_optical")
        for tp in ("/camera/image/compressed", "/inspection/crop/compressed"):
            m = v_.get(tp)
            b = bytes(m.data) if m is not None else b""
            check(f"{tp} is JPEG", m is not None and m.format == "jpeg" and b[:2] == b"\xff\xd8" and b[-2:] == b"\xff\xd9")
        crop_id = f"{rec['crop_variant']}_{code}_{key}_tour{k}"
        row = manifest.get(crop_id)
        crop_msg, frame_msg = v_.get("/inspection/crop/compressed"), v_.get("/camera/image/compressed")
        check("crop bytes equal the manifest sha256", crop_msg is not None and row is not None and
              hashlib.sha256(bytes(crop_msg.data)).hexdigest() == row["sha256"])
        if frame_msg is not None and row is not None:
            h = hashlib.sha256(bytes(frame_msg.data)).hexdigest()
            check("frame bytes equal the file at the manifest frame path",
                  h == X.sha256(X.abs_path(row["frame_path"])) and row["frame"] == c["frame"])
            check("frame sha256 as in export.json", frame_sha_rec.get(key) == h)
            frame_hashes.setdefault(c["frame"], set()).add(h)
        ci = v_.get("/camera/camera_info")
        check("camera_info is the floor's camera", ci is not None and (ci.width, ci.height) == (cam.width, cam.height)
              and len(ci.k) == 9 and len(ci.d) == 5
              and np.allclose(ci.k, [cam.fx, 0, cam.cx, 0, cam.fy, cam.cy, 0, 0, 1])
              and np.allclose(ci.d, [cam.k1, cam.k2, cam.p1, cam.p2, 0.0]) and ci.distortion_model == "plumb_bob")
        pr = preds.get(crop_id)
        pm = v_.get("/inspection/probabilities")
        p = np.asarray(pm.data, dtype=float) if pm is not None else np.zeros(3)
        check("answers agree with the predictions file", pr is not None and p.shape == (3,)
              and pr["pred"] == res.get("answer")
              and np.allclose(p, [float(pr[f"p_{c_}"]) for c_ in X.CLASSES], atol=1e-6)
              and res.get("answer") == X.CLASSES[int(np.argmax(p))] and abs(p.sum() - 1.0) < 1e-3)
    check("one hash per frame name", all(len(h) == 1 for h in frame_hashes.values()))
    check("different frames have different hashes",
          len({next(iter(h)) for h in frame_hashes.values()}) == len(frame_hashes))

    # /tf_static: the robot camera at the start, then two view frames more at each capture, nothing changed
    if statics_msgs:
        first = {(tr.header.frame_id, tr.child_frame_id): tr for tr in statics_msgs[0][1]}
        cl, co = first.get(("base_link", "camera_link")), first.get(("camera_link", "camera_optical"))
        check("first /tf_static holds the robot camera only", set(first) == {("base_link", "camera_link"),
                                                                             ("camera_link", "camera_optical")})
        check("camera_link transform", cl is not None and abs(cl.transform.translation.z - X.CAM_Z) < 1e-12
              and abs(cl.transform.translation.x) < 1e-12 and abs(cl.transform.rotation.w - 1.0) < 1e-12)
        q = co.transform.rotation if co is not None else None
        check("camera_optical rotation", q is not None and np.allclose([q.x, q.y, q.z, q.w], X.OPTICAL_Q))
        prev = set()
        for j, (t_ns, trs) in enumerate(statics_msgs):
            keys = {tf_key(tr) for tr in trs}
            check("/tf_static never drops or changes a transform", prev <= keys)
            check("/tf_static grows by two per capture", len(trs) == 2 + 2 * j)
            if j > 0:
                check("/tf_static at the capture times", j - 1 < len(capt_ns) and t_ns == capt_ns[j - 1])
            for tr in trs:
                cf = tr.child_frame_id
                if cf.endswith("_optical") and cf.startswith("view_"):
                    qq = tr.transform.rotation
                    check("view optical rotation", np.allclose([qq.x, qq.y, qq.z, qq.w], X.OPTICAL_Q)
                          and abs(tr.transform.translation.x) + abs(tr.transform.translation.z) < 1e-12)
            prev = keys
        final = {tr.child_frame_id: tr for tr in statics_msgs[-1][1]}
        want_views = {f"view_{kk}" for kk in want_capt} | {f"view_{kk}_optical" for kk in want_capt}
        check("final /tf_static holds the captured view frames only",
              set(final) == want_views | {"camera_link", "camera_optical"})
        for kk in want_capt:
            tr, c = final.get(f"view_{kk}"), cols[kk]
            check("view pose and stamp", tr is not None and tr.header.frame_id == "map"
                  and ns(tr.header.stamp) == tns(t[int(c["traj_slice"][1])])
                  and math.hypot(tr.transform.translation.x - c["view_pose"][0],
                                 tr.transform.translation.y - c["view_pose"][1]) < 1e-9
                  and abs(tr.transform.translation.z - X.CAM_Z) < 1e-12
                  and abs(X.wrap(yaw_of(tr.transform.rotation) - math.radians(c["view_pose"][2]))) < 1e-9)
    else:
        check("a /tf_static message", False)

    # goals
    want_goals = sorted((tns(c["t_start_s"]), c["goal"][0], c["goal"][1], math.radians(c["goal"][2]))
                        for c in cols.values() if c["status"] == "captured")
    check("goals as in the tour file", len(goals) == len(want_goals) and all(
        g[0] == wg[0] and abs(g[1] - wg[1]) < 1e-9 and abs(g[2] - wg[2]) < 1e-9 and abs(X.wrap(g[3] - wg[3])) < 1e-9
        for g, wg in zip(sorted(goals), want_goals)))

    # markers: times, ids, growth, stability
    check("/bim/markers on the 5 s grid", bim_times == repeats)
    check("/inspection/markers at the grid and the captures", [t_ for t_, _ in ins_msgs] == sorted(set(repeats) |
                                                                                                set(capt_ns)))
    seen = {}
    sizes = []
    for t_ns, m in ins_msgs:
        ids = [(mk.ns, mk.id) for mk in m.markers]
        check("inspection marker (ns, id) unique", len(set(ids)) == len(ids))
        for mk in m.markers:
            sig = (mk.text, round(mk.pose.position.x, 9), round(mk.pose.position.y, 9), mk.type)
            check("an inspection marker id keeps its content", seen.setdefault((mk.ns, mk.id), sig) == sig)
        sizes.append((t_ns, sum(1 for mk in m.markers if mk.ns == "answers")))
    size_at = dict(sizes)
    check("answer markers grow by one per capture", [size_at.get(t_) for t_ in capt_ns] ==
          list(range(1, len(capt_ns) + 1)) and all(b >= a for (_, a), (_, b) in zip(sizes, sizes[1:])))
    last_ins = ins_msgs[-1][1] if ins_msgs else None
    check("final answer markers", last_ins is not None
          and sum(1 for mk in last_ins.markers if mk.ns == "answers") == len(want_capt))
    check("not reached markers", last_ins is not None and
          {mk.text.split(":")[0] for mk in last_ins.markers if mk.ns == "not_reached"} == want_missing)
    check("bim markers hold the 51 targets", bim_last is not None and
          sum(1 for mk in bim_last.markers if mk.ns == "targets") == 51)
    check("a /robot/path message", path_last is not None and len(path_last.poses) > 0)
    if path_last is not None and len(path_last.poses) > 0:
        pe = path_last.poses[-1].pose.position
        check("path ends at the trajectory's end", math.hypot(pe.x - x[-1], pe.y - y[-1]) < 1e-9)
    answers = Counter(res.get("answer") for _, res, _ in results.values())
    return sum(counts.values()), len(results), dict(answers), fails


def verify(folder):
    try:
        rec = json.load(open(os.path.join(folder, "export.json"), encoding="utf-8"))
        tours = json.load(open(X.TOURS, encoding="utf-8"))
        preds_rel = rec.get("preds")
        preds = {r["crop_id"]: r for r in csv.DictReader(open(X.abs_path(preds_rel), encoding="utf-8"))}
        manifest = {r["crop_id"]: r for r in csv.DictReader(open(X.MANIFEST, encoding="utf-8"))}
    except Exception as e:
        print(f"FAIL: cannot read the inputs ({type(e).__name__})")
        print("SOME CHECKS FAILED")
        return False
    all_ok = True
    for name in rec.get("recordings", {}):
        try:
            n_msg, n_capt, answers, fails = check_recording(folder, name, rec, tours, preds, manifest)
            print(f"{name}: {n_msg} messages, {n_capt} captures, answers {answers}, "
                  f"{'PASS' if not fails else 'FAIL: ' + '; '.join(sorted(set(fails)))}")
        except Exception as e:
            fails = [f"exception: {type(e).__name__}"]
            print(f"{name}: FAIL: {fails[0]}")
        all_ok &= not fails
    print("ALL PASS" if all_ok else "SOME CHECKS FAILED")
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if verify(sys.argv[1]) else 1)
