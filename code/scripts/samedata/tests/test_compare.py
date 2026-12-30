"""Tests of scripts/samedata/compare.py (plan Task 8), on synthetic arrays and an in-memory file system.

The module is loaded from its file under the name samedata_compare, since scripts/isaac holds another compare.py.
No test writes a file: the loaders and main() go through compare.IO, which the tests replace with MemIO.
"""
from __future__ import annotations

import copy
import functools
import html
import importlib.util
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SAMEDATA = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("samedata_compare", os.path.join(SAMEDATA, "compare.py"))
C = importlib.util.module_from_spec(_spec)
sys.modules["samedata_compare"] = C
_spec.loader.exec_module(C)

import m5_paths  # noqa: E402  (M5's places, M5 Task 1; scripts/isaac is on sys.path once compare.py is loaded)


# ------------------------------------------------------------------------------------------------ synthetic frames

def blocks(h: int = 40, w: int = 60) -> dict:
    """Sky in rows 0-9, three instances side by side in rows 10-29 (a column, a wall and a slab, each with its own
    class and depth), and ground (class 0, no instance) in rows 30-39."""
    sem = np.zeros((h, w), np.uint8)
    inst = np.zeros((h, w), np.uint16)
    depth = np.full((h, w), 3.0, np.float32)
    sem[:10], depth[:10] = 255, 0.0
    for k, (cls, ident, d) in enumerate(((3, 10, 4.0), (4, 20, 6.0), (1, 30, 8.0))):
        cols = slice(20 * k, 20 * (k + 1))
        sem[10:30, cols], inst[10:30, cols], depth[10:30, cols] = cls, ident + 1, d
    return {"sem": sem, "inst": inst, "depth": depth}


def with_parts(h: int = 40, w: int = 60) -> dict:
    """blocks() with parts that carry their host's instance value, as parts do in all three simulators (plan Task 2,
    labels.PART_CLASS): a panel (class 6) on the wall with formwork (class 7) over its lower half, both of the wall's
    instance 21, and a 2 x 6 strip of rebar (class 8) inside the column, of the column's instance 11. Each part has
    its own depth."""
    f = blocks(h, w)
    f["sem"][13:27, 23:37], f["depth"][13:27, 23:37] = 6, 5.9
    f["sem"][20:27, 26:34], f["depth"][20:27, 26:34] = 7, 5.8
    f["sem"][15:17, 7:13], f["depth"][15:17, 7:13] = 8, 3.9
    return f


def shifted(f: dict, dy: int, dx: int) -> dict:
    """The frame moved by (dy, dx) pixels, the uncovered border repeating the nearest row or column."""
    out = {}
    for name, a in f.items():
        a = np.roll(a, (dy, dx), axis=(0, 1))
        if dy > 0:
            a[:dy] = a[dy]
        elif dy < 0:
            a[dy:] = a[dy - 1]
        if dx > 0:
            a[:, :dx] = a[:, dx:dx + 1]
        elif dx < 0:
            a[:, dx:] = a[:, dx - 1:dx]
        out[name] = a
    return out


def slow_kept(a: dict, b: dict) -> np.ndarray:
    """The kept pixels by the rule's words, pixel by pixel: both classes not sky and, in neither map, a label edge,
    that is another pixel of the 3 x 3 neighbourhood with another instance value or another class."""
    h, w = a["sem"].shape

    def on_edge(f, i, j):
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                y, x = i + di, j + dj
                if 0 <= y < h and 0 <= x < w and (f["inst"][y, x] != f["inst"][i, j]
                                                  or f["sem"][y, x] != f["sem"][i, j]):
                    return True
        return False

    kept = np.zeros((h, w), bool)
    for i in range(h):
        for j in range(w):
            kept[i, j] = (a["sem"][i, j] != 255 and b["sem"][i, j] != 255
                          and not on_edge(a, i, j) and not on_edge(b, i, j))
    return kept


def instance_edges(inst) -> np.ndarray:
    """True where a pixel has a 4-neighbour with another instance value; only the M3 sky-depth fact below uses it
    (the kept rule uses label edges, compare.edge_mask)."""
    edge = np.zeros(inst.shape, bool)
    dv, dh = inst[1:, :] != inst[:-1, :], inst[:, 1:] != inst[:, :-1]
    edge[1:, :] |= dv
    edge[:-1, :] |= dv
    edge[:, 1:] |= dh
    edge[:, :-1] |= dh
    return edge


def isaac_compare():
    """scripts/isaac/compare.py, loaded from its file under the name isaac_compare (C is samedata's compare.py); its
    own imports resolve through scripts/isaac on sys.path."""
    spec = importlib.util.spec_from_file_location("isaac_compare", os.path.join(C.ISAAC_DIR, "compare.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------------------------------- compare_frame

def test_equal_maps_agree_fully():
    f = blocks()
    r = C.compare_frame(f, f)
    assert r["kept"] == int(slow_kept(f, f).sum()) > 0
    assert r["class_agree"] == 1.0
    assert r["inst_found"] == 1.0
    assert r["depth_median_mm"] == 0.0
    assert all(type(r[k]) in (int, float) for k in ("kept", "class_agree", "inst_found", "depth_median_mm"))


@pytest.mark.parametrize("dy,dx", [(0, 1), (0, -1), (1, 0), (-1, 0)])
def test_one_pixel_shift_changes_only_edge_pixels(dy, dx):
    a = blocks()
    b = shifted(a, dy, dx)
    changed = (a["sem"] != b["sem"]) | (a["inst"] != b["inst"])
    assert changed.any()
    kept = C.kept_mask(a, b)
    assert np.array_equal(kept, slow_kept(a, b))
    assert not (kept & changed).any()                 # every changed pixel lies on an edge or in the sky
    r = C.compare_frame(a, b)
    assert r["kept"] == int(kept.sum())
    assert r["kept"] < C.compare_frame(a, a)["kept"]  # the shift drops edge pixels only
    assert r["class_agree"] == 1.0
    assert r["inst_found"] == 1.0
    assert r["depth_median_mm"] == 0.0


def test_sky_pixels_are_not_kept():
    a = blocks()
    b = blocks()
    b["sem"][:10] = 0                                  # b sees ground where a sees sky
    b["depth"][:10] = 3.0
    r = C.compare_frame(a, b)
    assert r["class_agree"] == 1.0                     # the sky pixels of a are not counted as disagreeing
    assert not C.kept_mask(a, b)[:10].any()
    assert not C.kept_mask(b, a)[:10].any()            # sky in either map
    assert r["kept"] == int(slow_kept(a, b).sum())
    both = C.compare_frame(a, a)
    assert r["kept"] == both["kept"]


def test_class_agreement_counts_kept_pixels_only():
    a = blocks()
    b = blocks()
    b["sem"][12:28, 22:38] = 5                         # the wall's inner pixels take another class
    r = C.compare_frame(a, b)
    kept = slow_kept(a, b)
    expected = float((a["sem"][kept] == b["sem"][kept]).mean())
    assert r["kept"] == int(kept.sum())
    assert r["class_agree"] == pytest.approx(expected)
    assert r["class_agree"] < 1.0
    # in b the block's border is a class edge inside the wall's one instance: a label edge, so neither side is kept
    km = C.kept_mask(a, b)
    assert not km[12, 30] and not km[11, 30] and km[20, 30]


def test_a_class_edge_inside_one_instance_is_a_label_edge():
    f = with_parts()
    kept = C.kept_mask(f, f)
    assert np.array_equal(kept, slow_kept(f, f))
    assert not kept[13, 30] and not kept[12, 30]       # panel and wall, both of instance 21, on either side
    assert kept[16, 30] and kept[23, 30]               # inside the panel and inside its formwork
    assert not kept[17, 13] and not kept[14, 6]        # the rebar strip touches these only at a corner
    assert kept[18, 14]


@pytest.mark.parametrize("dy,dx", [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_one_pixel_shift_of_parts_on_their_hosts_instance_keeps_full_agreement(dy, dx):
    a = with_parts()
    b = shifted(a, dy, dx)
    changed = (a["sem"] != b["sem"]) | (a["inst"] != b["inst"])
    assert (changed & (a["inst"] == b["inst"])).any()  # classes change inside one instance: the part borders
    kept = C.kept_mask(a, b)
    assert np.array_equal(kept, slow_kept(a, b))
    assert not (kept & changed).any()
    r = C.compare_frame(a, b)
    assert r["class_agree"] == 1.0 and r["inst_found"] == 1.0 and r["depth_median_mm"] == 0.0


def test_edge_mask_is_isaacs_boundary_mask():
    K = isaac_compare()
    rng = np.random.default_rng(12)
    frames = [with_parts(), blocks(), shifted(with_parts(), 1, -1)]
    for h, w in ((1, 1), (1, 7), (6, 1), (9, 13)):
        frames.append({"inst": rng.integers(0, 3, (h, w)).astype(np.uint16),
                       "sem": rng.integers(0, 3, (h, w)).astype(np.uint8)})
    coarse = np.kron(rng.integers(0, 4, (6, 8)), np.ones((5, 5), int))  # regions with corners
    frames.append({"inst": coarse.astype(np.uint16), "sem": np.roll(coarse, 2, axis=1).astype(np.uint8)})
    for f in frames:
        assert np.array_equal(C.edge_mask(f["inst"], f["sem"]), K.boundary_mask(f["inst"], f["sem"], 1))
    with pytest.raises(ValueError):
        C.edge_mask(np.zeros((4, 5), np.uint16), np.zeros((4, 6), np.uint8))


def test_instances_found_need_50_kept_pixels_in_both():
    a = blocks()
    b = blocks()
    b["inst"][10:30, 20:40] = 99                       # the wall carries another instance value in b
    r = C.compare_frame(a, b)
    assert r["instances"] == 3                         # column, wall and slab have >= 50 kept pixels in a
    assert r["inst_found"] == pytest.approx(2 / 3)
    small = blocks()
    small["inst"][31:35, 2:8] = 41                     # a 4 x 6 instance: fewer than 50 kept pixels
    small["sem"][31:35, 2:8] = 11
    r2 = C.compare_frame(small, small)
    assert r2["instances"] == 3 and r2["inst_found"] == 1.0


def test_depth_difference_on_valid_pixels_in_millimetres():
    a = blocks()
    b = blocks()
    mm = C.depth_mm(b["depth"])                        # float metres to millimetres, NaN where nothing was hit
    b["depth"] = np.round(np.nan_to_num(mm)).astype(np.uint16)          # b as a decoded depth.png (0: no hit)
    b["depth"][14:26, 2:18] += 7                       # the column's inner block 7 mm further in b
    b["depth"][34:38, 2:58] = 0                        # no hit in b
    r = C.compare_frame(a, b)
    kept = slow_kept(a, b)
    valid = kept & (b["depth"] > 0)
    diff = np.abs(a["depth"].astype(np.float64) * 1000.0 - b["depth"].astype(np.float64))[valid]
    assert r["depth_pixels"] == int(valid.sum())
    assert r["depth_median_mm"] == pytest.approx(float(np.median(diff)))
    c = blocks()
    c["depth"] = np.where(c["depth"] > 0, np.inf, 0).astype(np.float32)   # nothing hit anywhere
    assert C.compare_frame(a, c)["depth_median_mm"] is None
    s = blocks()
    s["depth"] = np.full(s["depth"].shape, 65535, np.uint16)             # 65.535 m and beyond: not a depth
    assert C.compare_frame(a, s)["depth_pixels"] == 0


def test_depth_units_by_type():
    assert np.array_equal(C.depth_mm(np.array([[0, 1500, 65535]], np.uint16)), [[np.nan, 1500.0, np.nan]],
                          equal_nan=True)
    assert np.array_equal(C.depth_mm(np.array([[0.0, 1.5, np.inf, np.nan, -1.0]], np.float32)),
                          [[np.nan, 1500.0, np.nan, np.nan, np.nan]], equal_nan=True)
    with pytest.raises(ValueError):
        C.depth_mm(np.array([[1, 2]], np.int64))


def test_no_kept_pixel_gives_no_shares():
    a = blocks()
    a["sem"][:] = 255
    r = C.compare_frame(a, blocks())
    assert r["kept"] == 0
    assert r["class_agree"] is None and r["inst_found"] is None and r["depth_median_mm"] is None


def test_shapes_must_match():
    a = blocks()
    b = blocks(40, 61)
    with pytest.raises(ValueError):
        C.compare_frame(a, b)
    c = blocks()
    c["inst"] = c["inst"][:, :59]
    with pytest.raises(ValueError):
        C.compare_frame(a, c)


# ------------------------------------------------------------------------------------------- in-memory file system

class MemIO:
    """compare.DiskIO's methods on a dict of files, so that no test writes to disk. Paths keep their case."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.dirs: set[str] = set()

    @staticmethod
    def norm(path: str) -> str:
        return os.path.normpath(os.path.abspath(path))

    def _parents(self, p: str) -> None:
        d = os.path.dirname(p)
        while d not in self.dirs and os.path.dirname(d) != d:
            self.dirs.add(d)
            d = os.path.dirname(d)

    def add(self, path: str, data: bytes) -> None:
        p = self.norm(path)
        self.files[p] = data
        self._parents(p)

    def read_bytes(self, path: str) -> bytes:
        p = self.norm(path)
        if p not in self.files:
            raise FileNotFoundError(path)
        return self.files[p]

    def listdir(self, path: str) -> list[str]:
        p = self.norm(path)
        if p not in self.dirs:
            raise FileNotFoundError(path)
        return sorted({os.path.basename(q) for q in [*self.files, *self.dirs] if os.path.dirname(q) == p})

    def isfile(self, path: str) -> bool:
        return self.norm(path) in self.files

    def isdir(self, path: str) -> bool:
        return self.norm(path) in self.dirs

    def make_parents(self, path: str) -> None:
        p = self.norm(path)
        if p in self.files:
            raise FileExistsError(path)
        self._parents(p)
        self.dirs.add(p)

    def make_folder(self, path: str) -> None:
        p = self.norm(path)
        if p in self.dirs or p in self.files:
            raise FileExistsError(path)
        if os.path.dirname(p) not in self.dirs:
            raise FileNotFoundError(path)
        self.dirs.add(p)

    def write_new(self, path: str, data: bytes) -> None:
        p = self.norm(path)
        if p in self.files or p in self.dirs:
            raise FileExistsError(path)
        if os.path.dirname(p) not in self.dirs:
            raise FileNotFoundError(path)
        self.files[p] = data


@pytest.fixture
def mem(monkeypatch):
    io = MemIO()
    monkeypatch.setattr(C, "IO", io)
    return io


def png(a) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(a))
    assert ok
    return buf.tobytes()


def jpg(a) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(a))
    assert ok
    return buf.tobytes()


def jbytes(obj) -> bytes:
    import json
    return json.dumps(obj).encode("utf-8")


def colour(f: dict, seed: int = 0) -> np.ndarray:
    """A BGR image of the frame: one colour per class plus a seed offset."""
    rng = np.random.default_rng(seed)
    lut = rng.integers(0, 256, (256, 3), dtype=np.uint8)
    return lut[f["sem"]]


def as_png_depth(f: dict) -> np.ndarray:
    return np.round(np.nan_to_num(C.depth_mm(f["depth"]))).astype(np.uint16)


RULE_TEXT = ("M4 tie rule: within tie_m of the nearest hit the smallest tie tier takes the label; depth stays the "
             "nearest hit")                    # render25d.frame_meta's labels.rule
CODE_HASHES = {"plan.py": "0123456789abcdef", "scene25d.py": "123456789abcdef0", "kernel25d.py": "23456789abcdef01",
               "style25d.py": "3456789abcdef012", "render25d.py": "456789abcdef0123"}


def sim25d_meta(plan: dict, sha: str, key: str) -> dict:
    """The meta.json that render25d.frame_meta writes for the plan frame key, cut to the fields compare.py reads or
    records: plan_sha256 (the plan file's), key, draw (the draw's key), frame, camera.pose, labels and code."""
    fr = copy.deepcopy(next(x for x in plan["frames"] if x["key"] == key))
    return {"simulator": "sim25d", "plan": plan["name"], "plan_sha256": sha, "key": key,
            "draw": plan["draws"][fr["draw"]]["key"], "frame": fr, "camera": {"pose": dict(fr["pose"])},
            "labels": {"tie_m": 0.01, "rule": RULE_TEXT}, "code": dict(CODE_HASHES)}


def put_sim25d(io: MemIO, plan: str, key: str, f: dict, skip: tuple = (), meta=None, place: str = "sim25d") -> str:
    """The 2.5-D render of key under work/out/samedata/<plan>/<place>/ (sim25d, or sim25d_nosite for a render without
    site content); meta is its meta.json ({"key": key} when None, which compare_plan does not take as the plan's)."""
    folder = os.path.join(C.SAMEDATA_OUT, plan, place, key)
    files = {"rgb.png": png(colour(f, 1)), "sem.png": png(f["sem"]), "inst.png": png(f["inst"]),
             "depth.png": png(as_png_depth(f)), "meta.json": jbytes({"key": key} if meta is None else meta)}
    for name, data in files.items():
        if name not in skip:
            io.add(os.path.join(folder, name), data)
    return folder


def put_browser(io: MemIO, dataset: str, combo: int, frame: int, key, f: dict, done: bool = True,
                extra: dict | None = None) -> str:
    """The browser frame c<combo>/f<frame> of the dataset; its meta.json names the plan key and the frame, with the
    fields of extra."""
    folder = os.path.join(C.SAMEDATA_OUT, "browser", dataset, "frames", f"c{combo:03d}", f"f{frame:04d}")
    io.add(os.path.join(folder, "rgb.jpg"), jpg(colour(f, 2)))
    io.add(os.path.join(folder, "sem.png"), png(f["sem"]))
    io.add(os.path.join(folder, "inst.png"), png(f["inst"]))
    io.add(os.path.join(folder, "depth.png"), png(as_png_depth(f)))
    if done:
        io.add(os.path.join(folder, "meta.json"), jbytes({"plan_key": key, "frame": frame, **(extra or {})}))
    return folder


def put_browser_config(io: MemIO, dataset: str, plan: str, sha: str, kind: str = "plan", site=None) -> None:
    """The dataset's config.json; site, when given, is its top-level "site" (false in a run without site content,
    M5 Task 29)."""
    config = {"version": 1, "replay": {"table": plan, "sha256": sha, "kind": kind}}
    if site is not None:
        config["site"] = site
    io.add(os.path.join(C.SAMEDATA_OUT, "browser", dataset, "config.json"), jbytes(config))


def put_m3(io: MemIO, key: str, f: dict, enc: bool = True) -> str:
    folder = os.path.join(C.M3_ENCODED, key)
    io.add(os.path.join(folder, "sem.png"), png(f["sem"]))
    io.add(os.path.join(folder, "inst.png"), png(f["inst"]))
    io.add(os.path.join(folder, "depth.png"), png(as_png_depth(f)))
    io.add(os.path.join(folder, "rgb.png"), png(colour(f, 3)))
    if enc:
        io.add(os.path.join(folder, "enc.json"), jbytes({"key": key}))
    return folder


POSE = {"x": 1.0, "y": 2.0, "z": 3.5, "h": None, "yaw_deg": 10.0, "pitch_deg": 20.0, "roll_deg": 0.0}


def npz(**arrays) -> bytes:
    import io as _io
    buf = _io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def put_tour_flat(io: MemIO, variant: str, tour: str, mode: str, i: int, f: dict, pose=None, out_done=True) -> str:
    run = os.path.join(C.TOUR_RUNS, variant, tour, f"flat-{mode}")
    io.add(os.path.join(run, "run.json"), jbytes({"pass": "flat", "mode": mode}))
    io.add(os.path.join(run, "camera", str(i), "flat.json"),
           jbytes({"t": 0.5 * i, "pose": pose or POSE, "draw": "c040_d02", "index": i}))
    depth = f["depth"].astype(np.float32)
    depth = np.where(depth > 0, depth, np.inf).astype(np.float32)          # Isaac: inf where nothing was hit
    io.add(os.path.join(run, "camera", str(i), "labels.npz"),
           npz(sem=f["sem"].astype(np.uint32) + 7, inst=f["inst"].astype(np.uint32) + 100, depth=depth))
    io.add(os.path.join(run, "out", "camera", f"{i}.npz"),
           npz(cls=f["sem"], inst=f["inst"], relabelled=np.zeros(f["sem"].shape, bool)))
    if out_done:
        io.add(os.path.join(run, "out", "out.json"), jbytes({"run": f"{variant}/{tour}/flat-{mode}"}))
    return run


def put_tour_colour(io: MemIO, variant: str, tour: str, mode: str, partner_mode: str, i: int, f: dict) -> str:
    run = os.path.join(C.TOUR_RUNS, variant, tour, f"colour-{mode}")
    io.add(os.path.join(run, "run.json"), jbytes({"pass": "colour", "mode": mode}))
    io.add(os.path.join(run, "out", "exposure", f"{i}.png"), png(colour(f, 4)))
    io.add(os.path.join(run, "out", "exposure.json"),
           jbytes({"partner": f"{variant}/{tour}/flat-{partner_mode}", "frames": []}))
    io.add(os.path.join(run, "out", "out.json"), jbytes({"run": f"{variant}/{tour}/colour-{mode}"}))
    return run


# ------------------------------------------------------------------------------------------------------------ loaders

def same_labels(got: dict, f: dict) -> None:
    assert np.array_equal(got["sem"], f["sem"])
    assert np.array_equal(got["inst"], f["inst"])
    assert np.array_equal(np.nan_to_num(C.depth_mm(got["depth"])), np.nan_to_num(C.depth_mm(f["depth"])))


def test_load_sim25d_reads_its_images(mem):
    f = blocks()
    put_sim25d(mem, "p1", "c000_f0001", f)
    got = C.load_sim25d("p1", "c000_f0001")
    same_labels(got, f)
    assert got["depth"].dtype == np.uint16 and got["inst"].dtype == np.uint16
    assert got["rgb"].shape == f["sem"].shape + (3,) and got["rgb"].dtype == np.uint8
    assert np.array_equal(got["rgb"], colour(f, 1))


def test_load_sim25d_without_its_folder_or_a_file_is_missing(mem):
    with pytest.raises(C.Missing):
        C.load_sim25d("p1", "c000_f0001")
    put_sim25d(mem, "p1", "c000_f0002", blocks(), skip=("meta.json",))
    with pytest.raises(C.Missing):
        C.load_sim25d("p1", "c000_f0002")
    with pytest.raises(ValueError):
        C.load_sim25d("p1", "../c000_f0002")                   # not a plain name


def test_load_browser_maps_plan_keys_through_meta(mem):
    f1, f2 = blocks(), shifted(blocks(), 0, 1)
    put_browser(mem, "b1", 0, 0, "c000_f0001", f1)
    put_browser(mem, "b1", 1, 3, "drone_browser-0002", f2)
    put_browser(mem, "b1", 1, 4, "c000_f0009", blocks(), done=False)      # no meta.json: not done
    mem.add(os.path.join(C.SAMEDATA_OUT, "browser", "b1", "frames", "c001", "f0005.k2j3l4m5.tmp", "sem.png"),
            png(blocks()["sem"]))                                          # a frame being written
    index = C.browser_index("b1")
    assert sorted(index) == ["c000_f0001", "drone_browser-0002"]
    same_labels(C.load_browser("b1", "drone_browser-0002", index), f2)
    got = C.load_browser("b1", "c000_f0001")                               # builds the index itself
    same_labels(got, f1)
    assert got["rgb"].shape == f1["sem"].shape + (3,)
    with pytest.raises(C.Missing):
        C.load_browser("b1", "c000_f0009", index)
    with pytest.raises(C.Missing):
        C.load_browser("b2", "c000_f0001")                                 # no such dataset


def test_load_browser_refuses_a_plan_key_held_by_two_frames(mem):
    put_browser(mem, "b1", 0, 0, "c000_f0001", blocks())
    put_browser(mem, "b1", 0, 1, "c000_f0001", blocks())
    with pytest.raises(ValueError, match="c000_f0001"):
        C.browser_index("b1")


def test_load_isaac_m3_reads_an_encoded_frame(mem):
    f = blocks()
    put_m3(mem, "c000_f0001", f)
    got = C.load_isaac_m3("c000_f0001")
    same_labels(got, f)
    assert np.array_equal(got["rgb"], colour(f, 3))
    put_m3(mem, "c000_f0002", f, enc=False)                                # enc.json comes last: not finished
    with pytest.raises(C.Missing):
        C.load_isaac_m3("c000_f0002")
    with pytest.raises(C.Missing):
        C.load_isaac_m3("c000_f0003")


def test_load_isaac_tour_takes_the_colour_runs_partner(mem):
    f = blocks()
    other = shifted(blocks(), 1, 0)
    put_tour_flat(mem, "carryover", "drone_x", "hold", 2, f)
    put_tour_flat(mem, "carryover", "drone_x", "moving", 2, other)         # not the colour run's partner
    put_tour_colour(mem, "carryover", "drone_x", "static", "hold", 2, f)
    mem.add(os.path.join(C.TOUR_RUNS, "carryover", "drone_x", "flat-hold.20261211-1355", "run.json"), b"{}")
    got = C.load_isaac_tour("drone_x", 2)
    same_labels(got, f)
    assert got["depth"].dtype == np.float32 and np.isinf(got["depth"][0, 0])
    assert np.array_equal(got["rgb"], colour(f, 4))
    assert got["runs"] == {"flat": "carryover/drone_x/flat-hold", "colour": "carryover/drone_x/colour-static"}
    assert got["pose"] == POSE and got["t"] == 1.0
    with pytest.raises(C.Missing):
        C.load_isaac_tour("drone_x", 3)                                    # no such sample
    with pytest.raises(C.Missing):
        C.load_isaac_tour("robot_y", 0)                                    # no such tour


def test_load_isaac_tour_without_a_colour_run_has_no_colour_image(mem):
    f = blocks()
    put_tour_flat(mem, "carryover", "robot_y", "hold", 0, f)
    put_tour_flat(mem, "carryover", "robot_y", "static", 0, shifted(f, 0, 1), out_done=False)   # unfinished out/
    got = C.load_isaac_tour("robot_y", 0)
    same_labels(got, f)
    assert got["rgb"] is None
    assert got["runs"] == {"flat": "carryover/robot_y/flat-hold", "colour": None}
    assert any("colour" in note for note in got["notes"])


def test_load_isaac_tour_refuses_a_tour_in_both_variants(mem):
    put_tour_flat(mem, "carryover", "robot_y", "hold", 0, blocks())
    put_tour_flat(mem, "full", "robot_y", "moving", 0, blocks())
    with pytest.raises(ValueError, match="robot_y"):
        C.load_isaac_tour("robot_y", 0)


@pytest.mark.parametrize("part", ["replay", "kontrol", "ros2", "real", "closed_scores", "visit2", "main_finding",
                                  "w6_columns", "q7", "sfm", "p2_student", "closed_labels", "c105edc105edc105",
                                  "CLOSED_KEYS"])
def test_read_guard_refuses_marked_places(part):
    with pytest.raises(PermissionError):
        C.check_read(os.path.join(C.SAMEDATA_OUT, "p1", part, "x.json"))
    with pytest.raises(PermissionError):
        C.check_read(os.path.join(C.TOUR_RUNS, f"a{part}b", "x.json"))


def test_read_guard_takes_only_its_places():
    assert C.check_read(os.path.join(C.SAMEDATA_OUT, "p1", "sim25d", "k", "sem.png"))
    assert C.check_read(os.path.join(C.M3_ENCODED, "c000_f0000", "sem.png"))
    assert C.check_read(os.path.join(C.TOUR_RUNS, "carryover", "t", "flat-hold", "camera", "0", "labels.npz"))
    with pytest.raises(PermissionError):
        C.check_read(os.path.join(C.SAMEDATA_OUT, "p1", "labels", "x.png"))          # labels as a folder
    for outside in (os.path.join(C.PROJECT, "work", "out", "cmp728", "x.json"), "D:/isaac/out/m3/full/encoded/x",
                    os.path.join(C.PROJECT, "docs", "x.md"), os.path.join(C.SAMEDATA_OUT + "x", "y")):
        with pytest.raises(PermissionError):
            C.check_read(outside)


def test_write_guard_takes_only_the_compare_folders():
    assert C.check_write(os.path.join(C.SAMEDATA_OUT, "p1", "compare", "report.json"))
    for outside in (os.path.join(C.SAMEDATA_OUT, "p1", "sim25d", "x"), os.path.join(C.M3_ENCODED, "x"),
                    os.path.join(C.SAMEDATA_OUT, "p1", "compare", "replay", "x")):
        with pytest.raises(PermissionError):
            C.check_write(outside)


# --------------------------------------------------------------------------------------------- plan, report and page

def plan_record(frames: list, name: str = "p1", dataset: str = "gercekci-v2") -> dict:
    return {"format": "samedata-plan/1", "name": name, "scene_id": "e5127354c1703815", "dataset": dataset,
            "config_sha256": "0" * 64, "draws": [{"key": "c040_d02", "scene_draw": {}}], "frames": frames}


def plan_frame(key: str, source: str = "dataset", kind: str = "target", storey=1, pose=None) -> dict:
    pose = pose or {"x": 1.0, "y": 2.0, "z": 4.5 + 3 * (storey or 0), "h": None if storey is None else 1.5,
                    "yaw_deg": 10.0, "pitch_deg": 20.0, "roll_deg": 0.0}
    return {"key": key, "draw": 0, "source": source, "kind": kind, "camera_storey": storey, "pose": pose,
            "exposure": 0.9}


def put_plan(io: MemIO, plan: dict, sha_text: str | None = None) -> str:
    import hashlib
    data = jbytes(plan)
    sha = hashlib.sha256(data).hexdigest()
    folder = os.path.join(C.SAMEDATA_OUT, "plans")
    io.add(os.path.join(folder, plan["name"] + ".json"), data)
    io.add(os.path.join(folder, plan["name"] + ".json.sha256"),
           (sha_text if sha_text is not None else sha + "  " + plan["name"] + ".json\n").encode("utf-8"))
    return sha


def three(io: MemIO, plan: dict, sha: str, key: str, f: dict, browser_frame: int, sims=("sim25d", "browser",
                                                                                           "isaac")) -> None:
    """The renders of one dataset frame by the chosen simulators, all equal to f (the 2.5-D's meta.json the plan's)."""
    if "sim25d" in sims:
        put_sim25d(io, plan["name"], key, f, meta=sim25d_meta(plan, sha, key))
    if "browser" in sims:
        put_browser_config(io, "b1", plan["name"], sha)
        put_browser(io, "b1", 0, browser_frame, key, f)
    if "isaac" in sims:
        put_m3(io, key, f)


def test_missing_outputs_are_reported_not_crashed(mem):
    f = blocks()
    tour_pose = dict(POSE)
    plan = plan_record([plan_frame("c000_f0001"), plan_frame("c000_f0002", kind="walk", storey=0),
                        plan_frame("drone_x-0002", source="tour", kind="drone", storey=None, pose=tour_pose)])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    put_browser(mem, "b1", 0, 1, "drone_x-0002", f)
    report, images = C.compare_plan("p1", plan, sha, "b1")
    by_key = {x["key"]: x for x in report["frames"]}
    full = by_key["c000_f0001"]
    assert set(full["pairs"]) == {"browser-sim25d", "browser-isaac", "isaac-sim25d"}
    assert all(p["class_agree"] == 1.0 and p["inst_found"] == 1.0 for p in full["pairs"].values())
    none = by_key["c000_f0002"]
    assert all("missing" in none["outputs"][s] for s in ("sim25d", "browser", "isaac"))
    assert all(p == {"missing": list(pair.split("-"))} for pair, p in none["pairs"].items())
    drone = by_key["drone_x-0002"]
    assert "where" in drone["outputs"]["browser"]
    assert "missing" in drone["outputs"]["sim25d"] and "missing" in drone["outputs"]["isaac"]
    assert drone["pairs"]["browser-isaac"] == {"missing": ["isaac"]}
    acc = report["acceptance"]
    assert acc["pair"] == "browser-sim25d" and acc["min_class_agree"] == 0.99
    assert acc["met"] is False and acc["missing"] == ["c000_f0002", "drone_x-0002"] and acc["below"] == []
    assert report["summary"]["browser-sim25d"]["frames"] == 1
    assert set(images) == ({f"img/c000_f0001_{s}_{k}.jpg" for s in ("sim25d", "browser", "isaac")
                            for k in ("rgb", "cls")} | {f"img/drone_x-0002_browser_{k}.jpg" for k in ("rgb", "cls")})
    assert drone["images"] == {"browser": {"rgb": "img/drone_x-0002_browser_rgb.jpg",
                                           "cls": "img/drone_x-0002_browser_cls.jpg"}}


def test_an_absent_browser_dataset_is_reported_for_every_frame(mem):
    plan = plan_record([plan_frame("c000_f0001"), plan_frame("c000_f0002")])
    sha = put_plan(mem, plan)
    report, _ = C.compare_plan("p1", plan, sha, "b9")
    for x in report["frames"]:
        assert "b9" in x["outputs"]["browser"]["missing"]


def test_the_isaac_tour_sample_must_show_the_plans_pose(mem):
    f = blocks()
    moved = dict(POSE, x=POSE["x"] + 0.01)
    plan = plan_record([plan_frame("drone_x-0002", source="tour", kind="drone", storey=None, pose=moved),
                        plan_frame("drone_x-0003", source="tour", kind="drone", storey=None, pose=dict(POSE))])
    sha = put_plan(mem, plan)
    put_browser_config(mem, "b1", "p1", sha)
    for i, key in ((2, "drone_x-0002"), (3, "drone_x-0003")):
        put_tour_flat(mem, "carryover", "drone_x", "hold", i, f)
        put_tour_colour(mem, "carryover", "drone_x", "static", "hold", i, f)
        put_browser(mem, "b1", 0, i, key, f)
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    bad, good = report["frames"]
    assert "pose" in bad["outputs"]["isaac"]["invalid"]
    assert bad["pairs"]["browser-isaac"] == {"invalid": ["isaac"], "reason": bad["outputs"]["isaac"]["invalid"]}
    assert good["outputs"]["isaac"]["runs"] == {"flat": "carryover/drone_x/flat-hold",
                                               "colour": "carryover/drone_x/colour-static"}
    assert good["pairs"]["browser-isaac"]["class_agree"] == 1.0


def test_the_browser_frame_must_show_the_plans_pose(mem):
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    meta = os.path.join(C.SAMEDATA_OUT, "browser", "b1", "frames", "c000", "f0000", "meta.json")
    pose = dict(plan["frames"][0]["pose"], yaw_deg=11.0)
    mem.files[mem.norm(meta)] = jbytes({"plan_key": "c000_f0001", "camera": {"pose": pose}})
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    assert "pose" in report["frames"][0]["outputs"]["browser"]["invalid"]


def test_acceptance_needs_every_frame_at_99_percent(mem):
    f = blocks()
    g = blocks()
    g["sem"][11:29, 21:39] = 5                         # the wall's inner pixels take another class in the 2.5-D
    plan = plan_record([plan_frame("c000_f0001"), plan_frame("c000_f0002")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    three(mem, plan, sha, "c000_f0002", f, 1, sims=("browser", "isaac"))
    put_sim25d(mem, "p1", "c000_f0002", g, meta=sim25d_meta(plan, sha, "c000_f0002"))
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    acc = report["acceptance"]
    assert acc["below"] == ["c000_f0002"] and acc["missing"] == [] and acc["met"] is False
    assert report["frames"][1]["pairs"]["browser-sim25d"]["class_agree"] < 0.99
    plan2 = plan_record([plan_frame("c000_f0001")])
    report2, _ = C.compare_plan("p1", plan2, sha, "b1")
    assert report2["acceptance"]["met"] is True


def test_the_page_leaves_out_frames_whose_camera_storey_is_2(mem):
    f = blocks()
    frames = [plan_frame("c000_f0001", kind="target", storey=2), plan_frame("c000_f0002", kind="walk", storey=2),
              plan_frame("c000_f0003", kind="target", storey=1), plan_frame("c000_f0004", kind="drone", storey=None),
              plan_frame("robot_y-0001", source="tour", kind="robot", storey=2)]
    plan = plan_record(frames)
    sha = put_plan(mem, plan)
    for n, x in enumerate(frames[:4]):
        three(mem, plan, sha, x["key"], f, n)
    report, images = C.compare_plan("p1", plan, sha, "b1")
    on = {x["key"]: x["on_page"] for x in report["frames"]}
    assert on == {"c000_f0001": False, "c000_f0002": False, "c000_f0003": True, "c000_f0004": True,
                  "robot_y-0001": False}
    assert "browser-sim25d" in report["frames"][0]["pairs"]                 # numbers are kept in the report
    assert not any("c000_f0001" in name or "c000_f0002" in name or "robot_y" in name for name in images)
    page = C.page_html(report)
    assert "c000_f0003" in page and "c000_f0004" in page
    assert "c000_f0001" not in page and "c000_f0002" not in page and "robot_y-0001" not in page


def test_class_map_thumbnail_uses_the_palette():
    import cv2
    f = blocks(1080, 1920)
    f["sem"][:] = 3
    f["sem"][:540] = SKY_CODE
    thumbs = C.thumbnails({**f, "rgb": colour(f, 5)})
    cls = cv2.imdecode(np.frombuffer(thumbs["cls"], np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.imdecode(np.frombuffer(thumbs["rgb"], np.uint8), cv2.IMREAD_COLOR)
    assert cls.shape == rgb.shape == (270, 480, 3)
    assert np.abs(cls[200:260, 100:400].reshape(-1, 3).mean(0) - C.PALETTE_BGR[3]).max() < 4
    assert np.abs(cls[10:120, 100:400].reshape(-1, 3).mean(0) - C.PALETTE_BGR[SKY_CODE]).max() < 4
    assert C.thumbnails({**f, "rgb": None})["rgb"] is None


SKY_CODE = 255


def test_main_writes_the_report_the_page_and_its_images(mem):
    import json
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001"), plan_frame("c000_f0002", kind="walk", storey=2)])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    three(mem, plan, sha, "c000_f0002", f, 1)
    assert C.main(["--plan", "p1", "--dataset", "b1"]) == 0
    out = os.path.join(C.SAMEDATA_OUT, "p1", "compare")
    report = json.loads(mem.read_bytes(os.path.join(out, "report.json")))
    assert report["format"] == "samedata-compare/1" and report["plan_sha256"] == sha
    assert report["browser_dataset"] == "b1" and [x["key"] for x in report["frames"]] == ["c000_f0001",
                                                                                          "c000_f0002"]
    page = mem.read_bytes(os.path.join(out, "page.html")).decode("utf-8")
    assert "data:" not in page and "\r" not in page
    import re
    srcs = re.findall(r'<img src="([^"]+)"', page)
    assert len(srcs) == 6
    for src in srcs:
        assert mem.isfile(os.path.join(out, *src.split("/"))) and src.startswith("img/c000_f0001_")
    written = [p for p in mem.files if p.startswith(mem.norm(out))]
    assert len(written) == 8                           # six images, report.json and page.html


def test_report_and_page_state_the_label_edge_rule(mem):
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    rule = report["rules"]["kept"]
    assert "label edge" in rule and "class" in rule and "3 x 3" in rule
    page = C.page_html(report)
    assert "label edge" in page and "instance edge" not in page and "4-neighbour" not in page
    assert "instance edge" not in C.__doc__ and "label edge" in C.__doc__


def test_main_refuses_an_existing_compare_folder(mem):
    plan = plan_record([plan_frame("c000_f0001")])
    put_plan(mem, plan)
    mem.make_parents(os.path.join(C.SAMEDATA_OUT, "p1", "compare"))
    before = dict(mem.files)
    with pytest.raises(SystemExit):
        C.main(["--plan", "p1", "--dataset", "b1"])
    assert mem.files == before


@pytest.mark.parametrize("problem", ["sha_file", "format", "name", "browser_sha", "browser_kind"])
def test_main_refuses_a_changed_plan_or_another_plans_browser_dataset(mem, problem):
    plan = plan_record([plan_frame("c000_f0001")])
    if problem == "format":
        plan["format"] = "cmp728-replay/1"
    if problem == "name":
        plan["name"] = "p2"
        mem.add(os.path.join(C.SAMEDATA_OUT, "plans", "p1.json"), jbytes(plan))
    sha = put_plan(mem, plan, sha_text="0" * 64 + "\n" if problem == "sha_file" else None)
    if problem == "name":
        import hashlib
        data = mem.files[mem.norm(os.path.join(C.SAMEDATA_OUT, "plans", "p1.json"))]
        mem.add(os.path.join(C.SAMEDATA_OUT, "plans", "p1.json.sha256"), hashlib.sha256(data).hexdigest().encode())
    put_browser_config(mem, "b1", "p1", "1" * 64 if problem == "browser_sha" else sha,
                       kind="mixed" if problem == "browser_kind" else "plan")
    put_browser(mem, "b1", 0, 0, "c000_f0001", blocks())
    before = dict(mem.files)
    with pytest.raises(SystemExit):
        C.main(["--plan", "p1", "--dataset", "b1"])
    assert mem.files == before


def test_the_isaac_tour_sample_must_come_from_the_plans_draw(mem):
    f = blocks()
    plan = plan_record([plan_frame("drone_x-0002", source="tour", kind="drone", storey=None, pose=dict(POSE))])
    plan["draws"] = [{"key": "c041_d00", "scene_draw": {}}]                # the run's flat.json names c040_d02
    sha = put_plan(mem, plan)
    put_tour_flat(mem, "carryover", "drone_x", "hold", 2, f)
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    assert "draw" in report["frames"][0]["outputs"]["isaac"]["invalid"]


def test_a_plan_whose_dataset_m3_did_not_render_has_no_isaac_frames(mem):
    plan = plan_record([plan_frame("c000_f0001")], dataset="other-set")
    sha = put_plan(mem, plan)
    put_m3(mem, "c000_f0001", blocks())
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    assert "gercekci-v2" in report["frames"][0]["outputs"]["isaac"]["missing"]


# ------------------------------------------------------------------------------- Isaac's real outputs (read only)

needs_m3 = pytest.mark.skipif(not os.path.isdir(C.M3_ENCODED), reason="M3's encoded frames are not on this machine")
needs_m4 = pytest.mark.skipif(not os.path.isdir(C.TOUR_RUNS), reason="M4's tour runs are not on this machine")


@needs_m3
def test_real_m3_frame_reads_as_the_browser_encodes():
    f = C.load_isaac_m3("c000_f0000")
    assert f["sem"].shape == f["inst"].shape == f["depth"].shape == (1080, 1920)
    assert f["sem"].dtype == np.uint8 and f["inst"].dtype == np.uint16 and f["depth"].dtype == np.uint16
    assert f["rgb"].shape == (1080, 1920, 3) and f["rgb"].dtype == np.uint8
    assert set(np.unique(f["sem"]).tolist()) <= set(range(13)) | {255}
    # sky has no depth, except on instance edges, where M3's inset-pass labels and flat-pass depth may differ
    assert not ((f["sem"] == 255) & (f["depth"] > 0) & ~instance_edges(f["inst"])).any()
    assert C.compare_frame(f, f)["class_agree"] == 1.0


@functools.lru_cache(maxsize=1)
def real_m3_labels(key: str) -> dict:
    f = C.load_isaac_m3(key)
    return {k: f[k] for k in ("sem", "inst", "depth")}


@needs_m3
@pytest.mark.parametrize("dy,dx", [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_real_m3_frame_c039_f0021_keeps_full_agreement_under_a_one_pixel_shift(dy, dx):
    """A one-pixel shift changes only pixels on a label edge, so M3's c039_f0021 against itself shifted agrees fully.
    With instance edges alone the borders between parts and their hosts were kept, and a horizontal shift gave a
    class agreement of 0.9732 (review of 12 Dec)."""
    a = real_m3_labels("c039_f0021")
    b = shifted(a, dy, dx)
    assert ((a["sem"] != b["sem"]) & (a["inst"] == b["inst"])).any()
    r = C.compare_frame(a, b)
    assert r["kept"] > 500000
    assert r["class_agree"] == 1.0 and r["inst_found"] == 1.0


@needs_m4
@pytest.mark.parametrize("tour,flat,colour", [
    ("drone_browser", "carryover/drone_browser/flat-hold", "carryover/drone_browser/colour-static"),
    ("robot_browser", "carryover/robot_browser/flat-hold", None),
    ("drone_device", "full/drone_device/flat-moving", "full/drone_device/colour-moving"),
    ("robot_device", "full/robot_device/flat-moving", "full/robot_device/colour-moving")])
def test_real_tour_sample_reads_its_runs(tour, flat, colour):
    f = C.load_isaac_tour(tour, 0)
    assert f["runs"] == {"flat": flat, "colour": colour}
    assert f["sem"].shape == f["inst"].shape == f["depth"].shape == (1080, 1920)
    assert f["sem"].dtype == np.uint8 and f["inst"].dtype == np.uint16 and f["depth"].dtype == np.float32
    assert set(np.unique(f["sem"]).tolist()) <= set(range(13)) | {255}
    assert not np.isfinite(f["depth"][f["sem"] == 255]).any()              # sky: nothing hit
    assert (f["rgb"] is None) == (colour is None)
    if colour is not None:
        assert f["rgb"].shape == (1080, 1920, 3) and f["rgb"].dtype == np.uint8
    assert f["draw"] == "c040_d02" and f["t"] == 0.0
    assert set(f["pose"]) == set(C.POSE_KEYS) and (f["pose"]["h"] is None) == tour.startswith("drone")


@pytest.mark.parametrize("change", ["no_frames", "twice", "source", "tour_key", "storey", "draw", "pose", "pose_text",
                                    "draw_record"])
def test_plan_frames_checks_what_compare_reads(change):
    plan = plan_record([plan_frame("c000_f0001"), plan_frame("drone_x-0002", source="tour", kind="drone",
                                                              storey=None)])
    C.plan_frames(plan)
    fr = plan["frames"][0]
    if change == "no_frames":
        plan["frames"] = []
    elif change == "twice":
        plan["frames"][1] = dict(fr)
    elif change == "source":
        fr["source"] = "replay_table"
    elif change == "tour_key":
        plan["frames"][1]["key"] = "drone_x"
    elif change == "storey":
        fr["camera_storey"] = "2"
    elif change == "draw":
        fr["draw"] = 1
    elif change == "pose":
        del fr["pose"]
    elif change == "pose_text":
        fr["pose"]["x"] = "1.0"
    elif change == "draw_record":
        plan["draws"][0] = "c040_d02"
    with pytest.raises(ValueError):
        C.plan_frames(plan)


def test_pose_problem_names_the_field():
    want = plan_frame("c000_f0001")["pose"]
    assert C._pose_problem(dict(want), want) is None
    assert C._pose_problem(dict(want, z=want["z"] + 5e-7), want) is None
    assert "z" in C._pose_problem(dict(want, z=want["z"] + 2e-6), want)
    assert "h" in C._pose_problem(dict(want, h=None), want)
    assert "yaw_deg" in C._pose_problem(dict(want, yaw_deg="10"), want)
    assert C._pose_problem(None, want) is not None


class RealIsaacIO(MemIO):
    """MemIO whose reads under D:/isaac/out go to the disk (read only); everything else stays in memory."""

    disk = C.DiskIO()

    def _real(self, path: str) -> bool:
        return C._under(C._form(path), C.ISX_OUT)

    def read_bytes(self, path):
        return self.disk.read_bytes(path) if self._real(path) else super().read_bytes(path)

    def listdir(self, path):
        return self.disk.listdir(path) if self._real(path) else super().listdir(path)

    def isfile(self, path):
        return self.disk.isfile(path) if self._real(path) else super().isfile(path)

    def isdir(self, path):
        return self.disk.isdir(path) if self._real(path) else super().isdir(path)


@needs_m3
@needs_m4
def test_main_on_isaacs_real_outputs_reports_the_other_two_as_missing(monkeypatch):
    import json
    io = RealIsaacIO()
    monkeypatch.setattr(C, "IO", io)
    drone = C.load_isaac_tour("drone_browser", 1)
    robot = C.load_isaac_tour("robot_browser", 1)
    plan = plan_record([plan_frame("c000_f0000", storey=1),
                        plan_frame("drone_browser-0001", source="tour", kind="drone", storey=None,
                                   pose=drone["pose"]),
                        plan_frame("robot_browser-0001", source="tour", kind="robot", storey=3, pose=robot["pose"])])
    put_plan(io, plan)
    assert C.main(["--plan", "p1", "--dataset", "b1"]) == 0
    out = os.path.join(C.SAMEDATA_OUT, "p1", "compare")
    report = json.loads(io.read_bytes(os.path.join(out, "report.json")))
    for x in report["frames"]:
        assert "where" in x["outputs"]["isaac"], x["outputs"]["isaac"]
        assert "missing" in x["outputs"]["sim25d"] and "missing" in x["outputs"]["browser"]
        assert all("missing" in p for p in x["pairs"].values())
    assert report["frames"][2]["outputs"]["isaac"]["runs"]["colour"] is None
    assert report["acceptance"]["met"] is False and len(report["acceptance"]["missing"]) == 3
    images = sorted(os.path.relpath(p, io.norm(out)).replace("\\", "/") for p in io.files
                    if p.startswith(io.norm(out)) and p.endswith(".jpg"))
    assert images == ["img/c000_f0000_isaac_cls.jpg", "img/c000_f0000_isaac_rgb.jpg",
                      "img/drone_browser-0001_isaac_cls.jpg", "img/drone_browser-0001_isaac_rgb.jpg",
                      "img/robot_browser-0001_isaac_cls.jpg"]
    page = io.read_bytes(os.path.join(out, "page.html")).decode("utf-8")
    assert page.count("<img src=") == 5 and "no colour run of the tour robot_browser" in page


def test_renders_of_another_size_are_reported_not_crashed(mem):
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0, sims=("browser", "isaac"))
    put_sim25d(mem, "p1", "c000_f0001", blocks(40, 64),                      # the 2.5-D at another size
               meta=sim25d_meta(plan, sha, "c000_f0001"))
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    pairs = report["frames"][0]["pairs"]
    assert "shape" in pairs["browser-sim25d"]["invalid"] and "shape" in pairs["isaac-sim25d"]["invalid"]
    assert pairs["browser-isaac"]["class_agree"] == 1.0
    acc = report["acceptance"]
    assert acc["invalid"] == ["c000_f0001"] and acc["met"] is False
    assert report["summary"]["browser-sim25d"]["invalid"] == ["c000_f0001"]
    assert "shape" in C.page_html(report)


def test_main_writes_nothing_when_the_report_cannot_be_written(mem, monkeypatch):
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    real = C.compare_plan

    def broken(*args):
        report, images = real(*args)
        report["frames"][0]["pairs"]["browser-sim25d"]["class_agree"] = float("nan")   # JSON cannot hold it
        return report, images

    monkeypatch.setattr(C, "compare_plan", broken)
    before, dirs = dict(mem.files), set(mem.dirs)
    with pytest.raises(ValueError):
        C.main(["--plan", "p1", "--dataset", "b1"])
    assert mem.files == before and mem.dirs == dirs


# ------------------------------------------------------------------------------ final review fixes (12 Dec 2026)

def off_pose_browser_frame(io: MemIO, plan: dict, key: str, frame: int, **change) -> None:
    """Rewrite the meta.json of the browser frame b1/frames/c000/f<frame> so that its camera pose is the plan frame
    key's pose with change."""
    meta = os.path.join(C.SAMEDATA_OUT, "browser", "b1", "frames", "c000", f"f{frame:04d}", "meta.json")
    want = next(x for x in plan["frames"] if x["key"] == key)["pose"]
    io.files[io.norm(meta)] = jbytes({"plan_key": key, "camera": {"pose": dict(want, **change)}})


def test_a_render_that_fails_its_checks_makes_its_pairs_invalid_not_missing(mem):
    """Final review finding 1: a browser frame whose pose is not the plan's exists, so its pairs are invalid with the
    reason, and the summary, the acceptance and the page list the frame as invalid, not as missing."""
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    off_pose_browser_frame(mem, plan, "c000_f0001", 0, yaw_deg=11.0)
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    entry = report["frames"][0]
    reason = entry["outputs"]["browser"]["invalid"]
    assert "yaw_deg" in reason
    for name in ("browser-sim25d", "browser-isaac"):
        assert entry["pairs"][name] == {"invalid": ["browser"], "reason": reason}
        assert report["summary"][name]["invalid"] == ["c000_f0001"] and report["summary"][name]["missing"] == []
    assert entry["pairs"]["isaac-sim25d"]["class_agree"] == 1.0
    acc = report["acceptance"]
    assert acc["invalid"] == ["c000_f0001"] and acc["missing"] == [] and acc["below"] == [] and acc["met"] is False
    page = C.page_html(report)
    assert "No render from" not in page and "0 frames lack one of the two renders" in page
    assert "1 frames hold renders that cannot be compared" in page
    assert page.count(f"The Browser render cannot be compared: {html.escape(reason)}") == 2


def test_an_unreadable_image_makes_its_pairs_invalid_not_missing(mem):
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    mem.add(os.path.join(C.SAMEDATA_OUT, "p1", "sim25d", "c000_f0001", "sem.png"), b"not a png")
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    entry = report["frames"][0]
    reason = entry["outputs"]["sim25d"]["invalid"]
    assert "sem.png" in reason and "decode" in reason
    for name in ("browser-sim25d", "isaac-sim25d"):
        assert entry["pairs"][name] == {"invalid": ["sim25d"], "reason": reason}
    acc = report["acceptance"]
    assert acc["invalid"] == ["c000_f0001"] and acc["missing"] == [] and acc["met"] is False
    assert "The 2.5-D render cannot be compared" in C.page_html(report)


def test_a_pair_with_one_render_missing_and_the_other_invalid_names_both(mem):
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0, sims=("browser", "isaac"))      # no 2.5-D render
    off_pose_browser_frame(mem, plan, "c000_f0001", 0, x=1.5)
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    entry = report["frames"][0]
    reason = entry["outputs"]["browser"]["invalid"]
    assert entry["pairs"]["browser-sim25d"] == {"missing": ["sim25d"], "invalid": ["browser"], "reason": reason}
    assert entry["pairs"]["browser-isaac"] == {"invalid": ["browser"], "reason": reason}
    assert entry["pairs"]["isaac-sim25d"] == {"missing": ["sim25d"]}
    acc = report["acceptance"]
    assert acc["missing"] == ["c000_f0001"] and acc["invalid"] == ["c000_f0001"] and acc["met"] is False
    s = report["summary"]["browser-sim25d"]
    assert s["missing"] == ["c000_f0001"] and s["invalid"] == ["c000_f0001"]
    page = C.page_html(report)
    assert "No render from 2.5-D" in page and "The Browser render cannot be compared" in page


def test_a_pair_of_two_invalid_renders_gives_both_reasons(mem):
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    off_pose_browser_frame(mem, plan, "c000_f0001", 0, yaw_deg=11.0)
    mem.add(os.path.join(C.M3_ENCODED, "c000_f0001", "inst.png"), b"")       # Isaac's instance map cannot be read
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    out = report["frames"][0]["outputs"]
    assert report["frames"][0]["pairs"]["browser-isaac"] == {
        "invalid": ["browser", "isaac"], "reason": out["browser"]["invalid"] + "; " + out["isaac"]["invalid"]}
    assert "The Browser and Isaac renders cannot be compared" in C.page_html(report)


def test_main_prints_the_frames_whose_renders_cannot_be_compared(mem, capsys):
    import json
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    off_pose_browser_frame(mem, plan, "c000_f0001", 0, yaw_deg=11.0)
    assert C.main(["--plan", "p1", "--dataset", "b1"]) == 0
    assert "missing [], invalid ['c000_f0001']" in capsys.readouterr().out
    report = json.loads(mem.read_bytes(os.path.join(C.SAMEDATA_OUT, "p1", "compare", "report.json")))
    assert report["acceptance"]["invalid"] == ["c000_f0001"] and report["acceptance"]["missing"] == []


@pytest.mark.parametrize("change,word", [("plan_sha256", "plan sha256"), ("key", "the key"), ("draw", "the draw"),
                                         ("pose", "in z"), ("no_pose", "no pose"), ("not_a_record", "not a record")])
def test_a_25d_render_whose_meta_is_not_the_plans_is_invalid(mem, change, word):
    """Final review finding 2: the 2.5-D render is checked against the plan, as the browser frame and the Isaac tour
    sample are. A plan renamed and a new plan written under its old name leaves an older 2.5-D folder under that name,
    whose meta.json names the older plan's sha256."""
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0, sims=("browser", "isaac"))
    meta = sim25d_meta(plan, sha, "c000_f0001")
    if change == "plan_sha256":
        meta["plan_sha256"] = "1" * 64
    elif change == "key":
        meta["key"] = "c000_f0002"
    elif change == "draw":
        meta["draw"] = "c041_d00"
    elif change == "pose":
        meta["camera"]["pose"]["z"] += 2e-6
    elif change == "no_pose":
        del meta["camera"]
    else:
        meta = [meta]
    put_sim25d(mem, "p1", "c000_f0001", f, meta=meta)
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    entry = report["frames"][0]
    reason = entry["outputs"]["sim25d"]["invalid"]
    assert word in reason
    for name in ("browser-sim25d", "isaac-sim25d"):
        assert entry["pairs"][name] == {"invalid": ["sim25d"], "reason": reason}
    assert entry["pairs"]["browser-isaac"]["class_agree"] == 1.0
    acc = report["acceptance"]
    assert acc["invalid"] == ["c000_f0001"] and acc["missing"] == [] and acc["met"] is False
    assert "The 2.5-D render cannot be compared" in C.page_html(report)


@pytest.mark.parametrize("labels,rule", [({"tie_m": 0.01, "rule": RULE_TEXT}, RULE_TEXT),
                                         ({"tie_m": 0.01, "rule": "m4"}, "m4"),
                                         ("the 1 cm window of spec 5.2", "the 1 cm window of spec 5.2"),
                                         ({"tie_m": 0.01, "text": "window"}, '{"text": "window", "tie_m": 0.01}'),
                                         (None, None)])
def test_the_25d_label_rule_and_code_hashes_are_recorded_per_frame(mem, labels, rule):
    """Final review finding 2: report.json records, per frame, the label rule of the 2.5-D render's meta.json
    (labels.rule when present, else the labels entry as text; None without one) and its code hashes."""
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0, sims=("browser", "isaac"))
    meta = sim25d_meta(plan, sha, "c000_f0001")
    if labels is None:
        del meta["labels"]
    else:
        meta["labels"] = labels
    put_sim25d(mem, "p1", "c000_f0001", f, meta=meta)
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    out = report["frames"][0]["outputs"]["sim25d"]
    assert out["label_rule"] == rule and out["code"] == CODE_HASHES
    assert report["frames"][0]["pairs"]["browser-sim25d"]["class_agree"] == 1.0


def site_heavy(h: int = 40, w: int = 60) -> dict:
    """Sky in rows 0-9; below it a worker (class 12, instance 51) over columns 0-49 and a wall (class 4, instance 21)
    over columns 50-59."""
    sem = np.full((h, w), 255, np.uint8)
    inst = np.zeros((h, w), np.uint16)
    depth = np.zeros((h, w), np.float32)
    sem[10:, :50], inst[10:, :50], depth[10:, :50] = 12, 51, 2.0
    sem[10:, 50:], inst[10:, 50:], depth[10:, 50:] = 4, 21, 5.0
    return {"sem": sem, "inst": inst, "depth": depth}


def test_site_is_isaacs_site_content():
    assert C.SITE == isaac_compare().SITE == (11, 12)
    assert [C.labels.CLASSES[c] for c in C.SITE] == ["material", "worker"]


@pytest.mark.parametrize("site", [11, 12])
def test_site_content_that_differs_lowers_class_agree_but_not_the_share_without_site(site):
    """Final review finding 3: Isaac draws materials (11) and workers (12) as realistic models inside the browser's
    boxes (approved in M3), so a second share leaves out the kept pixels where either map shows them; class_agree is
    as before."""
    a = blocks()
    b = blocks()
    b["sem"][12:28, 22:38], b["inst"][12:28, 22:38] = site, 77     # site content in front of the wall in b only
    r = C.compare_frame(a, b)
    kept = slow_kept(a, b)
    rest = kept & ~np.isin(a["sem"], (11, 12)) & ~np.isin(b["sem"], (11, 12))
    assert r["kept"] == int(kept.sum())
    assert r["class_agree"] == pytest.approx(float((a["sem"][kept] == b["sem"][kept]).mean()))
    assert r["class_agree"] < 0.99
    assert r["kept_without_site"] == int(rest.sum()) < r["kept"]
    assert r["class_agree_without_site"] == 1.0
    assert type(r["kept_without_site"]) is int and type(r["class_agree_without_site"]) is float
    swapped = C.compare_frame(b, a)                                # either map: the site content now in the first
    assert swapped["class_agree"] == r["class_agree"] and swapped["kept_without_site"] == r["kept_without_site"]
    assert swapped["class_agree_without_site"] == 1.0


def test_a_difference_outside_site_content_lowers_the_share_without_site():
    a = site_heavy()
    b = site_heavy()
    b["sem"][20:25, 52:57] = 5                                     # a stair block inside the wall in b only
    r = C.compare_frame(a, b)
    kept = slow_kept(a, b)
    rest = kept & (a["sem"] != 12) & (b["sem"] != 12)
    assert r["kept_without_site"] == int(rest.sum())
    assert r["class_agree_without_site"] == pytest.approx(float((a["sem"][rest] == b["sem"][rest]).mean()))
    assert r["class_agree_without_site"] < 0.99 <= r["class_agree"]


def test_no_kept_pixel_without_site_content_gives_no_share_without_site():
    a = site_heavy()
    a["sem"][10:, 50:], a["inst"][10:, 50:] = 11, 52               # a material stack where the wall stood
    r = C.compare_frame(a, a)
    assert r["kept"] > 0 and r["class_agree"] == 1.0
    assert r["kept_without_site"] == 0 and r["class_agree_without_site"] is None
    sky = blocks()
    sky["sem"][:] = 255
    r0 = C.compare_frame(sky, blocks())
    assert r0["kept"] == 0 and r0["kept_without_site"] == 0 and r0["class_agree_without_site"] is None


def test_the_share_without_site_is_summarised_and_shown_and_the_acceptance_reads_class_agree(mem):
    """Final review finding 3: report.json summarises class_agree_without_site per pair and page.html shows it beside
    class_agree with the reason, while the acceptance reads class_agree only (the 2.5-D against the browser, at least
    0.99 in every frame): the first frame falls below it by a worker alone, the second meets it with a share without
    site content below 0.99."""
    worker = blocks()
    worker["sem"][11:29, 21:39], worker["inst"][11:29, 21:39] = 12, 77      # a worker that only the 2.5-D shows
    stair = site_heavy()
    stair["sem"][20:25, 52:57] = 5                                         # a stair block only the 2.5-D shows
    plan = plan_record([plan_frame("c000_f0001"), plan_frame("c000_f0002")])
    sha = put_plan(mem, plan)
    for n, (key, f, g) in enumerate((("c000_f0001", blocks(), worker), ("c000_f0002", site_heavy(), stair))):
        three(mem, plan, sha, key, f, n, sims=("browser", "isaac"))
        put_sim25d(mem, "p1", key, g, meta=sim25d_meta(plan, sha, key))
    report, _ = C.compare_plan("p1", plan, sha, "b1")
    first, second = (x["pairs"]["browser-sim25d"] for x in report["frames"])
    assert first["class_agree"] < 0.99 and first["class_agree_without_site"] == 1.0
    assert second["class_agree_without_site"] < 0.99 <= second["class_agree"]
    acc = report["acceptance"]
    assert acc["below"] == ["c000_f0001"] and acc["missing"] == [] and acc["invalid"] == [] and acc["met"] is False
    values = [first["class_agree_without_site"], second["class_agree_without_site"]]
    assert report["summary"]["browser-sim25d"]["class_agree_without_site"] == {
        "min": min(values), "median": pytest.approx(float(np.median(values))), "max": max(values)}
    rule = report["rules"]["class_agree_without_site"]
    assert "11" in rule and "12" in rule and "M3" in rule
    page = C.page_html(report)
    assert "Lowest class agreement without site content" in page
    assert "Median class agreement without site content" in page
    for p in (first, second):
        assert (f"<td>{C._share(p['class_agree'])}</td><td>{p['kept_without_site']}</td>"
                f"<td>{C._share(p['class_agree_without_site'])}</td>") in page
    assert "materials (class 11)" in page and "workers (class 12)" in page and "approved in M3" in page


# -------------------------------------------------------------------- M5's encoded render sets (M5 plan Task 16)

def m5_meta(plan: dict, sha: str, key: str, set_name: str) -> dict:
    """An M5 meta.json with the fields compare.py checks, plan_sha256 (the plan file's), key and set, beside the plan,
    layers and exposure that plan Task 11 names."""
    return {"plan": plan["name"], "plan_sha256": sha, "set": set_name, "key": key,
            "layers": [f"layers/{set_name}/c040_d02"], "exposure": {"scale": 0.8}}


def put_m5(io: MemIO, plan: str, set_name: str, key: str, f: dict, meta, skip: tuple = ()) -> str:
    """M5's encoded render of key in a render set, in m5_paths.m5_folder('encoded', plan, set, key) as plan Task 11
    writes it: sem.png, inst.png, depth.png (uint16 mm), meta.json and the set's colour image, rgb.jpg with planes.npz
    in the varied and even sets and rgb.png in the plain set. The files named in skip are left out."""
    folder = m5_paths.m5_folder("encoded", plan, set_name, key)
    files = {"sem.png": png(f["sem"]), "inst.png": png(f["inst"]), "depth.png": png(as_png_depth(f)),
             "meta.json": jbytes(meta)}
    if set_name == "plain":
        files["rgb.png"] = png(colour(f, 6))
    else:
        files["rgb.jpg"] = jpg(colour(f, 6))
        files["planes.npz"] = npz(y=np.zeros(f["sem"].shape, np.uint16))
    for name, data in files.items():
        if name not in skip:
            io.add(os.path.join(folder, name), data)
    return folder


def test_m5_loader_reads_encoded_keys(mem):
    """load_isaac_m5 reads a plan key's frame from M5's encoded folder of a render set, where m5_paths puts it: the
    labels, the depth in millimetres, the set's colour image (rgb.jpg in the varied and even sets, rgb.png in the plain
    set) and meta.json. A key whose folder is absent or lacks a file is missing."""
    import cv2
    f, g = blocks(), shifted(blocks(), 0, 1)
    cases = (("varied", "c000_f0001", f), ("varied", "drone_x-0002", g), ("even", "c000_f0001", g),
             ("plain", "c000_f0001", f))
    for set_name, key, want in cases:
        put_m5(mem, "p1", set_name, key, want, {"plan_sha256": "0" * 64, "key": key, "set": set_name})
    for set_name, key, want in cases:
        got = C.load_isaac_m5("p1", set_name, key)
        same_labels(got, want)
        assert got["sem"].dtype == np.uint8 and got["inst"].dtype == np.uint16 and got["depth"].dtype == np.uint16
        folder = m5_paths.m5_folder("encoded", "p1", set_name, key)
        assert got["where"] == C.posix(folder) and got["notes"] == []
        assert got["meta"] == {"plan_sha256": "0" * 64, "key": key, "set": set_name}
        stored = mem.read_bytes(os.path.join(folder, "rgb.png" if set_name == "plain" else "rgb.jpg"))
        assert np.array_equal(got["rgb"], cv2.imdecode(np.frombuffer(stored, np.uint8), cv2.IMREAD_UNCHANGED))
        assert got["rgb"].shape == want["sem"].shape + (3,) and got["rgb"].dtype == np.uint8
    assert np.array_equal(C.load_isaac_m5("p1", "plain", "c000_f0001")["rgb"], colour(f, 6))   # a PNG holds it all
    meta = {"plan_sha256": "0" * 64, "key": "c000_f0003"}
    put_m5(mem, "p1", "varied", "c000_f0003", f, dict(meta, set="varied"), skip=("planes.npz",))
    put_m5(mem, "p1", "even", "c000_f0003", f, dict(meta, set="even"), skip=("meta.json",))
    plain = put_m5(mem, "p1", "plain", "c000_f0003", f, dict(meta, set="plain"), skip=("rgb.png",))
    mem.add(os.path.join(plain, "rgb.jpg"), jpg(colour(f, 6)))             # the plain set's colour image is rgb.png
    for set_name in ("varied", "even", "plain"):
        with pytest.raises(C.Missing, match=f"M5 {set_name}"):
            C.load_isaac_m5("p1", set_name, "c000_f0003")
    for args in (("p1", "varied", "c000_f0009"), ("p2", "varied", "c000_f0001"), ("p1", "plain", "drone_x-0002")):
        with pytest.raises(C.Missing):
            C.load_isaac_m5(*args)
    for args in (("p1", "bright", "c000_f0001"), ("p1", "Varied", "c000_f0001"), ("p1", "varied", "../c000_f0001"),
                 ("../p1", "varied", "c000_f0001")):
        with pytest.raises(ValueError):
            C.load_isaac_m5(*args)


@pytest.mark.parametrize("change", ["other_sha", "no_sha"])
def test_m5_meta_must_name_the_plan(mem, change):
    """An M5 render whose meta.json names another plan sha256 than the plan file's, or none, was not made from this
    plan file: the render is invalid, its two pairs give the reason, and the acceptance (the 2.5-D copy against the
    browser) is the same as without M5."""
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001"), plan_frame("c000_f0002")])
    sha = put_plan(mem, plan)
    for n, key in enumerate(("c000_f0001", "c000_f0002")):
        three(mem, plan, sha, key, f, n, sims=("sim25d", "browser"))
        meta = m5_meta(plan, sha, key, "varied")
        if key == "c000_f0002" and change == "other_sha":
            meta["plan_sha256"] = "1" * 64              # rendered from an older plan written under the same name
        elif key == "c000_f0002":
            del meta["plan_sha256"]
        put_m5(mem, "p1", "varied", key, f, meta)
    report, _ = C.compare_plan("p1", plan, sha, "b1", m5_set="varied")
    good, bad = report["frames"]
    assert good["outputs"]["isaac"]["where"] == C.posix(m5_paths.m5_folder("encoded", "p1", "varied", "c000_f0001"))
    assert all(p["class_agree"] == 1.0 for p in good["pairs"].values())
    reason = bad["outputs"]["isaac"]["invalid"]
    assert "plan sha256" in reason and sha in reason
    for name in ("browser-isaac", "isaac-sim25d"):
        assert bad["pairs"][name] == {"invalid": ["isaac"], "reason": reason}
        assert report["summary"][name]["invalid"] == ["c000_f0002"] and report["summary"][name]["frames"] == 1
    assert bad["pairs"]["browser-sim25d"]["class_agree"] == 1.0
    acc = report["acceptance"]
    assert acc["met"] is True and acc["below"] == acc["missing"] == acc["invalid"] == []
    assert acc == C.compare_plan("p1", plan, sha, "b1")[0]["acceptance"]
    assert report["isaac_set"] == "varied"
    assert "The Isaac render cannot be compared" in C.page_html(report)


@pytest.mark.parametrize("change,word", [("key", "the key"), ("no_key", "the key"), ("set", "the set"),
                                         ("no_set", "the set"), ("not_a_record", "not a record")])
def test_m5_meta_must_name_the_key_and_the_set(mem, change, word):
    """An M5 render whose meta.json names another key or render set than its folder's, or none, is invalid too, and so
    is one whose meta.json is not a record."""
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0, sims=("sim25d", "browser"))
    meta = m5_meta(plan, sha, "c000_f0001", "even")
    if change == "key":
        meta["key"] = "c000_f0002"
    elif change == "set":
        meta["set"] = "varied"                          # a varied render in the even set's folder
    elif change in ("no_key", "no_set"):
        del meta[change[3:]]
    else:
        meta = [meta]
    put_m5(mem, "p1", "even", "c000_f0001", f, meta)
    report, _ = C.compare_plan("p1", plan, sha, "b1", m5_set="even")
    entry = report["frames"][0]
    reason = entry["outputs"]["isaac"]["invalid"]
    assert word in reason
    for name in ("browser-isaac", "isaac-sim25d"):
        assert entry["pairs"][name] == {"invalid": ["isaac"], "reason": reason}
    assert report["acceptance"]["met"] is True


class RecordingIO(MemIO):
    """MemIO that records the path of every read, listing and test."""

    def __init__(self):
        super().__init__()
        self.seen: list[str] = []

    def read_bytes(self, path):
        self.seen.append(path)
        return super().read_bytes(path)

    def listdir(self, path):
        self.seen.append(path)
        return super().listdir(path)

    def isfile(self, path):
        self.seen.append(path)
        return super().isfile(path)

    def isdir(self, path):
        self.seen.append(path)
        return super().isdir(path)


def test_m5_comparison_reads_only_m5s_encoded_folder(monkeypatch):
    """With an M5 render set, every frame's Isaac render, a dataset frame's and a tour sample's alike and whatever the
    plan's base dataset, comes from M5's encoded folder: neither M3's encoded frames nor M4's tour runs are opened.
    The read guard takes M5's encoded frames and no other M5 place."""
    io = RecordingIO()
    monkeypatch.setattr(C, "IO", io)
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001"),
                        plan_frame("drone_x-0002", source="tour", kind="drone", storey=None, pose=dict(POSE))])
    sha = put_plan(io, plan)
    three(io, plan, sha, "c000_f0001", f, 0)            # with M3's frame of the key
    put_sim25d(io, "p1", "drone_x-0002", f, meta=sim25d_meta(plan, sha, "drone_x-0002"))
    put_browser(io, "b1", 0, 1, "drone_x-0002", f)
    put_tour_flat(io, "carryover", "drone_x", "hold", 2, f)
    put_tour_colour(io, "carryover", "drone_x", "static", "hold", 2, f)
    for key in ("c000_f0001", "drone_x-0002"):
        put_m5(io, "p1", "plain", key, f, m5_meta(plan, sha, key, "plain"))
    for base in (plan, dict(plan, dataset="other-set")):
        io.seen.clear()
        report, _ = C.compare_plan("p1", base, sha, "b1", m5_set="plain")
        for entry in report["frames"]:
            folder = m5_paths.m5_folder("encoded", "p1", "plain", entry["key"])
            assert entry["outputs"]["isaac"]["where"] == C.posix(folder)
            assert all(p["class_agree"] == 1.0 for p in entry["pairs"].values())
        assert io.seen and not [p for p in io.seen if any(C._under(C._form(p), root)
                                                          for root in (C.M3_ENCODED, C.TOUR_RUNS))]
        assert report["sources"] == {"sim25d": C.posix(os.path.join(C.SAMEDATA_OUT, "p1", "sim25d")),
                                     "browser": C.posix(C.browser_folder("b1")),
                                     "isaac_m5": C.posix(m5_paths.m5_folder("encoded", "p1", "plain"))}
    default, _ = C.compare_plan("p1", plan, sha, "b1")                      # without a set: M3 and M4, as before
    assert [x["outputs"]["isaac"]["where"] for x in default["frames"]] == [
        C.posix(os.path.join(C.M3_ENCODED, "c000_f0001")),
        C.posix(os.path.join(C.TOUR_RUNS, "carryover", "drone_x", "flat-hold"))]
    assert default["isaac_set"] is None and "isaac_m5" not in default["sources"]
    assert C.check_read(os.path.join(m5_paths.m5_folder("encoded", "p1", "varied", "c000_f0001"), "sem.png"))
    for kind in ("raw", "stages", "layers", "assets", "records"):
        with pytest.raises(PermissionError):
            C.check_read(os.path.join(m5_paths.m5_folder(kind, "p1"), "x.json"))


def test_m5_sets_and_folders_follow_m5_paths():
    """Every render set of m5_paths, and the twin without site content of each set but plain (m5_paths.VARIANTS, M5
    Task 25), has a colour image in compare.py, whose M5 folders are m5_paths.m5_folder's."""
    variants = getattr(m5_paths, "VARIANTS", ("site", "nosite"))
    named = set(m5_paths.SETS) | {f"{s}_{v}" for s in m5_paths.SETS if s != "plain" for v in variants if v != "site"}
    assert named <= set(C.M5_SET_FILES) == {"varied", "single", "even", "varied_nosite", "single_nosite",
                                            "even_nosite", "plain"}
    if hasattr(m5_paths, "COLOUR_SETS"):              # M5 Task 25's names: the six colour sets, plain left out
        assert C.M5_LIGHT_SETS == m5_paths.SETS and set(m5_paths.COLOUR_SETS) == set(C.M5_SET_FILES) - {"plain"}
        assert C.NOSITE_SUFFIX == m5_paths.NOSITE_SUFFIX and C.VARIANTS == m5_paths.VARIANTS
    for set_name in C.M5_SET_FILES:
        assert C.m5_encoded_folder("p1", set_name, "c000_f0001") == m5_paths.m5_folder("encoded", "p1", set_name,
                                                                                       "c000_f0001")
    assert C._form(C.M5_ENCODED) == C._form(m5_paths.m5_folder("encoded"))


def test_main_with_isaac_m5_writes_a_compare_folder_per_set(mem, capsys):
    """--isaac m5:<set> takes Isaac's renders from M5's render set and writes work/out/samedata/<plan>/
    compare-m5-<set>/, new, beside compare/ of the comparison without M5; another value of --isaac is refused before
    anything is written."""
    import json
    f = blocks()
    plan = plan_record([plan_frame("c000_f0001")])
    sha = put_plan(mem, plan)
    three(mem, plan, sha, "c000_f0001", f, 0)
    for set_name in ("varied", "even"):
        put_m5(mem, "p1", set_name, "c000_f0001", f, m5_meta(plan, sha, "c000_f0001", set_name))
    before = dict(mem.files)
    for bad in ("m5:bright", "m3:varied", "m5", "varied", "m5:", "m5:varied:x", "M5:varied", "m5:Varied"):
        with pytest.raises(SystemExit):
            C.main(["--plan", "p1", "--dataset", "b1", "--isaac", bad])
    assert mem.files == before
    assert C.main(["--plan", "p1", "--dataset", "b1", "--isaac", "m5:varied"]) == 0
    assert "M5's varied render set" in capsys.readouterr().out
    assert C.main(["--plan", "p1", "--dataset", "b1", "--isaac", "m5:even"]) == 0
    assert C.main(["--plan", "p1", "--dataset", "b1"]) == 0
    root = os.path.join(C.SAMEDATA_OUT, "p1")
    for folder, set_name in (("compare-m5-varied", "varied"), ("compare-m5-even", "even"), ("compare", None)):
        report = json.loads(mem.read_bytes(os.path.join(root, folder, "report.json")))
        where = report["frames"][0]["outputs"]["isaac"]["where"]
        assert report["isaac_set"] == set_name and report["acceptance"]["met"] is True
        assert where == C.posix(os.path.join(C.M3_ENCODED, "c000_f0001") if set_name is None else
                                m5_paths.m5_folder("encoded", "p1", set_name, "c000_f0001"))
        assert report["frames"][0]["pairs"]["browser-isaac"]["class_agree"] == 1.0
        page = mem.read_bytes(os.path.join(root, folder, "page.html")).decode("utf-8")
        assert ("Isaac's renders come from M5's" in page) == (set_name is not None)
        assert set_name is None or f"M5's {set_name} render set" in page
        written = [p for p in mem.files if p.startswith(mem.norm(os.path.join(root, folder)) + os.sep)]
        assert len(written) == 8                       # six images, report.json and page.html
    with pytest.raises(SystemExit):                    # an existing folder is refused
        C.main(["--plan", "p1", "--dataset", "b1", "--isaac", "m5:varied"])
    assert C.check_write(os.path.join(root, "compare-m5-plain", "report.json"))
    for name in ("compare-m5-bright", "compare-m3", "compare-m5-varied2", "compare-m5"):
        with pytest.raises(PermissionError):
            C.check_write(os.path.join(root, name, "report.json"))


# ---------------------------- the six colour sets and the variant without site content (M5 Task 30, design 5.12)

LIGHT_SETS = ("varied", "single", "even")              # the colour sets with site content (the names of Tasks 21-30)
NOSITE_SETS = tuple(f"{s}_nosite" for s in LIGHT_SETS)  # their twins without site content
SITE_STACK = (slice(14, 26), slice(24, 36))            # with_site()'s material stack, in front of the wall
SITE_WORKER = (slice(12, 28), slice(44, 52))           # with_site()'s worker, in front of the slab
COVER = 12 * 12 + 16 * 8                               # the pixels that site content covers in with_site()
PIXELS = 40 * 60                                       # a frame's pixels
DRAW = "c040_d02"                                      # the key of plan_record's one draw
KEY = "c000_f0001"


def with_site(h: int = 40, w: int = 60) -> dict:
    """blocks() with site content: a material stack (class 11, instance 61, 5 m) over rows 14-25 and columns 24-35 in
    front of the wall, and a worker (class 12, instance 71, 7 m) over rows 12-27 and columns 44-51 in front of the
    slab. blocks() is the same frame without site content, with the wall and the slab drawn behind them."""
    f = blocks(h, w)
    for (rows, cols), cls, ident, d in ((SITE_STACK, 11, 61, 5.0), (SITE_WORKER, 12, 71, 7.0)):
        f["sem"][rows, cols], f["inst"][rows, cols], f["depth"][rows, cols] = cls, ident, d
    return f


def nosite_25d_meta(plan: dict, sha: str, key: str) -> dict:
    """sim25d_meta with what render25d --site without adds (M5 Task 28): "site": false and scene counts without a
    clutter triangle."""
    return {**sim25d_meta(plan, sha, key), "site": False,
            "scene": {"scene_id": "e5127354c1703815", "triangles": 19486,
                      "by_kind": {"body": 19484, "part": 0, "deck": 0, "prop": 0, "clutter": 0, "ground": 2}}}


def nosite_browser_meta(plan: str, sha: str, key: str) -> dict:
    """What the meta.json of a browser frame of a run without site content holds beside its plan key (M5 Task 29):
    replay with site false, and instances of which none has the kind 'clutter'."""
    return {"replay": {"table": plan, "table_sha256": sha, "kind": "plan", "row": 0, "plan_key": key, "site": False},
            "instances": [{"id": 20, "kind": "element", "role": "wall", "clutter_kind": None},
                          {"id": 30, "kind": "element", "role": "slab", "clutter_kind": None}]}


def nosite_record(draw: str = DRAW) -> str:
    """The path of a draw's no-site layer record, layers/nosite/<draw>/nosite.json (render_list.layer_paths)."""
    return C.posix(os.path.join(m5_paths.m5_folder("layers", "nosite", draw), "nosite.json"))


def m5_nosite_meta(plan: dict, sha: str, key: str, set_name: str) -> dict:
    """m5_meta of an M5 render without site content (M5 Task 26): the variant "nosite" and, in its layers' records,
    the record of its draw's no-site layer with its sha256."""
    return {**m5_meta(plan, sha, key, set_name), "variant": "nosite",
            "layers": {"raw": [{"record": nosite_record(), "record_sha256": "5" * 64}],
                       "records": {"nosite": {"path": nosite_record(), "sha256": "5" * 64}}}}


def nosite_world(io: MemIO, plan: dict, sha: str, key: str, frame: int, site=None, nosite=None,
                 m5: tuple = ("varied",)) -> None:
    """The renders of the plan frame key that a comparison without site content reads: with site content (site,
    with_site() when None) the 2.5-D render in sim25d, the browser frame of the dataset b1 and M5's frame in each set
    of m5; without it (nosite, blocks() when None), each with its proof, the 2.5-D render in sim25d_nosite, the
    browser frame of the dataset <plan>_nosite and M5's frame in each set's twin <set>_nosite."""
    site = with_site() if site is None else site
    nosite = blocks() if nosite is None else nosite
    name = plan["name"]
    put_sim25d(io, name, key, site, meta=sim25d_meta(plan, sha, key))
    put_sim25d(io, name, key, nosite, meta=nosite_25d_meta(plan, sha, key), place="sim25d_nosite")
    put_browser_config(io, "b1", name, sha)
    put_browser(io, "b1", 0, frame, key, site)
    put_browser_config(io, f"{name}_nosite", name, sha, site=False)
    put_browser(io, f"{name}_nosite", 0, frame, key, nosite, extra=nosite_browser_meta(name, sha, key))
    for set_name in m5:
        put_m5(io, name, set_name, key, site, m5_meta(plan, sha, key, set_name))
        put_m5(io, name, f"{set_name}_nosite", key, nosite, m5_nosite_meta(plan, sha, key, f"{set_name}_nosite"))


def nosite_case(io: MemIO, change=None, keys: tuple = (KEY,), m5_set: str | None = "varied") -> tuple:
    """(report, images) of compare_plan without site content over the plan frames keys, every render nosite_world's,
    after change(io, plan, sha) when given."""
    plan = plan_record([plan_frame(k) for k in keys])
    sha = put_plan(io, plan)
    for n, key in enumerate(keys):
        nosite_world(io, plan, sha, key, n)
    if change is not None:
        change(io, plan, sha)
    return C.compare_plan("p1", plan, sha, "b1", m5_set=m5_set, variant="nosite")


CLEAN_A = {"met": True, "class_pixels": 0, "value_pixels": 0, "site_values": 2, "values_left": []}
CLEAN_B = {"met": True, "outside": PIXELS - COVER, "class_differs": 0, "inst_differs": 0, "depth_differs": 0}


def test_m5_set_files_hold_the_six_colour_sets(mem):
    """M5_SET_FILES holds the six colour sets of design 5.12, each with rgb.jpg (hlg_cut's) and planes.npz, and the
    plain set stays readable with its rgb.png. load_isaac_m5 reads each from m5_paths' encoded folder, and a folder of
    an HLG set whose rgb.jpg is not cut yet is unfinished."""
    want = {s: ("rgb.jpg", "planes.npz") for s in (*LIGHT_SETS, *NOSITE_SETS)}
    assert C.M5_SET_FILES == {**want, "plain": ("rgb.png",)}
    f = blocks()
    for set_name in (*LIGHT_SETS, *NOSITE_SETS, "plain"):
        meta = {"plan_sha256": "0" * 64, "key": KEY, "set": set_name}
        folder = put_m5(mem, "p1", set_name, KEY, f, meta)
        got = C.load_isaac_m5("p1", set_name, KEY)
        same_labels(got, f)
        assert got["where"] == C.posix(folder) and got["meta"] == meta
        assert C.m5_encoded_folder("p1", set_name, KEY) == m5_paths.m5_folder("encoded", "p1", set_name, KEY)
        if set_name != "plain":
            put_m5(mem, "p1", set_name, "c000_f0002", f, dict(meta, key="c000_f0002"), skip=("rgb.jpg",))
            with pytest.raises(C.Missing, match=f"M5 {set_name}\\): no rgb.jpg"):
                C.load_isaac_m5("p1", set_name, "c000_f0002")
    assert [C.isaac_option(f"m5:{s}") for s in (*LIGHT_SETS, "plain")] == [*LIGHT_SETS, "plain"]


def test_the_loaders_read_the_renders_without_site_content(mem):
    """The 2.5-D renders without site content lie in <plan>/sim25d_nosite/ (render25d --site without), and the
    browser's run of plan P without site content is the dataset P_nosite (M5 Task 29); load_browser gives the frame's
    meta.json, which holds its proof."""
    f, g = with_site(), blocks()
    put_sim25d(mem, "p1", KEY, f)
    put_sim25d(mem, "p1", KEY, g, place="sim25d_nosite")
    assert C.VARIANTS == ("site", "nosite") == getattr(m5_paths, "VARIANTS", C.VARIANTS)
    assert C.sim25d_folder("p1", KEY) == C.sim25d_folder("p1", KEY, "site") == os.path.join(C.SAMEDATA_OUT, "p1",
                                                                                             "sim25d", KEY)
    assert C.sim25d_folder("p1", KEY, "nosite") == os.path.join(C.SAMEDATA_OUT, "p1", "sim25d_nosite", KEY)
    same_labels(C.load_sim25d("p1", KEY), f)
    got = C.load_sim25d("p1", KEY, "nosite")
    same_labels(got, g)
    assert got["where"] == C.posix(C.sim25d_folder("p1", KEY, "nosite"))
    put_sim25d(mem, "p1", "c000_f0002", g)                                 # a render with site content only
    with pytest.raises(C.Missing, match="sim25d_nosite"):
        C.load_sim25d("p1", "c000_f0002", "nosite")
    for bad in ("without", "Nosite", "", None, True):
        with pytest.raises(ValueError):
            C.sim25d_folder("p1", KEY, bad)
    assert C.nosite_dataset("p1") == "p1_nosite" and C.nosite_dataset("proto1213") == "proto1213_nosite"
    with pytest.raises(ValueError):
        C.nosite_dataset("../p1")
    extra = nosite_browser_meta("p1", "0" * 64, KEY)
    put_browser(mem, "p1_nosite", 0, 0, KEY, g, extra=extra)
    b = C.load_browser("p1_nosite", KEY)
    same_labels(b, g)
    assert b["meta"] == {"plan_key": KEY, "frame": 0, **extra}


def test_the_proof_of_a_25d_render_without_site_content():
    """A 2.5-D render without site content proves its variant in its meta.json: "site": false and scene counts with no
    clutter triangle (render25d --site without); a render that lacks either has no proof."""
    good = nosite_25d_meta(plan_record([plan_frame(KEY)]), "0" * 64, KEY)
    assert C.sim25d_proof(good) is None
    clutter = copy.deepcopy(good)
    clutter["scene"]["by_kind"]["clutter"] = 3
    for meta, words in (({k: v for k, v in good.items() if k != "site"}, ['no "site" field']),
                        ({**good, "site": True}, ['"site": true, not false']),
                        ({**good, "site": "false"}, ['"site": "false", not false']),
                        ({**good, "site": 0}, ['"site": 0, not false']),
                        (clutter, ["3 clutter triangles, not 0"]),
                        ({**good, "scene": {"by_kind": {"clutter": False}}}, ["no count of clutter triangles"]),
                        ({k: v for k, v in good.items() if k != "scene"}, ["no count of clutter triangles"]),
                        ({k: v for k, v in clutter.items() if k != "site"}, ['no "site" field', "3 clutter"])):
        problem = C.sim25d_proof(meta)
        assert problem is not None and all(w in problem for w in words), problem


def test_the_proof_of_a_browser_frame_without_site_content():
    """A browser frame without site content proves its variant by its dataset's config.json, which says "site": false
    at the top level, and its meta.json, whose replay.site is false and whose instances hold none of kind 'clutter'
    (M5 Task 29); a frame that lacks one of them has no proof."""
    config = {"version": 1, "replay": {"table": "p1", "sha256": "0" * 64, "kind": "plan"}, "site": False}
    meta = {"plan_key": KEY, "frame": 0, **nosite_browser_meta("p1", "0" * 64, KEY)}
    assert C.browser_proof(config, meta) is None
    assert C.browser_proof(config, {**meta, "instances": []}) is None     # a frame that shows no item at all
    stack = {"id": 61, "kind": "clutter", "clutter_kind": "material"}
    worker = {"id": 71, "kind": "clutter", "clutter_kind": "worker"}
    replay = meta["replay"]
    for cfg, m, words in (
            (None, meta, ["its dataset has no config.json"]),
            (["site"], meta, ["config.json is not a record"]),
            ({k: v for k, v in config.items() if k != "site"}, meta, ['config.json has no "site" field']),
            ({**config, "site": True}, meta, ['config.json says "site": true, not false']),
            ({**config, "site": 0}, meta, ['config.json says "site": 0, not false']),
            (config, {**meta, "replay": {**replay, "site": True}}, ["replay.site is true, not false"]),
            (config, {**meta, "replay": {k: v for k, v in replay.items() if k != "site"}}, ['no "site" field']),
            (config, {k: v for k, v in meta.items() if k != "replay"}, ["no replay record"]),
            (config, {**meta, "instances": meta["instances"] + [stack]},
             ["1 site item (instances of kind 'clutter': ids 61)"]),
            (config, {**meta, "instances": [worker, stack]}, ["2 site items", "ids 71, 61"]),
            (config, {k: v for k, v in meta.items() if k != "instances"}, ["no instances list"]),
            ({**config, "site": True}, {**meta, "instances": [worker]}, ['"site": true', "1 site item"]),
            (config, ["not", "a", "record"], ["meta.json is not a record"])):
        problem = C.browser_proof(cfg, m)
        assert problem is not None and all(w in problem for w in words), problem


def test_the_proof_of_an_isaac_render_without_site_content():
    """An M5 render without site content proves its variant in its meta.json: the variant "nosite" and, in
    layers.records.nosite, the record of its own draw's no-site layer with its sha256 (M5 Task 26); a render that
    lacks either has no proof."""
    good = m5_nosite_meta(plan_record([plan_frame(KEY)]), "0" * 64, KEY, "varied_nosite")
    assert C.isaac_proof(good, DRAW) is None
    record = good["layers"]["records"]["nosite"]

    def with_record(**change) -> dict:
        return {**good, "layers": {**good["layers"], "records": {"nosite": {**record, **change}}}}

    assert C.isaac_proof(with_record(path=nosite_record().replace("/", "\\")), DRAW) is None    # Windows separators
    for meta, draw, words in (
            ({k: v for k, v in good.items() if k != "variant"}, DRAW, ["names no variant"]),
            ({**good, "variant": "site"}, DRAW, ['names the variant "site", not "nosite"']),
            ({**good, "layers": [nosite_record()]}, DRAW, ["no record of the no-site layer (layers.records.nosite)"]),
            ({**good, "layers": {"raw": [], "records": {"people": record}}}, DRAW, ["no record of the no-site layer"]),
            (good, "c041_d00", ["is not the record of its draw c041_d00"]),
            (with_record(path=nosite_record("c041_d00")), DRAW, ["is not the record of its draw c040_d02"]),
            (with_record(path=nosite_record().replace("/nosite/", "/single/")), DRAW, ["not the record of its draw"]),
            (with_record(path=None), DRAW, ["not the record of its draw"]),
            (with_record(sha256="5" * 63), DRAW, ["not 64 hexadecimal digits"]),
            (with_record(sha256="X" * 64), DRAW, ["not 64 hexadecimal digits"]),
            ({**with_record(sha256=None), "variant": None}, DRAW, ["the variant null", "not 64 hexadecimal digits"])):
        problem = C.isaac_proof(meta, draw)
        assert problem is not None and all(w in problem for w in words), problem


@pytest.mark.parametrize("sim", ["sim25d", "browser", "isaac"])
def test_a_render_without_site_content_and_without_its_proof_is_invalid(mem, sim):
    """Each frame without site content needs recorded proof of its variant, else it is invalid: its pairs, its rules
    and its effect give the reason, the summaries list the frame as invalid, and so does the acceptance when the render
    is the 2.5-D's or the browser's. The renders here show no site content; only the proof is missing."""
    def drop_proof(io, plan, sha):
        if sim == "sim25d":                  # a render made with site content, written under the no-site name
            put_sim25d(io, "p1", KEY, blocks(), meta=sim25d_meta(plan, sha, KEY), place="sim25d_nosite")
        elif sim == "browser":               # a run that did not read its site parameter: the clutter stayed on
            put_browser(io, "p1_nosite", 0, 0, KEY, blocks(),
                        extra={"replay": {"table": "p1", "kind": "plan"}, "instances": [{"id": 61, "kind": "clutter"}]})
        else:
            put_m5(io, "p1", "varied_nosite", KEY, blocks(), m5_meta(plan, sha, KEY, "varied_nosite"))

    report, _ = nosite_case(mem, drop_proof)
    entry = report["frames"][0]
    reason = entry["outputs"][sim]["invalid"]
    assert "no proof that it has no site content" in reason
    for name, p in entry["pairs"].items():
        if sim in name.split("-"):
            assert p == {"invalid": [sim], "reason": reason}, name
        else:
            assert p["class_agree"] == 1.0, name
    assert entry["site_rules"][sim] == entry["effect"][sim] == {"invalid": ["nosite"], "reason": reason}
    assert report["site_rules"][sim] == {"frames": 0, "a_failed": [], "b_failed": [], "missing": [], "invalid": [KEY],
                                         "met": False}
    assert report["effect"][sim]["frames"] == 0 and report["effect"][sim]["share"] is None
    for other in set(C.SIMS) - {sim}:
        assert report["site_rules"][other]["met"] is True and entry["effect"][other]["changed"] == COVER
    assert report["acceptance"]["invalid"] == ([] if sim == "isaac" else [KEY])
    assert report["acceptance"]["met"] is (sim == "isaac")
    assert "The render without site content cannot be checked" in C.page_html(report)


@pytest.mark.parametrize("case", ["sim25d", "browser_config", "browser_frame", "isaac"])
def test_a_render_with_site_content_that_records_the_nosite_variant_is_no_reference(mem, case):
    """The rules and the effect check each render without site content against the same simulator's render of the
    frame with site content; a render that records the variant without site content cannot stand for it."""
    def mark(io, plan, sha):
        if case == "sim25d":
            put_sim25d(io, "p1", KEY, with_site(), meta={**sim25d_meta(plan, sha, KEY), "site": False})
        elif case == "browser_config":
            put_browser_config(io, "b1", "p1", sha, site=False)
        elif case == "browser_frame":
            put_browser(io, "b1", 0, 0, KEY, with_site(), extra={"replay": {"table": "p1", "site": False}})
        else:
            put_m5(io, "p1", "varied", KEY, with_site(), {**m5_meta(plan, sha, KEY, "varied"), "variant": "nosite"})

    report, _ = nosite_case(mem, mark)
    sim = case.split("_")[0]
    entry = report["frames"][0]
    reason = entry["with_site"][sim]["invalid"]
    assert "cannot stand for the frame with site content" in reason
    assert entry["site_rules"][sim] == entry["effect"][sim] == {"invalid": ["site"], "reason": reason}
    assert report["site_rules"][sim]["invalid"] == [KEY] and report["site_rules"][sim]["met"] is False
    assert all(p["class_agree"] == 1.0 for p in entry["pairs"].values())    # the renders without site content agree
    assert report["acceptance"]["met"] is True
    assert "The render with site content cannot be checked" in C.page_html(report)


def test_rule_a_needs_no_site_class_and_no_site_instance_value():
    """Rule (a) of design 5.12: a render without site content holds no pixel of class 11 or 12 and no site instance
    value, the instance value of a pixel of class 11 or 12 in its frame's render with site content (0 left out)."""
    site = with_site()
    assert C.rule_a(site, blocks()) == CLEAN_A
    worker = blocks()
    worker["sem"][31:34, 2:6] = 12                     # a worker's class left on the ground, without its value
    assert C.rule_a(site, worker) == {**CLEAN_A, "met": False, "class_pixels": 12}
    stack = blocks()
    stack["inst"][15:18, 25:30] = 61                   # the material stack's value left on the wall's class
    assert C.rule_a(site, stack) == {**CLEAN_A, "met": False, "value_pixels": 15, "values_left": [61]}
    both = blocks()
    both["sem"][SITE_WORKER], both["inst"][SITE_WORKER] = 12, 71
    assert C.rule_a(site, both) == {**CLEAN_A, "met": False, "class_pixels": 128, "value_pixels": 128,
                                    "values_left": [71]}
    unvalued = with_site()
    unvalued["inst"][SITE_STACK] = 0                   # site pixels without an instance value give no site value
    assert C.rule_a(unvalued, blocks()) == {**CLEAN_A, "site_values": 1}
    assert C.rule_a(blocks(), blocks()) == {**CLEAN_A, "site_values": 0}   # a frame that shows no site content
    as_png = {k: v for k, v in site.items()}
    as_png["depth"] = as_png_depth(site)                # decoded depth.png maps give the same
    assert C.rule_a(as_png, {**blocks(), "depth": as_png_depth(blocks())}) == CLEAN_A
    with pytest.raises(ValueError):
        C.rule_a(site, blocks(40, 61))


def test_rule_b_needs_equal_class_instance_and_depth_outside_site_content():
    """Rule (b) of design 5.12: outside the pixels of class 11 or 12 in the render with site content, the class, the
    instance value and the depth of the render without it equal that render's exactly; inside them anything goes."""
    site = with_site()
    assert C.rule_b(site, blocks()) == CLEAN_B
    behind = blocks()
    behind["sem"][SITE_STACK], behind["inst"][SITE_STACK], behind["depth"][SITE_STACK] = 0, 0, 30.0
    assert C.rule_b(site, behind) == CLEAN_B           # whatever lies behind the removed items
    for name, value, field in (("sem", 5, "class_differs"), ("inst", 99, "inst_differs"),
                               ("depth", 4.001, "depth_differs")):
        g = blocks()
        g[name][20:24, 2:7] = value                    # 20 pixels of the column, outside site content
        # the user's decision of 14 Dec 2026: class and depth decide, instances are reported
        assert C.rule_b(site, g) == {**CLEAN_B, "met": field == "inst_differs", field: 20}, name
    mm = {**blocks(), "depth": as_png_depth(blocks())}
    mm["depth"][31:33, 2:7] += 1                       # one millimetre in a decoded depth.png
    assert C.rule_b({**site, "depth": as_png_depth(site)}, mm) == {**CLEAN_B, "met": False, "depth_differs": 10}
    sky = blocks()
    sky["depth"][2:4, 2:7] = 9.0                       # a depth where the sky had none
    assert C.rule_b(site, sky) == {**CLEAN_B, "met": False, "depth_differs": 10}
    assert C.rule_b(blocks(), blocks()) == {**CLEAN_B, "outside": PIXELS}
    with pytest.raises(ValueError):
        C.rule_b(site, blocks(41, 60))


def test_the_effect_is_the_share_of_pixels_whose_class_or_depth_changes():
    """The effect of site content on a simulator's render of a frame: the share of its pixels whose class or depth
    differs between the renders with and without site content, each pixel counted once."""
    site = with_site()
    share = COVER / PIXELS
    assert C.site_effect(site, blocks()) == {"pixels": PIXELS, "site_pixels": COVER, "site_share": share,
                                             "class_changed": COVER, "depth_changed": COVER, "changed": COVER,
                                             "share": share}
    g = blocks()
    g["depth"][31:33, 2:7] = 3.5                       # 10 ground pixels whose depth alone changes
    g["sem"][34:36, 2:7] = 2                           # 10 ground pixels whose class alone changes
    g["inst"][36:38, 2:7] = 5                          # 10 ground pixels whose instance value alone changes
    e = C.site_effect(site, g)
    assert (e["class_changed"], e["depth_changed"], e["changed"]) == (COVER + 10, COVER + 10, COVER + 20)
    assert e["share"] == (COVER + 20) / PIXELS and type(e["share"]) is float and type(e["changed"]) is int
    assert C.site_effect(blocks(), blocks()) == {"pixels": PIXELS, "site_pixels": 0, "site_share": 0.0,
                                                 "class_changed": 0, "depth_changed": 0, "changed": 0, "share": 0.0}
    with pytest.raises(ValueError):
        C.site_effect(site, blocks(40, 61))


def test_the_effect_report_gives_the_share_per_frame_and_simulator(mem):
    """The effect report gives, per frame and simulator, the share of pixels whose class or depth changes with site
    content, and per simulator its summary over every frame and over the frames that show site content."""
    plan = plan_record([plan_frame(KEY), plan_frame("c000_f0002")])
    sha = put_plan(mem, plan)
    nosite_world(mem, plan, sha, KEY, 0)
    nosite_world(mem, plan, sha, "c000_f0002", 1, site=blocks())          # a frame that shows no site content
    report, _ = C.compare_plan("p1", plan, sha, "b1", m5_set="varied", variant="nosite")
    first, second = report["frames"]
    share = COVER / PIXELS
    for sim in C.SIMS:
        assert first["effect"][sim] == {"pixels": PIXELS, "site_pixels": COVER, "site_share": share,
                                        "class_changed": COVER, "depth_changed": COVER, "changed": COVER,
                                        "share": share}
        assert second["effect"][sim] == {"pixels": PIXELS, "site_pixels": 0, "site_share": 0.0, "class_changed": 0,
                                         "depth_changed": 0, "changed": 0, "share": 0.0}
        assert report["effect"][sim] == {"frames": 2, "share": {"min": 0.0, "median": share / 2, "max": share},
                                         "frames_with_site": 1,
                                         "share_with_site": {"min": share, "median": share, "max": share}}
        assert first["site_rules"][sim] == {"a": CLEAN_A, "b": CLEAN_B}
        assert second["site_rules"][sim] == {"a": {**CLEAN_A, "site_values": 0}, "b": {**CLEAN_B, "outside": PIXELS}}
    assert "class or depth" in report["rules"]["effect"]
    page = C.page_html(report)
    assert "<h2>Effect of site content</h2>" in page and f"<td>{COVER}</td><td>{C._share(share)}</td>" in page


def test_rules_a_and_b_are_reported_per_frame_and_simulator(mem):
    """compare_plan without site content reports rules (a) and (b) per frame and simulator against the renders with
    site content, with their summary per simulator: the browser frame that keeps its worker fails rule (a) and the
    2.5-D render whose ground moved fails rule (b), each in its own frame and simulator only. Rule (c), the acceptance
    of 0.99, applies unchanged to the renders without site content."""
    def change(io, plan, sha):
        moved = blocks()
        moved["depth"][31:33, 2:7] = 3.5               # 10 ground pixels, 0.5 m further
        put_sim25d(io, "p1", KEY, moved, meta=nosite_25d_meta(plan, sha, KEY), place="sim25d_nosite")
        kept = blocks()
        kept["sem"][SITE_WORKER], kept["inst"][SITE_WORKER], kept["depth"][SITE_WORKER] = 12, 71, 7.0
        put_browser(io, "p1_nosite", 0, 1, "c000_f0002", kept, extra=nosite_browser_meta("p1", sha, "c000_f0002"))

    report, _ = nosite_case(mem, change, keys=(KEY, "c000_f0002"))
    first, second = report["frames"]
    assert first["site_rules"]["sim25d"] == {"a": CLEAN_A, "b": {**CLEAN_B, "met": False, "depth_differs": 10}}
    assert second["site_rules"]["browser"] == {"a": {**CLEAN_A, "met": False, "class_pixels": 128,
                                                     "value_pixels": 128, "values_left": [71]}, "b": CLEAN_B}
    for entry, sim in ((first, "browser"), (first, "isaac"), (second, "sim25d"), (second, "isaac")):
        assert entry["site_rules"][sim] == {"a": CLEAN_A, "b": CLEAN_B}, (entry["key"], sim)
    s = report["site_rules"]
    assert s["sim25d"] == {"frames": 2, "a_failed": [], "b_failed": [KEY], "missing": [], "invalid": [], "met": False}
    assert s["browser"] == {"frames": 2, "a_failed": ["c000_f0002"], "b_failed": [], "missing": [], "invalid": [],
                            "met": False}
    assert s["isaac"] == {"frames": 2, "a_failed": [], "b_failed": [], "missing": [], "invalid": [], "met": True}
    acc = report["acceptance"]
    assert acc["below"] == ["c000_f0002"] and acc["missing"] == acc["invalid"] == [] and acc["met"] is False
    assert second["pairs"]["browser-sim25d"]["class_agree"] < 0.99
    plan, sha = C.read_plan("p1")
    default = C.compare_plan("p1", plan, sha, "b1", m5_set="varied")[0]["acceptance"]
    assert {k: acc[k] for k in ("pair", "min_class_agree", "rule", "frames")} == {
        k: default[k] for k in ("pair", "min_class_agree", "rule", "frames")} and default["met"] is True
    for word in ("rule (a)", "rule (b)", "class 11 or 12"):
        assert word in report["rules"]["site_rule_a"] + report["rules"]["site_rule_b"]
    page = C.page_html(report)
    assert "<h2>Rules (a) and (b)</h2>" in page
    assert "not met: 128 pixels of class 11 or 12 and 128 with a site instance value" in page
    assert ("not met: outside site content the class differs in 0, the instance value in 0 and the depth in 10 "
            "pixels") in page


def test_without_an_m5_set_isaacs_renders_without_site_content_are_missing(monkeypatch):
    """Without an M5 render set the comparison without site content has no Isaac render, since M3's encoded frames and
    M4's tour runs hold site content: Isaac is reported missing in every frame, its rules and effect too, and neither
    M3's frames, M4's runs nor M5's are read."""
    io = RecordingIO()
    monkeypatch.setattr(C, "IO", io)
    keys = (KEY, "drone_x-0002")
    plan = plan_record([plan_frame(KEY), plan_frame("drone_x-0002", source="tour", kind="drone", storey=None,
                                                    pose=dict(POSE))])
    sha = put_plan(io, plan)
    for n, key in enumerate(keys):
        nosite_world(io, plan, sha, key, n)
    put_m3(io, KEY, with_site())
    put_tour_flat(io, "carryover", "drone_x", "hold", 2, with_site())
    io.seen.clear()
    report, images = C.compare_plan("p1", plan, sha, "b1", variant="nosite")
    for entry in report["frames"]:
        reason = entry["outputs"]["isaac"]["missing"]
        assert "M5" in reason and entry["with_site"]["isaac"] == {"missing": reason}
        assert entry["site_rules"]["isaac"] == entry["effect"]["isaac"] == {"missing": ["site", "nosite"]}
        assert entry["site_rules"]["sim25d"] == entry["site_rules"]["browser"] == {"a": CLEAN_A, "b": CLEAN_B}
        assert entry["pairs"]["browser-isaac"] == {"missing": ["isaac"]}
    assert report["site_rules"]["isaac"]["missing"] == list(keys) and report["site_rules"]["isaac"]["met"] is False
    assert report["acceptance"]["met"] is True and report["isaac_set"] is None and report["variant"] == "nosite"
    assert not [p for p in io.seen if any(C._under(C._form(p), r) for r in (C.M3_ENCODED, C.TOUR_RUNS, C.M5_ENCODED))]
    assert report["browser_dataset"] == "p1_nosite"
    assert report["sources"] == {"sim25d": C.posix(os.path.join(C.SAMEDATA_OUT, "p1", "sim25d_nosite")),
                                 "browser": C.posix(C.browser_folder("p1_nosite"))}
    assert report["with_site"] == {"browser_dataset": "b1", "isaac_set": None,
                                   "sources": {"sim25d": C.posix(os.path.join(C.SAMEDATA_OUT, "p1", "sim25d")),
                                               "browser": C.posix(C.browser_folder("b1"))}}
    assert set(images) == {f"img/{k}_{s}_{t}.jpg" for k in keys for s in ("sim25d", "browser") for t in ("rgb", "cls")}
    assert "No render with site content or without site content" in C.page_html(report)


def test_the_comparison_without_the_option_is_unchanged(monkeypatch):
    """Without the variant, or with variant 'site', compare_plan compares the renders with site content as before:
    the same report, with no key of the comparison without site content, nothing read of the renders without it
    (sim25d_nosite, <plan>_nosite, <set>_nosite) and no browser config.json read, and the page as before."""
    io = RecordingIO()
    monkeypatch.setattr(C, "IO", io)
    plan = plan_record([plan_frame(KEY), plan_frame("c000_f0002", storey=2)])
    sha = put_plan(io, plan)
    for n, key in enumerate((KEY, "c000_f0002")):
        nosite_world(io, plan, sha, key, n)
        put_m3(io, key, with_site())
    for m5_set in (None, "varied"):
        io.seen.clear()
        report, images = C.compare_plan("p1", plan, sha, "b1", m5_set=m5_set)
        seen = list(io.seen)
        same, _ = C.compare_plan("p1", plan, sha, "b1", m5_set=m5_set, variant="site")
        assert {**same, "time": report["time"]} == report
        assert set(report) == {"format", "plan", "plan_sha256", "plan_dataset", "browser_dataset", "isaac_set", "time",
                               "sources", "rules", "frames", "summary", "acceptance", "code", "versions"}
        assert set(report["rules"]) == {"kept", "class_agree", "class_agree_without_site", "inst_found",
                                        "depth_median_mm", "checks", "sim25d", "pairs", "page"}
        for entry in report["frames"]:
            assert set(entry) == {"key", "source", "kind", "camera_storey", "on_page", "outputs", "pairs"} | (
                {"images"} if entry["on_page"] else set())
            assert entry["outputs"]["sim25d"]["where"] == C.posix(C.sim25d_folder("p1", entry["key"]))
            assert all(p["class_agree"] == 1.0 for p in entry["pairs"].values())
            assert all(set(o) <= {"where", "notes", "label_rule", "code"} for o in entry["outputs"].values())
        assert report["isaac_set"] == m5_set and report["browser_dataset"] == "b1"
        assert seen and not [p for p in seen if "nosite" in p.lower() or p.endswith("config.json")]
        assert report["acceptance"]["met"] is True and len(images) == 6
        page = C.page_html(report)
        assert "<title>Same data in three simulators: plan p1</title>" in page
        assert "<h1>Same data in three simulators</h1>" in page
        assert "Rules (a) and (b)" not in page and "Effect of site content" not in page and "Rule (a)" not in page


def test_compare_folders_of_the_variant_without_site_content(mem):
    """compare-nosite/ holds the comparison without site content and without an M5 set, compare-m5-<set>_nosite/ the
    one with M5's set <set> (read from its twin <set>_nosite); a set without site content is named by its set and the
    variant, and the plain set has no twin. The write guard takes these folders and no other."""
    root = os.path.join(C.SAMEDATA_OUT, "p1")
    assert C.compare_folder("p1") == C.compare_folder("p1", None, "site") == os.path.join(root, "compare")
    assert C.compare_folder("p1", variant="nosite") == os.path.join(root, "compare-nosite")
    for s in (*LIGHT_SETS, "plain"):
        assert C.compare_folder("p1", s) == os.path.join(root, f"compare-m5-{s}")
    for s in LIGHT_SETS:
        assert C.compare_folder("p1", s, "nosite") == os.path.join(root, f"compare-m5-{s}_nosite")
        assert C.check_write(os.path.join(root, f"compare-m5-{s}_nosite", "img", f"{KEY}_isaac_rgb.jpg"))
    assert C.check_write(os.path.join(root, "compare-nosite", "report.json"))
    plan = plan_record([plan_frame(KEY)])
    for m5_set, variant in ((None, "without"), (None, None), ("plain", "nosite"), ("varied_nosite", "site"),
                            ("varied_nosite", "nosite"), ("bright", "nosite")):
        with pytest.raises(ValueError):
            C.compare_folder("p1", m5_set, variant)
        with pytest.raises(ValueError):
            C.compare_plan("p1", plan, "0" * 64, "b1", m5_set, variant)
    for name in ("compare-m5-plain_nosite", "compare-nosite2", "compare_nosite", "compare-m5-nosite", "compare-site"):
        with pytest.raises(PermissionError):
            C.check_write(os.path.join(root, name, "report.json"))


def test_main_without_site_content_writes_compare_nosite_and_a_folder_per_set(mem, capsys):
    """--variant nosite writes compare-nosite/, and with --isaac m5:<set> compare-m5-<set>_nosite/, each new, with
    report.json, page.html and img/; the report names the variant, the renders with site content it checks against,
    and the rules and the effect, which main prints."""
    import json
    plan = plan_record([plan_frame(KEY)])
    sha = put_plan(mem, plan)
    nosite_world(mem, plan, sha, KEY, 0, m5=LIGHT_SETS)
    assert C.main(["--plan", "p1", "--dataset", "b1", "--variant", "nosite"]) == 0
    printed = capsys.readouterr().out
    assert "rules (a) and (b), 2.5-D: met" in printed and "rules (a) and (b), Isaac: not met" in printed
    assert f"effect of site content, Browser: 1 frames, share median {C._share(COVER / PIXELS)}" in printed
    for s in LIGHT_SETS:
        assert C.main(["--plan", "p1", "--dataset", "b1", "--variant", "nosite", "--isaac", f"m5:{s}"]) == 0
        assert f"M5's {s}_nosite render set" in capsys.readouterr().out
    root = os.path.join(C.SAMEDATA_OUT, "p1")
    assert mem.listdir(root) == ["compare-m5-even_nosite", "compare-m5-single_nosite", "compare-m5-varied_nosite",
                                 "compare-nosite", "sim25d", "sim25d_nosite"]
    report = json.loads(mem.read_bytes(os.path.join(root, "compare-nosite", "report.json")))
    assert report["variant"] == "nosite" and report["isaac_set"] is None and report["browser_dataset"] == "p1_nosite"
    assert report["with_site"]["browser_dataset"] == "b1" and report["with_site"]["isaac_set"] is None
    assert report["site_rules"]["sim25d"]["met"] and report["site_rules"]["browser"]["met"]
    assert report["acceptance"]["met"] is True
    for s in LIGHT_SETS:
        folder = os.path.join(root, f"compare-m5-{s}_nosite")
        r = json.loads(mem.read_bytes(os.path.join(folder, "report.json")))
        assert r["isaac_set"] == f"{s}_nosite" and r["with_site"]["isaac_set"] == s
        assert r["sources"]["isaac_m5"] == C.posix(m5_paths.m5_folder("encoded", "p1", f"{s}_nosite"))
        assert r["with_site"]["sources"]["isaac_m5"] == C.posix(m5_paths.m5_folder("encoded", "p1", s))
        entry = r["frames"][0]
        assert entry["outputs"]["isaac"]["where"] == C.posix(m5_paths.m5_folder("encoded", "p1", f"{s}_nosite", KEY))
        assert entry["outputs"]["isaac"]["nosite_record"] == {"path": nosite_record(), "sha256": "5" * 64}
        assert entry["with_site"]["isaac"]["where"] == C.posix(m5_paths.m5_folder("encoded", "p1", s, KEY))
        assert all(r["site_rules"][sim]["met"] for sim in C.SIMS) and r["acceptance"]["met"] is True
        page = mem.read_bytes(os.path.join(folder, "page.html")).decode("utf-8")
        assert "<h1>Same data in three simulators without site content</h1>" in page and "\r" not in page
        assert f"M5's {s}_nosite render set" in page
        assert len([p for p in mem.files if p.startswith(mem.norm(folder) + os.sep)]) == 8


@pytest.mark.parametrize("case,said", [
    ("nosite_set", "--variant nosite --isaac m5:varied"),
    ("nosite_set_and_variant", "--variant nosite --isaac m5:varied"),
    ("plain", "plain has no twin without site content"), ("variant", "invalid choice: 'without'"),
    ("nosite_dataset", "--dataset names p1_nosite"), ("other_plan", "the browser dataset p1_nosite was made from"),
    ("existing", "compare-nosite exists already")])
def test_main_refuses_what_the_comparison_without_site_content_cannot_take(mem, capsys, case, said):
    """main refuses, before anything is written and each with its own message: a set without site content given to
    --isaac (its set and the variant name it), the plain set without site content, a variant outside VARIANTS, the
    browser's run without site content given as the dataset with it, a run without site content made from another
    plan and an existing folder."""
    plan = plan_record([plan_frame(KEY)])
    sha = put_plan(mem, plan)
    nosite_world(mem, plan, sha, KEY, 0)
    argv = ["--plan", "p1", "--dataset", "b1", "--variant", "nosite"]
    if case == "nosite_set":
        argv = ["--plan", "p1", "--dataset", "b1", "--isaac", "m5:varied_nosite"]
    elif case == "nosite_set_and_variant":
        argv += ["--isaac", "m5:varied_nosite"]
    elif case == "plain":
        argv += ["--isaac", "m5:plain"]
    elif case == "variant":
        argv[-1] = "without"
    elif case == "nosite_dataset":
        argv[3] = "p1_nosite"
    elif case == "other_plan":
        put_browser_config(mem, "p1_nosite", "p1", "1" * 64, site=False)
    else:
        mem.make_parents(os.path.join(C.SAMEDATA_OUT, "p1", "compare-nosite"))
    files, dirs = dict(mem.files), set(mem.dirs)
    with pytest.raises(SystemExit) as stop:
        C.main(argv)
    assert mem.files == files and mem.dirs == dirs
    message = f"{stop.value.code} {capsys.readouterr().err}"       # main's own message, or argparse's on stderr
    assert said in message, message
