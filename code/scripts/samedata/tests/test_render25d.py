"""Plan Task 4: the 2.5-D copy's style and command line (scripts/samedata/sim25d/style25d.py and render25d.py).

The parity test renders two gercekci-v2 frames whose camera does not stand on storey 2 and compares their classes
with the dataset's own sem.png, read through the frame records of frame_ref.select_draws (arrays only). Files are
written only into pytest's tmp_path (plan.PLANS_DIR and plan.OUT_ROOT point there).
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_SAMEDATA, os.path.join(_SAMEDATA, "sim25d")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plan as PL  # noqa: E402
import render25d as R25  # noqa: E402
import kernel25d as K25  # noqa: E402
import scene25d as S25  # noqa: E402
import style25d as ST  # noqa: E402
import encode  # noqa: E402
import frame_ref  # noqa: E402
import labels  # noqa: E402
import look  # noqa: E402
import paths  # noqa: E402

DATASET = "gercekci-v2"
PARITY_KEYS = ["c000_f0001", "c029_f0016"]     # fixed before any render: camera storeys 3 and 4 (never 2)
PARITY_MIN = 0.99                              # the plan's acceptance, fixed before any result
SITE_KEY = PARITY_KEYS[1]                      # its draw has site items (test_scene25d's RICH frame)
SITE_CLASSES = [labels.CODE["material"], labels.CODE["worker"]]


@functools.lru_cache(maxsize=1)
def parity_plan() -> dict:
    return PL.build_plan("r1", DATASET, PARITY_KEYS, [])


def test_shade_is_flat_lambert_with_ambient():
    cls = np.array([[labels.CODE["column"], labels.CODE["slab"], 255],
                    [labels.CODE["panel"], labels.CODE["prop"], labels.CODE["ground"]]], np.uint8)
    up, down = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
    normal = np.array([[up, down, (0, 0, 0)], [up, up, up]], np.float32)
    rgb = ST.shade({"cls": cls, "normal": normal}, 90.0, 0.0)                # the sun straight above
    assert rgb.dtype == np.uint8 and rgb.shape == (2, 3, 3)
    pal = ST.palette()
    assert np.array_equal(rgb[0, 0], np.rint(255 * pal[labels.CODE["column"]]).astype(np.uint8))
    assert np.array_equal(rgb[0, 1], np.rint(255 * pal[labels.CODE["slab"]] * ST.AMBIENT).astype(np.uint8))
    assert np.array_equal(rgb[0, 2], [ST.SKY_GREY] * 3)
    assert np.array_equal(rgb[1, 0], np.rint(255 * pal[labels.CODE["panel"]]).astype(np.uint8))
    el, az = 30.0, 120.0
    sun = look.sun_direction(el, az)
    side = np.array([[sun[0], sun[1], 0.0]]) / math.hypot(sun[0], sun[1])
    got = ST.shade({"cls": np.array([[labels.CODE["wall"]]], np.uint8),
                    "normal": side.reshape(1, 1, 3).astype(np.float32)}, el, az)
    sh = ST.AMBIENT + (1 - ST.AMBIENT) * math.cos(math.radians(el))
    assert np.array_equal(got[0, 0], np.rint(255 * pal[labels.CODE["wall"]] * sh).astype(np.uint8))
    assert ST.AMBIENT == 0.6 and ST.SKY_GREY == 245                          # the plain arm's constants
    assert len({tuple(c) for c in pal[:len(labels.CLASSES)]}) >= 8


def synthetic(h=6, w=5) -> dict:
    rng = np.random.default_rng(1)
    depth = rng.uniform(0.1, 80.0, (h, w)).astype(np.float32)
    depth[0, 0], depth[0, 1], depth[0, 2] = np.inf, 0.0, 70.0
    return {"rgb": rng.integers(0, 256, (h, w, 3)).astype(np.uint8),
            "sem": rng.integers(0, 13, (h, w)).astype(np.uint8),
            "inst": rng.integers(0, 65536, (h, w)).astype(np.uint16), "depth": depth}


def test_outputs_use_isaacs_encodings(tmp_path):
    rendered = synthetic()
    key_dir = tmp_path / "k"
    key_dir.mkdir()
    hashes = R25.write_key(str(key_dir), rendered, {"key": "k"})
    names = sorted(os.listdir(key_dir))
    assert names == ["depth.png", "inst.png", "meta.json", "rgb.png", "sem.png"]
    read = {n: (key_dir / n).read_bytes() for n in names}
    assert hashes == {n: hashlib.sha256(read[n]).hexdigest() for n in R25.IMAGE_FILES}
    sem, inst = encode.decode_png(read["sem.png"], "sem"), encode.decode_png(read["inst.png"], "inst")
    assert sem.dtype == np.uint8 and np.array_equal(sem, rendered["sem"])
    assert inst.dtype == np.uint16 and np.array_equal(inst, rendered["inst"])
    depth = encode.decode_png(read["depth.png"], "depth")
    assert depth.dtype == np.uint16 and np.array_equal(depth, encode.encode_depth(rendered["depth"]))
    assert depth[0, 0] == 0 and depth[0, 1] == 0 and depth[0, 2] == 65535
    bgr = encode.decode_png(read["rgb.png"], "rgb")
    assert np.array_equal(bgr[..., ::-1], rendered["rgb"])                   # rgb.png holds BGR, as cv2 writes
    assert all(encode.png_bytes(a) == read[n] for n, a in (("sem.png", rendered["sem"]),
                                                           ("inst.png", rendered["inst"])))
    meta = json.loads(read["meta.json"])
    assert b"\r" not in read["meta.json"] and meta["key"] == "k" and meta["files"] == hashes
    with pytest.raises(FileExistsError):
        R25.write_key(str(key_dir), rendered, {"key": "k"})


def test_existing_key_folder_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, "PLANS_DIR", str(tmp_path / "plans"))
    monkeypatch.setattr(PL, "OUT_ROOT", str(tmp_path / "out"))
    p = parity_plan()
    PL.write_plan(p)
    assert R25.main(["--plan", "r1", "--keys", PARITY_KEYS[0]]) == 0
    root = tmp_path / "out" / "r1" / "sim25d"
    key_dir = root / PARITY_KEYS[0]
    assert sorted(os.listdir(key_dir)) == ["depth.png", "inst.png", "meta.json", "rgb.png", "sem.png"]
    meta = json.loads((key_dir / "meta.json").read_bytes())
    assert meta["plan"] == "r1" and meta["key"] == PARITY_KEYS[0] and meta["simulator"] == "sim25d"
    assert meta["plan_sha256"] == hashlib.sha256((tmp_path / "plans" / "r1.json").read_bytes()).hexdigest()
    assert meta["frame"] == next(f for f in p["frames"] if f["key"] == PARITY_KEYS[0])
    assert meta["files"] == {n: hashlib.sha256((key_dir / n).read_bytes()).hexdigest() for n in R25.IMAGE_FILES}
    before = {n: (key_dir / n).read_bytes() for n in os.listdir(key_dir)}

    def no_render(*args, **kwargs):
        raise AssertionError("rendered before every key folder was checked")

    monkeypatch.setattr(R25, "render_frame", no_render)
    with pytest.raises(SystemExit, match=PARITY_KEYS[0]):
        R25.main(["--plan", "r1"])
    assert sorted(os.listdir(root)) == [PARITY_KEYS[0]]                      # the other key was not begun
    assert {n: (key_dir / n).read_bytes() for n in os.listdir(key_dir)} == before
    with pytest.raises(SystemExit, match="c999_f9999"):
        R25.main(["--plan", "r1", "--keys", "c999_f9999"])


def test_wrong_draw_states_stop_main_before_any_render(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, "PLANS_DIR", str(tmp_path / "plans"))
    monkeypatch.setattr(PL, "OUT_ROOT", str(tmp_path / "out"))
    p = json.loads(json.dumps(parity_plan()))
    p["name"] = "r2"
    assert p["draws"][1]["key"] == "c029_d03" and p["draws"][1]["storeys"][3]["state"] == "stripping"
    p["draws"][1]["storeys"][3]["state"] = "concrete"      # the draw's requested states give stripping there
    PL.write_plan(p)

    def no_render(*args, **kwargs):
        raise AssertionError("rendered although a draw's states are not its storey records'")

    monkeypatch.setattr(R25, "render_frame", no_render)
    with pytest.raises(SystemExit, match="states"):
        R25.main(["--plan", "r2"])
    assert not (tmp_path / "out" / "r2" / "sim25d").exists()


def write_parity_plan(tmp_path, monkeypatch) -> dict:
    """The plan r1 of parity_plan, written into tmp_path/plans; plan.OUT_ROOT points at tmp_path/out."""
    monkeypatch.setattr(PL, "PLANS_DIR", str(tmp_path / "plans"))
    monkeypatch.setattr(PL, "OUT_ROOT", str(tmp_path / "out"))
    p = parity_plan()
    PL.write_plan(p)
    return p


def test_plan_help_invites_no_path_outside_the_plans_folder(capsys):
    with pytest.raises(SystemExit) as stop:
        R25.parse_args(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert stop.value.code == 0 and "work/out/samedata/plans" in out and "a path elsewhere is refused" in out


def test_rule_defaults_to_kernel25ds_default_read_at_call_time(monkeypatch):
    assert R25.parse_args(["--plan", "r1"]).rule == K25.DEFAULT_RULE
    other = next(r for r in K25.RULES if r != K25.DEFAULT_RULE)
    monkeypatch.setattr(K25, "DEFAULT_RULE", other)
    assert R25.parse_args(["--plan", "r1"]).rule == other


@pytest.mark.parametrize("rule", K25.RULES)
def test_meta_names_the_label_rule_and_its_text(tmp_path, monkeypatch, rule):
    write_parity_plan(tmp_path, monkeypatch)
    assert R25.main(["--plan", "r1", "--keys", PARITY_KEYS[0], "--rule", rule]) == 0
    meta = json.loads((tmp_path / "out" / "r1" / "sim25d" / PARITY_KEYS[0] / "meta.json").read_bytes())
    assert meta["labels"] == {"rule": rule, "tie_m": K25.TIE_M, "text": R25.RULE_TEXTS[rule]}
    assert set(R25.RULE_TEXTS) == set(K25.RULES) and len(set(R25.RULE_TEXTS.values())) == len(K25.RULES)
    text = meta["labels"]["text"]
    assert text.endswith(".") and "\n" not in text
    assert ("M4" in text) == (rule == "m4")                 # the default rule is spec 5.2's window, not the M4 rule
    source = {"window": "spec 5.2", "m4": "scripts/isaac/tie_rule.py"}[rule]
    assert source in text and source in K25.__doc__


def test_rule_m4_labels_equal_the_kernels_m4_cast(tmp_path, monkeypatch):
    p = write_parity_plan(tmp_path, monkeypatch)
    key = PARITY_KEYS[0]
    assert R25.main(["--plan", "r1", "--keys", key, "--rule", "m4"]) == 0
    key_dir = tmp_path / "out" / "r1" / "sim25d" / key
    sem = encode.decode_png((key_dir / "sem.png").read_bytes(), "sem")
    inst = encode.decode_png((key_dir / "inst.png").read_bytes(), "inst")
    frame = next(f for f in p["frames"] if f["key"] == key)
    tris = R25.draw_tris(p["draws"][frame["draw"]])
    R, C = R25.camera_of(frame["pose"])
    m4 = K25.cast(tris, R, C, rule="m4")
    assert np.array_equal(sem, m4["cls"]) and np.array_equal(inst, m4["inst"])
    window = K25.cast(tris, R, C, rule="window")
    assert not np.array_equal(inst, window["inst"])         # the frame tells the two rules apart


def test_unknown_rule_is_refused_before_anything_is_written(tmp_path, monkeypatch, capsys):
    write_parity_plan(tmp_path, monkeypatch)

    def no_render(*args, **kwargs):
        raise AssertionError("rendered with an unknown label rule")

    monkeypatch.setattr(R25, "render_frame", no_render)
    with pytest.raises(SystemExit) as stop:
        R25.main(["--plan", "r1", "--rule", "nearest"])
    err = capsys.readouterr().err
    assert stop.value.code == 2 and "invalid choice" in err and "nearest" in err
    assert all(rule in err for rule in K25.RULES)
    assert not (tmp_path / "out").exists()


def site_draw(p: dict) -> dict:
    return p["draws"][next(f["draw"] for f in p["frames"] if f["key"] == SITE_KEY)]


def test_nosite_meta_says_site_false(tmp_path, monkeypatch):
    p = write_parity_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(R25, "_TRIS", {})
    assert R25.main(["--plan", "r1", "--keys", SITE_KEY]) == 0                # the default keeps the site items
    assert R25.main(["--plan", "r1", "--keys", SITE_KEY, "--site", "without"]) == 0
    out = tmp_path / "out" / "r1"
    assert sorted(os.listdir(out)) == ["sim25d", "sim25d_nosite"]
    dirs = {"with": out / "sim25d" / SITE_KEY, "without": out / "sim25d_nosite" / SITE_KEY}
    for d in dirs.values():
        assert sorted(os.listdir(d)) == ["depth.png", "inst.png", "meta.json", "rgb.png", "sem.png"]
    meta = {name: json.loads((d / "meta.json").read_bytes()) for name, d in dirs.items()}
    assert meta["without"]["site"] is False and "site" not in meta["with"]     # a render with site keeps its form
    assert set(meta["without"]) == set(meta["with"]) | {"site"}
    for field in set(meta["with"]) - {"scene", "files", "render_s"}:
        assert meta["without"][field] == meta["with"][field], field
    scene = meta["with"]["scene"]
    assert scene["by_kind"]["clutter"] > 0 and meta["without"]["scene"] == {
        **scene, "triangles": scene["triangles"] - scene["by_kind"]["clutter"],
        "by_kind": {**scene["by_kind"], "clutter": 0}}                    # the record proves no clutter triangle
    img = {name: {n: encode.decode_png((d / n).read_bytes(), n) for n in ("sem.png", "inst.png", "depth.png")}
           for name, d in dirs.items()}
    tris = R25.draw_tris(site_draw(p))
    values = np.unique(tris.inst[tris.kind == S25.KIND_CLUTTER])
    site = np.isin(img["with"]["inst.png"], values)
    assert site.any() and np.isin(img["with"]["sem.png"], SITE_CLASSES).any()     # the frame shows site items
    assert not np.isin(img["without"]["inst.png"], values).any()
    assert not np.isin(img["without"]["sem.png"], SITE_CLASSES).any()
    for n in ("sem.png", "inst.png", "depth.png"):                        # every other pixel stays as it was
        assert np.array_equal(img["without"][n][~site], img["with"][n][~site]), n
    with pytest.raises(SystemExit, match=SITE_KEY):                       # never overwritten either
        R25.main(["--plan", "r1", "--keys", SITE_KEY, "--site", "without"])
    with pytest.raises(SystemExit) as stop:                               # a variant outside SITE_CHOICES
        R25.main(["--plan", "r1", "--keys", PARITY_KEYS[0], "--site", "nosite"])
    assert stop.value.code == 2 and sorted(os.listdir(out)) == ["sim25d", "sim25d_nosite"]
    assert sorted(os.listdir(out / "sim25d_nosite")) == [SITE_KEY] and R25.SITE_CHOICES == ("with", "without")


def test_cache_keyed_on_the_site_flag(monkeypatch):
    draw = site_draw(parity_plan())
    builds = []
    build = S25.build

    def counted(pkg, record):
        builds.append(record["key"])
        return build(pkg, record)

    monkeypatch.setattr(S25, "build", counted)
    monkeypatch.setattr(R25, "_TRIS", {})
    with_site = R25.draw_tris(draw)
    assert R25.draw_tris(draw) is with_site and R25.draw_tris(draw, site=True) is with_site and len(builds) == 1
    assert (with_site.kind == S25.KIND_CLUTTER).any()
    without = R25.draw_tris(draw, site=False)        # the cached build with site items is not served without them
    expected = S25.without_site(with_site)
    for name in ("v", "cls", "inst", "tier_mm", "kind"):
        assert np.array_equal(getattr(without, name), getattr(expected, name)), name
    assert R25.draw_tris(draw, site=False) is without
    again = R25.draw_tris(draw)                      # nor the cached build without them served with them
    assert again is not without
    for name in ("v", "cls", "inst", "tier_mm", "kind"):
        assert np.array_equal(getattr(again, name), getattr(with_site, name)), name
    for bad in ("without", "with", 0, 1, None):      # only True or False: the word "without" is truthy
        with pytest.raises(TypeError, match="True or False"):
            R25.draw_tris(draw, site=bad)


def kept_mask(sem_a, inst_a, sem_b, inst_b) -> np.ndarray:
    """Pixels where neither class is sky and neither instance map has a 4-neighbour with another value (the kept
    pixels of the comparison, at least 1 px from an instance edge in either map)."""
    kept = (sem_a != labels.SKY) & (sem_b != labels.SKY)
    for inst in (inst_a, inst_b):
        dv = inst[1:, :] != inst[:-1, :]
        dh = inst[:, 1:] != inst[:, :-1]
        kept[1:, :] &= ~dv
        kept[:-1, :] &= ~dv
        kept[:, 1:] &= ~dh
        kept[:, :-1] &= ~dh
    return kept


def test_parity_with_the_browser():
    p = parity_plan()
    folder = os.path.join(paths.DATASETS_DIR, DATASET)
    records = {r["key"]: r for r in frame_ref.select_draws(folder, sorted({d["key"] for d in p["draws"]}))}
    report = []
    for frame in p["frames"]:
        assert frame["camera_storey"] is not None and frame["camera_storey"] != 2
        start = time.perf_counter()
        out = R25.render_frame(p, frame)
        seconds = time.perf_counter() - start
        assert out["rgb"].shape == (1080, 1920, 3) and out["rgb"].dtype == np.uint8
        assert out["sem"].dtype == np.uint8 and out["inst"].dtype == np.uint16 and out["depth"].dtype == np.float32
        rec = records[frame["key"]]
        browser = {}
        for name in ("sem.png", "inst.png"):
            path, digest = rec["files"][name]
            data = paths.read_bytes(path)
            assert hashlib.sha256(data).hexdigest() == digest
            browser[name] = encode.decode_png(data, name)
        kept = kept_mask(out["sem"], out["inst"], browser["sem.png"], browser["inst.png"])
        agree = float((out["sem"][kept] == browser["sem.png"][kept]).mean())
        inst_agree = float((out["inst"][kept] == browser["inst.png"][kept]).mean())
        sky_agree = float(((out["sem"] == labels.SKY) == (browser["sem.png"] == labels.SKY)).mean())
        report.append({"key": frame["key"], "kept": int(kept.sum()), "class_agreement": agree,
                       "instance_agreement": inst_agree, "sky_agreement": sky_agree, "render_s": round(seconds, 2)})
    print("parity:", json.dumps(report))
    for row in report:
        assert row["kept"] > 500000, row
        assert row["class_agreement"] >= PARITY_MIN, row
