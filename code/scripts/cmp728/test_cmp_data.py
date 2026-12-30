"""Tests of cmp_data.py (protocol D121). Synthetic data only, in temp folders; no real label file is opened."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmp_data as M  # noqa: E402

SECRET_WORDS = ("starter_bars", "formwork", "concrete", "mixed_unclear", "not_a_column")
DS = "work/out/cmp728/sim3d/datasets"
LISTS = "work/out/cmp728/cmp/lists"
FLOORS = {"1d": "Kat_1", "2d": "Kat_2"}
REPLAY_HEADER = ["set", "floor", "floor_code", "frame", "key", "column_id", "view_item", "variant", "state", "crop"]


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_csv(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_list(root: Path, name: str) -> list[dict]:
    with open(root / LISTS / name, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == M.COLUMNS
        return list(reader)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    return tmp_path


# ---------------------------------------------------------------- Part 1

def make_gercekci(root: Path) -> None:
    post = root / DS / "gercekci-v2" / "post"
    header = ["kind", "combo", "frame", "path", "id", "role", "state", "crop"]
    rows = []
    for combo in range(4):                                   # 0, 1 train; 2 val; 3 test
        rows.append(["frame", combo, 0, f"frames/c{combo:03d}/f0000", "", "", "", ""])
        for i, (role, state) in enumerate([("column", "starter_bars"), ("wall", "formwork"), ("column", "concrete"),
                                           ("column", "erection_partial"), ("beam", "concrete")]):
            crop = f"crops/c{combo:03d}/f0000_{i}.jpg"
            write_bytes(post / crop, f"g{combo}{i}".encode())
            rows.append(["crop", combo, 0, f"frames/c{combo:03d}/f0000", i, role, state, crop])
    write_csv(post / "manifest.csv", header, rows)
    (post / "splits.json").write_text(json.dumps({"seed": 1, "combos": {"train": [0, 1], "val": [2], "test": [3]}}))


def make_replay(root: Path, name: str, code: str, views, with_state=True, states=None) -> None:
    """views: [(key, frame, view_item)]. states: {view_item: state} (default formwork)."""
    post = root / DS / name / "post"
    kind = "twin" if "twin" in name else "mixed"
    header = [c for c in REPLAY_HEADER if with_state or c != "state"]
    rows = []
    for i, (key, frame, item) in enumerate(views):
        crop = f"crops/c000/f{i:04d}_{key}.jpg"
        write_bytes(post / crop, f"{name}{item}".encode())
        row = {"set": kind, "floor": FLOORS[code], "floor_code": code, "frame": frame, "key": key,
               "column_id": f"{code}_{key}", "view_item": item, "variant": "zero",
               "state": (states or {}).get(item, "formwork"), "crop": crop}
        rows.append([row[c] for c in header])
    key, frame, item = views[0]                              # one noise row, never listed
    row = {"set": kind, "floor": FLOORS[code], "floor_code": code, "frame": frame, "key": key,
           "column_id": f"{code}_{key}", "view_item": item, "variant": "noise", "state": "formwork",
           "crop": "crops/noise.jpg"}
    rows.append([row[c] for c in header])
    write_csv(post / "manifest.csv", header, rows)


def test_part1_gercekci(root, capsys):
    make_gercekci(root)
    make_replay(root, "kat1-mixed-v2", "1d", [("C1", "f0.jpg", "1d_C1_t0")])
    assert M.main(["part1"]) == 0
    rows = read_list(root, "cmp1_gercekci.csv")
    assert len(rows) == 9                                    # 3 kept rows in each of the combos 0, 1, 2
    assert Counter(r["split"] for r in rows) == {"train": 6, "val": 3}
    assert {r["sample_id"] for r in rows if r["split"] == "val"} == {"g_2_0_0", "g_2_0_1", "g_2_0_2"}
    assert not any(r["sample_id"].startswith("g_3_") for r in rows)
    assert {r["label"] for r in rows} == {"starter_bars", "formwork", "concrete"}
    post = root / DS / "gercekci-v2" / "post"
    for r in rows:
        p = Path(r["path"])
        assert p.is_absolute() and p.parent.parent.parent == post
        assert r["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        assert r["source"] == "gercekci-v2" and r["floor"] == r["column_id"] == r["view_item"] == r["group"] == ""
    by_id = {r["sample_id"]: r for r in rows}
    assert by_id["g_0_0_1"]["label"] == "formwork" and by_id["g_0_0_1"]["path"].endswith("f0000_1.jpg")


def make_mixed_for_split(root: Path, n_frames=25) -> None:
    views, states = [], {}
    for f in range(n_frames):
        for key in ("C1", "C2"):
            item = f"1d_{key}_t{f:04d}"
            views.append((key, f"frame{f:03d}.jpg", item))
            states[item] = ("formwork", "concrete", "starter_bars")[f % 3]
    views.append(("C3", "frame900.jpg", "1d_C3_t0900"))
    states["1d_C3_t0900"] = "stripping_partial"              # dropped, and its frame does not count
    make_replay(root, "kat1-mixed-v2", "1d", views, states=states)


def test_part1_kat1mixed_split(root):
    make_gercekci(root)
    make_mixed_for_split(root)
    assert M.main(["part1"]) == 0
    rows = read_list(root, "cmp1_kat1mixed.csv")
    assert len(rows) == 50                                   # the zero rows of the three classes only
    frames = sorted(f"frame{f:03d}.jpg" for f in range(25))
    expected = set(np.random.default_rng(0).choice(frames, 3, replace=False).tolist())   # 2.5 rounds up to 3
    post = root / DS / "kat1-mixed-v2" / "post"
    frame_of = {r["view_item"]: r["frame"] for r in csv.DictReader(open(post / "manifest.csv", encoding="utf-8"))}
    val_frames = {frame_of[r["view_item"]] for r in rows if r["split"] == "val"}
    assert val_frames == expected
    assert all((frame_of[r["view_item"]] in expected) == (r["split"] == "val") for r in rows)
    r = rows[0]
    assert r["sample_id"] == "kat1-mixed-v2_" + r["view_item"] and r["source"] == "kat1-mixed-v2"
    assert r["floor"] == "Kat_1" and r["column_id"] == "1d_C1" and r["label"] == "formwork" and r["group"] == ""
    assert Path(r["path"]).is_absolute() and r["sha256"] == hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest()
    first = (root / LISTS / "cmp1_kat1mixed.csv").read_bytes()
    assert M.main(["part1"]) == 0                            # the same bytes again: no refusal
    assert (root / LISTS / "cmp1_kat1mixed.csv").read_bytes() == first


def test_n_val_rounds_half_up():
    assert [M.n_val_frames(n) for n in (4, 5, 14, 15, 25, 1639)] == [0, 1, 1, 2, 3, 164]


def test_refuses_to_change_a_list_without_replace(root, capsys):
    make_gercekci(root)
    make_mixed_for_split(root)
    assert M.main(["part1"]) == 0
    target = root / LISTS / "cmp1_gercekci.csv"
    target.write_bytes(b"other\n")
    assert M.main(["part1"]) == 2
    assert target.read_bytes() == b"other\n"
    assert M.main(["part1", "--replace"]) == 0
    assert target.read_bytes() != b"other\n"
    assert not [p for p in (root / LISTS).iterdir() if p.suffix == ".tmp"]


# ---------------------------------------------------------------- Part 2 fixtures

N_PER_STRATUM = {("1d", "concrete"): 7, ("2d", "concrete"): 6, ("2d", "formwork"): 6}


def make_part2(root: Path, monkeypatch, *, twin_state=True, twin_wrong=0, extra_labels=True):
    """Both floors. Returns {column_id: label} of every labelled column."""
    labels = {}
    n = 0
    for (code, label), count in N_PER_STRATUM.items():
        for _ in range(count):
            labels[f"{code}_C{n}"] = label
            n += 1
    if extra_labels:
        labels.update({"1d_X1": "mixed_unclear", "2d_X2": "not_a_column"})
    columns = list(labels) + ["2d_C101"]                      # C101: views, but no label
    views_dir = root / "work/out/main_finding/views"
    views, per_floor = [], defaultdict(list)
    for column_id in columns:
        code, key = column_id.split("_", 1)
        for t in range(3):
            item = f"{column_id}_t{t:04d}"
            data = f"real{item}".encode()
            write_bytes(views_dir / "img" / f"{item}.jpg", data)
            views.append({"floor": code, "kind": "column", "key": key, "item": item, "frame": f"f{t}.jpg",
                          "plain_sha1": hashlib.sha1(data).hexdigest(),
                          "img": "C:\\somewhere\\else\\work\\out\\main_finding\\views\\img\\" + f"{item}.jpg"})
            per_floor[code].append((key, f"f{t}.jpg", item))
    (views_dir / "views.json").write_text(json.dumps({"n": len(views), "views": views}))
    wrong = set()
    for code, kat in (("1d", "kat1"), ("2d", "kat2")):
        twin_states, mixed_states = {}, {}
        for key, _, item in per_floor[code]:
            label = labels.get(f"{code}_{key}", "concrete")
            twin_states[item] = label if label in M.CLASSES else "concrete"
            if label == "formwork" and len(wrong) < twin_wrong:
                twin_states[item] = "concrete"
                wrong.add(item)
            t = int(item[-4:])
            mixed_states[item] = ("formwork", "concrete", "starter_bars")[t]
        make_replay(root, f"{kat}-twin-v2", code, per_floor[code], with_state=twin_state, states=twin_states)
        make_replay(root, f"{kat}-mixed-v2", code, per_floor[code], with_state=twin_state, states=mixed_states)
    sha = {}
    for code, floor in FLOORS.items():
        items = [{"floor": floor, "column_id": c, "label": lab, "time": "2026-11-29T10:00:00"}
                 for c, lab in labels.items() if c.startswith(code)]
        data = json.dumps({"labeler": "user", "pass": 1, "items": items}).encode()
        write_bytes(root / M.LABEL_FILES[floor], data)
        sha[floor] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(M, "LABEL_SHA256", sha)
    return labels


def freeze(root: Path) -> None:
    write_bytes(root / "work/out/cmp728/freeze/cmp_part1_preds.sha256", b"# synthetic\n")


# ---------------------------------------------------------------- part2-paths

def test_paths_lists(root, monkeypatch, capsys):
    labels = make_part2(root, monkeypatch, twin_state=False)          # manifests without a state column
    assert M.main(["part2-paths"]) == 0
    real, twin, mixed = (read_list(root, f"cmp2_{s}_paths.csv") for s in ("real", "twin", "mixed"))
    n_views = 3 * (len(labels) + 1)
    assert len(real) == len(twin) == len(mixed) == n_views
    assert {r["view_item"] for r in real} == {r["view_item"] for r in twin} == {r["view_item"] for r in mixed}
    for rows in (real, twin, mixed):
        assert all(r["label"] == "" and r["group"] == "" and r["split"] == "" for r in rows)
        assert len({r["sample_id"] for r in rows}) == len(rows)
        for r in rows:
            assert Path(r["path"]).is_absolute()
            assert r["sha256"] == hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest()
            assert r["column_id"].startswith({"Kat_1": "1d_", "Kat_2": "2d_"}[r["floor"]])
            assert r["view_item"].startswith(r["column_id"] + "_t")
    r = real[0]
    assert r["sample_id"] == "real_" + r["view_item"] and r["source"] == "real"
    assert Path(r["path"]).parent == root / "work/out/main_finding/views/img"
    assert {r["source"] for r in twin} == {"kat1-twin-v2", "kat2-twin-v2"}
    assert {r["source"] for r in mixed} == {"kat1-mixed-v2", "kat2-mixed-v2"}
    assert all(r["sample_id"] == f"{r['source']}_{r['view_item']}" for r in twin + mixed)
    out = capsys.readouterr()
    assert not any(w in out.out + out.err for w in SECRET_WORDS)


def test_paths_reads_no_label_file(root, monkeypatch):
    make_part2(root, monkeypatch)
    for floor in FLOORS.values():
        (root / M.LABEL_FILES[floor]).unlink()                        # synthetic files of this test only
    assert M.main(["part2-paths"]) == 0


def test_paths_refuses_sha1_mismatch(root, monkeypatch, capsys):
    make_part2(root, monkeypatch)
    (root / "work/out/main_finding/views/img/1d_C0_t0001.jpg").write_bytes(b"changed")
    assert M.main(["part2-paths"]) == 2
    assert "sha1" in capsys.readouterr().err
    assert not (root / LISTS / "cmp2_real_paths.csv").exists()


def test_paths_refuses_different_view_items(root, monkeypatch, capsys):
    make_part2(root, monkeypatch)
    manifest = root / DS / "kat2-twin-v2/post/manifest.csv"
    lines = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
    manifest.write_text("".join(lines[:1] + lines[2:]), encoding="utf-8")      # one zero view fewer
    assert M.main(["part2-paths"]) == 2
    assert "view_item" in capsys.readouterr().err
    assert not (root / LISTS / "cmp2_twin_paths.csv").exists()


# ---------------------------------------------------------------- part2

def run_part2(root, monkeypatch, **kw):
    labels = make_part2(root, monkeypatch, **kw)
    assert M.main(["part2-paths"]) == 0
    return labels


def test_part2_refuses_without_freeze_file(root, monkeypatch, capsys):
    run_part2(root, monkeypatch)
    assert M.main(["part2"]) == 2
    assert "cmp_part1_preds.sha256" in capsys.readouterr().err
    assert not (root / LISTS / "groups.json").exists()


def test_part2_refuses_wrong_label_sha256(root, monkeypatch, capsys):
    run_part2(root, monkeypatch)
    freeze(root)
    path = root / M.LABEL_FILES["Kat_2"]
    path.write_bytes(path.read_bytes() + b"\n")
    assert M.main(["part2"]) == 2
    out = capsys.readouterr()
    assert "sha256" in out.err and not any(w in out.out + out.err for w in SECRET_WORDS)
    assert not (root / LISTS / "groups.json").exists()


def test_part2_groups_and_lists(root, monkeypatch, capsys):
    labels = run_part2(root, monkeypatch)
    freeze(root)
    capsys.readouterr()
    assert M.main(["part2"]) == 0
    out = capsys.readouterr()
    text = out.out + out.err
    assert not any(w in text for w in SECRET_WORDS)
    assert "twin state check: passed" in out.out
    groups = json.loads((root / LISTS / "groups.json").read_text())
    kept = {c for c, lab in labels.items() if lab in M.CLASSES}
    assert set(groups) == kept and set(groups.values()) == {0, 1, 2, 3, 4}
    for (code, label), count in N_PER_STRATUM.items():                # stratified and balanced
        sizes = Counter(groups[c] for c in kept if c.startswith(code) and labels[c] == label)
        assert sum(sizes.values()) == count
        assert max(sizes.values()) - min(sizes.get(g, 0) for g in range(5)) <= 1
    totals = Counter(groups.values())
    assert max(totals.values()) - min(totals.values()) <= 1           # the counter continues across strata
    rng, counter, expected = np.random.default_rng(0), 0, {}          # the registered rule, written out
    for code, label in sorted(N_PER_STRATUM):
        ids = sorted(c for c in kept if c.startswith(code) and labels[c] == label)
        for j in rng.permutation(len(ids)):
            expected[ids[j]] = counter % 5
            counter += 1
    assert groups == expected
    assert not any(w in (root / LISTS / "groups.json").read_text() for w in SECRET_WORDS)

    real, twin, mixed = (read_list(root, f"cmp2_{s}.csv") for s in ("real", "twin", "mixed"))
    for name, rows in (("real", real), ("twin", twin)):
        paths = {r["sample_id"]: r for r in read_list(root, f"cmp2_{name}_paths.csv")}
        assert len(rows) == 3 * len(kept) and {r["column_id"] for r in rows} == kept
        for r in rows:
            assert r["label"] == labels[r["column_id"]] and int(r["group"]) == groups[r["column_id"]]
            p = paths[r["sample_id"]]
            assert all(r[c] == p[c] for c in M.COLUMNS if c not in ("group", "label"))
    assert len(mixed) == 2 * len(kept)                                # t = 2 is drawn as starter bars
    assert {r["label"] for r in mixed} == {"formwork", "concrete"}
    mixed_paths = {r["sample_id"] for r in read_list(root, "cmp2_mixed_paths.csv")}
    for r in mixed:
        assert r["sample_id"] in mixed_paths and int(r["group"]) == groups[r["column_id"]]
        assert r["label"] == ("formwork", "concrete")[int(r["view_item"][-4:])]
    for name in ("groups.json", "cmp2_real.csv", "cmp2_twin.csv", "cmp2_mixed.csv"):
        data = (root / LISTS / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() in out.out and name in out.out
    assert "columns per group and floor" in out.out and "rows per list, group and floor" in out.out

    first = {n: (root / LISTS / n).read_bytes() for n in ("groups.json", "cmp2_real.csv", "cmp2_mixed.csv")}
    assert M.main(["part2"]) == 0                                     # deterministic: the same bytes, no refusal
    assert all((root / LISTS / n).read_bytes() == b for n, b in first.items())


def test_part2_twin_check_fails_on_mismatch(root, monkeypatch, capsys):
    run_part2(root, monkeypatch, twin_wrong=2)
    freeze(root)
    capsys.readouterr()
    assert M.main(["part2"]) == 2
    out = capsys.readouterr()
    assert "twin state check: failed (2 rows)" in out.out
    assert not any(w in out.out + out.err for w in SECRET_WORDS)
    assert not (root / LISTS / "cmp2_twin.csv").exists() and not (root / LISTS / "groups.json").exists()


def test_part2_refuses_bad_label_items_without_printing_them(root, monkeypatch, capsys):
    run_part2(root, monkeypatch)
    freeze(root)
    path = root / M.LABEL_FILES["Kat_1"]
    doc = json.loads(path.read_text())
    doc["items"].append(dict(doc["items"][0]))                        # the same column twice
    data = json.dumps(doc).encode()
    path.write_bytes(data)
    monkeypatch.setitem(M.LABEL_SHA256, "Kat_1", hashlib.sha256(data).hexdigest())
    capsys.readouterr()
    assert M.main(["part2"]) == 2
    out = capsys.readouterr()
    assert "twice" in out.err and not any(w in out.out + out.err for w in SECRET_WORDS)
