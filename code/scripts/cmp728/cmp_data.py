"""cmp_data.py -- CMP 728 comparison study, first round (protocol Section 53, D121): the training lists.

    python -B scripts/cmp728/cmp_data.py part1         [--replace]
    python -B scripts/cmp728/cmp_data.py part2-paths   [--replace]
    python -B scripts/cmp728/cmp_data.py part2         [--replace]

part1        lists/cmp1_gercekci.csv and lists/cmp1_kat1mixed.csv (simulator data only; reads no label file).
part2-paths  lists/cmp2_{real,twin,mixed}_paths.csv: every zero-variant view of both floors, label and group empty
             (for feature extraction; reads no label file and no 'state' column).
part2        lists/groups.json and lists/cmp2_{real,twin,mixed}.csv. Refuses unless freeze/cmp_part1_preds.sha256
             exists and both label files have their sealed sha256. Prints counts per group and floor only.

List columns: sample_id, path, sha256, source, floor, column_id, view_item, split, group, label.
Secrecy: no label, state, or count by label or state is printed, in a message or in an error. No log file is written.
All paths are relative to ROOT. Writes are atomic; a list whose bytes would change is refused without --replace.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DATASETS = "work/out/cmp728/sim3d/datasets"
LISTS = "work/out/cmp728/cmp/lists"
VIEWS = "work/out/main_finding/views"
FREEZE_PART1 = "work/out/cmp728/freeze/cmp_part1_preds.sha256"
LABEL_FILES = {"Kat_1": "work/out/cmp728/labels/user_kat1/user_labels_pass1.json",
               "Kat_2": "work/out/cmp728/labels/user_kat2/user_labels_pass1.json"}
LABEL_SHA256 = {"Kat_1": "e8155cef6f127ae46bc406b9a63827db75674f88e5c8c8189cec7f1a72a8e0e8",
                "Kat_2": "81e289f8f36f9ed346d6c2656bc06dc73ca98eb5a2139e3af692f2452c47feb6"}

CLASSES = ("starter_bars", "formwork", "concrete")
LABEL_VALUES = CLASSES + ("mixed_unclear", "not_a_column")
MIXED_KEEP = ("formwork", "concrete")
FLOOR_OF_CODE = {"1d": "Kat_1", "2d": "Kat_2"}
CODE_OF_FLOOR = {v: k for k, v in FLOOR_OF_CODE.items()}
TWIN_SETS = ("kat1-twin-v2", "kat2-twin-v2")
MIXED_SETS = ("kat1-mixed-v2", "kat2-mixed-v2")
N_GROUPS = 5
SEED = 0
COLUMNS = ("sample_id", "path", "sha256", "source", "floor", "column_id", "view_item", "split", "group", "label")
REPLAY_COLUMNS = ("floor", "floor_code", "frame", "column_id", "view_item", "variant", "crop")


class Refused(Exception):
    pass


# ---------------------------------------------------------------- small helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return Path(os.path.relpath(path, ROOT)).as_posix()


def read_columns(path: Path, wanted: tuple[str, ...]) -> list[dict]:
    """The rows of a CSV with only the wanted columns kept; no other cell is stored."""
    if not path.is_file():
        raise Refused(f"missing file {rel(path)}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None) or []
        missing = [c for c in wanted if c not in header]
        if missing:
            raise Refused(f"{rel(path)}: missing columns {missing}")
        index = [header.index(c) for c in wanted]
        return [{c: row[i] for c, i in zip(wanted, index)} for row in reader if row]


def crop_path(post: Path, crop: str) -> Path:
    """The absolute crop path: the manifest's 'crop' cell is relative to the post folder."""
    path = (post / crop).resolve()
    if not path.is_file():
        raise Refused(f"missing crop file {rel(path)}")
    return path


def make_row(**values) -> dict:
    return {c: str(values.get(c, "")) for c in COLUMNS}


def csv_bytes(rows: list[dict]) -> bytes:
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise Refused("a list would hold a sample_id twice")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows([r[c] for c in COLUMNS] for r in rows)
    return buf.getvalue().encode("utf-8")


def read_list(path: Path) -> list[dict]:
    if not path.is_file():
        raise Refused(f"missing list {rel(path)}; run part2-paths first")
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise Refused(f"{rel(path)}: unexpected columns")
        return list(reader)


def write_outputs(outputs: dict[str, bytes], replace: bool) -> None:
    """Write every output atomically, or none: an existing file with other bytes is refused without --replace."""
    folder = ROOT / LISTS
    for name, data in outputs.items():
        path = folder / name
        if path.exists() and path.read_bytes() != data and not replace:
            raise Refused(f"{rel(path)} exists with other content; give --replace to overwrite it")
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        path = folder / name
        if not (path.exists() and path.read_bytes() == data):
            tmp = folder / (name + ".tmp")
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        print(f"wrote {rel(path)}  sha256 {hashlib.sha256(data).hexdigest()}")


# ---------------------------------------------------------------- Part 1

def n_val_frames(n_frames: int) -> int:
    """10 % of the frames, rounded half up."""
    return (n_frames + 5) // 10


def gercekci_rows() -> list[dict]:
    post = ROOT / DATASETS / "gercekci-v2" / "post"
    splits_path = post / "splits.json"
    if not splits_path.is_file():
        raise Refused(f"missing file {rel(splits_path)}")
    combos = json.loads(splits_path.read_text(encoding="utf-8"))["combos"]
    split_of = {str(int(c)): split for split in ("train", "val", "test") for c in combos[split]}
    if len(split_of) != sum(len(combos[s]) for s in ("train", "val", "test")):
        raise Refused(f"{rel(splits_path)}: a combination is in two splits")
    rows = []
    for r in read_columns(post / "manifest.csv", ("kind", "combo", "frame", "id", "role", "state", "crop")):
        if r["kind"] != "crop" or r["state"] not in CLASSES or r["role"] not in ("column", "wall"):
            continue
        combo = str(int(r["combo"]))
        if combo not in split_of:
            raise Refused(f"gercekci-v2: combination {combo} is in no split")
        if split_of[combo] == "test":
            continue
        path = crop_path(post, r["crop"])
        rows.append(make_row(sample_id=f"g_{combo}_{r['frame']}_{r['id']}", path=path, sha256=sha256_file(path),
                             source="gercekci-v2", split=split_of[combo], label=r["state"]))
    return rows


def kat1mixed_rows() -> list[dict]:
    name = "kat1-mixed-v2"
    post = ROOT / DATASETS / name / "post"
    kept = [r for r in read_columns(post / "manifest.csv", REPLAY_COLUMNS + ("state",))
            if r["variant"] == "zero" and r["state"] in CLASSES]
    frames = sorted({r["frame"] for r in kept})
    rng = np.random.default_rng(SEED)
    val = set(rng.choice(frames, n_val_frames(len(frames)), replace=False).tolist()) if frames else set()
    rows = []
    for r in kept:
        path = crop_path(post, r["crop"])
        rows.append(make_row(sample_id=f"{name}_{r['view_item']}", path=path, sha256=sha256_file(path), source=name,
                             floor=r["floor"], column_id=r["column_id"], view_item=r["view_item"],
                             split="val" if r["frame"] in val else "train", label=r["state"]))
    return rows


def part1(replace: bool) -> None:
    lists = {"cmp1_gercekci.csv": gercekci_rows(), "cmp1_kat1mixed.csv": kat1mixed_rows()}
    for name, rows in lists.items():
        splits = Counter(r["split"] for r in rows)
        print(f"{name}: {len(rows)} rows, train {splits['train']}, val {splits['val']}")
    write_outputs({name: csv_bytes(rows) for name, rows in lists.items()}, replace)


# ---------------------------------------------------------------- part2-paths

def real_path_rows() -> list[dict]:
    views_dir = ROOT / VIEWS
    views_json = views_dir / "views.json"
    if not views_json.is_file():
        raise Refused(f"missing file {rel(views_json)}")
    rows = []
    for v in json.loads(views_json.read_text(encoding="utf-8"))["views"]:
        code = v["floor"]
        if code not in FLOOR_OF_CODE:
            continue
        # 'img' is stored as an absolute path; the file is its base name under <views>/img/
        path = (views_dir / "img" / re.split(r"[\\/]", v["img"])[-1]).resolve()
        if not path.is_file():
            raise Refused(f"missing crop file {rel(path)}")
        data = path.read_bytes()
        if hashlib.sha1(data).hexdigest() != v["plain_sha1"]:
            raise Refused(f"sha1 mismatch with plain_sha1 for {rel(path)}")
        rows.append(make_row(sample_id=f"real_{v['item']}", path=path, sha256=hashlib.sha256(data).hexdigest(),
                             source="real", floor=FLOOR_OF_CODE[code], column_id=f"{code}_{v['key']}",
                             view_item=v["item"]))
    return rows


def replay_path_rows(names: tuple[str, ...]) -> list[dict]:
    """The zero-variant rows of the named replay sets. The 'state' column is not read."""
    rows = []
    for name in names:
        post = ROOT / DATASETS / name / "post"
        for r in read_columns(post / "manifest.csv", REPLAY_COLUMNS):
            if r["variant"] != "zero":
                continue
            if FLOOR_OF_CODE.get(r["floor_code"]) != r["floor"] or not r["column_id"].startswith(r["floor_code"] + "_"):
                raise Refused(f"{name}: floor, floor_code and column_id disagree for view {r['view_item']}")
            path = crop_path(post, r["crop"])
            rows.append(make_row(sample_id=f"{name}_{r['view_item']}", path=path, sha256=sha256_file(path),
                                 source=name, floor=r["floor"], column_id=r["column_id"], view_item=r["view_item"]))
    return rows


def part2_paths(replace: bool) -> None:
    lists = {"cmp2_real_paths.csv": real_path_rows(),
             "cmp2_twin_paths.csv": replay_path_rows(TWIN_SETS),
             "cmp2_mixed_paths.csv": replay_path_rows(MIXED_SETS)}
    column_of = {}
    for name, rows in lists.items():
        items = [r["view_item"] for r in rows]
        if len(set(items)) != len(items):
            raise Refused(f"{name}: a view_item appears twice")
        column_of[name] = {r["view_item"]: (r["floor"], r["column_id"]) for r in rows}
    first = column_of["cmp2_real_paths.csv"]
    for name, mapping in column_of.items():
        if set(mapping) != set(first):
            raise Refused(f"{name} and cmp2_real_paths.csv do not share the same view_item set "
                          f"({len(set(mapping) ^ set(first))} differ)")
        if mapping != first:
            raise Refused(f"{name} and cmp2_real_paths.csv give a view_item different columns")
    for name, rows in lists.items():
        floors = Counter(r["floor"] for r in rows)
        print(f"{name}: {len(rows)} rows, " + ", ".join(f"{f} {floors[f]}" for f in sorted(floors)))
    write_outputs({name: csv_bytes(rows) for name, rows in lists.items()}, replace)


# ---------------------------------------------------------------- part2

def read_labels() -> dict[str, tuple[str, str]]:
    """{column_id: (floor, label)} of the columns labelled with a class. Refuses before parsing on a wrong sha256."""
    data = {}
    for floor, path in LABEL_FILES.items():
        full = ROOT / path
        if not full.is_file():
            raise Refused(f"missing label file {path}")
        data[floor] = full.read_bytes()
        if hashlib.sha256(data[floor]).hexdigest() != LABEL_SHA256[floor]:
            raise Refused(f"sha256 mismatch for the label file {path}; nothing was read from it")
    labels, seen = {}, set()
    for floor in LABEL_FILES:
        items = json.loads(data[floor].decode("utf-8-sig"))["items"]
        for i, item in enumerate(items):
            column_id, label = item["column_id"], item["label"]
            if item["floor"] != floor or not column_id.startswith(CODE_OF_FLOOR[floor] + "_"):
                raise Refused(f"{LABEL_FILES[floor]}: items[{i}] is not a column of {floor}")
            if label not in LABEL_VALUES:
                raise Refused(f"{LABEL_FILES[floor]}: items[{i}] has an unknown label value")
            if column_id in seen:
                raise Refused(f"{LABEL_FILES[floor]}: items[{i}] labels a column twice")
            seen.add(column_id)
            if label in CLASSES:
                labels[column_id] = (floor, label)
    return labels


def make_groups(labels: dict[str, tuple[str, str]]) -> dict[str, int]:
    """Stratified by (floor, label): one seed-0 generator, strata in sorted order, dealt in turn to groups 0-4."""
    rng = np.random.default_rng(SEED)
    groups, counter = {}, 0
    for stratum in sorted(set(labels.values())):
        ids = sorted(c for c, v in labels.items() if v == stratum)
        for j in rng.permutation(len(ids)):
            groups[ids[int(j)]] = counter % N_GROUPS
            counter += 1
    return groups


def replay_states(names: tuple[str, ...]) -> dict[str, str]:
    """{sample_id: drawn state} of the zero-variant rows."""
    states = {}
    for name in names:
        manifest = ROOT / DATASETS / name / "post" / "manifest.csv"
        for r in read_columns(manifest, ("view_item", "variant", "state")):
            if r["variant"] == "zero":
                states[f"{name}_{r['view_item']}"] = r["state"]
    return states


def group_floor_table(pairs) -> str:
    """Counts per group and floor, one line per floor."""
    counts = Counter(pairs)
    return "\n".join(f"    {floor}: " + "  ".join(f"g{g} {counts[(g, floor)]}" for g in range(N_GROUPS))
                     for floor in FLOOR_OF_CODE.values())


def part2(replace: bool) -> None:
    if not (ROOT / FREEZE_PART1).is_file():
        raise Refused(f"{FREEZE_PART1} does not exist: Part 1's predictions must be hashed before any label is read")
    labels = read_labels()
    groups = make_groups(labels)
    paths = {s: read_list(ROOT / LISTS / f"cmp2_{s}_paths.csv") for s in ("real", "twin", "mixed")}
    for rows in paths.values():
        for r in rows:
            if r["column_id"] in labels and labels[r["column_id"]][0] != r["floor"]:
                raise Refused(f"column {r['column_id']} is on another floor in the labels than in the lists")

    def labelled(rows, label_of):
        return [dict(r, group=str(groups[r["column_id"]]), label=label_of(r)) for r in rows if r["column_id"] in labels]

    real = labelled(paths["real"], lambda r: labels[r["column_id"]][1])
    twin = labelled(paths["twin"], lambda r: labels[r["column_id"]][1])
    twin_states = replay_states(TWIN_SETS)
    n_wrong = sum(twin_states.get(r["sample_id"]) != r["label"] for r in twin)
    mixed_states = replay_states(MIXED_SETS)
    if any(r["sample_id"] not in mixed_states for r in paths["mixed"]):
        raise Refused("cmp2_mixed_paths.csv holds a row that the mixed manifests do not; run part2-paths again")
    mixed = [r for r in labelled(paths["mixed"], lambda r: mixed_states[r["sample_id"]]) if r["label"] in MIXED_KEEP]

    print("columns per group and floor:")
    print(group_floor_table((g, labels[c][0]) for c, g in groups.items()))
    print("rows per list, group and floor:")
    lists = {"cmp2_real.csv": real, "cmp2_twin.csv": twin, "cmp2_mixed.csv": mixed}
    for name, rows in lists.items():
        print(f"  {name}: {len(rows)} rows")
        print(group_floor_table((int(r["group"]), r["floor"]) for r in rows))
    print("twin state check: passed" if n_wrong == 0 else f"twin state check: failed ({n_wrong} rows)")
    if n_wrong:
        raise Refused("the twin state check failed; no list was written")
    outputs = {"groups.json": (json.dumps(dict(sorted(groups.items())), indent=1) + "\n").encode("utf-8")}
    outputs.update({name: csv_bytes(rows) for name, rows in lists.items()})
    write_outputs(outputs, replace)


# ---------------------------------------------------------------- command line

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CMP 728 comparison study (D121): training lists")
    parser.add_argument("mode", choices=("part1", "part2-paths", "part2"))
    parser.add_argument("--replace", action="store_true", help="overwrite a list whose bytes would change")
    args = parser.parse_args(argv)
    try:
        {"part1": part1, "part2-paths": part2_paths, "part2": part2}[args.mode](args.replace)
    except Refused as exc:
        print(f"cmp_data.py: refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
