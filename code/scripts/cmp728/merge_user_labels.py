"""merge_user_labels.py -- CMP 728: one pass-1 labels file of both floors from the user's two page exports.

Protocol Section 37, D101 (d) 1: the primary course result is scored "on one pass-1 labels file. A merge script builds
that file by copying the items of the user's Kat_1 and Kat_2 pass-1 exports unchanged; it is frozen in a later section
before its first use." The frozen score.py then reads that one file with --floors Kat_1 Kat_2 (and with --floors Kat_2
for the descriptive Kat_2-alone runs).

    python -B scripts/cmp728/merge_user_labels.py --root . --freeze-dir work/out/cmp728/freeze \
        --kat1 work/out/cmp728/labels/user_kat1/user_labels_pass1.json \
        --kat2 work/out/cmp728/labels/user_kat2/user_labels_pass1.json \
        --manifest work/out/cmp728/real/crops_manifest.csv --page-script scripts/cmp728/make_label_page.py \
        --out work/out/cmp728/labels/user_kat12/user_labels_pass1.json

It is run by work/out/cmp728/run_final_kat2.sh, after every guard of that script. It does not rely on them: before
it parses either export it checks the freezes itself (checks 0a-0c below), so a run outside the script also parses no
export whose freeze does not hold.

Inputs: the two pass-1 exports of the label page (make_label_page.py, decision 10): {"labeler": "user", "pass": 1,
"items": [{"floor", "column_id", "label", "time"}, ...], "complete", "n_columns_in_pass", "seed", "floors",
"manifest_sha256", "script_sha256", "sha256_checked", "exported_at"}.

Checks. Any failure refuses (exit 1) before anything is written. No message ever names a label value or a label count.
  Freeze, first, by hashes only (nothing is parsed before all three hold; paths in the lists are relative to --root):
   0a. the imported score.py is the frozen scorer (sha256 29301e55...);
   0b. <freeze-dir>/kat2_kit_code.sha256 lists this script (scripts/cmp728/merge_user_labels.py) with its sha256;
   0c. <freeze-dir>/user_labels_kat1.sha256 lists --kat1, and <freeze-dir>/user_labels_kat2.sha256 lists --kat2,
       each with the file's sha256. The bytes that are parsed are the bytes that were hashed (read once).
  Per file (the floor F is Kat_1 for --kat1 and Kat_2 for --kat2):
   1. a JSON object with labeler "user" and pass 1 (the JSON integer 1), and no development_only flag other than false;
   2. complete is true, and n_columns_in_pass is an integer equal to the number of items;
   3. floors is exactly [F];
   4. items is a non-empty list of objects that each carry floor, column_id, label and time; every item's floor is F,
      its column_id is a floor-column of F in the sheet_k13 list (score.expected_columns, CONTRACTS 'Names'), its label
      is one of the frozen scorer's five values (score.LABEL_VALUES), and its time is a non-empty string;
   5. no column appears twice in the file;
   6. manifest_sha256 equals the sha256 of --manifest (the frozen crops manifest, work/out/cmp728/real/crops_manifest.csv);
   7. script_sha256 equals the sha256 of --page-script (the frozen make_label_page.py that built both label pages,
      D101 (a)).
  Across the two files:
   8. both carry the same manifest_sha256 and the same script_sha256 (implied by 6 and 7; checked anyway);
   9. no column appears in both files (implied by 3 and 4; checked anyway).

Output: {"labeler": "user", "pass": 1, "items": <the Kat_1 export's items, then the Kat_2 export's items, each copied
unchanged, in file order>, followed by provenance keys}: what, complete (true), floors ["Kat_1", "Kat_2"], n_items per
floor, manifest {path, sha256}, page_script_sha256, sources (per file: floor, path, sha256, n_items, seed, exported_at,
script_sha256, sha256_checked) and merge {script, script_sha256, rule}. score.py reads only labeler, pass, items and
development_only (absent here), so the provenance keys do not change any score.
No time stamp is written: the bytes are a pure function of the inputs and of this script (JSON, indent 1, UTF-8, one
final newline). Before the file is placed, its bytes are read back with the frozen scorer's own reader
(score.read_labels, pass 1): the labeler must be "user", the file not a development file, one column per item with no
duplicate and no conflict, and both floors present.
Never overwrites: if --out exists with exactly these bytes it is kept (exit 0, "kept"); with any other bytes the merge
refuses (exit 1). New bytes are written to a temporary file beside --out, read back, and hard-linked into place (the
link fails if --out appeared meanwhile, so an existing file is never replaced); the temporary file is then removed.
Printed: the paths, the output's sha256 and the number of items per floor. Contract: scripts/cmp728/CONTRACTS.md
('User labels'). Only the standard library and score.py (frozen, imported read-only) are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
ROOT = HERE.parents[1]                                    # project root: <root>/scripts/cmp728/merge_user_labels.py
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score as S  # noqa: E402  (the frozen scorer, imported read-only; importing it reads nothing)

FLOORS = ("Kat_1", "Kat_2")                               # the order of the merged items: Kat_1's, then Kat_2's
ITEM_KEYS = ("floor", "column_id", "label", "time")
RULE = ("the items of the user's Kat_1 pass-1 export, then those of the Kat_2 pass-1 export, each copied unchanged "
        "(protocol Section 37, D101 (d) 1)")
FROZEN_SCORER_SHA256 = "29301e55d9a903122eeff262bf2786d60da9977230364d2c690ec3ff8a0bba8b"
KIT_LIST = "kat2_kit_code.sha256"                         # in --freeze-dir; written by the lead at the kit's freeze
SELF_KEY = "scripts/cmp728/merge_user_labels.py"          # this script's line in KIT_LIST (relative to the root)
LABEL_LISTS = {"Kat_1": "user_labels_kat1.sha256", "Kat_2": "user_labels_kat2.sha256"}


class Refused(Exception):
    """A check failed; nothing is written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    return sha256_bytes(Path(path).read_bytes())


def read_hash_list(path: Path | str) -> dict[str, str]:
    """{path as written: sha256} of the '<sha256> *<path>' (or two-space) lines of a sha256sum file; other lines are
    skipped, as sha256sum -c skips them (comments, blank lines); CRLF accepted. A path listed twice with two different
    sha256 refuses."""
    path = Path(path)
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise Refused(f"freeze list {path} cannot be read ({exc.__class__.__name__})") from None
    out: dict[str, str] = {}
    for line in text.splitlines():
        digest, name = line[:64].lower(), line[66:].rstrip("\r")
        if len(line) < 67 or line[64:66] not in (" *", "  ") or any(c not in "0123456789abcdef" for c in digest):
            continue
        if out.get(name, digest) != digest:
            raise Refused(f"{path} lists {name} twice, with two different sha256")
        out[name] = digest
    return out


def check_freeze(root: Path | str, freeze_dir: Path | str, kat1: Path | str, kat2: Path | str) -> dict[str, bytes]:
    """Checks 0a-0c of the module docstring, by hashes only. Returns {floor: the export's bytes, as hashed}."""
    scorer = Path(S.__file__).resolve()
    if sha256_file(scorer) != FROZEN_SCORER_SHA256:
        raise Refused(f"the imported score.py ({scorer}) is not the frozen scorer")
    root, freeze_dir = Path(root).resolve(), Path(freeze_dir)
    kit = read_hash_list(freeze_dir / KIT_LIST)
    if kit.get(SELF_KEY) != sha256_file(SCRIPT):
        raise Refused(f"{freeze_dir / KIT_LIST} does not list this script ({SELF_KEY}) with its sha256")
    out: dict[str, bytes] = {}
    for floor, path in (("Kat_1", Path(kat1)), ("Kat_2", Path(kat2))):
        lst = freeze_dir / LABEL_LISTS[floor]
        entries = read_hash_list(lst)
        try:
            key = path.resolve().relative_to(root).as_posix()
        except ValueError:
            raise Refused(f"the {floor} export {path} is not under --root {root}, so {lst} cannot name it") from None
        if key not in entries:                            # an unlisted export is not even read
            raise Refused(f"{lst} does not list the {floor} export {key}")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise Refused(f"the {floor} export {key} cannot be read ({exc.__class__.__name__})") from None
        if entries[key] != sha256_bytes(data):
            raise Refused(f"the {floor} export {key} differs from its entry in {lst}")
        out[floor] = data
    return out


def rel(path: Path | str) -> str:
    """The path relative to the project root when it lies under it, else the absolute path (POSIX separators)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def read_export(path: Path | str, floor: str, allowed: set[str], manifest_sha: str, page_sha: str,
                data: bytes | None = None) -> tuple[dict, bytes]:
    """One page export of one floor, after checks 1-7 (see the module docstring). Returns (document, its bytes).

    data: the file's bytes as read and hashed by check_freeze (then the file is not read again); None reads the file.
    """
    path = Path(path)
    where = f"{floor} export {path}"
    if data is None:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise Refused(f"{where}: cannot be read ({exc.__class__.__name__})") from None
    try:
        doc = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        raise Refused(f"{where}: not a UTF-8 JSON file") from None
    if not isinstance(doc, dict):
        raise Refused(f"{where}: not a JSON object")
    if doc.get("labeler") != "user":
        raise Refused(f"{where}: labeler must be 'user' (protocol rule 4), got {doc.get('labeler')!r}")
    if not _is_int(doc.get("pass")) or doc.get("pass") != 1:
        raise Refused(f"{where}: pass must be the integer 1, got {doc.get('pass')!r}")
    if doc.get("development_only", False) is not False:
        raise Refused(f"{where}: a development_only file is not a course label file")
    if doc.get("complete") is not True:
        raise Refused(f"{where}: complete must be true (the export of a finished pass 1), got {doc.get('complete')!r}")
    if doc.get("floors") != [floor]:
        raise Refused(f"{where}: floors must be exactly [{floor!r}], got {doc.get('floors')!r}")
    items = doc.get("items")
    if not isinstance(items, list) or not items:
        raise Refused(f"{where}: items must be a non-empty list")
    n_in_pass = doc.get("n_columns_in_pass")
    if not _is_int(n_in_pass) or n_in_pass != len(items):
        raise Refused(f"{where}: n_columns_in_pass ({n_in_pass!r}) is not the number of items ({len(items)})")
    seen: set[str] = set()
    for i, item in enumerate(items):
        at = f"{where}: items[{i}]"
        if not isinstance(item, dict):
            raise Refused(f"{at}: not an object")
        missing = [k for k in ITEM_KEYS if k not in item]
        if missing:
            raise Refused(f"{at}: lacks {missing}")
        if item["floor"] != floor:
            raise Refused(f"{at}: its floor {item['floor']!r} is not the file's floor {floor!r}")
        column = item["column_id"]
        if not isinstance(column, str) or column not in allowed:
            raise Refused(f"{at}: column_id {column!r} is not a sheet_k13 floor-column of {floor}")
        if not isinstance(item["label"], str) or item["label"] not in S.LABEL_VALUES:
            raise Refused(f"{at}: the label is not one of the scorer's five values")      # the value is not printed
        if not isinstance(item["time"], str) or not item["time"].strip():
            raise Refused(f"{at}: time must be a non-empty string")
        if column in seen:
            raise Refused(f"{at}: column {column} appears twice in the file")
        seen.add(column)
    if doc.get("manifest_sha256") != manifest_sha:
        raise Refused(f"{where}: manifest_sha256 {str(doc.get('manifest_sha256'))[:16]}... is not the sha256 of the "
                      f"manifest ({manifest_sha[:16]}...)")
    if doc.get("script_sha256") != page_sha:
        raise Refused(f"{where}: script_sha256 {str(doc.get('script_sha256'))[:16]}... is not the sha256 of the "
                      f"page script ({page_sha[:16]}...)")
    return doc, data


def build(kat1: Path | str, kat2: Path | str, manifest: Path | str, page_script: Path | str,
          verified: dict[str, bytes] | None = None) -> tuple[bytes, dict]:
    """The merged file's bytes and {floor: n_items}, after checks 1-9 (see the module docstring).

    verified: check_freeze's {floor: bytes}; those bytes are parsed instead of reading the files again.
    """
    try:
        manifest_sha = sha256_file(manifest)
        page_sha = sha256_file(page_script)
    except OSError as exc:
        raise Refused(f"the manifest or the page script cannot be read ({exc.__class__.__name__}: {exc.filename})"
                      ) from None
    expected = S.expected_columns(list(FLOORS))
    paths = {"Kat_1": Path(kat1), "Kat_2": Path(kat2)}
    if paths["Kat_1"].resolve() == paths["Kat_2"].resolve():
        raise Refused("--kat1 and --kat2 name the same file")
    docs = {f: read_export(paths[f], f, set(expected[f]), manifest_sha, page_sha, data=(verified or {}).get(f))
            for f in FLOORS}
    d1, d2 = docs["Kat_1"][0], docs["Kat_2"][0]
    for key in ("manifest_sha256", "script_sha256"):
        if d1.get(key) != d2.get(key):
            raise Refused(f"the two exports carry different {key}")
    keys = {f: {(it["floor"], it["column_id"]) for it in docs[f][0]["items"]} for f in FLOORS}
    both = keys["Kat_1"] & keys["Kat_2"]
    if both:
        raise Refused(f"{len(both)} columns appear in both files")
    sources = []
    for f in FLOORS:
        doc, data = docs[f]
        sources.append({"floor": f, "path": rel(paths[f]), "sha256": sha256_bytes(data), "n_items": len(doc["items"]),
                        "seed": doc.get("seed"), "exported_at": doc.get("exported_at"),
                        "script_sha256": doc.get("script_sha256"), "sha256_checked": doc.get("sha256_checked")})
    merged = {
        "labeler": "user",
        "pass": 1,
        "items": list(d1["items"]) + list(d2["items"]),
        "what": "CMP 728 course test labels: the user's own pass-1 labels of Kat_1 and Kat_2 in one file, for the "
                "frozen score.py with --floors Kat_1 Kat_2 (protocol Section 37, D101 (d) 1)",
        "complete": True,
        "floors": list(FLOORS),
        "n_items": {f: len(docs[f][0]["items"]) for f in FLOORS},
        "manifest": {"path": rel(manifest), "sha256": manifest_sha},
        "page_script_sha256": page_sha,
        "sources": sources,
        "merge": {"script": rel(SCRIPT), "script_sha256": sha256_file(SCRIPT), "rule": RULE},
    }
    text = json.dumps(merged, indent=1, ensure_ascii=False) + "\n"
    return text.encode("utf-8"), dict(merged["n_items"])


def check_readback(path: Path, n_items: int) -> None:
    """The written bytes, read back with the frozen scorer's reader (pass 1), must give one column per item."""
    try:
        lab = S.read_labels(path, 1)
    except ValueError as exc:
        raise Refused(f"score.read_labels refuses the merged file: {exc}") from None
    if lab.labeler != "user" or lab.development_only:
        raise Refused("score.read_labels does not read the merged file as the user's course labels")
    if lab.n_items != n_items or len(lab.by_column) != n_items or lab.n_duplicate_items or lab.n_conflicting_columns:
        raise Refused("score.read_labels does not find exactly one column per merged item")
    if {floor for floor, _ in lab.by_column} != set(FLOORS):
        raise Refused("score.read_labels does not find both floors in the merged file")


def place(out: Path | str, data: bytes, n_items: int) -> str:
    """Write `data` to `out` once: 'written', or 'kept' when `out` already holds exactly these bytes (else Refused)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    created = False
    try:
        try:
            f = open(tmp, "xb")
        except FileExistsError:
            raise Refused(f"the temporary file {tmp} exists (a stopped earlier merge?); remove it first") from None
        created = True
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        check_readback(tmp, n_items)
        if out.exists():
            if out.is_file() and out.read_bytes() == data:
                return "kept"
            raise Refused(f"{out} exists with other bytes; it is never overwritten")
        try:
            os.link(tmp, out)                             # fails if `out` exists: an existing file is never replaced
        except FileExistsError:
            raise Refused(f"{out} appeared during the merge; it is never overwritten") from None
        except OSError:                                   # no hard links on this file system: exclusive create instead
            try:
                with open(out, "xb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
            except FileExistsError:
                raise Refused(f"{out} appeared during the merge; it is never overwritten") from None
        return "written"
    finally:
        if created:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Merge the user's Kat_1 and Kat_2 pass-1 label exports into one pass-1 "
                                             "file for the frozen scorer (protocol D101 (d) 1).")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="the folder the freeze lists' paths are relative to (default: the project root)")
    ap.add_argument("--freeze-dir", required=True, type=Path,
                    help="the freeze folder: kat2_kit_code.sha256, user_labels_kat1.sha256, user_labels_kat2.sha256")
    ap.add_argument("--kat1", required=True, type=Path, help="the user's Kat_1 pass-1 export")
    ap.add_argument("--kat2", required=True, type=Path, help="the user's Kat_2 pass-1 export")
    ap.add_argument("--manifest", type=Path, default=ROOT / "work" / "out" / "cmp728" / "real" / "crops_manifest.csv",
                    help="the frozen crops manifest whose sha256 both exports must carry")
    ap.add_argument("--page-script", type=Path, default=HERE / "make_label_page.py",
                    help="the frozen label-page builder whose sha256 both exports must carry")
    ap.add_argument("--out", required=True, type=Path, help="the merged pass-1 file (never overwritten)")
    args = ap.parse_args(argv)
    try:
        verified = check_freeze(args.root, args.freeze_dir, args.kat1, args.kat2)   # hashes only; nothing parsed yet
        data, counts = build(args.kat1, args.kat2, args.manifest, args.page_script, verified)
        status = place(args.out, data, sum(counts.values()))
    except Refused as exc:
        print(f"merge_user_labels.py: refused: {exc}", file=sys.stderr)
        return 1
    print(f"merge_user_labels.py: {status} {rel(args.out)} (sha256 {sha256_bytes(data)}): {counts['Kat_1']} Kat_1 "
          f"items, then {counts['Kat_2']} Kat_2 items, copied unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
