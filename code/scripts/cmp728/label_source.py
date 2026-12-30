"""label_source.py -- CMP 728: the development agent labels against the user's labels, on the floors given.

POST HOC, DESCRIPTIVE. The generalisation of label_source_kat1.py (protocol Section 24, D42 c3; that file's sha256
39c328fe...) to --floors, for the Kat_2 step (Section 37, D101 (d) 7: "the label-source comparison on Kat_2 (the
development agent labels against the user's labels)"). Its numbers describe labels that a language model made for the
doctoral work and are not part of the reported results. The result says show_to_user false, because the user was not
to see them before a later blind labelling (D42 c3, D48, D101 (f)).

For the columns of the given floors in the user's pass-1 file it counts the agent label of each column (five values,
or none), the agreement share, and the same restricted to the columns the frozen scorer scored (data.scored_column_table
of --scored, on the given floors). Both label files are read with score.py's own reader.

Reproduction. With --floors Kat_1 and label_source_kat1.py's inputs (--user-labels labels/user_kat1/user_labels_pass1.json,
--agent-labels labels/dev_agent_labels.json, --scored scores/final_kat1_noise.json), the keys show_to_user, user_labels,
agent_labels, all_user_columns, scored_columns and agent_columns_not_in_user_file are built exactly as there (same
construction, same key order) and so equal label_source_kat1.py's output. 'what' and 'script_sha256' necessarily
differ (another text, another file); the keys after script_sha256 are additions: script, floors, scored, per_floor and
release.

Checks (each refuses with exit 1): the floors are distinct names from Kat_1, Kat_2 (Kat_3 has no registration, D1);
the user file is not a development file; the agent file is one (development_only true, as label_source_kat1.py
requires); --scored is a course (user-label) result of the frozen scorer, its floors include the given floors and its
pass-1 labels input has the sha256 of --user-labels; the output does not exist (it is never overwritten).
Paths in the result are relative to the project root (ROOT) when they lie under it.

    python -B scripts/cmp728/label_source.py --floors Kat_2 \
        --user-labels work/out/cmp728/labels/user_kat12/user_labels_pass1.json \
        --agent-labels work/out/cmp728/labels/dev_agent_labels.json \
        --scored work/out/cmp728/scores/final_kat2_noise.json --out work/out/cmp728/analysis/label_source_kat2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score as S  # noqa: E402  (the frozen scorer, imported read-only; importing it reads nothing)

FROZEN_SCORER_SHA256 = "29301e55d9a903122eeff262bf2786d60da9977230364d2c690ec3ff8a0bba8b"
SHARED_KEYS = ("show_to_user", "user_labels", "agent_labels", "all_user_columns", "scored_columns",
               "agent_columns_not_in_user_file")          # built exactly as label_source_kat1.py builds them


class Refused(Exception):
    """A check failed; nothing is written."""


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    """Relative to ROOT (looked up at call time) when the path lies under it, else absolute (POSIX separators)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def tally(keys, user, agent) -> dict:
    """label_source_kat1.py's tally, unchanged."""
    counts = Counter(agent.get(k, "no_agent_label") for k in keys)
    agree = sum(agent.get(k) == user[k] for k in keys)
    return {"n_columns": len(keys), "agent_label_counts": dict(sorted(counts.items())),
            "agreement": agree, "agreement_share": agree / len(keys) if keys else None}


def check_floors(floors) -> list[str]:
    floors = list(floors)
    if not floors or any(f not in S.FLOORS for f in floors) or len(set(floors)) != len(floors):
        raise Refused(f"--floors must be distinct names from {list(S.FLOORS)}, got {floors}")
    return [f for f in S.FLOORS if f in floors]


def scored_columns(doc: dict, floors: list[str], user_sha: str, path: Path) -> list:
    """The scored (floor, column_id) of the given floors from a frozen-scorer result made with these user labels."""
    if doc.get("script_sha256") != FROZEN_SCORER_SHA256:
        raise Refused(f"{path}: not a result of the frozen scorer")
    if doc.get("development_only") is not False or (doc.get("label_source") or {}).get("labeler") != "user":
        raise Refused(f"{path}: not a course (user-label) result")
    have = (doc.get("settings") or {}).get("floors") or []
    if any(f not in have for f in floors):
        raise Refused(f"{path}: scored the floors {have}, not all of {floors}")
    roles = {e.get("role"): e.get("sha256") for e in doc.get("inputs") or []}
    if roles.get("labels_pass1") != user_sha:
        raise Refused(f"{path}: was not scored with the user labels given (--user-labels)")
    return sorted((f, c) for f, c, _ in doc["data"]["scored_column_table"] if f in floors)


def build(floors, user_path: Path, agent_path: Path, scored_path: Path) -> dict:
    floors = check_floors(floors)
    user = S.read_labels(user_path, 1)
    if user.development_only:
        raise Refused(f"{user_path}: expected the user's course labels, got a development file")
    agent = S.read_labels(agent_path, 1)
    if not agent.development_only:
        raise Refused(f"{agent_path}: expected the development agent labels")
    fl = set(floors)
    u = {k: v for k, v in user.by_column.items() if k[0] in fl}
    a = {k: v for k, v in agent.by_column.items() if k[0] in fl}
    scored_doc = json.loads(Path(scored_path).read_text(encoding="utf-8"))
    scored = scored_columns(scored_doc, floors, sha(user_path), scored_path)
    per_floor = {}
    for f in floors:
        uf = {k: v for k, v in u.items() if k[0] == f}
        af = {k: v for k, v in a.items() if k[0] == f}
        per_floor[f] = {"user_label_counts": dict(Counter(uf.values())),
                        "all_user_columns": tally(sorted(uf), uf, af),
                        "scored_columns": tally([k for k in scored if k in uf and k[0] == f], uf, af),
                        "agent_columns_not_in_user_file": len(set(af) - set(uf))}
    return {
        "what": f"POST HOC, DESCRIPTIVE (protocol Section 37, D101 (d) 7; the generalisation of Section 24, D42 c3): "
                f"the development agent labels against the user's labels on {', '.join(floors)}. Not to be shown "
                f"to the user before a later blind labelling (D42 c3, D48, D101 (f)).",
        "show_to_user": False,
        "user_labels": {"path": rel(user_path), "sha256": sha(user_path),
                        "label_counts": dict(Counter(u.values()))},
        "agent_labels": {"path": rel(agent_path), "sha256": sha(agent_path), "labeler": agent.labeler},
        "all_user_columns": tally(sorted(u), u, a),
        "scored_columns": tally([k for k in scored if k in u], u, a),
        "agent_columns_not_in_user_file": len(set(a) - set(u)),
        "script_sha256": sha(Path(__file__)),
        "script": rel(Path(__file__)),
        "floors": floors,
        "scored": {"path": rel(scored_path), "sha256": sha(scored_path),
                   "floors": (scored_doc.get("settings") or {}).get("floors"), "variant": scored_doc.get("variant")},
        "per_floor": per_floor,
        "release": "not to be shown to the user before a later blind labelling (D101 (f))",
    }


def write_new(out: Path, data: bytes) -> None:
    """Create `out` with `data`; an existing file is never replaced."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        f = open(tmp, "xb")
    except FileExistsError:
        raise Refused(f"the temporary file {tmp} exists (a stopped earlier run?); remove it first") from None
    with f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(tmp, out)
        except FileExistsError:
            raise Refused(f"{out} exists; it is never overwritten") from None
        except OSError:
            try:
                with open(out, "xb") as g:
                    g.write(data)
            except FileExistsError:
                raise Refused(f"{out} exists; it is never overwritten") from None
    finally:
        tmp.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Development agent labels against the user's labels on the given floors "
                                             "(D42 c3, generalised for D101 (d) 7).")
    ap.add_argument("--floors", required=True, nargs="+", metavar="FLOOR")
    ap.add_argument("--user-labels", required=True, type=Path, help="the user's pass-1 labels")
    ap.add_argument("--agent-labels", required=True, type=Path, help="the development agent labels (development_only)")
    ap.add_argument("--scored", required=True, type=Path, help="a frozen-scorer result made with --user-labels")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    out = Path(args.out)
    try:
        if out.exists():
            raise Refused(f"{out} exists; it is never overwritten")
        result = build(args.floors, args.user_labels, args.agent_labels, args.scored)
        write_new(out, (json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    except (Refused, ValueError) as exc:
        print(f"label_source.py: refused: {exc}", file=sys.stderr)
        return 1
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
