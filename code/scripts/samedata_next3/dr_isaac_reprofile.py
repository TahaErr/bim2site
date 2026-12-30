"""The saved models of a tuning attempt flown with another observation profile, as an evaluation-only attempt
(strategy 5, .superpowers/sdd/2026-12-21-drone-isaac-train/s5/BUILD.md; addendum C change 5, amendment 2).

Strategy 5 gives the memory profile two heading-flag rules (dr_policies.E2E_ENV["e2e_mask_mem_nr"]: rule A of
diag5/stall.md and the no-reversal rule of diag5/pockets.md, a window of 8 moves since the review fix s5/FIX.md). The
heading flags are an input of the policy and its action mask, but the spaces stay those of e2e_mask_mem, so the models
of an e2e_mask_mem attempt fly the new profile as they are. This tool makes such a flight an attempt of its own, which
dr_isaac_tune.validate_attempt flies and records; its rows count only with the user's ruling (below). Nothing is
trained and no storey-draw is loaded or flown here.

Public API:
    make_attempt(attempt_id, source_attempt, models, obs, root=None, ruling=None) -> the import document as written
    code_hashes()
    CLI: python -B scripts/samedata_next3/dr_isaac_reprofile.py make --id <new attempt> --source <attempt>
             --models ckpt_2000000,ckpt_4000000,final --obs e2e_mask_mem_nr [--root] [--ruling <text>]
    Validation is dr_isaac_tune's own:
         python -B scripts/samedata_next3/dr_isaac_tune.py validate --attempt <new attempt>

Rules and builder choices:
- The source attempt is read from the same root: train.json, import.json, or failed.json for a failed or interrupted
  attempt (the new rows are then marked partial too). An evaluation-only attempt is refused as a source; name the
  attempt that trained the models.
- models: distinct names of the source's models; each file must still have the sha16 listed there. obs: a profile of
  dr_isaac_tune.OBS_PROFILES other than the source's own (that one is flown by validating the source), whose
  observation and action spaces equal those of every named model (from the zip's data record). A mismatch is refused;
  there is no expansion here.
- Every file is read and checked in memory before the attempt folder is made, so a refusal writes nothing. Files, each
  written once: <root>/<id>/checkpoints/<model name>.zip (byte copies, the source's sha16), config.json (the source's
  normalised config with this id, the new obs, its NavEnv settings with the source's NavEnv overrides,
  evaluation_only true and the note "evaluation only, no training: ...") and, last, import.json in dr_isaac_tune's
  import format (models with sha16 and steps as listed by the source, the source of each copy, the source attempt's
  document and config with their sha16). wall_s and steps_trained are 0. dr_isaac_tune gives the record rows of an
  evaluation-only attempt the config's note.
- An existing attempt folder is refused (FileExistsError), and so are a missing pre-registration and a source that has
  not finished training (FileNotFoundError), before anything is written. One LOG.md line per attempt, through
  dr_isaac_tune, as dr_isaac_avg writes one.
- Flying trained models with another observation profile changes the evaluation method after the results are known
  (s5/FIX.md). The record rows of the attempt therefore count for the stop rule and the selection only with the
  user's ruling: ruling (CLI --ruling) is its text (who, when, what), written as user_ruling into config.json and
  import.json before any flight; without it user_ruling is null and the rows are recorded and listed but never count.
  Only the user gives a ruling; a tool or an agent never fills it in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dr_isaac_train as D  # noqa: E402
import dr_isaac_tune as TU  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402

KIND = "evaluation only: models of {} flown with {}"
NOTE = "evaluation only, no training"
SOURCE_DOCS = ("train.json", "import.json", "failed.json")       # dr_isaac_tune._attempt_doc's order


def code_hashes() -> dict:
    return dict(TU.code_hashes(), **{"dr_isaac_reprofile.py": T.sha16(os.path.abspath(__file__))})


def _problems(names, listed: dict, source: str, obs, src_obs: str) -> list:
    pr = []
    if obs not in TU.OBS_PROFILES:
        pr.append(f"obs must be one of {TU.OBS_PROFILES}, got {obs!r}")
    elif obs == src_obs:
        pr.append(f"obs {obs} is the profile {source} was trained with; validating {source} flies its models so")
    if not isinstance(names, (list, tuple)) or not names or not all(isinstance(n, str) for n in names):
        return pr + [f"models must be a non-empty list of model names of {source}, got {names!r}"]
    if len(set(names)) != len(names):
        pr.append("a model is named twice")
    unknown = [n for n in names if n not in listed]
    if unknown:
        pr.append(f"{source} has no model {', '.join(unknown)} (it has {', '.join(listed)})")
    return pr


def make_attempt(attempt_id: str, source_attempt: str, models, obs: str, root=None, ruling=None) -> dict:
    """Write <root>/<attempt_id>/ (default root: the tuning folder) with byte copies of the source attempt's models,
    a config.json with the observation profile obs and an import.json that dr_isaac_tune.validate_attempt reads
    (module docstring); returns the import document as written. FileExistsError for an existing id,
    FileNotFoundError for a missing pre-registration, a source that has not finished or a missing model file,
    ValueError for a bad id, an evaluation-only source, unknown or repeated model names, a changed model file, an
    unknown profile, the source's own profile, spaces that differ from the profile's or a ruling that is not
    non-empty text, all before anything is written. ruling: the user's ruling that the rows count (module docstring)."""
    if ruling is not None and not (isinstance(ruling, str) and ruling.strip()):
        raise ValueError(f"ruling must be the user's ruling as non-empty text (who, when, what), got {ruling!r}")
    ruling = None if ruling is None else ruling.strip()
    if not (isinstance(attempt_id, str) and T.PLAIN.fullmatch(attempt_id) and len(attempt_id) <= TU.ID_MAX):
        raise ValueError(f"id must be a plain name (letters, digits, _ and -) of at most {TU.ID_MAX} characters, got "
                         f"{attempt_id!r}")
    out = TU.attempt_dir(attempt_id, root)
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists: attempt ids are never reused (outputs are never overwritten)")
    if not os.path.isfile(D.PROTOCOL_DOC):
        raise FileNotFoundError(f"{D.PROTOCOL_DOC}: the pre-registration (addendum C change 5) must exist first")
    src_dir = TU.attempt_dir(source_attempt, root)
    info = TU._attempt_doc(source_attempt, root)
    src_cfg_path = os.path.join(src_dir, "config.json")
    src_cfg = TU._read_json(src_cfg_path)
    if src_cfg.get("evaluation_only"):
        raise ValueError(f"{source_attempt} is itself an evaluation-only attempt (models of "
                         f"{src_cfg.get('source_attempt')}); name the attempt that trained the models")
    src_obs = src_cfg.get("obs", D.BASE_ARM)
    listed = {m["name"]: m for m in info["models"]}
    names = list(models) if isinstance(models, (list, tuple)) else models
    pr = _problems(names, listed, source_attempt, obs, src_obs)
    if pr:
        raise ValueError("evaluation-only attempt refused: " + "; ".join(pr))
    want = TU._profile_spaces(obs)
    made = []                                                    # every file read and checked before any write
    for name in names:
        m = listed[name]
        with open(m["path"], "rb") as fh:
            raw = fh.read()
        sha = hashlib.sha256(raw).hexdigest()[:16]
        if sha != m["sha16"]:
            raise ValueError(f"{m['path']} changed since it was listed in {source_attempt}: sha16 {sha}, listed "
                             f"{m['sha16']}")
        try:
            got = TU._zip_spaces(m["path"], os.path.getmtime(m["path"]))
        except Exception as exc:                                 # not an SB3 zip
            raise ValueError(f"{m['path']}: cannot read its spaces ({type(exc).__name__}: {exc})") from exc
        if got != want:
            raise ValueError(f"{source_attempt} {name} has observation and action spaces {got}, unlike the obs "
                             f"profile {obs} {want}; refused (no expansion for an evaluation)")
        path = os.path.abspath(os.path.join(out, "checkpoints", f"{name}.zip"))
        made.append(({"name": name, "path": TU._posix(path), "sha16": m["sha16"], "steps": int(m["steps"])}, m, raw))
    src_doc = next(p for p in (os.path.join(src_dir, n) for n in SOURCE_DOCS) if os.path.isfile(p))
    nav_over = {k: v for k, v in (src_cfg.get("env_overrides") or {}).items() if k not in TU.REVISIT_KEYS}
    kind = KIND.format(source_attempt, obs)
    note = (f"{NOTE}: byte copies of {', '.join(names)} of {source_attempt} (trained with the observation profile "
            f"{src_obs}), flown with the observation profile {obs}")
    cfg = dict(src_cfg, id=attempt_id, obs=obs, env=dict(P.E2E_ENV[obs], **nav_over), imported=True,
               evaluation_only=True, kind=kind, source_attempt=source_attempt, source_obs=src_obs,
               models_copied=list(names), notes=note, user_ruling=ruling)
    rows = [row for row, _m, _raw in made]
    doc = {"format": TU.IMPORT_FORMAT, "attempt": attempt_id, "kind": kind,
           "source": f"dr_isaac_reprofile.make_attempt on the models of {source_attempt}",
           "partial": bool(info.get("partial")), "arm": src_cfg.get("base_arm"), "seed": src_cfg.get("seed"),
           "obs": obs, "source_obs": src_obs, "note": note, "user_ruling": ruling,
           "source_attempt": {"id": source_attempt, "document": TU._posix(os.path.abspath(src_doc)),
                              "sha16": T.sha16(src_doc), "config_sha16": T.sha16(src_cfg_path),
                              "steps": info.get("steps"), "wall_s": info.get("wall_s")},
           "copies": {row["name"]: {"source": m["path"], "sha16": m["sha16"]} for row, m, _raw in made},
           "steps": max(r["steps"] for r in rows), "steps_trained": 0, "wall_s": 0.0, "device": None,
           "protocol_doc_sha16": T.sha16(D.PROTOCOL_DOC), "split_sha16": info.get("split_sha16"), "models": rows,
           "imported": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": T._versions(), "code_sha16": code_hashes()}
    os.makedirs(os.path.join(out, "checkpoints"))
    for row, _m, raw in made:
        T.write_new(row["path"], raw)
    T.write_new(os.path.join(out, "config.json"), T.json_bytes(cfg))
    data = T.json_bytes(doc)
    T.write_new(os.path.join(out, "import.json"), data)
    counts = (f"user ruling: {ruling}" if ruling else "its rows do not count for the stop rule or the selection "
              "without the user's ruling")
    TU._log_line(f"dr_isaac_reprofile make {attempt_id}: {NOTE}; {', '.join(names)} of {source_attempt} "
                 f"({src_obs}) copied to fly with {obs}; {counts} -> {TU._posix(out)}")
    return json.loads(data)


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="An attempt's models flown with another observation profile, as an "
                                             "evaluation-only attempt (strategy 5)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="write the attempt; then run dr_isaac_tune.py validate on it")
    m.add_argument("--id", required=True, help="id of the new attempt")
    m.add_argument("--source", required=True, help="id of the attempt whose models are flown")
    m.add_argument("--models", required=True, help="comma list of model names, e.g. ckpt_2000000,ckpt_4000000,final")
    m.add_argument("--obs", required=True, help=f"observation profile, one of {', '.join(TU.OBS_PROFILES)}")
    m.add_argument("--root", default=None, help="default work/out/samedata/drone/isaac_train/tuning")
    m.add_argument("--ruling", default=None, help="the user's ruling (who, when, what) that the rows count for the "
                                                 "stop rule and the selection; only the user gives it")
    args = ap.parse_args(argv)
    TU._below_normal()
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    try:
        doc = make_attempt(args.id, args.source, names, args.obs, root=args.root, ruling=args.ruling)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))
    for r in doc["models"]:
        print(f"{doc['attempt']} {r['name']}: byte copy of {args.source} {r['name']} ({r['steps']} steps, sha16 "
              f"{r['sha16']}) -> {r['path']}")
    tune = TU._posix(os.path.relpath(os.path.join(HERE, "dr_isaac_tune.py"), TU.REPO))
    root = "" if args.root is None else f" --root {args.root}"
    if not doc["user_ruling"]:
        print(f"note: without --ruling the rows of {doc['attempt']} are recorded but do not count for the stop rule "
              f"or the selection (s5/FIX.md)")
    print(f"next: python -B {tune} validate --attempt {doc['attempt']}{root}")


if __name__ == "__main__":
    main()
