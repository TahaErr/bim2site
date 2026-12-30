"""Weight averages of the saved checkpoints of one training run as a tuning attempt (addendum C change 5, amendment 2).

Stochastic weight averaging after the fact (Izmailov et al. 2018; for deep RL, Nikishin et al. 2018): the policy
weights of several checkpoints of one run are averaged uniformly and the average is judged like any other model of the
tuning. Nothing is trained and no storey-draw is loaded or flown here. The reason to try it: the deterministic
validation coverage of attempt a1_ft4m swings between checkpoints (0.597, 0.639 and 0.717 at 3,000,000, 3,500,000 and
4,000,000 steps, 0.606 at the final model 5,888 steps later) while its sampled coverage stays at 0.89 to 0.97.

Public API:
    average_zips(paths, dst) -> {"dst", "sha16", "sources": [{"path", "sha16", "steps"}]}
    make_attempt(attempt_id, source_attempt, groups, root=None) -> the import document as written
    code_hashes()
    CLI: python -B scripts/samedata/dr_isaac_avg.py make --id --source --groups [--root]
         --groups is JSON text or the path of a JSON file (Windows PowerShell 5.1 strips the double quotes of inline
         JSON, so use a file there): {"avg_a_b": ["ckpt_a", "ckpt_b"], ...}
    Validation is dr_isaac_tune's own, unchanged: python -B scripts/samedata/dr_isaac_tune.py validate --attempt <id>

Rules and builder choices:
- Only the policy's state dict is averaged. Every floating tensor becomes the uniform mean of the sources, summed in
  float64 and stored in its original dtype; a tensor of another type must be identical in all sources and is kept. The
  sources must have the same policy class and settings, observation and action spaces, keys, shapes and dtypes.
- The last source carries everything else in the zip (hyperparameters, schedules, spaces, step count). The optimizer
  state is reset: Adam's moments and step counts belong to the last source's weights, not to the average, so the
  state is stored empty and only the optimizer's settings are kept. Prediction does not use the optimizer; training
  further from such a zip starts with a fresh Adam.
- The policy has no batch normalisation, so no running statistics need another pass over data after averaging.
- make_attempt reads the source attempt from the same root. It must have finished (train.json or import.json); a
  failed or interrupted attempt, and an attempt that holds weight averages itself, are refused. Each source file must
  still have the sha16 and the step count listed there. Sources are taken in step order (the listed order at equal
  steps) whatever the order in the group, so the carrier is the source with the most steps.
- Every average is computed in memory before the attempt folder is made, so a refused group writes nothing. Files, each
  written once: <root>/<id>/models/<group>.zip, config.json (the source attempt's settings with this attempt's id) and,
  last, import.json in dr_isaac_tune's import format. The models are listed in the order of groups. That order is
  dr_isaac_tune's tie break when two averages of the same step count both reach the target, so fix it beforehand.
- wall_s is 0.0 (no training). total_steps and seed in config.json are the source run's; its training time is in
  import.json under source_attempt. One LOG.md line per attempt, through dr_isaac_tune.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dr_isaac_train as D  # noqa: E402
import dr_isaac_tune as TU  # noqa: E402
import dr_train as T  # noqa: E402

KIND = "weight average of {}"
RULE = ("uniform mean of the policy weights of the sources (float64 sum, original dtype); everything else from the "
        "source with the most steps; optimizer state reset")
SAME = ("policy_class", "policy_kwargs", "observation_space", "action_space")    # data records equal in all sources


def code_hashes() -> dict:
    return dict(TU.code_hashes(), **{"dr_isaac_avg.py": T.sha16(os.path.abspath(__file__))})


# ------------------------------------------------------------------------------------------------ averaging
def _read_zip(path: str) -> dict:
    """An SB3 zip on the CPU: raw bytes, sha16 of those bytes, step count, data record and policy state dict."""
    from stable_baselines3.common.save_util import load_from_zip_file
    with open(path, "rb") as fh:
        raw = fh.read()
    data, params, _ = load_from_zip_file(io.BytesIO(raw), device="cpu")
    if not data or "policy" not in params:
        raise ValueError(f"{TU._posix(path)}: not an SB3 model zip with a policy")
    return {"path": TU._posix(path), "sha16": hashlib.sha256(raw).hexdigest()[:16], "raw": raw, "data": data,
            "steps": int(data["num_timesteps"]), "policy": params["policy"]}


def _mismatches(ref: dict, other: dict) -> list:
    """What keeps two sources from being averaged: other data records (SAME), keys, shapes, dtypes, or a tensor that is
    not floating and differs."""
    import torch
    bad = [f"other {k}" for k in SAME if ref["data"].get(k) != other["data"].get(k)]
    a, b = ref["policy"], other["policy"]
    if set(a) != set(b):
        bad.append(f"other keys {sorted(set(a) ^ set(b))}")
    for k in a:
        if k not in b:
            continue
        if a[k].shape != b[k].shape:
            bad.append(f"{k} has shape {tuple(b[k].shape)}, not {tuple(a[k].shape)}")
        elif a[k].dtype != b[k].dtype:
            bad.append(f"{k} has dtype {b[k].dtype}, not {a[k].dtype}")
        elif not a[k].is_floating_point() and not torch.equal(a[k], b[k]):
            bad.append(f"{k} is not floating ({a[k].dtype}) and differs")
    return bad


def _average(paths) -> tuple:
    """(bytes of the averaged SB3 zip, [{path, sha16, steps}] of the sources); writes nothing."""
    import torch
    from stable_baselines3 import PPO
    paths = [str(p) for p in paths]
    if len(paths) < 2:
        raise ValueError(f"an average needs at least 2 sources, got {len(paths)}")
    src = [_read_zip(p) for p in paths]
    for s in src[1:]:
        bad = _mismatches(src[0], s)
        if bad:
            raise ValueError(f"{s['path']} cannot be averaged with {src[0]['path']}: " + "; ".join(bad))
    mean = {}
    for k, ref in src[0]["policy"].items():
        if not ref.is_floating_point():
            mean[k] = ref.clone()
            continue
        total = torch.zeros_like(ref, dtype=torch.float64)
        for s in src:
            total += s["policy"][k].to(torch.float64)
        mean[k] = (total / len(src)).to(ref.dtype)
        if not bool(torch.isfinite(mean[k]).all()):
            raise ValueError(f"the average of {k} is not finite")
    model = PPO.load(io.BytesIO(src[-1]["raw"]), device="cpu")          # the carrier: the last source
    model.policy.load_state_dict(mean, strict=True)
    model.policy.optimizer.state.clear()
    buf = io.BytesIO()
    model.save(buf)
    return buf.getvalue(), [{k: s[k] for k in ("path", "sha16", "steps")} for s in src]


def average_zips(paths, dst) -> dict:
    """Uniform weight average of the SB3 zips at paths (at least 2, module docstring), written once to dst as an SB3
    zip that dr_isaac_train._load_model loads; {"dst", "sha16", "sources"}. The last path is the carrier. ValueError
    for sources that do not match and FileExistsError for an existing dst, both before anything is written."""
    dst = str(dst)
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} exists: outputs are never overwritten")
    raw, sources = _average(paths)
    T.write_new(dst, raw)
    return {"dst": TU._posix(dst), "sha16": hashlib.sha256(raw).hexdigest()[:16], "sources": sources}


# ------------------------------------------------------------------------------------------------ attempt
def _check_groups(groups, listed: dict, source: str) -> list:
    """Problems of the groups: names (plain, distinct also without case because they are file names, unlike the source
    attempt's model names), unknown or repeated sources, fewer than 2 sources."""
    if not isinstance(groups, dict) or not groups:
        return [f"groups must be a non-empty object name -> list of model names, got {groups!r}"]
    pr = []
    if len({str(n).lower() for n in groups}) != len(groups):
        pr.append("group names must differ (also without case)")
    for name, members in groups.items():
        if not (isinstance(name, str) and T.PLAIN.fullmatch(name)):
            pr.append(f"group name {name!r} must be plain (letters, digits, _ and -)")
        elif name in listed:
            pr.append(f"group name {name} is a model name of {source}")
        if not isinstance(members, (list, tuple)) or not all(isinstance(m, str) for m in members):
            pr.append(f"group {name}: sources must be a list of model names, got {members!r}")
            continue
        unknown = [m for m in members if m not in listed]
        if unknown:
            pr.append(f"group {name}: {source} has no model {', '.join(unknown)} (it has {', '.join(listed)})")
        if len(set(members)) != len(members):
            pr.append(f"group {name}: a source is named twice")
        if len(members) < 2:
            pr.append(f"group {name}: an average needs at least 2 sources, got {len(members)}")
    return pr


def make_attempt(attempt_id: str, source_attempt: str, groups: dict, root=None) -> dict:
    """Write <root>/<attempt_id>/ (default root: the tuning folder) with one averaged model per group of the source
    attempt's models, a config.json and an import.json that dr_isaac_tune.validate_attempt reads (module docstring);
    returns the import document as written. FileExistsError for an existing id, FileNotFoundError for a source attempt
    that has not finished or a missing pre-registration, ValueError for a failed, interrupted or averaged source
    attempt, for bad groups and for source files that changed or do not match, all before anything is written."""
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
    if info.get("partial"):
        raise ValueError(f"{source_attempt} failed or was interrupted; only the models of a finished run are averaged")
    if info.get("kind"):
        raise ValueError(f"{source_attempt} is itself a {info['kind']}; average the checkpoints of one training run")
    listed = {m["name"]: m for m in info["models"]}
    pr = _check_groups(groups, listed, source_attempt)
    if pr:
        raise ValueError("weight averages refused: " + "; ".join(pr))
    t0 = time.time()
    order = {n: i for i, n in enumerate(listed)}
    made = []                                              # every average before anything is written
    for name, members in groups.items():
        rows = sorted((listed[m] for m in members), key=lambda m: (int(m["steps"]), order[m["name"]]))
        raw, sources = _average([m["path"] for m in rows])
        for m, s in zip(rows, sources, strict=True):
            if s["sha16"] != m["sha16"] or s["steps"] != int(m["steps"]):
                raise ValueError(f"{m['path']} changed since it was listed in {source_attempt}: sha16 {s['sha16']} at "
                                 f"{s['steps']} steps, listed {m['sha16']} at {m['steps']}")
        made.append((name, raw, [{k: m[k] for k in ("name", "path", "sha16", "steps")} for m in rows]))
    src_doc = next(p for p in (os.path.join(src_dir, n) for n in ("train.json", "import.json")) if os.path.isfile(p))
    src_cfg_path = os.path.join(src_dir, "config.json")
    src_cfg = TU._read_json(src_cfg_path)
    kind = KIND.format(source_attempt)
    models = [{"name": name, "path": TU._posix(os.path.abspath(os.path.join(out, "models", f"{name}.zip"))),
               "sha16": hashlib.sha256(raw).hexdigest()[:16], "steps": max(int(m["steps"]) for m in rows)}
              for name, raw, rows in made]
    cfg = dict(src_cfg, id=attempt_id, imported=True, kind=kind, source_attempt=source_attempt,
               averages={name: [m["name"] for m in rows] for name, _raw, rows in made},
               notes=f"{kind}: nothing trained here; the settings, total_steps and seed are those of {source_attempt}, "
                     f"the run the weights come from")
    doc = {"format": TU.IMPORT_FORMAT, "attempt": attempt_id, "kind": kind,
           "source": f"dr_isaac_avg.make_attempt on the models of {source_attempt}", "partial": False,
           "arm": src_cfg["base_arm"], "seed": src_cfg.get("seed"), "rule": RULE,
           "source_attempt": {"id": source_attempt, "document": TU._posix(os.path.abspath(src_doc)),
                              "sha16": T.sha16(src_doc), "config_sha16": T.sha16(src_cfg_path),
                              "steps": info.get("steps"), "wall_s": info.get("wall_s")},
           "averages": {name: {"sources": rows, "carrier": rows[-1]["name"]} for name, _raw, rows in made},
           "steps": max(m["steps"] for m in models), "steps_trained": 0, "wall_s": 0.0, "device": "cpu",
           "averaging_s": round(time.time() - t0, 1), "protocol_doc_sha16": T.sha16(D.PROTOCOL_DOC),
           "split_sha16": info.get("split_sha16"), "models": models,
           "imported": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": T._versions(), "code_sha16": code_hashes()}
    os.makedirs(os.path.join(out, "models"))
    for m, (_name, raw, _rows) in zip(models, made, strict=True):
        T.write_new(m["path"], raw)
    T.write_new(os.path.join(out, "config.json"), T.json_bytes(cfg))
    data = T.json_bytes(doc)
    T.write_new(os.path.join(out, "import.json"), data)
    parts = ", ".join(f"{name} ({'+'.join(m['name'] for m in rows)})" for name, _raw, rows in made)
    TU._log_line(f"dr_isaac_avg make {attempt_id}: {kind}, {parts}; nothing trained -> {TU._posix(out)}")
    return json.loads(data)


# ------------------------------------------------------------------------------------------------ CLI
def _groups_arg(text: str):
    """The groups of --groups: JSON text, or the path of a JSON file."""
    if os.path.isfile(text):
        return TU._read_json(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--groups is neither a file nor JSON ({exc}): {text}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Weight averages of one run's checkpoints as a tuning attempt (change 5, "
                                             "amendment 2)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="write an attempt of averaged models; then run dr_isaac_tune.py validate on it")
    m.add_argument("--id", required=True, help="id of the new attempt")
    m.add_argument("--source", required=True, help="id of the finished attempt whose models are averaged")
    m.add_argument("--groups", required=True,
                   help='JSON text or a JSON file: {"avg_a_b": ["ckpt_a", "ckpt_b"], ...}')
    m.add_argument("--root", default=None, help="default work/out/samedata/drone/isaac_train/tuning")
    args = ap.parse_args(argv)
    TU._below_normal()
    try:
        doc = make_attempt(args.id, args.source, _groups_arg(args.groups), root=args.root)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))
    for r in doc["models"]:
        print(f"{doc['attempt']} {r['name']}: {', '.join(s['name'] for s in doc['averages'][r['name']]['sources'])} "
              f"({r['steps']} steps, sha16 {r['sha16']}) -> {r['path']}")


if __name__ == "__main__":
    main()
