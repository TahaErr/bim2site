"""One-shot confirmatory flight of the tuned drone model on the 40 held-out Isaac storey-draws.

Pre-registration docs/superpowers/specs/2026-12-21-lockin-protocol-addC-change5.md, amendment 2 (the binding rule): the
model selected by the tuning record is flown once on the 40 held-out storey-draws, deterministic; success is a mean
deterministic coverage of reachable columns of at least 0.90. Reported beside it: the sampled mode, refused steps with
their cause, the relative rule of change 4, the paired gain over e2e_mask_long on the same 40 and the planar validation
coverage. dr_isaac flies and scores, dr_train evaluates the planar storeys, dr_isaac_tune selects the model; none of
them is edited.

CLI:
    python -B scripts/samedata/dr_isaac_heldout.py plan [--user-stop]
    python -B scripts/samedata/dr_isaac_heldout.py fly --mode det|samp [--workers N] [--user-stop]
    python -B scripts/samedata/dr_isaac_heldout.py planar --mode det|samp [--workers N]
    python -B scripts/samedata/dr_isaac_heldout.py score
Order: fly det, then fly samp, planar det and planar samp in any order, then score.

Outputs, each written once, in OUT (work/out/samedata/drone/isaac/heldout), with <run> = ho_<attempt>_<model>:
    models/e2e_isaac_ft_seed0.zip (copy of the selected model), <run>_det/ (episode files) and <run>_det.json,
    <run>_samp/ and <run>_samp.json, planar_det.json, planar_samp.json, score.json.
Every JSON document, the episode files included, carries a "heldout" block: this file's sha16, the protocol, the
selection (rule, record row, model path and sha16) and the size of the tuning record when the document was written.

Guards, all checked before any flight:
1. The model is dr_isaac_tune.select_model(read_record()), never given by hand. Without --user-stop its rule must be
   "first at the target". With it, the highest model is accepted only when every saved model of every attempt folder
   has its validation row (unvalidated), because a model that was never validated could be the highest one. The file
   must have the sha16 of the record row, and its attempt must use an observation profile of PROFILES (e2e_mask_long,
   e2e_mask_mem or e2e_mask_mem_nr, strategy 5: e2e_mask_mem with the heading-flag rules flag_fallback and
   no_reverse; an evaluation-only attempt of dr_isaac_reprofile has its own config with that profile). The policy
   e2e_isaac_ft flies here with the settings of that profile, which the selection names. An evaluation-only attempt
   is flown only with the user's ruling in its config (user_ruling): select_model does not count its rows without
   one, and the guard refuses it again here (s5/FIX.md). Its models count as validated for --user-stop.
2. One shot: once a det episode was flown, both modes keep that model whatever the record says later, so a partial run
   resumes its own model and the samp flight belongs to the det flight. A finished flight is never flown again, and a
   flight or model copy of another model in OUT refuses this one.
3. The storey-draws are dr_isaac.select_storeys(40, 0) with the pre-registered hash (dr_isaac_train.held_out).
4. The det flight comes before the samp flight, the planar evaluation and the score.

Builder choices:
- The policy name e2e_isaac_ft is registered in dr_policies when this module is imported (register), with the settings
  of e2e_mask_long; dr_policies.py stays unchanged. For the duration of a run _hooks registers it with the settings of
  the selected attempt's observation profile. Spawned workers of dr_isaac and dr_train do not import this module by
  themselves, so _hooks also replaces their initializers by functions of this module, which register the same profile
  in the worker. The same hooks add the "heldout" block to the documents those modules write.
- Everything after the first det episode takes the selection from the files of that flight instead of selecting again,
  so that all outputs belong to the model that was flown. A flight below the target still needs --user-stop each time.
- A run that failed before its first episode file has written the model copy, so it keeps other models out as well.
- The planar evaluation waits for the det flight, because planar_det.json is written once.
- score needs all four documents (both flights and both planar evaluations), because score.json is written once.
- baseline_code_differs in score.json names the files that changed between the baseline run and this flight. When the
  memory features are moved in first, these are dr_env.py, dr_nets.py and dr_policies.py. With the option off, both
  versions gave the same observations and the same flight of e2e_mask_long on training storey-draws (checked on
  21 Dec 2026, before the move), so the baseline is not flown again.
- This tool writes no LOG.md line; the controller logs the runs.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dr_isaac_train as D  # noqa: E402  (also puts scripts/cmp728 and scripts/isaac on sys.path)
import dr_isaac as I  # noqa: E402
import dr_isaac_tune as U  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_score as S  # noqa: E402
import dr_train as T  # noqa: E402

NAME = "e2e_isaac_ft"
BASE = D.BASE_ARM                  # "e2e_mask_long": the default settings of the tuned model, and the paired baseline
PROFILES = (BASE, "e2e_mask_mem", "e2e_mask_mem_nr")  # the observation profiles a selected attempt may have
MODEL_KEY = f"{NAME}_seed{I.MODEL_SEED}"
OUT = os.path.join(I.ISAAC_OUT, "heldout")
MODES = ("det", "samp")
BASE_DOCS = {"det": os.path.join(I.ISAAC_OUT, "fd40_det.json"), "samp": os.path.join(I.ISAAC_OUT, "fd40_stoch.json")}
CONTEXT = ("greedy", "hybrid", "oracle")
AT_TARGET = "first at the target"  # dr_isaac_tune.select_model's rule for a counting row at the target
SCORE_FORMAT = "drone-isaac-heldout-score/1"
SUCCESS_RULE = "mean deterministic coverage of reachable columns of at least 0.90 on the 40 held-out storey-draws"
_FLIGHT = re.compile(r"(ho_.+)_(?:det|samp)(?:\.json)?")


# ------------------------------------------------------------------------------------------------ registration
def register(obs=None) -> None:
    """Add NAME to dr_policies.POLICIES, LEARNED and E2E_ENV with the settings of the observation profile obs (one of
    PROFILES). None takes e2e_mask_long and leaves an earlier registration as it is, so a second import changes
    nothing. ValueError when dr_policies has NAME with other settings than those of PROFILES."""
    if obs is not None and obs not in PROFILES:
        raise ValueError(f"{NAME} flies with one of the profiles {PROFILES}, got {obs!r}")
    have = P.E2E_ENV.get(NAME)
    if have is not None and all(have != P.E2E_ENV[p] for p in PROFILES):
        raise ValueError(f"dr_policies.E2E_ENV already holds {NAME} with other settings than {' or '.join(PROFILES)}")
    if have is None or obs is not None:
        P.E2E_ENV[NAME] = dict(P.E2E_ENV[obs or BASE])
    for field in ("POLICIES", "LEARNED"):
        if NAME not in getattr(P, field):
            setattr(P, field, getattr(P, field) + (NAME,))


register()


def _stamp_writes(block: dict) -> None:
    """From now on every document that dr_isaac or dr_train eval writes in this process carries block as "heldout"."""
    write, to_bytes = I.write_new_json, T.json_bytes
    I.write_new_json = lambda path, obj, indent=None: write(path, dict(obj, heldout=block), indent)
    T.json_bytes = lambda obj: to_bytes(dict(obj, heldout=block))


def _obs_of(block: dict) -> str:
    """The observation profile of the block's selection (e2e_mask_long when it names none)."""
    return (block.get("selection") or {}).get("obs") or BASE


def _init_nav_worker(block: dict) -> None:
    """dr_isaac's worker initializer; unpickling it imports this module, and register gives NAME the settings of the
    selection's observation profile in the worker."""
    register(_obs_of(block))
    I._init_nav_worker()
    _stamp_writes(block)


def _init_planar_worker(obs: str, models_dir: str, deterministic: bool) -> None:
    """dr_train's worker initializer, with the registration as in _init_nav_worker."""
    register(obs)
    T._init_worker(models_dir, deterministic)


@contextlib.contextmanager
def _hooks(block: dict):
    """Within the block, NAME has the settings of the selection's observation profile here and in spawned workers of
    dr_isaac and dr_train, which start with this module's initializers, and the documents of this process and of the
    dr_isaac workers carry block. Everything is restored on exit."""
    saved, settings = (I._init_nav_worker, I.write_new_json, T._init_worker, T.json_bytes), P.E2E_ENV[NAME]
    obs = _obs_of(block)
    register(obs)
    I._init_nav_worker = functools.partial(_init_nav_worker, block)
    T._init_worker = functools.partial(_init_planar_worker, obs)
    _stamp_writes(block)
    try:
        yield
    finally:
        I._init_nav_worker, I.write_new_json, T._init_worker, T.json_bytes = saved
        P.E2E_ENV[NAME] = settings


# ------------------------------------------------------------------------------------------------ selection
def _attempts() -> list:
    """The attempt folders of the tuning."""
    return sorted(e.name for e in os.scandir(U.TUNING_OUT) if e.is_dir()) if os.path.isdir(U.TUNING_OUT) else []


def unvalidated() -> list:
    """"<attempt> <model>" of every saved model without a full validation row: checkpoints of an attempt that still
    trains and models of a finished or failed attempt that was not validated. A full row that does not count (an
    evaluation-only attempt without the user's ruling) is a validation all the same."""
    done = {(r["attempt"], r["model"]) for r in U.read_record() if U._validated(r)}
    out = []
    for a in _attempts():
        try:
            models = U.attempt_models(a)
        except FileNotFoundError:                   # no document: still training, or killed
            models = U._checkpoints(os.path.join(U.attempt_dir(a), "checkpoints"))
        out += [f"{a} {m['name']}" for m in models if (a, m["name"]) not in done]
    return out


def select(user_stop: bool = False) -> dict:
    """Guard 1: {"rule", "user_stop", "row", "obs", "model": {"path", "sha16"}} of the det flight in OUT once an
    episode of it was flown (guard 2), else of the tuning record's selection. obs is the attempt's observation profile,
    the settings NAME flies with."""
    flown = _flown_selection()
    sel = flown or U.select_model(U.read_record())
    if sel is None:
        raise ValueError("the tuning record has no fully validated model")
    row = sel["row"]
    what = f"{row['attempt']} {row['model']} (det {row['det_coverage']:.3f})"
    if sel["rule"] != AT_TARGET and not user_stop:
        raise ValueError(f"{what} is below the target {U.TARGET:.2f} (rule \"{sel['rule']}\"); --user-stop accepts it "
                         f"once the user has stopped the tuning")
    if flown:
        return flown
    left = unvalidated() if sel["rule"] != AT_TARGET else []
    if left:
        raise ValueError(f"{what} is the highest validated model, but saved models were never validated: "
                         f"{', '.join(left)}; end those attempts and validate them first (dr_isaac_tune validate)")
    hits = [m for m in U.attempt_models(row["attempt"]) if m["name"] == row["model"]]
    if len(hits) != 1:
        raise ValueError(f"{what}: {len(hits)} models of that name in the attempt's document")
    path = hits[0]["path"]
    got = {"attempt document": hits[0]["sha16"], "file": T.sha16(path)}
    for where, sha in got.items():
        if sha != row["model_sha16"]:
            raise ValueError(f"{what}: the record has model sha16 {row['model_sha16']}, the {where} {sha} ({path})")
    cfg = U._read_json(os.path.join(U.attempt_dir(row["attempt"]), "config.json"))
    obs = cfg.get("obs", BASE)
    if cfg.get("evaluation_only") and not cfg.get("user_ruling"):
        raise ValueError(f"{what}: evaluation-only attempt (models of {cfg.get('source_attempt')} flown with {obs}) "
                         f"without the user's ruling; its rows never count (s5/FIX.md)")
    if obs not in PROFILES:
        raise ValueError(f"{what}: its attempt uses the observation profile {obs}; {NAME} flies here with "
                         f"{' or '.join(PROFILES)}")
    return {"rule": sel["rule"], "user_stop": bool(user_stop), "row": row, "obs": obs,
            "model": {"path": D._posix(path), "sha16": row["model_sha16"]}}


def record_size() -> dict:
    """Attempts and models in the tuning record now, and the attempt folders without a validated model (training,
    failed or not validated yet); the row of a failed run counts as an attempt but holds no model."""
    rows = U.read_record()
    models = [r for r in rows if not r.get("failed")]
    done = {r["attempt"] for r in models}
    return {"attempts": len({r["attempt"] for r in rows}), "models": len(models),
            "attempts_not_validated": [a for a in _attempts() if a not in done]}


def _block(selection: dict) -> dict:
    return {"tool": "dr_isaac_heldout.py", "tool_sha16": T.sha16(os.path.abspath(__file__)),
            "protocol": f"{D.PROTOCOL_REF}, amendment 2", "protocol_doc_sha16": T.sha16(D.PROTOCOL_DOC),
            "selection": selection, "tuning_record": record_size()}


def _run_name(selection: dict) -> str:
    return f"ho_{selection['row']['attempt']}_{selection['row']['model']}"


# ------------------------------------------------------------------------------------------------ guards 2 to 4
def _doc_path(name: str) -> str:
    return os.path.join(OUT, name + ".json")


def _model_copy() -> str:
    return T.model_paths(NAME, I.MODEL_SEED, os.path.join(OUT, "models"))[0]


def _flown_runs() -> list:
    """The runs with a finished or partial flight of either mode in OUT."""
    names = os.listdir(OUT) if os.path.isdir(OUT) else []
    return sorted({m[1] for m in map(_FLIGHT.fullmatch, names) if m})


def _flown_selection():
    """The selection of the det flight in OUT, from its document or, for a partial flight, from an episode file; None
    when no det episode was flown."""
    for run in _flown_runs():
        doc = _doc_path(f"{run}_det")
        episodes = sorted(glob.glob(os.path.join(glob.escape(OUT), f"{run}_det", "*.json")))
        if os.path.isfile(doc) or episodes:
            return I._read_json(doc if os.path.isfile(doc) else episodes[0])["heldout"]["selection"]
    return None


def check_flight(selection: dict, mode: str) -> str:
    """Guards 2 to 4 for a flight of the selected model; returns its run name. Nothing is flown or written."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    run, sha = _run_name(selection), selection["model"]["sha16"]
    D.held_out()                                     # guard 3: ValueError naming both hashes on a mismatch
    others = [r for r in _flown_runs() if r != run]
    if others:
        raise ValueError(f"one shot: {OUT} already holds a flight of {others[0]}; {run} is refused")
    if os.path.isfile(_model_copy()) and T.sha16(_model_copy()) != sha:
        raise ValueError(f"one shot: {_model_copy()} is another model than {run} (sha16 {sha}); refused")
    if os.path.exists(_doc_path(f"{run}_{mode}")):
        raise FileExistsError(f"{_doc_path(f'{run}_{mode}')} exists; the {mode} flight is done and never repeated")
    if mode != "det" and not os.path.exists(_doc_path(f"{run}_det")):
        raise ValueError(f"{run}: the det flight comes first ({_doc_path(f'{run}_det')} is missing)")
    return run


def _flown_det() -> tuple:
    """(run, document) of the finished det flight in OUT; ValueError when there is none."""
    runs = [r for r in _flown_runs() if os.path.isfile(_doc_path(f"{r}_det"))]
    if len(runs) != 1:
        raise ValueError(f"the det flight comes first: {OUT} holds {len(runs)} finished det flights")
    return runs[0], I._read_json(_doc_path(f"{runs[0]}_det"))


# ------------------------------------------------------------------------------------------------ flights
def fly(mode: str, user_stop: bool = False, workers: int = 1, progress: bool = False) -> dict:
    """Fly the selected model once on the 40 held-out storey-draws (dr_isaac.nav_run, which resumes a partial run);
    returns the document as written."""
    selection = select(user_stop)
    run = check_flight(selection, mode)
    block = _block(selection)
    copy, sha = _model_copy(), selection["model"]["sha16"]
    if not os.path.exists(copy):
        source = selection["model"]["path"]
        if T.sha16(source) != sha:                  # before the write: the copy is written once
            raise ValueError(f"{source} is not the selected model any more (sha16 {sha})")
        with open(source, "rb") as fh:
            data = fh.read()
        os.makedirs(os.path.dirname(copy), exist_ok=True)
        T.write_new(copy, data)
    if T.sha16(copy) != sha:
        raise ValueError(f"{copy} is not the selected model (sha16 {sha})")
    with _hooks(block):
        return I.nav_run(f"{run}_{mode}", [NAME], stochastic=mode == "samp", workers=workers,
                         models_dir=os.path.dirname(copy), root=OUT, progress=progress)


def planar(mode: str, workers: int = 1) -> dict:
    """dr_train eval of the flown model on the planar validation storeys (2000-2019 at three levels); returns
    planar_<mode>.json as written."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    run, det = _flown_det()
    dst, copy, sha = _doc_path(f"planar_{mode}"), _model_copy(), det["heldout"]["selection"]["model"]["sha16"]
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} exists; outputs are never overwritten")
    if T.sha16(copy) != sha:
        raise ValueError(f"{copy} is not the model of {run}_det (sha16 {sha})")
    args = ["eval", "--out", f"planar_{mode}", "--out-dir", OUT, "--models", os.path.dirname(copy), "--policies", NAME,
            "--seeds", str(I.MODEL_SEED), "--levels", ",".join(I.PLANAR_LEVELS),
            "--storeys", ",".join(str(k) for k in I.PLANAR_SEEDS), "--workers", str(int(workers))]
    with _hooks(_block(det["heldout"]["selection"])):
        T.main(args + (["--stochastic"] if mode == "samp" else []))
    return I._read_json(dst)


# ------------------------------------------------------------------------------------------------ score
def reached(coverage) -> bool:
    """Amendment 2: a mean coverage of at least 0.90 (the tolerance 1e-9 only absorbs float rounding)."""
    return bool(coverage is not None and coverage >= U.TARGET - U.TARGET_TOL)


def merge_rows(nav: dict, base: dict) -> list:
    """The tuned model's rows plus those of e2e_mask_long and CONTEXT in base (the change 4 run), for paired
    comparisons. ValueError unless both runs have the same evaluation mode and every policy flew the same storey-draws
    (key and fingerprint per storey_seed) once each."""
    if bool(nav["deterministic"]) != bool(base["deterministic"]):
        raise ValueError("the tuned model's run and the baseline run have different evaluation modes")
    rows = list(nav["rows"])
    if {r["policy"] for r in rows} != {NAME}:
        raise ValueError(f"the held-out run must hold the rows of {NAME} only")
    rows += [r for r in base["rows"] if r["policy"] in (BASE,) + CONTEXT]
    if BASE not in {r["policy"] for r in rows}:
        raise ValueError(f"the baseline run has no rows of {BASE}")
    where = {p: sorted((r["storey_seed"], r["key"], r["fingerprint"]) for r in rows if r["policy"] == p)
             for p in {r["policy"] for r in rows}}
    for p, got in where.items():
        if got != where[NAME] or len({w[0] for w in got}) != len(got):
            raise ValueError(f"{p} and {NAME} did not fly the same storey-draws once each; no paired comparison")
    return rows


def _coverage(rows, policy: str) -> float:
    return S.group_means([r for r in rows if r["policy"] == policy])[(policy, "all")]["coverage"]


def _code_differs(a: dict, b: dict) -> list:
    """The files whose hash is not the same in the two code_sha16 records, sorted by name."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def score_mode(nav: dict, planar_doc: dict, base: dict) -> dict:
    """One evaluation mode: coverage, refused steps, the change 4 rule, the paired gain over e2e_mask_long, the
    per-storey means and dr_isaac.score_docs' groups, comparisons and pier split of the merged rows."""
    rows = merge_rows(nav, base)
    got = I.score_docs(dict(nav, rows=rows), planar_doc, NAME)
    rule = got["pass_rule"]
    storeys = sorted({r["storey"] for r in nav["rows"]})
    per_storey = [{"storey": k, "n": sum(r["storey"] == k for r in nav["rows"]),
                   "coverage": _coverage([r for r in nav["rows"] if r["storey"] == k], NAME)} for k in storeys]
    gain = [dict(a=NAME, b=BASE, metric=m, level=I.LEVEL, **S.paired(rows, NAME, BASE, m, I.LEVEL))
            for m in I.SCORE_METRICS]
    return {"coverage": rule["e2e_cov"], "refused_total": rule["refused_total"],
            "refused_sensor_mismatch_total": rule["refused_sensor_mismatch_total"], "relative_rule": rule,
            f"gain_over_{BASE}": gain, "per_storey": per_storey, "groups": got["groups"],
            "comparisons": [c for c in got["comparisons"] if c["n"]], "split": got["split"],
            "baseline_same_code": base.get("code_sha16") == nav.get("code_sha16"),
            "baseline_code_differs": _code_differs(base.get("code_sha16") or {}, nav.get("code_sha16") or {})}


def score() -> dict:
    """Score the finished flights once into score.json (module docstring); returns the document as written."""
    run, det = _flown_det()
    dst = _doc_path("score")
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} exists; outputs are never overwritten")
    paths = {f"{kind}_{m}": p for m in MODES for kind, p in (("flight", _doc_path(f"{run}_{m}")),
                                                             ("planar", _doc_path(f"planar_{m}")),
                                                             ("baseline", BASE_DOCS[m]))}
    missing = [p for p in paths.values() if not os.path.isfile(p)]
    if missing:
        raise ValueError(f"the score needs both flights and both planar evaluations; missing: {', '.join(missing)}")
    docs = {k: I._read_json(p) for k, p in paths.items()}
    selection = det["heldout"]["selection"]
    for m in MODES:
        nav = docs[f"flight_{m}"]
        listed = D.list_sha16([(s["draw"], s["storey"]) for s in nav["storeys"]])
        if listed != D.TEST_SHA16:
            raise ValueError(f"{paths[f'flight_{m}']}: its storey list has sha16 {listed}, not {D.TEST_SHA16}")
        if nav["models"][MODEL_KEY]["sha16"] != selection["model"]["sha16"]:
            raise ValueError(f"{paths[f'flight_{m}']}: flown with another model than the det flight's selection")
    modes = {m: score_mode(docs[f"flight_{m}"], docs[f"planar_{m}"], docs[f"baseline_{m}"]) for m in MODES}
    cov = modes["det"]["coverage"]
    out = {"format": SCORE_FORMAT, "run": run, "policy": NAME,
           "success": {"rule": SUCCESS_RULE, "target": U.TARGET, "tolerance": U.TARGET_TOL, "det_coverage": cov,
                       "passed": reached(cov), "sampled_coverage": modes["samp"]["coverage"],
                       "n_storey_draws": len(docs["flight_det"]["rows"])},
           "modes": modes, "context": {p: _coverage(docs["baseline_det"]["rows"], p) for p in CONTEXT},
           "n_boot": S.N_BOOT, "boot_seed": S.BOOT_SEED, "heldout": _block(selection),
           "sources": {k: {"path": D._posix(p), "sha16": T.sha16(p)} for k, p in paths.items()}}
    I.write_new_json(dst, out, indent=1)
    return I._read_json(dst)


# ------------------------------------------------------------------------------------------------ plan and CLI
def plan(user_stop: bool = False) -> tuple:
    """(lines, ok): what fly would do now and every guard's result; ok when a flight is allowed. Writes nothing."""
    lines, chosen, ok = [], None, False

    def guard(name, fn):
        try:
            text = fn()
        except (ValueError, FileExistsError, FileNotFoundError) as e:
            lines.append(f"{name}: REFUSED: {e}")
            return False
        lines.append(f"{name}: ok: {text}")
        return True

    def selection():
        nonlocal chosen
        chosen = select(user_stop)
        return (f"{chosen['row']['attempt']} {chosen['row']['model']}, det {chosen['row']['det_coverage']:.3f} on the "
                f"validation storey-draws, rule \"{chosen['rule']}\", sha16 {chosen['model']['sha16']} "
                f"({chosen['model']['path']}), observation profile {chosen.get('obs', BASE)}")

    def flight(mode):
        run = check_flight(chosen, mode)
        folder = os.path.join(OUT, f"{run}_{mode}")
        there = sum(n.endswith(".json") for n in os.listdir(folder)) if os.path.isdir(folder) else 0
        return (f"would fly {run}_{mode}: {NAME} on {I.N_STOREYS} storey-draws ({there} already flown) -> "
                f"{D._posix(folder)}.json")

    guard("selection", selection)
    guard("storey-draws", lambda: f"{len(D.held_out())} held-out storey-draws, sha16 {D.TEST_SHA16}")
    for mode in MODES if chosen else ():
        ok = guard(f"{mode} flight", functools.partial(flight, mode)) or ok
    size = record_size()
    lines.append(f"tuning record: {size['attempts']} attempts, {size['models']} models; attempts not validated: "
                 f"{', '.join(size['attempts_not_validated']) or 'none'}")
    return lines, ok


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="One-shot confirmatory flight of the tuned drone model on the 40 "
                                             "held-out Isaac storey-draws (addendum C change 5, amendment 2)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"plan": sub.add_parser("plan", help="print what would be flown and every guard result; writes nothing"),
            "fly": sub.add_parser("fly", help="fly the selected model once on the 40 held-out storey-draws"),
            "planar": sub.add_parser("planar", help="evaluate the flown model on the planar validation storeys"),
            "score": sub.add_parser("score", help="score the finished flights into score.json")}
    for name in ("plan", "fly"):
        cmds[name].add_argument("--user-stop", action="store_true",
                                help="the user has stopped the tuning: accept the best model below the target")
    for name in ("fly", "planar"):
        cmds[name].add_argument("--mode", choices=MODES, required=True)
        cmds[name].add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "plan":
            lines, ok = plan(args.user_stop)
            print("\n".join(lines))
            if not ok:
                raise SystemExit("dr_isaac_heldout plan: no flight is allowed now")
        elif args.cmd == "fly":
            doc = fly(args.mode, args.user_stop, args.workers, progress=True)
            sel = doc["heldout"]["selection"]
            print(f"dr_isaac_heldout fly {args.mode}: {_run_name(sel)}, rule \"{sel['rule']}\", {len(doc['rows'])} "
                  f"storey-draws ({doc['episodes_flown']} flown, {doc['episodes_reused']} reused)")
        elif args.cmd == "planar":
            doc = planar(args.mode, args.workers)
            print(f"dr_isaac_heldout planar {args.mode}: {len(doc['rows'])} episodes")
        else:
            doc = score()
            s, rel = doc["success"], doc["modes"]["det"]["relative_rule"]
            print(f"dr_isaac_heldout score {doc['run']} (rule \"{doc['heldout']['selection']['rule']}\"): "
                  f"{'PASS' if s['passed'] else 'FAIL'}, deterministic coverage {s['det_coverage']:.4f} against "
                  f"{s['target']:.2f}; sampled {s['sampled_coverage']:.4f}; relative rule "
                  f"{'PASS' if rel['passed'] else 'FAIL'}")
    except (ValueError, FileExistsError, FileNotFoundError, RuntimeError) as e:
        raise SystemExit(f"dr_isaac_heldout {args.cmd}: {e}")


if __name__ == "__main__":
    # run through the importable module, so that spawned workers get its functions by reference
    import dr_isaac_heldout
    dr_isaac_heldout.main()
