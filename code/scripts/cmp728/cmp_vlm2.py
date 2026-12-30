"""cmp_vlm2.py -- CMP 728 comparison study, second round (protocol D124 (a) 2 and (b) 6): the VLM runs.

  python -B scripts/cmp728/cmp_vlm2.py part2 --source real|twin --group 0..4 [--dry-run]
  python -B scripts/cmp728/cmp_vlm2.py assemble --source real|twin
  python -B scripts/cmp728/cmp_vlm2.py seed --seed 1|2
  python -B scripts/cmp728/cmp_vlm2.py freeze --item vlmcv|vlmseeds

Everything about the model (pinned offline snapshot, LoRA, batch building, readout, adapter check, GPU guard, CSV
writing) is the frozen cmp_vlm.py, imported and never edited. Where cmp_vlm is hard-wired to its three answer words
or to seed 0, its module values are replaced for the length of a `with` block (two_words, seeded) and put back.

part2: one fine-tune per test group g, real against twin, two answer words (formwork, concrete).
  Rows: lists/cmp2_<source>.csv, group != g, label formwork or concrete. Per column at most 24 views, the ones at
  round(linspace(0, n-1, 24)) of the column's views sorted by views.json `t` (duplicates dropped). Formwork rows are
  repeated in order until there are at least ceil(n_concrete / 3). One permutation with numpy default_rng(0). The
  real and the twin run of a group get the same view_items in the same order (asserted before every run).
  Output: adapter cmp/vlm/cmp2_vlm3b_<source>_g<g>/ with train_log.json (rows per floor, never per label), and
  cmp/r2/vlm/cmp2_vlm3b_<source>_g<g>.csv: both variants' course crops whose column is in group g (g = 0: also the
  columns without a group), two-word readout, p_starter_bars = 0. A run whose adapter is complete but whose
  prediction file is missing only predicts.
assemble: the five group files -> preds_cmp/<variant>/cmp2_vlm3b_<source>_seed0.csv, each crop exactly once.
seed: cmp_vlm's own train and predict for cmp1_vlm3b_gercekci with seed 1 or 2: the same drawn rows (draw_rows, its
  seed 0), permuted with default_rng(seed), torch seeded with the seed. Adapter cmp/vlm/cmp1_vlm3b_gercekci_s<k>/,
  predictions preds_cmp/ and preds_cmp_restricted/ <variant>/cmp1_vlm3b_gercekci_seed<k>.csv.
freeze: freeze/cmp_r2_vlmcv.sha256 or freeze/cmp_r2_vlmseeds.sha256; every file must exist; never rewritten.

Guards: cmp_vlm's GPU guard (no model while an ollama / llama process is on the GPU); this script never talks to
Ollama. No output is overwritten. Nothing is printed or logged per label: rows per floor only.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp_vlm as V      # noqa: E402  (frozen round-1 module)

ROOT, CMP = V.ROOT, V.CMP
VIEWS_JSON = os.path.join(ROOT, "work", "out", "main_finding", "views", "views.json")

SOURCES = ("real", "twin")
N_GROUPS = 5
CAP_VIEWS = 24
WORDS2 = ("formwork", "concrete")
SENTENCE3 = "Answer with one word: concrete, formwork or starter."
SENTENCE2 = "Answer with one word: formwork or concrete."
assert V.PROMPT.count(SENTENCE3) == 1
PROMPT2 = V.PROMPT.replace(SENTENCE3, SENTENCE2)
SEEDS = (1, 2)
N_PER_VARIANT = 300


def cv_name(source: str) -> str:
    if source not in SOURCES:
        raise SystemExit(f"refused: unknown source {source!r}")
    return f"cmp2_vlm3b_{source}"


def list_path(out: str, source: str) -> str:
    return os.path.join(out, "cmp", "lists", f"cmp2_{source}.csv")


def group_adapter_dir(out: str, source: str, g: int) -> str:
    return os.path.join(out, "cmp", "vlm", f"{cv_name(source)}_g{g}")


def group_file(out: str, source: str, g: int) -> str:
    return os.path.join(out, "cmp", "r2", "vlm", f"{cv_name(source)}_g{g}.csv")


def cv_pred_path(out: str, variant: str, source: str) -> str:
    return os.path.join(out, "preds_cmp", variant, f"{cv_name(source)}_seed0.csv")


def seed_pred_paths(out: str, seed: int) -> list[str]:
    return [os.path.join(out, folder, v, f"{V.FT_MODEL}_seed{seed}.csv")
            for folder in ("preds_cmp", "preds_cmp_restricted") for v in V.VARIANTS]


# ---------------------------------------------------------------- part2 rows
def load_times(path: str = VIEWS_JSON) -> dict:
    """{view item: time t} of views.json."""
    with open(path, encoding="utf-8") as f:
        return {v["item"]: float(v["t"]) for v in json.load(f)["views"]}


def cap_indices(n: int, cap: int = CAP_VIEWS) -> list[int]:
    """All n positions if n <= cap; else round(linspace(0, n-1, cap)), unique, in order."""
    if n <= cap:
        return list(range(n))
    out = []
    for j in np.round(np.linspace(0, n - 1, cap)).astype(int).tolist():
        if j not in out:
            out.append(j)
    return out


def cap_column(rows: list[dict], times: dict, cap: int = CAP_VIEWS) -> list[dict]:
    """One column's rows sorted by view time, cut to the capped positions."""
    missing = [r["view_item"] for r in rows if r["view_item"] not in times]
    if missing:
        raise SystemExit(f"refused: {len(missing)} view_item(s) without a time in views.json, e.g. {missing[0]}")
    srt = sorted(rows, key=lambda r: (times[r["view_item"]], r["view_item"]))
    return [srt[j] for j in cap_indices(len(srt), cap)]


def repeat_formwork(rows: list[dict]) -> list[dict]:
    """rows + the formwork rows again, in their order and cycling, until n_formwork >= ceil(n_concrete / 3)."""
    form = [r for r in rows if r["label"] == "formwork"]
    need = -(-sum(r["label"] == "concrete" for r in rows) // 3)
    out = list(rows)
    k = 0
    while form and len(form) + k < need:
        out.append(form[k % len(form)])
        k += 1
    return out


def part2_rows(rows: list[dict], times: dict, g: int) -> list[dict]:
    """The training rows of test group g, in training order. Shared by real and twin: the result depends only on
    the rows' column_id, view_item, group and label (never on the list's order or its source)."""
    if g not in range(N_GROUPS):
        raise SystemExit(f"refused: group {g!r} is not 0-{N_GROUPS - 1}")
    if any(r["group"] not in {str(k) for k in range(N_GROUPS)} for r in rows):
        raise SystemExit("refused: a list row has no group 0-4")
    keep = [r for r in rows if r["group"] != str(g) and r["label"] in WORDS2]
    if len({r["view_item"] for r in keep}) != len(keep):
        raise SystemExit("refused: a view_item is repeated in the list")
    base = []
    for col in sorted({r["column_id"] for r in keep}):
        base += cap_column([r for r in keep if r["column_id"] == col], times)
    full = repeat_formwork(base)
    return [full[j] for j in np.random.default_rng(0).permutation(len(full))]


def assert_same_views(a: list[dict], b: list[dict]) -> None:
    if [r["view_item"] for r in a] != [r["view_item"] for r in b]:
        raise SystemExit("refused: the real and the twin rows of this group are not the same views in the same order")


def rows_per_floor(rows: list[dict]) -> dict:
    return {fl: sum(r["floor"] == fl for r in rows) for fl in sorted({r["floor"] for r in rows})}


def view_items_sha256(rows: list[dict]) -> str:
    return hashlib.sha256("".join(r["view_item"] + "\n" for r in rows).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- cmp_vlm, re-pointed for the length of a block
@contextlib.contextmanager
def _patched(**values):
    old = {k: getattr(V, k) for k in values}
    for k, v in values.items():
        setattr(V, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(V, k, v)


def two_words():
    """cmp_vlm's prompt_text, make_batch and score_crops with the two-word prompt and answers."""
    return _patched(PROMPT=PROMPT2, PROMPT_SHA256=hashlib.sha256(PROMPT2.encode("utf-8")).hexdigest(),
                    CLASSES=WORDS2, ANSWER={w: w for w in WORDS2})


def seeded(seed: int):
    """cmp_vlm's train, predict and file names with another seed: SEED, TRAIN['seed'] and the adapter folder."""
    if seed not in SEEDS:
        raise SystemExit(f"refused: seed {seed!r} is not one of {SEEDS} (seed 0 is round 1)")
    return _patched(SEED=seed, TRAIN=dict(V.TRAIN, seed=seed),
                    adapter_dir=lambda out: os.path.join(out, "cmp", "vlm", f"{V.FT_MODEL}_s{seed}"))


def seed_rows(list_rows: list[dict], seed: int) -> list[dict]:
    """Round 1's drawn rows (draw_rows with its seed 0), permuted with default_rng(seed)."""
    if seed not in SEEDS:
        raise SystemExit(f"refused: seed {seed!r} is not one of {SEEDS}")
    drawn = V.draw_rows(list_rows)
    return [drawn[j] for j in np.random.default_rng(seed).permutation(len(drawn))]


# ---------------------------------------------------------------- two-word readout, crops of a group
def probs3(ll2) -> np.ndarray:
    """(N, 2) log-likelihoods of formwork, concrete -> (N, 3) [0, p_formwork, p_concrete]."""
    ll = np.asarray(ll2, dtype=np.float64).reshape(-1, 2)
    e = np.exp(ll - ll.max(axis=1, keepdims=True))
    return np.hstack([np.zeros((len(ll), 1)), e / e.sum(axis=1, keepdims=True)])


def group_crops(crops: list[dict], groups: dict, g: int) -> list[dict]:
    """The crops whose column is in group g; a column without a group goes to group 0. Manifest order."""
    return [c for c in crops if groups.get(c["column_id"], 0) == g]


def read_groups(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        groups = json.load(f)
    if any(v not in range(N_GROUPS) for v in groups.values()):
        raise SystemExit(f"refused: {path}: a group is not an integer 0-{N_GROUPS - 1}")
    return groups


# ---------------------------------------------------------------- assemble
def assemble(source: str, out: str, crops: list[dict], groups: dict, n_per_variant: int = N_PER_VARIANT) -> list[str]:
    name = cv_name(source)
    dst = {v: cv_pred_path(out, v, source) for v in V.VARIANTS}
    for p in dst.values():
        if os.path.exists(p):
            raise SystemExit(f"refused: {p} exists (outputs are never overwritten)")
    for v in V.VARIANTS:
        n = sum(c["variant"] == v for c in crops)
        if n != n_per_variant:
            raise SystemExit(f"refused: the manifest has {n} {v} crops, expected {n_per_variant}")
    got = {}
    for g in range(N_GROUPS):
        path = group_file(out, source, g)
        if not os.path.isfile(path):
            raise SystemExit(f"refused: the file of group {g} is missing: {path}")
        with open(path, encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            rows = list(r)
            if r.fieldnames != V.PRED_COLUMNS:
                raise SystemExit(f"refused: {path}: not the prediction columns")
        ids = [x["crop_id"] for x in rows]
        want = {c["crop_id"] for c in group_crops(crops, groups, g)}
        if len(set(ids)) != len(ids):
            raise SystemExit(f"refused: {path}: a crop is repeated")
        if set(ids) != want:
            raise SystemExit(f"refused: {path}: {len(want - set(ids))} crop(s) of group {g} missing, "
                             f"{len(set(ids) - want)} crop(s) not of group {g}")
        if any(x["model"] != name or x["seed"] != "0" or x["p_starter_bars"] != "0" or x["pred"] not in WORDS2
               for x in rows):
            raise SystemExit(f"refused: {path}: a row has another model, seed, a starter probability or prediction")
        got.update({x["crop_id"]: x for x in rows})          # the groups' crop sets are disjoint by construction
    if set(got) != {c["crop_id"] for c in crops}:
        raise SystemExit("refused: the group files do not cover every crop exactly once")
    data = {}
    for v in V.VARIANTS:
        lines = [",".join(V.PRED_COLUMNS)] + [",".join(got[c["crop_id"]][k] for k in V.PRED_COLUMNS)
                                               for c in crops if c["variant"] == v]
        data[v] = ("\n".join(lines) + "\n").encode("utf-8")
    for v in V.VARIANTS:
        V.write_new(dst[v], data[v])
    return [dst[v] for v in V.VARIANTS]


# ---------------------------------------------------------------- freeze
def freeze(item: str, root: str = ROOT, out: str = CMP) -> str:
    if item == "vlmcv":
        files = [cv_pred_path(out, v, s) for s in SOURCES for v in V.VARIANTS]
        what = "cmp2_vlm3b_real and cmp2_vlm3b_twin predictions (protocol D124 (a) 2)"
    elif item == "vlmseeds":
        files = [p for k in SEEDS for p in seed_pred_paths(out, k)]
        what = "cmp1_vlm3b_gercekci seeds 1 and 2, main and restricted (protocol D124 (b) 6)"
    else:
        raise SystemExit(f"refused: unknown freeze item {item!r}")
    dst = os.path.join(out, "freeze", f"cmp_r2_{item}.sha256")
    if os.path.exists(dst):
        raise SystemExit(f"refused: {dst} exists (a freeze list is never rewritten)")
    missing = [p for p in files if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"refused: {len(missing)} of {len(files)} prediction files missing, e.g. {missing[0]}")
    rel = sorted(os.path.relpath(p, root).replace("\\", "/") for p in files)
    lines = [f"# {what}; {len(rel)} files; written {time.strftime('%Y-%m-%d %H:%M:%S %z')} "
             f"by scripts/cmp728/cmp_vlm2.py freeze --item {item}"]
    lines += [f"{V.sha256_file(os.path.join(root, p))} *{p}" for p in rel]
    V.write_new(dst, ("\n".join(lines) + "\n").encode("utf-8"))
    return dst


# ---------------------------------------------------------------- model (GPU; not covered by the tests)
def train2(rows: list[dict], adir: str, batch: int, max_steps: int | None, meta: dict) -> None:
    """cmp_vlm.train's loop with the two-word prompt; call inside two_words(). Logs rows per floor, never per label."""
    import torch
    from peft import LoraConfig, get_peft_model
    log = dict(meta, base=V.QWEN_ID, revision=V.QWEN_REV, snapshot=V.SNAPSHOT, prompt=V.PROMPT,
               prompt_sha256=V.PROMPT_SHA256, answers=V.ANSWER, lora=V.LORA,
               train=dict(V.TRAIN, batch=batch, lr_schedule="constant", max_steps=max_steps, cap=None,
                          cap_views_per_column=CAP_VIEWS),
               min_pixels=V.MIN_PIXELS, max_pixels=V.MAX_PIXELS,
               script_sha256=V.sha256_file(os.path.abspath(__file__)),
               cmp_vlm_sha256=V.sha256_file(os.path.abspath(V.__file__)),
               n_rows=len(rows), rows_per_floor=rows_per_floor(rows), rows_sha256=V.rows_sha256(rows),
               view_items_sha256=view_items_sha256(rows), versions=V.versions(),
               started=time.strftime("%Y-%m-%d %H:%M:%S %z"))
    t_all = time.time()
    V.seed_all(V.TRAIN["seed"])
    proc = V.load_processor()
    model = get_peft_model(V.load_base(), LoraConfig(task_type="CAUSAL_LM", **V.LORA))
    log["trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if any("visual" in n and "lora_" in n for n, _ in model.named_parameters()):
        raise SystemExit("refused: a LoRA module sits in the vision tower")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=V.TRAIN["lr"],
                            weight_decay=V.TRAIN["weight_decay"])
    torch.cuda.reset_peak_memory_stats()
    losses, times = [], []
    for s in range(0, len(rows), batch):                         # 1 epoch
        chunk = rows[s:s + batch]
        b = V.make_batch(proc, [r["path"] for r in chunk], [V.ANSWER[r["label"]] for r in chunk])
        torch.cuda.synchronize(); t = time.time()
        loss = model(**b).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); times.append(time.time() - t)
        losses.append(round(float(loss.detach()), 4))
        if len(losses) % 10 == 0 or max_steps is not None:
            print(f"step {len(losses)} loss {np.mean(losses[-10:]):.4f} {times[-1]:.2f} s", flush=True)
        if max_steps is not None and len(losses) >= max_steps:
            break
    del opt
    model.eval()
    os.makedirs(adir, exist_ok=True)
    model.save_pretrained(adir)
    log.update({"steps": len(losses), "losses": losses, "step_s": [round(t, 3) for t in times],
                "step_s_median": round(float(np.median(times[1:] if len(times) > 1 else times)), 3),
                "train_s": round(float(np.sum(times)), 1), "total_s": round(time.time() - t_all, 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "adapter_check": V.adapter_check(model, adir)})
    V.write_new(os.path.join(adir, "train_log.json"), json.dumps(log, indent=1).encode("utf-8"))
    print(f"[part2] {log['steps']} steps, {log['train_s']} s, median {log['step_s_median']} s/step, "
          f"peak {log['peak_gb']} GB -> {adir}", flush=True)
    del model
    torch.cuda.empty_cache()


def predict2(name: str, adir: str, crops: list[dict], dst: str) -> None:
    """Base + the saved adapter (unmerged, checked), two-word readout; call inside two_words()."""
    import torch
    from peft import PeftModel
    proc = V.load_processor()
    model = PeftModel.from_pretrained(V.load_base(), adir)
    print("[part2] adapter check:", V.adapter_check(model, adir), flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    ll = V.score_crops(model, proc, [c["abs_path"] for c in crops])
    dt = time.time() - t0
    with _patched(CLASSES=("starter_bars",) + WORDS2):           # the contract's three columns
        data = V.predictions_csv([c["crop_id"] for c in crops], name, probs3(ll))
    V.write_new(dst, data)
    print(f"[part2] {name}: {len(crops)} crops in {dt:.0f} s ({dt / max(len(crops), 1):.2f} s per crop), "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB\n  {V.sha256_file(dst)}  {dst}", flush=True)
    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- CLI
def cmd_part2(a) -> None:
    name, g = cv_name(a.source), a.group
    groups_path = os.path.join(CMP, "cmp", "lists", "groups.json")
    groups = read_groups(groups_path)
    times = load_times()
    built = {s: part2_rows(V.read_list(list_path(CMP, s)), times, g) for s in SOURCES}
    assert_same_views(built["real"], built["twin"])
    rows = built[a.source]
    if {r["column_id"] for r in rows} & {c for c, k in groups.items() if k == g}:
        raise SystemExit(f"refused: group {g}: a training row belongs to a test column")
    crops = group_crops(V.read_crops(V.MANIFEST, ROOT), groups, g)
    if a.dry_run:                                                # 4 rows, 2 steps, 4 crops, all in a temp folder
        out = tempfile.mkdtemp(prefix="cmp_vlm2_dry_")
        rows, batch, max_steps = rows[:4], 2, 2
        crops = [c for v in V.VARIANTS for c in [x for x in crops if x["variant"] == v][:2]]
    else:
        out, batch, max_steps = CMP, V.TRAIN["batch"], None
    adir, dst = group_adapter_dir(out, a.source, g), group_file(out, a.source, g)
    if os.path.exists(dst):
        raise SystemExit(f"refused: {dst} exists (outputs are never overwritten)")
    trained = os.path.isfile(os.path.join(adir, "train_log.json"))
    if not trained and os.path.isdir(adir) and os.listdir(adir):
        raise SystemExit(f"refused: {adir} is not empty and has no train_log.json")
    print(f"[part2] {name} group {g}: {len(rows)} rows, rows per floor {rows_per_floor(rows)}, "
          f"{len(crops)} crops, batch {batch}, output base {out}", flush=True)
    V.offline_env()
    V.gpu_guard()
    with two_words():
        if trained:
            print(f"[part2] adapter already trained in {adir}: predicting only", flush=True)
        else:
            V.check_row_files(rows)
            meta = {"model_name": name, "source": a.source, "group": g, "dry_run": a.dry_run,
                    "list": list_path(CMP, a.source), "list_sha256": V.sha256_file(list_path(CMP, a.source)),
                    "groups_sha256": V.sha256_file(groups_path), "views_json_sha256": V.sha256_file(VIEWS_JSON)}
            train2(rows, adir, batch, max_steps, meta)
        predict2(name, adir, crops, dst)
    if a.dry_run:
        print(f"[dry-run] done; everything is under {out}")


def cmd_assemble(a) -> None:
    crops = V.read_crops(V.MANIFEST, ROOT)
    for p in assemble(a.source, CMP, crops, read_groups(os.path.join(CMP, "cmp", "lists", "groups.json"))):
        print(f"{V.sha256_file(p)}  {p}")


def cmd_seed(a) -> None:
    rows = seed_rows(V.read_list(V.TRAIN_LIST), a.seed)
    crops = V.read_crops(V.MANIFEST, ROOT)
    with seeded(a.seed):
        V.refuse_existing_preds(CMP, V.FT_MODEL)
        adir = V.adapter_dir(CMP)
        if os.path.isfile(os.path.join(adir, "train_log.json")):
            print(f"[seed] adapter already trained in {adir}: predicting only", flush=True)
            V.offline_env()
            V.gpu_guard()
        else:
            V.refuse_existing_adapter(CMP)
            V.check_row_files(rows)
            V.offline_env()
            V.gpu_guard()
            print(f"[seed] seed {a.seed}: {len(rows)} rows, batch {V.TRAIN['batch']}", flush=True)
            V.train(rows, CMP, V.TRAIN["batch"], None, V.TRAIN_LIST, False)
            V.write_new(os.path.join(adir, "seed_log.json"), json.dumps(
                {"seed": a.seed, "rows": "cmp_vlm.draw_rows (seed 0), then numpy default_rng(seed).permutation",
                 "rows_sha256": V.rows_sha256(rows), "script_sha256": V.sha256_file(os.path.abspath(__file__))},
                indent=1).encode("utf-8"))
        V.predict(V.FT_MODEL, crops, CMP)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("part2")
    p.add_argument("--source", required=True, choices=SOURCES)
    p.add_argument("--group", required=True, type=int, choices=range(N_GROUPS))
    p.add_argument("--dry-run", action="store_true", help="4 rows, 2 steps, 4 crops, outputs in a temp folder")
    s = sub.add_parser("assemble")
    s.add_argument("--source", required=True, choices=SOURCES)
    k = sub.add_parser("seed")
    k.add_argument("--seed", required=True, type=int, choices=SEEDS)
    f = sub.add_parser("freeze")
    f.add_argument("--item", required=True, choices=("vlmcv", "vlmseeds"))
    return ap


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    if a.cmd == "part2":
        cmd_part2(a)
    elif a.cmd == "assemble":
        cmd_assemble(a)
    elif a.cmd == "seed":
        cmd_seed(a)
    else:
        print("wrote", freeze(a.item))


if __name__ == "__main__":
    main()
