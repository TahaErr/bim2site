"""cmp_vlm.py -- CMP 728 comparison study, first round (protocol D121 (d)): the VLM secondary learner.

  python -B scripts/cmp728/cmp_vlm.py train [--dry-run [--list <list.csv>]]
  python -B scripts/cmp728/cmp_vlm.py predict --model cmp1_vlm3b_gercekci|cmp1_vlm3b_base
  python -B scripts/cmp728/cmp_vlm.py freeze

Model: Qwen/Qwen2.5-VL-3B-Instruct from the local snapshot (pinned revision, offline, no download), always from the
base, never from a PhD adapter (course rule 6). The recipe is copied from the PhD scripts (p2_common.py, p2_lora.py,
demo_vlm.py); no PhD module is imported, because those read PhD label files and sealed paths.

train: the split == train rows of cmp/lists/cmp1_gercekci.csv, at most 1,200 per class (numpy default_rng(0); classes
  in the order starter_bars, formwork, concrete; rows sorted by sample_id, choice without replacement; then one
  permutation of all drawn rows with the same generator). LoRA r 16, alpha 32, dropout 0.05 on the language model's
  q/k/v/o/gate/up/down projections, vision tower frozen, bf16, sdpa, gradient checkpointing, AdamW lr 1e-4 constant,
  weight decay 0, batch 8, 1 epoch, seed 0. Loss on the answer word and <|im_end|> only. Crops are fed as stored
  (processor min_pixels 64*28*28, max_pixels 448*448). Output: cmp/vlm/cmp1_vlm3b_gercekci/ with train_log.json.
predict: the 600 course crops of real/crops_manifest.csv (sha256 checked). Readout as in demo_vlm.score_images: the
  full-word log-likelihood of each answer word followed by <|im_end|>, lower-case and Capitalised forms pooled by
  log-sum-exp; softmax over the three words; pred = argmax. No answer can be invalid. cmp1_vlm3b_base is the same
  model, prompt and readout with no adapter. Output: preds_cmp/<variant>/<model>_seed0.csv and the restricted
  decision (D30) in preds_cmp_restricted/: p_starter_bars = 0, formwork and concrete renormalised, pred = the larger.
freeze: freeze/cmp_vlm_preds.sha256 over the VLM prediction files that exist; never rewritten.

Guards: no model is loaded while nvidia-smi lists a compute process whose name contains 'ollama' or 'llama' (course
rule 7); this script never talks to Ollama. No output is overwritten. This script reads no label of a real crop.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CMP = os.path.join(ROOT, "work", "out", "cmp728")
TRAIN_LIST = os.path.join(CMP, "cmp", "lists", "cmp1_gercekci.csv")
MANIFEST = os.path.join(CMP, "real", "crops_manifest.csv")

QWEN_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
SNAPSHOT = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                        "models--Qwen--Qwen2.5-VL-3B-Instruct", "snapshots", QWEN_REV)
MIN_PIXELS = 64 * 28 * 28
MAX_PIXELS = 448 * 448

PROMPT = ("This is a crop of a photo from a building construction site. What is the state of the vertical element "
          "(column or wall) at the centre of the image? Answer with one word: concrete, formwork or starter.")
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
CLASSES = ("starter_bars", "formwork", "concrete")
ANSWER = {"starter_bars": "starter", "formwork": "formwork", "concrete": "concrete"}
END = "<|im_end|>"

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
TRAIN = dict(lr=1e-4, weight_decay=0.0, epochs=1, batch=8, seed=0, cap=1200)

FT_MODEL = "cmp1_vlm3b_gercekci"
BASE_MODEL = "cmp1_vlm3b_base"
MODELS = (FT_MODEL, BASE_MODEL)
VARIANTS = ("noise", "zero")
SEED = 0
N_CROPS = 600
LIST_COLUMNS = ["sample_id", "path", "sha256", "source", "floor", "column_id", "view_item", "split", "group", "label"]
PRED_COLUMNS = ["crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete"]
ADAPTER_FILE = "adapter_model.safetensors"
GPU_QUERY = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"]


# ---------------------------------------------------------------- small helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_new(path: str, data: bytes) -> None:
    """Atomic write that never replaces a file."""
    if os.path.exists(path):
        raise SystemExit(f"refused: {path} exists (outputs are never overwritten)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- training rows
def read_list(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        missing = [c for c in LIST_COLUMNS if c not in (r.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: list columns missing: {missing}")
        return list(r)


def draw_rows(rows: list[dict], cap: int = TRAIN["cap"], seed: int = TRAIN["seed"]) -> list[dict]:
    """The registered draw: split == train, at most `cap` per class, then one shuffle; one generator for all."""
    train = [r for r in rows if r["split"] == "train"]
    ids = [r["sample_id"] for r in train]
    if len(set(ids)) != len(ids):
        raise ValueError("sample_id is not unique among the training rows")
    bad = sorted({r["label"] for r in train} - set(CLASSES))
    if bad:
        raise ValueError(f"training rows with a label outside {CLASSES}: {bad}")
    rng = np.random.default_rng(seed)
    drawn = []
    for c in CLASSES:
        pool = sorted((r for r in train if r["label"] == c), key=lambda r: r["sample_id"])
        if pool:
            drawn += [pool[j] for j in rng.choice(len(pool), size=min(len(pool), cap), replace=False)]
    return [drawn[j] for j in rng.permutation(len(drawn))]


def rows_sha256(rows: list[dict]) -> str:
    """sha256 of the row list in training order: one 'sample_id,sha256,label' line per row."""
    text = "".join(f"{r['sample_id']},{r['sha256']},{r['label']}\n" for r in rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- readout math and prediction files
def pool_forms(logliks) -> float:
    """log-sum-exp over the written forms of one answer word (lower-case, Capitalised)."""
    return float(np.logaddexp.reduce(np.asarray(logliks, dtype=np.float64)))


def probs_from_loglik(ll) -> np.ndarray:
    """(N, 3) log-likelihoods of starter, formwork, concrete -> (N, 3) softmax, columns in the order of CLASSES."""
    ll = np.asarray(ll, dtype=np.float64).reshape(-1, len(CLASSES))
    e = np.exp(ll - ll.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def restrict(probs) -> np.ndarray:
    """D30's restricted decision: starter_bars set to 0, formwork and concrete renormalised."""
    p = np.asarray(probs, dtype=np.float64).copy()
    p[:, 0] = 0.0
    return p / p.sum(axis=1, keepdims=True)


def predictions_csv(ids, model: str, probs) -> bytes:
    """The contract's prediction CSV (as train_head.predictions_csv: LF, '%.9g', argmax, ties to the lower index)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(PRED_COLUMNS)
    for cid, p in zip(ids, np.asarray(probs)):
        w.writerow([cid, model, SEED, CLASSES[int(np.argmax(p))]] + [format(float(v), ".9g") for v in p])
    return buf.getvalue().encode("utf-8")


def pred_paths(out: str, model: str) -> dict:
    if model not in MODELS:
        raise SystemExit(f"refused: unknown model {model!r}")
    return {(folder, v): os.path.join(out, folder, v, f"{model}_seed{SEED}.csv")
            for folder in ("preds_cmp", "preds_cmp_restricted") for v in VARIANTS}


def refuse_existing_preds(out: str, model: str) -> None:
    exist = [p for p in pred_paths(out, model).values() if os.path.exists(p)]
    if exist:
        raise SystemExit(f"refused: prediction file exists: {exist[0]}")


def write_predictions(out: str, model: str, ids: dict, probs: dict) -> list[str]:
    """ids, probs: per variant. Writes the plain and the restricted CSV of each variant; refuses if any exists."""
    refuse_existing_preds(out, model)
    paths = pred_paths(out, model)
    for v in VARIANTS:
        write_new(paths[("preds_cmp", v)], predictions_csv(ids[v], model, probs[v]))
        write_new(paths[("preds_cmp_restricted", v)], predictions_csv(ids[v], model, restrict(probs[v])))
    return list(paths.values())


def read_crops(manifest: str, root: str, expect: int | None = N_CROPS) -> list[dict]:
    """Manifest rows with abs_path, after the count and sha256 checks."""
    with open(manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if expect is not None and len(rows) != expect:
        raise SystemExit(f"refused: {manifest} has {len(rows)} rows, expected {expect}")
    if len({r["crop_id"] for r in rows}) != len(rows) or any(r["variant"] not in VARIANTS for r in rows):
        raise SystemExit(f"refused: {manifest} has a repeated crop_id or an unknown variant")
    for r in rows:
        r["abs_path"] = r["crop_path"] if os.path.isabs(r["crop_path"]) else os.path.join(root, r["crop_path"])
        if not os.path.isfile(r["abs_path"]) or sha256_file(r["abs_path"]) != r["sha256"]:
            raise SystemExit(f"refused: crop {r['crop_id']} is missing or does not match the manifest sha256")
    return rows


# ---------------------------------------------------------------- guards
def gpu_blockers(text: str) -> list[str]:
    """Lines of the nvidia-smi compute-apps CSV whose process name contains 'ollama' or 'llama'."""
    out = []
    for ln in text.splitlines()[1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 2 and "llama" in parts[1].lower():      # 'ollama' contains 'llama'
            out.append(ln.strip())
    return out


def gpu_guard() -> None:
    r = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit("refused: nvidia-smi failed, the GPU cannot be checked")
    bad = gpu_blockers(r.stdout)
    if bad:
        raise SystemExit("refused (course rule 7): an Ollama / llama process is on the GPU: " + "; ".join(bad))


def adapter_dir(out: str) -> str:
    return os.path.join(out, "cmp", "vlm", FT_MODEL)


def refuse_existing_adapter(out: str) -> None:
    d = adapter_dir(out)
    if os.path.isdir(d) and os.listdir(d):
        raise SystemExit(f"refused: {d} is not empty (outputs are never overwritten)")


# ---------------------------------------------------------------- freeze
def freeze(root: str = ROOT, out: str = CMP) -> str:
    dst = os.path.join(out, "freeze", "cmp_vlm_preds.sha256")
    if os.path.exists(dst):
        raise SystemExit(f"refused: {dst} exists")
    files = sorted(p for m in MODELS for p in pred_paths(out, m).values() if os.path.isfile(p))
    if not files:
        raise SystemExit("refused: no VLM prediction file exists")
    rel = sorted(os.path.relpath(p, root).replace("\\", "/") for p in files)
    lines = [f"# cmp_vlm predictions (protocol D121 (d)); {len(rel)} files; written "
             f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} by scripts/cmp728/cmp_vlm.py freeze"]
    lines += [f"{sha256_file(os.path.join(root, p))} *{p}" for p in rel]
    write_new(dst, ("\n".join(lines) + "\n").encode("utf-8"))
    return dst


# ---------------------------------------------------------------- model (GPU; not covered by the tests)
def offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def seed_all(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_processor():
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(SNAPSHOT, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    proc.tokenizer.padding_side = "left"
    return proc


def load_base():
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    if not os.path.isfile(os.path.join(SNAPSHOT, "config.json")):
        raise SystemExit(f"refused: no local snapshot at {SNAPSHOT} (downloads are not allowed)")
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(SNAPSHOT, dtype=torch.bfloat16, device_map="cuda",
                                                              attn_implementation="sdpa")


def adapter_check(model, adir: str) -> dict:
    """As p2_lora.adapter_check: the adapter in `model` equals the saved file tensor for tensor, and is trained."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    path = os.path.join(adir, ADAPTER_FILE)
    if not os.path.isfile(path):
        raise SystemExit(f"refused: no {ADAPTER_FILE} in {adir}")
    saved = load_file(path)
    live = get_peft_model_state_dict(model)
    if not saved or set(saved) != set(live):
        raise SystemExit(f"adapter keys differ from {ADAPTER_FILE}")
    diff = [k for k in saved if not torch.equal(saved[k].float(), live[k].detach().float().cpu())]
    if diff:
        raise SystemExit(f"{len(diff)} of {len(saved)} adapter tensors in the model differ from {ADAPTER_FILE}")
    b = [k for k in saved if "lora_B" in k]
    nonzero = sum(bool(saved[k].abs().sum() > 0) for k in b)
    if nonzero == 0:
        raise SystemExit(f"every lora_B tensor in {ADAPTER_FILE} is zero: the adapter is untrained")
    return {"n_tensors": len(saved), "n_lora_B": len(b), "n_lora_B_nonzero": nonzero,
            "adapter_sha256": sha256_file(path)}


def prompt_text(proc) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def open_rgb(path: str):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def make_batch(proc, paths, answers):
    """Left-padded training batch: prompt + answer word + <|im_end|>; the labels mask everything but that tail."""
    import torch
    base = prompt_text(proc)
    batch = proc(text=[base + a + END for a in answers], images=[open_rgb(p) for p in paths], return_tensors="pt",
                 padding=True)
    assert bool((batch["attention_mask"][:, -1] == 1).all()), "batch is not left-padded"
    labels = torch.full_like(batch["input_ids"], -100)
    for i, a in enumerate(answers):
        ids = torch.tensor(proc.tokenizer(a + END, add_special_tokens=False).input_ids)
        assert torch.equal(batch["input_ids"][i, -len(ids):], ids), "answer tokens not at the row end"
        labels[i, -len(ids):] = ids
    batch["labels"] = labels
    return batch.to("cuda")


def score_crops(model, proc, paths, log_every: int = 50) -> np.ndarray:
    """(N, 3) full-word log-likelihoods in the order of CLASSES (demo_vlm.score_images readout)."""
    import torch
    base = prompt_text(proc)
    cands = [(k, f) for k, c in enumerate(CLASSES) for f in (ANSWER[c], ANSWER[c].capitalize())]
    tails = [proc.tokenizer(f + END, add_special_tokens=False).input_ids for _, f in cands]
    out = np.zeros((len(paths), len(CLASSES)))
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        for i, p in enumerate(paths):
            b = proc(text=[base + f + END for _, f in cands], images=[open_rgb(p)] * len(cands),
                     return_tensors="pt", padding=True).to("cuda")
            lp = torch.log_softmax(model(**b).logits.float(), dim=-1)
            forms = {k: [] for k in range(len(CLASSES))}
            for j, ((k, _), ids) in enumerate(zip(cands, tails)):
                n = len(ids)
                tgt = torch.tensor(ids, device=lp.device)
                assert torch.equal(b["input_ids"][j, -n:], tgt), "candidate tokens not at the row end"
                forms[k].append(float(lp[j, -n - 1:-1].gather(1, tgt[:, None]).sum()))
            out[i] = [pool_forms(forms[k]) for k in range(len(CLASSES))]
            if log_every and (i + 1) % log_every == 0:
                print(f"  scored {i + 1}/{len(paths)} ({time.time() - t0:.0f} s)", flush=True)
    return out


def versions() -> dict:
    from importlib.metadata import version
    v = {k: version(k) for k in ("torch", "transformers", "peft", "accelerate", "safetensors", "tokenizers",
                                 "numpy", "pillow")}
    v["python"] = sys.version.split()[0]
    return v


def train(rows: list[dict], out: str, batch: int, max_steps: int | None, list_path: str, dry: bool) -> str:
    """Fine-tune on `rows` (already drawn and ordered), save the adapter and train_log.json; returns the folder."""
    import torch
    from peft import LoraConfig, get_peft_model
    adir = adapter_dir(out)
    log = {"model_name": FT_MODEL, "dry_run": dry, "base": QWEN_ID, "revision": QWEN_REV, "snapshot": SNAPSHOT,
           "prompt": PROMPT, "prompt_sha256": PROMPT_SHA256, "answers": ANSWER, "lora": LORA,
           "train": dict(TRAIN, batch=batch, lr_schedule="constant", max_steps=max_steps),
           "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS, "list": list_path,
           "list_sha256": sha256_file(list_path), "script_sha256": sha256_file(os.path.abspath(__file__)),
           "n_rows": len(rows), "n_per_class": {c: sum(r["label"] == c for r in rows) for c in CLASSES},
           "rows_sha256": rows_sha256(rows), "versions": versions(),
           "started": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    t_all = time.time()
    seed_all(TRAIN["seed"])
    proc = load_processor()
    model = get_peft_model(load_base(), LoraConfig(task_type="CAUSAL_LM", **LORA))
    log["trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if any("visual" in n and "lora_" in n for n, _ in model.named_parameters()):
        raise SystemExit("refused: a LoRA module sits in the vision tower")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=TRAIN["lr"],
                            weight_decay=TRAIN["weight_decay"])
    torch.cuda.reset_peak_memory_stats()
    losses, times = [], []
    for s in range(0, len(rows), batch):                         # 1 epoch
        chunk = rows[s:s + batch]
        b = make_batch(proc, [r["path"] for r in chunk], [ANSWER[r["label"]] for r in chunk])
        torch.cuda.synchronize(); t = time.time()
        loss = model(**b).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); times.append(time.time() - t)
        losses.append(round(float(loss.detach()), 4))
        if len(losses) % 10 == 0 or dry:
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
                "adapter_check": adapter_check(model, adir)})
    write_new(os.path.join(adir, "train_log.json"), json.dumps(log, indent=1).encode("utf-8"))
    print(f"[train] {log['steps']} steps, {log['train_s']} s, median {log['step_s_median']} s/step, "
          f"peak {log['peak_gb']} GB -> {adir}", flush=True)
    del model
    torch.cuda.empty_cache()
    return adir


def predict(model_name: str, crops: list[dict], out: str) -> list[str]:
    import torch
    proc = load_processor()
    model = load_base()
    if model_name == FT_MODEL:
        from peft import PeftModel
        adir = adapter_dir(out)
        model = PeftModel.from_pretrained(model, adir)           # unmerged: no bf16 merge rounding
        print("[predict] adapter check:", adapter_check(model, adir), flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    probs = probs_from_loglik(score_crops(model, proc, [c["abs_path"] for c in crops]))
    dt = time.time() - t0
    ids = {v: [c["crop_id"] for c in crops if c["variant"] == v] for v in VARIANTS}
    pv = {v: probs[[i for i, c in enumerate(crops) if c["variant"] == v]] for v in VARIANTS}
    paths = write_predictions(out, model_name, ids, pv)
    print(f"[predict] {model_name}: {len(crops)} crops in {dt:.0f} s ({dt / max(len(crops), 1):.2f} s per crop), "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    for p in paths:
        print(f"  {sha256_file(p)}  {p}")
    return paths


# ---------------------------------------------------------------- CLI
def checked_train_rows(list_path: str) -> list[dict]:
    if not os.path.isfile(list_path):
        raise SystemExit(f"refused: no training list at {list_path}")
    return draw_rows(read_list(list_path))


def check_row_files(rows: list[dict]) -> None:
    for r in rows:
        if not os.path.isfile(r["path"]) or sha256_file(r["path"]) != r["sha256"]:
            raise SystemExit(f"refused: training crop {r['sample_id']} is missing or does not match its sha256")


def cmd_train(a) -> None:
    if a.list and not a.dry_run:
        raise SystemExit("refused: --list is for --dry-run only (the registered list is fixed)")
    list_path = a.list or TRAIN_LIST
    rows = checked_train_rows(list_path)
    if a.dry_run:                                                # 4 rows, 2 steps, 4 crops, all in a temp folder
        out = tempfile.mkdtemp(prefix="cmp_vlm_dry_")
        rows, batch, max_steps = rows[:4], 2, 2
        with open(MANIFEST, encoding="utf-8", newline="") as f:
            allrows = list(csv.DictReader(f))
        keep = {r["crop_id"] for v in VARIANTS for r in [x for x in allrows if x["variant"] == v][:2]}
        man = os.path.join(out, "dry_manifest.csv")
        with open(man, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(allrows[0].keys()))
            w.writeheader()
            w.writerows(r for r in allrows if r["crop_id"] in keep)
        crops = read_crops(man, ROOT, expect=4)
    else:
        out, batch, max_steps = CMP, TRAIN["batch"], None
    refuse_existing_adapter(out)
    check_row_files(rows)
    offline_env()
    gpu_guard()
    print(f"[train] {len(rows)} rows, batch {batch}, output base {out}", flush=True)
    train(rows, out, batch, max_steps, list_path, a.dry_run)
    if a.dry_run:
        predict(FT_MODEL, crops, out)
        print(f"[dry-run] done; everything is under {out}")


def cmd_predict(a) -> None:
    refuse_existing_preds(CMP, a.model)
    if a.model == FT_MODEL and not os.path.isfile(os.path.join(adapter_dir(CMP), "adapter_config.json")):
        raise SystemExit(f"refused: no trained adapter in {adapter_dir(CMP)}")
    crops = read_crops(MANIFEST, ROOT)
    offline_env()
    gpu_guard()
    predict(a.model, crops, CMP)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dry-run", action="store_true", help="4 rows, 2 steps, 4 crops, outputs in a temp folder")
    t.add_argument("--list", default=None, help="another list CSV, with --dry-run only")
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True, choices=MODELS)
    sub.add_parser("freeze")
    return ap


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    if a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "predict":
        cmd_predict(a)
    else:
        print("wrote", freeze())


if __name__ == "__main__":
    main()
