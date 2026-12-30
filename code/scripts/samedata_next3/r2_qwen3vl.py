"""Round two (lock-in protocol addendum B, 20 Dec 2026): the round-one three-way sim fine-tuning applied to
Qwen/Qwen3-VL-4B-Instruct, and the same model's zero-shot with the same prompt and scoring.

  probe [--steps 5] [--batch 8]        a few training steps on the seed-0 crops: peak GPU memory, no output kept
  zeroshot --test DIR [--variant mask]  DIR/pred3_q3vl4b_zs[_mask].json (no adapter)
  train --seed S [--variant mask]       arms/isaac_varied/models/q3vl4b_seed<S>_bal3[_mask]/ (adapter, train_log)
  predict --test DIR --seed S [--variant mask]   DIR/pred3_q3vl4b_seed<S>[_mask].json

Recipe: scripts/p2_lora.train_lora and scripts/p2_common LORA/TRAIN unchanged; prompt and answers of arm3_vlm.py;
crops: seed 0 = arms/<arm>/crops3, seed s = crops3_seed<s> (protocol v1 section 2 draws); mask crops cut from them
with realtest_elem's rule (arm5.variant_rows for seed 0). Class probabilities = softmax over the three answers'
first tokens. Local files only (HF offline); run the GPU check first; nothing is overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

QWEN3_ID = "Qwen/Qwen3-VL-4B-Instruct"
QWEN3_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
HOME_HUB = os.path.expanduser("~/.cache/huggingface/hub")
ARM = "isaac_varied"
TAG = "q3vl4b"


def snapshot() -> str:
    roots = [os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and os.path.join(os.environ["HF_HOME"], "hub"),
             HOME_HUB]
    for r in roots:
        if r:
            p = os.path.join(r, "models--Qwen--Qwen3-VL-4B-Instruct", "snapshots", QWEN3_REV)
            if os.path.exists(os.path.join(p, "config.json")):
                return p
    raise FileNotFoundError(f"no local snapshot of {QWEN3_ID}@{QWEN3_REV} (downloads are not allowed here)")


def model_name(seed: int, variant: str) -> str:
    return f"{TAG}_seed{seed}_bal3" + (f"_{variant}" if variant else "")


def pred_name(tag: str, variant: str) -> str:
    return f"pred3_{TAG}_{tag}" + (f"_{variant}" if variant else "") + ".json"


def arm_root() -> str:
    import arm5 as F
    import arm_train as A
    return A.arm_dir(F.PLAN, ARM)


def window_rows(seed: int) -> list:
    d = os.path.join(arm_root(), "crops3" if seed == 0 else f"crops3_seed{seed}")
    p = os.path.join(d, "rows.json")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}: cut the seed-{seed} crops first (lockin_seeds.py vlm cuts them)")
    return json.load(open(p, encoding="utf-8"))["rows"]


def mask_rows(seed: int) -> list:
    """The seed's mask crops (realtest_elem's rule on the meta.json box), cut once into crops3_seed<s>_mask."""
    import arm5 as F
    if seed == 0:
        return F.variant_rows(ARM, "mask")
    import cv2
    import realtest_elem as E
    d = os.path.join(arm_root(), f"crops3_seed{seed}_mask")
    os.makedirs(d, exist_ok=True)
    boxes, out = {}, []
    for r in window_rows(seed):
        path = os.path.join(d, os.path.basename(r["path"]))
        if not os.path.exists(path):
            if r["key"] not in boxes:
                combo, frame = r["key"].split("_", 1)
                m = json.load(open(os.path.join(E.BASE, "frames", combo, frame, "meta.json"), encoding="utf-8"))
                boxes[r["key"]] = {it["id"]: it["box"] for it in m["instances"]}
            b = boxes[r["key"]][r["id"]]
            img = cv2.imread(r["path"], cv2.IMREAD_COLOR)
            cx0, cy0 = max(0, r["window"][0]), max(0, r["window"][1])
            E.write_jpg(path, E.variant_of(img, [b[0] - cx0, b[1] - cy0, b[2] - cx0, b[3] - cy0], "mask"))
        out.append({**r, "path": path.replace("\\", "/")})
    return out


def answer_ids(tok) -> list:
    import arm3_vlm as V
    import arm5 as F
    ids = [tok(V.ANSWERS[c], add_special_tokens=False).input_ids[0] for c in F.CLASSES]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"answer first tokens coincide: {ids}")
    return ids


def patch():
    """arm3_vlm's three-class settings, then the model swapped to Qwen3-VL-4B (processor, base loader, ids)."""
    import arm3_vlm as V
    import p2_common as C
    import p2_lora as L
    V.patch()
    C.QWEN_ID, C.QWEN_REV = QWEN3_ID, QWEN3_REV
    C.qwen_snapshot = lambda: snapshot()

    def load_base():
        import torch
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration.from_pretrained(snapshot(), dtype=torch.bfloat16, device_map="cuda",
                                                               attn_implementation="sdpa")
    L.load_base = load_base
    return C, L


def cmd_probe(steps: int, batch: int) -> None:
    import torch
    C, L = patch()
    rows = window_rows(0)
    items = [r["path"] for r in rows]
    labels = {r["path"]: r["label"] for r in rows}
    answer_ids(L.load_processor().tokenizer)
    model, proc, log = L.train_lora(items, labels, 0, max_steps=steps, batch=batch, log_every=1)
    print(json.dumps({"probe_steps": log["steps"], "batch": batch, "peak_gb": log["peak_gb"],
                      "step_s_median": log["step_s_median"], "trainable_params": log["trainable_params"],
                      "lora_in_visual": log["lora_in_visual"],
                      "reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}))


def cmd_train(seed: int, variant: str) -> None:
    import arm5 as F
    C, L = patch()
    out = os.path.join(arm_root(), "models", model_name(seed, variant))
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    rows = mask_rows(seed) if variant == "mask" else window_rows(seed)
    items = [r["path"] for r in rows]
    labels = {r["path"]: r["label"] for r in rows}
    answer_ids(L.load_processor().tokenizer)
    t0 = time.time()
    model, proc, log = L.train_lora(items, labels, seed)
    os.makedirs(out)
    model.save_pretrained(out)
    import arm3_vlm as V
    log.update(protocol="docs/superpowers/specs/2026-12-20-lockin-protocol-addB.md", arm=ARM, seed=seed,
               variant=variant or "window", classes=F.CLASSES, answers=V.ANSWERS, prompt=V.PROMPT, n_rows=len(rows),
               adapter_check=L.adapter_check(model, out), seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "train_log.json"), "xb") as fh:
        fh.write((json.dumps(log, indent=1, default=str) + "\n").encode("utf-8"))
    print(f"{model_name(seed, variant)}: {len(rows)} crops, {log['seconds']} s, peak {log['peak_gb']} GB, {out}")


def _predict(model, proc, rows, ids) -> dict:
    import torch
    import p2_lora as L
    out = {}
    with torch.no_grad():
        for s in range(0, len(rows), 8):
            chunk = rows[s:s + 8]
            b = L.make_batch(proc, [r["path"] for r in chunk])
            try:
                logits = model(**b, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**b).logits[:, -1, :]
            lp = torch.log_softmax(logits.float(), dim=-1)[:, ids]
            p = torch.softmax(lp, dim=-1).cpu().tolist()
            out.update({r["code"]: [round(v, 5) for v in q] for r, q in zip(chunk, p)})
    return out


def cmd_predict(test: str, seed, variant: str) -> None:
    import arm5 as F
    C, L = patch()
    tag = "zs" if seed is None else f"seed{seed}"
    name = os.path.join(test, pred_name(tag, variant))
    if os.path.exists(name):
        raise SystemExit(f"{name} exists")
    rows = json.load(open(os.path.join(test, "rows.json"), encoding="utf-8"))["rows"]
    proc = L.load_processor()
    ids = answer_ids(proc.tokenizer)
    adapter = "none" if seed is None else os.path.join(arm_root(), "models", model_name(seed, variant))
    t0 = time.time()
    model, info = L.load_checked(adapter)
    pred = {f"{TAG}_{tag}": _predict(model, proc, rows, ids)}
    with open(name, "xb") as fh:
        fh.write((json.dumps({"family": TAG, "model": QWEN3_ID, "revision": QWEN3_REV, "adapter": adapter,
                              "adapter_check": info, "variant": variant or "window", "classes": F.CLASSES,
                              "protocol": "docs/superpowers/specs/2026-12-20-lockin-protocol-addB.md",
                              "pred": pred}) + "\n").encode("utf-8"))
    print(f"{TAG} {tag} {variant or 'window'}: {len(rows)} crops, {time.time() - t0:.0f} s -> {name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("probe", "zeroshot", "train", "predict"))
    ap.add_argument("--test")
    ap.add_argument("--seed", type=int, choices=(0, 1, 2))
    ap.add_argument("--variant", choices=("", "mask"), default="")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args(argv)
    if a.cmd == "probe":
        cmd_probe(a.steps, a.batch)
    elif a.cmd == "zeroshot":
        cmd_predict(a.test, None, a.variant)
    elif a.cmd == "train":
        cmd_train(a.seed, a.variant)
    else:
        if a.seed is None:
            raise SystemExit("predict needs --seed")
        cmd_predict(a.test, a.seed, a.variant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
