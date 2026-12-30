"""P2 student S_lora (and S_zero = the same model with --adapter none): LoRA on Qwen2.5-VL-3B-Instruct, teacher arm A or B.

  train   --arm A|B --items <txt of pool item names> --seed N --out <dir> [--shuffle-labels] [--epochs 3]
          [--max-steps K] [--batch 8] [--overwrite]
  predict --adapter <dir or 'none'> --images <txt of absolute image paths> --out <json {path: p_formwork}> [--batch 8]

Recipe (P2 decisions, 9 Nov 2026): bf16, LoRA r16 / alpha 32 / dropout 0.05 on q,k,v,o,gate,up,down of every
language-model layer, vision tower frozen, gradient checkpointing, AdamW lr 1e-4 wd 0 (constant lr, no warm-up),
3 epochs, batch 8, max_pixels 448*448, kalipta oversampled to >= 1:3 per epoch.  Loss on the answer tokens only
("cast"/"formwork" + <|im_end|>).  Readout: p(formwork) = softmax over the log-probabilities of the first answer
token of "cast" vs "formwork" at the assistant start; threshold 0.5.
Save -> reload guard (adapter_check): train checks that the saved adapter_model.safetensors equals the trained
adapter; predict checks that the loaded adapter equals that file tensor for tensor and is not untrained (lora_B = 0),
and exits non-zero otherwise (peft itself only warns about unmatched keys).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2_common as C  # noqa: E402

C.offline_env()


# ---------------------------------------------------------------- model
def load_processor():
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(str(C.qwen_snapshot()), min_pixels=C.MIN_PIXELS, max_pixels=C.MAX_PIXELS)
    proc.tokenizer.padding_side = "left"
    return proc


def load_base():
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(str(C.qwen_snapshot()), dtype=torch.bfloat16,
                                                              device_map="cuda", attn_implementation="sdpa")


ADAPTER_FILE = "adapter_model.safetensors"


def adapter_check(model, adapter_dir) -> dict:
    """RuntimeError unless the adapter held by `model` equals the saved file tensor for tensor (same keys, same
    values) and the file holds a trained adapter (some lora_B not all zero).  peft only warns when saved keys do not
    match the model, which would leave lora_B = 0 and make every S_lora predict as S_zero; this makes it fatal."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    path = Path(adapter_dir) / ADAPTER_FILE
    if not path.is_file():
        raise RuntimeError(f"no {ADAPTER_FILE} in {adapter_dir}")
    saved = load_file(str(path))
    live = get_peft_model_state_dict(model)
    if not saved or set(saved) != set(live):
        raise RuntimeError(f"adapter keys differ from {ADAPTER_FILE}: {len(set(saved) - set(live))} only in the file, "
                           f"{len(set(live) - set(saved))} only in the model")
    diff = [k for k in saved if not torch.equal(saved[k].float(), live[k].detach().float().cpu())]
    if diff:
        raise RuntimeError(f"{len(diff)} of {len(saved)} adapter tensors in the model differ from {ADAPTER_FILE}")
    b = [k for k in saved if "lora_B" in k]
    nonzero = sum(bool(saved[k].abs().sum() > 0) for k in b)
    if nonzero == 0:
        raise RuntimeError(f"every lora_B tensor in {ADAPTER_FILE} is zero: the adapter is untrained")
    return {"n_tensors": len(saved), "n_lora_B": len(b), "n_lora_B_nonzero": nonzero, "adapter_sha1": C.sha1_file(path)}


def load_checked(adapter: str):
    """(model in eval mode, adapter_check result or None for 'none')."""
    model, info = load_base(), None
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        info = adapter_check(model, adapter)
    model.eval()
    return model, info


def load_for_predict(adapter: str):
    return load_checked(adapter)[0]


def prompt_text(proc) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": C.PROMPT}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def open_rgb(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def make_batch(proc, paths, answers=None):
    """Left-padded batch.  With answers, the target answer + <|im_end|> is appended and labels mask all else."""
    import torch
    base = prompt_text(proc)
    texts = [base] * len(paths) if answers is None else [base + a + "<|im_end|>" for a in answers]
    batch = proc(text=texts, images=[open_rgb(p) for p in paths], return_tensors="pt", padding=True)
    assert bool((batch["attention_mask"][:, -1] == 1).all()), "batch is not left-padded"
    if answers is not None:
        labels = torch.full_like(batch["input_ids"], -100)
        for i, a in enumerate(answers):
            ids = torch.tensor(proc.tokenizer(a + "<|im_end|>", add_special_tokens=False).input_ids)
            n = len(ids)
            assert torch.equal(batch["input_ids"][i, -n:], ids), "answer tokens not at the row end"
            labels[i, -n:] = ids
        batch["labels"] = labels
    return batch.to("cuda")


def predict_paths(model, proc, paths, batch: int = 8) -> dict[str, float]:
    import torch
    cast_id, form_id = C.answer_token_ids(proc.tokenizer)
    model.eval()
    out = {}
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            chunk = paths[s:s + batch]
            b = make_batch(proc, chunk)
            try:
                logits = model(**b, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**b).logits[:, -1, :]
            p = C.p_formwork_from_logits(logits, cast_id, form_id).cpu().tolist()
            out.update({str(q): float(v) for q, v in zip(chunk, p)})
    return out


def train_lora(items, labels, seed: int, epochs: int = C.TRAIN["epochs"], max_steps=None,
               batch: int = C.TRAIN["batch"], lr: float = C.TRAIN["lr"], log_every: int = 10):
    """Returns (peft model, processor, log).  labels: item -> class for every item in items."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    log = {"seed": seed, "epochs_max": epochs, "max_steps": max_steps, "batch": batch, "lr": lr,
           "weight_decay": C.TRAIN["weight_decay"], "lr_schedule": "constant", "lora": C.LORA,
           "max_pixels": C.MAX_PIXELS, "min_pixels": C.MIN_PIXELS, "model": C.QWEN_ID, "revision": C.QWEN_REV,
           "snapshot": str(C.qwen_snapshot()), "ollama_stopped": C.free_gpu_from_ollama(),
           "n_items": len(items), "n_class": {c: sum(labels[i] == c for i in items) for c in C.CLASSES}}
    C.seed_all(seed)
    rng = np.random.default_rng(seed)
    proc = load_processor()
    t0 = time.time()
    model = load_base()
    log["load_s"] = round(time.time() - t0, 1)
    cfg = LoraConfig(task_type="CAUSAL_LM", **C.LORA)
    model = get_peft_model(model, cfg)
    log["trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    log["lora_in_visual"] = any("visual" in n and "lora_" in n for n, _ in model.named_parameters())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=C.TRAIN["weight_decay"])
    torch.cuda.reset_peak_memory_stats()
    step, losses, times, epoch_sizes = 0, [], [], []
    done = False
    for ep in range(epochs):
        order = C.oversample(items, labels, rng)
        epoch_sizes.append({"n": len(order), "kalipta": sum(labels[i] == C.POS_CLASS for i in order)})
        for s in range(0, len(order), batch):
            chunk = order[s:s + batch]
            b = make_batch(proc, [C.crop_path(i) for i in chunk], [C.ANSWERS[labels[i]] for i in chunk])
            torch.cuda.synchronize(); t = time.time()
            loss = model(**b).loss
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); times.append(time.time() - t)
            losses.append(round(float(loss), 4)); step += 1
            if step % log_every == 0:
                print(f"ep {ep} step {step} loss {np.mean(losses[-log_every:]):.4f} {times[-1]:.2f}s", flush=True)
            if max_steps is not None and step >= max_steps:
                done = True
                break
        if done:
            break
    log.update({"steps": step, "epochs_run": ep + 1, "epoch_sizes": epoch_sizes, "losses": losses,
                "step_s_median": round(float(np.median(times[1:] if len(times) > 1 else times)), 3),
                "train_s": round(float(np.sum(times)), 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
    del opt
    model.eval()
    return model, proc, log


# ---------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=C.ARMS)
    t.add_argument("--items", required=True)
    t.add_argument("--seed", required=True, type=int)
    t.add_argument("--out", required=True)
    t.add_argument("--shuffle-labels", action="store_true")
    t.add_argument("--epochs", type=int, default=C.TRAIN["epochs"])
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--batch", type=int, default=C.TRAIN["batch"])
    t.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("predict")
    p.add_argument("--adapter", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=8)
    return ap


def validate(args):
    """Raises ValueError on bad arguments; returns the parsed list (items or image paths)."""
    if args.cmd == "train":
        if args.seed < 0:
            raise ValueError("--seed must be >= 0")
        if args.epochs < 1:
            raise ValueError("--epochs must be >= 1")
        if args.max_steps is not None and args.max_steps < 1:
            raise ValueError("--max-steps must be >= 1")
        if args.batch < 1:
            raise ValueError("--batch must be >= 1")
        if (Path(args.out) / "adapter_config.json").exists() and not args.overwrite:
            raise ValueError(f"{args.out} already holds an adapter (use --overwrite)")
        return C.validate_items_file(args.items)
    if args.batch < 1:
        raise ValueError("--batch must be >= 1")
    if args.adapter != "none" and not (Path(args.adapter) / "adapter_config.json").is_file():
        raise ValueError(f"--adapter must be 'none' or a directory with adapter_config.json: {args.adapter}")
    if not str(args.out).lower().endswith(".json"):
        raise ValueError("--out must be a .json file")
    return C.validate_images_file(args.images)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        lst = validate(args)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    if args.cmd == "train":
        labels = C.load_arm_labels(args.arm)
        items, dropped = C.labelled_subset(lst, labels)
        if len({labels[i] for i in items}) < 2:
            raise SystemExit("error: the labelled items hold fewer than two classes")
        if args.shuffle_labels:
            labels = C.shuffle_labels(items, labels, args.seed)
        model, proc, log = train_lora(items, labels, args.seed, args.epochs, args.max_steps, args.batch)
        os.makedirs(args.out, exist_ok=True)
        model.save_pretrained(args.out)
        log["adapter_check"] = adapter_check(model, args.out)          # the saved file is the trained adapter
        log.update({"arm": args.arm, "shuffle_labels": args.shuffle_labels, "items_file": os.path.abspath(args.items),
                    "items_file_sha1": C.sha1_file(args.items), "n_dropped_unlabelled": len(dropped),
                    "prompt": C.PROMPT, "answers": C.ANSWERS})
        json.dump(log, open(Path(args.out) / "train_log.json", "w", encoding="utf-8"), indent=1)
        print(f"saved {args.out}: {log['steps']} steps, {log['step_s_median']} s/step, peak {log['peak_gb']} GB")
    else:
        stopped = C.free_gpu_from_ollama()
        proc = load_processor()
        model, check = load_checked(args.adapter)                      # RuntimeError (rc 1) if the adapter did not load
        t = time.time()
        res = predict_paths(model, proc, lst, args.batch)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)
        meta = {"adapter": args.adapter, "images_file_sha1": C.sha1_file(args.images), "n": len(res),
                "predict_s": round(time.time() - t, 1), "model": C.QWEN_ID, "revision": C.QWEN_REV,
                "prompt": C.PROMPT, "readout": "softmax(first-token logprob of 'cast' vs 'formwork')",
                "threshold": C.THRESHOLD, "ollama_stopped": stopped, "adapter_check": check}
        json.dump(meta, open(args.out[:-5] + ".meta.json", "w", encoding="utf-8"), indent=1)
        print(f"wrote {args.out}: {len(res)} predictions")


if __name__ == "__main__":
    main()
