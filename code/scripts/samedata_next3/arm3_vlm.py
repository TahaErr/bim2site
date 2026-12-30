"""Three-class VLM per arm (18 Dec 2026, the user's five-class request with the partial states dropped): LoRA on
Qwen2.5-VL-3B with scripts/p2_lora.train_lora unchanged, its two-class settings in p2_common replaced at run time by
three classes (cast, formwork, starter bars), a three-way prompt and no oversampling (arm5.py's set is balanced).

  train --arm A [--variant V]  -> arms/<A>/models/seed0_bal3[_<V>]/ (adapter, train_log.json)
  predict --test DIR [--variant V]  -> DIR/pred3_vlm[_<V>].json: per arm and crop the softmax over the three answers'
                                   first tokens (DIR holds the variant's crops, e.g. bim_s1_mask)
V: tight or mask, arm5.variant_rows (added 19 Dec 2026, after the first scoring, as the user decided).

Run the GPU check first. Nothing is overwritten.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import arm5 as F  # noqa: E402
import arm_train as A  # noqa: E402
import p2_common as C  # noqa: E402
import p2_lora as L  # noqa: E402

ANSWERS = {"dokulmus": "cast", "kalipta": "formwork", "filiz": "bars"}
PROMPT = ("This photo crop is centred on one reinforced-concrete column or wall on a building site. Is it already cast "
          "(bare concrete surface visible, no formwork), still in formwork, or only starter bars (reinforcing bars "
          "standing up, no formwork and no concrete yet)? Answer with one word: cast, formwork or bars.")
MODEL = f"seed{F.SEED}_bal3"


def patch() -> None:
    C.CLASSES = F.CLASSES
    C.ANSWERS = ANSWERS
    C.PROMPT = PROMPT
    C.free_gpu_from_ollama = lambda: []                   # Ollama is left alone; the GPU check runs first
    C.crop_path = lambda item: item
    C.oversample = lambda items, labels, rng, **kw: [items[i] for i in rng.permutation(len(items))]


def answer_ids(tok) -> list:
    ids = [tok(ANSWERS[c], add_special_tokens=False).input_ids[0] for c in F.CLASSES]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"answer first tokens coincide: {ids}")
    return ids


def model_name(variant: str = "") -> str:
    return MODEL + (f"_{variant}" if variant else "")


def cmd_train(arm: str, variant: str = "") -> None:
    patch()
    out = os.path.join(A.arm_dir(F.PLAN, arm), "models", model_name(variant))
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    if variant:
        rows = F.variant_rows(arm, variant)
    else:
        rows_path = os.path.join(A.arm_dir(F.PLAN, arm), "crops3", "rows.json")
        rows = json.load(open(rows_path, encoding="utf-8"))["rows"]
    items = [r["path"] for r in rows]
    labels = {r["path"]: r["label"] for r in rows}
    answer_ids(L.load_processor().tokenizer)
    t0 = time.time()
    model, proc, log = L.train_lora(items, labels, F.SEED)
    os.makedirs(out)
    model.save_pretrained(out)
    log.update(plan=F.PLAN, arm=arm, variant=variant or "window", classes=F.CLASSES, answers=ANSWERS, prompt=PROMPT,
               n_rows=len(rows),
               adapter_check=L.adapter_check(model, out), seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "train_log.json"), "xb") as fh:
        fh.write((json.dumps(log, indent=1, default=str) + "\n").encode("utf-8"))
    print(f"{arm} {model_name(variant)}: {len(rows)} crops, {log['seconds']} s, {out}")


def cmd_predict(test: str, variant: str = "") -> None:
    import torch
    patch()
    name = os.path.join(test, "pred3_vlm" + (f"_{variant}" if variant else "") + ".json")
    if os.path.exists(name):
        raise SystemExit(f"{name} exists")
    rows = json.load(open(os.path.join(test, "rows.json"), encoding="utf-8"))["rows"]
    proc = L.load_processor()
    ids = answer_ids(proc.tokenizer)
    pred, t0 = {}, time.time()
    for arm in A.ARMS:
        model = L.load_for_predict(os.path.join(A.arm_dir(F.PLAN, arm), "models", model_name(variant)))
        model.eval()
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
        pred[arm] = out
        del model
        torch.cuda.empty_cache()
        print(f"vlm3 {arm}: {time.time() - t0:.0f} s", flush=True)
    with open(name, "xb") as fh:
        fh.write((json.dumps({"family": "vlm", "model": model_name(variant), "variant": variant or "window",
                              "classes": F.CLASSES, "pred": pred}) + "\n")
                 .encode("utf-8"))
    print(f"predict3 vlm: {len(pred)} models x {len(rows)} crops -> {name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("train", "predict"))
    ap.add_argument("--arm", choices=A.ARMS)
    ap.add_argument("--test")
    ap.add_argument("--variant", choices=("", "tight", "mask"), default="")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        cmd_train(a.arm, a.variant)
    else:
        cmd_predict(a.test, a.variant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
