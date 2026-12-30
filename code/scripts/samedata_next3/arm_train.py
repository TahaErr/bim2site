"""Crops and LoRA training per arm for the three-simulator comparison (13 Dec 2026, on the whole pool).

Every arm (a simulator and condition: sim25d, sim25d_nosite, browser, browser_nosite, isaac_<set>[_nosite] for the sets
varied, single and even) is cut into the same element crops: the crop rows of the base dataset's post/manifest.csv for
the plan's frames, each window applied to the arm's own image of that frame (all simulators share the camera, so the
windows line up). Labels follow the P2 recipe's two classes: state concrete -> dokulmus ("cast"), formwork ->
kalipta ("formwork"); starter bars and the two half states give no training row. Crops are written as JPEG quality 95.

Training reuses scripts/p2_lora.train_lora unchanged (Qwen2.5-VL-3B-Instruct, LoRA r16, lr 1e-4, 3 epochs, batch 8,
448 x 448 pixels at most, formwork oversampled to at least 1:3), from the base model, one model per arm and seed. Its
call that stops Ollama's loaded models is switched off here (the project rule: Ollama is left alone); the controller's
GPU check runs before each training instead. A nested subset takes the crops of the first N frames of the plan's draw
order (work/out/samedata/plans/<plan>.order.json).

  python -B scripts/samedata/arm_train.py crops --plan pool1213 --arm sim25d
  python -B scripts/samedata/arm_train.py train --plan pool1213 --arm sim25d --seed 0 --frames 1003 [--max-steps K]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT, "scripts"))
SAMEDATA = os.path.join(PROJECT, "work", "out", "samedata")
MANIFEST = os.path.join(PROJECT, "work", "out", "cmp728", "sim3d", "datasets", "gercekci-v2", "post", "manifest.csv")
ISX_ENCODED = "D:/isaac/out/m5/encoded"
LABELS = {"concrete": "dokulmus", "formwork": "kalipta"}
SETS = ("varied", "single", "even")
ARMS = (("sim25d", "sim25d_nosite", "browser", "browser_nosite")
        + tuple(f"isaac_{s}{v}" for s in SETS for v in ("", "_nosite")))
JPEG_QUALITY = 95


def arm_dir(plan: str, arm: str) -> str:
    return os.path.join(SAMEDATA, plan, "arms", arm)


def browser_frames(dataset: str) -> dict[str, str]:
    """{plan key: frame folder} of the browser copy's dataset (meta.json's plan_key)."""
    root = os.path.join(SAMEDATA, "browser", dataset, "frames")
    out = {}
    for combo in sorted(os.listdir(root)):
        for frame in sorted(os.listdir(os.path.join(root, combo))):
            meta = os.path.join(root, combo, frame, "meta.json")
            if os.path.isfile(meta):
                key = json.load(open(meta, encoding="utf-8")).get("plan_key")
                if key:
                    if key in out:
                        raise ValueError(f"plan key {key} twice in {root}")
                    out[key] = os.path.join(root, combo, frame)
    return out


def image_of(plan: str, arm: str, key: str, browser: dict | None) -> str:
    if arm in ("sim25d", "sim25d_nosite"):
        return os.path.join(SAMEDATA, plan, arm, key, "rgb.png")
    if arm in ("browser", "browser_nosite"):
        return os.path.join(browser[key], "rgb.jpg")
    for part in (plan, "poolA1213", "poolB1213"):    # the pool's Isaac renders are split into two plans
        path = os.path.join(ISX_ENCODED, part, arm[len("isaac_"):], key, "rgb.jpg")
        if os.path.isfile(path):
            return path
    return os.path.join(ISX_ENCODED, plan, arm[len("isaac_"):], key, "rgb.jpg")


def manifest_crops(keys: set[str]) -> list[dict]:
    rows = []
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["kind"] != "crop":
                continue
            combo, frame = r["path"].split("/")[1:3]
            key = f"{combo}_{frame}"
            if key in keys and r["state"] in LABELS:
                x0, y0, x1, y1 = (int(v) for v in r["window"].split())
                rows.append({"key": key, "id": int(r["id"]), "role": r["role"], "state": r["state"],
                             "storey": int(r["storey"]), "window": [x0, y0, x1, y1], "label": LABELS[r["state"]]})
    return rows


def dropped(plan: str) -> tuple[set[str], set[str]]:
    """(draws, frame keys) left out of every arm: <plan>/dropped.json (the user's decision of 17 Dec 2026, a draw
    that Isaac could not render repeat-equal), or two empty sets without one."""
    path = os.path.join(SAMEDATA, plan, "dropped.json")
    if not os.path.isfile(path):
        return set(), set()
    content = json.load(open(path, encoding="utf-8"))
    return set(content["draws"]), set(content["frames"])


def cmd_crops(plan: str, arm: str) -> None:
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm}; arms: {', '.join(ARMS)}")
    p = json.load(open(os.path.join(SAMEDATA, "plans", f"{plan}.json"), encoding="utf-8"))
    keys = {f["key"] for f in p["frames"]} - dropped(plan)[1]
    out = arm_dir(plan, arm)
    rows_path = os.path.join(out, "rows.json")
    if os.path.exists(rows_path):
        raise SystemExit(f"{rows_path} exists; rename the arm folder first")
    crops = os.path.join(out, "crops")
    os.makedirs(crops, exist_ok=True)
    browser = None
    if arm.startswith("browser"):
        browser = browser_frames(plan + ("_nosite" if arm.endswith("_nosite") else ""))
    rows, missing, t0, empty = [], set(), time.time(), 0
    cache_key, img = None, None
    for r in manifest_crops(keys):
        if r["key"] != cache_key:
            src = image_of(plan, arm, r["key"], browser) if (browser is None or r["key"] in browser) else None
            img = cv2.imread(src, cv2.IMREAD_COLOR) if src and os.path.isfile(src) else None
            cache_key = r["key"]
            if img is None:
                missing.add(r["key"])
        if img is None:
            continue
        h, w = img.shape[:2]
        x0, y0, x1, y1 = r["window"]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)   # windows may reach past the frame edge
        if x1 - x0 < 2 or y1 - y0 < 2:
            empty += 1
            continue
        path = os.path.join(crops, f"{r['key']}_{r['id']}.jpg")
        ok, buf = cv2.imencode(".jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise ValueError(f"JPEG encode failed for {path}")
        with open(path, "xb") as fh:
            fh.write(buf.tobytes())
        rows.append({**r, "path": path.replace("\\", "/")})
    if missing:
        raise SystemExit(f"{len(missing)} frames of {plan} have no {arm} image (first {sorted(missing)[0]}); "
                         f"{len(rows)} crops written, rows.json not written")
    with open(rows_path, "xb") as fh:
        fh.write((json.dumps({"format": "arm-rows/1", "plan": plan, "arm": arm, "labels": LABELS, "empty": empty,
                              "jpeg_quality": JPEG_QUALITY, "manifest": MANIFEST, "rows": rows}, indent=1)
                  + "\n").encode("utf-8"))
    n = {c: sum(r["label"] == c for r in rows) for c in LABELS.values()}
    print(f"{arm}: {len(rows)} crops of {len(keys)} frames in {time.time() - t0:.0f} s; {n}; {empty} windows outside "
          f"the frame skipped; {rows_path}")


def subset(plan: str, rows: list[dict], frames: int | None) -> list[dict]:
    gone_draws, gone_keys = dropped(plan)
    rows = [r for r in rows if r["key"] not in gone_keys]          # the same frames leave every arm
    if frames is None:
        return rows
    order = json.load(open(os.path.join(SAMEDATA, "plans", f"{plan}.order.json"), encoding="utf-8"))
    p = json.load(open(os.path.join(SAMEDATA, "plans", f"{plan}.json"), encoding="utf-8"))
    draws = [d["key"] for d in p["draws"]]
    by_draw = {}
    for f in p["frames"]:
        by_draw.setdefault(draws[f["draw"]], []).append(f["key"])
    chosen, n = set(), 0
    for d in [d for d in order["draw_order"] if d not in gone_draws]:
        if n >= frames:
            break
        chosen.update(by_draw.get(d, []))
        n += len(by_draw.get(d, []))
    return [r for r in rows if r["key"] in chosen]


def cmd_train(plan: str, arm: str, seed: int, frames: int | None, max_steps: int | None) -> None:
    import p2_common as C
    import p2_lora as L
    C.free_gpu_from_ollama = lambda: []          # Ollama is left alone (project rule); the GPU check runs first
    C.crop_path = lambda item: item              # items are this script's own crop paths, not P2 pool names
    rows = json.load(open(os.path.join(arm_dir(plan, arm), "rows.json"), encoding="utf-8"))["rows"]
    rows = subset(plan, rows, frames)
    name = f"seed{seed}_f{frames or 'all'}" + (f"_steps{max_steps}" if max_steps else "")
    out = os.path.join(arm_dir(plan, arm), "models", name)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    items = [r["path"] for r in rows]
    labels = {r["path"]: r["label"] for r in rows}
    t0 = time.time()
    model, proc, log = L.train_lora(items, labels, seed, max_steps=max_steps)
    os.makedirs(out)
    model.save_pretrained(out)
    check = L.adapter_check(model, out)
    log.update(plan=plan, arm=arm, frames=frames, n_rows=len(rows), adapter_check=check,
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "train_log.json"), "xb") as fh:
        fh.write((json.dumps(log, indent=1, default=str) + "\n").encode("utf-8"))
    print(f"{arm} {name}: {len(rows)} crops, {log['seconds']} s, {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--plan", required=True)
    c.add_argument("--arm", required=True, choices=ARMS)
    t = sub.add_parser("train")
    t.add_argument("--plan", required=True)
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--frames", type=int, default=None)
    t.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "crops":
        cmd_crops(a.plan, a.arm)
    else:
        cmd_train(a.plan, a.arm, a.seed, a.frames, a.max_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
