"""Three-class arms (the user's decisions of 18 Dec 2026: balance the classes, and leave out the half finished
states, because the real images have none).

Classes are the base dataset's three full element states: concrete -> dokulmus, formwork -> kalipta, starter_bars ->
filiz (the two partial states are left out). The training set is balanced: PER_CLASS distinct crops of every class,
drawn seeded from the whole pool (the dropped draw left out); 3 x 1,603 = 4,809, the size of the first round's
two-class set, so the two rounds train on the same amount; the same crops serve all ten arms.

  select                                  -> pool1213/balanced3_seed0.json
  crops --arm A                           -> arms/<A>/crops3/ (the P0 window clipped, JPEG 95, as arm_train)
  heads --arm A --family F [--variant V]  -> arms/<A>/heads/<F>_seed0_bal3[_<V>]/ (V: tight or mask, realtest_elem)
  predict --test DIR --family F [--variant V]  -> DIR/pred3_<F>[_<V>].json: class probabilities per arm and crop

Nothing is overwritten. Claude does not open any crop.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import arm_train as A  # noqa: E402

PLAN, SEED, JPEG_QUALITY = "pool1213", 0, 95
STATES = {"concrete": "dokulmus", "formwork": "kalipta", "starter_bars": "filiz"}
PER_CLASS = 1603
CLASSES = tuple(STATES.values())
BAL = os.path.join(A.SAMEDATA, PLAN, f"balanced3_seed{SEED}.json")


def cmd_select() -> None:
    if os.path.exists(BAL):
        raise SystemExit(f"{BAL} exists")
    p = json.load(open(os.path.join(A.SAMEDATA, "plans", f"{PLAN}.json"), encoding="utf-8"))
    keys = {f["key"] for f in p["frames"]} - A.dropped(PLAN)[1]
    rows = []
    with open(A.MANIFEST, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["kind"] != "crop" or r["state"] not in STATES:
                continue
            combo, frame = r["path"].split("/")[1:3]
            key = f"{combo}_{frame}"
            if key in keys:
                x0, y0, x1, y1 = (int(v) for v in r["window"].split())
                rows.append({"key": key, "id": int(r["id"]), "role": r["role"], "state": r["state"],
                             "storey": int(r["storey"]), "window": [x0, y0, x1, y1], "label": STATES[r["state"]]})
    by = {c: sorted([r for r in rows if r["label"] == c], key=lambda r: (r["key"], r["id"])) for c in CLASSES}
    k = PER_CLASS
    if any(len(v) < k for v in by.values()):
        raise SystemExit(f"a class has fewer than {k} crops")
    rng = random.Random(SEED)
    chosen = [r for c in CLASSES for r in rng.sample(by[c], k)]
    with open(BAL, "xb") as fh:
        fh.write((json.dumps({"format": "balanced3/1", "plan": PLAN, "seed": SEED, "per_class": k,
                              "available": {c: len(v) for c, v in by.items()}, "rows": chosen}, indent=1) + "\n")
                 .encode("utf-8"))
    print(f"select: {k} crops per class ({len(chosen)} in all); available {({c: len(v) for c, v in by.items()})}")


def cmd_crops(arm: str) -> None:
    import cv2
    rows = json.load(open(BAL, encoding="utf-8"))["rows"]
    d = os.path.join(A.arm_dir(PLAN, arm), "crops3")
    if os.path.exists(os.path.join(d, "rows.json")):
        raise SystemExit(f"{d}/rows.json exists")
    os.makedirs(d, exist_ok=True)
    browser = A.browser_frames(PLAN + ("_nosite" if arm.endswith("_nosite") else "")) if arm.startswith("browser") \
        else None
    out, cache, img = [], None, None
    for r in sorted(rows, key=lambda r: r["key"]):
        if r["key"] != cache:
            img = cv2.imread(A.image_of(PLAN, arm, r["key"], browser), cv2.IMREAD_COLOR)
            cache = r["key"]
            if img is None:
                raise SystemExit(f"{arm}: no image for {r['key']}")
        h, w = img.shape[:2]
        x0, y0, x1, y1 = max(0, r["window"][0]), max(0, r["window"][1]), min(w, r["window"][2]), min(h, r["window"][3])
        path = os.path.join(d, f"{r['key']}_{r['id']}.jpg")
        ok, buf = cv2.imencode(".jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        with open(path, "xb") as fh:
            fh.write(buf.tobytes())
        out.append({**r, "path": path.replace("\\", "/")})
    with open(os.path.join(d, "rows.json"), "xb") as fh:
        fh.write((json.dumps({"format": "arm3-rows/1", "arm": arm, "rows": out}) + "\n").encode("utf-8"))
    print(f"{arm}: {len(out)} three-class crops")


def variant_rows(arm: str, variant: str) -> list:
    """The arm's balanced crops, or their tight / mask variant (realtest_elem's rules, the meta.json boxes)."""
    rows = json.load(open(os.path.join(A.arm_dir(PLAN, arm), "crops3", "rows.json"), encoding="utf-8"))["rows"]
    if not variant:
        return rows
    import cv2
    import realtest_elem as E
    d = os.path.join(A.arm_dir(PLAN, arm), f"crops3_{variant}")
    os.makedirs(d, exist_ok=True)
    boxes, out = {}, []
    for r in rows:
        path = os.path.join(d, os.path.basename(r["path"]))
        if not os.path.exists(path):
            if r["key"] not in boxes:
                combo, frame = r["key"].split("_", 1)
                m = json.load(open(os.path.join(E.BASE, "frames", combo, frame, "meta.json"), encoding="utf-8"))
                boxes[r["key"]] = {it["id"]: it["box"] for it in m["instances"]}
            b = boxes[r["key"]][r["id"]]
            img = cv2.imread(r["path"], cv2.IMREAD_COLOR)
            cx0, cy0 = max(0, r["window"][0]), max(0, r["window"][1])
            E.write_jpg(path, E.variant_of(img, [b[0] - cx0, b[1] - cy0, b[2] - cx0, b[3] - cy0], variant))
        out.append({**r, "path": path.replace("\\", "/")})
    return out


def embed(family: str, paths: list):
    import p2_head as H
    if family == "dino":
        return H.embed(H.load_dino(), paths)
    return embed_jepa(paths)


def embed_jepa(paths: list, batch: int = 16):
    """arm_heads.embed_jepa with the channel axis stated: a crop 3 px high or wide made the processor guess
    channels-first and fail (11 tight crops per arm). Same features as arm_heads for every other crop."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoVideoProcessor, VJEPA2Model
    import arm_heads as AH
    proc = AutoVideoProcessor.from_pretrained(AH.JEPA, local_files_only=True)
    model = VJEPA2Model.from_pretrained(AH.JEPA, local_files_only=True).eval().to("cuda")
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            clips = []
            for p in paths[s:s + batch]:
                with Image.open(p) as im:
                    img = np.asarray(im.convert("RGB"))
                clips.append(np.stack([img, img]))
            x = proc(clips, return_tensors="pt", input_data_format="channels_last")["pixel_values_videos"].to("cuda")
            out.append(model(pixel_values_videos=x).last_hidden_state.mean(1).float().cpu().numpy())
    return np.concatenate(out, 0)


def head_dir(arm: str, family: str, variant: str) -> str:
    return os.path.join(A.arm_dir(PLAN, arm), "heads", f"{family}_seed{SEED}_bal3" + (f"_{variant}" if variant else ""))


def cmd_heads(arm: str, family: str, variant: str) -> None:
    import joblib
    import p2_common as C
    import p2_head as H
    out = head_dir(arm, family, variant)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    t0 = time.time()
    rows = variant_rows(arm, variant)
    C.seed_all(SEED)
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    t1 = time.time()
    X = embed(family, [r["path"] for r in rows])
    t2 = time.time()
    clf = H.fit_head(X, y, SEED)
    os.makedirs(out)
    joblib.dump(clf, os.path.join(out, "head.joblib"))
    log = {"plan": PLAN, "arm": arm, "family": family, "seed": SEED, "variant": variant or "window",
           "classes": CLASSES, "n_rows": len(rows), "per_class": np.bincount(y, minlength=len(CLASSES)).tolist(),
           "train_accuracy": float((clf.predict(X) == y).mean()),
           "seconds": {"crops": round(t1 - t0, 1), "features": round(t2 - t1, 1), "fit": round(time.time() - t2, 1)}}
    with open(os.path.join(out, "train_log.json"), "xb") as fh:
        fh.write((json.dumps(log, indent=1) + "\n").encode("utf-8"))
    print(f"{arm} {family} bal3 {variant or 'window'}: {len(rows)} crops, train accuracy {log['train_accuracy']:.4f}, "
          f"{log['seconds']}")


def cmd_predict(test: str, family: str, variant: str) -> None:
    import joblib
    name = f"pred3_{family}" + (f"_{variant}" if variant else "") + ".json"
    if os.path.exists(os.path.join(test, name)):
        raise SystemExit(f"{name} exists in {test}")
    rows = json.load(open(os.path.join(test, "rows.json"), encoding="utf-8"))["rows"]
    X = embed(family, [r["path"] for r in rows])
    pred = {}
    for arm in A.ARMS:
        clf = joblib.load(os.path.join(head_dir(arm, family, variant), "head.joblib"))
        P = clf.predict_proba(X)
        order = [list(clf.classes_).index(k) for k in range(len(CLASSES))]
        pred[arm] = {r["code"]: [round(float(v), 5) for v in P[i, order]] for i, r in enumerate(rows)}
    with open(os.path.join(test, name), "xb") as fh:
        fh.write((json.dumps({"family": family, "variant": variant or "window", "classes": CLASSES, "pred": pred})
                  + "\n").encode("utf-8"))
    print(f"predict3 {family} {variant or 'window'}: {len(pred)} models x {len(rows)} crops -> {test}/{name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("select", "crops", "heads", "predict"))
    ap.add_argument("--arm", choices=A.ARMS)
    ap.add_argument("--family", choices=("dino", "jepa"))
    ap.add_argument("--variant", choices=("", "tight", "mask"), default="")
    ap.add_argument("--test")
    a = ap.parse_args(argv)
    if a.cmd == "select":
        cmd_select()
    elif a.cmd == "crops":
        cmd_crops(a.arm)
    elif a.cmd == "heads":
        cmd_heads(a.arm, a.family, a.variant)
    else:
        cmd_predict(a.test, a.family, a.variant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
