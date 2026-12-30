"""Element-only variant of the crops (added on the user's request, 18 Dec 2026):
the same P0 window, every pixel outside the element's box set to FILL, so that only the context changes.

  --variant mask (default) FILL outside the box; tight: the box with a small margin, no fill (the user
                           feared a grey fill, 18 Dec 2026); folders and heads take the variant's name
  test --storey K          bim_s<K>/crops -> bim_s<K>_<variant>/ (rows.json, crops/; box: the projected silhouette)
  train --arm A --family F the arm's seed-0 1,003-frame crops with the variant applied to the element's visible box
                           (the base dataset's meta.json instance box, the same frame and camera for every simulator) ->
                           arms/<arm>/crops_<variant>/ (once per arm), then the frozen-encoder head as arm_heads.run ->
                           heads/<F>_seed0_f1003_<variant>/

Nothing is overwritten. Claude does not open any crop.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
TEST = os.path.join(REPO, "work", "out", "samedata", "realtest")
BASE = os.path.join(REPO, "work", "out", "cmp728", "sim3d", "datasets", "gercekci-v2")
PLAN, SEED, FRAMES, JPEG_QUALITY = "pool1213", 0, 1003, 95
# magenta (the same in BGR): neither concrete grey nor dark formwork, sky, nets or soil; the user feared that
# grey could be a problem (18 Dec 2026); the grey 128 run was set aside
FILL = (255, 0, 255)


def fill_outside(img: np.ndarray, box) -> np.ndarray:
    """A copy of img with FILL everywhere outside box = [x0, y0, x1, y1] (image pixels, clipped)."""
    h, w = img.shape[:2]
    x0, y0 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x1, y1 = min(w, int(round(box[2]))), min(h, int(round(box[3])))
    out = np.empty_like(img)
    out[:] = np.array(FILL, img.dtype)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = img[y0:y1, x0:x1]
    return out


def tight(img: np.ndarray, box) -> np.ndarray:
    """The element box widened by 10 % of its width on each side and 5 % of its height above and below (the window's
    own vertical margin is at least 8 %), clipped to the crop: no fill colour, the model's own resize does the rest."""
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x0, x1 = max(0, int(round(box[0] - 0.10 * bw))), min(w, int(round(box[2] + 0.10 * bw)))
    y0, y1 = max(0, int(round(box[1] - 0.05 * bh))), min(h, int(round(box[3] + 0.05 * bh)))
    return img[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else img


def variant_of(img, box, variant: str):
    return fill_outside(img, box) if variant == "mask" else tight(img, box)


def write_jpg(path: str, img) -> None:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise SystemExit(f"JPEG encode failed for {path}")
    with open(path, "xb") as fh:
        fh.write(buf.tobytes())


def cmd_test(storey: int, variant: str = "mask") -> None:
    import cv2
    src, dst = os.path.join(TEST, f"bim_s{storey}"), os.path.join(TEST, f"bim_s{storey}_{variant}")
    if os.path.exists(os.path.join(dst, "rows.json")):
        raise SystemExit(f"{dst}/rows.json exists")
    meta = json.load(open(os.path.join(src, "rows.json"), encoding="utf-8"))
    os.makedirs(os.path.join(dst, "crops"), exist_ok=True)
    rows = []
    for r in meta["rows"]:
        img = cv2.imread(r["path"], cv2.IMREAD_COLOR)
        cx0, cy0 = max(0, r["window"][0]), max(0, r["window"][1])
        b = r["box"]
        path = os.path.join(dst, "crops", r["code"] + ".jpg")
        write_jpg(path, variant_of(img, [b[0] - cx0, b[1] - cy0, b[2] - cx0, b[3] - cy0], variant))
        rows.append({**r, "path": path.replace("\\", "/")})
    with open(os.path.join(dst, "rows.json"), "xb") as fh:
        fh.write((json.dumps({**meta, "variant": variant, "rows": rows}, indent=1) + "\n")
                 .encode("utf-8"))
    print(f"storey {storey}: {len(rows)} {variant} crops; {dst}")


def elem_rows(arm: str, variant: str = "mask") -> list:
    """The arm's seed-0 subset rows with paths to element-only crops (made once per arm)."""
    import cv2
    import arm_train as A
    rows = json.load(open(os.path.join(A.arm_dir(PLAN, arm), "rows.json"), encoding="utf-8"))["rows"]
    rows = A.subset(PLAN, rows, FRAMES)
    d = os.path.join(A.arm_dir(PLAN, arm), f"crops_{variant}")
    os.makedirs(d, exist_ok=True)
    boxes, out = {}, []
    for r in rows:
        path = os.path.join(d, os.path.basename(r["path"]))
        if not os.path.exists(path):
            if r["key"] not in boxes:
                combo, frame = r["key"].split("_", 1)
                m = json.load(open(os.path.join(BASE, "frames", combo, frame, "meta.json"), encoding="utf-8"))
                boxes[r["key"]] = {it["id"]: it["box"] for it in m["instances"]}
            b = boxes[r["key"]][r["id"]]
            img = cv2.imread(r["path"], cv2.IMREAD_COLOR)
            cx0, cy0 = max(0, r["window"][0]), max(0, r["window"][1])
            write_jpg(path, variant_of(img, [b[0] - cx0, b[1] - cy0, b[2] - cx0, b[3] - cy0], variant))
        out.append({**r, "path": path.replace("\\", "/")})
    return out


def cmd_train(arm: str, family: str, variant: str = "mask") -> None:
    import joblib
    import arm_train as A
    import p2_common as C
    import p2_head as H
    out = os.path.join(A.arm_dir(PLAN, arm), "heads", f"{family}_seed{SEED}_f{FRAMES}_{variant}")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    t0 = time.time()
    rows = elem_rows(arm, variant)
    t1 = time.time()
    C.seed_all(SEED)
    paths = [r["path"] for r in rows]
    y = np.array([int(r["label"] == C.POS_CLASS) for r in rows])
    if family == "dino":
        X = H.embed(H.load_dino(), paths)
    else:
        import arm_heads as AH
        X = AH.embed_jepa(paths)
    t2 = time.time()
    clf = H.fit_head(X, y, SEED)
    os.makedirs(out)
    joblib.dump(clf, os.path.join(out, "head.joblib"))
    log = {"plan": PLAN, "arm": arm, "family": family, "seed": SEED, "frames": FRAMES, "variant": variant,
           "n_rows": len(rows), "n_kalipta": int(y.sum()), "train_accuracy": float((clf.predict(X) == y).mean()),
           "seconds": {"crops": round(t1 - t0, 1), "features": round(t2 - t1, 1), "fit": round(time.time() - t2, 1)}}
    with open(os.path.join(out, "train_log.json"), "xb") as fh:
        fh.write((json.dumps(log, indent=1) + "\n").encode("utf-8"))
    print(f"{arm} {family} {variant}: {len(rows)} crops, train accuracy {log['train_accuracy']:.4f}, {log['seconds']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("test", "train"))
    ap.add_argument("--storey", type=int, choices=(1, 2, 3))
    ap.add_argument("--arm")
    ap.add_argument("--family", choices=("dino", "jepa"))
    ap.add_argument("--variant", choices=("mask", "tight"), default="mask")
    a = ap.parse_args(argv)
    if a.cmd == "test":
        cmd_test(a.storey, a.variant)
    else:
        cmd_train(a.arm, a.family, a.variant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
