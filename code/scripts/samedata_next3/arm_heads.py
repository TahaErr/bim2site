"""Frozen-encoder heads of an arm, the first round's DINO and JEPA families (JEPA was added as
the third family on 17 Dec 2026). The arm's crops and subset are arm_train's (rows.json, the nested subset of the
plan's draw order, the dropped draws left out); the head is the frozen DINOv2 head's: StandardScaler +
LogisticRegression (p2_common.HEAD: C 1.0, class_weight balanced, max_iter 5000; random_state the seed).

  dino  DINOv2 ViT-B/14 from the local torch-hub copy: CLS + mean patch token (1536-d) of the crop resized to
        392 x 518 (p2_head.embed)
  jepa  V-JEPA 2 ViT-L (facebook/vjepa2-vitl-fpc64-256, the Hugging Face cache only): the crop as a two-frame clip
        (the model's tubelet is two frames) through its video processor (256 x 256), the mean of the last hidden
        state (1024-d; the model has no CLS token)

  python -B scripts/samedata/arm_heads.py --plan pool1213 --arm sim25d --family dino --seed 0 --frames 1003

Writes work/out/samedata/<plan>/arms/<arm>/heads/<family>_seed<S>_f<N>/ (refused when it exists): head.joblib,
features.npz (ids, X, y with y = 1 for kalipta) and train_log.json. Run the GPU check before it.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import arm_train as A  # noqa: E402
import p2_common as C  # noqa: E402
import p2_head as H  # noqa: E402

JEPA = "facebook/vjepa2-vitl-fpc64-256"
FAMILIES = ("dino", "jepa")


def embed_jepa(paths: list, batch: int = 16) -> np.ndarray:
    import torch
    from PIL import Image
    from transformers import AutoVideoProcessor, VJEPA2Model
    proc = AutoVideoProcessor.from_pretrained(JEPA, local_files_only=True)
    model = VJEPA2Model.from_pretrained(JEPA, local_files_only=True).eval().to("cuda")
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            clips = []
            for p in paths[s:s + batch]:
                with Image.open(p) as im:
                    img = np.asarray(im.convert("RGB"))
                clips.append(np.stack([img, img]))
            x = proc(clips, return_tensors="pt")["pixel_values_videos"].to("cuda")
            out.append(model(pixel_values_videos=x).last_hidden_state.mean(1).float().cpu().numpy())
    return np.concatenate(out, 0)


def run(plan: str, arm: str, family: str, seed: int, frames) -> str:
    import joblib
    rows = json.load(open(os.path.join(A.arm_dir(plan, arm), "rows.json"), encoding="utf-8"))["rows"]
    rows = A.subset(plan, rows, frames)
    out = os.path.join(A.arm_dir(plan, arm), "heads", f"{family}_seed{seed}_f{frames or 'all'}")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    C.seed_all(seed)
    paths = [r["path"] for r in rows]
    y = np.array([int(r["label"] == C.POS_CLASS) for r in rows])
    t0 = time.time()
    X = H.embed(H.load_dino(), paths) if family == "dino" else embed_jepa(paths)
    t1 = time.time()
    if not np.isfinite(X).all():
        raise SystemExit(f"{arm} {family}: features that are not finite")
    clf = H.fit_head(X, y, seed)
    train_acc = float((clf.predict(X) == y).mean())
    os.makedirs(out)
    joblib.dump(clf, os.path.join(out, "head.joblib"))
    with open(os.path.join(out, "features.npz"), "xb") as fh:
        np.savez(fh, ids=np.array([r["id"] for r in rows]), X=X, y=y)
    log = {"plan": plan, "arm": arm, "family": family, "seed": seed, "frames": frames, "n_rows": len(rows),
           "n_kalipta": int(y.sum()), "dim": int(X.shape[1]), "train_accuracy": train_acc,
           "encoder": "dinov2_vitb14 (local torch hub)" if family == "dino" else JEPA, "head": C.HEAD,
           "seconds": {"features": round(t1 - t0, 1), "fit": round(time.time() - t1, 1)}}
    with open(os.path.join(out, "train_log.json"), "xb") as fh:
        fh.write((json.dumps(log, indent=1) + "\n").encode("utf-8"))
    print(f"{arm} {family} seed{seed}_f{frames}: {len(rows)} crops, dim {X.shape[1]}, train accuracy "
          f"{train_acc:.4f}, features {log['seconds']['features']} s, fit {log['seconds']['fit']} s, {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--arm", required=True, choices=A.ARMS)
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None)
    a = ap.parse_args(argv)
    run(a.plan, a.arm, a.family, a.seed, a.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
