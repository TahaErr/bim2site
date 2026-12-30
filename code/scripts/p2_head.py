"""P2 student S_head: frozen DINOv2 ViT-B/14 features + logistic regression, teacher arm A or B.

  features --images <txt of absolute image paths> --out <npz cache keyed by image sha1>
  train    --arm A|B --items <txt of pool item names> --seed N --out <dir> [--features <npz>] [--shuffle-labels]
  predict  --model <dir or head.joblib> --images <txt of absolute image paths> --out <json {path: p_formwork}>
           [--features <npz>]

Features: CLS token concatenated with the mean patch token (x_norm_*, 768 + 768) of the full crop resized to
392x518 (w x h), ImageNet normalisation, fp32.  Classifier: StandardScaler + LogisticRegression(C=1.0,
class_weight='balanced', max_iter=5000, random_state=seed).  Weights: the local torch-hub copy of
dinov2_vitb14 (never downloaded).  Missing cache entries are computed on the fly and added to the cache.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2_common as C  # noqa: E402

C.offline_env()
DEFAULT_CACHE = C.OUT_DIR / "features" / "dinov2_vitb14.npz"


def load_dino():
    import torch
    if not (C.DINO_HUB / "hubconf.py").is_file() or not C.DINO_CKPT.is_file():
        raise FileNotFoundError(f"no local DINOv2 ViT-B/14 ({C.DINO_HUB}, {C.DINO_CKPT}); downloads are not allowed")
    m = torch.hub.load(str(C.DINO_HUB), "dinov2_vitb14", source="local", pretrained=False)
    sd = torch.load(str(C.DINO_CKPT), map_location="cpu")
    m.load_state_dict(sd, strict=True)
    return m.eval().to("cuda")


def embed(model, paths, batch: int = 16) -> np.ndarray:
    import torch
    from PIL import Image
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            ims = []
            for p in paths[s:s + batch]:
                with Image.open(p) as im:
                    im = im.convert("RGB").resize(C.DINO_WH, Image.BICUBIC)
                ims.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
            x = (torch.stack(ims).cuda() - mean) / std
            f = model.forward_features(x)
            out.append(torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1).float().cpu().numpy())
    return np.concatenate(out, 0)


def load_cache(path) -> dict[str, np.ndarray]:
    if path and Path(path).is_file():
        z = np.load(path, allow_pickle=False)
        return {k: v for k, v in zip(z["sha1"].tolist(), z["feats"])}
    return {}


def save_cache(path, cache: dict[str, np.ndarray]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    keys = sorted(cache)
    np.savez(path, sha1=np.array(keys), feats=np.stack([cache[k] for k in keys]).astype(np.float32))


def features_for(paths, cache_path=DEFAULT_CACHE) -> np.ndarray:
    """(n, 1536) features for the paths, through the sha1-keyed cache (computing and storing missing ones)."""
    paths = [str(p) for p in paths]
    shas = [C.sha1_file(p) for p in paths]
    cache = load_cache(cache_path)
    todo = sorted({s: p for s, p in zip(shas, paths) if s not in cache}.items())
    if todo:
        model = load_dino()
        feats = embed(model, [p for _, p in todo])
        cache.update({s: f for (s, _), f in zip(todo, feats)})
        if cache_path:
            save_cache(cache_path, cache)
    return np.stack([cache[s] for s in shas])


def fit_head(X, y, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C.HEAD["C"], class_weight=C.HEAD["class_weight"],
                                                             max_iter=C.HEAD["max_iter"], random_state=seed))
    return clf.fit(X, y)


def p_formwork(clf, X) -> np.ndarray:
    cls = list(clf.classes_)
    return clf.predict_proba(X)[:, cls.index(1)]


# ---------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--images", required=True)
    f.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=C.ARMS)
    t.add_argument("--items", required=True)
    t.add_argument("--seed", required=True, type=int)
    t.add_argument("--out", required=True)
    t.add_argument("--features", default=str(DEFAULT_CACHE))
    t.add_argument("--shuffle-labels", action="store_true")
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--features", default=str(DEFAULT_CACHE))
    return ap


def model_file(path) -> Path:
    p = Path(path)
    return p / "head.joblib" if p.is_dir() or not p.suffix else p


def validate(args):
    if args.cmd == "features":
        if not str(args.out).lower().endswith(".npz"):
            raise ValueError("--out must be a .npz file")
        return C.validate_images_file(args.images)
    if args.cmd == "train":
        if args.seed < 0:
            raise ValueError("--seed must be >= 0")
        return C.validate_items_file(args.items)
    if not model_file(args.model).is_file():
        raise ValueError(f"--model not found: {args.model}")
    if not str(args.out).lower().endswith(".json"):
        raise ValueError("--out must be a .json file")
    return C.validate_images_file(args.images)


def main(argv=None):
    import joblib
    args = build_parser().parse_args(argv)
    try:
        lst = validate(args)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    if args.cmd == "features":
        X = features_for(lst, args.out)
        print(f"{args.out}: {len(X)} images, dim {X.shape[1]}")
    elif args.cmd == "train":
        C.seed_all(args.seed)
        labels = C.load_arm_labels(args.arm)
        items, dropped = C.labelled_subset(lst, labels)
        if len({labels[i] for i in items}) < 2:
            raise SystemExit("error: the labelled items hold fewer than two classes")
        if args.shuffle_labels:
            labels = C.shuffle_labels(items, labels, args.seed)
        X = features_for([C.crop_path(i) for i in items], args.features)
        y = np.array([int(labels[i] == C.POS_CLASS) for i in items])
        clf = fit_head(X, y, args.seed)
        os.makedirs(args.out, exist_ok=True)
        joblib.dump(clf, model_file(args.out))
        log = {"arm": args.arm, "seed": args.seed, "shuffle_labels": args.shuffle_labels, "n_items": len(items),
               "n_kalipta": int(y.sum()), "n_dropped_unlabelled": len(dropped), "head": C.HEAD,
               "features": "dinov2_vitb14 CLS + mean patch, 392x518 (w x h)", "dino_ckpt": str(C.DINO_CKPT),
               "items_file_sha1": C.sha1_file(args.items), "train_acc": float(np.mean(clf.predict(X) == y))}
        json.dump(log, open(Path(args.out) / "train_log.json", "w", encoding="utf-8"), indent=1)
        print(f"saved {model_file(args.out)}: {len(items)} items")
    else:
        clf = joblib.load(model_file(args.model))
        X = features_for(lst, args.features)
        p = p_formwork(clf, X)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump({str(q): float(v) for q, v in zip(lst, p)}, open(args.out, "w", encoding="utf-8"), indent=1)
        print(f"wrote {args.out}: {len(lst)} predictions")


if __name__ == "__main__":
    main()
