"""test_model.py -- tests of scripts/cmp728/features.py and train_head.py on synthetic data only. Plain asserts.

Run:  python -B scripts/cmp728/test_model.py [--keep]
Exits 0 when every test passes, 1 otherwise.

No real crop, image or label is read: the 6 test images are drawn here with PIL, and every feature, manifest and
label of the training and prediction tests is synthetic. Files go to work/out/cmp728/dev/test_model/ (emptied at the
start, removed at the end unless --keep). Everything runs on the CPU: CUDA_VISIBLE_DEVICES=-1 is set before torch is
imported (protocol rule 7). While the DINOv2 tests run, the process carries an invalid proxy (HTTP(S)_PROXY /
ALL_PROXY = http://127.0.0.1:9) and every socket connect / DNS lookup is replaced by a function that records the
attempt and raises, so a hub or checkpoint download would fail the test.
sklearn is used only as an independent reference for macro-F1.

Review fixes covered (2026-11-28): the 576x768 size rule of contract feature sets (cache hits included), the
recorded path column, byte-identical .npz files, the freeze guards on checkpoints, sim_summary.json and index.json,
the summary rebuilt by every train() (also via the CLI, which must set CUDA_VISIBLE_DEVICES=-1), duplicate
sample_ids, split maps that differ across arms or from poses.csv, and extractor settings that differ between
feature files.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU-only test (rule 7); set before torch is imported below

import csv
import glob
import hashlib
import json
import shutil
import socket
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features as F  # noqa: E402
import train_head as T  # noqa: E402

DEV = os.path.join(F.ROOT, "work", "out", "cmp728", "dev", "test_model")
NET_ATTEMPTS: list[str] = []


# ------------------------------------------------------------------------------------------------ network block
class _Blocked(OSError):
    pass


def block_network() -> dict:
    """Invalid proxy in the environment, and socket connect / DNS replaced by recorders that raise."""
    saved = {"env": {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy",
                                                    "https_proxy")},
             "connect": socket.socket.connect, "connect_ex": socket.socket.connect_ex,
             "create_connection": socket.create_connection, "getaddrinfo": socket.getaddrinfo}
    for k in saved["env"]:
        os.environ[k] = "http://127.0.0.1:9"

    def refuse(name):
        def f(*a, **k):
            NET_ATTEMPTS.append(f"{name}{a[1:] if name.startswith('socket.') else a}")
            raise _Blocked(f"network blocked by test_model.py ({name})")
        return f

    socket.socket.connect = refuse("socket.connect")
    socket.socket.connect_ex = refuse("socket.connect_ex")
    socket.create_connection = refuse("create_connection")
    socket.getaddrinfo = refuse("getaddrinfo")
    return saved


def unblock_network(saved: dict) -> None:
    for k, v in saved["env"].items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    socket.socket.connect = saved["connect"]
    socket.socket.connect_ex = saved["connect_ex"]
    socket.create_connection = saved["create_connection"]
    socket.getaddrinfo = saved["getaddrinfo"]


# ------------------------------------------------------------------------------------------------ synthetic data
def make_images(folder: str, n: int = 6) -> list[str]:
    """n synthetic 576x768 JPEGs (q90): gradients, stripes and discs, different per image (seeded)."""
    from PIL import Image, ImageDraw
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(7)
    paths = []
    yy, xx = np.mgrid[0:768, 0:576]
    for i in range(n):
        base = np.stack([(xx * (i + 1) / 576 * 255) % 256, (yy / 768 * 255 + 40 * i) % 256,
                         np.full_like(xx, 30 * i % 256)], axis=2).astype(np.uint8)
        im = Image.fromarray(base)
        d = ImageDraw.Draw(im)
        for _ in range(5):
            x0, y0 = int(rng.integers(0, 500)), int(rng.integers(0, 700))
            d.ellipse([x0, y0, x0 + int(rng.integers(20, 150)), y0 + int(rng.integers(20, 150))],
                      fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        if i % 2:
            for x in range(0, 576, 24 + 4 * i):
                d.rectangle([x, 0, x + 6, 767], fill=(200, 200, 200))
        p = os.path.join(folder, f"syn_{i}.jpg")
        im.save(p, quality=90)
        paths.append(p)
    return paths


def separable(n_per: int, seed: int, scale: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """3 Gaussian classes in 768-d: unit noise around fixed class means N(0, scale^2) per dimension (pairwise mean
    distance ~ scale * sqrt(1536) = 5.9 sigma at 0.15: separable, but the head needs several epochs to get there)."""
    rng = np.random.default_rng(seed)
    means = np.random.default_rng(123).normal(0, 1, (3, 768)).astype(np.float32) * scale
    X = np.concatenate([means[c] + rng.normal(0, 1, (n_per, 768)) for c in range(3)]).astype(np.float32)
    y = np.repeat(np.arange(3), n_per)
    return X, y


def fake_meta(set_name: str, precision: str = "fp32") -> dict:
    """A features.py-shaped meta (the keys train_head.extractor_of reads) with fixed fake hashes."""
    return {"set": set_name, "dim": 768, "precision": precision,
            "sha256": {"script": "5" * 64, "checkpoint": "c" * 64, "hub:hubconf.py": "a" * 64},
            "preprocess": {"version": F.PREPROC_VERSION, "resize_wh": [F.INPUT_W, F.INPUT_H], "filter": "PIL BICUBIC",
                           "mean": F.MEAN.tolist(), "std": F.STD.tolist()},
            "feature": "concat(x_norm_clstoken, mean(x_norm_patchtokens))"}


def write_npz(path: str, ids, X, shas, meta: dict | None) -> None:
    arrays = {"ids": np.array(ids), "feats": np.asarray(X, np.float32), "sha256": np.array(shas, dtype="<U64")}
    if meta is not None:
        arrays["meta"] = np.array(json.dumps(meta, sort_keys=True))
    F._atomic_npz(path, **arrays)


def write_fake_arm(out_root: str, arm: str, seed: int, meta: dict | None = None) -> None:
    """features/sim_<arm>.npz and sim/<arm>/manifest.csv with 200/class train and 50/class val rows. The sample_ids
    are shared by all arms (pose-matched arms, D7); the image sha256 differ per arm."""
    Xtr, ytr = separable(200, seed)
    Xva, yva = separable(50, seed + 100)
    X = np.concatenate([Xtr, Xva])
    y = np.concatenate([ytr, yva])
    split = ["train"] * len(ytr) + ["val"] * len(yva)
    ids = [f"s{i:05d}" for i in range(len(y))]
    shas = [hashlib.sha256(f"{arm}/{i}".encode()).hexdigest() for i in range(len(y))]
    os.makedirs(os.path.join(out_root, "features"), exist_ok=True)
    write_npz(os.path.join(out_root, "features", f"sim_{arm}.npz"), ids, X, shas,
              fake_meta(f"sim_{arm}") if meta is None else meta)
    os.makedirs(os.path.join(out_root, "sim", arm), exist_ok=True)
    with open(os.path.join(out_root, "sim", arm, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "split", "label", "vis_frac", "occluded_by", "clutter_tries", "img_path", "sha256"])
        for i in range(len(y)):
            w.writerow([ids[i], split[i], T.CLASSES[y[i]], 1.0, "none", 0, f"img/{ids[i]}.jpg", shas[i]])


def write_fake_real(out_root: str, precision: str = "fp32") -> dict:
    """real/crops_manifest.csv with 12 crops per variant and features/real_<variant>.npz (in shuffled order)."""
    rows, per = [], {}
    rng = np.random.default_rng(5)
    for variant in T.VARIANTS:
        X, _ = separable(4, 77 if variant == "noise" else 78)
        ids = [f"{variant}_2d_S90{j:02d}_tour0" for j in range(len(X))]
        shas = [f"{j + (1000 if variant == 'zero' else 0):064x}" for j in range(len(X))]
        for cid, s in zip(ids, shas):
            rows.append({"crop_id": cid, "variant": variant, "floor": "Kat_2", "tour": 0, "column_id": cid[len(variant)
                         + 1:-6], "sha256": s, "crop_path": f"work/out/cmp728/real/crops/{cid}.jpg"})
        perm = rng.permutation(len(ids))
        write_npz(os.path.join(out_root, "features", f"real_{variant}.npz"), np.array(ids)[perm], X[perm],
                  np.array(shas, dtype="<U64")[perm], fake_meta(f"real_{variant}", precision))
        per[variant] = ids
    os.makedirs(os.path.join(out_root, "real"), exist_ok=True)
    cols = ["crop_id", "variant", "floor", "tour", "column_id", "view_item", "frame", "frame_path", "noise_dx",
            "noise_dy", "noise_dpsi_deg", "x0", "y0", "x1", "y1", "crop_path", "sha256"]
    with open(os.path.join(out_root, "real", "crops_manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="0")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return per


# ------------------------------------------------------------------------------------------------ tests
def test_features_offline_deterministic():
    folder = os.path.join(DEV, "features")
    paths = make_images(os.path.join(folder, "imgs"))
    lst = os.path.join(folder, "list.txt")
    with open(lst, "w") as f:
        f.write("\n".join(paths) + "\n")
    saved = block_network()
    try:
        out = os.path.join(folder, "test6.npz")
        cache = os.path.join(folder, "cache")
        meta1 = F.build_set("test6", lst, out_path=out, device="cpu", num_workers=0, batch_size=4, cache_dir=cache,
                            log=lambda *a: None)
        ids, feats, shas, meta = F.load_set(out)
        assert feats.shape == (6, 768) and feats.dtype == np.float32, feats.shape
        assert np.isfinite(feats).all()
        assert list(ids) == [f"syn_{i}" for i in range(6)], ids
        assert list(shas) == [F.sha256_file(p) for p in paths]
        assert meta["sha256"]["checkpoint"] == F.checkpoint_sha256() and meta["precision"] == "fp32"
        assert meta1["stats"]["n_computed"] == 6 and meta["off_size"] == 0 and meta["path_col"] is None, meta
        assert T.extractor_of(meta, out)["checkpoint_sha256"] == F.checkpoint_sha256()  # train_head reads it
        npz_sha1 = F.sha256_file(out)
        # distinct images give distinct features (not a constant output)
        assert min(np.linalg.norm(feats[i] - feats[j]) for i in range(6) for j in range(i)) > 1e-2
        # second, independent computation: no cache, 2 DataLoader workers, another batch size -> identical
        feats2, _, st2 = F.extract(paths, device="cpu", batch_size=3, num_workers=2, cache_dir=None,
                                   log=lambda *a: None)
        assert st2["n_computed"] == 6
        diff = float(np.abs(feats2 - feats).max())
        assert np.array_equal(feats2, feats), f"re-run differs, max |d| = {diff}"
        # resume: the cache serves all 6 and the written set is identical
        meta3 = F.build_set("test6", lst, out_path=out, device="cpu", num_workers=0, cache_dir=cache,
                            log=lambda *a: None)
        assert meta3["stats"]["n_computed"] == 0 and meta3["stats"]["n_cache_hits"] == 6
        assert np.array_equal(F.load_set(out)[1], feats)
        assert F.sha256_file(out) == npz_sha1, "same inputs, different .npz bytes"
        # the loaded weights are the checkpoint's (strict load)
        import torch
        model = F.load_model("cpu")
        ck = torch.load(F.CHECKPOINT, map_location="cpu", weights_only=True)
        sd = model.state_dict()
        assert set(sd) == set(ck) and all(torch.equal(sd[k], ck[k]) for k in ck)
    finally:
        unblock_network(saved)
    assert not NET_ATTEMPTS, f"network was attempted: {NET_ATTEMPTS[:3]}"
    print(f"    features (6, 768) finite; rerun identical; cache resume ok (same .npz bytes); no network attempt")


def test_features_size_rule():
    """Contract sets must be 576x768 (cache hits included); ad-hoc sets count off-size images in meta; the
    auto-detected path column is recorded."""
    folder = os.path.join(DEV, "features")
    paths = [os.path.join(folder, "imgs", f"syn_{i}.jpg") for i in range(6)]
    cache = os.path.join(folder, "cache")  # filled by test_features_offline_deterministic: all 6 are cache hits
    from PIL import Image
    small = os.path.join(folder, "imgs_small", "small.jpg")
    os.makedirs(os.path.dirname(small), exist_ok=True)
    Image.fromarray(np.full((300, 300, 3), 90, np.uint8)).save(small, quality=90)

    def manifest(name, ps):
        man = os.path.join(folder, name)
        with open(man, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "split", "label", "img_path", "sha256"])
            for i, p in enumerate(ps):
                w.writerow([f"s{i}", "train", "concrete", p, F.sha256_file(p)])
        return man

    good, bad = manifest("good.csv", paths), manifest("bad.csv", paths + [small])
    saved = block_network()
    try:
        side = F.build_set("sim_plain", good, out_path=os.path.join(folder, "sim_plain.npz"), device="cpu",
                           num_workers=0, cache_dir=cache, log=lambda *a: None)
        assert side["stats"]["n_computed"] == 0 and side["path_col"] == "img_path" and side["off_size"] == 0
        assert F.load_set(os.path.join(folder, "sim_plain.npz"))[3]["path_col"] == "img_path"
        try:  # the 6 good images are cache hits; the check still sees the 300x300 one
            F.build_set("sim_plain", bad, out_path=os.path.join(folder, "sim_bad.npz"), device="cpu",
                        num_workers=0, cache_dir=cache, log=lambda *a: None)
        except ValueError as e:
            assert "576x768" in str(e), e
        else:
            raise AssertionError("an off-size image was accepted in a contract set")
        assert not os.path.exists(os.path.join(folder, "sim_bad.npz"))
        out = os.path.join(folder, "adhoc.npz")
        s1 = F.build_set("adhoc", bad, ids_col="sample_id", out_path=out, device="cpu", num_workers=0,
                         cache_dir=cache, log=lambda *a: None)
        s2 = F.build_set("adhoc", bad, ids_col="sample_id", out_path=out, device="cpu", num_workers=0,
                         cache_dir=cache, log=lambda *a: None)
        assert s1["stats"]["n_computed"] == 1 and s2["stats"]["n_computed"] == 0
        assert s1["off_size"] == s2["off_size"] == 1 and F.load_set(out)[3]["off_size"] == 1
    finally:
        unblock_network(saved)
    assert not NET_ATTEMPTS, f"network was attempted: {NET_ATTEMPTS[:3]}"
    print("    contract set with a 300x300 image refused (cache hits checked too); ad-hoc off_size 1 after resume")


def test_read_list_manifest():
    folder = os.path.join(DEV, "features")
    paths = [os.path.join(folder, "imgs", f"syn_{i}.jpg") for i in range(6)]
    man = os.path.join(folder, "manifest.csv")
    with open(man, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop_id", "variant", "crop_path", "sha256"])
        for i, p in enumerate(paths):
            w.writerow([f"c{i}", "noise" if i < 4 else "zero", os.path.relpath(p, F.ROOT), F.sha256_file(p)])
    ids, got, sha, pcol = F.read_list(man, "crop_id", "crop_path", {"variant": "noise"})
    assert ids == ["c0", "c1", "c2", "c3"] and [os.path.normcase(g) for g in got] == \
        [os.path.normcase(os.path.normpath(p)) for p in paths[:4]] and len(sha) == 4 and pcol == "crop_path"
    assert F.read_list(man, "crop_id", None, {"variant": "zero"})[3] == "crop_path"  # auto-detected
    for bad in (dict(ids_col="nope", path_col="crop_path"), dict(ids_col="crop_id", path_col="nope")):
        try:
            F.read_list(man, filters=None, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"read_list accepted {bad}")


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(3)
    for _ in range(50):
        yt, yp = rng.integers(0, 3, 40), rng.integers(0, 3, 40)
        if _ % 5 == 0:
            yp[:] = 2
        ref = f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0)
        assert abs(T.macro_f1(yt, yp)[0] - ref) < 1e-12


def _state(pt):
    import torch
    return torch.load(pt, map_location="cpu", weights_only=True)["state_dict"]


def test_train_separable_and_bit_identical():
    import torch
    root = os.path.join(DEV, "train")
    write_fake_arm(root, "plain", 0)
    rec1 = T.train("plain", 0, out_root=root, log=lambda *a: None)
    pt, js = T.model_paths(root, "plain", 0)
    s1 = {k: v.clone() for k, v in _state(pt).items()}
    rec2 = T.train("plain", 0, out_root=root, log=lambda *a: None)
    s2 = _state(pt)
    assert rec1["val_macro_f1"] > 0.95, rec1["val_macro_f1"]
    assert set(s1) == set(s2) and all(torch.equal(s1[k], s2[k]) for k in s1), "same seed, different weights"
    assert rec1["best_epoch"] == rec2["best_epoch"] and rec1["curve"] == rec2["curve"]
    assert len(rec1["curve"]) == 20 and 1 <= rec1["best_epoch"] <= 20
    best = max(c["val_macro_f1"] for c in rec1["curve"])
    assert rec1["curve"][rec1["best_epoch"] - 1]["val_macro_f1"] == best == rec1["val_macro_f1"]
    assert all(c["val_macro_f1"] < best for c in rec1["curve"][:rec1["best_epoch"] - 1]), "not the earliest best"
    assert rec1["class_counts"]["train"] == {"starter_bars": 200, "formwork": 200, "concrete": 200}
    assert rec1["features"]["sha256"] == F.sha256_file(os.path.join(root, "features", "sim_plain.npz"))
    assert rec1["model"]["sha256"] == rec2["model"]["sha256"] == F.sha256_file(pt), "same seed, other .pt bytes"
    rec3 = T.train("plain", 1, out_root=root, log=lambda *a: None)
    s3 = _state(T.model_paths(root, "plain", 1)[0])
    assert not all(torch.equal(s1[k], s3[k]) for k in s1), "seeds 0 and 1 gave identical weights"
    model, blob = T.load_head(pt)
    assert blob["best_epoch"] == rec2["best_epoch"]
    print(f"    val macro-F1 {rec1['val_macro_f1']:.4f} (best epoch {rec1['best_epoch']}); seed 0 twice bit-identical; "
          f"seed 1 {rec3['val_macro_f1']:.4f}")


def test_predictions_contract():
    root = os.path.join(DEV, "predict")
    for k, arm in enumerate(T.ARMS):
        write_fake_arm(root, arm, 10 * k)
    real_ids = write_fake_real(root)
    for arm in T.ARMS:
        T.train(arm, 0, out_root=root, log=lambda *a: None)
    res = T.predict_all(out_root=root, seeds=(0,), log=lambda *a: None)
    for variant in T.VARIANTS:
        folder = os.path.join(root, "preds", variant)
        for arm in T.ARMS:
            with open(os.path.join(folder, f"{arm}_seed0.csv"), newline="") as f:
                rows = list(csv.reader(f))
            assert tuple(rows[0]) == T.PRED_COLUMNS == ("crop_id", "model", "seed", "pred", "p_starter_bars",
                                                         "p_formwork", "p_concrete"), rows[0]
            assert [r[0] for r in rows[1:]] == real_ids[variant], "not in manifest order"
            for r in rows[1:]:
                p = np.array([float(v) for v in r[4:]])
                assert r[1] == arm and r[2] == "0" and r[3] == T.CLASSES[int(np.argmax(p))]
                assert abs(p.sum() - 1) < 1e-5 and (p >= 0).all()
        # the frozen scorer reads the folder without complaint
        import score
        runs, notes = score.read_predictions(folder)
        assert sorted(runs) == sorted((a, 0) for a in T.ARMS) and not notes, notes
        assert set(res[f"real_{variant}"]["files_sha256"]) == {f"{a}_seed0.csv" for a in T.ARMS}
    cells = res["sim_matrix"]["cells"]
    assert len(cells) == 9 and all(os.path.exists(os.path.join(root, "preds_sim", f"{c['train_arm']}_seed0__on_"
                                                               f"{c['test_arm']}.csv")) for c in cells)
    with open(os.path.join(root, "preds_sim", "plain_seed0__on_clutter.csv"), newline="") as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == T.PRED_COLUMNS and len(rows) == 1 + 150
    # rule-5 guard: a rerun with identical predictions is fine; changed predictions need --overwrite
    T.predict_all(out_root=root, seeds=(0,), sim=False, log=lambda *a: None)
    victim = os.path.join(root, "preds", "noise", "plain_seed0.csv")
    with open(victim, "a") as f:
        f.write("x\n")
    try:
        T.predict_all(out_root=root, seeds=(0,), sim=False, log=lambda *a: None)
    except RuntimeError:
        pass
    else:
        raise AssertionError("frozen predictions were overwritten")
    T.predict_all(out_root=root, seeds=(0,), sim=False, overwrite=True, log=lambda *a: None)
    # a missing model is an error unless allowed
    try:
        T.predict_all(out_root=root, seeds=(0, 1), sim=False, log=lambda *a: None)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing models were not reported")
    print("    prediction CSVs follow the contract; score.read_predictions accepts them; freeze guard works")


def _expect(exc, fn, *a, contains: str = "", **k):
    try:
        fn(*a, **k)
    except exc as e:
        assert contains in str(e), f"{exc.__name__} without {contains!r}: {e}"
        return str(e)
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def _bytes(path):
    with open(path, "rb") as f:
        return f.read()


def test_freeze_guards():
    """Rule 5: frozen checkpoints, sim_summary.json and index.json are never silently replaced; old files are kept."""
    import score
    root = os.path.join(DEV, "freeze")
    q = lambda *a: None  # noqa: E731
    for k, arm in enumerate(T.ARMS):
        write_fake_arm(root, arm, 10 * k)
    write_fake_real(root)
    summ = os.path.join(root, "models", "sim_summary.json")
    for n, arm in enumerate(T.ARMS, start=1):  # per-model training rebuilds the summary every time
        T.train(arm, 0, out_root=root, log=q)
        assert len(T._read_json(summ)["items"]) == n
    vals = score.read_sim_summary(summ)
    assert {k: float(v) for k, v in vals.items()} == {
        (a, 0): T._read_json(T.model_paths(root, a, 0)[1])["val_macro_f1"] for a in T.ARMS}
    T.predict_all(out_root=root, seeds=(0,), log=q)
    ix = {v: os.path.join(root, "preds", v, "index.json") for v in T.VARIANTS}
    ix1 = {v: _bytes(p) for v, p in ix.items()}
    s1 = _bytes(summ)
    pt, js = T.model_paths(root, "plain", 0)
    pt1, js1 = _bytes(pt), _bytes(js)
    firsts = {v: T._read_json(p) for v, p in ix.items()}
    first = firsts["noise"]
    assert first["first_written"] == first["written"] and first["history"] == []
    assert first["features"]["meta"]["set"] == "real_noise" and set(first["train_features"]) == \
        {f"{a}_seed0" for a in T.ARMS}
    # (c) an unchanged rerun leaves index.json byte-identical
    T.predict_all(out_root=root, seeds=(0,), log=q)
    assert all(_bytes(p) == ix1[v] for v, p in ix.items()) and _bytes(summ) == s1
    # (a) retraining a frozen model with identical bytes: .pt, .json and summary untouched
    T.train("plain", 0, out_root=root, log=q)
    assert _bytes(pt) == pt1 and _bytes(js) == js1 and _bytes(summ) == s1
    # (a) other bytes (changed features) are refused and change nothing
    fpath = os.path.join(root, "features", "sim_plain.npz")
    ids, X, shas, meta = T._load_npz(fpath)
    write_npz(fpath, ids, X + np.random.default_rng(1).normal(0, 0.3, X.shape).astype(np.float32), shas, meta)
    _expect(RuntimeError, T.train, "plain", 0, out_root=root, log=q, contains="rule 5")
    assert _bytes(pt) == pt1 and _bytes(js) == js1 and _bytes(summ) == s1
    assert not glob.glob(pt + ".replaced.*")
    # --overwrite replaces it and keeps the old .pt, .json and summary aside
    rec = T.train("plain", 0, out_root=root, overwrite=True, log=q)
    assert _bytes(glob.glob(pt + ".replaced.*")[0]) == pt1 and _bytes(glob.glob(js + ".replaced.*")[0]) == js1
    assert rec["replaced"]["files"] and _bytes(pt) != pt1
    assert _bytes(glob.glob(summ + ".replaced.*")[0]) == s1 and len(T._read_json(summ)["history"]) == 1
    # (b) the summary guard on its own: an item of a frozen model may not change without --overwrite
    doc = T._read_json(js)
    doc["val_macro_f1"] = 0.5
    T._atomic_json(js, doc)
    _expect(RuntimeError, T.write_sim_summary, root, log=q, contains="rule 5")
    doc["val_macro_f1"] = rec["val_macro_f1"]
    T._atomic_json(js, doc)
    # a .pt that does not match its record is an error
    good_pt = _bytes(pt)
    with open(pt, "ab") as f:
        f.write(b"x")
    _expect(ValueError, T.write_sim_summary, root, log=q, contains="differs from its record")
    with open(pt, "wb") as f:
        f.write(good_pt)
    # the frozen real CSVs would change: refused; --overwrite keeps the old CSV and index aside
    _expect(RuntimeError, T.predict_all, out_root=root, seeds=(0,), sim=False, log=q, contains="rule 5")
    assert all(_bytes(p) == ix1[v] for v, p in ix.items())
    T.predict_all(out_root=root, seeds=(0,), sim=False, overwrite=True, log=q)
    for v, p in ix.items():
        new = T._read_json(p)
        assert new["first_written"] == firsts[v]["first_written"] == firsts[v]["written"]
        assert len(new["history"]) == 1 and "files_sha256" in new["history"][0]["changed"]
        assert _bytes(os.path.join(os.path.dirname(p), new["history"][0]["kept_as"])) == ix1[v]
        assert len(glob.glob(os.path.join(os.path.dirname(p), "plain_seed0.csv.replaced.*"))) == 1
        runs, notes = score.read_predictions(os.path.dirname(p))
        assert sorted(runs) == sorted((a, 0) for a in T.ARMS) and not notes, notes
    print("    frozen .pt/.json/summary/index untouched on identical reruns; changes refused; --overwrite keeps old")


def test_input_checks():
    """Duplicate sample_ids, split maps that differ across arms or from poses.csv, extractor mismatches."""
    root = os.path.join(DEV, "checks")
    q = lambda *a: None  # noqa: E731
    for k, arm in enumerate(T.ARMS):
        write_fake_arm(root, arm, 10 * k)
    write_fake_real(root)
    sim = os.path.join(root, "sim")
    man = os.path.join(sim, "plain", "manifest.csv")
    rows = T._read_csv(man)

    def write_rows(path, rs):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)

    # (ii) a sample in train and val at once
    write_rows(man, rows + [dict(rows[0], split="val")])
    _expect(ValueError, T.load_arm, "plain", os.path.join(root, "features"), sim, contains="appears twice")
    write_rows(man, rows)
    # (i) another arm with one sample moved from train to val
    man2 = os.path.join(sim, "clutter", "manifest.csv")
    rows2 = T._read_csv(man2)
    write_rows(man2, [dict(r, split="val") if r["sample_id"] == "s00000" else r for r in rows2])
    _expect(ValueError, T.train_all, out_root=root, seeds=(0,), log=q, contains="split maps differ")
    write_rows(man2, rows2)
    # poses.csv disagreeing with a manifest
    write_rows(os.path.join(sim, "poses.csv"), [{"sample_id": r["sample_id"], "split": "val" if i == 3 else
                                                 r["split"]} for i, r in enumerate(rows)])
    _expect(ValueError, T.train, "plain", 0, out_root=root, log=q, contains="poses.csv")
    write_rows(os.path.join(sim, "poses.csv"), [{"sample_id": r["sample_id"], "split": r["split"]} for r in rows])
    # the CLI trains one model, hides the GPU (rule 7) and rebuilds the summary
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    try:
        for arm in T.ARMS:
            assert T.main(["train", "--arm", arm, "--seed", "0", "--out-root", root]) == 0
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    finally:
        os.environ["CUDA_VISIBLE_DEVICES"] = prev if prev is not None else "-1"
    assert len(T._read_json(os.path.join(root, "models", "sim_summary.json"))["items"]) == 3
    # (iii) a real set extracted with bf16 is refused before anything is written
    write_fake_real(root, precision="bf16")
    _expect(ValueError, T.predict_all, out_root=root, seeds=(0,), log=q, contains="precision")
    assert not os.path.exists(os.path.join(root, "preds"))
    write_fake_real(root)
    # a sim arm with another extractor, and a feature file without meta
    fpath = os.path.join(root, "features", "sim_appearance.npz")
    ids, X, shas, meta = T._load_npz(fpath)
    write_npz(fpath, ids, X, shas, dict(meta, preprocess=dict(meta["preprocess"], version="p9")))
    _expect(ValueError, T.predict_all, out_root=root, seeds=(0,), real=False, log=q, contains="preprocess")
    write_npz(fpath, ids, X, shas, None)
    _expect(ValueError, T.load_arm, "appearance", os.path.join(root, "features"), sim, contains="meta")
    write_npz(fpath, ids, X, shas, meta)
    # a model trained on other features than the current ones is refused in the matrix
    write_npz(fpath, ids, X + 0.01, shas, meta)
    _expect(ValueError, T.predict_all, out_root=root, seeds=(0,), real=False, log=q, contains="retrain")
    write_npz(fpath, ids, X, shas, meta)
    res = T.predict_all(out_root=root, seeds=(0,), log=q)
    assert len(res["sim_matrix"]["cells"]) == 9 and res["sim_matrix"]["split_check"]["poses_csv"]
    print("    duplicate ids, split mismatches (arms, poses.csv), extractor mismatches refused; CLI sets "
          "CUDA_VISIBLE_DEVICES=-1")


def main() -> int:
    keep = "--keep" in sys.argv
    if os.path.isdir(DEV):
        shutil.rmtree(DEV)
    os.makedirs(DEV)
    tests = [test_features_offline_deterministic, test_features_size_rule, test_read_list_manifest,
             test_macro_f1_matches_sklearn, test_train_separable_and_bit_identical, test_predictions_contract,
             test_freeze_guards, test_input_checks]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    if not keep and not failed:
        shutil.rmtree(DEV, ignore_errors=True)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
