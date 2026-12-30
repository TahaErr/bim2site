"""features.py -- CMP 728: frozen DINOv2 ViT-S/14 features of simulator and real crops (protocol D6, D8).

NEW file, written 2026-11-28. Contract: scripts/cmp728/CONTRACTS.md (v2), 'Features and models'.

Model (fully offline, never downloads)
  torch.hub.load(HUB_DIR, 'dinov2_vits14', source='local', pretrained=False), then
  load_state_dict(torch.load(CHECKPOINT, weights_only=True), strict=True), .eval(). source='local' imports the hub
  repo's hubconf.py from disk; pretrained=False builds the architecture with random weights and never fetches the
  checkpoint URL, so no code path reaches the network (scripts/cmp728/test_model.py proves it by blocking sockets and
  setting an invalid proxy). The DINOv2 code falls back to torch's scaled_dot_product_attention because xformers is
  not installed.

Input and feature
  JPEG bytes -> PIL decode -> RGB -> resize to 392x518 (w x h) with PIL BICUBIC -> uint8 (in the DataLoader
  workers) -> float32 / 255 -> ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225) (on the inference
  device). 392 = 28 x 14 and 518 = 37 x 14 keep the 3:4 crop aspect
  (D6). PIL's bicubic filter widens its support when shrinking (it antialiases); this is declared, and identical for
  simulator and real crops.
  Size rule (review fix 2026-11-28): build_set reads the size of EVERY listed image from its header (PIL
  Image.open(...).size, no decode), cache hits included. For the contract sets (sim_<arm>, real_<variant>) every image
  must be 576x768, else build_set raises before any feature is computed. Any other (ad-hoc --list) set is resized to
  392x518 whatever its size, and the number of images that are not 576x768 is recorded as meta['off_size'].
  Feature = concat(x_norm_clstoken, mean over tokens of x_norm_patchtokens) from forward_features: 384 + 384 = 768-d,
  float32. The patch mean is taken in float32.

Precision (decision): fp32, with TF32 switched off (torch.backends.cuda.matmul.allow_tf32 = False,
  torch.backends.cudnn.allow_tf32 = False, float32 matmul precision 'highest'). Reason: ViT-S at 1036 tokens is cheap
  on the RTX 5080, JPEG decoding is the bottleneck, so bf16 would buy little speed and cost exactness. A --precision
  bf16 option exists (autocast on CUDA) only for the agreement measurement; its cache is kept apart from fp32's.

Batching: a torch DataLoader (default 8 workers, pin_memory on CUDA, batch 64, fixed order, no shuffling). The
  workers only decode and normalise; each re-hashes the bytes it decoded, and the main process checks that hash
  against the one used for the cache lookup, so a file that changes during the run is an error.

Cache (resumable): work/out/cmp728/features/cache/<tag>/part_<NNNNN>.npz {sha256 (M,), feats (M, 768)}, written
  atomically every FLUSH_EVERY new images, keyed by the sha256 of the JPEG file bytes. tag = 'dinov2s14_<first 12
  hex of the checkpoint sha256>_<PREPROC_VERSION>_<precision>_<cpu|cuda>', so a change of weights, preprocessing,
  precision or device type never reuses old features. A rerun loads every part (in name order; the first entry of a sha wins), computes only
  the missing images and then writes the set. Identical images (same sha256) are computed once. Note: on CUDA a
  feature can differ in the last float bits with the batch it was computed in, so a resumed run may differ from an
  uninterrupted one by ~1e-6; each image's cached feature is then fixed for good.

Lists
  --set sim_<arm>     default list work/out/cmp728/sim/<arm>/manifest.csv, ids column sample_id, every split
                      (train_head.py takes the splits and labels from the manifest).
  --set real_<variant> default list work/out/cmp728/real/crops_manifest.csv, ids column crop_id, path column
                      crop_path, rows with variant == <variant> (noise | zero).
  Any other --set needs --list. A .csv list is a manifest; any other list is a text file with one image path per
  line (ids = the file name without extension, which must be unique). Path column: --path-col, else the first of
  PATH_COLS present; the column actually used is recorded as meta['path_col'] (None for a text list). Paths:
  absolute, else relative to the project root, else relative to the list's folder (the first that exists). If the
  manifest has a sha256 column, each file's sha256 must equal it.

Output: work/out/cmp728/features/<NAME>.npz {ids (N,) str, feats (N, 768) float32, sha256 (N,) str, meta (0-d str,
  JSON)} in list order, written atomically, and a readable sidecar <NAME>.json with the same meta plus timings.
  meta records the sha256 of this script, of the checkpoint, of the list file and of hubconf.py and
  vision_transformer.py of the hub repo, the preprocessing, precision, device, off_size and versions; it holds no
  time stamp. The .npz zip members carry a fixed date (1980-01-01), so the same inputs give the same file bytes
  (train_head.py compares feature files by sha256).

CLI
  python -B scripts/cmp728/features.py --set NAME [--list FILE_OR_MANIFEST] [--ids-col C] [--path-col C]
      [--filter COL=VAL ...] [--out PATH] [--device cuda|cpu] [--batch-size 64] [--num-workers 8]
      [--precision fp32|bf16] [--cache-dir DIR]

Public API
  load_model(device) -> torch.nn.Module
  preprocess(data: bytes) -> (np.ndarray (3, 518, 392) uint8, (w, h))
  normalize(batch uint8 tensor) -> float32 tensor
  embed(model, batch: torch.Tensor (uint8 or normalised float), precision="fp32") -> torch.Tensor (B, 768) float32
  load_set(path) -> (ids, feats, sha256, meta)
  read_list(list_path, ids_col=None, path_col=None, filters=None) -> (ids, paths, expected_sha or None,
                                                                      path column used or None)
  image_sizes(paths) -> list of (w, h) from the file headers
  extract(paths, *, device, batch_size, num_workers, precision, cache_dir, shas=None, log=print) -> (feats, shas, stats)
  build_set(name, list_path=None, *, ids_col, path_col, filters, out_path, device, batch_size, num_workers,
            precision, cache_dir, log=print) -> dict meta
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # the PhD scripts' fix for the anaconda libiomp5 clash

import argparse
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "work", "out", "cmp728")
FEAT_DIR = os.path.join(OUT, "features")
HUB_DIR = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
CHECKPOINT = os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
INPUT_W, INPUT_H = 392, 518
CROP_WH = (576, 768)  # contract crop size (w, h) of every sim_* and real_* image
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FEAT_DIM = 768
PREPROC_VERSION = "p2"  # PIL bicubic 392x518 uint8; /255 and ImageNet mean/std on the device; bump on change
FLUSH_EVERY = 2048
PATH_COLS = ("img_path", "img", "img path", "path", "image", "image_path", "crop_path")
SIM_ARMS = ("plain", "appearance", "clutter")
REAL_VARIANTS = ("noise", "zero")


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_npz(path: str, **arrays) -> None:
    """An uncompressed .npz (what np.savez writes, readable by np.load) to <path>.tmp, then os.replace.

    Each array is a '<name>.npy' member written with np.lib.format.write_array (no pickle). Unlike np.savez, the
    members carry a fixed date (1980-01-01 00:00:00), so equal arrays give byte-identical files."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            with zf.open(info, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(arr), allow_pickle=False)
    os.replace(tmp, path)


def _atomic_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def _rel(path: str) -> str:
    """Project-relative path with forward slashes when inside the project, else the absolute path."""
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:
        return p.replace("\\", "/")
    return p.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


# ------------------------------------------------------------------------------------------------ model
def set_fp32_exact() -> None:
    """Switch TF32 off so fp32 matmuls and convolutions are true fp32 on Ampere+ GPUs (the fp32 decision)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def load_model(device: str = "cpu") -> torch.nn.Module:
    """DINOv2 ViT-S/14 from the local hub repo and the local checkpoint; strict weight load; eval mode."""
    if not os.path.isdir(HUB_DIR) or not os.path.isfile(CHECKPOINT):
        raise FileNotFoundError(f"offline DINOv2 not found: {HUB_DIR} / {CHECKPOINT} (no download is allowed)")
    set_fp32_exact()
    model = torch.hub.load(HUB_DIR, "dinov2_vits14", source="local", pretrained=False)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def preprocess(data: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    """JPEG (or any PIL-readable) bytes -> (3, 518, 392) uint8 RGB array resized with PIL BICUBIC, plus the
    original (w, h). Normalisation happens on the inference device (normalize), so the workers ship uint8 (4x less
    inter-process traffic than float32)."""
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert("RGB")
    size = rgb.size
    rgb = rgb.resize((INPUT_W, INPUT_H), Image.BICUBIC)
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1)), size


def normalize(batch: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) uint8 -> float32 (x / 255 - mean) / std with the ImageNet mean and std, on batch's device."""
    mean = torch.tensor(MEAN, device=batch.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=batch.device).view(1, 3, 1, 1)
    return (batch.float() / 255.0 - mean) / std


@torch.inference_mode()
def embed(model: torch.nn.Module, batch: torch.Tensor, precision: str = "fp32") -> torch.Tensor:
    """(B, 3, 518, 392) uint8 (normalised here) or already normalised float -> (B, 768) float32: CLS token and
    mean patch token of forward_features."""
    if batch.dtype == torch.uint8:
        batch = normalize(batch)
    if precision == "bf16":
        with torch.autocast(device_type=batch.device.type, dtype=torch.bfloat16):
            out = model.forward_features(batch)
    elif precision == "fp32":
        out = model.forward_features(batch)
    else:
        raise ValueError(f"precision must be fp32 or bf16, not {precision!r}")
    cls = out["x_norm_clstoken"].float()
    patch = out["x_norm_patchtokens"].float().mean(dim=1)
    return torch.cat([cls, patch], dim=1)


class ImageDataset(torch.utils.data.Dataset):
    """Decodes and resizes one image per item; returns (uint8 tensor, sha256 of the bytes read). Image sizes are
    checked by build_set from the headers of all listed files (cache hits included), not here."""

    def __init__(self, paths: list[str]):
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with open(self.paths[i], "rb") as f:
            data = f.read()
        arr, _ = preprocess(data)
        return torch.from_numpy(arr), sha256_bytes(data)


# ------------------------------------------------------------------------------------------------ cache
def cache_tag(precision: str, device: str = "cuda") -> str:
    """Cache folder name: weights, preprocessing, precision and device type (CPU and CUDA fp32 features differ by
    ~4e-6 relative L2, so they are never mixed)."""
    return f"dinov2s14_{checkpoint_sha256()[:12]}_{PREPROC_VERSION}_{precision}_{torch.device(device).type}"


_CKPT_SHA = None


def checkpoint_sha256() -> str:
    global _CKPT_SHA
    if _CKPT_SHA is None:
        _CKPT_SHA = sha256_file(CHECKPOINT)
    return _CKPT_SHA


def load_cache(cache_dir: str) -> dict[str, np.ndarray]:
    """{sha256: (768,) float32} from every part file, in name order (the first entry of a sha wins)."""
    cache: dict[str, np.ndarray] = {}
    if not os.path.isdir(cache_dir):
        return cache
    for name in sorted(os.listdir(cache_dir)):
        if not (name.startswith("part_") and name.endswith(".npz")):
            continue
        with np.load(os.path.join(cache_dir, name)) as z:
            for s, v in zip(z["sha256"], z["feats"]):
                cache.setdefault(str(s), v.astype(np.float32))
    return cache


def _next_part(cache_dir: str) -> int:
    nums = [int(n[5:10]) for n in os.listdir(cache_dir) if n.startswith("part_") and n.endswith(".npz")
            and n[5:10].isdigit()] if os.path.isdir(cache_dir) else []
    return max(nums, default=-1) + 1


def _write_part(cache_dir: str, shas: list[str], feats: list[np.ndarray]) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"part_{_next_part(cache_dir):05d}.npz")
    _atomic_npz(path, sha256=np.array(shas, dtype="<U64"), feats=np.stack(feats).astype(np.float32))


# ------------------------------------------------------------------------------------------------ lists
def _resolve(p: str, list_dir: str) -> str:
    if os.path.isabs(p):
        return p
    for base in (ROOT, list_dir):
        q = os.path.normpath(os.path.join(base, p))
        if os.path.exists(q):
            return q
    return os.path.normpath(os.path.join(ROOT, p))  # reported as missing by the caller


def read_list(list_path: str, ids_col: str | None = None, path_col: str | None = None,
              filters: dict | None = None) -> tuple[list[str], list[str], list[str] | None, str | None]:
    """(ids, absolute paths, manifest sha256 or None, path column used or None) in file order. See the module
    docstring for the rules. The path column is the resolved one (given or auto-detected); None for a text list."""
    list_dir = os.path.dirname(os.path.abspath(list_path))
    if list_path.lower().endswith(".csv"):
        with open(list_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        cols = list(rows[0].keys()) if rows else []
        for k in (filters or {}):
            if rows and k not in cols:
                raise ValueError(f"{list_path}: filter column {k!r} not in {cols}")
        rows = [r for r in rows if all(r[k] == v for k, v in (filters or {}).items())]
        if not rows:
            raise ValueError(f"{list_path}: no rows (after filters {filters})")
        if ids_col is None or ids_col not in cols:
            raise ValueError(f"{list_path}: ids column {ids_col!r} not in {cols}")
        if path_col is None:
            path_col = next((c for c in PATH_COLS if c in cols), None)
        if path_col not in cols:
            raise ValueError(f"{list_path}: no image path column (tried {path_col or PATH_COLS}) in {cols}")
        ids = [r[ids_col] for r in rows]
        paths = [_resolve(r[path_col], list_dir) for r in rows]
        expected = [r["sha256"].lower() for r in rows] if "sha256" in cols else None
    else:
        with open(list_path, encoding="utf-8-sig") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        paths = [_resolve(p, list_dir) for p in lines]
        ids = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        expected = None
        path_col = None
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:5]
        raise ValueError(f"{list_path}: duplicate ids, e.g. {dup}")
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{list_path}: {len(missing)} image files missing, e.g. {missing[:3]}")
    return ids, paths, expected, path_col


def _header_size(path: str) -> tuple[int, int]:
    with Image.open(path) as im:  # reads the header only; no pixel decode
        return im.size


def image_sizes(paths: list[str]) -> list[tuple[int, int]]:
    """(w, h) of every image from its header, in order (8 threads)."""
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(_header_size, paths))


def default_list(name: str) -> tuple[str, str, str | None, dict]:
    """(list path, ids column, path column, filters) for the contract's set names."""
    if name.startswith("sim_") and name[4:] in SIM_ARMS:
        return os.path.join(OUT, "sim", name[4:], "manifest.csv"), "sample_id", None, {}
    if name.startswith("real_") and name[5:] in REAL_VARIANTS:
        return os.path.join(OUT, "real", "crops_manifest.csv"), "crop_id", "crop_path", {"variant": name[5:]}
    raise ValueError(f"set {name!r} has no default list; give --list")


# ------------------------------------------------------------------------------------------------ extraction
def extract(paths: list[str], *, device: str = "cpu", batch_size: int = 64, num_workers: int = 8,
            precision: str = "fp32", cache_dir: str | None = None, shas: list[str] | None = None,
            log=print, model: torch.nn.Module | None = None) -> tuple[np.ndarray, list[str], dict]:
    """Features (N, 768) float32 of the images in order, their sha256 and run statistics.

    cache_dir None means no cache (every image computed; used by the tests). The model is loaded only when an
    image is missing from the cache, unless one is passed in."""
    t0 = time.time()
    if shas is None:
        with ThreadPoolExecutor(max_workers=8) as ex:
            shas = list(ex.map(sha256_file, paths))
    t_hash = time.time() - t0
    cache = load_cache(cache_dir) if cache_dir else {}
    todo, seen = [], set()
    for p, s in zip(paths, shas):
        if s not in cache and s not in seen:
            todo.append((p, s))
            seen.add(s)
    stats = {"n": len(paths), "n_unique": len(set(shas)), "n_cache_hits": len(set(shas)) - len(todo),
             "n_computed": len(todo), "hash_s": round(t_hash, 3)}
    log(f"[features] {len(paths)} images, {stats['n_unique']} unique, {len(todo)} to compute on {device} "
        f"({precision})")
    t1 = time.time()
    if todo:
        if model is None:
            model = load_model(device)
        loader = torch.utils.data.DataLoader(
            ImageDataset([p for p, _ in todo]), batch_size=batch_size, shuffle=False, num_workers=num_workers,
            pin_memory=(device.startswith("cuda")), persistent_workers=False)
        pend_s, pend_f, done = [], [], 0
        k, t_first = 0, None
        for x, got_sha in loader:
            if t_first is None:
                t_first = time.time()
            want = [s for _, s in todo[k:k + len(got_sha)]]
            if list(got_sha) != want:
                bad = [todo[k + j][0] for j in range(len(want)) if got_sha[j] != want[j]]
                raise RuntimeError(f"image bytes changed during the run: {bad[:3]}")
            f = embed(model, x.to(device, non_blocking=True), precision).cpu().numpy().astype(np.float32)
            if not np.isfinite(f).all():
                raise RuntimeError(f"non-finite features in batch starting at {todo[k][0]}")
            for s, v in zip(want, f):
                cache[s] = v
                pend_s.append(s)
                pend_f.append(v)
            k += len(want)
            done += len(want)
            if cache_dir and len(pend_s) >= FLUSH_EVERY:
                _write_part(cache_dir, pend_s, pend_f)
                pend_s, pend_f = [], []
                log(f"[features] {done}/{len(todo)} computed, {done / (time.time() - t1):.1f} img/s")
        if cache_dir and pend_s:
            _write_part(cache_dir, pend_s, pend_f)
    t_inf = time.time() - t1
    stats["infer_s"] = round(t_inf, 3)
    if todo:
        stats["first_batch_s"] = round(t_first - t1, 3)  # model load + worker start-up + first batch
        steady = time.time() - t_first
        n_after = len(todo) - min(batch_size, len(todo))
        stats["steady_img_per_s"] = round(n_after / steady, 2) if n_after and steady > 0 else None
    stats["img_per_s"] = round(len(todo) / t_inf, 2) if todo and t_inf > 0 else None
    feats = np.stack([cache[s] for s in shas]).astype(np.float32) if paths else np.zeros((0, FEAT_DIM), np.float32)
    return feats, list(shas), stats


def code_hashes() -> dict:
    out = {"script": sha256_file(os.path.abspath(__file__)), "checkpoint": checkpoint_sha256()}
    for rel in ("hubconf.py", "dinov2/models/vision_transformer.py", "dinov2/layers/attention.py"):
        p = os.path.join(HUB_DIR, rel)
        out["hub:" + rel] = sha256_file(p) if os.path.isfile(p) else None
    return out


def build_set(name: str, list_path: str | None = None, *, ids_col: str | None = None, path_col: str | None = None,
              filters: dict | None = None, out_path: str | None = None, device: str | None = None,
              batch_size: int = 64, num_workers: int = 8, precision: str = "fp32", cache_dir: str | None = None,
              log=print) -> dict:
    """Extract one feature set and write <out_path> (.npz) and its .json sidecar atomically. Returns the meta."""
    contract_sets = {f"sim_{a}" for a in SIM_ARMS} | {f"real_{v}" for v in REAL_VARIANTS}
    if name in contract_sets:
        d_list, d_ids, d_path, d_filters = default_list(name)
    elif list_path is None:
        raise ValueError(f"set {name!r} has no default list; give --list")
    else:
        d_list, d_ids, d_path, d_filters = None, None, None, {}
    list_path = list_path or d_list
    ids_col = ids_col or d_ids
    path_col = path_col or d_path
    filters = d_filters if filters is None else filters
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_path = out_path or os.path.join(FEAT_DIR, f"{name}.npz")
    cache_dir = cache_dir or os.path.join(FEAT_DIR, "cache", cache_tag(precision, device))
    ids, paths, expected, path_col = read_list(list_path, ids_col, path_col, filters)
    t0 = time.time()
    # size rule (module docstring): every row, cache hits included, from the file headers
    sizes = image_sizes(paths)
    off = [(i, s) for i, s in zip(ids, sizes) if s != CROP_WH]
    if off and name in contract_sets:
        raise ValueError(f"{name}: {len(off)} of {len(ids)} images are not {CROP_WH[0]}x{CROP_WH[1]} "
                         f"(contract crop size), e.g. {off[:3]}")
    with ThreadPoolExecutor(max_workers=8) as ex:
        shas = list(ex.map(sha256_file, paths))
    if expected is not None:
        bad = [i for i, a, b in zip(ids, shas, expected) if a != b]
        if bad:
            raise ValueError(f"{list_path}: {len(bad)} files do not match the manifest sha256, e.g. {bad[:3]}")
    feats, shas, stats = extract(paths, device=device, batch_size=batch_size, num_workers=num_workers,
                                 precision=precision, cache_dir=cache_dir, shas=shas, log=log)
    stats["hash_s"] = round(time.time() - t0 - stats["infer_s"], 3)
    meta = {"set": name, "n": len(ids), "dim": FEAT_DIM, "list": _rel(list_path), "list_sha256": sha256_file(list_path),
            "ids_col": ids_col, "path_col": path_col, "filters": filters, "sha256": code_hashes(),
            "model": "dinov2_vits14 (local hub, strict load)", "hub_dir": HUB_DIR, "checkpoint_path": CHECKPOINT,
            "preprocess": {"version": PREPROC_VERSION, "resize_wh": [INPUT_W, INPUT_H], "filter": "PIL BICUBIC",
                           "mean": MEAN.tolist(), "std": STD.tolist()},
            "feature": "concat(x_norm_clstoken, mean(x_norm_patchtokens))", "precision": precision,
            "tf32": False, "device": device, "cache_dir": _rel(cache_dir),
            "crop_wh": list(CROP_WH), "off_size": len(off), "size_rule": "must be crop_wh" if name in
            contract_sets else "any size, resized",
            "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}}
    _atomic_npz(out_path, ids=np.array(ids, dtype=str), feats=feats, sha256=np.array(shas, dtype="<U64"),
                meta=np.array(json.dumps(meta, sort_keys=True)))
    side = dict(meta, stats=stats, out=_rel(out_path), out_sha256=sha256_file(out_path),
                written=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    _atomic_json(os.path.splitext(out_path)[0] + ".json", side)
    log(f"[features] wrote {_rel(out_path)} ({len(ids)} x {FEAT_DIM}); {stats}")
    return side


def load_set(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(ids, feats, sha256, meta) of a written feature set; no pickle needed."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        return z["ids"].astype(str), z["feats"].astype(np.float32), z["sha256"].astype(str), meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="sim_<arm>, real_<variant> or any name with --list")
    ap.add_argument("--list", default=None, help="manifest CSV or a text file of image paths")
    ap.add_argument("--ids-col", default=None)
    ap.add_argument("--path-col", default=None)
    ap.add_argument("--filter", action="append", default=None, help="COL=VAL (repeatable); replaces the default")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args(argv)
    filters = None
    if a.filter is not None:
        filters = {}
        for item in a.filter:
            k, sep, v = item.partition("=")
            if not sep:
                ap.error(f"--filter needs COL=VAL, got {item!r}")
            filters[k] = v
    build_set(a.set, a.list, ids_col=a.ids_col, path_col=a.path_col, filters=filters, out_path=a.out,
              device=a.device, batch_size=a.batch_size, num_workers=a.num_workers, precision=a.precision,
              cache_dir=a.cache_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
