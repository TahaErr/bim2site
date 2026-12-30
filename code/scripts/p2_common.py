"""Shared helpers for the LoRA runs and the frozen-encoder heads: paths, label loading, oversampling, prompt,
answer-token readout, seeding.

The module was written for an earlier step of the doctoral work. The second-site training uses its prompt, its LoRA and
training settings, its head settings, its oversampling and its readout. The label files and crops that it names are not
included.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
POOL_CROPS = REPO / "work/out/p0_pool/crops/pool"
LABELS_DIR = REPO / "work/out/p1_teacher/labels"
OUT_DIR = REPO / "work/out/p2_student"

ARMS = ("A", "B")                               # two label sets of the earlier step
CLASSES = ("dokulmus", "kalipta")               # TRAIN_MAP targets in scripts/p1_common.py
POS_CLASS = "kalipta"                           # p_formwork is the probability of this class

QWEN_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
MIN_PIXELS = 64 * 28 * 28
MAX_PIXELS = 448 * 448

PROMPT = ("This photo crop is centred on one reinforced-concrete column on a building site. Is the column already "
          "cast (bare concrete surface visible, no formwork) or still in formwork? Answer with one word: cast or "
          "formwork.")
ANSWERS = {"dokulmus": "cast", "kalipta": "formwork"}
THRESHOLD = 0.5                                 # fixed, never tuned

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
TRAIN = dict(lr=1e-4, weight_decay=0.0, epochs=3, batch=8, min_ratio=1 / 3)

DINO_HUB = Path(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main"))
DINO_CKPT = Path(os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth"))
DINO_WH = (392, 518)                            # resize target, width x height (both multiples of 14)
HEAD = dict(C=1.0, class_weight="balanced", max_iter=5000)

ITEM_RE = re.compile(r"^(?P<floor>\d[a-z])_(?P<col>.+)_t(?P<t>\d+\.\d+)$")


def offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def qwen_snapshot() -> Path:
    """Local snapshot of the pinned revision; never downloads."""
    roots = [os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and os.path.join(os.environ["HF_HOME"], "hub"),
             os.path.expanduser("~/.cache/huggingface/hub")]
    for r in roots:
        if r:
            p = Path(r) / "models--Qwen--Qwen2.5-VL-3B-Instruct" / "snapshots" / QWEN_REV
            if (p / "config.json").exists():
                return p
    raise FileNotFoundError(f"no local snapshot of {QWEN_ID}@{QWEN_REV} (downloads are not allowed)")


# ---------------------------------------------------------------- items and labels
def parse_item(name: str) -> tuple[str, str, float]:
    m = ITEM_RE.match(name)
    if not m:
        raise ValueError(f"not a pool item name: {name!r}")
    return m["floor"], m["col"], float(m["t"])


def item_column(name: str) -> str:
    """'1d_C78_t0001.16' -> '1d_C78' (floor + column; the same column on another floor is another key)."""
    floor, col, _ = parse_item(name)
    return f"{floor}_{col}"


def pool_items() -> list[str]:
    return sorted(p.stem for p in POOL_CROPS.glob("*.jpg"))


def crop_path(item: str) -> Path:
    return POOL_CROPS / f"{item}.jpg"


def load_arm_labels(arm: str, path: str | os.PathLike | None = None) -> dict[str, str]:
    """item -> 'dokulmus' | 'kalipta'.  Drops abstained items and items whose train_class is null/other."""
    if path is None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        path = LABELS_DIR / f"{arm}.json"
    d = json.load(open(path, encoding="utf-8"))
    items = d["items"] if "items" in d else d
    out = {}
    for name, v in items.items():
        if v.get("status") != "labelled":
            continue
        c = v.get("train_class")
        if c in CLASSES:
            out[name] = c
    return out


def read_list(path: str | os.PathLike) -> list[str]:
    lines = [ln.strip() for ln in open(path, encoding="utf-8")]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def labelled_subset(items: list[str], labels: dict[str, str]) -> tuple[list[str], list[str]]:
    keep = [i for i in items if i in labels]
    return keep, [i for i in items if i not in labels]


def shuffle_labels(items: list[str], labels: dict[str, str], seed: int) -> dict[str, str]:
    """Permute the labels among the given items (same class counts, broken image-label link)."""
    rng = np.random.default_rng([seed, 7])
    vals = [labels[i] for i in items]
    perm = rng.permutation(len(vals))
    return {i: vals[j] for i, j in zip(items, perm)}


# ---------------------------------------------------------------- oversampling
def oversample(items: list[str], labels: dict[str, str], rng: np.random.Generator,
               min_ratio: float = TRAIN["min_ratio"]) -> list[str]:
    """One epoch's item list, shuffled: every item once, plus extra copies of kalipta items so that
    n(kalipta) / n(dokulmus) >= min_ratio.  Copies are spread evenly (whole repeats, then a random subset
    without replacement for the remainder)."""
    pos = [i for i in items if labels[i] == POS_CLASS]
    neg = [i for i in items if labels[i] != POS_CLASS]
    need = math.ceil(min_ratio * len(neg) - 1e-9)
    epoch = list(items)
    if pos and len(pos) < need:
        extra = need - len(pos)
        reps, rem = divmod(extra, len(pos))
        epoch += pos * reps
        if rem:
            epoch += [pos[j] for j in rng.choice(len(pos), size=rem, replace=False)]
    order = rng.permutation(len(epoch))
    return [epoch[j] for j in order]


# ---------------------------------------------------------------- readout
def answer_token_ids(tokenizer) -> tuple[int, int]:
    """First token of 'cast' and of 'formwork' as they follow the assistant start (no leading space)."""
    c = tokenizer(ANSWERS["dokulmus"], add_special_tokens=False).input_ids[0]
    f = tokenizer(ANSWERS["kalipta"], add_special_tokens=False).input_ids[0]
    if c == f:
        raise RuntimeError("answer first tokens coincide")
    return int(c), int(f)


def p_formwork_from_logits(logits, cast_id: int, form_id: int):
    """softmax over the two answer-token log-probabilities.  logits: (..., vocab) torch tensor -> (...) float32."""
    import torch
    lp = torch.log_softmax(logits.float(), dim=-1)
    two = torch.stack([lp[..., cast_id], lp[..., form_id]], dim=-1)
    return torch.softmax(two, dim=-1)[..., 1]


# ---------------------------------------------------------------- misc
def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha1_file(path: str | os.PathLike) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_gpu_from_ollama() -> list[str]:
    """'ollama ps' then 'ollama stop <model>' for every loaded model.  Returns the models stopped."""
    try:
        r = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    stopped = []
    for ln in r.stdout.splitlines()[1:]:
        if ln.strip():
            name = ln.split()[0]
            subprocess.run(["ollama", "stop", name], capture_output=True, text=True, timeout=60)
            stopped.append(name)
    return stopped


def balanced_accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    recs = [float(np.mean(y_pred[y_true == c] == c)) for c in np.unique(y_true)]
    return float(np.mean(recs))


def validate_items_file(path: str) -> list[str]:
    if not Path(path).is_file():
        raise ValueError(f"--items file not found: {path}")
    items = read_list(path)
    if not items:
        raise ValueError("--items file is empty")
    bad = [i for i in items if not ITEM_RE.match(i)]
    if bad:
        raise ValueError(f"not pool item names: {bad[:5]}")
    missing = [i for i in items if not crop_path(i).exists()]
    if missing:
        raise ValueError(f"no pool crop for: {missing[:5]}")
    if len(set(items)) != len(items):
        raise ValueError("--items lists an item twice")
    return items


def validate_images_file(path: str) -> list[str]:
    if not Path(path).is_file():
        raise ValueError(f"--images file not found: {path}")
    paths = read_list(path)
    if not paths:
        raise ValueError("--images file is empty")
    rel = [p for p in paths if not os.path.isabs(p)]
    if rel:
        raise ValueError(f"--images paths must be absolute: {rel[:3]}")
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise ValueError(f"--images files not found: {missing[:3]}")
    return paths
