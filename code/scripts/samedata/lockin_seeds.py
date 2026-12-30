"""Extra seeds of the three-class arms: lock-in protocol v1, section 2.

Protocol: docs/superpowers/specs/2026-12-20-lockin-protocol.md.

DINO and JEPA heads: seeds 1 and 2 are a new balanced draw (3 x 1,603 crops, seeded with s) plus the head fit, all ten
arms, window variant, predictions on the 600 test crops. VLM (Qwen2.5-VL-3B LoRA): seed 1 (then 2) of the Isaac Sim
varied-light arm, window variant, the same recipe. Seed 0 is the existing set of arm5.py and arm3_vlm.py, never remade.

  select --seed s                                     -> pool1213/balanced3_seed<s>.json
  heads --arm A|all --family dino|jepa|both --seed s  -> arms/<A>/heads/<F>_seed<s>_bal3/ (head.joblib, train_log.json)
  predict --test DIR[,DIR] --family dino|jepa --seed s  -> DIR/pred3_<F>_seed<s>.json (all ten arms)
  vlm --arm A --seed s                -> arms/<A>/crops3_seed<s>/ (crop files, rows.json), models/seed<s>_bal3/
  vlm-predict --test DIR[,DIR] --seed s               -> DIR/pred3_vlm_seed<s>.json (the arms with models/seed<s>_bal3)
  summary --tests bim_s1,bim_s2,bim_s3 [--out seeds_s123] [--dry]  -> work/out/samedata/lockin/<out>.json

DIR is a test folder, as a path or as a name under work/out/samedata/realtest. heads, predict, vlm and vlm-predict run
on the GPU (the main session runs them, one at a time, after its GPU check); select and summary run on the CPU.

Rulings where the protocol is silent (20 Dec 2026, before any result of seeds 1 and 2):
- Seeds. select, heads, predict, vlm and vlm-predict take s >= 1 only. Seed 0 is the existing draw, heads, VLM model
  and pred3_<F>.json files; nothing of it is made again, so the summary reads seed 0 from those files.
- The draw. select runs arm5.cmd_select itself, with arm5.SEED = s and arm5.BAL = the new file for the call only
  (restored after), so the rule is arm5's own code (the same pool, dropped frames, per-class sort and
  random.Random(s).sample per class) and nothing in arm5 is edited. The test shows that seed 0 gives the bytes of
  pool1213/balanced3_seed0.json. frame_ref.confirm_base_dataset runs before the manifest is read (night rules).
- Crops. heads cuts every crop in memory with arm5.cmd_crops' rule (the window clipped to the frame, cv2 JPEG quality
  95) and hands the JPEG bytes (io.BytesIO) to arm5.embed, whose PIL reader decodes them as it decodes a crop file;
  so the pixels are those of a crop file of the same bytes. The order is arm5's: the draw's rows sorted by frame key
  (stable), the order of crops3/rows.json that cmd_heads fits on. A thread cuts the crops in that order, --prefetch
  (256) ahead of the embedder, with one frame held (memory stays small, the CPU cut overlaps the GPU; --prefetch 0
  cuts in the reader instead); with --family both the bytes are kept for the second family (about 0.9 GB). The train
  log records a sha1 over the crop bytes in order. The tests show byte equality with the seed-0 crop files (6 crops
  in pytest; all 4,809 of three arms in the CPU check of the report).
- Head fit. As arm5.cmd_heads: p2_common.seed_all(s), p2_head.fit_head(X, y, s) (StandardScaler and lbfgs
  LogisticRegression, deterministic, so the seed acts through the draw). Window variant only (protocol).
- predict needs all ten heads of the seed and embeds the test crops once per test folder.
- VLM. The crops are written as files (p2_lora opens paths) to arms/<A>/crops3_seed<s>/ with the same cut. A complete
  crops3_seed<s>/rows.json that lists the draw in the same order is used again (a stopped training does not force a
  new cut; nothing is overwritten); a folder with files but no rows.json stops the run. Training is arm3_vlm.cmd_train
  with the seed s: arm3_vlm.patch(), p2_lora.train_lora(items, labels, s) (LoRA init and epoch order follow s), the
  same rows order, prompt, answers and adapter check; the model folder is models/seed<s>_bal3.
- vlm-predict scores every arm that holds models/seed<s>_bal3 (the protocol trains only the varied-light arm) with
  arm3_vlm.cmd_predict's readout (softmax over the three answers' first-token log-probabilities, batch 8).
- Summary. The frozen scorer's own score() is called with its FAMILIES set to the seed files' stems (dino, dino_seed1,
  ...) and VARIANTS to ("window",) for the call only (restored after); the scorer file is not edited. A seed enters a
  family only when its file is in every given test folder, and an arm of a seed only when it is scored on every given
  test. Per arm and family: each seed's metrics as the scorer gives them, and the mean and the sample SD (ddof 1) over
  the seeds present of accuracy, balanced accuracy, macro F1, each class recall and each storey's three numbers; SD is
  null with one seed. Per family: for each seed the mean over the arms present in all of the family's seeds, then the
  mean and SD over seeds of those means, and (an addition, for rank stability) the Spearman correlation between every
  two seeds of the arms' balanced accuracies.
- The held-out simulator crops (robot/simval) were held out from the seed-0 draw only; a seed 1 or 2 draw may hold
  some of them. No protocol analysis pairs seed 1 or 2 heads with those crops.

Nothing is overwritten. Claude does not open any crop or image.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import queue
import re
import sys
import threading
import time
from collections.abc import Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.dirname(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import arm5 as F  # noqa: E402
import arm_train as A  # noqa: E402
import realtest_score3 as R  # noqa: E402

ISAAC = os.path.join(REPO, "scripts", "isaac")
LOCKIN = os.path.join(A.SAMEDATA, "lockin")
PROTOCOL = "docs/superpowers/specs/2026-12-20-lockin-protocol.md, section 2"
FAMILIES = ("dino", "jepa")
METRICS = ("accuracy", "balanced_accuracy", "macro_f1")
PREFETCH = 256                                     # crops cut ahead of the embedder (about 45 MB)


@contextlib.contextmanager
def patched(module, **values):
    """Set module attributes for the duration of the block, then put the old values back."""
    old = {k: getattr(module, k) for k in values}
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield module
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def check_seed(seed: int) -> None:
    if not isinstance(seed, int) or seed < 1:
        raise SystemExit(f"seed {seed!r}: extra seeds are whole numbers >= 1 (seed 0 is the existing set)")


def write_new(path: str, obj, indent=1) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as fh:
        fh.write((json.dumps(obj, indent=indent) + "\n").encode("utf-8"))


def sha1_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def find_test(test: str) -> str:
    if os.path.isdir(test):
        return test
    if os.path.isdir(os.path.join(R.TEST, test)):
        return os.path.join(R.TEST, test)
    raise SystemExit(f"no test folder {test}")


# ------------------------------------------------------------------------------------------------- the draw
def draw_path(seed: int) -> str:
    return os.path.join(A.SAMEDATA, F.PLAN, f"balanced3_seed{seed}.json")


def select_to(seed: int, out: str) -> None:
    """arm5.cmd_select with the seed and output file given (any seed, any new path; the tests use seed 0)."""
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    if ISAAC not in sys.path:
        sys.path.append(ISAAC)
    import frame_ref
    frame_ref.confirm_base_dataset(os.path.dirname(os.path.dirname(A.MANIFEST)))
    with patched(F, SEED=seed, BAL=out):
        F.cmd_select()


def cmd_select(seed: int) -> None:
    check_seed(seed)
    select_to(seed, draw_path(seed))


def draw_rows(seed: int) -> tuple[list, str]:
    """(the draw's rows sorted by frame key as arm5.cmd_crops orders them, the draw file)."""
    path = draw_path(seed)
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is missing: run select --seed {seed} first")
    d = json.load(open(path, encoding="utf-8"))
    n = len(F.CLASSES) * F.PER_CLASS
    if d.get("seed") != seed or d.get("plan") != F.PLAN or d.get("per_class") != F.PER_CLASS or len(d["rows"]) != n:
        raise SystemExit(f"{path} is not the seed-{seed} draw of {n} crops of {F.PLAN}")
    return sorted(d["rows"], key=lambda r: r["key"]), path


# ------------------------------------------------------------------------------------------------- crops
def crop_jpeg(img, window) -> bytes:
    """arm5.cmd_crops' cut: the window clipped to the frame, encoded as JPEG quality arm5.JPEG_QUALITY."""
    import cv2
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, window[0]), max(0, window[1]), min(w, window[2]), min(h, window[3])
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise SystemExit(f"window {window} holds no pixel of a {w} x {h} frame")
    ok, buf = cv2.imencode(".jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, F.JPEG_QUALITY])
    if not ok:
        raise SystemExit(f"JPEG encoding failed for window {window}")
    return buf.tobytes()


class DrawCrops(Sequence):
    """One arm's crops of a draw as in-memory JPEG files: item i is an io.BytesIO of row i's crop, cut on demand with
    one frame held (rows sorted by frame key read each frame once). keep=True keeps the bytes for a second pass.
    prefetch=N > 0 starts a thread that cuts the rows in order up to N ahead of the reader (cv2 frees the GIL, so the
    cut overlaps the GPU embedding); a read out of that order is cut on the spot. The bytes are the same either way."""

    def __init__(self, arm: str, rows: list, keep: bool = False, prefetch: int = 0):
        self.arm, self.rows, self.keep = arm, rows, keep
        self.browser = (A.browser_frames(F.PLAN + ("_nosite" if arm.endswith("_nosite") else ""))
                        if arm.startswith("browser") else None)
        self._frame, self._kept = [None, None], {}
        self.digests = [None] * len(rows)
        self.seconds, self.frames_read = 0.0, 0
        self._lock = threading.Lock()
        self._queue, self._next = None, 0
        if prefetch > 0:
            self._queue = queue.Queue(maxsize=prefetch)
            threading.Thread(target=self._produce, daemon=True).start()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [io.BytesIO(self.jpeg(j)) for j in range(*i.indices(len(self)))]
        return io.BytesIO(self.jpeg(i))

    def _cut(self, i: int, frame: list) -> bytes:
        """Row i's crop; frame = [key, image] is the caller's one-frame cache."""
        import cv2
        t0 = time.time()
        r = self.rows[i]
        if r["key"] != frame[0]:
            frame[1] = cv2.imread(A.image_of(F.PLAN, self.arm, r["key"], self.browser), cv2.IMREAD_COLOR)
            frame[0] = r["key"]
            with self._lock:
                self.frames_read += 1
            if frame[1] is None:
                raise SystemExit(f"{self.arm}: no image for {r['key']}")
        data = crop_jpeg(frame[1], r["window"])
        with self._lock:
            self.seconds += time.time() - t0
        return data

    def _produce(self) -> None:
        frame = [None, None]
        try:
            for i in range(len(self.rows)):
                self._queue.put((i, self._cut(i, frame)))
        except BaseException as e:                  # handed to the reader, which raises it
            self._queue.put((-1, e))

    def jpeg(self, i: int) -> bytes:
        i = range(len(self))[i]
        data = None
        if self._queue is not None and i == self._next:   # the reader is where the thread is: take its crop
            j, data = self._queue.get()
            if j < 0:
                self._queue = None
                raise data
            if j != i:
                raise RuntimeError(f"prefetch gave row {j} for row {i}")
            self._next += 1
        if i in self._kept:
            return self._kept[i]
        if data is None:
            data = self._cut(i, self._frame)
        self.digests[i] = hashlib.sha1(data).hexdigest()
        if self.keep:
            self._kept[i] = data
        return data

    def sha1(self):
        """sha1 over the crops' own sha1s in row order (None until every crop has been cut)."""
        if any(d is None for d in self.digests):
            return None
        return hashlib.sha1("".join(self.digests).encode("ascii")).hexdigest()


# ------------------------------------------------------------------------------------------------- heads
def head_dir(arm: str, family: str, seed: int) -> str:
    return os.path.join(A.arm_dir(F.PLAN, arm), "heads", f"{family}_seed{seed}_bal3")


def fit_heads(arm: str, families, seed: int, prefetch: int = PREFETCH) -> None:
    """The heads of one arm for the given families on the seed's draw (arm5.cmd_heads with in-memory crops)."""
    import joblib
    import p2_common as C
    import p2_head as H
    outs = {fam: head_dir(arm, fam, seed) for fam in families}
    for out in outs.values():
        if os.path.exists(out):
            raise SystemExit(f"{out} exists")
    rows, draw = draw_rows(seed)
    y = np.array([F.CLASSES.index(r["label"]) for r in rows])
    crops = DrawCrops(arm, rows, keep=len(outs) > 1, prefetch=prefetch)
    for fam, out in outs.items():
        c0, t0 = crops.seconds, time.time()
        C.seed_all(seed)
        X = F.embed(fam, crops)
        t1 = time.time()
        if len(X) != len(rows):
            raise SystemExit(f"{arm} {fam}: {len(X)} feature rows for {len(rows)} crops")
        clf = H.fit_head(X, y, seed)
        os.makedirs(out)
        joblib.dump(clf, os.path.join(out, "head.joblib"))
        cut = crops.seconds - c0
        log = {"plan": F.PLAN, "arm": arm, "family": fam, "seed": seed, "variant": "window", "classes": F.CLASSES,
               "n_rows": len(rows), "per_class": np.bincount(y, minlength=len(F.CLASSES)).tolist(),
               "train_accuracy": float((clf.predict(X) == y).mean()),
               "draw": os.path.relpath(draw, REPO).replace("\\", "/"), "draw_sha1": sha1_file(draw),
               "crops": f"in memory, arm5.cmd_crops' cut (window clipped to the frame, JPEG {F.JPEG_QUALITY})",
               "crops_sha1": crops.sha1(), "frames_read": crops.frames_read, "protocol": PROTOCOL,
               "seconds": {"crops": round(cut, 1), "features": round(t1 - t0, 1), "fit": round(time.time() - t1, 1)},
               "seconds_note": "crops: the cut in the prefetch thread, inside the features wall time"}
        write_new(os.path.join(out, "train_log.json"), log)
        print(f"{arm} {fam} seed{seed} bal3 window: {len(rows)} crops, train accuracy {log['train_accuracy']:.4f}, "
              f"{log['seconds']}", flush=True)


def cmd_heads(arm: str, family: str, seed: int, prefetch: int = PREFETCH) -> None:
    check_seed(seed)
    families = FAMILIES if family == "both" else (family,)
    if arm != "all":
        fit_heads(arm, families, seed, prefetch)
        return
    for a in A.ARMS:                                # all arms: those already done are left as they are
        todo = tuple(f for f in families if not os.path.exists(head_dir(a, f, seed)))
        if not todo:
            print(f"{a}: heads of seed {seed} exist, left as they are", flush=True)
            continue
        fit_heads(a, todo, seed, prefetch)


def cmd_predict(test: str, family: str, seed: int) -> None:
    import joblib
    check_seed(seed)
    missing = [a for a in A.ARMS if not os.path.isfile(os.path.join(head_dir(a, family, seed), "head.joblib"))]
    if missing:
        raise SystemExit(f"no {family} seed-{seed} head for {', '.join(missing)}")
    for t in test.split(","):
        d = find_test(t)
        name = os.path.join(d, f"pred3_{family}_seed{seed}.json")
        if os.path.exists(name):
            raise SystemExit(f"{name} exists")
        rows = json.load(open(os.path.join(d, "rows.json"), encoding="utf-8"))["rows"]
        X = F.embed(family, [r["path"] for r in rows])
        pred = {}
        for arm in A.ARMS:
            clf = joblib.load(os.path.join(head_dir(arm, family, seed), "head.joblib"))
            P = clf.predict_proba(X)
            order = [list(clf.classes_).index(k) for k in range(len(F.CLASSES))]
            pred[arm] = {r["code"]: [round(float(v), 5) for v in P[i, order]] for i, r in enumerate(rows)}
        write_new(name, {"family": family, "variant": "window", "seed": seed, "classes": F.CLASSES, "pred": pred},
                  indent=None)
        print(f"predict3 {family} seed{seed}: {len(pred)} models x {len(rows)} crops -> {name}", flush=True)


# ------------------------------------------------------------------------------------------------- VLM
def model_dir(arm: str, seed: int) -> str:
    return os.path.join(A.arm_dir(F.PLAN, arm), "models", f"seed{seed}_bal3")


def vlm_crops(arm: str, seed: int, prefetch: int = PREFETCH) -> list:
    """The seed's crop files of the arm in arms/<A>/crops3_seed<s>/ (written, or the complete set used again)."""
    rows, draw = draw_rows(seed)
    d = os.path.join(A.arm_dir(F.PLAN, arm), f"crops3_seed{seed}")
    rows_path = os.path.join(d, "rows.json")
    if os.path.exists(rows_path):
        have = json.load(open(rows_path, encoding="utf-8"))["rows"]
        if ([(r["key"], r["id"], r["label"]) for r in have] != [(r["key"], r["id"], r["label"]) for r in rows]
                or not all(os.path.isfile(r["path"]) for r in have)):
            raise SystemExit(f"{rows_path} does not list the seed-{seed} draw with its files: rename the folder")
        print(f"{arm}: the {len(have)} crops of {d} used again", flush=True)
        return have
    if os.path.isdir(d) and os.listdir(d):
        raise SystemExit(f"{d} holds files but no rows.json (a stopped cut): rename the folder")
    os.makedirs(d, exist_ok=True)
    crops, out = DrawCrops(arm, rows, prefetch=prefetch), []
    for i, r in enumerate(rows):
        path = os.path.join(d, f"{r['key']}_{r['id']}.jpg")
        with open(path, "xb") as fh:
            fh.write(crops.jpeg(i))
        out.append({**r, "path": path.replace("\\", "/")})
    write_new(rows_path, {"format": "arm3-rows/1", "arm": arm, "seed": seed,
                          "draw": os.path.relpath(draw, REPO).replace("\\", "/"), "crops_sha1": crops.sha1(),
                          "rows": out}, indent=None)
    print(f"{arm}: {len(out)} three-class crops of seed {seed} in {crops.seconds:.0f} s", flush=True)
    return out


def cmd_vlm(arm: str, seed: int, prefetch: int = PREFETCH) -> None:
    import arm3_vlm as V
    check_seed(seed)
    out = model_dir(arm, seed)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    rows = vlm_crops(arm, seed, prefetch)
    V.patch()
    items = [r["path"] for r in rows]
    labels = {r["path"]: r["label"] for r in rows}
    V.answer_ids(V.L.load_processor().tokenizer)
    t0 = time.time()
    model, proc, log = V.L.train_lora(items, labels, seed)
    os.makedirs(out)
    model.save_pretrained(out)
    log.update(plan=F.PLAN, arm=arm, variant="window", classes=F.CLASSES, answers=V.ANSWERS, prompt=V.PROMPT,
               n_rows=len(rows), draw=os.path.relpath(draw_path(seed), REPO).replace("\\", "/"), protocol=PROTOCOL,
               adapter_check=V.L.adapter_check(model, out), seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "train_log.json"), "xb") as fh:
        fh.write((json.dumps(log, indent=1, default=str) + "\n").encode("utf-8"))
    print(f"{arm} seed{seed}_bal3: {len(rows)} crops, {log['seconds']} s, {out}", flush=True)


def vlm_probs(V, model, proc, ids, rows) -> dict:
    """arm3_vlm.cmd_predict's readout for one model: {code: [p_dokulmus, p_kalipta, p_filiz]}."""
    import torch
    out = {}
    with torch.no_grad():
        for s in range(0, len(rows), 8):
            chunk = rows[s:s + 8]
            b = V.L.make_batch(proc, [r["path"] for r in chunk])
            try:
                logits = model(**b, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**b).logits[:, -1, :]
            lp = torch.log_softmax(logits.float(), dim=-1)[:, ids]
            p = torch.softmax(lp, dim=-1).cpu().tolist()
            out.update({r["code"]: [round(v, 5) for v in q] for r, q in zip(chunk, p)})
    return out


def cmd_vlm_predict(test: str, seed: int) -> None:
    import torch
    import arm3_vlm as V
    check_seed(seed)
    arms = [a for a in A.ARMS if os.path.isfile(os.path.join(model_dir(a, seed), "adapter_config.json"))]
    if not arms:
        raise SystemExit(f"no arm holds models/seed{seed}_bal3")
    dirs = [find_test(t) for t in test.split(",")]
    for d in dirs:
        if os.path.exists(os.path.join(d, f"pred3_vlm_seed{seed}.json")):
            raise SystemExit(f"{d}/pred3_vlm_seed{seed}.json exists")
    V.patch()
    proc = V.L.load_processor()
    ids = V.answer_ids(proc.tokenizer)
    rows = {d: json.load(open(os.path.join(d, "rows.json"), encoding="utf-8"))["rows"] for d in dirs}
    pred, t0 = {d: {} for d in dirs}, time.time()
    for arm in arms:                                # each model is loaded once for all the test folders
        model = V.L.load_for_predict(model_dir(arm, seed))
        model.eval()
        for d in dirs:
            pred[d][arm] = vlm_probs(V, model, proc, ids, rows[d])
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"vlm3 seed{seed} {arm}: {time.time() - t0:.0f} s", flush=True)
    for d in dirs:
        name = os.path.join(d, f"pred3_vlm_seed{seed}.json")
        write_new(name, {"family": "vlm", "model": f"seed{seed}_bal3", "variant": "window", "seed": seed,
                         "classes": F.CLASSES, "pred": pred[d]}, indent=None)
        print(f"predict3 vlm seed{seed}: {len(pred[d])} models x {len(rows[d])} crops -> {name}", flush=True)


# ------------------------------------------------------------------------------------------------- summary
def seed_stems(tests: list, family: str) -> tuple[dict, dict]:
    """({seed: file stem} of the seeds whose file is in every test folder, {seed: test folders lacking it})."""
    stems = {0: f"pred3_{family}"}
    pat = re.compile(rf"pred3_{family}_seed([0-9]+)\.json")
    for t in tests:
        for name in os.listdir(os.path.join(R.TEST, t)):
            m = pat.fullmatch(name)
            if m and int(m[1]) >= 1:
                stems[int(m[1])] = name[:-len(".json")]
    have, lack = {}, {}
    for s, stem in sorted(stems.items()):
        gone = [t for t in tests if not os.path.isfile(os.path.join(R.TEST, t, stem + ".json"))]
        if gone:
            lack[s] = gone
        else:
            have[s] = stem
    return have, lack


def frozen_score(tests: list, stems: list) -> dict:
    """realtest_score3.score itself on the given pred3_* stems of the window crops."""
    with patched(R, FAMILIES=tuple(s[len("pred3_"):] for s in stems), VARIANTS=("window",)):
        return R.score(list(tests))


def mean_sd(values: list) -> tuple:
    v = [float(x) for x in values if x is not None]
    if not v:
        return None, None
    return round(float(np.mean(v)), 4), (round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None)


def rank(x) -> np.ndarray:
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):                          # ties take their mean rank
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return round(float(np.corrcoef(rank(a), rank(b))[0, 1]), 4)


def model_order(family: str, arm: str) -> tuple:
    fams = FAMILIES + ("vlm",)
    return (fams.index(family) if family in fams else len(fams), A.ARMS.index(arm) if arm in A.ARMS else 99, arm)


def summarise(tests: list) -> dict:
    stems, lacking = {}, {}
    for fam in FAMILIES + ("vlm",):
        stems[fam], lacking[fam] = seed_stems(tests, fam)
    res = frozen_score(tests, [st for fam in stems for st in stems[fam].values()])
    by = {}                                         # (family, arm) -> {seed: scorer model}
    for m in res["models"]:
        fam, _, s = m["family"].partition("_seed")
        if m["storeys"] != sorted(tests):
            continue                                # an arm of a seed counts only when scored on every test
        by.setdefault((fam, m["arm"]), {})[int(s or 0)] = m
    models = []
    for (fam, arm), per in sorted(by.items(), key=lambda kv: model_order(*kv[0])):
        seeds = sorted(per)
        mean, sd = {}, {}
        for k in METRICS:
            mean[k], sd[k] = mean_sd([per[s][k] for s in seeds])
        mean["recall"], sd["recall"] = {}, {}
        for c in R.CLASSES:
            mean["recall"][c], sd["recall"][c] = mean_sd([per[s]["recall"].get(c) for s in seeds])
        mean["per_storey"], sd["per_storey"] = {}, {}
        for t in tests:
            mean["per_storey"][t], sd["per_storey"][t] = {}, {}
            for k in METRICS:
                mean["per_storey"][t][k], sd["per_storey"][t][k] = mean_sd(
                    [per[s]["per_storey"].get(t, {}).get(k) for s in seeds])
        keep = ("n", "accuracy", "accuracy_ci", "balanced_accuracy", "balanced_accuracy_ci", "macro_f1", "recall",
                "confusion", "per_storey")
        models.append({"family": fam, "arm": arm, "seeds": seeds,
                       "per_seed": {str(s): {k: per[s][k] for k in keep} for s in seeds}, "mean": mean, "sd": sd})
    families = {}
    for fam in FAMILIES + ("vlm",):
        rows = [m for m in models if m["family"] == fam]
        seeds = sorted(stems[fam])
        arms = [m["arm"] for m in rows if m["seeds"] == seeds]
        if not arms:
            continue
        bacc = {s: [next(m for m in rows if m["arm"] == a)["per_seed"][str(s)]["balanced_accuracy"] for a in arms]
                for s in seeds}
        per_seed = {str(s): round(float(np.mean(v)), 4) for s, v in bacc.items()}
        mean, sd = mean_sd(list(per_seed.values()))
        families[fam] = {"seeds": seeds, "arms": arms, "mean_balanced_accuracy_per_seed": per_seed,
                         "mean": mean, "sd": sd,
                         "spearman_between_seeds": {f"{a}-{b}": spearman(bacc[a], bacc[b])
                                                    for i, a in enumerate(seeds) for b in seeds[i + 1:]}}
    return {"format": "lockin-seeds/1", "protocol": PROTOCOL, "tests": list(tests), "variant": "window",
            "scorer": "scripts/samedata/realtest_score3.py score(), FAMILIES and VARIANTS set for the call",
            "sd": "sample standard deviation (ddof 1) over the seeds present; null with one seed",
            "seeds": {fam: sorted(v) for fam, v in stems.items()},
            "seed_files": {fam: v for fam, v in stems.items()},
            "incomplete_seeds": {fam: {str(s): v for s, v in lacking[fam].items()} for fam in lacking},
            "label_counts": res["label_counts"], "scored_crops": res["scored_crops"],
            "missing_predictions": res["missing_predictions"], "bootstrap": res["bootstrap"],
            "families": families, "models": models}


def cmd_summary(tests: list, out: str, dry: bool, log: bool = True) -> dict:
    path = os.path.join(LOCKIN, out + ".json")
    if not dry and os.path.exists(path):
        raise SystemExit(f"{path} exists")
    res = summarise(tests)
    for m in res["models"]:
        sd = m["sd"]["balanced_accuracy"]
        print(f"{m['family']:5s} {m['arm']:20s} seeds {m['seeds']}: balanced accuracy {m['mean']['balanced_accuracy']}"
              + (f" (SD {sd})" if sd is not None else ""))
    for fam, f in res["families"].items():
        print(f"{fam}: per seed {f['mean_balanced_accuracy_per_seed']}, mean {f['mean']} SD {f['sd']}, "
              f"Spearman {f['spearman_between_seeds']}")
    if dry:
        print("dry run: nothing written")
        return res
    write_new(path, res)
    print(f"{len(res['models'])} models; {path}")
    if log:
        if ISAAC not in sys.path:
            sys.path.append(ISAAC)
        import paths
        paths.log_line(f"lockin_seeds summary {out}: seeds {res['seeds']}, {len(res['models'])} models -> "
                       f"{os.path.relpath(path, REPO)}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("select", "heads", "predict", "vlm", "vlm-predict", "summary"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--arm", choices=A.ARMS + ("all",))
    ap.add_argument("--family", choices=FAMILIES + ("both",))
    ap.add_argument("--test", help="test folder(s), comma-separated paths or names under realtest/")
    ap.add_argument("--tests", default="bim_s1,bim_s2,bim_s3")
    ap.add_argument("--out", default="seeds_s123")
    ap.add_argument("--dry", action="store_true", help="summary: print, write nothing")
    ap.add_argument("--prefetch", type=int, default=PREFETCH, help="heads, vlm: crops cut ahead (0: no thread)")
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        cmd_summary(a.tests.split(","), a.out, a.dry)
        return 0
    if a.seed is None:
        ap.error("--seed is required")
    if a.cmd == "select":
        cmd_select(a.seed)
    elif a.cmd == "heads":
        if not a.arm or not a.family:
            ap.error("heads needs --arm and --family")
        cmd_heads(a.arm, a.family, a.seed, a.prefetch)
    elif a.cmd == "predict":
        if not a.test or a.family not in FAMILIES:
            ap.error("predict needs --test and --family dino|jepa")
        cmd_predict(a.test, a.family, a.seed)
    elif a.cmd == "vlm":
        if not a.arm or a.arm == "all":
            ap.error("vlm needs one --arm")
        cmd_vlm(a.arm, a.seed, a.prefetch)
    else:
        if not a.test:
            ap.error("vlm-predict needs --test")
        cmd_vlm_predict(a.test, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
