"""test_kat2_kit.py -- tests of the Kat_2 scoring kit on SYNTHETIC data only. Plain asserts; no pytest needed.

Run (CPU only):
    CUDA_VISIBLE_DEVICES=-1 python -B scripts/cmp728/test_kat2_kit.py [--tmp-root DIR] [--bash PATH] [-k NAME]
Exits 0 when every test passes, 1 otherwise.

What is tested
  merge_user_labels.py   the merged file (items copied unchanged, provenance), read back by score.read_labels and
                         scored by score.score on both floors; 'kept' for identical bytes; every refusal of its
                         checks; its freeze checks refuse before either export is parsed (an unparseable export that
                         differs from its freeze entry is refused on the hash); never overwriting; no label value in
                         any message.
  kat2_confirmatory.py   a constructed case where E2-C1 holds and E2-C2 does not (its point rule met, its interval
                         rule not), with an imperfect swap remedy whose draws vary; a case where the remedy is worse,
                         a case with nothing scored (not evaluable); the values equal score.score's own runs; both
                         paired intervals equal the ones from separate score.evaluate calls and differ from those of
                         deliberately unpaired draws; the noise variant decides when the variants disagree (both
                         directions); an exact tie does not hold (also with the interval rule met); the freeze checks
                         refuse before any parse; only the clutter files are parsed (the other heads are unparseable
                         bytes here); the cross-check against score.py's own two-floor run, and its refusals on a
                         changed number, changed scored columns, one floor, and runs made with other (byte-different,
                         equivalent) labels, manifest, tours or clutter files; labels that are not the user's or lack
                         a floor are refused; never overwriting.
  label_source.py        with --floors Kat_1 its shared keys equal label_source_kat1.py's output (the frozen script
                         run on synthetic files, its path constants pointed at them); with --floors Kat_2 the tallies
                         equal an independent count; its refusals.
  final_kat2_summary.py  every copied number equals the scorer's files and the confirmatory file (the Kat_2-alone
                         twins included); the twin limitations of Section 13 stand next to every twin number, per
                         twin version; the hold-back markers it names are those of the files; a planted value is
                         copied, not recomputed; its refusals.
  run_final_kat2.sh      bash -n; byte copies in synthetic trees stop before any scoring when any of the 13 freeze
                         lists is missing, when a file of any of them changed (re-hashed in every other list, so only
                         that list's check can see it), when score.py is not the frozen scorer, when a step1_code file
                         it uses changed, and (for a byte copy) at the registered tours hash; copies that differ only
                         in the two registered-hash lines (TOURS_SHA and REMLIST_SHA) stop when an output exists, when
                         the retest export is not frozen and when a kit file is not in its list, and run end to end
                         (merge, 22 scorer runs, label source, confirmatory, summary) with and without a retest
                         export; every score file's inputs are checked (prediction and twin folders, labels, floors,
                         variant, B and seed).
No real label, prediction, crop, image or video is read. Every input is made here, on the real sheet_k13 floor-column
ids (plan geometry only). The frozen score.py, site_geom.py, croprule.py and make_label_page.py and the kit files are
copied byte for byte into the synthetic trees, with sheet_k13.json. Files go to throwaway folders under --tmp-root
(default: the system temp folder), each removed when its test ends; nothing is written into the project. Paths under
--tmp-root reach about 90 characters, so on Windows keep --tmp-root itself under about 160 (MAX_PATH is 260).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
import merge_user_labels as MERGE  # noqa: E402
import kat2_confirmatory as CONF  # noqa: E402
import label_source as LSG  # noqa: E402
import label_source_kat1 as LS1  # noqa: E402  (frozen; only its path constants are pointed at synthetic files)
import final_kat2_summary as SUM  # noqa: E402

RUN_SCRIPT = ROOT / "work" / "out" / "cmp728" / "run_final_kat2.sh"
FROZEN = "29301e55d9a903122eeff262bf2786d60da9977230364d2c690ec3ff8a0bba8b"
CODE_FILES = ("score.py", "site_geom.py", "croprule.py", "make_label_page.py", "merge_user_labels.py",
              "kat2_confirmatory.py", "label_source.py", "final_kat2_summary.py")
KIT_FILES = ("scripts/cmp728/merge_user_labels.py", "scripts/cmp728/kat2_confirmatory.py",
             "scripts/cmp728/label_source.py", "scripts/cmp728/final_kat2_summary.py",
             "work/out/cmp728/run_final_kat2.sh")
EXPECTED = S.expected_columns(list(S.FLOORS))       # the real sheet_k13 floor-column ids (no label, no prediction)
CLASSES = S.CLASSES
LABEL_WORDS = S.LABEL_VALUES
VARIANTS = ("noise", "zero")
TOURS = ("0", "1", "2")
ARMS = ("plain", "appearance", "clutter")
N_COL = 10
QUALITY = {"plain": 0.45, "appearance": 0.85, "clutter": 0.6, S.VLM: 0.9}
KAT2_CYCLE = ("formwork", "concrete", "concrete", "formwork", "mixed_unclear", "concrete", "formwork", "concrete",
              "starter_bars", "concrete")
W = Path("work") / "out" / "cmp728"
GARBAGE = b"this is not a prediction file; parsing it must fail\n"
FREEZE_LISTS = ("user_labels_kat1", "user_labels_kat2", "kat2_kit_code", "step3_models", "step4_real",
                "step5_preds", "vlm_preds", "twin_vlm_preds", "twin_v2_preds", "twin_v1f_preds", "twin_v1f_s2_preds",
                "remedies_preds", "after_fact_kat1")      # every list the run script checks in full (step1_code: in part)
TWO, KAT2 = ["Kat_1", "Kat_2"], ["Kat_2"]
TWIN_DIRS = {"v1": "preds_twin", "v2": "preds_twin_v2", "v1f": "preds_twin_v1f", "v1f_s2": "preds_twin_v1f_s2"}
SCORE_RUNS = {                                            # score file -> (predictions, twin preds, labels, floors)
    "final_kat12_{v}": ("preds", "preds_twin", "merged", TWO),
    "final_kat12_restricted_{v}": ("preds_restricted", None, "merged", TWO),
    **{f"final_kat12_twin_{tw}_{{v}}": ("preds", TWIN_DIRS[tw], "merged", TWO) for tw in ("v2", "v1f", "v1f_s2")},
    "final_kat2_{v}": ("preds", "preds_twin", "merged", KAT2),
    "final_kat2_restricted_{v}": ("preds_restricted", None, "merged", KAT2),
    **{f"final_kat2_twin_{tw}_{{v}}": ("preds", TWIN_DIRS[tw], "merged", KAT2) for tw in ("v2", "v1f", "v1f_s2")},
    "devkat2_{v}": ("preds", "preds_twin", "dev", KAT2),
}
TWIN_ITEMS = {"v1": [3, 4], "v2": [], "v1f": [4], "v1f_s2": [4]}     # Section 13 items per twin (D33, D36, D38)

TMP_ROOT: str | None = None
BASH: str | None = None


# ------------------------------------------------------------------------------------------------ helpers
def sha(x) -> str:
    return hashlib.sha256(x if isinstance(x, bytes) else Path(x).read_bytes()).hexdigest()


def tmpdir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(dir=TMP_ROOT, prefix="kat2kit_")


def write_bytes(path: Path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def write_json(path: Path, obj) -> Path:
    return write_bytes(path, (json.dumps(obj, indent=1) + "\n").encode("utf-8"))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def call(fn, argv) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = fn(argv)
        except SystemExit as exc:                          # argparse errors
            rc = exc.code if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


def no_label_words(text: str) -> bool:
    return not any(w in text for w in LABEL_WORDS)


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8"))


# ------------------------------------------------------------------------------------------------ synthetic site
class Site:
    """Synthetic labels, tour statuses and crops on the first N_COL real floor-column ids of each floor."""

    def __init__(self, n_col: int = N_COL):
        self.cols = {f: list(EXPECTED[f][:n_col]) for f in S.FLOORS}
        self.labels = {"Kat_1": {c: "concrete" for c in self.cols["Kat_1"]},
                       "Kat_2": {c: KAT2_CYCLE[j % len(KAT2_CYCLE)] for j, c in enumerate(self.cols["Kat_2"])}}
        misses = {("Kat_1", "1", self.cols["Kat_1"][2]): "not_accepted", ("Kat_2", "2", self.cols["Kat_2"][5]): "timeout"}
        self.status = []
        for f in S.FLOORS:
            for t in TOURS:
                for c in EXPECTED[f]:
                    st = misses.get((f, t, c), "captured" if c in self.cols[f] else "unreachable")
                    self.status.append((f, t, c, st))
        captured = {(f, t, c) for f, t, c, st in self.status if st == "captured"}
        self.crops = {v: [S.Crop(f"{v}_{c}_tour{t}", f, t, c, v) for f in S.FLOORS for t in TOURS
                          for c in self.cols[f] if (f, t, c) in captured] for v in VARIANTS}

    def truth(self, crop) -> str:
        label = self.labels[crop.floor][crop.column_id]
        return label if label in CLASSES else "concrete"

    def scored(self, crop) -> bool:
        return self.labels[crop.floor][crop.column_id] in CLASSES


def planted(site: Site, variant: str, p_correct: float, key) -> dict:
    rng = np.random.default_rng(seed_of(*key))
    out = {}
    for c in site.crops[variant]:
        t = site.truth(c)
        out[c.crop_id] = t if rng.random() < p_correct else ("starter_bars" if t != "starter_bars" else "formwork")
    return out


def pred_csv(model: str, seed: int, preds: dict) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(S.PRED_FIELDS)
    for cid, p in preds.items():
        probs = dict.fromkeys(CLASSES, 0.1)
        if p in probs:
            probs[p] = 0.8
        w.writerow([cid, model, seed, p, probs["starter_bars"], probs["formwork"], probs["concrete"]])
    return buf.getvalue().encode("utf-8")


def manifest_csv(site: Site) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(S.MANIFEST_FIELDS)
    for v in VARIANTS:
        for c in site.crops[v]:
            w.writerow([c.crop_id, v, c.floor, c.tour, c.column_id, "item", "frame.jpg", "frames/frame.jpg", 0, 0, 0,
                        0, 0, 576, 768, f"crops/{c.crop_id}.jpg", "0" * 64])
    return buf.getvalue().encode("utf-8")


def tours_doc(site: Site) -> dict:
    return {"items": [{"floor": f, "tour": t, "column_id": c, "status": st} for f, t, c, st in site.status]}


def export_doc(floor: str, labels: dict, manifest_sha: str, page_sha: str, *, pass_no: int = 1,
               columns=None) -> dict:
    cols = list(labels) if columns is None else list(columns)
    items = [{"floor": floor, "column_id": c, "label": labels[c], "time": f"2026-11-29T18:{i // 60:02d}:{i % 60:02d}.000Z"}
             for i, c in enumerate(cols)]
    return {"labeler": "user", "pass": pass_no, "items": items, "complete": True, "n_columns_in_pass": len(items),
            "seed": 0, "floors": [floor], "manifest_sha256": manifest_sha, "script_sha256": page_sha,
            "sha256_checked": True, "exported_at": "2026-11-29T18:30:00.000Z"}


def agent_doc(site: Site) -> dict:
    items = []
    for f in S.FLOORS:
        for j, c in enumerate(site.cols[f] + [EXPECTED[f][N_COL]]):
            user = site.labels[f].get(c, "concrete")
            label = ("formwork" if user == "concrete" else "concrete") if j % 4 == 1 else user
            items.append({"floor": f, "column_id": c, "label": label, "time": "2026-11-27T10:00:00", "crop_counts": {}})
    return {"labeler": "agent_t3_majority", "pass": 1, "development_only": True, "items": items}


def sim_doc() -> dict:
    return {"items": [{"arm": a, "seed": s, "macro_f1": v} for a, v in (("plain", 0.98), ("appearance", 0.97),
                                                                        ("clutter", 0.95)) for s in (0, 1, 2)]}


def write_list(tree: Path, rel_list: str, rel_paths, header: str, crlf: bool = False) -> Path:
    """A sha256sum file; LF like the real freeze lists, or CRLF (as a list written by a Windows tool could be)."""
    end = "\r\n" if crlf else "\n"
    lines = [f"# {header}"] + [f"{sha(tree / p)} *{p}" for p in rel_paths]
    return write_bytes(tree / rel_list, (end.join(lines) + end).encode("utf-8"))


def drop_lines(path: Path, keep) -> None:
    """Rewrite a text file without the lines (endings kept) for which keep(index, line) is false."""
    lines = Path(path).read_bytes().splitlines(keepends=True)
    Path(path).write_bytes(b"".join(ln for i, ln in enumerate(lines) if keep(i, ln)))


def listed_paths(path: Path) -> list[str]:
    """The file paths of a sha256sum list, in order ('#' lines skipped)."""
    out = []
    for ln in Path(path).read_bytes().decode("utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            out.append(ln[66:] if ln[64:66] in (" *", "  ") else ln[65:])
    return out


def rehash_elsewhere(base: Path, rel_path: str, skip: str) -> int:
    """Write rel_path's current sha256 into every freeze list but `skip` that lists it (line endings kept)."""
    new, n = sha(base / rel_path).encode(), 0
    for lst in sorted((base / W / "freeze").glob("*.sha256")):
        if lst.stem == skip:
            continue
        lines = lst.read_bytes().splitlines(keepends=True)
        for i, ln in enumerate(lines):
            body = ln.rstrip(b"\r\n")
            if body[64:66] in (b" *", b"  ") and body[66:].decode("utf-8") == rel_path:
                lines[i], n = new + ln[64:], n + 1
        lst.write_bytes(b"".join(lines))
    return n


def run_script_bytes(mode: str, tours_sha: str = "", remlist_sha: str = "") -> bytes:
    """The run script: its exact bytes ('bytes'), or a copy that differs only in the TOURS_SHA and REMLIST_SHA lines."""
    data = RUN_SCRIPT.read_bytes()
    if mode == "bytes":
        return data
    lines = data.split(b"\n")
    new = [(b"TOURS_SHA=" + tours_sha.encode()) if ln.startswith(b"TOURS_SHA=") else
           (b"REMLIST_SHA=" + remlist_sha.encode()) if ln.startswith(b"REMLIST_SHA=") else ln for ln in lines]
    changed = [i for i, (a, b) in enumerate(zip(lines, new)) if a != b]
    assert len(new) == len(lines) and len(changed) == 2, "the run script must have one TOURS_SHA and one REMLIST_SHA line"
    return b"\n".join(new)


def make_tree(base: Path, site: Site, *, pass2: bool = True, script: str = "e2e", swap_quality=0.95) -> dict:
    """A synthetic project tree that run_final_kat2.sh can run in (inputs, code copies, freeze lists, run script).

    swap_quality: the share of right answers planted for the context-swap clutter heads (R2), one value or a dict per
    variant; "registered" plants a copy of the registered clutter heads (an exact tie). The default, 0.95, makes E2-C1
    hold in both variants with draws that vary (a perfect remedy has the same draw in every resample, so no pairing
    check could see unpaired draws).
    """
    base = Path(base)
    for name in CODE_FILES:
        write_bytes(base / "scripts" / "cmp728" / name, (HERE / name).read_bytes())
    write_bytes(base / "scripts" / "cmp728" / "twin_eval.py", b"# synthetic stand-in; its step1 line fails by design\n")
    write_bytes(base / S.SHEET, (ROOT / S.SHEET).read_bytes())
    P = base / W
    man = write_bytes(P / "real" / "crops_manifest.csv", manifest_csv(site))
    write_bytes(P / "real" / "tours.json", b"{}\n")
    tours = write_json(P / "real" / "tours_score.json", tours_doc(site))
    write_json(P / "models" / "sim_summary.json", sim_doc())
    write_bytes(P / "models" / "plain_seed0.pt", b"synthetic model\n")
    rels = {"step5": [], "vlm": [], "twin_vlm": [], "twin_v2": [], "twin_v1f": [], "twin_v1f_s2": [], "restricted": [],
            "remedies": []}
    for v in VARIANTS:
        for arm in ARMS:
            for s in (0, 1, 2):
                reg = planted(site, v, QUALITY[arm], ("reg", arm, s, v))
                rels["step5"].append(write_bytes(P / "preds" / v / f"{arm}_seed{s}.csv", pred_csv(arm, s, reg)))
                restricted = {k: ("formwork" if p == "starter_bars" else p) for k, p in reg.items()}
                rels["restricted"].append(write_bytes(P / "preds_restricted" / v / f"{arm}_seed{s}.csv",
                                                      pred_csv(arm, s, restricted)))
                for tw, folder in (("v1", "preds_twin"), ("v2", "preds_twin_v2"), ("v1f", "preds_twin_v1f"),
                                   ("v1f_s2", "preds_twin_v1f_s2")):
                    tp = planted(site, v, min(1.0, QUALITY[arm] + 0.1), ("twin", tw, arm, s, v))
                    tp = {k: p for k, p in tp.items() if k.endswith("_tour0")}
                    rels["step5" if tw == "v1" else f"twin_{tw}"].append(
                        write_bytes(P / folder / v / f"{arm}_seed{s}.csv", pred_csv(arm, s, tp)))
                if arm == "clutter":
                    q = swap_quality[v] if isinstance(swap_quality, dict) else swap_quality
                    swap = dict(reg) if q == "registered" else planted(site, v, q, ("swap", s, v))
                    tight = dict(reg)
                    if s == 0:                             # one wrong scored crop of seed 0 is made right
                        wrong = next(c for c in site.crops[v] if site.scored(c) and reg[c.crop_id] != site.truth(c))
                        tight[wrong.crop_id] = site.truth(wrong)
                    for remedy, preds in (("swap", swap), ("tight", tight)):
                        rels["remedies"].append(write_bytes(P / "remedies" / "preds" / remedy / v / f"{arm}_seed{s}.csv",
                                                            pred_csv(arm, s, preds)))
                else:                                      # never parsed by the kit: unparseable on purpose
                    for remedy in ("swap", "tight"):
                        rels["remedies"].append(write_bytes(P / "remedies" / "preds" / remedy / v / f"{arm}_seed{s}.csv",
                                                            GARBAGE))
        vlm = planted(site, v, QUALITY[S.VLM], ("vlm", v))
        rels["vlm"].append(write_bytes(P / "preds" / v / f"{S.VLM}_seed0.csv", pred_csv(S.VLM, 0, vlm)))
        rels["restricted"].append(write_bytes(P / "preds_restricted" / v / f"{S.VLM}_seed0.csv", pred_csv(S.VLM, 0, vlm)))
        for tw, folder in (("v1", "preds_twin"), ("v2", "preds_twin_v2"), ("v1f", "preds_twin_v1f"),
                           ("v1f_s2", "preds_twin_v1f_s2")):
            tv = {k: p for k, p in planted(site, v, 0.7, ("twinvlm", tw, v)).items() if k.endswith("_tour0")}
            rels["twin_vlm" if tw == "v1" else f"twin_{tw}"].append(
                write_bytes(P / folder / v / f"{S.VLM}_seed0.csv", pred_csv(S.VLM, 0, tv)))
    for remedy in ("swap", "tight"):
        rels["remedies"].append(write_json(P / "remedies" / "preds" / remedy / "index.json", {"remedy": remedy}))
    manifest_sha = sha(man)
    page_sha = sha(base / "scripts" / "cmp728" / "make_label_page.py")
    ul1 = write_json(P / "labels" / "user_kat1" / "user_labels_pass1.json",
                     export_doc("Kat_1", site.labels["Kat_1"], manifest_sha, page_sha))
    ul2 = write_json(P / "labels" / "user_kat2" / "user_labels_pass1.json",
                     export_doc("Kat_2", site.labels["Kat_2"], manifest_sha, page_sha))
    p2 = P / "labels" / "user_kat2" / "user_labels_pass2.json"
    if pass2:
        changed = dict(site.labels["Kat_2"])
        first = site.cols["Kat_2"][0]
        changed[first] = "concrete" if changed[first] != "concrete" else "formwork"
        write_json(p2, export_doc("Kat_2", changed, manifest_sha, page_sha, pass_no=2,
                                  columns=list(reversed(site.cols["Kat_2"]))[:6] + [first]))
    dl = write_json(P / "labels" / "dev_agent_labels.json", agent_doc(site))

    def rp(paths):
        return [Path(p).resolve().relative_to(base.resolve()).as_posix() for p in paths]

    rem_list = write_list(base, str(W / "remedies" / "preds.sha256"), sorted(rp(rels["remedies"])),
                          "synthetic remedy predictions")
    write_list(base, str(W / "freeze" / "remedies_preds.sha256"), sorted(rp(rels["remedies"])),
               "synthetic copy of remedies/preds.sha256 (another header line, CRLF)", crlf=True)
    fz = W / "freeze"
    write_list(base, str(fz / "user_labels_kat1.sha256"), rp([ul1]), "synthetic Kat_1 labels")
    write_list(base, str(fz / "user_labels_kat2.sha256"), rp([ul2] + ([p2] if pass2 else [])), "synthetic Kat_2 labels",
               crlf=True)
    write_list(base, str(fz / "step3_models.sha256"), rp([P / "models" / "plain_seed0.pt", P / "models" / "sim_summary.json"]),
               "synthetic models")
    write_list(base, str(fz / "step4_real.sha256"), rp([man, P / "real" / "tours.json"]), "synthetic real crops")
    write_list(base, str(fz / "step5_preds.sha256"), sorted(rp(rels["step5"] + rels["vlm"] + rels["twin_vlm"])),
               "synthetic step 5")
    write_list(base, str(fz / "vlm_preds.sha256"), rp(rels["vlm"]), "synthetic VLM")
    write_list(base, str(fz / "twin_vlm_preds.sha256"), rp(rels["twin_vlm"]), "synthetic twin VLM")
    for tw in ("v2", "v1f", "v1f_s2"):
        write_list(base, str(fz / f"twin_{tw}_preds.sha256"), sorted(rp(rels[f"twin_{tw}"])), f"synthetic twin {tw}")
    write_list(base, str(fz / "after_fact_kat1.sha256"), sorted(rp(rels["restricted"])) + rp([dl]), "synthetic after fact")
    step1 = ["scripts/cmp728/score.py", "scripts/cmp728/site_geom.py", "scripts/cmp728/croprule.py",
             "scripts/cmp728/make_label_page.py", S.SHEET]
    lines = ["# synthetic step 1"] + [f"{sha(base / p)} *{p}" for p in step1]
    lines.insert(3, f"{'0' * 64} *scripts/cmp728/twin_eval.py")           # fails by design, like the real list
    write_bytes(base / fz / "step1_code.sha256", ("\n".join(lines) + "\n").encode("utf-8"))
    run = write_bytes(P / "run_final_kat2.sh", run_script_bytes(script, sha(tours), sha(rem_list)))
    write_list(base, str(fz / "kat2_kit_code.sha256"), list(KIT_FILES), "synthetic kit code", crlf=True)
    return {"base": base, "P": P, "manifest": man, "tours": tours, "ul1": ul1, "ul2": ul2, "p2": p2 if pass2 else None,
            "dl": dl, "run": run, "manifest_sha": manifest_sha, "page_sha": page_sha, "site": site}


def merged_labels(tree: dict, out: Path) -> Path:
    rc, _, err = call(MERGE.main, ["--root", str(tree["base"]), "--freeze-dir", str(tree["P"] / "freeze"),
                                   "--kat1", str(tree["ul1"]), "--kat2", str(tree["ul2"]), "--manifest",
                                   str(tree["manifest"]), "--page-script",
                                   str(tree["base"] / "scripts" / "cmp728" / "make_label_page.py"), "--out", str(out)])
    assert rc == 0, err
    return out


def conf_argv(tree: dict, labels: Path, out: Path, checks=()) -> list[str]:
    P = tree["P"]
    argv = ["--root", str(tree["base"]), "--manifest", str(tree["manifest"]), "--tours", str(tree["tours"]),
            "--labels", str(labels), "--preds-dir", str(P / "preds"), "--remedies-dir", str(P / "remedies"),
            "--freeze-dir", str(P / "freeze"), "--out", str(out)]
    for c in checks:
        argv += ["--check-score", c]
    return argv


def score_file(tree: dict, labels: Path, variant: str, out: Path, preds_dir: Path | None = None, **kw) -> dict:
    result = S.score(tree["manifest"], preds_dir or tree["P"] / "preds" / variant, labels, tree["tours"],
                     tree["P"] / "models" / "sim_summary.json", variant=variant, bootstrap_b=10000, bootstrap_seed=0,
                     **kw)
    S.write_outputs(result, out)
    return result


def run_bash(base: Path) -> tuple[int, str, str]:
    p = subprocess.run([BASH, "work/out/cmp728/run_final_kat2.sh"], cwd=str(base), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=1200)
    st = base / W / "logs" / "final_kat2.stamps"
    return p.returncode, p.stderr, st.read_text(encoding="utf-8", errors="replace") if st.exists() else ""


# ------------------------------------------------------------------------------------------------ merge
def merge_inputs(d: Path, site: Site) -> dict:
    man = write_bytes(d / "manifest.csv", manifest_csv(site))
    page = write_bytes(d / "page.py", b"# synthetic page builder\n")
    e1 = export_doc("Kat_1", site.labels["Kat_1"], sha(man), sha(page))
    e2 = export_doc("Kat_2", site.labels["Kat_2"], sha(man), sha(page))
    return {"man": man, "page": page, "e1": e1, "e2": e2}


def merge_freeze(d: Path, k1: Path, k2: Path) -> Path:
    """Synthetic freeze lists for a merge in folder d: the two exports as they are now, and the merge script."""
    fz = d / "freeze"
    for name, path in (("user_labels_kat1", k1), ("user_labels_kat2", k2)):
        key = Path(path).resolve().relative_to(Path(d).resolve()).as_posix()
        write_bytes(fz / f"{name}.sha256", f"# synthetic {name}\n{sha(path)} *{key}\n".encode("utf-8"))
    write_bytes(fz / "kat2_kit_code.sha256",
                f"# synthetic kit\r\n{sha(HERE / 'merge_user_labels.py')} *{MERGE.SELF_KEY}\r\n".encode("utf-8"))
    return fz


def merge_argv(d: Path, k1: Path, k2: Path, inp: dict, out: Path, freeze: bool = True) -> list[str]:
    """The merge's arguments in folder d; freeze=True (re)writes the freeze lists for the exports as they are now."""
    fz = merge_freeze(d, k1, k2) if freeze else d / "freeze"
    return ["--root", str(d), "--freeze-dir", str(fz), "--kat1", str(k1), "--kat2", str(k2), "--manifest",
            str(inp["man"]), "--page-script", str(inp["page"]), "--out", str(out)]


def test_merge_writes_items_unchanged_and_scorer_accepts():
    site = Site()
    with tmpdir() as t:
        d = Path(t)
        inp = merge_inputs(d, site)
        k1, k2 = write_json(d / "k1.json", inp["e1"]), write_json(d / "k2.json", inp["e2"])
        out = d / "out" / "merged.json"
        rc, o, e = call(MERGE.main, merge_argv(d, k1, k2, inp, out))
        assert rc == 0 and "written" in o, (o, e)
        assert no_label_words(o + e)
        doc = read_json(out)
        assert list(doc)[:3] == ["labeler", "pass", "items"] and doc["labeler"] == "user" and doc["pass"] == 1
        assert doc["items"] == inp["e1"]["items"] + inp["e2"]["items"]          # copied unchanged, Kat_1 first
        assert doc["floors"] == ["Kat_1", "Kat_2"] and doc["complete"] is True
        assert doc["n_items"] == {"Kat_1": N_COL, "Kat_2": N_COL}
        assert [s["sha256"] for s in doc["sources"]] == [sha(k1), sha(k2)]
        assert [s["floor"] for s in doc["sources"]] == ["Kat_1", "Kat_2"]
        assert doc["manifest"]["sha256"] == sha(inp["man"]) and doc["page_script_sha256"] == sha(inp["page"])
        assert doc["merge"]["script_sha256"] == sha(HERE / "merge_user_labels.py")
        assert "development_only" not in doc and not any(k.endswith(".tmp") for k in os.listdir(out.parent))
        lab = S.read_labels(out, 1)
        assert lab.labeler == "user" and not lab.development_only and lab.n_items == 2 * N_COL
        assert len(lab.by_column) == 2 * N_COL and lab.n_duplicate_items == 0
        assert lab.by_column == {(f, c): site.labels[f][c] for f in S.FLOORS for c in site.cols[f]}
        # the frozen scorer scores the merged file on both floors
        man = write_bytes(d / "s" / "manifest.csv", manifest_csv(site))
        tours = write_json(d / "s" / "tours.json", tours_doc(site))
        sim = write_json(d / "s" / "sim.json", sim_doc())
        preds = d / "s" / "preds"
        for arm in ARMS:
            for s in (0, 1, 2):
                write_bytes(preds / f"{arm}_seed{s}.csv", pred_csv(arm, s, planted(site, "noise", QUALITY[arm], (arm, s))))
        res = S.score(man, preds, out, tours, sim, variant="noise", floors=["Kat_1", "Kat_2"], bootstrap_b=200)
        n_scored = sum(site.labels[f][c] in CLASSES for f in S.FLOORS for c in site.cols[f])
        assert res["data"]["n_scored_columns"] == n_scored and res["label_source"]["labeler"] == "user"
        assert res["data"]["per_floor"]["Kat_2"]["excluded_columns"]["mixed_unclear"] == 1
        # deterministic bytes: a second run keeps the file
        before = out.read_bytes()
        rc, o, e = call(MERGE.main, merge_argv(d, k1, k2, inp, out))
        assert rc == 0 and "kept" in o and out.read_bytes() == before, (o, e)


def test_merge_never_overwrites_other_bytes():
    site = Site()
    with tmpdir() as t:
        d = Path(t)
        inp = merge_inputs(d, site)
        k1, k2 = write_json(d / "k1.json", inp["e1"]), write_json(d / "k2.json", inp["e2"])
        out = write_bytes(d / "merged.json", b'{"labeler": "user", "pass": 1, "items": []}\n')
        before = out.read_bytes()
        rc, o, e = call(MERGE.main, merge_argv(d, k1, k2, inp, out))
        assert rc == 1 and "never overwritten" in e and out.read_bytes() == before, (o, e)
        assert sorted(os.listdir(d)) == ["freeze", "k1.json", "k2.json", "manifest.csv", "merged.json", "page.py"]


def test_merge_refusals():
    site = Site()

    def case(change1=None, change2=None, swap=False, same=False, raw1=None):
        with tmpdir() as t:
            d = Path(t)
            inp = merge_inputs(d, site)
            e1, e2 = json.loads(json.dumps(inp["e1"])), json.loads(json.dumps(inp["e2"]))
            if change1:
                change1(e1)
            if change2:
                change2(e2)
            k1 = write_bytes(d / "k1.json", raw1) if raw1 is not None else write_json(d / "k1.json", e1)
            k2 = write_json(d / "k2.json", e2)
            a, b = (k2, k1) if swap else (k1, k1 if same else k2)
            out = d / "merged.json"
            rc, o, e = call(MERGE.main, merge_argv(d, a, b, inp, out))
            assert rc == 1 and "refused" in e and not out.exists(), (o, e)
            assert no_label_words(o + e), e
            return e

    def setk(key, value):
        return lambda doc: doc.__setitem__(key, value)

    def item(i, key, value):
        return lambda doc: doc["items"][i].__setitem__(key, value)

    assert "labeler" in case(setk("labeler", "agent"))
    assert "pass" in case(setk("pass", 2))
    assert "pass" in case(setk("pass", "1"))
    assert "pass" in case(setk("pass", True))
    assert "development_only" in case(setk("development_only", True))
    assert "complete" in case(setk("complete", False))
    assert "floors" in case(setk("floors", ["Kat_1", "Kat_2"]))
    assert "floors" in case(change2=setk("floors", ["Kat_1"]))
    assert "floors" in case(swap=True)
    assert "same file" in case(same=True)
    assert "n_columns_in_pass" in case(setk("n_columns_in_pass", N_COL + 1))
    assert "items must be" in case(lambda doc: doc.update(items=[], n_columns_in_pass=0))
    assert "file's floor" in case(item(0, "floor", "Kat_2"))
    assert "not a sheet_k13 floor-column" in case(item(0, "column_id", EXPECTED["Kat_2"][0]))
    assert "not a sheet_k13 floor-column" in case(item(1, "column_id", "1d_NOT_A_KEY"))
    assert "five values" in case(item(2, "label", "concrete_ok"))
    assert "lacks" in case(lambda doc: doc["items"][3].pop("time"))
    assert "time" in case(item(3, "time", ""))
    assert "twice" in case(lambda doc: doc["items"].__setitem__(1, dict(doc["items"][0])))
    assert "manifest_sha256" in case(setk("manifest_sha256", "f" * 64))
    assert "manifest_sha256" in case(change2=setk("manifest_sha256", "e" * 64))
    assert "script_sha256" in case(change2=setk("script_sha256", "d" * 64))
    assert "not a UTF-8 JSON" in case(raw1=b"{not json")
    assert "not a JSON object" in case(raw1=b"[1, 2]\n")


def test_merge_cross_file_checks():
    """Checks 8 and 9 are implied by the per-file checks; with those bypassed they still refuse."""
    site = Site()
    with tmpdir() as t:
        d = Path(t)
        inp = merge_inputs(d, site)
        k1, k2 = write_json(d / "k1.json", inp["e1"]), write_json(d / "k2.json", inp["e2"])
        real = MERGE.read_export

        def loose(path, floor, allowed, manifest_sha, page_sha, data=None):
            doc = read_json(path)
            if floor == "Kat_2":
                doc["items"].append(dict(inp["e1"]["items"][0]))
            return doc, Path(path).read_bytes()
        try:
            MERGE.read_export = loose
            try:
                MERGE.build(k1, k2, inp["man"], inp["page"])
                raise AssertionError("a column in both files was not refused")
            except MERGE.Refused as exc:
                assert "both files" in str(exc)
            e2 = dict(inp["e2"], script_sha256="c" * 64)
            k2b = write_json(d / "k2b.json", e2)
            try:
                MERGE.build(k1, k2b, inp["man"], inp["page"])
                raise AssertionError("different script_sha256 values were not refused")
            except MERGE.Refused as exc:
                assert "script_sha256" in str(exc)
        finally:
            MERGE.read_export = real


def test_merge_checks_the_freeze_before_parsing():
    """Checks 0a-0c refuse before either export is parsed; an unparseable export is refused on its hash."""
    site = Site()
    with tmpdir() as t:
        d = Path(t)
        inp = merge_inputs(d, site)
        k1, k2 = write_json(d / "k1.json", inp["e1"]), write_json(d / "k2.json", inp["e2"])
        out = d / "merged.json"
        argv = merge_argv(d, k1, k2, inp, out)            # the freeze lists of the exports as they are now
        fz = d / "freeze"

        def refused(why: str, args=None) -> None:
            rc, o, e = call(MERGE.main, args or argv)
            assert rc == 1 and why in e and not out.exists(), (why, o, e)
            assert "not a UTF-8 JSON" not in e and no_label_words(o + e), e

        for path, floor, lst in ((k2, "Kat_2", "user_labels_kat2"), (k1, "Kat_1", "user_labels_kat1")):
            keep = path.read_bytes()
            path.write_bytes(b"{not json, and changed after the freeze")
            refused(f"the {floor} export {path.name} differs from its entry in")       # never parsed
            path.write_bytes(keep)
            keep_list = (fz / f"{lst}.sha256").read_bytes()
            drop_lines(fz / f"{lst}.sha256", lambda i, ln: not ln.endswith(f"{path.name}\n".encode()))
            refused(f"does not list the {floor} export {path.name}")
            (fz / f"{lst}.sha256").unlink()
            refused(f"freeze list {fz / (lst + '.sha256')} cannot be read")
            (fz / f"{lst}.sha256").write_bytes(keep_list)
        kit = fz / "kat2_kit_code.sha256"
        keep_kit = kit.read_bytes()
        kit.write_bytes(keep_kit.replace(sha(HERE / "merge_user_labels.py").encode(), b"0" * 64))
        refused("does not list this script (scripts/cmp728/merge_user_labels.py) with its sha256")
        kit.write_bytes(b"# no line\n")
        refused("does not list this script")
        kit.write_bytes(keep_kit)
        outside = write_json(d.parent / f"{d.name}_outside_k2.json", inp["e2"])
        try:
            bad = list(argv)
            bad[bad.index("--kat2") + 1] = str(outside)
            refused("is not under --root", bad)
        finally:
            outside.unlink()
        saved = MERGE.FROZEN_SCORER_SHA256
        try:
            MERGE.FROZEN_SCORER_SHA256 = "f" * 64
            refused("is not the frozen scorer")
        finally:
            MERGE.FROZEN_SCORER_SHA256 = saved
        lst = fz / "user_labels_kat2.sha256"
        keep_list = lst.read_bytes()
        lst.write_bytes(keep_list + f"{'0' * 64} *k2.json\n".encode())
        refused("lists k2.json twice, with two different sha256")
        lst.write_bytes(keep_list + b"a line sha256sum -c would skip\n" + keep_list.splitlines(keepends=True)[-1])
        rc, o, e = call(MERGE.main, argv)                 # skipped lines and a repeated equal entry pass, like -c
        assert rc == 0 and "written" in o and out.exists(), (o, e)
        out.unlink()
        lst.write_bytes(keep_list)
        rc, o, e = call(MERGE.main, argv)                 # every list holds again: the merge runs
        assert rc == 0 and "written" in o and out.exists(), (o, e)
        # the bytes parsed are the bytes check_freeze hashed: the files are not read again
        verified = MERGE.check_freeze(d, fz, k1, k2)
        assert verified == {"Kat_1": k1.read_bytes(), "Kat_2": k2.read_bytes()}
        keep = k2.read_bytes()
        k2.write_bytes(b"{not json")
        try:
            data, counts = MERGE.build(k1, k2, inp["man"], inp["page"], verified)
        finally:
            k2.write_bytes(keep)
        assert data == out.read_bytes() and counts == {"Kat_1": N_COL, "Kat_2": N_COL}


# ------------------------------------------------------------------------------------------------ confirmatory
def test_confirmatory_constructed_cases_and_scorer_equality():
    site = Site()
    with tmpdir() as t:
        tree = make_tree(Path(t) / "tree", site)
        labels = merged_labels(tree, Path(t) / "merged.json")
        out = Path(t) / "out" / "conf.json"
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
        assert rc == 0, (o, e)
        doc = read_json(out)
        assert out.with_suffix(".md").exists() and doc["markdown"]["sha256"] == sha(out.with_suffix(".md"))
        assert doc["scorer"]["sha256"] == FROZEN and doc["settings"]["floors"] == ["Kat_1", "Kat_2"]
        assert doc["settings"]["bootstrap_b"] == 10000 and doc["settings"]["bootstrap_seed"] == 0
        for v in VARIANTS:
            r1, r2 = doc["variants"][v]["readings"]["E2_C1"], doc["variants"][v]["readings"]["E2_C2"]
            assert r1["verdict"] == "holds" and r1["point_rule_met"] and r1["interval_rule_met"], r1
            assert r1["ci95"][0] > 0 and r1["difference"] > 0
            assert r2["verdict"] == "does not hold" and r2["point_rule_met"] and not r2["interval_rule_met"], r2
            assert r2["difference"] > 0 and r2["ci95"][0] == 0.0
        assert doc["readings"] == {"E2_C1": "holds", "E2_C2": "does not hold",
                                   "sensitivity_zero": {"E2_C1": "holds", "E2_C2": "does not hold"},
                                   "noise_and_zero_agree": True}
        assert doc["cross_checks"] == {"status": "not requested"}
        # the same values as the frozen scorer's own runs of each source on its own
        for v in VARIANTS:
            reg = score_file(tree, labels, v, Path(t) / "s" / f"reg_{v}.json", floors=["Kat_1", "Kat_2"])
            assert doc["variants"][v]["models"]["clutter"] == reg["models"]["clutter"]
            for remedy in ("swap", "tight"):
                only = Path(t) / "only" / remedy / v
                for s in (0, 1, 2):
                    write_bytes(only / f"clutter_seed{s}.csv",
                                (tree["P"] / "remedies" / "preds" / remedy / v / f"clutter_seed{s}.csv").read_bytes())
                res = S.score(tree["manifest"], only, labels, tree["tours"], tree["P"] / "models" / "sim_summary.json",
                              variant=v, floors=["Kat_1", "Kat_2"], bootstrap_b=10000, bootstrap_seed=0)
                mine = doc["variants"][v]["models"][f"clutter_{remedy}"]
                for k in ("macro_f1", "macro_f1_exact", "ci95", "per_seed", "per_seed_ci95", "confusion_sum"):
                    assert mine[k] == res["models"]["clutter"][k], (remedy, v, k)
            # both paired intervals equal the ones from separate score.evaluate calls (same draws), and differ from
            # the intervals of deliberately unpaired draws (the remedy's draws in reverse order)
            lab = S.read_labels(labels, 1)
            exp = S.expected_columns(["Kat_1", "Kat_2"])
            table = S.check_tours(S.read_tours(tree["tours"]), ["Kat_1", "Kat_2"], exp)
            crops, _ = S.split_by_status(site.crops[v], table, ["Kat_1", "Kat_2"], exp)
            ms = {}
            for src, folder in (("reg", tree["P"] / "preds" / v), ("swap", Path(t) / "only" / "swap" / v),
                                ("tight", Path(t) / "only" / "tight" / v)):
                runs, _ = S.read_predictions(folder)
                runs = {k: r.preds for k, r in runs.items() if k[0] == "clutter"}
                ms[src] = S.summarize_models(S.evaluate(crops, lab.by_column, runs, ["Kat_1", "Kat_2"], 10000, 0),
                                             {"clutter": (0, 1, 2)})
            swap_draws = ms["swap"].draws["clutter"]
            assert np.ptp(swap_draws) > 0.05 and doc["variants"][v]["models"]["clutter_swap"]["macro_f1"] < 1, v
            for cid, src in (("E2_C1", "swap"), ("E2_C2", "tight")):
                a, b = ms[src].draws["clutter"], ms["reg"].draws["clutter"]
                paired = S.percentile_interval(np.where(np.abs(a - b) < S.SNAP, 0.0, a - b))
                d_un = a[::-1] - b
                unpaired = S.percentile_interval(np.where(np.abs(d_un) < S.SNAP, 0.0, d_un))
                got = doc["variants"][v]["readings"][cid]["ci95"]
                assert got == paired and paired != unpaired, (v, cid, got, paired, unpaired)
                assert doc["variants"][v]["differences"][f"clutter_{src}-clutter"]["value_exact"] == \
                    str(ms[src].exact["clutter"] - ms["reg"].exact["clutter"])
        # never overwrites
        before = out.read_bytes()
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
        assert rc == 1 and "never overwritten" in e and out.read_bytes() == before


def test_confirmatory_remedy_worse_does_not_hold():
    site = Site()
    with tmpdir() as t:
        tree = make_tree(Path(t) / "tree", site, swap_quality=0.2)
        labels = merged_labels(tree, Path(t) / "merged.json")
        out = Path(t) / "conf.json"
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
        assert rc == 0, e
        r = read_json(out)["variants"]["noise"]["readings"]["E2_C1"]
        assert r["verdict"] == "does not hold" and not r["point_rule_met"] and r["difference"] < 0, r


def test_confirmatory_noise_decides_when_the_variants_disagree():
    """The deciding readings are the noise variant's, in both directions; zero is the sensitivity reading."""
    site = Site()
    for quality, want in (({"noise": 0.95, "zero": 0.2}, ("holds", "does not hold")),
                          ({"noise": 0.2, "zero": 0.95}, ("does not hold", "holds"))):
        with tmpdir() as t:
            tree = make_tree(Path(t) / "tree", site, swap_quality=quality)
            labels = merged_labels(tree, Path(t) / "merged.json")
            out = Path(t) / "conf.json"
            rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
            assert rc == 0, e
            doc = read_json(out)
            got = tuple(doc["variants"][v]["readings"]["E2_C1"]["verdict"] for v in VARIANTS)
            assert got == want, (quality, got)
            rd = doc["readings"]
            assert rd["E2_C1"] == want[0] and rd["sensitivity_zero"]["E2_C1"] == want[1], rd
            assert rd["E2_C2"] == rd["sensitivity_zero"]["E2_C2"] == "does not hold", rd
            assert rd["noise_and_zero_agree"] is False, rd
            md = out.with_suffix(".md").read_text(encoding="utf-8")
            assert f"Reading (noise decides): E2-C1 {want[0]};" in md and f"Sensitivity (zero): E2-C1 {want[1]};" in md
            assert f"E2-C1: {want[0]};" in o, o


def test_confirmatory_exact_tie_does_not_hold():
    """A seed-mean difference of exactly 0 meets no point rule (strict, as for H2), even with the interval rule met."""
    site = Site()
    with tmpdir() as t:
        tree = make_tree(Path(t) / "tree", site, swap_quality="registered")
        labels = merged_labels(tree, Path(t) / "merged.json")
        out = Path(t) / "conf.json"
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
        assert rc == 0, e
        doc = read_json(out)
        for v in VARIANTS:
            r = doc["variants"][v]["readings"]["E2_C1"]
            assert r["difference_exact"] == "0" and r["difference"] == 0.0 and r["ci95"] == [0.0, 0.0], r
            assert r["verdict"] == "does not hold" and not r["point_rule_met"] and not r["interval_rule_met"], r
        assert doc["readings"]["E2_C1"] == doc["readings"]["sensitivity_zero"]["E2_C1"] == "does not hold"
    # the registered rule itself (CONF.reading) on score.py's own objects: a tie with an interval above 0 does not hold
    by_column = {(f, c): lab for f in S.FLOORS for c, lab in site.labels[f].items()}
    reg = planted(site, "noise", 0.6, ("tie", "reg"))
    better = {c.crop_id: site.truth(c) for c in site.crops["noise"]}
    for swap, point_met in ((reg, False), (better, True)):
        runs = {**{(m, s): reg for m in ("clutter", "clutter_tight") for s in (0, 1, 2)},
                **{("clutter_swap", s): swap for s in (0, 1, 2)}}
        ev = S.evaluate(site.crops["noise"], by_column, runs, list(S.FLOORS), 2000, 0)
        ms = S.summarize_models(ev, CONF.EXPECTED)
        diffs = S.paired_differences(ms, CONF.PAIRS)
        d = diffs["clutter_swap-clutter"]
        assert (d["value_exact"] == "0") is not point_met and (d["value"] > 0) is point_met, d
        diffs["clutter_swap-clutter"] = dict(d, ci95=[0.01, 0.02])      # the interval rule met in both cases
        r = CONF.reading(ms, diffs, "clutter_swap", "noise")
        assert r["point_rule_met"] is point_met and r["interval_rule_met"] is True, r
        assert r["verdict"] == ("holds" if point_met else "does not hold"), r


def test_confirmatory_nothing_scored_is_not_evaluable():
    site = Site()
    with tmpdir() as t:
        tree = make_tree(Path(t) / "tree", site)
        items = [{"floor": f, "column_id": c, "label": "mixed_unclear", "time": "2026-11-29T18:00:00Z"}
                 for f in S.FLOORS for c in site.cols[f]]
        labels = write_json(Path(t) / "labels.json", {"labeler": "user", "pass": 1, "items": items})
        out = Path(t) / "conf.json"
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
        assert rc == 0, e
        doc = read_json(out)
        assert doc["readings"]["E2_C1"] == "not evaluable" and doc["readings"]["E2_C2"] == "not evaluable"


def test_confirmatory_freeze_checks_refuse_before_parsing():
    site = Site()
    with tmpdir() as t:
        tree = make_tree(Path(t) / "tree", site)
        labels = merged_labels(tree, Path(t) / "merged.json")
        P = tree["P"]

        def refused(why: str):
            out = Path(t) / "c.json"
            rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
            assert rc == 1 and why in e and not out.exists() and not out.with_suffix(".md").exists(), (why, e)

        f = P / "remedies" / "preds" / "tight" / "zero" / "clutter_seed2.csv"
        keep = f.read_bytes()
        f.write_bytes(b"crop_id,model\nchanged after the hash, and unparseable\n")
        refused("differs from its entry")                 # refused on the hash, never parsed
        f.write_bytes(keep)
        lst = P / "freeze" / "remedies_preds.sha256"
        keep_list = lst.read_bytes()
        lst.write_bytes(keep_list + b"0" * 64 + b" *work/out/cmp728/remedies/extra.csv\r\n")
        refused("does not list exactly the entries")
        lst.write_bytes(keep_list)
        s5 = P / "freeze" / "step5_preds.sha256"
        keep5 = s5.read_bytes()
        drop_lines(s5, lambda i, ln: b"work/out/cmp728/preds/noise/clutter_seed1.csv" not in ln)
        assert s5.read_bytes() != keep5
        refused("is not listed in")
        s5.write_bytes(keep5)
        g = P / "preds" / "noise" / "clutter_seed0.csv"
        keep_g = g.read_bytes()
        g.write_bytes(keep_g + b"\n")
        refused("differs from its entry")
        g.write_bytes(keep_g)
        # only the clutter files are parsed: the other registered heads may be unparseable too
        for arm in ("plain", "appearance"):
            (P / "preds" / "noise" / f"{arm}_seed0.csv").write_bytes(GARBAGE)
        out = Path(t) / "ok.json"
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
        assert rc == 0 and out.exists(), e


def test_confirmatory_labels_must_be_user_and_both_floors():
    site = Site()
    with tmpdir() as t:
        tree = make_tree(Path(t) / "tree", site)
        dev = write_json(Path(t) / "dev.json", agent_doc(site))
        only1 = write_json(Path(t) / "only1.json", {"labeler": "user", "pass": 1,
                                                     "items": export_doc("Kat_1", site.labels["Kat_1"], "", "")["items"]})
        for labels, why in ((dev, "not the user's course labels"), (only1, "no column of ['Kat_2']")):
            out = Path(t) / "c.json"
            rc, o, e = call(CONF.main, conf_argv(tree, labels, out))
            assert rc == 1 and why in e and not out.exists(), e


def test_confirmatory_cross_check_with_the_scorer_run():
    site = Site()
    with tmpdir() as t:
        tree = make_tree(Path(t) / "tree", site)
        labels = merged_labels(tree, Path(t) / "merged.json")
        checks = []
        for v in VARIANTS:
            path = Path(t) / "scores" / f"final_kat12_{v}.json"
            score_file(tree, labels, v, path, floors=["Kat_1", "Kat_2"])
            checks.append(f"{v}={path}")
        out = Path(t) / "c.json"
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out, checks))
        assert rc == 0, e
        cc = read_json(out)["cross_checks"]
        assert cc["noise"]["equal"] and cc["zero"]["equal"]
        # a changed number in the scorer's file refuses
        p = Path(t) / "scores" / "final_kat12_zero.json"
        doc = read_json(p)
        doc["models"]["clutter"]["ci95"][0] += 1e-9
        write_json(p, doc)
        out2 = Path(t) / "c2.json"
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out2, checks))
        assert rc == 1 and "clutter ci95 differs" in e and not out2.exists(), e
        # a scorer run of one floor only refuses
        p1 = Path(t) / "scores" / "kat1_noise.json"
        score_file(tree, labels, "noise", p1, floors=["Kat_1"])
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out2, [f"noise={p1}"]))
        assert rc == 1 and "floors, B or seed differ" in e, e
        rc, o, e = call(CONF.main, conf_argv(tree, labels, out2, ["both=x.json"]))
        assert rc == 1 and "VARIANT=PATH" in e
        # the identity checks alone: runs that give the same clutter numbers and scored columns, made with other
        # (byte-different, equivalent) labels, manifest, tours or clutter files, refuse with that one problem
        alt = Path(t) / "alt"
        reg_noise = read_json(Path(t) / "scores" / "final_kat12_noise.json")

        def only_problem(path: Path, problem: str) -> None:
            rc, o, e = call(CONF.main, conf_argv(tree, labels, out2, [f"noise={path}"]))
            assert rc == 1 and not out2.exists() and e.rstrip().endswith(f": {problem}"), (problem, e)

        def alt_run(name: str, manifest=None, preds=None, labels_file=None, tours=None) -> Path:
            res = S.score(manifest or tree["manifest"], preds or tree["P"] / "preds" / "noise", labels_file or labels,
                          tours or tree["tours"], tree["P"] / "models" / "sim_summary.json", variant="noise",
                          floors=TWO, bootstrap_b=10000, bootstrap_seed=0)
            assert json.loads(json.dumps(res["models"]["clutter"])) == reg_noise["models"]["clutter"], name
            assert res["data"]["scored_column_table"] == reg_noise["data"]["scored_column_table"], name
            S.write_outputs(res, alt / "scores" / f"{name}.json")
            return alt / "scores" / f"{name}.json"

        eq_labels = write_bytes(alt / "labels.json", (json.dumps(read_json(labels), indent=2) + "\n").encode("utf-8"))
        only_problem(alt_run("labels", labels_file=eq_labels), "its labels_pass1 input is another file")
        eq_manifest = write_bytes(alt / "manifest.csv", manifest_csv(site).replace(b"\n", b"\r\n"))
        only_problem(alt_run("manifest", manifest=eq_manifest), "its manifest input is another file")
        eq_tours = write_bytes(alt / "tours.json", json.dumps(tours_doc(site)).encode("utf-8"))
        only_problem(alt_run("tours", tours=eq_tours), "its tours input is another file")
        eq_preds = alt / "preds"
        shutil.copytree(tree["P"] / "preds" / "noise", eq_preds)
        rows = (eq_preds / "clutter_seed0.csv").read_bytes().split(b"\n")          # header, data rows, b""
        (eq_preds / "clutter_seed0.csv").write_bytes(b"\n".join([rows[0]] + rows[1:-1][::-1] + [b""]))
        only_problem(alt_run("clutter", preds=eq_preds), "its clutter seed 0 predictions are another file")
        # other scored columns (a planted change of the scorer's file, its clutter entry kept) refuse
        doc = json.loads(json.dumps(reg_noise))
        doc["data"]["scored_column_table"][0][2] += 1
        only_problem(write_json(alt / "scores" / "columns.json", doc), "its scored columns differ")


# ------------------------------------------------------------------------------------------------ label source
def test_label_source_kat1_equals_label_source_kat1_py():
    site = Site()
    with tmpdir() as t:
        base = Path(t).resolve()
        tree = make_tree(base / "tree", site, script="bytes")
        ul1, dl = tree["ul1"], tree["dl"]
        scored = base / "tree" / W / "scores" / "final_kat1_noise.json"
        score_file(tree, ul1, "noise", scored, floors=["Kat_1"])
        saved = (LS1.UL, LS1.DL, LS1.SCORED, LS1.ROOT, LSG.ROOT)
        try:
            LS1.UL, LS1.DL, LS1.SCORED, LS1.ROOT = ul1, dl, scored, base / "tree"
            LSG.ROOT = base / "tree"
            out1, out2 = base / "a.json", base / "b.json"
            rc1, _, e1 = call(LS1.main, ["--out", str(out1)])
            rc2, _, e2 = call(LSG.main, ["--floors", "Kat_1", "--user-labels", str(ul1), "--agent-labels", str(dl),
                                         "--scored", str(scored), "--out", str(out2)])
        finally:
            LS1.UL, LS1.DL, LS1.SCORED, LS1.ROOT, LSG.ROOT = saved
        assert rc1 == 0 and rc2 == 0, (e1, e2)
        a, b = read_json(out1), read_json(out2)
        assert list(a) == list(b)[:len(a)], (list(a), list(b))
        for k in LSG.SHARED_KEYS:
            assert json.dumps(a[k], indent=1, ensure_ascii=False) == json.dumps(b[k], indent=1, ensure_ascii=False), k
        assert a["script_sha256"] != b["script_sha256"] and b["floors"] == ["Kat_1"]
        assert b["per_floor"]["Kat_1"]["all_user_columns"] == b["all_user_columns"]
        assert b["agent_columns_not_in_user_file"] == 1 and b["show_to_user"] is False


def test_label_source_kat2_tallies():
    site = Site()
    with tmpdir() as t:
        base = Path(t).resolve()
        tree = make_tree(base / "tree", site, script="bytes")
        labels = merged_labels(tree, base / "merged.json")
        scored = base / "final_kat2_noise.json"
        res = score_file(tree, labels, "noise", scored, floors=["Kat_2"])
        out = base / "ls.json"
        rc, _, e = call(LSG.main, ["--floors", "Kat_2", "--user-labels", str(labels), "--agent-labels",
                                   str(tree["dl"]), "--scored", str(scored), "--out", str(out)])
        assert rc == 0, e
        doc = read_json(out)
        user = site.labels["Kat_2"]
        agent = {it["column_id"]: it["label"] for it in agent_doc(site)["items"] if it["floor"] == "Kat_2"}
        cols = sorted(user)
        agree = sum(agent.get(c) == user[c] for c in cols)
        assert doc["all_user_columns"]["n_columns"] == len(cols) and doc["all_user_columns"]["agreement"] == agree
        assert doc["all_user_columns"]["agreement_share"] == agree / len(cols)
        scored_cols = [c for f, c, _ in res["data"]["scored_column_table"]]
        assert scored_cols == sorted(c for c in cols if user[c] in CLASSES)
        assert doc["scored_columns"]["n_columns"] == len(scored_cols)
        assert doc["scored_columns"]["agreement"] == sum(agent.get(c) == user[c] for c in scored_cols)
        counts = {}
        for c in cols:
            counts[agent.get(c, "no_agent_label")] = counts.get(agent.get(c, "no_agent_label"), 0) + 1
        assert doc["all_user_columns"]["agent_label_counts"] == dict(sorted(counts.items()))
        assert doc["agent_columns_not_in_user_file"] == 1 and doc["floors"] == ["Kat_2"]
        assert sum(doc["user_labels"]["label_counts"].values()) == len(cols)
        assert doc["scored"]["sha256"] == sha(scored) and doc["user_labels"]["sha256"] == sha(labels)
        # refusals
        cases = [(["--floors", "Kat_3"], "distinct names"), (["--floors", "Kat_2", "Kat_2"], "distinct names"),
                 (["--floors", "Kat_1"], "not all of"), ]
        for extra, why in cases:
            rc, _, e = call(LSG.main, extra + ["--user-labels", str(labels), "--agent-labels", str(tree["dl"]),
                                               "--scored", str(scored), "--out", str(base / "x.json")])
            assert rc == 1 and why in e, (extra, e)
        rc, _, e = call(LSG.main, ["--floors", "Kat_2", "--user-labels", str(labels), "--agent-labels", str(labels),
                                   "--scored", str(scored), "--out", str(base / "x.json")])
        assert rc == 1 and "expected the development agent labels" in e
        rc, _, e = call(LSG.main, ["--floors", "Kat_2", "--user-labels", str(tree["dl"]), "--agent-labels",
                                   str(tree["dl"]), "--scored", str(scored), "--out", str(base / "x.json")])
        assert rc == 1 and "development file" in e
        rc, _, e = call(LSG.main, ["--floors", "Kat_2", "--user-labels", str(tree["ul2"]), "--agent-labels",
                                   str(tree["dl"]), "--scored", str(scored), "--out", str(base / "x.json")])
        assert rc == 1 and "not scored with the user labels given" in e
        rc, _, e = call(LSG.main, ["--floors", "Kat_2", "--user-labels", str(labels), "--agent-labels",
                                   str(tree["dl"]), "--scored", str(scored), "--out", str(out)])
        assert rc == 1 and "never overwritten" in e and not (base / "x.json").exists()


# ------------------------------------------------------------------------------------------------ run script
def test_run_script_bash_syntax():
    p = subprocess.run([BASH, "-n", RUN_SCRIPT.as_posix()], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def _assert_stopped(base: Path, rc: int, err: str, stamps: str, why: str) -> None:
    stop_lines = [ln for ln in stamps.splitlines() if ln.startswith("STOP ")]
    assert rc == 1 and len(stop_lines) == 1 and why in stop_lines[0] and why in err, (rc, err, stamps[-800:])
    assert "\nbegin " not in stamps and "merge_user_labels exit" not in stamps
    P = base / W
    assert not (P / "labels" / "user_kat12").exists() and not (P / "scores").exists() and not (P / "analysis").exists()


def test_run_script_guards_byte_copy():
    site = Site()
    with tmpdir() as t:
        proto = make_tree(Path(t) / "proto", site, script="bytes")
        assert proto["run"].read_bytes() == RUN_SCRIPT.read_bytes()

        def fresh(name: str) -> Path:
            base = Path(t) / name
            shutil.copytree(proto["base"], base)
            return base

        base = fresh("mis")                               # short folder names: Windows paths stay under MAX_PATH
        f = base / W / "preds" / "zero" / "plain_seed1.csv"
        f.write_bytes(f.read_bytes() + b"\n")
        _assert_stopped(base, *run_bash(base), "freeze check step5_preds failed")
        base = fresh("lab")
        f = base / W / "labels" / "user_kat2" / "user_labels_pass1.json"
        f.write_bytes(f.read_bytes().replace(b'"formwork"', b'"concrete"', 1))
        _assert_stopped(base, *run_bash(base), "freeze check user_labels_kat2 failed")
        base = fresh("scr")
        f = base / "scripts" / "cmp728" / "score.py"
        f.write_bytes(f.read_bytes() + b"# changed\n")
        _assert_stopped(base, *run_bash(base), "score.py is not the frozen scorer")
        base = fresh("st1")
        f = base / "scripts" / "cmp728" / "site_geom.py"
        f.write_bytes(f.read_bytes() + b"# changed\n")
        _assert_stopped(base, *run_bash(base), "freeze check step1_code (the files this run uses) failed")
        base = fresh("tou")                               # intact tree: the byte copy stops at the registered hash
        _assert_stopped(base, *run_bash(base), "is not the registered tours file (D27)")


def test_run_script_guards_every_freeze_list():
    """Each of the 13 lists: deleting it stops the run; so does a change of one file it lists, re-hashed in every other
    freeze list that lists it, so that only this list's own check can see the change."""
    site = Site()
    with tmpdir() as t:
        proto = make_tree(Path(t) / "proto", site, script="bytes")
        fz = proto["P"] / "freeze"
        assert sorted(FREEZE_LISTS + ("step1_code",)) == sorted(p.stem for p in fz.glob("*.sha256"))
        for i, name in enumerate(FREEZE_LISTS):
            base = Path(t) / f"d{i}"
            shutil.copytree(proto["base"], base)
            (base / W / "freeze" / f"{name}.sha256").unlink()
            _assert_stopped(base, *run_bash(base), f"freeze list {name}.sha256 is missing")
            shutil.rmtree(base)
            base = Path(t) / f"c{i}"
            shutil.copytree(proto["base"], base)
            target = listed_paths(base / W / "freeze" / f"{name}.sha256")[0]
            f = base / target
            f.write_bytes(f.read_bytes() + b"\n")
            rehash_elsewhere(base, target, skip=name)
            _assert_stopped(base, *run_bash(base), f"freeze check {name} failed")
            shutil.rmtree(base)


def test_run_script_guards_e2e_copy():
    site = Site()
    with tmpdir() as t:
        proto = make_tree(Path(t) / "proto", site, script="e2e", pass2=False)
        diff = [i for i, (a, b) in enumerate(zip(proto["run"].read_bytes().split(b"\n"),
                                                 RUN_SCRIPT.read_bytes().split(b"\n"))) if a != b]
        assert len(diff) == 2

        def fresh(name: str) -> Path:
            base = Path(t) / name
            shutil.copytree(proto["base"], base)
            return base

        # every registered output, when it exists, stops the run before the merge (one file at a time; the score
        # files alternate between their .json and their .md)
        base = fresh("ex")
        outputs = [f"scores/{pattern.format(v=v)}.{('json', 'md')[i % 2]}"
                   for i, (v, pattern) in enumerate((v, p) for v in VARIANTS for p in SCORE_RUNS)]
        outputs += [f"analysis/{n}" for n in ("label_source_kat2.json", "kat2_confirmatory.json", "kat2_confirmatory.md",
                                              "final_kat2_summary.json", "final_kat2_summary.md")]
        assert len(outputs) == 27
        for name in outputs:
            f = write_bytes(base / W / name, b"an earlier result\n")
            rc, err, stamps = run_bash(base)
            stop_lines = [ln for ln in stamps.splitlines() if ln.startswith("STOP ")]
            assert rc == 1 and len(stop_lines) == 1 and f"{W.as_posix()}/{name} exists" in stop_lines[0], (name, stamps)
            assert "\nbegin " not in stamps and "merge_user_labels exit" not in stamps, name
            f.unlink()
            (base / W / "logs" / "final_kat2.stamps").unlink()
        base = fresh("p2")                                # the retest export exists but is not frozen
        write_json(base / W / "labels" / "user_kat2" / "user_labels_pass2.json", {"labeler": "user", "pass": 2, "items": []})
        _assert_stopped(base, *run_bash(base), "exists but freeze/user_labels_kat2.sha256 does not list it")
        base = fresh("kit")                               # a kit file is not in its list
        drop_lines(base / W / "freeze" / "kat2_kit_code.sha256", lambda i, ln: b"label_source.py" not in ln)
        _assert_stopped(base, *run_bash(base), "freeze/kat2_kit_code.sha256 does not list scripts/cmp728/label_source.py")
        base = fresh("rl")                                # drops one entry: the list's own file check still passes
        drop_lines(base / W / "freeze" / "remedies_preds.sha256", lambda i, ln: i != 1)
        _assert_stopped(base, *run_bash(base), "freeze/remedies_preds.sha256 does not copy the entries")
        base = fresh("rlc")                               # a consistent change of both remedy lists: the stamped hash
        for name in ("remedies/preds.sha256", "freeze/remedies_preds.sha256"):
            drop_lines(base / W / name, lambda i, ln: i != 1)
        _assert_stopped(base, *run_bash(base), "remedies/preds.sha256 is not the list stamped before E2's analysis (D79)")


_E2E: dict = {}


def e2e(pass2: bool) -> dict:
    """Run the run script end to end in a synthetic tree once per pass-2 setting (cached for the summary tests)."""
    if pass2 in _E2E:
        return _E2E[pass2]
    holder = tmpdir()
    base = Path(holder.name) / "tree"
    tree = make_tree(base, Site(), script="e2e", pass2=pass2)
    t0 = time.time()
    rc, err, stamps = run_bash(base)
    tree.update(rc=rc, err=err, stamps=stamps, holder=holder, seconds=time.time() - t0)
    _E2E[pass2] = tree
    return tree


def check_score_inputs(tree: dict) -> int:
    """Every score file of the run was made with the intended prediction and twin folders, labels, floors, variant, B
    and seed (SCORE_RUNS); returns the number of files checked."""
    P, n = tree["P"], 0
    merged = P / "labels" / "user_kat12" / "user_labels_pass1.json"
    for v in VARIANTS:
        for pattern, (pdir, tdir, lab, floors) in SCORE_RUNS.items():
            name = pattern.format(v=v)
            doc = read_json(P / "scores" / f"{name}.json")
            st = doc["settings"]
            assert doc["variant"] == v and st["variant"] == v and st["floors"] == floors, name
            assert (st["bootstrap_b"], st["bootstrap_seed"]) == (10000, 0), name
            assert st["source"] == {"bootstrap_b": "argument", "bootstrap_seed": "argument", "floors": "argument"}, name
            roles = {e["role"]: e for e in doc["inputs"]}
            for prefix, folder in (("predictions", pdir), ("twin_predictions", tdir)):
                got = sorted(e["path"] for r, e in roles.items() if r.startswith(prefix + ":"))
                want = [] if folder is None else sorted(f"{W.as_posix()}/{folder}/{v}/{p.name}"
                                                        for p in (P / folder / v).glob("*.csv"))
                assert got == want and (folder is None or len(want) == 10), (name, prefix, got[:2], want[:2])
                assert all(roles[f"{prefix}:{Path(p).name}"]["sha256"] == sha(tree["base"] / p) for p in got), name
            labels = merged if lab == "merged" else tree["dl"]
            assert roles["labels_pass1"]["sha256"] == sha(labels) and doc["development_only"] is (lab == "dev"), name
            with_p2 = tree["p2"] is not None and pattern == "final_kat12_{v}"
            assert ("labels_pass2" in roles) is with_p2, name
            if with_p2:
                assert roles["labels_pass2"]["sha256"] == sha(tree["p2"]), name
            for role, f in (("manifest", tree["manifest"]), ("tours", tree["tours"]),
                            ("sim_summary", P / "models" / "sim_summary.json")):
                assert roles[role]["sha256"] == sha(f), (name, role)
            n += 1
    return n


def test_run_script_end_to_end_with_retest():
    tree = e2e(True)
    assert tree["rc"] == 0, (tree["err"], tree["stamps"][-3000:])
    st = tree["stamps"]
    assert "end failures=0" in st and "merge_user_labels exit=0" in st and "pass 2: work/out/cmp728/labels" in st
    names = [pattern.format(v=v) for v in VARIANTS for pattern in SCORE_RUNS]
    assert len(names) == 22
    for n in names:
        assert f"{n} exit=0" in st, n
        assert (tree["P"] / "scores" / f"{n}.json").exists() and (tree["P"] / "scores" / f"{n}.md").exists()
    assert sorted(p.stem for p in (tree["P"] / "scores").glob("*.json")) == sorted(names)
    assert check_score_inputs(tree) == 22
    # the hold-back markers: score.py writes no show_to_user field, so devkat2 is marked by development_only and the
    # DEVELOPMENT tag; the label-source file by show_to_user false
    for v in VARIANTS:
        dk = read_json(tree["P"] / "scores" / f"devkat2_{v}.json")
        assert dk["development_only"] is True and dk["label_source"]["tag"] == S.DEV_TAG and "show_to_user" not in dk
        assert dk["what"].startswith(S.DEV_TAG)
    for n in ("label_source_kat2 exit=0", "kat2_confirmatory exit=0", "final_kat2_summary exit=0"):
        assert n in st, n
    P = tree["P"]
    merged = P / "labels" / "user_kat12" / "user_labels_pass1.json"
    assert S.read_labels(merged, 1).n_items == 2 * N_COL
    reg = read_json(P / "scores" / "final_kat12_noise.json")
    assert reg["settings"]["floors"] == ["Kat_1", "Kat_2"] and reg["settings"]["bootstrap_b"] == 10000
    assert reg["settings"]["source"]["bootstrap_b"] == "argument" and reg["settings"]["source"]["bootstrap_seed"] == "argument"
    assert reg["agreement"]["status"] == "evaluated" and reg["secondary"]["twin_fidelity"]["status"] == "evaluated"
    assert read_json(P / "scores" / "final_kat2_noise.json")["settings"]["floors"] == ["Kat_2"]
    assert read_json(P / "scores" / "devkat2_noise.json")["development_only"] is True
    assert read_json(P / "scores" / "final_kat12_restricted_zero.json")["agreement"]["status"] == "not evaluable"
    conf = read_json(P / "analysis" / "kat2_confirmatory.json")
    assert conf["readings"]["E2_C1"] == "holds" and conf["readings"]["E2_C2"] == "does not hold"
    assert conf["cross_checks"]["noise"]["equal"] and conf["cross_checks"]["zero"]["equal"]
    ls = read_json(P / "analysis" / "label_source_kat2.json")
    assert ls["floors"] == ["Kat_2"] and ls["show_to_user"] is False
    # a second run refuses: every output exists
    rc, err, stamps = run_bash(tree["base"])
    assert rc == 1 and "exists; a registered output is never overwritten" in err


def test_run_script_end_to_end_without_retest():
    tree = e2e(False)
    assert tree["rc"] == 0, (tree["err"], tree["stamps"][-3000:])
    assert "pass 2: no retest export" in tree["stamps"] and "end failures=0" in tree["stamps"]
    reg = read_json(tree["P"] / "scores" / "final_kat12_noise.json")
    assert reg["agreement"]["status"] == "not evaluable"
    assert not any(e["role"] == "labels_pass2" for e in reg["inputs"])
    assert check_score_inputs(tree) == 22
    summ = read_json(tree["P"] / "analysis" / "final_kat2_summary.json")
    assert summ["agreement"]["status"] == "not evaluable" and summ["labels"]["pass2_sha256"] is None


# ------------------------------------------------------------------------------------------------ summary
def test_summary_copies_the_scorer_numbers():
    tree = e2e(True)
    assert tree["rc"] == 0, tree["err"]
    P = tree["P"]
    doc = read_json(P / "analysis" / "final_kat2_summary.json")
    assert doc["markdown"]["sha256"] == sha(P / "analysis" / "final_kat2_summary.md")
    keys = {"two_floors_registered": "final_kat12_{v}.json", "two_floors_restricted": "final_kat12_restricted_{v}.json",
            "kat2_registered": "final_kat2_{v}.json", "kat2_restricted": "final_kat2_restricted_{v}.json"}
    n = 0
    for key, pattern in keys.items():
        for v in VARIANTS:
            src = read_json(P / "scores" / pattern.format(v=v))
            a = doc["analyses"][key][v]
            assert a["file"]["sha256"] == sha(P / "scores" / pattern.format(v=v))
            for name, m in src["models"].items():
                for k in SUM.MODEL_KEYS:
                    if k in m:
                        assert a["models"][name][k] == m[k], (key, v, name, k)
                        n += 1
                cell = doc["macro_f1"][name][key][v]
                assert cell["macro_f1"] == m.get("macro_f1") and cell["ci95"] == m.get("ci95")
            assert a["differences"] == src["differences"] and a["hypotheses"] == src["hypotheses"]
            assert a["sim_to_real"] == src["sim_to_real"] and a["coverage"] == src["secondary"]["coverage"]
            assert a["agreement"] == src["agreement"] and a["warnings"] == src["warnings"]
            for name, rec in src["secondary"]["floor_progress_error"]["models"].items():
                assert a["floor_progress_error"]["models"][name]["all_floors"] == rec["all_floors"]
            assert a["data"]["n_scored_columns"] == src["data"]["n_scored_columns"]
            assert "scored_column_table" not in a["data"]
    assert n > 100
    for v in VARIANTS:
        assert doc["hypotheses"]["registered_two_floors"][v] == read_json(P / "scores" / f"final_kat12_{v}.json")["hypotheses"]
        for table, stem in (("twin_fidelity_two_floors", "final_kat12"), ("twin_fidelity_kat2", "final_kat2")):
            for tw in TWIN_DIRS:
                name = f"{stem}_{v}.json" if tw == "v1" else f"{stem}_twin_{tw}_{v}.json"
                src = read_json(P / "scores" / name)["secondary"]["twin_fidelity"]
                got = doc[table][v][tw]
                assert src["status"] == "evaluated" and got["file"].endswith(name), (table, v, tw)
                assert got["real_minus_twin"] == src["real_minus_twin"] and got["viewpoints"] == src["viewpoints"], \
                    (table, v, tw)
                assert got["models"] == src["models"] and got["data"] == src["data"], (table, v, tw)
                n += 1
    assert n > 116
    conf = read_json(P / "analysis" / "kat2_confirmatory.json")
    assert doc["confirmatory"]["readings"] == conf["readings"]
    for v in VARIANTS:
        assert doc["confirmatory"]["variants"][v]["readings"] == conf["variants"][v]["readings"]
    reg = read_json(P / "scores" / "final_kat12_noise.json")
    assert {k: v for k, v in doc["agreement"].items() if k != "source"} == reg["agreement"]
    assert doc["agreement"]["status"] == "evaluated"
    assert doc["labels"]["sha256"] == sha(P / "labels" / "user_kat12" / "user_labels_pass1.json")
    assert doc["labels"]["pass2_sha256"] == sha(P / "labels" / "user_kat2" / "user_labels_pass2.json")
    assert "devkat2" in doc["not_copied"] and not any("devkat2" in k for k in doc["score_files"])
    md = (P / "analysis" / "final_kat2_summary.md").read_text(encoding="utf-8")
    assert "## Macro-F1" in md and "E2-C1" in md and "## Confusion matrices" in md
    assert "## Twin fidelity on Kat_2 alone (descriptive)" in md


def test_summary_states_the_twin_limitations_and_the_hold_back_markers():
    """D32 (c): Section 13 items 3 and 4 next to every twin number, per twin version (item 3: v1 only; item 4: v1, v1f
    and v1f_s2; v2 removes both); the hold-back markers it names are those of the devkat2 and label-source files."""
    tree = e2e(True)
    assert tree["rc"] == 0, tree["err"]
    P = tree["P"]
    doc = read_json(P / "analysis" / "final_kat2_summary.json")
    item3, item4 = "exactly 1.00 s from a selected test frame", "full SfM model"
    assert {tw: lim["section_13_items"] for tw, lim in doc["twin_limitations"].items()} == TWIN_ITEMS
    for tw, items in TWIN_ITEMS.items():
        text = " ".join(doc["twin_limitations"][tw]["text"])
        assert ((item3 in text) is (3 in items)) and ((item4 in text) is (4 in items)), (tw, text)
    assert "Section 17" in " ".join(doc["twin_limitations"]["v2"]["text"])
    for table in ("twin_fidelity_two_floors", "twin_fidelity_kat2"):
        for v in VARIANTS:
            assert sorted(doc[table][v]) == sorted(TWIN_ITEMS), (table, v)
            for tw, entry in doc[table][v].items():
                assert entry["limitations"] == doc["twin_limitations"][tw], (table, v, tw)
    twin_keys = {"two_floors_registered": "v1", "kat2_registered": "v1", "two_floors_restricted": None,
                 "kat2_restricted": None, **{f"{p}_twin_{tw}": tw for p in ("two_floors", "kat2")
                                             for tw in ("v2", "v1f", "v1f_s2")}}
    for key, tw in twin_keys.items():
        for v in VARIANTS:
            a = (doc["analyses"] if key in doc["analyses"] else doc["twin_files"])[key][v]
            assert a["twin_version"] == tw and a["twin_limitations"] == (doc["twin_limitations"][tw] if tw else None)
    note = next(n for n in doc["notes"] if n.startswith("Twin numbers"))
    assert item3 in note and item4 in note and "v1 only" in note and "v1, v1f and v1f_s2" in note and "v2" in note
    md = (P / "analysis" / "final_kat2_summary.md").read_text(encoding="utf-8")
    short = {"v1": "items 3, 4", "v2": "neither (residual, Section 17)", "v1f": "item 4", "v1f_s2": "item 4"}
    rows = [ln for ln in md.splitlines() if ln.startswith("| ") and ln.split(" | ")[0][2:] in short]
    assert len(rows) == 16, rows                              # 4 twins x 2 variants x (both floors, Kat_2 alone)
    for ln in rows:
        assert ln.endswith(f"| {short[ln.split(' | ')[0][2:]]} |"), ln
    assert item3 in md and item4 in md
    # the hold-back markers it names are those of the files
    head, rest = doc["not_copied"]["markers"].split(": ", 1)
    devkat2, label_source = rest.split("; ")
    assert head == "the frozen scorer writes no show_to_user field", head
    assert devkat2.startswith("scores/devkat2_<v>.json carry development_only true") and f"'{S.DEV_TAG}'" in devkat2
    assert "show_to_user" not in devkat2 and label_source == "analysis/label_source_kat2.json carries show_to_user false"
    for v in VARIANTS:
        dk = read_json(P / "scores" / f"devkat2_{v}.json")
        assert dk["development_only"] is True and dk["label_source"]["tag"] == S.DEV_TAG and "show_to_user" not in dk
    assert read_json(P / "analysis" / "label_source_kat2.json")["show_to_user"] is False


def _summary_case(tree: dict, d: Path, edit=None, labels=None, confirmatory=None) -> tuple[int, str, Path]:
    scores = d / "scores"
    shutil.copytree(tree["P"] / "scores", scores)
    conf = d / "conf.json"
    shutil.copyfile(confirmatory or tree["P"] / "analysis" / "kat2_confirmatory.json", conf)
    if edit:
        edit(scores, conf)
    out = d / "summary.json"
    rc, o, e = call(SUM.main, ["--scores-dir", str(scores), "--confirmatory", str(conf), "--labels",
                               str(labels or tree["P"] / "labels" / "user_kat12" / "user_labels_pass1.json"),
                               "--out", str(out)])
    return rc, e, out


def test_summary_copies_a_planted_value_and_refuses():
    tree = e2e(True)
    assert tree["rc"] == 0, tree["err"]

    def plant(scores, conf):
        p = scores / "final_kat2_zero.json"
        doc = read_json(p)
        doc["models"]["plain"]["macro_f1"] = 0.123456789
        write_json(p, doc)
    with tmpdir() as t:
        rc, e, out = _summary_case(tree, Path(t), plant)
        assert rc == 0, e
        assert read_json(out)["macro_f1"]["plain"]["kat2_registered"]["zero"]["macro_f1"] == 0.123456789

    def edit_file(name, fn):
        def edit(scores, conf):
            p = conf if name == "conf" else scores / name
            doc = read_json(p)
            fn(doc)
            write_json(p, doc)
        return edit

    cases = [
        (edit_file("final_kat12_noise.json", lambda d: d.update(development_only=True)), "not a course"),
        (edit_file("final_kat12_restricted_zero.json", lambda d: d["settings"].update(floors=["Kat_2"])), "floors"),
        (edit_file("final_kat2_noise.json", lambda d: d["settings"].update(bootstrap_b=200)), "B or the bootstrap"),
        (edit_file("final_kat12_twin_v1f_noise.json", lambda d: d.update(script_sha256="0" * 64)), "frozen scorer"),
        (edit_file("final_kat12_zero.json", lambda d: d.update(variant="noise")), "not variant zero"),
        (edit_file("final_kat12_zero.json", lambda d: d["agreement"].update(n_columns=99)), "agreement"),
        (edit_file("conf", lambda d: d["labels"].update(sha256="0" * 64)), "another labels file"),
        (edit_file("conf", lambda d: d["variants"]["zero"]["models"]["clutter"].update(macro_f1_exact="1/3")),
         "registered clutter seed mean (zero)"),
        (lambda scores, conf: (scores / "final_kat12_twin_v2_zero.json").unlink(), "is missing"),
        (lambda scores, conf: (scores / "final_kat2_twin_v1f_s2_noise.json").unlink(), "is missing"),
        (edit_file("final_kat2_twin_v2_zero.json", lambda d: d["settings"].update(floors=["Kat_1", "Kat_2"])),
         "floors"),
    ]
    for edit, why in cases:
        with tmpdir() as t:
            rc, e, out = _summary_case(tree, Path(t), edit)
            assert rc == 1 and why in e and not out.exists() and not out.with_suffix(".md").exists(), (why, e)
    with tmpdir() as t:
        rc, e, out = _summary_case(tree, Path(t), labels=tree["ul2"])
        assert rc == 1 and "another pass-1 labels file" in e
    with tmpdir() as t:
        d = Path(t)
        write_bytes(d / "summary.md", b"old\n")
        rc, e, out = _summary_case(tree, d)
        assert rc == 1 and "never overwritten" in e and not out.exists()


# ------------------------------------------------------------------------------------------------ runner
TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
ORDER = ["test_merge", "test_confirmatory", "test_label_source", "test_run_script_bash", "test_run_script_guards",
         "test_run_script_end", "test_summary"]


def main(argv=None) -> int:
    global TMP_ROOT, BASH
    ap = argparse.ArgumentParser(description="Tests of the Kat_2 scoring kit on synthetic data.")
    ap.add_argument("--tmp-root", help="folder for the throwaway test folders (default: the system temp folder)")
    ap.add_argument("--bash", help="the bash to run run_final_kat2.sh with (default: Git for Windows' bash, else PATH)")
    ap.add_argument("-k", help="run only the tests whose name contains this text")
    args = ap.parse_args(argv)
    TMP_ROOT = args.tmp_root
    if TMP_ROOT:
        Path(TMP_ROOT).mkdir(parents=True, exist_ok=True)
    git_bash = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
    BASH = args.bash or (str(git_bash) if git_bash.exists() else shutil.which("bash"))
    if not BASH:
        print("no bash found (give --bash)")
        return 1
    tests = sorted(TESTS, key=lambda f: next((i for i, p in enumerate(ORDER) if f.__name__.startswith(p)), 99))
    if args.k:
        tests = [f for f in tests if args.k in f.__name__]
    failed = 0
    t_all = time.time()
    for fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.time() - t0:.1f} s)")
        except Exception:                                  # noqa: BLE001  (report every failure, then go on)
            failed += 1
            print(f"FAIL {fn.__name__} ({time.time() - t0:.1f} s)")
            traceback.print_exc()
    for tree in _E2E.values():
        tree["holder"].cleanup()
    print(f"{len(tests) - failed} of {len(tests)} tests passed ({time.time() - t_all:.1f} s)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
