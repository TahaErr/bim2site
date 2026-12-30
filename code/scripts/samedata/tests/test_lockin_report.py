"""Tests of scripts/samedata/lockin_report.py (the Turkish results page), on synthetic inputs only.

CPU, seconds. Every input is a small synthetic JSON (with the real files' keys) or a generated 1 x 1 PNG under
pytest's tmp_path; no real result, label or image is read. The synthetic files carry the internal codes on purpose
(arm keys, test-set and clip names, element IDs, crop codes) so that the page is shown to keep them out.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import struct
import sys
import zlib

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lockin_report as LR  # noqa: E402

# the brief's forbidden tokens: clip names, crop codes, test-set names, arm keys, en and em dashes
FORBIDDEN = re.compile(r"S2K|T\d{4}|bim_s|isaac_|_nosite|[\u2013\u2014]")
TESTS = ["bim_s1", "bim_s2", "bim_s3"]
ARMS = ["isaac_varied", "isaac_varied_nosite", "browser", "sim25d_nosite"]
GUID = "0abcdefghijklmnopqrstu"


# ------------------------------------------------------------------------------------------------ helpers
def tiny_png() -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff")) + chunk(b"IEND", b""))


def put(root, rel: str, obj, mtime: float | None = None) -> str:
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = obj if isinstance(obj, bytes) else json.dumps(obj, indent=1, ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def per_storey(acc):
    return {t: {"n": 10, "accuracy": a, "balanced_accuracy": a} for t, a in zip(TESTS, acc)}


def scores_doc(best=0.9597):
    models = []
    for fam in ("dino", "jepa", "vlm"):
        for i, arm in enumerate(ARMS):
            b = best if (fam, arm) == ("vlm", "isaac_varied") else 0.70 + 0.03 * i
            models.append({"variant": "window", "family": fam, "arm": arm, "storeys": TESTS, "n": 521,
                           "accuracy": b - 0.01, "accuracy_ci": [b - 0.03, b + 0.01], "balanced_accuracy": b,
                           "balanced_accuracy_ci": [b - 0.02, b + 0.015], "macro_f1": b - 0.02,
                           "recall": {"dokulmus": 0.9, "kalipta": 0.8, "filiz": 1.0},
                           "per_storey": per_storey([0.9, 0.7, 1.0])})
    models.append({"variant": "mask", "family": "jepa", "arm": "sim25d_nosite", "n": 521, "accuracy": 0.55,
                   "balanced_accuracy": 0.56, "macro_f1": 0.5, "per_storey": per_storey([0.4, 0.5, 0.9])})
    return {"format": "realtest-score3/1", "tests": TESTS, "classes": ["dokulmus", "kalipta", "filiz"],
            "label_counts": {"bim_s1": {"dokulmus": 181, "kalipta": 0, "filiz": 0, "belirsiz": 0, "hatali": 19},
                             "bim_s2": {"dokulmus": 47, "kalipta": 100, "filiz": 0, "belirsiz": 0, "hatali": 53},
                             "bim_s3": {"dokulmus": 0, "kalipta": 0, "filiz": 193, "belirsiz": 0, "hatali": 7}},
            "scored_crops": 521, "missing_predictions": ["bim_s1_mask\\pred3_vlm_mask.json"], "models": models}


def baselines_doc(with_zs=True):
    zs = [{"kind": "zeroshot", "variant": "window", "family": "zs", "arm": "qwen25vl7b", "model": "qwen2.5vl:7b",
           "n": 521, "accuracy": 0.61, "accuracy_ci": [0.57, 0.65], "balanced_accuracy": 0.58,
           "balanced_accuracy_ci": [0.55, 0.61], "macro_f1": 0.52, "n_invalid": 3, "complete": True,
           "per_storey": per_storey([0.8, 0.3, 0.6]),
           "files": {"bim_s1": {"path": "work/out/samedata/realtest/bim_s1/pred3_zs_qwen25vl7b.json"}}}]
    const = [{"kind": "constant", "variant": "all", "family": "const", "arm": "const_dokulmus", "n": 521,
              "accuracy": 0.4376, "accuracy_ci": [0.3956, 0.4805], "balanced_accuracy": 0.3333,
              "balanced_accuracy_ci": [0.3333, 0.3333], "macro_f1": 0.2029, "n_invalid": 0,
              "per_storey": per_storey([1.0, 0.3197, 0.0])}]
    table = [{"kind": "trained_seed0", "variant": "window", "family": "vlm", "arm": "isaac_varied", "n": 521,
              "accuracy": 0.952, "balanced_accuracy": 0.9597, "balanced_accuracy_ci": [0.9435, 0.9746],
              "macro_f1": 0.943}]
    return {"format": "lockin-baselines/1", "tests": TESTS, "zeroshot": zs if with_zs else [], "constant": const,
            "missing_predictions": [] if with_zs else ["work/out/samedata/realtest/bim_s1/pred3_zs_qwen3vl8b.json"],
            "table": table}


def seeds_doc():
    per = {"0": {"balanced_accuracy": 0.92, "accuracy": 0.9}, "1": {"balanced_accuracy": 0.90, "accuracy": 0.88}}
    return {"format": "lockin-seeds/1", "tests": TESTS,
            "seed_files": {"dino": {"1": ["work/out/samedata/realtest/bim_s1/pred3_dino_seed1.json"]}},
            "families": {"dino": {"seeds": [0, 1], "arms": ["isaac_varied", "browser"],
                                  "mean_balanced_accuracy_per_seed": {"0": 0.86, "1": 0.85}, "mean": 0.855,
                                  "sd": 0.0071, "spearman_between_seeds": {"0-1": 0.8}}},
            "models": [{"family": "dino", "arm": "isaac_varied", "seeds": [0, 1], "per_seed": per,
                        "mean": {"balanced_accuracy": 0.91, "accuracy": 0.89, "macro_f1": 0.88},
                        "sd": {"balanced_accuracy": 0.0141}}]}


def progress_doc(reading="scored", maps=True):
    def pm(var, fam, name, arm, src, acc):
        return {"id": f"{var}/{name}/{arm}", "variant": var, "family": fam, "name": name, "arm": arm,
                "source": src, "files": {"bim_s1": "work/out/samedata/realtest/bim_s1/pred3_dino.json"},
                "per_storey": {t: {"accuracy": acc, "pred": ["dokulmus"]} for t in TESTS},
                "pooled": {"accuracy": acc, "progress_error_pp": 100 * (1 - acc) / 2,
                           "accuracy_ci_boot": [acc - 0.05, min(1.0, acc + 0.04)],
                           "progress_error_ci_boot": [1.0, 9.5]}}
    models = [pm("window", "dino", "dino", "isaac_varied", "scorer", 0.879),
              pm("window", "dino", "dino", "browser_nosite", "scorer", 0.847),
              pm("window", "vlm", "vlm", "isaac_varied", "scorer", 0.982),
              pm("window", "constant", "constant", "always_dokulmus", "baseline", 0.422),
              pm("window", "const", "const", "const_dokulmus", "extra", 0.422),
              pm("window", "zs", "zs_qwen3vl8b", "qwen3vl8b", "extra", 0.61),
              pm("window", "dino", "dino_seed1", "isaac_varied", "extra", 0.87),
              pm("window", "odd", "odd_thing", "T1001", "extra", 0.5)]
    st = {t: {"test": t, "storey": i + 1, "plan": "A_Level4", "kept": 30 + i, "unlabelled_elements": [GUID],
              "element_order": [GUID], "true_counts": {"dokulmus": 30 + i, "kalipta": 0, "filiz": 0}}
          for i, t in enumerate(TESTS)}
    mp = [{"test": "bim_s1", "storey": 1, "map": "gercek", "model": None,
           "path": "work/out/samedata/lockin/plan_maps/kat1_gercek.png", "wrong_elements": 0},
          {"test": "bim_s1", "storey": 1, "map": "vlm", "model": "window/vlm/isaac_varied",
           "path": "work/out/samedata/lockin/plan_maps/kat1_vlm.png", "wrong_elements": 1}]
    return {"format": "lockin-progress/2", "tests": TESTS, "pred_crops": reading, "storeys": st,
            "best_window_arm_per_family": {"dino": "window/dino/isaac_varied", "vlm": "window/vlm/isaac_varied"},
            "models": models, "maps": mp if maps else []}


def simreal_doc():
    arms = {a: {"fd_pca": 5.0 + i, "fd_pca_ci95": [4.5 + i, 5.6 + i], "fd_pca_debiased": 3.0 + i,
                "kid": 0.012 + i / 1000, "auc": 1.0, "nn_cosine": 0.71} for i, a in enumerate(ARMS)}
    corr = {g: {f: {"n": 10, "rho": -0.62, "p_scipy": 0.05, "p_exact": 0.054} for f in ("dino", "jepa", "vlm")}
            for g in ("fd_pca", "fd_pca_debiased", "fd_full", "kid", "auc_pca", "nn_cosine")}
    corr["auc"] = {f: {"n": 10, "rho": None, "note": "constant"} for f in ("dino", "jepa", "vlm")}
    tests = {f"{g}/{f}": corr[g][f] for g in ("fd_pca", "kid", "auc") for f in ("dino", "jepa", "vlm")}
    return {"format": "lockin-simreal-gap/2", "arms": ARMS, "spaces_missing": ["vits14_cls"],
            "spaces": {"vitb14": {"role": "main", "main": True,
                                  "real_sets": {"all": {"n_real": 600, "arms": arms,
                                                        "spearman_balanced_accuracy": corr}},
                                  "per_class": {"arms": {a: {"dokulmus": {"fd_pca16": 2.0}, "kalipta":
                                                             {"fd_pca16": 3.0}, "filiz": {"fd_pca16": 4.0},
                                                             "mean_fd_pca16": 3.0} for a in ARMS}}}},
            "primary": {"space": "vitb14", "real_set": "all", "tests": tests,
                        "holm_p": {k: (None if v.get("rho") is None else 0.43) for k, v in tests.items()}},
            "primary_protocol_space": {"space": "vits14_cls", "missing": True}}


def geometry_doc():
    shares = [0.0, 0.0, 0.0, 0.0067, 0.135]
    return {"format": "lockin-posenoise-geometry/1",
            "geometry": {str(k): {"sigma_t_m": t, "sigma_r_deg": r,
                                  "all": {"n": 600, "share_iou_below_0.5": shares[k], "iou_median": 1 - 0.06 * k,
                                          "status": {"ok": 600 - (k == 4) * 2, "behind_camera": (k == 4) * 1,
                                                     "out_of_frame": (k == 4) * 1}}}
                         for k, (t, r) in enumerate(LR.LEVELS)}}


def unclipped_doc():
    return {"format": "lockin-posenoise-geometry-unclipped/1",
            "share_below_0.5_by_level": {"unclipped": {"all": [0.0, 0.0, 0.0, 0.0383, 0.2567],
                                                       "bim_s1": [0.0, 0.0, 0.0, 0.035, 0.265]}}}


def posenoise_doc():
    g = geometry_doc()["geometry"]
    tb = {"dino/isaac_varied": [0.92, 0.91, 0.90, 0.86, 0.80], "dino/browser": [0.81, 0.80, 0.79, 0.75, 0.70],
          "vlm/isaac_varied": [0.96, 0.955, 0.95, 0.93, 0.88]}
    diff = {"difference": -0.08, "ci": [-0.11, -0.05]}
    models = [{"level": 4, "family": "vlm", "arm": "isaac_varied", "balanced_accuracy": 0.88,
               "balanced_accuracy_ci": [0.85, 0.91], "difference_to_level0": diff}]
    return {"format": "lockin-posenoise-score/1",
            "levels": [{"level": k, "sigma_t_m": t, "sigma_r_deg": r} for k, (t, r) in enumerate(LR.LEVELS)],
            "balanced_accuracy_by_level": tb, "missing_predictions": [], "geometry": g, "models": models}


def twins_doc():
    rows = [{"storey": 1, "label": "1. kat", "clip": "S2K1w", "n_eval": 185, "psnr_mean_db": 21.456,
             "psnr_median_db": 21.9, "psnr_sd_db": 2.1, "ssim_mean": 0.712, "uncovered_share_mean": 0.03,
             "pass": True},
            {"storey": 2, "label": "2. kat", "clip": "S2K2w", "n_eval": 324, "psnr_mean_db": 18.25,
             "psnr_median_db": 18.0, "psnr_sd_db": 2.5, "ssim_mean": 0.61, "uncovered_share_mean": 0.08,
             "pass": False}]
    return {"format": "lockin-twins-summary/1", "bar": {"rule": "storey mean PSNR >= 20 dB", "bar_db": 20.0},
            "storeys": rows, "all_pass": False, "mean_of_storey_means_psnr_db": 19.853,
            "inputs": {"S2K1w": {"twin_eval": "work/out/samedata/lockin/twins/S2K1w/twin_eval.json"}}}


def robot_doc(sha="aaaa"):
    def fo(fam, op, acc):
        return {"family": fam, "op_group": op, "n_arms": 10, "accuracy": {"mean": acc, "sd": 0.05},
                "macro_f1": {"mean": acc - 0.01}, "length_m": {"mean": 446.6, "min": 446.6, "max": 446.6},
                "views_per_element": {"mean": 1.0, "min": 1.0, "max": 1.0 if op.endswith("@0") else 2.3}}
    rows = [{"family": "vlm", "arm": "isaac_varied", "op": op, "policy": op[0], "tau": float(op[2:]),
             "tau_from_sim": False, "accuracy": 0.9552, "accuracy_ci95": [0.9244, 0.983], "macro_f1": 0.9479,
             "length_m": 446.6, "views_per_element": 1.0} for op in ("R@0", "H@0", "R@1")]
    return {"format": "lockin-robot-summary/1",
            "source": {"file": "work/out/samedata/robot/tours_bim_s1_bim_s2_bim_s3.json", "sha256": sha},
            "drive_confirmation": {"statement": "run_tour drove every pass of the reported tours at R@0"},
            "storeys": [{"storey": "1. kat", "elements": 39, "views": 181}],
            "rows": rows,
            "family_over_arms": [fo(f, op, a) for f, a in (("dino", 0.86), ("jepa", 0.71), ("vlm", 0.92))
                                 for op in ("R@0", "R@1")],
            "paired_family_over_arms": [{"family": "dino", "contrast_group": "R@1 - R@0", "n_arms": 10,
                                         "diff": {"mean": 0.0207}, "arms_ci_above_0": 4, "arms_ci_below_0": 0}]}


def drive_doc(sha="aaaa", tours=1890):
    return {"format": "lockin-robot-drive/1", "tours_file": "work/out/samedata/robot/tours_bim_s1.json",
            "tours_sha256": sha, "totals": {"tours": tours, "confirmed": tours, "goals_unique": 19160,
                                            "captured_unique": 19160, "collisions_unique": 0, "timeout_unique": 0,
                                            "min_clearance_m": 0.3179, "all_confirmed": True}}


def figset_doc(sha="aaaa", fmt_files=("png",)):
    return {"format": "lockin-robotviz-figures/1", "tours_file": "work/out/samedata/robot/tours_bim_s1.json",
            "tours_sha256": sha, "model": "vlm/isaac_varied",
            "storeys": [{"storey": "1. kat", "files": [f"work/out/samedata/lockin/robot_fig/plan_1_R0_tau0.{e}"
                                                       for e in fmt_files],
                         "text": ["1. kat: A* denetim turu", "1. geçiş: 39 eleman, 39 bakış, A* yolu 153,7 m"]}]}


def full_tree(root) -> None:
    L = "work/out/samedata/lockin"
    put(root, "work/out/samedata/realtest/scores3_s123.json", scores_doc())
    put(root, f"{L}/baselines_s123.json", baselines_doc())
    put(root, f"{L}/seeds_s123.json", seeds_doc())
    put(root, f"{L}/progress_s123.json", progress_doc())
    put(root, f"{L}/plan_maps/kat1_gercek.png", tiny_png())
    put(root, f"{L}/plan_maps/kat1_vlm.png", tiny_png())
    put(root, f"{L}/simreal_gap.json", simreal_doc())
    put(root, f"{L}/posenoise_s123.json", posenoise_doc())
    put(root, f"{L}/posenoise/geometry_s123.json", geometry_doc())
    put(root, f"{L}/posenoise/geometry_s123_unclipped.json", unclipped_doc())
    put(root, f"{L}/twins_summary.json", twins_doc())
    put(root, f"{L}/robot_summary.json", robot_doc())
    put(root, f"{L}/robot_drive.json", drive_doc())
    put(root, f"{L}/robot_fig/plan_R0_tau0.json", figset_doc())
    put(root, f"{L}/robot_fig/plan_1_R0_tau0.png", tiny_png())
    put(root, f"{L}/robot_fig/tour_1.mp4", b"\x00\x00\x00\x18ftypmp42")
    put(root, f"{L}/robot_fig/tour_1.json", {"format": "lockin-robotviz-video/1", "storey": "1. kat", "policy": "R",
                                             "tau": 0.0, "video": {"seconds": 20.0},
                                             "file": f"{L}/robot_fig/tour_1.mp4"})
    coded = f"{L}/robot_fig/tour_1_R0_tau0.83_vlm-isaac_varied.mp4"
    put(root, coded, b"\x00\x00\x00\x18ftypmp42")
    put(root, f"{L}/robot_fig/tour_1_R0_tau0.83_vlm-isaac_varied.json",
        {"format": "lockin-robotviz-video/1", "storey": "1. kat", "policy": "R", "tau": 0.83,
         "video": {"seconds": 20.0}, "file": coded})


def run(root, name="sayfa", **flags) -> tuple:
    ns = argparse.Namespace(out=name, **flags)
    res = LR.build(ns, root=str(root), say=lambda s: None)
    raw = open(res["path"], "rb").read()
    return res, raw, raw.decode("utf-8")


def visible(text: str) -> str:
    """The page without its data URIs and tags: what a reader can see, plus attribute values."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", LR.visible(text)))


# --------------------------------------------------------------------------------------------------- tests
def test_numbers_names_and_scan():
    assert LR.num(0.9597) == "0,960" and LR.num(0.95949) == "0,959" and LR.num(0.0005) == "0,001"
    assert LR.num(-0.0001) == "0,000" and LR.num(-0.015) == "-0,015"
    assert LR.num(70814, 0) == "70\u00a0814" and LR.num(9720, 0) == "9720" and LR.num(1218.34, 1) == "1218,3"
    assert LR.num(None) == "yok" and LR.num(float("nan")) == "yok" and LR.num(True) == "yok"
    assert LR.num_g(0.9) == "0,9" and LR.num_g(1.0) == "1" and LR.pct(0.2567) == "%25,7"
    assert LR.ci([0.9435, 0.9746]) == "0,944 ile 0,975" and LR.ci(None) == ""
    assert LR.arm_tr("isaac_varied_nosite") == "Isaac Sim, çeşitli ışık, şantiye öğeleri yok"
    assert LR.arm_tr("sim25d") == "2,5-B" and LR.arm_tr("browser_nosite") == "Tarayıcı, şantiye öğeleri yok"
    assert LR.arm_tr("T1001") == "diğer simülasyon"
    assert LR.const_tr("const_kalipta") == "hep kalıpta" and LR.const_tr("always_filiz") == "hep filiz"
    assert LR.storey_tr("bim_s2") == "2. kat" and LR.storey_tr("bim18_s3") == "3. kat, 18 Kasım"
    assert LR.op_tr("R@0") == "Rastgele ilk bakış (yeniden bakış yok)"
    assert LR.op_tr("H@0.9", lower=True) == "en yakın bakış (eşik 0,9)"
    assert LR.contrast_tr("R@1 - R@0") == "Rastgele ilk bakış (eşik 1) eksi rastgele ilk bakış (yeniden bakış yok)"
    for bad in ("S2K3w_00123", "T1001", "bim_s1", "bim18_s3", "isaac_even", "sim25d_nosite", "a\u2013b", "a\u2014b",
                "Kat_1", "pred3_dino", "R@0", "qwen25vl7b", "const_dokulmus", "kalipta", GUID, "vitb14"):
        assert LR.scan(bad), bad
    for ok in ("Isaac Sim, eşit ışık", "2,5-B", "dökülmüş, kalıpta, filiz", "Hatalı ve belirsiz", "1. kat",
               "Qwen2.5-VL-3B (ince ayarlı)", "V-JEPA 2", "work/out/samedata/lockin/robot_fig/tour_1.mp4"):
        assert not LR.scan(ok), ok
    page = 'x <img src="data:image/png;base64,\nAAAAT1234bim_s\n==">'
    assert LR.scan(page) and not LR.scan(LR.visible(page))


def test_wrap_line_keeps_attributes_whole():
    line = '<p class="note">' + " ".join(["kelime"] * 60) + '</p><img alt="a b c d e f g h" src="x">'
    parts = LR.wrap_line(line)
    assert all(len(p) <= LR.MAX_LINE for p in parts) and " ".join(parts) == line
    assert any('alt="a b c d e f g h"' in p for p in parts)


def test_full_page_has_every_section_and_no_code(tmp_path):
    full_tree(tmp_path)
    res, raw, page = run(tmp_path)
    assert res["path"] == os.path.join(str(tmp_path), LR.REPORT_DIR, "sayfa.html")
    assert set(res["status"].values()) == {"veri var"}
    assert b"\r" not in raw and page.endswith("</html>\n")
    assert max(len(ln) for ln in page.split("\n")) <= LR.MAX_LINE
    assert not FORBIDDEN.search(LR.visible(page)), FORBIDDEN.search(LR.visible(page))
    assert not FORBIDDEN.search(page)                     # also the raw bytes (the tiny PNGs hold no such run)
    assert not LR.scan(LR.visible(page))
    assert GUID not in page and "S2K1w" not in page and "const_" not in page and "always_" not in page
    vis = visible(page)
    for s in ("Özet", "Isaac Sim, çeşitli ışık", "Tarayıcı, şantiye öğeleri yok", "2,5-B, şantiye öğeleri yok",
              "Qwen2.5-VL-3B (ince ayarlı)", "Qwen2.5-VL-7B (sıfır atış)", "Qwen3-VL-8B (sıfır atış)",
              "hep dökülmüş", "DINOv2", "V-JEPA 2", "1. kat", "0,960", "0,944 ile 0,975", "GEÇTİ", "GEÇMEDİ",
              "21,46", "18,25", "%25,7", "%13,5", "Düzey 4 (0,5 m, 5°)", "Holm p 0,430", "sıra ilişkisi yok",
              "tohum 0: 0,860", "0,855", "Rastgele ilk bakış (eşik 1)", "4 / 10", "1890",
              "work/out/samedata/lockin/robot_fig/tour_1.mp4", "dosya adı iç kod içerdiği için yazılmadı",
              "Protokolün yazdığı ViT-S/14 uzayı bu dosyada yok"):
        assert s in vis, s
    assert "henüz yok" in vis                               # only the placeholder summary
    assert page.count("data:image/png;base64,") == 3       # two plan maps and one tour figure
    assert "<video" not in page and "data:video" not in page
    body = visible(re.sub(r"<!--.*?-->", " ", page.split("<body>")[1], flags=re.S))     # no CSS, no comment
    assert not re.search(r"\d\.\d", re.sub(r"Qwen2\.5|Qwen3", " ", body))
    assert "Tanınmayan" not in vis and "diğer simülasyon" not in vis      # unknown extras are left out
    assert res["decimal_points"] == []


def test_missing_inputs_say_henuz_yok(tmp_path):
    os.makedirs(tmp_path / "work" / "out" / "samedata", exist_ok=True)
    res, raw, page = run(tmp_path)
    assert set(res["status"].values()) == {"henüz yok"}
    vis = visible(page)
    assert vis.count("henüz yok") >= len(LR.SECTIONS) + 1
    assert page.count("Bu bölümün sonuç dosyası henüz yok.") == len(LR.SECTIONS)
    assert not FORBIDDEN.search(page) and "data:image" not in page


def test_partial_inputs(tmp_path):
    L = "work/out/samedata/lockin"
    put(tmp_path, f"{L}/posenoise/geometry_s123.json", geometry_doc())
    put(tmp_path, f"{L}/posenoise/geometry_s123_unclipped.json", unclipped_doc())
    put(tmp_path, f"{L}/baselines_s123.json", baselines_doc(with_zs=False))
    put(tmp_path, f"{L}/progress_s123.json", progress_doc(maps=False))
    put(tmp_path, f"{L}/robot_summary.json", robot_doc())
    res, raw, page = run(tmp_path)
    st = res["status"]
    assert st["gurultu"] == "kısmen" and st["baslangic"] == "kısmen" and st["ilerleme"] == "veri var"
    vis = visible(page)
    for s in ("Model sonuçları henüz yok", "Sıfır atış sonuçları henüz yok", "Plan haritaları henüz yok",
              "Sürüş denetimi dosyası henüz yok", "Tur şekilleri henüz yok", "Demo videoları henüz yok",
              "%25,7", "hep dökülmüş"):
        assert s in vis, s
    assert not FORBIDDEN.search(page)


def test_maps_from_another_progress_file_and_reading(tmp_path):
    L = "work/out/samedata/lockin"
    put(tmp_path, f"{L}/progress_s123.json", progress_doc("scored", maps=True), mtime=1_000_000)
    put(tmp_path, f"{L}/progress_s123_allcrops.json", progress_doc("all", maps=False), mtime=2_000_000)
    put(tmp_path, f"{L}/plan_maps/kat1_gercek.png", tiny_png())
    res, raw, page = run(tmp_path)
    assert res["inputs"]["progress"].endswith("progress_s123_allcrops.json")      # newest by default
    assert res["inputs"]["maps"].endswith("progress_s123.json")
    vis = visible(page)
    assert "elemanın tüm kesitlerindeki" in vis and "puanlanan kesitlerle" in vis
    assert "farklı okuma" in vis and "başka bir ilerleme dosyasından" in vis
    assert "şekil dosyası bulunamadı" in vis                      # kat1_vlm.png is absent
    assert page.count("data:image/png;base64,") == 1


def test_newest_default_flags_none_and_explicit(tmp_path):
    put(tmp_path, "work/out/samedata/realtest/scores3_s123.json", scores_doc(0.9597), mtime=1_000_000)
    put(tmp_path, "work/out/samedata/realtest/scores3_s123_v2.json", scores_doc(0.9711), mtime=2_000_000)
    put(tmp_path, "work/out/samedata/lockin/twins_summary.json", twins_doc())
    res, raw, page = run(tmp_path, "a", twins="none")
    assert "0,971" in visible(page) and "0,960" not in visible(page)
    assert res["status"]["ikiz"] == "henüz yok"
    res, raw, page = run(tmp_path, "b", scores="work/out/samedata/realtest/scores3_s123.json")
    assert "0,960" in visible(page) and res["status"]["ikiz"] == "veri var"
    with pytest.raises(SystemExit):
        run(tmp_path, "c", seeds="work/out/samedata/lockin/seeds_none.json")
    assert not os.path.exists(os.path.join(tmp_path, LR.REPORT_DIR, "c.html"))


def test_drive_and_figure_set_follow_the_tours_file(tmp_path):
    L = "work/out/samedata/lockin"
    put(tmp_path, f"{L}/robot_summary.json", robot_doc("aaaa"))
    put(tmp_path, f"{L}/robot_drive.json", drive_doc("aaaa", 1890), mtime=1_000_000)
    put(tmp_path, f"{L}/robot_drive_all_sim.json", drive_doc("bbbb", 9999), mtime=2_000_000)
    put(tmp_path, f"{L}/robot_fig/plan_R0_tau0.json", figset_doc("aaaa"), mtime=1_000_000)
    put(tmp_path, f"{L}/robot_fig/plan_R0_tau0.83_vlm-isaac_varied.json", figset_doc("bbbb"), mtime=2_000_000)
    put(tmp_path, f"{L}/robot_fig/plan_1_R0_tau0.png", tiny_png())
    res, raw, page = run(tmp_path)
    assert res["inputs"]["robot_drive"].endswith("robot_drive.json")
    assert res["inputs"]["robot_figset"].endswith("plan_R0_tau0.json")
    vis = visible(page)
    assert "1890" in vis and "9999" not in vis and "başka bir tur dosyasından" not in vis
    res, raw, page = run(tmp_path, "zorla", robot_drive=f"{L}/robot_drive_all_sim.json")
    vis = visible(page)
    assert "9999" in vis and "başka bir tur dosyasından yapıldı" in vis
    assert not FORBIDDEN.search(page)


def test_svg_figures_are_scanned(tmp_path):
    L = "work/out/samedata/lockin"
    put(tmp_path, f"{L}/robot_summary.json", robot_doc())
    put(tmp_path, f"{L}/robot_fig/plan_R0_tau0.json", figset_doc(fmt_files=("png", "svg")))
    put(tmp_path, f"{L}/robot_fig/plan_1_R0_tau0.png", tiny_png())
    clean = b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg"><text>1. kat</text></svg>'
    put(tmp_path, f"{L}/robot_fig/plan_1_R0_tau0.svg", clean)
    res, raw, page = run(tmp_path, "svg1", fig_format="svg")
    assert page.count("data:image/svg+xml;base64,") == 1 and "data:image/png" not in page
    coded = b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg"><text>bim_s1 T1001</text></svg>'
    os.remove(os.path.join(tmp_path, *f"{L}/robot_fig/plan_1_R0_tau0.svg".split("/")))
    put(tmp_path, f"{L}/robot_fig/plan_1_R0_tau0.svg", coded)
    res, raw, page = run(tmp_path, "svg2", fig_format="svg")
    assert "data:image/svg" not in page and "iç kod var, gösterilmedi" in visible(page)
    assert not FORBIDDEN.search(page)


def test_summary_is_verbatim_and_scanned(tmp_path):
    full_tree(tmp_path)
    text = '<p>Ana bulgu: en iyi model 0,960.</p>\n<ul><li>İkinci madde</li></ul>'
    put(tmp_path, "ozet.html", text.encode("utf-8"))
    res, raw, page = run(tmp_path, "ozetli", summary="ozet.html")
    assert text in page and res["summary"] == "elle yazıldı"
    assert page.index(text) < page.index('id="egitilmis"')
    put(tmp_path, "kotu.html", "<p>bim_s1 sonucu</p>".encode("utf-8"))
    with pytest.raises(SystemExit):
        run(tmp_path, "kotu", summary="kotu.html")
    assert not os.path.exists(os.path.join(tmp_path, LR.REPORT_DIR, "kotu.html"))


def test_existing_output_is_refused(tmp_path):
    full_tree(tmp_path)
    res, raw, page = run(tmp_path, "bir")
    with pytest.raises(SystemExit):
        run(tmp_path, "bir")
    assert open(res["path"], "rb").read() == raw
    with pytest.raises(SystemExit):
        run(tmp_path, "../disari")


def test_bad_layout_does_not_stop_the_page(tmp_path):
    put(tmp_path, "work/out/samedata/lockin/twins_summary.json", {"storeys": "S2K1w"})
    put(tmp_path, "work/out/samedata/lockin/seeds_s123.json", [1, 2, 3])
    res, raw, page = run(tmp_path)
    assert res["status"]["tohum"] == "okunamadı" and res["status"]["ikiz"] in ("veri var", "okunamadı")
    assert not FORBIDDEN.search(page)


def coded_png() -> bytes:
    """A PNG signature (plus one byte, so the rest starts on a base64 boundary) followed by bytes whose base64 holds
    runs that look like codes: S2K, T1234, a 22-character ID, and a run that a first cut turns into an ID."""
    b64 = "AAAAS2KAAAAT1234AAAA/0abcdefghijklmnopqrstu/AA/0" + "x" * 20 + "T1234/AAAA" + "A" * 44 + "T5678"
    b64 += "A" * (-len(b64) % 4)
    return b"\x89PNG\r\n\x1a\n\x00" + base64.b64decode(b64)


def test_base64_lines_hold_no_code_and_decode_back(tmp_path):
    raw = base64.b64encode(coded_png()).decode("ascii")
    assert FORBIDDEN.search(raw) and LR.scan(raw)                       # the data does hold such runs
    lines = LR.b64_lines(raw)
    assert "".join(lines) == raw and all(len(x) <= LR.B64_WIDTH for x in lines)
    assert not FORBIDDEN.search("\n".join(lines)) and not LR.scan("\n".join(lines))
    full_tree(tmp_path)
    os.remove(os.path.join(tmp_path, *"work/out/samedata/lockin/plan_maps/kat1_gercek.png".split("/")))
    put(tmp_path, "work/out/samedata/lockin/plan_maps/kat1_gercek.png", coded_png())
    res, data, page = run(tmp_path)
    assert not FORBIDDEN.search(page) and not LR.scan(page)              # the raw file, base64 included
    uris = re.findall(r'src="data:image/png;base64,([A-Za-z0-9+/=\s]+)"', page)
    assert base64.b64decode(re.sub(r"\s", "", uris[0])) == coded_png()
    assert max(len(ln) for ln in page.split("\n")) <= LR.MAX_LINE


def test_unreadable_files_give_okunamadi(tmp_path):
    L = "work/out/samedata/lockin"
    put(tmp_path, f"{L}/twins_summary.json", b'{"storeys": [{"storey": 1, ')
    put(tmp_path, f"{L}/posenoise/geometry_s123.json", b"{")
    put(tmp_path, f"{L}/robot_summary.json", robot_doc())
    put(tmp_path, f"{L}/robot_drive.json", b"[1, 2")
    put(tmp_path, f"{L}/robot_fig/tour_1.json", {"format": "lockin-robotviz-video/1", "storey": "1. kat",
                                                 "policy": "R", "tau": 0.0, "video": {"seconds": 20.0},
                                                 "file": "work/out/samedata/realtest/bim_s1/tour_1.mp4"})
    put(tmp_path, "work/out/samedata/realtest/bim_s1/tour_1.mp4", b"\x00\x00\x00\x18ftypmp42")
    res, data, page = run(tmp_path)
    st, vis = res["status"], visible(page)
    assert st["ikiz"] == "okunamadı" and st["gurultu"] == "okunamadı" and st["robot"] == "veri var"
    for s in ("Sonuç dosyası okunamadı", "Pencere geometrisi dosyası okunamadı", "Sürüş denetimi dosyası okunamadı",
              "dosya yolu iç kod içerdiği için yazılmadı"):
        assert s in vis, s
    assert not FORBIDDEN.search(page) and "bim_s1" not in page


def test_seeds_headline_needs_two_seeds(tmp_path):
    doc = seeds_doc()
    doc["models"].append({"family": "vlm", "arm": "isaac_even", "seeds": [0], "per_seed": {"0": {"balanced_accuracy":
                          0.97}}, "mean": {"balanced_accuracy": 0.97}, "sd": {"balanced_accuracy": None}})
    put(tmp_path, "work/out/samedata/lockin/seeds_s123.json", doc)
    res, data, page = run(tmp_path)
    vis = visible(page)
    assert "En yüksek ortalama: DINOv2, Isaac Sim, çeşitli ışık, dengeli doğruluk 0,910" in vis
    assert "Isaac Sim, eşit ışık" in vis                                    # still in the full table


def test_summary_bom_dropped_and_entity_dash_refused(tmp_path):
    put(tmp_path, "ozet.html", "\ufeff<p>Ana bulgu.</p>".encode("utf-8"))
    res, data, page = run(tmp_path, "bom", summary="ozet.html")
    assert "\ufeff" not in page and "<p>Ana bulgu.</p>" in page
    for i, ent in enumerate(("&ndash;", "&#8212;", "&#x2013;")):
        put(tmp_path, f"tire{i}.html", f"<p>a {ent} b</p>".encode("utf-8"))
        with pytest.raises(SystemExit):
            run(tmp_path, f"tire{i}", summary=f"tire{i}.html")
        assert not os.path.exists(os.path.join(tmp_path, LR.REPORT_DIR, f"tire{i}.html"))


def test_main_cli(tmp_path, capsys):
    full_tree(tmp_path)
    assert LR.main(["--out", "cli", "--root", str(tmp_path), "--no-log"]) == 0
    out = capsys.readouterr().out
    assert "cli.html" in out and "veri var" in out
    assert os.path.isfile(os.path.join(tmp_path, LR.REPORT_DIR, "cli.html"))
