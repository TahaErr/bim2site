"""Lock-in section 4 (scripts/samedata/lockin_simreal.py): the gap math on synthetic Gaussians (including the
half-sampling interval's coverage and the old percentile interval's bias), the permutation p, Holm over the planned
family, the score reader, end-to-end gap runs on synthetic feature files in pytest's tmp_path (both primary spaces,
the refusal without the ViT-S/14 files), and the CPU embedding copy
against p2_head.embed on two synthetic images (skipped without the local DINOv2 weights). No real crop is read here;
the only project files read are the rows.json files and the scores file (to check counts and keys).

  CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 KMP_DUPLICATE_LIB_OK=TRUE python -B -m pytest -q \
      scripts/samedata/tests/test_lockin_simreal.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.insert(0, _SAMEDATA)

import lockin_simreal as L  # noqa: E402


@pytest.fixture(autouse=True)
def one_blas_thread():
    """One BLAS thread, as the script's default (R10): the COLMAP mappers make multi-threaded MKL very slow."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        yield


def gauss(n, mu, cov, seed):
    return np.random.default_rng(seed).multivariate_normal(mu, cov, size=n)


# -------------------------------------------------------------------------------------------------- Frechet
def test_frechet_identical_sets_zero():
    x = gauss(300, np.zeros(6), np.diag([1, 2, 3, 4, 5, 6.0]), 0)
    assert abs(L.frechet(x, x)) < 1e-8


def test_frechet_translation_is_squared_shift():
    x = gauss(400, np.zeros(5), np.eye(5) + 0.3, 1)
    delta = np.array([1.0, -2.0, 0.5, 0.0, 3.0])
    assert L.frechet(x, x + delta) == pytest.approx(float((delta ** 2).sum()), abs=1e-7)


def test_frechet_stats_closed_form_diagonal():
    mu1, mu2 = np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.0, -1.0])
    v1, v2 = np.array([1.0, 4.0, 9.0]), np.array([4.0, 1.0, 0.25])
    want = ((mu1 - mu2) ** 2).sum() + (v1 + v2 - 2 * np.sqrt(v1 * v2)).sum()
    assert L.frechet_stats(mu1, np.diag(v1), mu2, np.diag(v2)) == pytest.approx(want, rel=1e-12)


def test_frechet_stats_matches_sqrtm_formula_full_cov():
    from scipy import linalg
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(8, 8)), rng.normal(size=(8, 8))
    s1, s2 = a @ a.T + 0.1 * np.eye(8), b @ b.T + 0.1 * np.eye(8)
    mu1, mu2 = rng.normal(size=8), rng.normal(size=8)
    covmean = linalg.sqrtm(s1 @ s2).real
    want = ((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean)
    assert L.frechet_stats(mu1, s1, mu2, s2) == pytest.approx(want, rel=1e-9)


def test_frechet_sample_estimate_converges_to_closed_form():
    mu1, mu2 = np.zeros(3), np.array([0.5, 0.0, -0.5])
    v1, v2 = np.array([1.0, 2.0, 0.5]), np.array([2.0, 0.5, 0.5])
    want = ((mu1 - mu2) ** 2).sum() + (v1 + v2 - 2 * np.sqrt(v1 * v2)).sum()
    got = L.frechet(gauss(200_000, mu1, np.diag(v1), 3), gauss(200_000, mu2, np.diag(v2), 4))
    assert got == pytest.approx(want, abs=0.01)


def test_frechet_singular_covariances_finite():
    x, y = gauss(20, np.zeros(50), np.eye(50), 5), gauss(30, np.ones(50), np.eye(50), 6)
    v = L.frechet(x, y)
    assert np.isfinite(v) and v > 0


def two_gaussians(d):
    """Known Gaussians: sim N(0, I), real shifted on four axes with variances 0.6 to 1.4; and their true FD."""
    mu1, s1 = np.zeros(d), np.eye(d)
    mu2, s2 = np.r_[np.full(4, 0.8), np.zeros(d - 4)], np.diag(np.linspace(0.6, 1.4, d))
    return mu1, s1, mu2, s2, L.frechet_stats(mu1, s1, mu2, s2)


def old_percentile_interval(sim, real, boot, seed):
    """The replaced interval (precedent scripts/cmp728/domain_gap.py): percentile bootstrap over real crops."""
    rng, n = np.random.default_rng(seed), len(real)
    v = [L.frechet(sim, real[rng.integers(0, n, n)]) for _ in range(boot)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def test_frechet_half_reproducible_paired_and_contains_point():
    x, y = gauss(500, np.zeros(4), np.eye(4), 7), gauss(200, np.full(4, 0.5), np.eye(4), 8)
    h1, h2 = L.frechet_half(x, y, 200, 0), L.frechet_half(x, y, 200, 0)
    assert h1["value"] == pytest.approx(L.frechet(x, y)) and h1 == h2
    assert h1["ci95"][0] <= h1["value"] <= h1["ci95"][1] and h1["ci_contains_point"] is True
    assert L.frechet_half(x, y, 200, 1)["ci95"] != h1["ci95"]
    assert L.frechet_half(x, y, 0, 0)["ci95"] is None
    e = L.fd_entry("fd_pca", x, y, 50, 0)
    assert set(e) == {"fd_pca", "fd_pca_ci95", "fd_pca_ci_contains_point", "fd_pca_half_minus_point",
                      "fd_pca_half_sd", "fd_pca_debiased"}


def test_frechet_half_contains_point_where_old_percentile_missed():
    """The review's case: 64-d, sim 500, real 100 (fewer unique resampled crops than dimensions)."""
    mu1, s1, mu2, s2, true = two_gaussians(64)
    sim, real = gauss(500, mu1, s1, 20), gauss(100, mu2, s2, 21)
    point = L.frechet(sim, real)
    lo, hi = old_percentile_interval(sim, real, 200, 0)
    assert lo > point                                            # the old interval lies wholly above its own point
    h = L.frechet_half(sim, real, 200, 0)
    assert h["ci_contains_point"] and h["ci95"][0] < point < h["ci95"][1]
    assert h["half_minus_point"] > 0 and point > true            # the plug-in FD's finite-sample upward bias
    assert h["debiased"] is None                                 # 50 real crops per half < 64 dimensions


def test_frechet_half_coverage_of_expected_fd():
    """Coverage of the expected FD at the sample sizes used, and the half-sample SD against the replicate SD."""
    mu1, s1, mu2, s2, _ = two_gaussians(6)
    rng = np.random.default_rng(30)
    pts = [L.frechet(rng.multivariate_normal(mu1, s1, 300), rng.multivariate_normal(mu2, s2, 120))
           for _ in range(400)]
    expected, sd = float(np.mean(pts)), float(np.std(pts, ddof=1))
    hits, sds = 0, []
    for r in range(40):
        h = L.frechet_half(rng.multivariate_normal(mu1, s1, 300), rng.multivariate_normal(mu2, s2, 120), 200, r)
        hits += h["ci95"][0] <= expected <= h["ci95"][1]
        sds.append(h["half_sd"])
        assert h["ci_contains_point"]
    assert hits / 40 >= 0.85
    assert 0.75 < np.mean(sds) / sd < 1.33


def test_frechet_half_debiased_near_true_fd():
    """64-d, sim 1,500, real 600 (the main space's sizes): the point is biased up, the two-point value is close."""
    mu1, s1, mu2, s2, true = two_gaussians(64)
    sim, real = gauss(1500, mu1, s1, 40), gauss(600, mu2, s2, 41)
    h = L.frechet_half(sim, real, 200, 0)
    assert h["value"] - true > 1.5
    assert abs(h["debiased"] - true) < 0.3 * (h["value"] - true)
    assert abs(h["half_minus_point"] - (h["value"] - true)) < 0.3 * (h["value"] - true)


# ------------------------------------------------------------------------------------------------------ KID
def naive_mmd2(a, b):
    d, m = a.shape[1], len(a)
    k = lambda u, v: (u @ v / d + 1) ** 3  # noqa: E731
    xx = sum(k(a[i], a[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    yy = sum(k(b[i], b[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    xy = sum(k(a[i], b[j]) for i in range(m) for j in range(m)) / (m * m)
    return xx + yy - 2 * xy


def test_kid_matches_naive_unbiased_mmd2():
    a, b = gauss(12, np.zeros(3), np.eye(3), 9), gauss(12, np.ones(3), np.eye(3), 10)
    mean, sd, vals = L.kid(a, b, 1, 12, 0)                     # one subset of every row: a permutation of the sets
    assert mean == pytest.approx(naive_mmd2(a, b), rel=1e-10) and sd == 0.0 and len(vals) == 1


def test_kid_identical_near_zero_shift_positive_and_seeded():
    x, y = gauss(600, np.zeros(16), np.eye(16), 11), gauss(600, np.zeros(16), np.eye(16), 12)
    z = gauss(600, np.full(16, 0.5), np.eye(16), 13)
    same, sd_same, _ = L.kid(x, y, 20, 300, 0)
    shift, _, _ = L.kid(x, z, 20, 300, 0)
    assert abs(same) < 3 * sd_same + 1e-3
    assert shift > 10 * max(abs(same), sd_same)
    assert L.kid(x, z, 5, 100, 0) == L.kid(x, z, 5, 100, 0)
    with pytest.raises(ValueError):
        L.kid(x[:50], z, 2, 100, 0)


# -------------------------------------------------------------------------------------------------- AUC, cos
def test_domain_auc_chance_and_separable():
    x, y = gauss(300, np.zeros(8), np.eye(8), 14), gauss(120, np.zeros(8), np.eye(8), 15)
    far = gauss(120, np.full(8, 4.0), np.eye(8), 16)
    chance = L.domain_auc(x, y, 0)
    assert 0.35 < chance["auc"] < 0.65 and len(chance["folds"]) == 5
    assert L.domain_auc(x, far, 0)["auc"] > 0.99


def test_nn_cosine_bounds():
    x = gauss(50, np.ones(4), np.eye(4), 17)
    assert L.nn_cosine(x, x) == pytest.approx(1.0)
    assert -1.0 <= L.nn_cosine(x, -x) <= 1.0


# ------------------------------------------------------------------------------------------------ Spearman
def test_perm_p_exact_matches_brute_force_and_scipy_rho():
    from scipy.stats import rankdata, spearmanr
    x, y = [3.0, 1.0, 4.0, 1.5, 5.0, 9.0], [2.0, 7.0, 1.0, 8.0, 2.5, 0.5]
    rx, ry = rankdata(x), rankdata(y)
    obs = abs(spearmanr(x, y).statistic)
    perms = list(itertools.permutations(range(6)))
    want = sum(abs(spearmanr(rx[list(p)], ry).statistic) >= obs - 1e-9 for p in perms) / len(perms)
    p, exact = L.perm_p(x, y)
    assert exact and p == pytest.approx(want)
    s = L.spearman(x, y)
    assert s["rho"] == pytest.approx(round(spearmanr(x, y).statistic, 4)) and "p_exact" in s


def test_perm_p_ten_arms_exact_count():
    assert len(L._perms(10)) == 3628800
    p, exact = L.perm_p(list(range(10)), list(range(10)))
    assert exact and p == pytest.approx(2 / 3628800)               # the identity and its reverse


def test_spearman_constant_and_missing():
    assert L.spearman([1.0] * 10, list(range(10)))["rho"] is None
    assert L.spearman([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])["rho"] is None


def test_holm():
    got = L.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert got == {"a": 0.04, "b": 0.09, "c": 0.09, "d": None}    # m = 4: the undefined test counts as p = 1
    assert L.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "b": 0.06, "c": 0.06}


def test_holm_family_fixed_at_planned_size():
    """The review's case: nine planned tests, three undefined (constant AUC): p = 0.01 adjusts to 0.09, not 0.06."""
    ps = {"fd/dino": 0.01, "fd/jepa": 0.2, "fd/vlm": 0.3, "kid/dino": 0.4, "kid/jepa": 0.5, "kid/vlm": 0.6,
          "auc/dino": None, "auc/jepa": None, "auc/vlm": None}
    got = L.holm(ps)
    assert got["fd/dino"] == pytest.approx(0.09) and got["auc/dino"] is None
    assert all(v is None or v <= 1.0 for v in got.values())
    block = L.holm_block(ps)
    assert block["family_size"] == 9 and block["undefined_tests"] == ["auc/dino", "auc/jepa", "auc/vlm"]


# ----------------------------------------------------------------------------------------------- real inputs
def test_arms_are_arm_train_arms_and_names_complete():
    import arm_train
    assert L.ARMS == tuple(arm_train.ARMS)
    assert set(L.NAMES) == set(L.ARMS) and not any("\u2013" in v or "\u2014" in v for v in L.NAMES.values())


def test_rows_counts_and_keys():
    keys, paths, files = L.rows_of("real")
    assert len(keys) == 600 and len(set(keys)) == 600 and len(files) == 3
    assert all(k.split("/")[0] in L.TESTS for k in keys)
    ref = L.rows_of("simval", L.ARMS[0])[0]
    assert len(ref) == 1500
    for a in L.ARMS[1:]:
        assert L.rows_of("simval", a)[0] == ref                     # rows aligned across arms (paired draws)
    assert sorted(set(L.sim_labels(L.ARMS[0]))) == sorted(L.CLASSES)


def test_read_scores_window_seed0():
    acc, rec, info = L.read_scores(L.SCORES)
    assert set(acc) == set(L.FAMILIES) and all(set(acc[f]) == set(L.ARMS) for f in L.FAMILIES)
    assert info["n_scored"] == [521]
    assert all(0 <= v <= 1 for f in acc for v in acc[f].values())


def test_feat_names_keep_limited_runs_apart():
    full = L.feat_path("real", None, "vitb14")
    assert full.endswith("feat_real.npz")
    assert L.feat_path("simval", "browser", "vitb14").endswith("feat_simval_browser.npz")
    assert L.feat_path("real", None, "vits14").endswith("feat_real_vits14.npz")
    assert L.feat_path("real", None, "vitb14", 8, "cpu").endswith("feat_real_limit8_cpu.npz")


# ------------------------------------------------------------------------------------------------- end to end
def _fake_project(tmp_path, monkeypatch, d=12, n_per=20, n_real=20, vits14=False):
    """Ten arms whose sim features drift from the real ones by the arm index; accuracy falls with the drift.
    With vits14, a second set of feature files (6-d, the first half of the same features) stands for ViT-S/14."""
    simval, real_dir, feat = tmp_path / "simval", tmp_path / "realtest", tmp_path / "feat"
    rng = np.random.default_rng(0)
    codes = [f"c{i:03d}" for i in range(3 * n_per)]
    labels = [L.CLASSES[i // n_per] for i in range(3 * n_per)]
    centres = {c: rng.normal(size=d) for c in L.CLASSES}
    monkeypatch.setattr(L, "SIMVAL", str(simval))
    monkeypatch.setattr(L, "REALTEST", str(real_dir))
    monkeypatch.setattr(L, "FEAT_DIR", str(feat))
    monkeypatch.setattr(L, "SCORES", str(real_dir / "scores.json"))
    monkeypatch.setattr(L, "EXACT_MAX_N", 0)
    monkeypatch.setattr(L, "PERM_RANDOM", 400)
    drift = rng.normal(size=d)
    for k, arm in enumerate(L.ARMS):
        (simval / arm).mkdir(parents=True)
        rows = [{"code": c, "label": lab, "path": f"{arm}/{c}.jpg"} for c, lab in zip(codes, labels)]
        (simval / arm / "rows.json").write_bytes(json.dumps({"rows": rows}).encode())
        X = np.array([centres[lab] + 0.5 * rng.normal(size=d) + 0.6 * k * drift for lab in labels])
        L.save_feats(L.feat_path("simval", arm, "vitb14"), codes, [r["path"] for r in rows], X, {"limit": None})
        if vits14:
            L.save_feats(L.feat_path("simval", arm, "vits14"), codes, [r["path"] for r in rows], X[:, :d // 2],
                         {"limit": None, "model": "vits14"})
    real_keys, real_X, models = [], [], []
    real_class = {"bim_s1": "dokulmus", "bim_s2": "kalipta", "bim_s3": "filiz"}
    for t in L.TESTS:
        (real_dir / t).mkdir(parents=True)
        rows = [{"code": f"{t}_{i}", "path": f"{t}/{i}.jpg"} for i in range(n_real)]
        (real_dir / t / "rows.json").write_bytes(json.dumps({"rows": rows}).encode())
        ans = [{"code": r["code"], "label": real_class[t] if i % 5 else "hatali"} for i, r in enumerate(rows)]
        (real_dir / t / "answers.jsonl").write_bytes("".join(json.dumps(a) + "\n" for a in ans).encode())
        for r in rows:
            real_keys.append(f"{t}/{r['code']}")
            real_X.append(centres[real_class[t]] + 0.5 * rng.normal(size=d))
    L.save_feats(L.feat_path("real", None, "vitb14"), real_keys, real_keys, np.array(real_X), {"limit": None})
    if vits14:
        L.save_feats(L.feat_path("real", None, "vits14"), real_keys, real_keys, np.array(real_X)[:, :d // 2],
                     {"limit": None, "model": "vits14"})
    for f in L.FAMILIES:
        for k, arm in enumerate(L.ARMS):
            models.append({"variant": "window", "family": f, "arm": arm, "n": 48, "balanced_accuracy": 0.9 - 0.03 * k,
                           "recall": {c: 0.9 - 0.02 * k for c in L.CLASSES}})
            models.append({"variant": "mask", "family": f, "arm": arm, "n": 48, "balanced_accuracy": 0.5,
                           "recall": {}})
    (real_dir / "scores.json").write_bytes(json.dumps({"format": "realtest-score3/1", "models": models}).encode())
    return tmp_path


SMALL = {"n_pca": 4, "n_pca_class": 2, "kid_subsets": 5, "kid_size": 10, "draws": 30}


def test_gap_end_to_end_synthetic(tmp_path, monkeypatch):
    _fake_project(tmp_path, monkeypatch, vits14=True)
    out = str(tmp_path / "gap.json")
    res = L.cmd_gap(out, do_log=False, **SMALL)
    assert os.path.exists(out) and res["spaces_missing"] == []
    assert set(res["spaces"]) == {"vitb14", "vitb14_cls", "vits14_cls"}
    assert res["spaces"]["vits14_cls"]["dim"] == 6 and res["spaces"]["vits14_cls"]["role"] == "protocol"
    sp = res["spaces"]["vitb14"]
    all_set = sp["real_sets"]["all"]
    assert all_set["n_real"] == 60 and sp["real_sets"]["scored"]["n_real"] == 48
    fd = [all_set["arms"][a]["fd_pca"] for a in L.ARMS]
    assert fd[-1] > fd[0] and all_set["arms"][L.ARMS[-1]]["fd_full"] > all_set["arms"][L.ARMS[0]]["fd_full"]
    assert all_set["spearman_balanced_accuracy"]["fd_full"]["dino"]["rho"] < -0.8
    assert all(all_set["arms"][a]["fd_pca_ci_contains_point"] for a in L.ARMS)
    assert "fd_pca_debiased" in all_set["spearman_balanced_accuracy"]
    pc = sp["per_class"]
    assert pc["n_real"] == {"dokulmus": 16, "kalipta": 16, "filiz": 16} and pc["main"] == "fd_pca16"
    cell = pc["arms"][L.ARMS[0]]["dokulmus"]
    assert cell["fd_pca16_ci95"] is not None and cell["fd_pca16_ci_contains_point"] is True
    assert "mean_fd_pca16" in pc["spearman_balanced_accuracy"] and "fd_pca16_filiz" in pc["spearman_class_recall"]
    keys9 = {f"{g}/{f}" for g in L.PRIMARY_GAPS for f in L.FAMILIES}
    for block, space in ((res["primary"], "vitb14"), (res["primary_protocol_space"], "vits14_cls")):
        assert block["space"] == space and set(block["holm_p"]) == keys9 and block["family_size"] == 9
    both = res["holm_both_spaces"]
    assert both["family_size"] == 18 and len(both["holm_p"]) == 18
    dev = res["protocol_deviation"]
    assert dev["protocol_space_present"] is True and "ViT-S/14 CLS" in dev["protocol_text"]
    assert res["all_ci_contain_point"] is True and res["allow_missing_vits14"] is False
    with open(out, "rb") as fh:
        raw = fh.read()
    assert b"\r" not in raw and json.loads(raw.decode("utf-8"))["format"] == "lockin-simreal-gap/2"
    with pytest.raises(SystemExit):
        L.cmd_gap(out, do_log=False, **SMALL)                                      # never overwritten


def test_gap_requires_protocol_space_unless_allowed(tmp_path, monkeypatch):
    _fake_project(tmp_path, monkeypatch)                                           # no ViT-S/14 files
    out = str(tmp_path / "gap.json")
    with pytest.raises(SystemExit, match="vits14_cls feature files missing"):
        L.cmd_gap(out, do_log=False, **SMALL)
    assert not os.path.exists(out)
    res = L.cmd_gap(out, do_log=False, allow_missing_vits14=True, **SMALL)
    assert res["spaces_missing"] == ["vits14_cls"] and set(res["spaces"]) == {"vitb14", "vitb14_cls"}
    assert res["primary_protocol_space"]["missing"] is True and res["holm_both_spaces"] is None
    assert res["protocol_deviation"]["protocol_space_present"] is False and res["allow_missing_vits14"] is True
    assert res["primary"]["family_size"] == 9


def test_gap_refuses_limited_or_misaligned_files(tmp_path, monkeypatch):
    _fake_project(tmp_path, monkeypatch, vits14=True)
    p = L.feat_path("simval", L.ARMS[3], "vitb14")
    keys, X, meta = L.load_feats(p)
    os.remove(p)
    L.save_feats(p, keys[::-1], keys[::-1], X[::-1], meta)
    with pytest.raises(SystemExit):
        L.cmd_gap(str(tmp_path / "gap.json"), do_log=False, **{**SMALL, "draws": 10})


def test_gap_refuses_wrong_model_file(tmp_path, monkeypatch):
    _fake_project(tmp_path, monkeypatch, vits14=True)
    p = L.feat_path("real", None, "vits14")
    keys, X, meta = L.load_feats(p)
    os.remove(p)
    L.save_feats(p, keys, keys, X, {**meta, "model": "vitb14"})
    with pytest.raises(SystemExit, match="expected vits14"):
        L.cmd_gap(str(tmp_path / "gap.json"), do_log=False, **{**SMALL, "draws": 10})


def test_main_parses_allow_missing_flag(monkeypatch):
    seen = {}
    monkeypatch.setattr(L, "cmd_gap", lambda **kw: seen.update(kw))
    L.main(["gap", "--allow-missing-vits14"])
    assert seen["allow_missing_vits14"] is True
    L.main(["gap"])
    assert seen["allow_missing_vits14"] is False


# --------------------------------------------------------------------------------------------- embedding copy
def _weights_present() -> bool:
    try:
        import p2_common as C
    except Exception:
        return False
    return (C.DINO_HUB / "hubconf.py").is_file() and C.DINO_CKPT.is_file()


@pytest.mark.skipif(not _weights_present(), reason="no local DINOv2 ViT-B/14 weights")
def test_cpu_copy_equals_p2_head_embed(tmp_path, monkeypatch):
    import torch
    from PIL import Image
    import p2_head as H
    rng = np.random.default_rng(0)
    paths = []
    for i, (w, h) in enumerate(((120, 160), (90, 200))):         # synthetic noise images, never a real crop
        p = str(tmp_path / f"s{i}.png")
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    torch.set_num_threads(2)
    net = L.load_model("vitb14", "cpu")
    mine = L.embed_replica(net, paths, "cpu", batch=2)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)   # run p2_head.embed itself on CPU
    ref = H.embed(net, paths)
    assert mine.shape == (2, 1536) and np.allclose(mine, ref, atol=1e-5)
