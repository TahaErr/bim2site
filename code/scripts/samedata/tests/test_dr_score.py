"""Tests for dr_score (addendum C comparisons on the held-out drone evaluation)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dr_score as S  # noqa: E402


def _rows():
    out = []
    for lvl in ("low", "mid"):
        for s in range(1000, 1010):
            out.append(dict(policy="greedy", seed=None, level=lvl, storey_seed=s, columns_viewed=10, path_m=100.0,
                            columns_reachable=12, refused=4, success=False, steps=50))
            out.append(dict(policy="hybrid", seed=0, level=lvl, storey_seed=s, columns_viewed=12, path_m=90.0 + s % 2,
                            columns_reachable=12, refused=1, success=True, steps=40))
    return out


def test_paired_difference_is_matched_by_storey_and_level():
    d = S.paired(_rows(), "hybrid", "greedy", "columns_viewed", level="low")
    assert d["n"] == 10
    assert d["mean"] == 2.0
    assert d["lo"] == 2.0 and d["hi"] == 2.0


def test_bootstrap_is_seeded_and_brackets_the_mean():
    a = S.paired(_rows(), "hybrid", "greedy", "path_m", level=None)
    b = S.paired(_rows(), "hybrid", "greedy", "path_m", level=None)
    assert a == b
    assert a["n"] == 20
    assert a["lo"] <= a["mean"] <= a["hi"]
    assert np.isclose(a["mean"], -9.5)


def test_coverage_share_uses_reachable_columns():
    g = S.group_means(_rows())
    key = ("greedy", "low")
    assert np.isclose(g[key]["coverage"], 10 / 12)
