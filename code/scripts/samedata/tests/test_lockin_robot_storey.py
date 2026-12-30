"""Tests of lockin_robot_storey.py helpers."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lockin_robot_storey as M  # noqa: E402


def test_sim_share_below_tau_is_strict():
    P = np.array([[0.9, 0.1, 0.0], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    assert M.share_below(P, 0.9) == pytest.approx(1 / 3)
    assert M.share_below(P, 1.0) == pytest.approx(2 / 3)
    assert M.share_below(P, 0.0) == 0.0


def test_split_by_storey():
    cor = [1, 0, 1, 1, 0]
    assert M.split([2, 3], cor) == [[1, 0], [1, 1, 0]]
    with pytest.raises(ValueError):
        M.split([2, 2], cor)
