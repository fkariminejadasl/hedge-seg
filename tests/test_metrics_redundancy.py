"""Redundancy of hedge_seg/metrics.py on lines whose answer is known."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hedge_seg.metrics import buffered_length_redundancy  # noqa: E402

GT = [np.array([[0.0, 0.0], [400.0, 0.0]])]
RADIUS = 40.0  # 10 m at 25 cm per pixel


def test_same_line_is_not_redundant():
    assert abs(buffered_length_redundancy(GT, GT, RADIUS)) < 1e-9


def test_offset_line_is_not_redundant():
    pred = [np.array([[0.0, 20.0], [400.0, 20.0]])]
    assert abs(buffered_length_redundancy(pred, GT, RADIUS)) < 1e-9


def test_line_folded_back_is_half_redundant():
    pred = [np.array([[0.0, 0.0], [400.0, 0.0], [0.0, 5.0]])]
    assert abs(buffered_length_redundancy(pred, GT, RADIUS) - 0.5) < 0.01


def test_two_lines_on_one_hedge_are_half_redundant():
    pred = [GT[0], GT[0] + [0.0, 10.0]]
    assert abs(buffered_length_redundancy(pred, GT, RADIUS) - 0.5) < 0.01


def test_nothing_matched_is_none():
    far = [np.array([[0.0, 900.0], [400.0, 900.0]])]
    assert buffered_length_redundancy(far, GT, RADIUS) is None
    assert buffered_length_redundancy([], GT, RADIUS) is None


def test_self_overlap():
    from hedge_seg.metrics import self_overlap

    radius = 20.0  # 5 m
    # One straight line: no part lies near another part.
    assert self_overlap(GT, radius) == 0.0
    # Folded back on itself, 5 px apart: almost all of it overlaps.
    folded = [np.array([[0.0, 0.0], [400.0, 0.0], [0.0, 5.0]])]
    assert self_overlap(folded, radius) > 0.85
    # Two lines on one hedge: all of it overlaps.
    assert self_overlap([GT[0], GT[0] + [0.0, 10.0]], radius) > 0.99
    # Two lines 100 m apart: nothing overlaps.
    assert self_overlap([GT[0], GT[0] + [0.0, 400.0]], radius) == 0.0
    assert self_overlap([], radius) is None
