#     SPDX-License-Identifier: GPL-3.0-or-later
#     Copyright (C) 2026, N. Cohen, University of Vienna & IQOQI Vienna

#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.

#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.

#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
6j families by three-term recursion (src/wigner_recursion.py) against
wigxjpf, and the contraction evaluator with recursion forced on.
"""

import numpy as np
import pytest

from src import spin_evaluator as se
from src.wigner_recursion import (
    forward_sweep,
    recursion_coefficients,
    sixj_sequences,
)
from tests.test_terms_compiled import ring_probability_parts


@pytest.fixture(scope="module")
def ev():
    """Keeps the wigxjpf tables allocated (2j up to 400) for the module."""
    evaluator = se.FormulaEvaluator(max_two_j=400, backend="serial", verbose=False)
    yield evaluator._ev
    evaluator.cleanup()


def exact(rows):
    """Exact 6j of each (2j) row, from wigxjpf."""
    return np.array([se._wig6jj_cached(*r) for r in np.asarray(rows).tolist()])


def random_families(rng, n, two_j_max):
    """n random (j2, j3, l1, l2, l3) in 2j units, with their j1 ranges."""
    tj2, tj3, tl1, tl2, tl3 = rng.integers(0, two_j_max, (5, n))
    tl3 = np.abs(tl3 - (tj2 + tj3 + tl2 + tl3) % 2)  # parity-consistent
    lo = np.maximum(abs(tj2 - tj3), abs(tl2 - tl3))
    hi = np.minimum(tj2 + tj3, tl2 + tl3)
    ok = (
        (lo <= hi)
        & se._triangle_ok(tl1, tj2, tl3)
        & se._triangle_ok(tl1, tl2, tj3)
    )
    length = np.where(ok, (hi - lo) // 2 + 1, 0)
    return lo, length, tj2, tj3, tl1, tl2, tl3


def worst_error(values, lo, length, *others):
    """max over sequences of max|recursion - exact| / max|exact|."""
    worst = 0.0
    for s in np.flatnonzero(length):
        j1 = lo[s] + 2 * np.arange(length[s])
        rows = np.column_stack([j1] + [np.full(length[s], x[s]) for x in others])
        truth = exact(rows)
        # An all-zero family would give 0/0 = nan, and max(0.0, nan) is
        # 0.0: the comparison would silently check nothing.
        assert np.abs(truth).max() > 0, f"family {s} is identically 0"
        worst = max(worst, np.abs(values[s, : length[s]] - truth).max()
                    / np.abs(truth).max())
    return worst


def test_coefficients_satisfy_the_recurrence(ev):
    """A f(j1+1) + B f(j1) + C f(j1-1) = 0 on exact values."""
    j2, j3, l1, l2, l3 = 3.0, 2.5, 2.0, 3.5, 2.0
    J = np.arange(2.0, 5.0)  # interior points of the range 0.5..5.5
    A, B, C = recursion_coefficients(J, j2, j3, l1, l2, l3)

    def f(j):
        """{j j2 j3; l1 l2 l3} from wigxjpf."""
        return exact([[int(2 * x) for x in (j, j2, j3, l1, l2, l3)]])[0]

    for i, j in enumerate(J):
        residual = A[i] * f(j + 1) + B[i] * f(j) + C[i] * f(j - 1)
        assert abs(residual) <= 1e-12 * (abs(A[i]) + abs(B[i]) + abs(C[i]))


def test_forward_sweep_respects_each_rows_length():
    """Entries past a row's length stay 0; lengths 0, 1 and 2 are legal."""
    rng = np.random.default_rng(3)
    A = rng.uniform(1, 2, (4, 5))
    B = rng.uniform(-1, 1, (4, 5))
    C = rng.uniform(1, 2, (4, 5))
    length = np.array([0, 1, 2, 5])
    f = forward_sweep(A, B, C, np.ones(4), np.full(4, 0.5), length)
    assert f.shape == (4, 5)
    for s, n in enumerate(length):
        assert (f[s, n:] == 0).all()
    assert f[1, 0] == 1.0 and f[2, 1] == 0.5
    # Row 3 follows the recurrence: f[k+1] = -(B f[k] + C f[k-1]) / A.
    for k in range(1, 4):
        expected = -(B[3, k] * f[3, k] + C[3, k] * f[3, k - 1]) / A[3, k]
        assert f[3, k + 1] == pytest.approx(expected, rel=1e-15)


@pytest.mark.parametrize("two_j_max,tolerance", [
    (10, 1e-13),     # small spins, many j1min = 0 cases (exact seeds)
    (40, 1e-13),
    (120, 1e-11),    # rounding grows with the number of recursion steps
    (200, 1e-11),    # j up to 100
])
def test_sequences_match_wigxjpf(ev, two_j_max, tolerance):
    rng = np.random.default_rng(two_j_max)
    lo, length, *others = random_families(rng, 300, two_j_max)
    assert length.any()
    with np.errstate(all="ignore"):
        values = sixj_sequences(lo, length, *others, exact)
    assert worst_error(values, lo, length, *others) <= tolerance


def test_sequences_of_length_one_and_two(ev):
    # 2j units. Family 0: {j1 0 2; 3/2 3/2 3/2}, j1 = 2 only (length 1).
    # Family 1: {j1 1/2 1; 1/2 1/2 1}, j1 = 1/2, 3/2 (length 2).
    lo = np.array([4, 1])
    length = np.array([1, 2])
    others = [np.array(x) for x in ([0, 1], [4, 2], [3, 1], [3, 1], [3, 2])]
    values = sixj_sequences(lo, length, *others, exact)
    assert worst_error(values, lo, length, *others) <= 1e-14


@pytest.mark.parametrize("p", range(6))
def test_permutation_keeps_the_6j_value(ev, p):
    rng = np.random.default_rng(p)
    for row in rng.integers(0, 16, (200, 6)).tolist():
        moved = [row[i] for i in se._sixj_permutation(p)]
        assert moved[0] == row[p]
        assert se._wig6jj_cached(*moved) == pytest.approx(
            se._wig6jj_cached(*row), abs=1e-15
        )


@pytest.mark.parametrize("n,ring,leg,i,k,c", [
    (4, 0.5, 1.0, 0, 2, 1.0),
    (6, 1.0, 1.0, 0, 3, 2.0),
    (6, 1.5, 1.0, 1, 4, 1.0),
])
def test_norms_with_recursion_forced_on(ev, monkeypatch, n, ring, leg, i, k, c):
    """Every eligible 6j table goes through the recursion: same norms."""
    monkeypatch.setattr(se, "_RECURSION_MIN_ENTRIES", 0)
    monkeypatch.setattr(se, "_RECURSION_MIN_LENGTH", 1)
    se.CONTRACTION_STATS.update(recursion_tables=0, recursion_rejected=0)
    for part in ring_probability_parts(n, ring, leg, i, k, c).values():
        if part._terms is None:
            continue
        assert se.evaluate_terms_numeric(part._terms, None, ev) == pytest.approx(
            se.evaluate_terms_numeric_reference(part._terms, None, ev),
            rel=1e-10, abs=1e-300,
        )
    assert se.CONTRACTION_STATS["recursion_tables"] > 0
    assert se.CONTRACTION_STATS["recursion_rejected"] == 0
