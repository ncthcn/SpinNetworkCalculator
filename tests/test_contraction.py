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
The tensor-contraction evaluator (spin_evaluator._ContractionPlan, used by
evaluate_terms_numeric) against the unchanged oracle
evaluate_terms_numeric_reference().

Contraction changes the summation ORDER, so the comparison is relative
1e-10, not ==. Every test also checks CONTRACTION_STATS: a silent fallback
to the nested loop would pass the value check while testing nothing.
"""

import math
import os

import numpy as np
import pytest

from src import spin_evaluator as se
from src.api import Graph, SpinNetwork
from src.spin_evaluator import (
    FormulaEvaluator,
    _unique_rows,
    choose_slices,
    elimination_order,
    evaluate_terms_numeric,
    evaluate_terms_numeric_compiled,
    evaluate_terms_numeric_reference,
)
from tests.ring_networks import ring_parent
from tests.test_terms_compiled import ring_probability_parts

REL = 1e-10


@pytest.fixture(scope="module")
def ev():
    evaluator = FormulaEvaluator(max_two_j=120, backend="serial", verbose=False)
    yield evaluator._ev
    evaluator.cleanup()


@pytest.fixture
def stats():
    """CONTRACTION_STATS, reset to zero for this test."""
    se.CONTRACTION_STATS.update(contracted=0, fallback=0, sliced=0)
    return se.CONTRACTION_STATS


def assert_close(new, ref):
    assert new == pytest.approx(ref, rel=REL, abs=1e-300)


# ---------------------------------------------------------------------------
# elimination_order (pure function)
# ---------------------------------------------------------------------------


def test_order_of_a_chain_never_builds_more_than_pairs():
    # a - b - c - d: eliminating an end first keeps every table 2-D.
    scopes = [{"a", "b"}, {"b", "c"}, {"c", "d"}]
    sizes = {"b": 10, "c": 10, "a": 10, "d": 10}
    order, peak = elimination_order(scopes, sizes)
    assert sorted(order) == ["a", "b", "c", "d"]
    assert peak == 100
    assert order[0] in ("a", "d")


def test_order_of_a_star_eliminates_the_leaves_first():
    # Eliminating the hub first would build a 4-axis table (10^4).
    scopes = [{"hub", "x"}, {"hub", "y"}, {"hub", "z"}]
    sizes = {"hub": 10, "x": 10, "y": 10, "z": 10}
    order, peak = elimination_order(scopes, sizes)
    assert order[-1] == "hub" or order.index("hub") >= 2
    assert peak == 100


def test_order_prefers_the_smaller_domain():
    scopes = [{"big", "small"}]
    order, peak = elimination_order(scopes, {"big": 50, "small": 2})
    assert peak == 100 and len(order) == 2


def test_order_with_no_factors_and_no_variables():
    assert elimination_order([], {}) == ([], 1)
    assert elimination_order([], {"a": 7}) == (["a"], 7)


def test_unique_rows_matches_numpy():
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 5, size=(500, 6))
    distinct, inverse = _unique_rows(rows)
    assert (distinct[inverse] == rows).all()
    assert len(distinct) == len(np.unique(rows, axis=0))


# ---------------------------------------------------------------------------
# choose_slices (pure function)
# ---------------------------------------------------------------------------


def peak_after_slicing(scopes, sizes, sliced):
    """Peak of the elimination once every sliced variable has size 1."""
    return elimination_order(scopes, {**sizes, **{v: 1 for v in sliced}})[1]


def test_no_slices_when_the_peak_already_fits():
    assert choose_slices([{"a", "b"}], {"a": 10, "b": 10}, cap=100) == []


def test_slices_the_variable_that_shrinks_the_peak_most():
    # One table {a, b}: slicing a (100 values) leaves 2, slicing b leaves 100.
    assert choose_slices([{"a", "b"}], {"a": 100, "b": 2}, cap=50) == ["a"]


def test_slices_as_few_values_as_possible_when_one_variable_suffices():
    # Each of a, b, c alone brings 6000 under 700; a has the fewest values.
    sizes = {"a": 10, "b": 20, "c": 30}
    assert choose_slices([{"a", "b", "c"}], sizes, cap=700) == ["a"]


@pytest.mark.parametrize("cap", [1, 5, 50, 500, 5000])
def test_slicing_always_meets_the_cap(cap):
    # A 4-clique plus a tail: like the 5-variable 6j of the 4-end norms.
    scopes = [{"a", "b", "c", "d"}, {"a", "e"}, {"e", "f"}, {"b", "c"}]
    sizes = {"a": 9, "b": 7, "c": 11, "d": 5, "e": 13, "f": 3}
    sliced = choose_slices(scopes, sizes, cap)
    assert peak_after_slicing(scopes, sizes, sliced) <= cap
    assert len(sliced) == len(set(sliced))          # never the same one twice
    # Greedy is minimal at the last step: dropping its last pick breaks the cap
    if sliced:
        assert peak_after_slicing(scopes, sizes, sliced[:-1]) > cap


# ---------------------------------------------------------------------------
# Whole norms vs the oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,ring,leg,i,k,c", [
    (4, 0.5, 1.0, 0, 1, 1.0),   # planar reconnection
    (4, 0.5, 1.0, 0, 2, 1.0),   # non-planar: chirality + sign coefficients
    (5, 0.5, 1.0, 0, 2, 0.0),
    (6, 1.0, 1.0, 0, 3, 2.0),
    (6, 1.5, 1.0, 1, 4, 1.0),   # half-integer ring spin
])
def test_ring_norms_match_reference(ev, stats, n, ring, leg, i, k, c):
    for role, part in ring_probability_parts(n, ring, leg, i, k, c).items():
        if part._terms is None:
            continue
        assert_close(
            evaluate_terms_numeric(part._terms, None, ev),
            evaluate_terms_numeric_reference(part._terms, None, ev),
        )
    assert stats["contracted"] > 0 and stats["fallback"] == 0


@pytest.mark.parametrize("a,b", [
    (0.5, 1.0), (1.0, 1.0), (1.5, 2.0), (1.0, 0.5), (2.0, 2.0),
    (2.5, 1.5), (3.0, 0.5),
])
def test_symbolic_labels_match_reference(ev, stats, a, b):
    terms = SpinNetwork(Graph(ring_parent(4, "a", "b"))).evaluate_symbolic()._terms
    variables = {"a": a, "b": b}
    assert_close(
        evaluate_terms_numeric(terms, variables, ev),
        evaluate_terms_numeric_reference(terms, variables, ev),
    )
    assert stats["fallback"] == 0


@pytest.mark.parametrize("a,b", [(0.5, 3.0), (1.0, 0.5 + 2.0), (0.5, 0.5)])
def test_forbidden_or_parity_violating_points_give_zero(ev, a, b):
    """Violated triangle (a, a, b) or a non-integer vertex sum: exactly 0."""
    terms = SpinNetwork(Graph(ring_parent(4, "a", "b"))).evaluate_symbolic()._terms
    variables = {"a": a, "b": b}
    ref = evaluate_terms_numeric_reference(terms, variables, ev)
    new = evaluate_terms_numeric(terms, variables, ev)
    assert new == ref == 0.0


def test_fallback_above_the_size_cap_is_bit_identical(ev, stats, monkeypatch):
    monkeypatch.setattr(se, "_CONTRACTION_MAX_ENTRIES", 0)
    for part in ring_probability_parts(6, 1.0, 1.0, 0, 3, 2.0).values():
        if part._terms is None:
            continue
        assert evaluate_terms_numeric(part._terms, None, ev) == (
            evaluate_terms_numeric_compiled(part._terms, None, ev)
        )
    assert stats["fallback"] > 0 and stats["contracted"] == 0


@pytest.mark.parametrize("cap", [1, 3, 8])
def test_sliced_contraction_matches_reference(ev, stats, monkeypatch, cap):
    """A tiny cap forces slicing (cap = 1 slices every variable): the
    result must not change, and the nested loop must never be needed."""
    monkeypatch.setattr(se, "_CONTRACTION_MAX_ENTRIES", cap)
    for part in ring_probability_parts(6, 1.0, 1.0, 0, 3, 2.0).values():
        if part._terms is None:
            continue
        assert_close(
            evaluate_terms_numeric(part._terms, None, ev),
            evaluate_terms_numeric_reference(part._terms, None, ev),
        )
    assert stats["sliced"] > 0 and stats["fallback"] == 0


def test_evaluation_error_is_still_raised(ev):
    """An unbound free label: the fallback re-raises the usual error."""
    terms = SpinNetwork(Graph(ring_parent(4, "a", "b"))).evaluate_symbolic()._terms
    with pytest.raises(ValueError, match="Unbound variable"):
        evaluate_terms_numeric(terms, {"a": 1.0}, ev)


# ---------------------------------------------------------------------------
# The 4-end network (6 pairs): its norms have 15 F-variables and one 6j
# spanning 5 of them, so from X ~ 18 the contraction must be sliced.
# ---------------------------------------------------------------------------

TREE4 = os.path.join(os.path.dirname(__file__), "..", "runs",
                     "4x2-ends-delta_classical.tree")
PAIRS4 = ("xy", "xz", "yz", "xw", "yw", "zw")


def scan_point4(X, N):
    """Spin point of the 4-end scan with every angle pi/3 (floor(N cos) = f)."""
    f = math.floor(N * math.cos(math.pi / 3) + 1e-9)
    spins = dict(x=X, y=X, z=X, w=X, k=X, e=X)
    spins.update({f"n_{ij}": N for ij in PAIRS4})
    spins.update(xnxy_p=X - N + f, y_p=X + f, wnxw_p=X + 2 * f - N,
                 w_p=X + f, znzw_p=X + 2 * f - N, z_p=X + f)
    return spins


@pytest.mark.skipif(not os.path.exists(TREE4), reason="runs/ is local data")
def test_sliced_parent_norm_of_the_4_end_network(ev, stats, monkeypatch):
    """‖n0‖ at X = 12 (peak 8.8e6 entries): forcing slicing with a cap of
    1e6 gives the unsliced value. (The nested-loop oracle is far too slow
    for a 15-F norm; the contraction itself is checked against it above.)
    order_trials=1: the fixed reduction order, whose large tables are what
    this test needs; the searched order of reduction_order.py fits the cap."""
    from src.api import load_tree

    _, nets = load_tree(TREE4)
    n0 = nets["n0"].evaluate_symbolic(order_trials=1)
    spins = scan_point4(12.0, 2.0)
    unsliced = evaluate_terms_numeric(n0._terms, spins, ev)
    assert stats["sliced"] == 0 and stats["fallback"] == 0
    monkeypatch.setattr(se, "_CONTRACTION_MAX_ENTRIES", 1_000_000)
    assert_close(evaluate_terms_numeric(n0._terms, spins, ev), unsliced)
    assert stats["sliced"] > 0 and stats["fallback"] == 0
