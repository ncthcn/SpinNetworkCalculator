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
    se.CONTRACTION_STATS.update(contracted=0, fallback=0)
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


def test_evaluation_error_is_still_raised(ev):
    """An unbound free label: the fallback re-raises the usual error."""
    terms = SpinNetwork(Graph(ring_parent(4, "a", "b"))).evaluate_symbolic()._terms
    with pytest.raises(ValueError, match="Unbound variable"):
        evaluate_terms_numeric(terms, {"a": 1.0}, ev)


# ---------------------------------------------------------------------------
# The real delta-classicality norms (only where the local tree exists)
# ---------------------------------------------------------------------------

TREE = os.path.join(os.path.dirname(__file__), "..", "runs", "delta_classical.tree")


def scan_point(X, N):
    """The spin point of the scan: x=y=z=X, n's=N, primes=X+floor(N/2)."""
    xp = X + math.floor(N * math.cos(math.pi / 3))
    return dict(x=X, y=X, z=X, n=N, n_p=N, n_pp=N, x_p=xp, y_p=xp, z_p=xp)


@pytest.mark.skipif(not os.path.exists(TREE), reason="runs/ is local data")
@pytest.mark.parametrize("X,N", [(4, 2), (5, 2), (6, 3), (7.5, 3), (6, 5), (6, 6)])
def test_delta_classical_norms_match_reference(ev, stats, X, N):
    from src.api import calculate_probability, load_tree
    from src.scan_cache import probability_parts

    _, nets = load_tree(TREE)
    parts = probability_parts(calculate_probability(nets["n1xy"], nets["n2xy"]))
    for role, part in parts:
        if part._terms is None:
            continue
        spins = scan_point(X, N)
        assert_close(
            evaluate_terms_numeric(part._terms, spins, ev),
            evaluate_terms_numeric_reference(part._terms, spins, ev),
        )
    assert stats["fallback"] == 0
