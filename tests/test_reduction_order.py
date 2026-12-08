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
The reduction-order search (src/reduction_order.py) and the choice among
equivalent formulas at evaluation time (spin_evaluator.cheapest_terms).

What must hold: every order gives the same norm (checked against the strand
oracle for non-planar graphs), the search never returns a formula costlier
than the fixed order and always keeps the fixed order, and the same graph
always gives the same formulas.
"""

import copy
import math
import os
import random

import networkx as nx
import pytest

from src import spin_evaluator as se
from src.api import Graph, UnitArg
from src.gluer import glue_open_edges
from src.graph_reducer import F_COUNTER, reduce_all_cycles
from src.reduction_order import (
    SKIP_BELOW,
    formula_cost,
    keep_cheapest,
    reduced_terms,
    search_reduction_order,
    term_scopes,
)
from src.ribbon_reducer import RibbonGraph, _all_shortest_cycles, _shortest_cycle
from src.spin_evaluator import (
    FormulaEvaluator,
    cheapest_terms,
    elimination_order,
    elimination_work,
    maximal_scopes,
)
from tests.ring_networks import ring_child, ring_parent
from tests.test_contraction import TREE4, scan_point4
from tests.test_ribbon_reducer import (
    NON_ADJACENT,
    oracle_norm,
    quiet,
    signed_value_of_terms,
)


@pytest.fixture(scope="module")
def ring8_child():
    """Non-planar (legs 0 and 4 merged); the fixed order costs ~30x more
    than the best one the search finds, so the search really runs."""
    return ring_child(ring_parent(8, 1.0, 1.0), 0, 4, 1.0)[0]


def coeffs_repr(terms):
    """Comparable text of a term list (the coefficients only: a term's
    "graph" is an object whose repr holds its address)."""
    return repr([t["coeffs"] for t in terms])


# ---------------------------------------------------------------------------
# 1. The cost model
# ---------------------------------------------------------------------------


def naive_work(scopes, sizes):
    """elimination_work() without maximal_scopes(): every scope is kept."""
    order, _peak = elimination_order(scopes, sizes)
    scopes = [frozenset(s) for s in scopes]
    work = 0
    for var in order:
        union = frozenset().union(*(s for s in scopes if var in s)) | {var}
        work += math.prod(sizes[v] for v in union)
        scopes = [s for s in scopes if var not in s] + [union - {var}]
    return work


def test_maximal_scopes_drops_duplicates_and_contained_scopes():
    scopes = [{"a"}, {"a", "b"}, {"b", "a"}, {"c"}, {"b", "c", "d"}]
    assert maximal_scopes(scopes) == [frozenset("bcd"), frozenset("ab")]


@pytest.mark.parametrize("seed", range(20))
def test_dropping_contained_scopes_changes_no_elimination_step(seed):
    rng = random.Random(seed)
    names = [f"F_{i}" for i in range(8)]
    scopes = [set(rng.sample(names, rng.randint(1, 4))) for _ in range(12)]
    sizes = {v: rng.randint(1, 9) for v in names}
    assert elimination_order(maximal_scopes(scopes), sizes) == elimination_order(
        scopes, sizes
    )
    assert elimination_work(scopes, sizes) == naive_work(scopes, sizes)


def test_work_of_a_chain_by_hand():
    # a - b - c with 2, 3, 4 values: summing out a builds (a, b) = 6 entries,
    # then b builds (b, c) = 12 (a tie with c, broken by the order of sizes),
    # then c builds 4.
    assert elimination_work([{"a", "b"}, {"b", "c"}], {"a": 2, "b": 3, "c": 4}) == 22


def test_work_without_any_variable():
    assert elimination_work([], {}) == 0
    assert elimination_work([], {"a": 5}) == 5


def test_term_scopes_reads_every_field_and_whole_names():
    coeffs = [
        {"type": "theta", "args": ("F_1", "xF_1", "F_12"), "power": 0.5},
        {
            "type": "sum",
            "index": "F_3",
            "range2": {"symbolic": True, "symbolic_Fmin": "abs(F_1 - y)",
                       "symbolic_Fmax": "F_12 + y"},
        },
        {"type": "delta", "fixed": {"j": "y"}, "power": 1},
    ]
    assert term_scopes(coeffs) == [
        frozenset({"F_1", "F_12"}),
        frozenset({"F_1", "F_3", "F_12"}),
    ]


# ---------------------------------------------------------------------------
# 2. The bounded heap of the search
# ---------------------------------------------------------------------------


def test_keep_cheapest_keeps_the_cheapest_of_a_stream():
    """Many equal costs, and terms that cannot be ordered (dicts): a heap
    that ever compared two `terms` would raise TypeError here."""
    rng = random.Random(1)
    stream = [(rng.randint(0, 20), t) for t in range(200)]
    heap = []
    for cost, t in stream:
        keep_cheapest(heap, 5, cost, t, {"trial": t})
        assert len(heap) <= 5
    kept = sorted((-neg_cost, -neg_trial) for neg_cost, neg_trial, _terms in heap)
    assert kept == sorted(stream)[:5]  # (cost, trial): the earlier trial wins ties


def test_keep_cheapest_prefers_the_earlier_trial_on_equal_cost():
    heap = []
    keep_cheapest(heap, 1, 7, 0, ["fixed order"])
    keep_cheapest(heap, 1, 7, 3, ["later order"])
    assert heap == [(-7, 0, ["fixed order"])]


def test_keep_cheapest_below_capacity_keeps_everything():
    heap = []
    for t, cost in enumerate([5, 3, 9]):
        keep_cheapest(heap, 10, cost, t, [t])
    assert sorted(heap, reverse=True) == [(-3, -1, [1]), (-5, 0, [0]), (-9, -2, [2])]


# ---------------------------------------------------------------------------
# 3. Every order gives the same norm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,ring,leg,i,k", NON_ADJACENT[:3])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_non_planar_order_matches_the_oracle(n, ring, leg, i, k, seed):
    child, _meta = ring_child(ring_parent(n, ring, leg), i, k, 1.0)
    terms = quiet(reduce_all_cycles, glue_open_edges(child), random.Random(seed))
    assert signed_value_of_terms(terms) == pytest.approx(oracle_norm(child), rel=1e-9)


@pytest.mark.parametrize(
    "graph",
    [ring_parent(6, 1.0, 1.0), ring_child(ring_parent(6, 1.0, 1.0), 0, 1, 1.0)[0]],
    ids=["ring6", "ring6-adjacent-legs"],
)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_planar_order_matches_the_fixed_order(graph, seed):
    glued = glue_open_edges(graph)
    assert nx.check_planarity(glued)[0]  # the planar reducer is exercised
    fixed = signed_value_of_terms(quiet(reduce_all_cycles, glued))
    other = signed_value_of_terms(quiet(reduce_all_cycles, glued, random.Random(seed)))
    assert other == pytest.approx(fixed, rel=1e-9)


def test_all_shortest_cycles_are_shortest_distinct_and_reproducible(ring8_child):
    def cycles():
        rg = RibbonGraph.from_networkx(glue_open_edges(ring8_child))
        return _all_shortest_cycles(rg)

    found = cycles()
    shortest = _shortest_cycle(RibbonGraph.from_networkx(glue_open_edges(ring8_child)))
    assert found and {len(c) for c in found} == {len(shortest)}
    assert len({frozenset(eid for eid, _end in c) for c in found}) == len(found)
    assert found == cycles()


# ---------------------------------------------------------------------------
# 4. The search
# ---------------------------------------------------------------------------


def test_search_keeps_the_fixed_order_and_is_never_costlier(ring8_child):
    glued = glue_open_edges(ring8_child)
    F_COUNTER["value"] = 0
    candidates, info = quiet(search_reduction_order, glued)
    F_COUNTER["value"] = 0
    fixed = quiet(reduced_terms, glued)

    assert info["fixed_cost"] > SKIP_BELOW and info["trials"] > 1
    costs = [formula_cost(c) for c in candidates]
    assert costs[0] == info["cost"] < info["fixed_cost"] == formula_cost(fixed)
    assert costs[0] == min(costs)
    assert any(coeffs_repr(c) == coeffs_repr(fixed) for c in candidates)


def test_search_is_reproducible(ring8_child):
    runs = []
    for _ in range(2):
        F_COUNTER["value"] = 100
        candidates, info = quiet(search_reduction_order, glue_open_edges(ring8_child))
        runs.append(([coeffs_repr(c) for c in candidates], info, F_COUNTER["value"]))
    assert runs[0] == runs[1]


def test_f_counter_ends_past_every_name_used(ring8_child):
    F_COUNTER["value"] = 50
    candidates, _info = quiet(search_reduction_order, glue_open_edges(ring8_child))
    used = {
        int(name[2:])
        for terms in candidates
        for t in terms
        for scope in term_scopes(t["coeffs"])
        for name in scope
    }
    assert min(used) > 50 and F_COUNTER["value"] >= max(used)


def test_cheap_graphs_are_not_searched():
    glued = glue_open_edges(ring_parent(6, 1.0, 1.0))
    candidates, info = quiet(search_reduction_order, glued)
    assert len(candidates) == 1 and info["trials"] == 1
    assert info["fixed_cost"] <= SKIP_BELOW


def test_one_trial_is_the_fixed_order(ring8_child):
    candidates, info = quiet(search_reduction_order, glue_open_edges(ring8_child), 1)
    assert len(candidates) == 1
    assert info["trials"] == 1 and info["chosen"] == 0
    assert info["cost"] == info["fixed_cost"]


# ---------------------------------------------------------------------------
# 5. Formulas: every candidate is the norm, and the cheapest is evaluated
# ---------------------------------------------------------------------------


def test_every_candidate_of_a_formula_is_the_norm(ring8_child):
    formula = quiet(Graph(ring8_child).evaluate_symbolic)
    fixed = quiet(Graph(ring8_child).evaluate_symbolic, 1)
    assert formula.reduction_info["cost"] < formula.reduction_info["fixed_cost"]
    assert fixed._order_candidates is None
    assert len(formula._order_candidates) >= 2
    assert formula._order_candidates[0] is formula._terms

    ev = FormulaEvaluator(max_two_j=60, backend="serial", verbose=False)
    try:
        expected = quiet(ev.evaluate_terms, fixed._terms)
        for terms in formula._order_candidates:
            assert quiet(ev.evaluate_terms, terms) == pytest.approx(expected, rel=1e-9)
    finally:
        ev.cleanup()
    assert quiet(formula.evaluate_numeric) == pytest.approx(abs(expected), rel=1e-9)


def test_cheapest_terms_picks_the_least_work(ring8_child, monkeypatch):
    candidates = quiet(Graph(ring8_child).evaluate_symbolic)._order_candidates
    works = [sum(se._contraction_plan_for(t).work({}) for t in c) for c in candidates]
    monkeypatch.setattr(se, "_CHOICE_MIN_WORK", 0)  # always compare
    best = cheapest_terms(candidates, None)
    assert works[next(i for i, c in enumerate(candidates) if c is best)] == min(works)

    twin = copy.deepcopy(candidates[0])  # same work: the first one wins the tie
    assert cheapest_terms([twin, candidates[0]], None) is twin


def test_cheapest_terms_skips_the_comparison_for_cheap_work(ring8_child, monkeypatch):
    candidates = quiet(Graph(ring8_child).evaluate_symbolic)._order_candidates
    monkeypatch.setattr(se, "_CHOICE_MIN_WORK", math.inf)
    reversed_candidates = candidates[::-1]
    assert cheapest_terms(reversed_candidates, None) is reversed_candidates[0]


@pytest.mark.skipif(not os.path.exists(TREE4), reason="runs/ is local data")
def test_parent_norm_of_the_4_end_network():
    """The case that motivated the search: ‖n0‖ is ~75x cheaper by the
    uniform cost (and 70x faster at X = 18), with the same value."""
    from src.api import load_tree

    _, nets = load_tree(TREE4)
    fixed = quiet(nets["n0"].evaluate_symbolic, 1)
    searched = quiet(nets["n0"].evaluate_symbolic)
    assert searched.reduction_info["cost"] * 10 < searched.reduction_info["fixed_cost"]

    spins = scan_point4(9.0, 1.0)
    values = [
        quiet(f.evaluate_numeric, [UnitArg(a.label, spins[a.label]) for a in args])
        for f, args in ((fixed, fixed.get_args()), (searched, searched.get_args()))
    ]
    assert values[1] == pytest.approx(values[0], rel=1e-10)
