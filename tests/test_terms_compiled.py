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
The compiled terms evaluator (spin_evaluator._TermPlan) must give EXACTLY the
numbers of the original implementation, which is kept as
evaluate_terms_numeric_reference() for this purpose.  Both perform the same
floating-point operations in the same order, so equality is bit-for-bit
(==, not approx).
"""

import math

import networkx as nx
import pytest
import sympy

from src.api import Graph, SpinNetwork, calculate_probability
from src.scan_cache import probability_parts
from src.spin_evaluator import (
    FormulaEvaluator,
    _compile_arg,
    _compile_range,
    _plan_for,
    _resolve_arg,
    _resolve_sum_range,
    evaluate_terms_numeric_compiled,
    evaluate_terms_numeric_reference,
)
from tests.ring_networks import ring_child, ring_parent


@pytest.fixture(scope="module")
def ev():
    evaluator = FormulaEvaluator(max_two_j=80, backend="serial", verbose=False)
    yield evaluator._ev
    evaluator.cleanup()


# ---------------------------------------------------------------------------
# Argument compilation
# ---------------------------------------------------------------------------

BOUND = {"n": 2.0, "n_p": 1.5, "x": 5.0, "x_p": 6.0, "F_3": 2.5, "a - n": 9.0}

ARGUMENTS = [
    3,                                  # python int
    2.5,                                # python float
    "x",                                # bare variable name
    "n_p",
    "a - n",                            # composite label registered as ONE variable
    "-n + x_p - 0.5",                   # expression string
    "2*F_3 + n",
    sympy.Symbol("n") + sympy.Rational(1, 2),   # live sympy expression
    sympy.Symbol("x") - sympy.Symbol("n"),
    sympy.Float(1.5),
]


@pytest.mark.parametrize("val", ARGUMENTS, ids=repr)
def test_compiled_argument_equals_reference(val):
    assert _compile_arg(val)(dict(BOUND)) == _resolve_arg(val, dict(BOUND))


@pytest.mark.parametrize("val", ["missing_name", "n + missing", None, "((", "n +"],
                         ids=repr)
def test_unresolvable_argument_raises_the_same_error(val):
    with pytest.raises(ValueError, match="Unbound variable") as ref:
        _resolve_arg(val, dict(BOUND))
    with pytest.raises(ValueError, match="Unbound variable") as new:
        _compile_arg(val)(dict(BOUND))
    assert str(new.value) == str(ref.value)


def test_compiled_primed_name_is_sanitised():
    bound = {"n_p": 4.0}
    assert _compile_arg("n'")(bound) == _resolve_arg("n'", bound) == 4.0


@pytest.mark.parametrize("info", [
    {"Fmin": 2, "Fmax": 9},
    {"symbolic": True, "symbolic_Fmin": "max(abs(x - n), abs(n_p - 1))",
     "symbolic_Fmax": "min(x + n, n_p + F_3)"},
    {},
])
def test_compiled_range_equals_reference(info):
    assert _compile_range(info)(dict(BOUND)) == _resolve_sum_range(info, dict(BOUND))


# ---------------------------------------------------------------------------
# Whole terms
# ---------------------------------------------------------------------------


def ring_probability_parts(n, ring, leg, i, k, c):
    parent_graph = ring_parent(n, ring, leg)
    parent = SpinNetwork(Graph(parent_graph))
    child_graph, meta = ring_child(parent_graph, i, k, c)
    child = parent.transition_from_metadata(child_graph, meta)
    return dict(probability_parts(calculate_probability(parent, child)))


@pytest.mark.parametrize("n,ring,leg,i,k,c", [
    (4, 0.5, 1.0, 0, 1, 1.0),   # planar reconnection
    (4, 0.5, 1.0, 0, 2, 1.0),   # non-planar: chirality + sign coefficients
    (5, 0.5, 1.0, 0, 2, 0.0),
    (6, 1.0, 1.0, 0, 3, 2.0),
])
def test_ring_norms_identical_to_reference(ev, n, ring, leg, i, k, c):
    for role, part in ring_probability_parts(n, ring, leg, i, k, c).items():
        if part._terms is None:
            continue
        assert evaluate_terms_numeric_compiled(part._terms, None, ev) == (
            evaluate_terms_numeric_reference(part._terms, None, ev)
        ), role


def test_free_variables_identical_to_reference(ev):
    """Symbolic ring labels: the values are bound per call, plans are reused."""
    network = SpinNetwork(Graph(ring_parent(4, "a", "b")))
    formula = network.evaluate_symbolic()
    assert formula._terms
    for a, b in [(0.5, 1.0), (1.0, 1.0), (1.5, 2.0), (1.0, 0.5), (2.0, 2.0)]:
        variables = {"a": a, "b": b}
        assert evaluate_terms_numeric_compiled(formula._terms, variables, ev) == (
            evaluate_terms_numeric_reference(formula._terms, variables, ev)
        )


def test_zero_prefactor_skips_the_sum_and_gives_zero(ev):
    """A violated triangle inequality (theta = 0) makes the whole term 0."""
    network = SpinNetwork(Graph(ring_parent(4, "a", "b")))
    terms = network.evaluate_symbolic()._terms
    variables = {"a": 0.5, "b": 3.0}   # b > 2a + ... : forbidden vertex
    new = evaluate_terms_numeric_compiled(terms, variables, ev)
    assert new == evaluate_terms_numeric_reference(terms, variables, ev) == 0.0


# ---------------------------------------------------------------------------
# Plan cache
# ---------------------------------------------------------------------------


def test_plan_is_built_once_per_term(ev):
    terms = SpinNetwork(Graph(ring_parent(4, "a", "b"))).evaluate_symbolic()._terms
    assert _plan_for(terms[0]) is _plan_for(terms[0])


def test_plans_do_not_leak_between_formulas(ev):
    """Same structure, different labels: each term keeps its own plan."""
    g1 = nx.MultiGraph()
    g1.add_node(0, pos=(0.0, 0.0))
    g1.add_node(1, pos=(1.0, 0.0))
    for lab in (1.0, 1.0, 2.0):
        g1.add_edge(0, 1, label=lab)
    g2 = g1.copy()
    g2.remove_edge(0, 1, key=2)
    g2.add_edge(0, 1, label=0.0)
    t1 = Graph(g1).evaluate_symbolic()._terms
    t2 = Graph(g2).evaluate_symbolic()._terms
    for terms in (t1, t2):
        assert evaluate_terms_numeric_compiled(terms, None, ev) == (
            evaluate_terms_numeric_reference(terms, None, ev)
        )
    assert not math.isclose(evaluate_terms_numeric_compiled(t1, None, ev),
                            evaluate_terms_numeric_compiled(t2, None, ev))
