#     SPDX-License-Identifier: GPL-3.0-or-later
#     Copyright (C) 2026, N. Cohen, University of Vienna & IQOQI Vienna

"""
Tests for src/open_end_ops.py (scripted Split / Contract transitions).

Oracles:
  - Contract must give the same probability as tests/ring_networks.py:ring_child,
    the hand-built reconnection already validated in test_probability.py.
  - apply([op1, op2]) (one transition) must equal op1 then op2 (two
    transitions composed by calculate_probability).
"""

import pytest

from src.api import (
    Contract,
    Graph,
    SpinNetwork,
    Split,
    calculate_probability,
)
from src.open_end_ops import apply_ops, open_ends
from tests.ring_networks import ring_child, ring_parent


def ring(n=4, ring_spin=0.5, leg_spin=1.0):
    return SpinNetwork(Graph(ring_parent(n, ring_spin, leg_spin)))


def prob(parent, child):
    return calculate_probability(parent, child).evaluate_numeric()


# ---------------------------------------------------------------------------
# open_ends
# ---------------------------------------------------------------------------


def test_open_ends_of_ring():
    ends = ring(4).open_ends()
    assert [e.node for e in ends] == ["L0", "L1", "L2", "L3"]
    assert [e.vertex for e in ends] == ["v0", "v1", "v2", "v3"]
    assert all(e.label == 1.0 for e in ends)


def test_split_adds_one_open_end():
    child = ring(4).split("L1", 0.5)
    names = {e.node: e.label for e in child.open_ends()}
    assert "L1" not in names
    assert names["L1_r"] == 0.5 and names["L1_m"] == 0.5
    assert len(names) == 5


# ---------------------------------------------------------------------------
# Contract == GUI reconnection (ring_child oracle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("i,k,c", [
    (0, 1, 1.0),   # neighbours: planar
    (0, 2, 1.0),   # opposite legs: non-planar
    (0, 2, 0.0),
    (0, 1, 2.0),
])
def test_contract_matches_ring_child(i, k, c):
    parent_g = ring_parent(4, 0.5, 1.0)
    parent = SpinNetwork(Graph(parent_g))
    ours = parent.contract(f"L{i}", f"L{k}", c)

    oracle_g, meta = ring_child(parent_g, i, k, c)
    oracle = parent.transition_from_metadata(oracle_g, meta)

    assert prob(parent, ours) == pytest.approx(prob(parent, oracle), rel=1e-12)


def test_contract_channels_sum_to_one():
    parent = ring(4)
    total = sum(prob(parent, parent.contract("L0", "L1", c)) for c in (0.0, 1.0, 2.0))
    assert total == pytest.approx(1.0, rel=1e-10)


# ---------------------------------------------------------------------------
# One transition == two composed transitions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m,z", [(0.5, 1.5), (0.5, 0.5), (1.0, 2.0), (0.0, 1.0)])
def test_split_then_contract_one_step_equals_two_steps(m, z):
    """{x, y} -> {x, m, y-m} -> {x+m, y-m}, done as 1 and as 2 transitions."""
    n1 = ring(4)
    one = n1.apply([Split("L1", m), Contract("L0", "L1_m", z)])
    two = n1.split("L1", m).contract("L0", "L1_m", z)

    assert one.parent_transition.parent is n1  # a single generation
    assert prob(n1, one) == pytest.approx(prob(n1, two), rel=1e-12)


def test_split_is_pending_only_contract_makes_a_child():
    """n1.split(...).contract(...) adds ONE child to n1, not two."""
    n1 = ring(4)
    pending = n1.split("L1", 0.5)
    assert len(n1.children) == 0 and pending.parent_transition is None
    child = pending.contract("L0", "L1_m", 1.5)
    assert len(n1.children) == 1
    assert child.parent_transition.parent is n1


def test_symbolic_labels_match_numeric():
    """Symbolic m and z, assigned later, give the numeric result."""
    n1 = ring(4)
    symbolic = calculate_probability(
        n1, n1.apply([Split("L1", "m"), Contract("L0", "L1_m", "z")])
    )
    args = symbolic.get_args()
    for a in args:
        a.value = {"m": 0.5, "z": 1.5}[a.label]
    numeric = prob(n1, n1.apply([Split("L1", 0.5), Contract("L0", "L1_m", 1.5)]))
    assert symbolic.evaluate_numeric(args) == pytest.approx(numeric, rel=1e-12)


def test_parent_graph_untouched():
    g = ring_parent(4, 0.5, 1.0)
    before = sorted(g.edges(data="label"))
    apply_ops(g, [Split("L1", 0.5), Contract("L0", "L1_m", 1.5)])
    assert sorted(g.edges(data="label")) == before


# ---------------------------------------------------------------------------
# Fresh symbol default for z
# ---------------------------------------------------------------------------


def test_contract_default_z_is_fresh_symbol():
    child_g, meta = apply_ops(ring_parent(4, 0.5, 1.0), [Contract("L0", "L1")])
    assert meta["reconnections"][0]["new_edge"]["label"] == "z_1"


def test_fresh_symbol_skips_used_names():
    g = ring_parent(4, 0.5, "z_1")  # legs already use z_1
    _child, meta = apply_ops(g, [Contract("L0", "L1"), Contract("L2", "L3")])
    labels = [r["new_edge"]["label"] for r in meta["reconnections"]]
    assert labels == ["z_2", "z_3"]


# ---------------------------------------------------------------------------
# z as a function of the old labels
# ---------------------------------------------------------------------------


def test_contract_lambda_numeric():
    """lambda x, y: x + y on legs 1.0, 1.0 gives z = 2.0, same as passing 2.0."""
    n1 = ring(4)
    assert prob(n1, n1.contract("L0", "L1", lambda x, y: x + y)) == pytest.approx(
        prob(n1, n1.contract("L0", "L1", 2.0)), rel=1e-12
    )


def test_contract_lambda_symbolic_and_primed():
    import sympy as sp

    g = ring_parent(4, 0.5, 1.0)
    g["v0"]["L0"][0]["label"] = sp.sympify("x - n")
    g["v1"]["L1"][0]["label"] = "y'"
    _child, meta = apply_ops(g, [Contract("L0", "L1", lambda x, y: y + 0.5)])
    assert meta["reconnections"][0]["new_edge"]["label"] == sp.sympify("y_p + 0.5")
    _child, meta = apply_ops(g, [Contract("L0", "L1", lambda x, y: x)])
    assert meta["reconnections"][0]["new_edge"]["label"] == sp.sympify("x - n")


def test_contract_lambda_on_end_made_in_same_step():
    """The lambda sees the label y-m of a stub created by an earlier Split."""
    n1 = ring(4)
    one = n1.apply([Split("L1", 0.5), Contract("L0", "L1_m", lambda x, m: x + m)])
    two = n1.apply([Split("L1", 0.5), Contract("L0", "L1_m", 1.5)])
    assert prob(n1, one) == pytest.approx(prob(n1, two), rel=1e-12)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ops,match", [
    ([Split("nope", 0.5)], "No node named"),
    ([Split("v0", 0.5)], "not an open end"),
    ([Split("L1", 1.5)], "non-negative"),     # m > y gives y-m < 0
    ([Split("L1", 0.3)], "half-integers"),
    ([Contract("L0", "L0", 1.0)], "two different"),
    ([Contract("L0", "L1", 3.0)], "violate"),  # z > x + y
    ([Split("L1", 0.5), Split("L1", 0.5)], "not an open end"),  # L1 is now a vertex
])
def test_invalid_operations_raise(ops, match):
    with pytest.raises(ValueError, match=match):
        apply_ops(ring_parent(4, 0.5, 1.0), ops)
