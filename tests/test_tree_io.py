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
Tests for src/tree_io.py: save_tree() / load_tree() round trips.

The tree used everywhere (built headless, no GUI):

    n0  (ring of 4 vertices, 4 open legs)
    ├── n1a   legs L0 + L1 reconnected
    │   └── n2a   legs L2 + L3 reconnected
    └── n1b   legs L0 + L2 reconnected (non-adjacent: non-planar, so its
              probability depends on node positions via vertex orientations)

The key property: after a round trip, calculate_probability() produces the
SAME formula string, so caches keyed on that string stay valid.
"""

import os
import warnings

import networkx as nx
import pytest

from src.api import (
    Graph,
    SpinNetwork,
    _load_graphml,
    _save_graphml,
    calculate_probability,
    load_tree,
)
from src.scan_cache import canonical_formula_string, formula_key
from tests.ring_networks import ring_child, ring_parent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def build_tree():
    """Return {name: SpinNetwork} for the three-level tree above."""
    parent_g = ring_parent(4, 0.5, 1.0)
    n0 = SpinNetwork(Graph(parent_g))

    child_a, meta_a = ring_child(parent_g, 0, 1, 1.0)
    n1a = n0.transition_from_metadata(child_a, meta_a)

    child_b, meta_b = ring_child(parent_g, 0, 2, 1.0)
    n1b = n0.transition_from_metadata(child_b, meta_b)

    # Grandchild: reconnect the two legs n1a still has.  ring_child names
    # the new vertex "w"/"C", which n1a already uses, so rename them first.
    base = nx.relabel_nodes(child_a, {"w": "w0", "C": "C0"})
    grand_g, meta_g = ring_child(base, 2, 3, 1.0)
    n2a = n1a.transition_from_metadata(grand_g, meta_g)

    return {"n0": n0, "n1a": n1a, "n1b": n1b, "n2a": n2a}


@pytest.fixture
def tree():
    return build_tree()


def graph_dump(g):
    """Order-independent, type-preserving snapshot of a MultiGraph."""
    nodes = sorted((repr(n), repr(sorted(d.items()))) for n, d in g.nodes(data=True))
    edges = sorted(
        (repr(sorted((repr(u), repr(v)))), repr(k), repr(sorted(d.items())))
        for u, v, k, d in g.edges(keys=True, data=True)
    )
    return nodes, edges


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


def test_links_are_restored(tree, tmp_path):
    path = tmp_path / "t.tree"
    tree["n0"].save_tree(str(path), names=tree)
    root, nets = load_tree(str(path))

    assert set(nets) == {"n0", "n1a", "n1b", "n2a"}
    assert root is nets["n0"]
    assert root.parent_transition is None
    assert nets["n1a"].parent_transition.parent is nets["n0"]
    assert nets["n1b"].parent_transition.parent is nets["n0"]
    assert nets["n2a"].parent_transition.parent is nets["n1a"]
    assert {t.child for t in root.children} == {nets["n1a"], nets["n1b"]}
    # lineage_to walks the restored links
    assert len(nets["n0"].lineage_to(nets["n2a"])) == 2


def test_ids_and_transition_fields_survive(tree, tmp_path):
    path = tmp_path / "t.tree"
    tree["n0"].save_tree(str(path), names=tree)
    _, nets = load_tree(str(path))

    for name, original in tree.items():
        loaded = nets[name]
        assert loaded._id == original._id
        if original.parent_transition is None:
            continue
        a, b = original.parent_transition, loaded.parent_transition
        assert b.produced_open_ends == a.produced_open_ends
        assert b.theta_triplets == a.theta_triplets
        assert b.old_open_end_labels == a.old_open_end_labels
        assert graph_dump(b.added_graph._nx_graph) == graph_dump(
            a.added_graph._nx_graph
        )


def test_graphs_are_exact_including_types(tmp_path):
    """Integer node names and sympy labels must come back unchanged."""
    g = nx.MultiGraph()
    g.add_node(0, pos=(0.0, 0.0))
    g.add_node(10, pos=(1.0, 0.5))
    g.add_edge(0, 10, label=1.0)
    g.add_edge(0, 10, label="a")
    g.add_edge(0, 10, label=2.5)
    net = SpinNetwork(Graph(g))

    net.save_tree(str(tmp_path / "t.tree"))
    root, _ = load_tree(str(tmp_path / "t.tree"))
    assert graph_dump(root._graph._nx_graph) == graph_dump(g)


def test_save_from_any_member_saves_the_whole_tree(tree, tmp_path):
    path = tmp_path / "t.tree"
    tree["n2a"].save_tree(str(path), names=tree)  # a leaf, not the root
    _, nets = load_tree(str(path))
    assert set(nets) == {"n0", "n1a", "n1b", "n2a"}


def test_unnamed_networks_are_keyed_by_id(tree, tmp_path):
    path = tmp_path / "t.tree"
    tree["n0"].save_tree(str(path), names={"root": tree["n0"]})
    _, nets = load_tree(str(path))
    assert "root" in nets
    assert tree["n2a"]._id in nets


def test_name_outside_the_tree_is_refused(tree, tmp_path):
    stranger = SpinNetwork(Graph(ring_parent(3, 0.5, 1.0)))
    with pytest.raises(ValueError, match="not part of this genealogy tree"):
        tree["n0"].save_tree(str(tmp_path / "t.tree"), names={"x": stranger})


# ---------------------------------------------------------------------------
# Formulas: the reason exactness matters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pair", [("n0", "n1a"), ("n1a", "n2a"), ("n0", "n1b")])
def test_probability_formula_is_identical_after_reload(tree, tmp_path, pair):
    path = tmp_path / "t.tree"
    tree["n0"].save_tree(str(path), names=tree)
    _, nets = load_tree(str(path))

    a, b = pair
    before = calculate_probability(tree[a], tree[b])
    after = calculate_probability(nets[a], nets[b])
    # The raw text differs only in summation-variable numbers (a session-
    # global counter in graph_reducer); the canonical text and hence the
    # cache key must be identical.
    assert canonical_formula_string(after._formula_string) == (
        canonical_formula_string(before._formula_string)
    )
    assert formula_key(after) == formula_key(before)
    assert after.evaluate_numeric() == pytest.approx(
        before.evaluate_numeric(), rel=1e-12
    )


# ---------------------------------------------------------------------------
# Overwrite and fallback
# ---------------------------------------------------------------------------


def test_saving_to_the_same_path_overwrites(tree, tmp_path):
    path = tmp_path / "t.tree"
    tree["n0"].save_tree(str(path), names=tree)
    tree["n0"].save_tree(str(path), names={"only_root": tree["n0"]})

    _, nets = load_tree(str(path))
    assert "only_root" in nets and "n1a" not in nets
    # no temporary or backup folders left behind
    assert sorted(os.listdir(tmp_path)) == ["t.tree"]


def test_json_fallback_when_pickle_is_missing(tree, tmp_path):
    path = tmp_path / "t.tree"
    tree["n0"].save_tree(str(path), names=tree)
    os.remove(path / "tree.pkl")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, nets = load_tree(str(path))
    assert any("falling back" in str(w.message) for w in caught)

    assert nets["n2a"].parent_transition.parent is nets["n1a"]
    p_before = calculate_probability(tree["n0"], tree["n1a"]).evaluate_numeric()
    p_after = calculate_probability(nets["n0"], nets["n1a"]).evaluate_numeric()
    assert p_after == pytest.approx(p_before, rel=1e-12)


def test_save_graphml_keeps_positions(tmp_path):
    """_save_graphml now writes x / y, which _load_graphml reads back."""
    g = nx.MultiGraph()
    g.add_node("a", pos=(0.25, -1.5))
    g.add_node("b", pos=(3.0, 2.0))
    g.add_edge("a", "b", label=1.0)
    _save_graphml(g, str(tmp_path / "g.graphml"))

    loaded = _load_graphml(str(tmp_path / "g.graphml"))
    assert loaded.nodes["a"]["pos"] == (0.25, -1.5)
    assert loaded.nodes["b"]["pos"] == (3.0, 2.0)
