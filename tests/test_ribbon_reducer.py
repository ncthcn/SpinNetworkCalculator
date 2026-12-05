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
Tests for src/ribbon_reducer.py (glued graphs that are not planar) and the
vertex-orientation machinery it relies on.

Ground truth is tests/strand_reference.py's evaluate_ribbon(): an independent,
SIGNED Kauffman-Lins evaluator that shares no code with src/. Before
ribbon_reducer.py existed, non-planar glued graphs were reduced on an
arbitrary cycle basis, and reconnecting two legs that are not neighbours gave
channel probabilities summing to 1.254, 0.237, 1.333 ... instead of 1.
"""

import io
import contextlib
import math
import os
import sys

import networkx as nx
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.api import Formula, Graph
from src.gluer import glue_open_edges
from src.graph_reducer import ReductionError, reduce_all_cycles
from src.norm_reducer import apply_kroneckers, canonicalise_terms, expand_6j_symbolic
from src.orientation import vertex_phase
from src.ribbon_reducer import RibbonGraph, _flip, reduce_ribbon
from src.spin_evaluator import FormulaEvaluator, SpinNetworkEvaluator
from tests.ring_networks import ring_channel_probabilities, ring_child, ring_parent
from tests.strand_reference import evaluate_ribbon, glued_ribbon

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def admissible_triples(max_two_j):
    """Every (a, b, c) with 2a, 2b, 2c <= max_two_j, integer sum, triangle."""
    out = []
    for A in range(max_two_j + 1):
        for B in range(max_two_j + 1):
            for C in range(max_two_j + 1):
                if (A + B + C) % 2 == 0 and abs(A - B) <= C <= A + B:
                    out.append((A / 2, B / 2, C / 2))
    return out


def theta_kl(a, b, c):
    """Signed Kauffman-Lins theta: (-1)^(a+b+c) (S+1)! n1! n2! n3! / prod (2j)!."""
    f = math.factorial
    n1, n2, n3 = (int(round(x)) for x in (a + b - c, b + c - a, c + a - b))
    s = int(round(a + b + c))
    return (-1) ** s * f(s + 1) * f(n1) * f(n2) * f(n3) / (
        f(int(round(2 * a))) * f(int(round(2 * b))) * f(int(round(2 * c)))
    )


def delta(j):
    return (-1) ** int(round(2 * j)) * (2 * j + 1)


def pipeline_scale(edges, rotation):
    """
    src/ normalises vertices differently from Kauffman-Lins: its theta is
    (S+1)!/(n1! n2! n3!) instead of |θ_KL| = (S+1)! n1! n2! n3!/prod (2j)!.
    So src/'s value of a network is the Kauffman-Lins value times
    sqrt(prod (2j)!)/(n1! n2! n3!) for every vertex -- a POSITIVE factor, so
    signs can be compared directly once it is applied.
    """
    f = math.factorial
    scale = 1.0
    for half_edges in rotation.values():
        a, b, c = (edges[e][2] for e, _end in half_edges)
        n1, n2, n3 = (int(round(x)) for x in (a + b - c, b + c - a, c + a - b))
        doubled = f(int(round(2 * a))) * f(int(round(2 * b))) * f(int(round(2 * c)))
        scale *= math.sqrt(doubled) / (f(n1) * f(n2) * f(n3))
    return scale


def quiet(fn, *args):
    """Run fn(*args) without the evaluator's progress prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def signed_value_of_terms(terms):
    """Signed value of reducer output, through the rest of the real pipeline."""
    clean = [t for t in (apply_kroneckers(t) for t in terms) if t is not None]
    for t in clean:
        expanded = []
        for c in t["coeffs"]:
            expanded.extend(expand_6j_symbolic(c) if c.get("type") == "6j" else [c])
        t["coeffs"] = expanded
    ev = FormulaEvaluator(max_two_j=60, backend="serial", verbose=False)
    try:
        return quiet(ev.evaluate_terms, canonicalise_terms(clean))
    finally:
        ev.cleanup()


def signed_norm(open_graph):
    """Signed norm of an open network, exactly as Graph.evaluate_symbolic()."""
    return signed_value_of_terms(quiet(reduce_all_cycles, glue_open_edges(open_graph)))


def oracle_norm(open_graph):
    """Signed oracle norm, in src/'s normalisation."""
    edges, rotation = glued_ribbon(open_graph)
    return evaluate_ribbon(edges, rotation) * pipeline_scale(edges, rotation)


# ---------------------------------------------------------------------------
# 1. The chirality sign itself
# ---------------------------------------------------------------------------


class TestChiralitySign:
    """λ(a, b, c): what reversing the cyclic order at one vertex does."""

    @pytest.mark.parametrize("a,b,c", admissible_triples(10))
    def test_the_two_published_forms_agree(self, a, b, c):
        """
        (-1)^(-a²-b²-c²+2(ab+bc+ca)) is the same sign as vertex_phase's
        (-1)^(a+b+c+4(ab+bc+ca)): the exponents differ by S(S+1), S = a+b+c.
        """
        exponent = -(a * a) - b * b - c * c + 2 * (a * b + b * c + c * a)
        assert abs(exponent - round(exponent)) < 1e-9
        assert (-1) ** int(round(exponent)) == vertex_phase(a, b, c)

    @pytest.mark.parametrize("a,b,c", admissible_triples(3))
    def test_flipping_one_vertex_multiplies_by_vertex_phase(self, a, b, c):
        """
        The oracle, which knows nothing of vertex_phase, must agree: a theta
        network with one vertex flipped is λ(a,b,c) times the planar theta.
        """
        edges = {0: ("u", "v", a), 1: ("u", "v", b), 2: ("u", "v", c)}
        planar = {"u": [(0, 0), (1, 0), (2, 0)], "v": [(0, 1), (2, 1), (1, 1)]}
        flipped = {"u": planar["u"], "v": planar["v"][::-1]}
        value = evaluate_ribbon(edges, planar)
        assert value == pytest.approx(theta_kl(a, b, c), rel=1e-12)
        ratio = evaluate_ribbon(edges, flipped) / value
        assert ratio == pytest.approx(vertex_phase(a, b, c), rel=1e-12)


# ---------------------------------------------------------------------------
# 2. The physics check: reconnecting legs that are not neighbours
# ---------------------------------------------------------------------------

# (n, ring spin, leg spin, i, k): merge legs L{i} and L{k} of an n-ring. None
# of these pairs are neighbours, so every glued child graph is non-planar.
NON_ADJACENT = [
    (4, 0.5, 1.0, 0, 2),
    (5, 0.5, 1.0, 0, 2),
    (6, 0.5, 1.0, 0, 3),
    (6, 1.0, 1.0, 0, 3),
    (5, 1.0, 1.0, 1, 3),
]


class TestNonPlanarSumRule:

    @pytest.mark.parametrize("n,ring,leg,i,k", NON_ADJACENT)
    def test_glued_children_are_really_non_planar(self, n, ring, leg, i, k):
        """Guards the point of this class: the ribbon reducer is exercised."""
        child, _meta = ring_child(ring_parent(n, ring, leg), i, k, 1.0)
        assert not nx.check_planarity(glue_open_edges(child))[0]

    @pytest.mark.parametrize("n,ring,leg,i,k", NON_ADJACENT)
    def test_probabilities_sum_to_one(self, n, ring, leg, i, k):
        probs = quiet(ring_channel_probabilities, n, ring, leg, i, k)
        total = sum(probs.values())
        assert total == pytest.approx(1.0, abs=1e-9), (
            f"{n}-ring L{i}+L{k} (ring={ring}, legs={leg}): sum={total!r} "
            f"from {probs}"
        )

    @pytest.mark.parametrize("n,ring,leg,i,k", NON_ADJACENT[:3])
    def test_every_channel_matches_the_oracle(self, n, ring, leg, i, k):
        """
        P(c) = Δ_c/θ(s,t,c) · N_c/N_in, with every factor SIGNED -- so the
        oracle's P(c) must also come out non-negative by itself.
        """
        parent = ring_parent(n, ring, leg)
        n_in = evaluate_ribbon(*glued_ribbon(parent))
        probs = quiet(ring_channel_probabilities, n, ring, leg, i, k)
        for c, got in probs.items():
            child, _meta = ring_child(parent, i, k, c)
            n_c = evaluate_ribbon(*glued_ribbon(child))
            expected = delta(c) / theta_kl(leg, leg, c) * n_c / n_in
            assert expected >= -1e-12, f"oracle P({c}) = {expected} < 0"
            assert got == pytest.approx(expected, abs=1e-12), f"channel c={c}"


# ---------------------------------------------------------------------------
# 3. Signed norms against the oracle
# ---------------------------------------------------------------------------


class TestSignedNormsMatchTheOracle:
    """Stronger than magnitudes: the sign of the reduced value must match."""

    @pytest.mark.parametrize("n,ring,leg,i,k", NON_ADJACENT[:3])
    @pytest.mark.parametrize("c", [0.0, 1.0, 2.0])
    def test_non_planar_children(self, n, ring, leg, i, k, c):
        child, _meta = ring_child(ring_parent(n, ring, leg), i, k, c)
        assert signed_norm(child) == pytest.approx(oracle_norm(child), rel=1e-9)

    def test_closed_k33(self):
        """
        K_{3,3} with spin 1 everywhere: a closed network that is non-planar
        by itself. Its norm is the value of two disconnected copies, the
        network and its mirror image, so the oracle evaluates each copy on its
        own (2 x 2^9 strand permutations instead of 2^18) and multiplies.
        """
        g = nx.MultiGraph()
        for k in range(3):
            g.add_node(f"a{k}", pos=(float(k), 0.0))
            g.add_node(f"b{k}", pos=(float(k), 1.0))
        for i in range(3):
            for k in range(3):
                g.add_edge(f"a{i}", f"b{k}", label=1.0)

        edges, rotation = glued_ribbon(g)
        oracle = pipeline_scale(edges, rotation)
        for side in ("ket", "bra"):
            copy_edges = {e: uvj for e, uvj in edges.items() if uvj[0][0] == side}
            copy_rotation = {v: r for v, r in rotation.items() if v[0] == side}
            oracle *= evaluate_ribbon(copy_edges, copy_rotation)

        assert signed_norm(g) == pytest.approx(oracle, rel=1e-9)
        assert quiet(Graph(g).evaluate_symbolic).evaluate_numeric() == pytest.approx(
            abs(oracle), rel=1e-9
        )


# ---------------------------------------------------------------------------
# 4. The norm does not depend on the drawing
# ---------------------------------------------------------------------------


class TestNormDoesNotDependOnTheDrawing:
    """
    Flipping a ket vertex also flips its mirror image in the bra, and
    λ² = 1: the drawing only changes the route of the reduction.
    """

    def child(self):
        child, _meta = ring_child(ring_parent(5, 0.5, 1.0), 0, 2, 1.0)
        return child

    def test_mirror_image_of_the_whole_drawing(self):
        child = self.child()
        mirrored = child.copy()
        for node, (x, y) in child.nodes(data="pos"):
            mirrored.nodes[node]["pos"] = (-x, y)
        assert signed_norm(mirrored) == pytest.approx(signed_norm(child), rel=1e-12)

    def test_one_leg_drawn_inside_the_ring(self):
        """Pulling L1 inside the ring reverses the cyclic order at v1."""
        child = self.child()
        moved = child.copy()
        x, y = child.nodes["v1"]["pos"]
        moved.nodes["L1"]["pos"] = (0.5 * x, 0.5 * y)
        assert signed_norm(moved) == pytest.approx(signed_norm(child), rel=1e-12)

    def test_degenerate_drawing(self):
        """All nodes at one point: the orientation falls back to edge order."""
        child = self.child()
        for node in child.nodes:
            child.nodes[node]["pos"] = (0.0, 0.0)
        assert signed_norm(child) == pytest.approx(signed_norm(self.child()), rel=1e-12)


# ---------------------------------------------------------------------------
# 5. On planar graphs both reducers must agree
# ---------------------------------------------------------------------------


def _theta_net():
    g = nx.MultiGraph()
    for label in (1.0, 1.0, 1.0):
        g.add_edge("u", "v", label=label)
    return g


def _tetrahedron():
    g = nx.MultiGraph()
    for a, b in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        g.add_edge(a, b, label=1.0)
    return g


class TestRibbonAgreesWithPlanarReduction:
    """
    reduce_ribbon() is correct on ANY graph; called directly on planar ones
    it must reproduce the planar reducer's value, sign included.
    """

    @pytest.mark.parametrize(
        "name,graph",
        [
            ("3-ring", ring_parent(3, 0.5, 1.0)),
            ("4-ring", ring_parent(4, 0.5, 1.0)),
            ("6-ring", ring_parent(6, 1.0, 1.0)),
            ("4-ring, spin-2 legs", ring_parent(4, 1.0, 2.0)),
            ("theta", _theta_net()),
            ("tetrahedron", _tetrahedron()),
        ],
    )
    def test_same_signed_value(self, name, graph):
        glued = glue_open_edges(graph)
        assert nx.check_planarity(glued)[0]
        ribbon = signed_value_of_terms(quiet(reduce_ribbon, glued))
        planar = signed_value_of_terms(quiet(reduce_all_cycles, glue_open_edges(graph)))
        assert ribbon == pytest.approx(planar, rel=1e-9), name


# ---------------------------------------------------------------------------
# 6. The chirality coefficient through every evaluation path
# ---------------------------------------------------------------------------


class TestChiralityCoefficient:

    def formula(self):
        child, _meta = ring_child(ring_parent(4, 0.5, 1.0), 0, 2, 1.0)
        return quiet(Graph(child).evaluate_symbolic)

    def test_non_planar_reduction_emits_it(self):
        """Flips happen at vertices whose labels include an F-variable."""
        assert "chirality(" in self.formula()._formula_string

    def test_string_path_matches_terms_path(self, tmp_path):
        formula = self.formula()
        path = str(tmp_path / "norm.txt")
        quiet(formula.save, path, "txt")
        reloaded = Formula.load(path)
        assert reloaded._terms is None  # a loaded formula uses the string path
        assert quiet(reloaded.evaluate_numeric) == pytest.approx(
            quiet(formula.evaluate_numeric), rel=1e-12
        )

    @pytest.mark.parametrize(
        "a,b,c", [(1.0, 1.0, 1.0), (0.5, 0.5, 1.0), (1.0, 1.0, 2.0)]
    )
    def test_legacy_evaluator(self, a, b, c):
        ev = SpinNetworkEvaluator(max_two_j=20, backend="serial", verbose=False)
        try:
            coeff = {"type": "chirality", "fixed": {"a": "x", "b": b, "c": c}}
            sign_exp, value = ev._evaluate_coefficient(coeff, {"x": a})
        finally:
            ev.cleanup()
        assert (-1) ** sign_exp * value == vertex_phase(a, b, c)


# ---------------------------------------------------------------------------
# 7. The data structure
# ---------------------------------------------------------------------------


class TestRibbonGraph:

    def test_non_planar_graph_without_orientation_is_refused(self):
        """A bare K_{3,3} has no 'rotation': reducing it must fail loudly."""
        g = nx.complete_bipartite_graph(3, 3, create_using=nx.MultiGraph)
        nx.set_edge_attributes(g, 1.0, "label")
        with pytest.raises(ReductionError, match="no orientation"):
            reduce_all_cycles(g)

    def test_orientation_must_list_the_vertex_edges(self):
        g = nx.MultiGraph()
        for label in (1.0, 1.0, 1.0):
            g.add_edge("u", "v", label=label)
        g.nodes["u"]["rotation"] = [("u", "v", 0), ("u", "v", 1), ("u", "v", 7)]
        g.nodes["v"]["rotation"] = [("v", "u", 0), ("v", "u", 1), ("v", "u", 2)]
        with pytest.raises(ReductionError, match="does not list exactly"):
            RibbonGraph.from_networkx(g)

    @pytest.mark.parametrize(
        "labels,expected_types",
        [
            ((1.0, 1.0, 1.0), ["sign"]),  # λ = -1, folded into a numeric sign
            ((1.0, 1.0, 0.0), []),  # λ = +1, nothing to record
            (("x", 1.0, 1.0), ["chirality"]),  # symbolic: evaluated later
        ],
    )
    def test_flip_records_the_chirality_sign(self, labels, expected_types):
        g = nx.MultiGraph()
        for label in labels:
            g.add_edge("u", "v", label=label)
        g.nodes["u"]["rotation"] = [("u", "v", k) for k in range(3)]
        g.nodes["v"]["rotation"] = [("v", "u", k) for k in range(3)]
        rg = RibbonGraph.from_networkx(g)
        before = list(rg.rot["u"])
        coeffs = []
        _flip(rg, "u", coeffs)
        assert rg.rot["u"] == before[::-1]
        assert [c["type"] for c in coeffs] == expected_types
