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
Unit tests for graph reduction operations
"""

import unittest
import networkx as nx
from src.graph_reducer import (
    find_triangle_candidate,
    apply_theta_reduction,
    apply_triangle_reduction,
    apply_two_cycle_reduction,
    reduce_all_cycles,
)


class TestTriangleDetection(unittest.TestCase):
    """Test triangle detection"""

    def test_find_triangle_in_simple_graph(self):
        """Test finding a triangle in a simple graph"""
        G = nx.MultiGraph()
        G.add_edge(0, 1, label=1)
        G.add_edge(1, 2, label=1)
        G.add_edge(2, 0, label=1)

        # Try to find triangle
        triangle_nodes = find_triangle_candidate(G)

        # Should find the triangle (0, 1, 2)
        self.assertIsNotNone(triangle_nodes)
        self.assertEqual(len(triangle_nodes), 3)


class TestTriangleReduction(unittest.TestCase):
    """Test triangle reduction"""

    def test_simple_triangle_reduction(self):
        """Test reducing a simple triangle"""
        G = nx.MultiGraph()
        G.add_edge(0, 1, label=1)
        G.add_edge(1, 2, label=1)
        G.add_edge(2, 0, label=1)

        term = {"graph": G, "coeffs": []}

        # Try to reduce
        result = apply_triangle_reduction(term)

        # Triangle should be reducible
        if result is not None:
            self.assertIn("graph", result)
            self.assertIn("coeffs", result)


class TestWholeThetaSigns(unittest.TestCase):
    """
    A whole theta network is θ(a,b,c) = (-1)^(a+b+c) |Θ(a,b,c)|, and a
    formula's theta coefficient is only |Θ|. Every reduction that evaluates a
    whole theta must therefore emit the sign (-1)^(a+b+c) next to it, with
    the same three labels. (Without it, merging thetas by power deleted the
    sign; see TestReductionIsPathIndependent in test_strand_reference.py.)
    """

    def assert_theta_has_its_sign(self, new_coeffs):
        thetas = [c for c in new_coeffs if c["type"] == "theta"]
        signs = [c for c in new_coeffs if c["type"] == "sign"]
        self.assertEqual(len(thetas), 1)
        self.assertEqual(len(signs), 1)
        theta_labels = sorted(str(thetas[0]["fixed"][k]) for k in "abc")
        sign_args = signs[0]["fixed"]["args"]
        sign_labels = sorted(str(label) for _coeff, label in sign_args)
        self.assertEqual(sign_labels, theta_labels)
        self.assertTrue(all(coeff == "+" for coeff, _label in sign_args))

    def test_theta_reduction(self):
        G = nx.MultiGraph()
        for label in (0.5, 0.5, 1.0):
            G.add_edge("u", "v", label=label)
        out = apply_theta_reduction({"graph": G, "coeffs": []})
        self.assert_theta_has_its_sign(out["coeffs"])

    def test_two_cycle_reduction(self):
        # a -- u == v -- b  with the digon u == v carrying (0.5, 1.0)
        G = nx.MultiGraph()
        G.add_edge("a", "u", label=0.5)
        G.add_edge("u", "v", label=0.5)
        G.add_edge("u", "v", label=1.0)
        G.add_edge("v", "b", label=0.5)
        out = apply_two_cycle_reduction({"graph": G, "coeffs": []})
        self.assert_theta_has_its_sign(out["coeffs"])

    def test_triangle_reduction(self):
        # The tetrahedron: every face is a triangle with one external leg
        # per vertex.
        G = nx.MultiGraph()
        for u, v in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
            G.add_edge(u, v, label=1.0)
        out = apply_triangle_reduction({"graph": G, "coeffs": []})
        self.assert_theta_has_its_sign(out["coeffs"])


class TestFullReduction(unittest.TestCase):
    """Test complete reduction pipeline"""

    def test_reduce_simple_graph(self):
        """Test full reduction on a simple graph"""
        G = nx.MultiGraph()
        # Create a simple graph: triangle
        G.add_edge(0, 1, label=1)
        G.add_edge(1, 2, label=1)
        G.add_edge(2, 0, label=1)

        # Perform full reduction
        results = reduce_all_cycles(G)

        # Should return a list of terms
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)

        # Each term should have a graph and coeffs
        for term in results:
            self.assertIn("graph", term)
            self.assertIn("coeffs", term)


if __name__ == "__main__":
    unittest.main()
