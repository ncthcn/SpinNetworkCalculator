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
Ring-shaped test networks and their reconnection transitions.

Shared by tests/test_probability.py and tests/test_ribbon_reducer.py. A ring
parent needs F-moves to reduce, and reconnecting two of its legs gives a
planar glued graph when the legs are neighbours and a NON-planar one
otherwise, which makes it the simplest family that exercises both reducers.
"""

import math

import networkx as nx


def ring_parent(n, ring_spin, leg_spin):
    """
    n vertices v0..v{n-1} on a circle, joined in a ring by spin `ring_spin`
    edges; vertex v{k} carries an open leg L{k} of spin `leg_spin`, drawn
    pointing outwards.
    """
    g = nx.MultiGraph()
    for k in range(n):
        angle = 2 * math.pi * k / n
        g.add_node(f"v{k}", pos=(math.cos(angle), math.sin(angle)))
        g.add_node(f"L{k}", pos=(2 * math.cos(angle), 2 * math.sin(angle)))
    for k in range(n):
        g.add_edge(f"v{k}", f"v{(k + 1) % n}", label=ring_spin)
        g.add_edge(f"v{k}", f"L{k}", label=leg_spin)
    return g


def ring_child(parent, i, k, c):
    """
    Merge the legs L{i} and L{k} of `parent` at a new vertex w carrying
    (s, t, c), where s, t are the two legs' spins; c becomes the new open leg
    C. Returns (child graph, transition metadata).
    """
    child = parent.copy()
    s = child["v%d" % i]["L%d" % i][0]["label"]
    t = child["v%d" % k]["L%d" % k][0]["label"]
    # Draw w outside the ring, between the two legs it merges.
    (xi, yi), (xk, yk) = child.nodes[f"L{i}"]["pos"], child.nodes[f"L{k}"]["pos"]
    angle = math.atan2(yi + yk, xi + xk)
    child.remove_node(f"L{i}")
    child.remove_node(f"L{k}")
    child.add_node("w", pos=(2.5 * math.cos(angle), 2.5 * math.sin(angle)))
    child.add_node("C", pos=(3.5 * math.cos(angle), 3.5 * math.sin(angle)))
    child.add_edge(f"v{i}", "w", label=s)
    child.add_edge(f"v{k}", "w", label=t)
    child.add_edge("w", "C", label=c)
    meta = {
        "added_edges": [],
        "reconnections": [
            {
                "old_edges": [
                    {"nodes": [f"L{i}", f"v{i}"], "label": s},
                    {"nodes": [f"L{k}", f"v{k}"], "label": t},
                ],
                "new_edge": {"nodes": ["w", "C"], "label": c},
                "compute_all": False,
            }
        ],
    }
    return child, meta


def ring_channel_probabilities(n, ring_spin, leg_spin, i, k):
    """P(c) for every channel c of the L{i} + L{k} reconnection of a ring."""
    from src.api import Graph, SpinNetwork, calculate_probability

    parent_g = ring_parent(n, ring_spin, leg_spin)
    result = {}
    c = 0.0  # both legs carry leg_spin, so c runs over 0 .. 2*leg_spin
    while c <= 2 * leg_spin + 1e-9:
        child_g, meta = ring_child(parent_g, i, k, c)
        parent = SpinNetwork(Graph(parent_g))
        child = parent.transition_from_metadata(child_g, meta)
        result[c] = calculate_probability(parent, child).evaluate_numeric()
        c += 1.0
    return result
