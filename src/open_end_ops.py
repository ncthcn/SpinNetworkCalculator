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
Scripted operations on the open ends of a spin network.

Headless replacement for drawing transitions by hand in
scripts/transition_to.py.  Two elementary operations are provided:

    Split(end, m)        {..., y}     -> {..., y-m, m}
        The open end `end` (label y) becomes a trivalent vertex
        (y, y-m, m) with two new open ends.

    Contract(a, b, z)    {..., x, y}  -> {..., z}
        The open ends `a` (label x) and `b` (label y) are joined at a new
        vertex (x, y, z) that carries one new open end of label z.
        Identical to the GUI reconnection (key C).

apply_ops(graph, ops) runs a list of operations on ONE copy of the graph
and returns the child graph plus transition metadata in the schema read by
SpinNetwork.transition_from_metadata().  Several operations applied together
therefore make a single Transition (a single child network), e.g.

    {..., x, y} -> {..., x, m, y-m} -> {..., x+m, y-m}

    ops = [Split("L1", "m"), Contract("L0", "L1_m", "x+m")]

Every operation is a plain object (a dataclass), so a "recipe" is just a
Python list that can be stored, printed and reused on many networks.

Node positions
--------------
New nodes get positions, because vertex orientations (and therefore signs on
non-planar graphs) are derived from them.  The new vertex of a Contract is
drawn just outside the network, between the two merged ends, as
tests/ring_networks.py:ring_child does; new legs are 0.6 x the median edge
length, and new nodes are nudged off existing ones.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx



# src.utils imports src.api, which imports this module: importing src.utils
# at the top would be circular, so these two wrappers import it on first call.
def _parse_label(text):
    """Lazy wrapper around src.utils.parse_spin_label (avoids a circular import)."""
    from src.utils import parse_spin_label as _parse

    return _parse(text)


def _triangle_ok(labels):
    """Lazy wrapper around the src.utils function of the same name."""
    from src.utils import vertex_satisfies_triangular_conditions as _check

    return _check(labels)

# A spin label as stored on an edge: a float (1.5), a plain identifier
# string ("x", "n'"), or a sympy expression (x - m).
Label = Union[float, str, object]


# ---------------------------------------------------------------------------
# Listing open ends
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenEnd:
    """
    One open end of a spin network.

    An open end is a degree-1 "stub" node; its single edge carries the spin
    flowing out of the network there.

    Attributes
    ----------
    node : str
        Name of the stub node (this is what you pass to Split / Contract).
    label : float, str or sympy expression
        Spin label of the stub's edge.
    vertex : str
        Name of the trivalent vertex the stub hangs from.
    """

    node: str
    label: Label
    vertex: str

    def __repr__(self) -> str:
        return f"OpenEnd({self.node!r}: {self.label} @ {self.vertex!r})"


def open_ends(graph: nx.MultiGraph) -> List[OpenEnd]:
    """
    Return every open end of `graph`, sorted by node name.

    Node names are returned as str, so the result is the same whether the
    graph came from the GUI (int names) or from a .graphml file (str names).
    """
    ends = []
    for node, degree in graph.degree():
        if degree != 1:
            continue
        # degree 1 => exactly one incident edge; next() takes it
        _u, other, data = next(iter(graph.edges(node, data=True)))
        ends.append(OpenEnd(str(node), data.get("label"), str(other)))
    return sorted(ends, key=lambda e: e.node)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _resolve_open_end(graph: nx.MultiGraph, name) -> Tuple[object, object, int, Label]:
    """
    Find open end `name` and return (node, vertex, edge_key, label).

    Lookup goes through str(), so "3" and 3 both find a node named 3.

    Raises
    ------
    ValueError
        If no node has that name, or the node is not an open end.
    """
    by_name = {str(n): n for n in graph.nodes()}
    node = by_name.get(str(name))
    if node is None:
        raise ValueError(
            f"No node named {name!r}. Open ends: "
            f"{[e.node for e in open_ends(graph)]}"
        )
    if graph.degree(node) != 1:
        raise ValueError(
            f"Node {name!r} has degree {graph.degree(node)}, it is not an "
            f"open end. Open ends: {[e.node for e in open_ends(graph)]}"
        )
    _u, vertex, key, data = next(iter(graph.edges(node, keys=True, data=True)))
    return node, vertex, key, data.get("label")


def _check_new_name(graph: nx.MultiGraph, name: str) -> str:
    """Raise if `name` is already a node of `graph`; otherwise return it."""
    if name in {str(n) for n in graph.nodes()}:
        raise ValueError(
            f"Node name {name!r} already exists; pass explicit names to the "
            "operation to avoid the clash."
        )
    return name


def _label_difference(y: Label, m: Label) -> Label:
    """
    Return the label y - m, in the same forms the rest of the code uses.

    parse_spin_label turns "(2.0)-(0.5)" into 1.5 and "(x)-(m)" into the
    sympy expression x - m.  Primed names ("n'") are not valid sympy, so
    in that case the plain string "n'-m" is kept, which is how compound
    primed labels are already stored by the drawing GUI.
    """
    result = _parse_label(f"({y})-({m})")
    if not isinstance(result, str):
        return result  # float or sympy expression
    m_str = str(m)
    is_atomic = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*'*|[0-9.]+", m_str)
    return f"{y}-{m_str}" if is_atomic else f"{y}-({m_str})"


def _to_sympy(label: Label):
    """
    Convert an edge label to a sympy object, for use inside a user lambda.

    float -> sympy Float, "x" -> Symbol x, sympy -> unchanged.
    Primes are not valid sympy, so "n'" becomes the symbol n_p, the same
    renaming the evaluator applies (src/spin_evaluator.py:_sanitize_primes).
    """
    import sympy as sp

    if isinstance(label, sp.Basic):
        return label
    if _as_float(label) is not None:
        return sp.Float(float(label))
    from src.spin_evaluator import _sanitize_primes

    return sp.sympify(_sanitize_primes(str(label)))


def _from_sympy(value) -> Label:
    """
    Convert a lambda's result back to the stored label forms:
    number -> float, single symbol -> str, expression -> sympy.
    """
    import sympy as sp

    value = sp.sympify(value)  # also accepts a plain int/float/str result
    if value.is_number:
        return float(value)
    if value.is_Symbol:
        return str(value)
    return value


def _as_float(label: Label) -> Optional[float]:
    """Return the label as a float if it is numeric, else None."""
    try:
        return float(label)
    except (TypeError, ValueError):
        return None


def _check_vertex(labels: Sequence[Label], what: str) -> None:
    """
    Check the triangle inequality and integer sum at a new vertex.

    Only possible when all three labels are numeric; symbolic labels are
    checked later, when values are assigned.
    """
    values = [_as_float(lab) for lab in labels]
    if any(v is None for v in values):
        return
    if any(2 * v != int(2 * v) or v < 0 for v in values):
        raise ValueError(f"{what}: spins must be non-negative half-integers, got {values}")
    if not _triangle_ok(values) or sum(values) != int(sum(values)):
        raise ValueError(
            f"{what}: labels {values} violate |j1-j2| <= j3 <= j1+j2 "
            "or j1+j2+j3 integer."
        )


def _pos(graph: nx.MultiGraph, node) -> Tuple[float, float]:
    """Position of a node, (0, 0) if it has none."""
    x, y = graph.nodes[node].get("pos", (0.0, 0.0))
    return float(x), float(y)


def _fresh_symbol(graph: nx.MultiGraph, prefix: str = "z") -> str:
    """
    Return the first name prefix_1, prefix_2, ... not used by any label of `graph`.

    Used as the default label z of Contract, so the resulting Formula has z
    as a free argument that can be scanned over every channel.

    Edge labels come in three forms:
        float               1.5        -> no symbols
        str                 "x", "n'"  -> one identifier (maybe primed)
        sympy expression    x - m      -> expr.free_symbols
    """
    from api import _atomic_label_tokens  # avoid circular import
    used = set()
    for _, _, data in graph.edges(data=True):
        label = data.get("label")
        if isinstance(label, float):
            continue
        if isinstance(label, str):
            atomic_lbl = _atomic_label_tokens(label)
            for token in atomic_lbl:
                used.add(token)
            continue
    for i in range(1, 1000):
        candidate = f"{prefix}_{i}"
        if candidate not in used:
            return candidate

# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


@dataclass
class Split:
    """
    Turn open end `end` (label y) into a vertex (y, y-m, m).

        {..., y} -> {..., y-m, m}

    Parameters
    ----------
    end : str
        Name of the open end to split (see open_ends()).
    m : float or str
        Spin of the new leg, numeric (0.5) or symbolic ("m", "a+b").
    names : (str, str) or None
        Names of the two new open ends (the y-m leg, the m leg).
        Default: (f"{end}_r", f"{end}_m").
    """

    end: str
    m: Label
    names: Optional[Tuple[str, str]] = None

    def apply(self, graph: nx.MultiGraph, meta: Dict) -> None:
        """Modify `graph` in place and append this step to `meta`."""
        node, vertex, _key, y = _resolve_open_end(graph, self.end)
        m = self.m
        if isinstance(m, str):
            m = _parse_label(m)
        elif _as_float(m) is not None:
            m = float(m)
        rest = _label_difference(y, m)
        _check_vertex([y, rest, m], f"Split({self.end!r}, {self.m!r})")

        r_name, m_name = self.names or (f"{node}_r", f"{node}_m")
        _check_new_name(graph, r_name)
        _check_new_name(graph, m_name)

        # Place the two new stubs just beyond the old one, at +-35 degrees
        # from the direction vertex -> stub, with legs of 0.6 x a typical
        # edge length (short, so they read as "the end forked").  The m leg
        # is on the counter-clockwise side; each stub is nudged outward if
        # it would land on an existing node.
        (vx, vy), (sx, sy) = _pos(graph, vertex), _pos(graph, node)
        dx, dy = sx - vx, sy - vy
        norm = math.hypot(dx, dy) or 1.0
        leg = 0.6 * _typical_length(graph)
        dx, dy = dx / norm * leg, dy / norm * leg
        for name, angle in ((r_name, -0.6), (m_name, 0.6)):  # ~35 degrees
            c, s = math.cos(angle), math.sin(angle)
            ex, ey = c * dx - s * dy, s * dx + c * dy   # rotated leg vector
            graph.add_node(name, pos=_free_spot(graph, (sx + ex, sy + ey), (ex, ey)))

        graph.add_edge(node, r_name, label=rest)
        graph.add_edge(node, m_name, label=m)

        # Recorded as two added edges: transition_from_metadata() then puts
        # the parent edge y into G_Delta, which closes to Theta(y, y-m, m),
        # and puts Delta(y) in the numerator.
        meta["added_edges"].append({"nodes": [str(node), r_name], "label": rest})
        meta["added_edges"].append({"nodes": [str(node), m_name], "label": m})


@dataclass
class Contract:
    """
    Join open ends `a` (label x) and `b` (label y) into one open end z.

        {..., x, y} -> {..., z}

    Parameters
    ----------
    a, b : str
        Names of the two open ends (see open_ends()).
    z : float, str, callable or None
        Label of the new open end.  None -> a fresh symbol z_1, z_2, ...
        so the probability Formula keeps z as a free argument.
        A callable gets the labels of a and b (as sympy objects, in that
        order) and returns z, e.g. z=lambda x, y: y + 0.5.  It is called
        when the operation runs, so it also works on open ends created
        earlier in the same apply([...]).
    name : str or None
        Name of the new open end.  Default: f"{a}+{b}".
        The new (internal) vertex gets the next free integer name.
    """

    a: str
    b: str
    z: Optional[Label] = None
    name: Optional[str] = None

    def apply(self, graph: nx.MultiGraph, meta: Dict) -> None:
        """Modify `graph` in place and append this step to `meta`."""
        if str(self.a) == str(self.b):
            raise ValueError(f"Contract needs two different open ends, got {self.a!r} twice.")
        node_a, vert_a, key_a, x = _resolve_open_end(graph, self.a)
        node_b, vert_b, key_b, y = _resolve_open_end(graph, self.b)

        if self.z is None:
            z = _fresh_symbol(graph)
        elif callable(self.z):
            # z computed from the two old labels, e.g. lambda x, y: x + y.
            # The lambda sees sympy objects, so + - * / just work.
            z = _from_sympy(self.z(_to_sympy(x), _to_sympy(y)))
        elif isinstance(self.z, str):
            z = _parse_label(self.z)
        elif _as_float(self.z) is not None:
            z = float(self.z)
        else:
            z = self.z  # already a sympy expression
        _check_vertex([x, y, z], f"Contract({self.a!r}, {self.b!r}, {self.z!r})")

        stub_name = _check_new_name(graph, self.name or f"{node_a}+{node_b}")
        vertex_name = _next_int_name(graph)  # internal vertex: short name

        # Positions: the new vertex sits where the two old ends were (their
        # midpoint), pushed out to the edge of the network so it does not
        # cross it; the new open end continues outward with a short leg.
        centre_x, centre_y = _centroid(graph)
        (ax, ay), (bx, by) = _pos(graph, node_a), _pos(graph, node_b)
        mx, my = (ax + bx) / 2, (ay + by) / 2
        ux, uy = mx - centre_x, my - centre_y
        if math.hypot(ux, uy) < 1e-9:  # stubs on opposite sides: go sideways
            ux, uy = -(by - ay), bx - ax
        norm = math.hypot(ux, uy) or 1.0
        ux, uy = ux / norm, uy / norm
        radius = max(math.hypot(ax - centre_x, ay - centre_y),
                     math.hypot(bx - centre_x, by - centre_y))
        leg = 0.6 * _typical_length(graph)

        graph.remove_node(node_a)  # also removes the stub edges
        graph.remove_node(node_b)
        w_dist = radius + 0.4 * leg
        w_pos = _free_spot(graph, (centre_x + ux * w_dist, centre_y + uy * w_dist),
                           (ux * leg, uy * leg))
        graph.add_node(vertex_name, pos=w_pos)
        graph.add_node(stub_name, pos=_free_spot(
            graph, (w_pos[0] + ux * leg, w_pos[1] + uy * leg), (ux * leg, uy * leg)))
        graph.add_edge(vert_a, vertex_name, label=x)
        graph.add_edge(vert_b, vertex_name, label=y)
        graph.add_edge(vertex_name, stub_name, label=z)

        # Same record as the GUI reconnection: gives Delta(z)/Theta(z, x, y).
        meta["reconnections"].append({
            "old_edges": [
                {"nodes": [str(node_a), str(vert_a)], "label": x},
                {"nodes": [str(node_b), str(vert_b)], "label": y},
            ],
            "new_edge": {"nodes": [vertex_name, stub_name], "label": z},
            "compute_all": False,
        })


def _next_int_name(graph: nx.MultiGraph) -> str:
    """Smallest integer name above every numeric node name, as str ("21")."""
    numbers = [int(str(n)) for n in graph.nodes() if str(n).isdigit()]
    return str(max(numbers, default=0) + 1)


def _typical_length(graph: nx.MultiGraph) -> float:
    """Median edge length of the drawing (1.0 if it has no edges)."""
    lengths = sorted(
        math.dist(_pos(graph, u), _pos(graph, v)) for u, v in graph.edges()
    )
    lengths = [x for x in lengths if x > 1e-9]
    return lengths[len(lengths) // 2] if lengths else 1.0


def _free_spot(graph: nx.MultiGraph, point, step, tries: int = 10):
    """
    Return `point`, moved by `step`/2 at a time (at most `tries` times)
    until no node of `graph` is closer than 0.6 x the step length.

    Keeps new nodes from being drawn on top of existing ones.
    """
    x, y = point
    min_dist = 0.6 * (math.hypot(*step) or 1.0)
    for _ in range(tries):
        if all(math.dist((x, y), _pos(graph, n)) >= min_dist for n in graph.nodes()):
            break
        x, y = x + step[0] / 2, y + step[1] / 2
    return (x, y)


def _centroid(graph: nx.MultiGraph) -> Tuple[float, float]:
    """Mean position of all nodes (the 'centre' of the drawing)."""
    points = [_pos(graph, n) for n in graph.nodes()]
    if not points:
        return 0.0, 0.0
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))


Operation = Union[Split, Contract]


def apply_ops(graph: nx.MultiGraph, ops: Sequence[Operation]) -> Tuple[nx.MultiGraph, Dict]:
    """
    Apply `ops` in order to a copy of `graph`.

    Parameters
    ----------
    graph : nx.MultiGraph
        The parent graph; it is NOT modified.
    ops : list of Split / Contract
        Later operations may use open ends created by earlier ones
        (e.g. Contract("L0", "L1_m") after Split("L1", "m")).

    Returns
    -------
    (child_graph, meta)
        meta is the dict read by SpinNetwork.transition_from_metadata():
        {"added_edges": [...], "reconnections": [...]}.
    """
    if not ops:
        raise ValueError("apply_ops needs at least one operation.")
    child = graph.copy()  # copies nodes/edges and their attribute dicts
    meta: Dict[str, List] = {"added_edges": [], "reconnections": []}
    for op in ops:
        op.apply(child, meta)
    return child, meta
