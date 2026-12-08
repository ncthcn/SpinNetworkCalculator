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
Reduction of spin networks whose glued graph is not planar.

WHY THIS MODULE EXISTS
----------------------
graph_reducer.reduce_all_cycles() applies its moves (F-move, triangle, digon,
theta) to FACES of a planar embedding: each move is a planar recoupling
identity. A glued ket+bra graph that is not planar -- typically after
reconnecting two open legs that were not neighbours -- has no planar
embedding, and reducing arbitrary cycles instead of faces gave wrong values.

HOW IT WORKS
------------
Every vertex carries a fixed cyclic order of its three edges: its
orientation. With orientations, faces are defined on any graph (the graph is
drawn on a surface; such a graph is called a "ribbon graph"). To reduce a
cycle that is not a face, we first FLIP the cycle vertices that are oriented
the wrong way. Flipping a vertex (reversing its cyclic order) multiplies the
value by the chirality sign

    λ(a, b, c) = (-1)^(a+b+c+4(ab+bc+ca)) = (-1)^(-a²-b²-c²+2(ab+bc+ca))

(orientation.vertex_phase). Once the cycle is a face, the usual planar move
applies to it: a move involves only the cycle and the edges leaving it, and
once the cycle is a face that neighbourhood is a planar disc. This is the
classical Yutsis method for 3nj symbols.

The orientation comes from the drawing: the ket keeps its drawn
counter-clockwise order and the bra gets the mirror image
(gluer._attach_rotations). Every ket vertex has a mirror partner in the bra,
and flipping both multiplies by λ² = 1, so the NORM does not depend on the
drawing -- the drawing only decides the route the reduction takes.

CONVENTIONS
-----------
dart       (eid, end): edge `eid` seen from its end number `end` (0 or 1)
rot[v]     the darts at vertex v, in counter-clockwise order
succ(d)    the next dart counter-clockwise around d's vertex
face walk  from dart d: go along its edge, then turn to succ(opp(d))
face       a cycle x0 -> x1 -> ... such that at every vertex
           succ(arriving dart) == leaving dart

Coefficients are built with exactly the builders and label conventions of
graph_reducer.py, so the rest of the pipeline (apply_kroneckers,
expand_6j_symbolic, canonicalise_terms, the evaluators) is shared.
"""

from collections import deque

import networkx as nx

from .graph_reducer import (
    F_COUNTER,
    ReductionError,
    _ZERO_TERM_FALLBACK_TWO_J,
    build_6j_coeff,
    build_chirality_coeff,
    build_delta_coeff,
    build_kronecker_coeff,
    build_sum_coeff,
    build_theta_coeff,
    build_theta_sign_coeff,
)
from .norm_reducer import build_sign_coeff
from .orientation import vertex_phase
from .utils import f_range_with_symbolic, is_numeric_label

# -----------------------------------------------------------------------
# The data structure
# -----------------------------------------------------------------------


class RibbonGraph:
    """
    A graph together with a cyclic order of the half-edges at every vertex.

    Attributes
    ----------
    edges : dict
        edges[eid] = [vertex at end 0, vertex at end 1, label]. Moving a
        half-edge to another vertex just overwrites one of the two vertices.
    rot : dict
        rot[v] = list of the darts (eid, end) at v, counter-clockwise.
    """

    def __init__(self):
        self.edges = {}
        self.rot = {}
        self._next_eid = 0

    @classmethod
    def from_networkx(cls, graph):
        """
        Build from a glued graph whose nodes carry the "rotation" attribute
        written by gluer._attach_rotations: a counter-clockwise list of darts
        (vertex, neighbour, key), one per half-edge.

        Raises
        ------
        ReductionError
            If a vertex of degree 3 or more has no orientation, or if its
            orientation does not list exactly its own half-edges. (A vertex
            of degree 1 or 2 needs none: two elements have one cyclic order.)
        """
        rg = cls()
        dart_of = {}  # (vertex, neighbour, key) -> its darts (a loop has two)
        at_vertex = {}  # vertex -> all its darts, in no particular order
        for u, v, key, data in graph.edges(keys=True, data=True):
            eid = rg._new_eid()
            rg.edges[eid] = [u, v, data.get("label")]
            dart_of.setdefault((u, v, key), []).append((eid, 0))
            dart_of.setdefault((v, u, key), []).append((eid, 1))
            at_vertex.setdefault(u, []).append((eid, 0))
            at_vertex.setdefault(v, []).append((eid, 1))

        for vertex, darts in at_vertex.items():
            refs = graph.nodes[vertex].get("rotation")
            if refs is None:
                if len(darts) > 2:
                    raise ReductionError(
                        f"vertex {vertex!r} has no orientation. A non-planar "
                        f"graph can only be reduced when every vertex carries "
                        f"the cyclic order of its edges (node attribute "
                        f"'rotation'); glue_open_edges() sets it for every "
                        f"network built through Graph.evaluate_symbolic()."
                    )
                rg.rot[vertex] = darts
                continue
            # Translate (vertex, neighbour, key) references into darts. A
            # self-loop is referenced twice; its two darts are handed out in
            # order (for a loop both orders are mirror images of each other).
            pool = {ref: list(found) for ref, found in dart_of.items()}
            try:
                ring = [pool[tuple(ref)].pop(0) for ref in refs]
            except (KeyError, IndexError):
                ring = None
            if ring is None or sorted(ring) != sorted(darts):
                raise ReductionError(
                    f"the orientation of vertex {vertex!r} ({refs!r}) does not "
                    f"list exactly the edges of that vertex in the graph."
                )
            rg.rot[vertex] = ring
        return rg

    def _new_eid(self):
        self._next_eid += 1
        return self._next_eid - 1

    # --- navigation ------------------------------------------------------

    def vertex_of(self, dart):
        """The vertex a dart sits at."""
        return self.edges[dart[0]][dart[1]]

    @staticmethod
    def opp(dart):
        """The same edge, seen from its other end."""
        return (dart[0], 1 - dart[1])

    def far_vertex(self, dart):
        """The vertex at the other end of a dart's edge."""
        return self.vertex_of(self.opp(dart))

    def label_of(self, dart):
        return self.edges[dart[0]][2]

    def succ(self, dart):
        """The next dart counter-clockwise around the dart's vertex."""
        ring = self.rot[self.vertex_of(dart)]
        return ring[(ring.index(dart) + 1) % len(ring)]

    # --- surgery ----------------------------------------------------------

    def move_dart(self, dart, new_vertex):
        """Re-attach a half-edge to another vertex (the caller fixes rot)."""
        self.edges[dart[0]][dart[1]] = new_vertex


# -----------------------------------------------------------------------
# Orientation changes
# -----------------------------------------------------------------------


def _chirality_coeffs(a, b, c):
    """
    Coefficients for the flip sign λ(a, b, c). Numeric labels are evaluated
    now (the sign merges with every other numeric sign); symbolic ones become
    a "chirality" coefficient, evaluated once the spins are known.
    """
    if all(is_numeric_label(x) for x in (a, b, c)):
        if vertex_phase(float(a), float(b), float(c)) < 0:
            return [build_sign_coeff([("+", 1.0)])]
        return []
    return [build_chirality_coeff(a, b, c)]


def _flip(rg, vertex, coeffs):
    """
    Reverse the cyclic order at `vertex`.

    value(G) = λ(a, b, c) · value(G with the vertex flipped), with a, b, c the
    labels of its three edges, so λ is recorded before the reduction goes on
    with the flipped graph.
    """
    a, b, c = (rg.label_of(d) for d in rg.rot[vertex])
    coeffs.extend(_chirality_coeffs(a, b, c))
    rg.rot[vertex].reverse()


def _make_face(rg, cycle, coeffs):
    """
    Flip vertices until `cycle` is a face, and return its darts.

    `cycle` is a list of darts [d0, d1, ...] with d_i leaving x_i towards
    x_(i+1). At a trivalent vertex exactly one of the two directions of travel
    turns into the cycle (the external edge sits on one side or the other),
    so the vertices that are wrong in one direction are exactly those that
    are right in the other. We walk the cycle in whichever direction needs
    fewer flips, and flip the rest.
    """

    def wrong_vertices(darts):
        n = len(darts)
        return [
            rg.vertex_of(darts[(i + 1) % n])
            for i in range(n)
            if rg.succ(rg.opp(darts[i])) != darts[(i + 1) % n]
        ]

    forward = list(cycle)
    backward = [rg.opp(d) for d in reversed(cycle)]
    wrong_forward, wrong_backward = wrong_vertices(forward), wrong_vertices(backward)
    if len(wrong_forward) <= len(wrong_backward):
        darts, wrong = forward, wrong_forward
    else:
        darts, wrong = backward, wrong_backward
    for vertex in wrong:
        _flip(rg, vertex, coeffs)
    return darts


# -----------------------------------------------------------------------
# Local moves. Each returns True if it changed the graph.
# -----------------------------------------------------------------------


def _loop_or_degree2(rg, state):
    """
    A vertex with two half-edges.

    Both on the same edge: a closed loop of spin j, worth Δ_j.
    On two different edges a and b: a 2-valent vertex forces a = b
    (Kronecker), and the two edges merge into one.
    """
    for vertex, darts in list(rg.rot.items()):
        if len(darts) != 2:
            continue
        d1, d2 = darts
        if d1[0] == d2[0]:
            state["coeffs"].append(build_delta_coeff(rg.label_of(d1)))
            del rg.edges[d1[0]]
            del rg.rot[vertex]
            return True
        state["coeffs"].append(
            build_kronecker_coeff(rg.label_of(d1), rg.label_of(d2))
        )
        # Edge 1 takes the place of edge 2 at edge 2's far vertex.
        far2 = rg.opp(d2)
        w = rg.vertex_of(far2)
        ring = rg.rot[w]
        ring[ring.index(far2)] = d1
        rg.move_dart(d1, w)
        del rg.edges[d2[0]]
        del rg.rot[vertex]
        return True
    return False


def _tadpole(rg, state):
    """
    A vertex carrying a self-loop of spin j and one more edge x.

    A tadpole vanishes unless x = 0 (Kronecker(x, 0)); then the vertex is
    trivial and the loop is worth Δ_j. The far end of x loses that edge and
    becomes 2-valent, which _loop_or_degree2 handles next.
    """
    for vertex, darts in list(rg.rot.items()):
        if len(darts) != 3:
            continue
        eids = [d[0] for d in darts]
        loops = [e for e in set(eids) if eids.count(e) == 2]
        if not loops:
            continue
        loop_eid = loops[0]
        stem = next(d for d in darts if d[0] != loop_eid)
        far = rg.opp(stem)
        state["coeffs"].append(build_kronecker_coeff(rg.label_of(stem), 0.0))
        state["coeffs"].append(build_delta_coeff(rg.edges[loop_eid][2]))
        rg.rot[rg.vertex_of(far)].remove(far)
        del rg.edges[loop_eid]
        del rg.edges[stem[0]]
        del rg.rot[vertex]
        return True
    return False


def _is_reversed_cyclically(first, second):
    """True if `second` is a rotation of `first` read backwards."""
    backwards = first[::-1]
    return any(second == backwards[i:] + backwards[:i] for i in range(len(first)))


def _theta(rg, state):
    """
    Two vertices joined by three edges and nothing else: a theta network.

    Drawn in the plane, the three edges leave the two vertices in opposite
    cyclic orders. If both orders agree, the theta sits on a torus (one face
    only): flipping one vertex (factor λ) makes it planar. The planar theta
    is worth θ(a,b,c) = (-1)^(a+b+c) |Θ(a,b,c)|.
    """
    for u, darts_u in list(rg.rot.items()):
        if len(darts_u) != 3:
            continue
        neighbours = {rg.far_vertex(d) for d in darts_u}
        if len(neighbours) != 1:
            continue
        v = neighbours.pop()
        if v == u or len(rg.rot[v]) != 3:
            continue
        order_u = [d[0] for d in darts_u]
        order_v = [d[0] for d in rg.rot[v]]
        if not _is_reversed_cyclically(order_u, order_v):
            _flip(rg, v, state["coeffs"])
        a, b, c = (rg.edges[e][2] for e in order_u)
        state["coeffs"].append(build_theta_coeff(a, b, c))
        state["coeffs"].append(build_theta_sign_coeff(a, b, c))
        for e in order_u:
            del rg.edges[e]
        del rg.rot[u]
        del rg.rot[v]
        return True
    return False


def _digon(rg, state):
    """
    Two vertices u, v joined by two edges (a "bubble"), each with one more
    edge: a at u, b at v.

    Once the bubble is a face, it is worth Kronecker(a, b) · θ(a,j1,j2) / Δ_a
    times a single edge of spin a -- exactly graph_reducer's
    apply_two_cycle_reduction.
    """
    for u, darts_u in list(rg.rot.items()):
        if len(darts_u) != 3:
            continue
        for v in {rg.far_vertex(d) for d in darts_u}:
            if v == u or len(rg.rot[v]) != 3:
                continue
            parallel = [d for d in darts_u if rg.far_vertex(d) == v]
            if len(parallel) != 2:
                continue
            ext_u = next(d for d in darts_u if d not in parallel)
            back = {rg.opp(d) for d in parallel}
            ext_v = next(d for d in rg.rot[v] if d not in back)

            # u -> v along the first edge, back along the second.
            _make_face(rg, [parallel[0], rg.opp(parallel[1])], state["coeffs"])

            a, b = rg.label_of(ext_u), rg.label_of(ext_v)
            j1, j2 = rg.label_of(parallel[0]), rg.label_of(parallel[1])
            state["coeffs"].append(build_kronecker_coeff(a, b))
            state["coeffs"].append(build_theta_coeff(a, j1, j2))
            state["coeffs"].append(build_theta_sign_coeff(a, j1, j2))
            state["coeffs"].append(build_delta_coeff(a, -1))

            # The bubble becomes one edge: edge a now ends where edge b did.
            far_v = rg.opp(ext_v)
            w = rg.vertex_of(far_v)
            ring = rg.rot[w]
            ring[ring.index(far_v)] = ext_u
            rg.move_dart(ext_u, w)
            for d in parallel:
                del rg.edges[d[0]]
            del rg.edges[ext_v[0]]
            del rg.rot[u]
            del rg.rot[v]
            return True
    return False


def _triangle(rg, darts, state):
    """
    Contract the triangle face x0 -> x1 -> x2 into a single vertex.

    Same identity and labels as graph_reducer.apply_triangle_reduction, with
    (u, v, w) = (x0, x1, x2):
        triangle = {a b f; c d e} · θ(b,c,f) / Δ_f  ×  vertex (a, d, f).
    The new vertex (x2 is reused) must list the three external edges in the
    order they appear around the triangle: walking the face x0 -> x1 -> x2
    keeps the face on the right, so counter-clockwise around the contracted
    vertex they come as (x0's, x2's, x1's).
    """
    x = [rg.vertex_of(d) for d in darts]
    ext = []
    for i in range(3):
        on_cycle = {darts[i], rg.opp(darts[i - 1])}
        ext.append(next(d for d in rg.rot[x[i]] if d not in on_cycle))

    a, d, f = (rg.label_of(ext[i]) for i in range(3))
    e = rg.label_of(darts[0])  # x0 - x1
    c = rg.label_of(darts[1])  # x1 - x2
    b = rg.label_of(darts[2])  # x2 - x0
    state["coeffs"].append(build_6j_coeff(a, b, f, c, d, e))
    state["coeffs"].append(build_theta_coeff(b, c, f))
    state["coeffs"].append(build_theta_sign_coeff(b, c, f))
    state["coeffs"].append(build_delta_coeff(f, -1))

    for i in (0, 1):
        rg.move_dart(ext[i], x[2])
    for dart in darts:
        del rg.edges[dart[0]]
    del rg.rot[x[0]]
    del rg.rot[x[1]]
    rg.rot[x[2]] = [ext[0], ext[2], ext[1]]


def _f_move(rg, darts, state):
    """
    Shorten the face x0 -> x1 -> ... (length >= 4) by one: an F-move on its
    edge e = x0 - x1, exactly as graph_reducer.f_move_recouple_term.

    Labels: at u = x0, b is the face edge arriving from x_(L-1) and a the
    external edge; at v = x1, c is the face edge leaving to x2 and d the
    external edge. Because the cycle is a face, u reads (b, e, a) and v reads
    (e, c, d) counter-clockwise, i.e. going round the H formed by u, v and
    their legs one meets a, b, c, d in this order. The planar recoupling pairs
    the neighbours the other way round:
        u becomes {b, c, F}, counter-clockwise (F, b, c),
        v becomes {a, d, F}, counter-clockwise (F, d, a),
    with the new edge F between them carrying a summation variable.
    """
    u, v = rg.vertex_of(darts[0]), rg.vertex_of(darts[1])
    e_dart = darts[0]
    b_dart = rg.opp(darts[-1])
    c_dart = darts[1]
    a_dart = next(d for d in rg.rot[u] if d not in (e_dart, b_dart))
    d_dart = next(d for d in rg.rot[v] if d not in (rg.opp(e_dart), c_dart))
    a, b, c, d, e = (rg.label_of(x) for x in (a_dart, b_dart, c_dart, d_dart, e_dart))

    F_COUNTER["value"] += 1
    f_symbol = f"F_{F_COUNTER['value']}"
    rng = f_range_with_symbolic(a, b, d, c, known_ranges=state["f_ranges"])
    if rng is None:
        # Provably zero term: see graph_reducer._ZERO_TERM_FALLBACK_TWO_J.
        rng = {"Fmin": 0, "Fmax": _ZERO_TERM_FALLBACK_TWO_J, "parity": 0}
    state["coeffs"].append(build_sum_coeff(f_symbol, rng))
    state["f_ranges"][f_symbol] = (rng.get("Fmin"), rng.get("Fmax"))
    state["coeffs"].append(build_6j_coeff(a=a, b=b, f=f_symbol, c=c, d=d, e=e))

    rg.move_dart(c_dart, u)
    rg.move_dart(a_dart, v)
    rg.edges[e_dart[0]][2] = f_symbol
    rg.rot[u] = [e_dart, b_dart, c_dart]
    rg.rot[v] = [rg.opp(e_dart), d_dart, a_dart]


# -----------------------------------------------------------------------
# Cycle search
# -----------------------------------------------------------------------


def _path_darts(rg, start, goal, skip_eid):
    """Darts of a shortest path start -> goal avoiding edge skip_eid (BFS)."""
    arrived_by = {start: None}  # vertex -> dart used to reach it
    queue = deque([start])
    while queue:
        x = queue.popleft()
        for dart in rg.rot[x]:
            if dart[0] == skip_eid:
                continue
            y = rg.far_vertex(dart)
            if y in arrived_by:
                continue
            arrived_by[y] = dart
            if y == goal:
                path = []
                while y != start:
                    path.append(arrived_by[y])
                    y = rg.vertex_of(arrived_by[y])
                return path[::-1]
            queue.append(y)
    return None


def _shortest_cycle(rg):
    """
    Darts of a shortest cycle, or None if there is none.

    Called once loops, digons and thetas are gone, so the answer has length 3
    or more and no chord (a chord would make a shorter cycle), and every
    cycle vertex has exactly one edge leaving the cycle. Ties go to the first
    edge in creation order, so the reduction is deterministic.

    Always reducing a SHORTEST cycle guarantees termination: an F-move turns
    a face of length L into one of length L-1, so the shortest cycle length
    drops at every F-move until a triangle appears, and every triangle move
    removes two vertices.
    """
    best = None
    for eid, (x, y, _label) in rg.edges.items():
        if x == y:
            continue
        path = _path_darts(rg, x, y, skip_eid=eid)
        if path is None:
            continue
        cycle = path + [(eid, 1)]  # back from y to x along edge eid
        if best is None or len(cycle) < len(best):
            best = cycle
            if len(best) == 3:
                break  # nothing shorter is possible any more
    return best


def _all_shortest_cycles(rg):
    """
    Every shortest cycle (as found from each edge), each listed once.

    The candidates the reduction-order search draws from (see
    reduction_order.py): any shortest cycle keeps the termination argument of
    _shortest_cycle, but different ones put different F's into the next 6j.

    Returns
    -------
    list of lists of darts
        Same dart format as _shortest_cycle. Deterministic order (the caller
        draws from it with a seeded random.Random, so the same graph must
        always give the same list); [] if the graph has no cycle.

    Cost: one BFS per edge, O(E * (V + E)); called once per F-move only.
    """
    found = []
    for eid, (x, y, _label) in rg.edges.items():
        if x == y:
            continue  # a loop is removed by the local moves, never F-moved
        path = _path_darts(rg, x, y, skip_eid=eid)
        if path is not None:
            found.append(path + [(eid, 1)])
    if not found:
        return []
    shortest = min(len(c) for c in found)
    # The same cycle is found once from each of its edges, each time read
    # from another starting point. Its SET of edges is the same every time,
    # so a frozenset of edge ids identifies it (a tuple of darts would not).
    # A dict keeps the first one found, in edge order: deterministic.
    unique = {}
    for cycle in found:
        if len(cycle) == shortest:
            unique.setdefault(frozenset(eid for eid, _end in cycle), cycle)
    return list(unique.values())


# -----------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------


def reduce_ribbon(glued_graph, max_iters=10000, rng=None):
    """
    Reduce a glued graph that is not planar to a list of coefficients.

    Same contract as graph_reducer.reduce_all_cycles(), which calls this for
    non-planar graphs: returns [term] with term["coeffs"] the complete list of
    coefficients (the graph is fully consumed), or raises ReductionError --
    never a partial result.

    Parameters
    ----------
    glued_graph : nx.MultiGraph
        A closed graph whose vertices carry the "rotation" attribute (see
        gluer._attach_rotations).
    max_iters : int
        Safety cap on the number of moves.
    rng : random.Random, optional
        None (default): the fixed order -- the first shortest cycle, F-move
        on its first edge. Given: before each F-move, draw the cycle among
        all shortest ones and the edge among the cycle's edges. Any choice
        gives the same value (only the formula changes); see
        reduction_order.py, which searches these choices.
    """
    rg = RibbonGraph.from_networkx(glued_graph)
    state = {"coeffs": [], "f_ranges": {}}
    local_moves = (_loop_or_degree2, _tadpole, _theta, _digon)

    for _ in range(max_iters):
        if not rg.edges:
            return [
                {
                    "graph": nx.MultiGraph(),
                    "coeffs": state["coeffs"],
                    "f_ranges": state["f_ranges"],
                }
            ]
        if any(move(rg, state) for move in local_moves):
            continue  # any() stops at the first move that applied
        cycle = _shortest_cycle(rg)
        if cycle is None:
            raise ReductionError(
                f"the non-planar reduction is stuck: {len(rg.edges)} edge(s) "
                f"remain but contain no cycle, so the graph is not a closed "
                f"trivalent network. Vertex degrees present: "
                f"{sorted({len(r) for r in rg.rot.values()})}."
            )
        # Only F-moves are drawn at random: they create the F's. A triangle
        # move creates none, so its order does not change the summation.
        if rng is not None and len(cycle) > 3:
            cycle = rng.choice(_all_shortest_cycles(rg))
        darts = _make_face(rg, cycle, state["coeffs"])
        if len(darts) == 3:
            _triangle(rg, darts, state)
        else:
            if rng is not None:
                # A face walk read from another starting dart is the same
                # face: rotating the list moves the F-move to another edge.
                k = rng.randrange(len(darts))
                darts = darts[k:] + darts[:k]
            _f_move(rg, darts, state)

    raise ReductionError(
        f"the non-planar reduction hit its {max_iters}-move safety cap with "
        f"{len(rg.edges)} edge(s) left."
    )
