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

import math
import networkx as nx
from typing import Optional, List
from src.api import UnitArg

# -----------------------------------------------------------------------
# Triangular conditions
# -----------------------------------------------------------------------


# Spin networks require that the three spin labels at every trivalent vertex
# satisfy two conditions simultaneously:
#   1. Triangle inequality: each label ≤ sum of the other two.
#   2. Integer-sum rule: j1+j2+j3 must be an integer (ensures valid SU(2) coupling).
# This function checks both at once for a single set of three labels.
def vertex_satisfies_triangular_conditions(labels):
    a, b, c = labels
    if not all(isinstance(x, (int, float)) for x in (a, b, c)):
        return True  # symbolic labels are validated later during summation
    if (a + b + c) % 1 != 0:  # integer-sum check
        return False
    return (
        abs(a - b) <= c <= a + b
        and abs(b - c) <= a <= b + c
        and abs(c - a) <= b <= c + a
    )


# Walk every trivalent vertex in the graph and raise ValueError if any vertex
# violates the triangular conditions. Non-numeric labels (e.g. symbolic F_k)
# are skipped because their validity is checked later during summation.
def check_triangular_condition(graph):
    for node in graph.nodes:
        neighbors = list(graph.neighbors(node))
        if len(neighbors) == 3:
            labels = []
            for neighbor in neighbors:
                edge_data = graph[node][neighbor]
                for key, data in edge_data.items():
                    label = data.get("label", None)
                    if isinstance(label, (int, float)):
                        labels.append(label)
            if len(labels) == 3 and not vertex_satisfies_triangular_conditions(labels):
                raise ValueError(f"Triangular condition not satisfied at node {node}")


# -----------------------------------------------------------------------
# Allowed range for a labelled edge (triangle inequality at its vertices)
# -----------------------------------------------------------------------


# Given a graph and the label of one of its edges, find the tightest
# [j_min, j_max] half-integer range that label may take without violating
# the triangular inequality |a-b| <= label <= a+b at either endpoint.
# Only endpoints where BOTH other incident edges are already numeric can
# constrain the range; open ends (degree < 3) and vertices where a second
# edge is still symbolic contribute no bound from that side. Bounds from
# every edge/vertex sharing this label are intersected together.
# Returns None if no vertex could constrain it (caller should fall back to
# a default range, e.g. when every neighbouring edge is also symbolic).
def edge_triangle_range(nx_graph, label, args: Optional[List[UnitArg]] = None):
    label_str = str(label)
    j_min, j_max = 0.0, None

    for u, v, k, data in nx_graph.edges(keys=True, data=True):
        if str(data.get("label")) != label_str:
            continue
        for node in (u, v):
            if nx_graph.degree(node) != 3:
                continue  # open end: no third edge at this vertex to bound it
            others = [
                edata.get("label")
                for nbr, edict in nx_graph[node].items()
                for ek, edata in edict.items()
                if str(edata.get("label")) != label_str
            ]
            if len(others) == 2:
                if args is not None:
                    arg_map = {str(a.label): a.value for a in args}
                    others = [arg_map.get(str(x), x) for x in others]
                if all(is_numeric_label(x) for x in others):
                    a, b = (float(x) for x in others)
                    j_min = max(j_min, abs(a - b))
                    j_max = (a + b) if j_max is None else min(j_max, a + b)

    if j_max is None:
        return None
    return (j_min, j_max)


# Map an edge-value range back to a range for the one free symbol inside the
# edge's label.  Example: label = m - 1 + 0.5, edge range (0.5, 2.5)
#   -> m - 0.5 in [0.5, 2.5]  ->  m in [1.0, 3.0].
# Only labels LINEAR in the symbol are supported (coef * symbol + const).
#   label_expr : sympy expression, the edge label with numeric parts filled in
#   symbol     : the sympy Symbol being scanned
#   edge_rng   : (j_min, j_max) from edge_triangle_range() for that edge
# Returns (s_min, s_max) as floats.
def symbol_range_from_label(label_expr, symbol, edge_rng):
    import sympy as sp

    poly = sp.Poly(label_expr, symbol)
    if poly.degree() != 1:
        raise ValueError(f"Label {label_expr} is not linear in {symbol}")
    coef, const = (float(c) for c in poly.all_coeffs())  # [coef, const]
    j_min, j_max = edge_rng
    # Invert  j = coef * s + const; a negative coef swaps the bounds.
    if coef == 0:
        raise ValueError(f"Label {label_expr} has zero coefficient for {symbol}")
    if coef > 0:
        s_min = (j_min - const) / coef
        s_max = (j_max - const) / coef
    else:
        s_min = (j_max - const) / coef
        s_max = (j_min - const) / coef
    return (s_min, s_max)


# Expands a (j_min, j_max) range from edge_triangle_range() into the list of
# individual half-integer spin values, stepping by 1 (the coupling step for
# a fixed pair of other edges — j and j+1 both satisfy the same triangle).
def spin_values_in_range(j_min, j_max, step=1.0):
    n_steps = int(round((j_max - j_min) / step))
    return [j_min + i * step for i in range(n_steps + 1)]


# -----------------------------------------------------------------------
# Face cycles and topology
# -----------------------------------------------------------------------

# Spin network reduction works face by face. These helpers identify the faces
# (cycles) of the planar graph so that F-moves and triangle reductions can
# pick which face to attack next.


# Returns a list of node-lists, each representing one cycle.
# For planar graphs, uses the full planar embedding (enumerates all faces,
# which gives a richer set than a cycle basis alone).
# For non-planar graphs, falls back to a minimum cycle basis. Those cycles
# are NOT faces, and the reduction moves (F-moves, triangle reductions) are
# face identities, so reducing them gives wrong values: reduce_all_cycles()
# therefore never gets here with a non-planar graph -- it hands such graphs
# to ribbon_reducer.py, which turns cycles into faces by flipping vertices.
def list_face_cycles(G):
    is_planar, certificate = nx.check_planarity(G)
    if not is_planar:
        return nx.minimum_cycle_basis(nx.Graph(G))

    faces = []
    visited = set()

    for u in certificate:
        for v in certificate[u]:
            if (u, v) in visited:
                continue
            face = list(certificate.traverse_face(u, v))
            faces.append(face)
            for i in range(len(face)):
                a = face[i]
                b = face[(i + 1) % len(face)]
                visited.add((a, b))

    return faces


# Returns the second-largest face (skipping the outer/infinite face, which is
# the largest). Used historically; pick_smallest_interior_face_gt3 is preferred.
def pick_largest_interior_face(faces):
    if not faces:
        return None
    faces_sorted = sorted(faces, key=len, reverse=True)
    if len(faces_sorted) > 1:
        return faces_sorted[1]
    return faces_sorted[0]


# Returns the smallest interior face with more than 3 nodes.
# Triangles are handled by apply_triangle_reduction; this finds the next
# target for an F-move (which reduces a face's length by 1).
def pick_smallest_interior_face_gt3(cycles):
    cycles_gt3 = [c for c in cycles if len(c) > 3]
    if not cycles_gt3:
        return None
    return min(cycles_gt3, key=len)


# -----------------------------------------------------------------------
# Edge and neighbor helpers for trivalent graphs
# -----------------------------------------------------------------------


# In a trivalent (3-valent) graph every vertex has exactly 3 neighbours.
# When a vertex sits on a cycle, two of those neighbours are cycle-neighbours
# and one is external. This function returns that external neighbour.
def external_neighbor_in_trivalent(G, v, cycle_nodes):
    for nbr in G.neighbors(v):
        if nbr not in cycle_nodes:
            return nbr
    return None


# Returns the label on the first parallel edge found between u and v.
# In a MultiGraph there may be several; we only want the representative label.
def get_edge_label(G, u, v):
    if G.has_edge(u, v):
        for k, data in G[u][v].items():
            return data.get("label", None)
    return None


# Removes one edge instance between u and v (uses the first internal key).
# Used during graph reductions where a single edge must be surgically deleted
# without accidentally removing a parallel edge.
def remove_one_cycle_edge(G, u, v):
    if G.has_edge(u, v):
        k = next(iter(G[u][v].keys()))
        G.remove_edge(u, v, key=k)


# Adds a labeled edge between u and v. Thin wrapper kept for readability.
def add_edge_with_label(G, u, v, label):
    G.add_edge(u, v, label=label)


# In a 2-cycle (digon), vertex v has exactly 2 edges to 'other' and 1 external
# edge. Returns (external_neighbour, label_of_external_edge).
def single_external_neighbor_and_label(G, v, other):
    for nbr in G.neighbors(v):
        if nbr == other:
            continue
        lbl = get_edge_label(G, v, nbr)
        return nbr, lbl
    return None, None


# Returns all (label, neighbour) pairs for edges incident to v that do NOT go
# to 'other'. In a trivalent graph this gives the two non-pair edges, which
# are the two external edges of a digon vertex.
def incident_labels_excluding_pair(G, v, other):
    out = []
    for nbr in G.neighbors(v):
        if nbr == other:
            continue
        lbl = get_edge_label(G, v, nbr)
        out.append((lbl, nbr))
    return out


# Returns all labels on parallel edges between u and v.
# A digon has 2, a theta-graph vertex pair has 3.
def uv_parallel_labels(G, u, v):
    labels = []
    if G.has_edge(u, v):
        for k, data in G[u][v].items():
            labels.append(data.get("label", None))
    return labels


# -----------------------------------------------------------------------
# Numeric check and spin conversion
# -----------------------------------------------------------------------


# Edge labels can be numeric (1, 0.5, 1.5 …), symbolic strings ("F_1"),
# or sympy expressions (e.g. a + 2*b from parse_spin_label).
# This predicate is used throughout to decide whether to compute a numeric
# range or leave a label as a symbolic placeholder.
def is_numeric_label(x):
    if isinstance(x, (int, float)):
        return True
    if isinstance(x, str):
        try:
            float(x)
            return True
        except ValueError:
            return False
    # Sympy numeric constants (e.g. Integer(2), Rational(1,2))
    try:
        import sympy

        if isinstance(x, sympy.Basic) and x.is_number:
            return True
    except ImportError:
        pass
    return False


# Parse a raw label string from the graph editor or a graphml file into the
# appropriate Python type:
#   - purely numeric string  → float   (e.g. "1.5"   → 1.5)
#   - single identifier      → str     (e.g. "F_1"   → "F_1",  backward-compatible)
#   - algebraic expression   → sympy   (e.g. "a+2b"  → a + 2*b)
#     Implicit multiplication is supported: "2b" means 2*b.
# Returns the original string unchanged on any parse failure.
def parse_spin_label(text: str):
    if not isinstance(text, str):
        return text
    text = text.strip()
    if not text:
        return text

    # 1. Numeric
    try:
        return float(text)
    except ValueError:
        pass

    # 2. Sympy with implicit multiplication ("2b" → 2*b)
    try:
        from sympy.parsing.sympy_parser import (
            parse_expr,
            standard_transformations,
            implicit_multiplication_application,
        )

        expr = parse_expr(
            text,
            transformations=standard_transformations
            + (implicit_multiplication_application,),
            evaluate=True,
        )
        if expr.is_number:  # e.g. "3/2" → 1.5
            return float(expr)
        if expr.is_Symbol:  # simple identifier → keep as string
            return str(expr)
        return expr  # compound expression → sympy Expr
    except Exception:
        pass

    # 3. Fallback: return as string
    return text


# Spins are stored as floats (0, 0.5, 1, 1.5 …). wigxjpf and many range
# calculations work in doubled integers (0, 1, 2, 3 …) to avoid fractions.
# This converts one spin value to its doubled integer.
def to_doubled(x):
    return int(round(2 * x))


# -----------------------------------------------------------------------
# Summation range computation for F-moves
# -----------------------------------------------------------------------


# When an F-move introduces a new intermediate spin F, its allowed range is
# fixed by the triangle inequality at the TWO VERTICES THE NEW F EDGE TOUCHES.
#
# f_move_recouple_term (graph_reducer.py) rewires the cycle so that afterwards
#     u_node carries (b, c, F)      and      v_node carries (a, d, F)
# -- u keeps its edge to b_node and gains the edge to c_node, while v keeps its
# edge to d_node and gains the edge to a_node.  expand_6j_symbolic confirms the
# same pairing: it emits Theta(b, c, f) and Theta(a, d, f), one per F vertex.
#
# Hence the two simultaneous conditions are
#     |b - c| <= F <= b + c      and      |a - d| <= F <= a + d
# so Fmin = max(|b-c|, |a-d|) and Fmax = min(b+c, a+d), in doubled units.
#
# NOTE: this previously paired (b,d) and (a,c) -- neither of which is a vertex
# of the graph.  That gave a range that was both too narrow and offset: for
# a=2, b=1, d=2, c=1 it returned 1..3 where the true support is 0..2, silently
# dropping the F=0 term from every norm.
#
# Builds a Python-expression string combining two range-bound sources
# (either a label name, substituted at eval() time, or a literal number).
# Shared by f_range_with_symbolic (building a single F-move's bound) and
# merge_f_ranges (intersecting two F-moves' bounds after a Kronecker
# constraint identifies their summation variables).
def build_expr(op, x, y):
    x_str = str(x)
    y_str = str(y)
    if op == "abs_diff":
        return f"abs({x_str} - ({y_str}))"
    elif op == "sum":
        return f"{x_str} + {y_str}"
    elif op == "max":
        return f"max({x_str}, {y_str})"
    elif op == "min":
        return f"min({x_str}, {y_str})"
    else:
        return f"{op}({x_str}, {y_str})"


# Returns None if the parity of the two conditions is inconsistent (no valid F).
# All arguments must be numeric; use f_range_with_symbolic for mixed cases.
def f_range_symbolic(a, b, d, c):
    if not all(map(is_numeric_label, [a, b, d, c])):
        return None
    A, B, D, C = map(to_doubled, (a, b, d, c))
    Fmin = max(abs(B - C), abs(A - D))
    Fmax = min(B + C, A + D)
    parity_bc = (B + C) % 2
    parity_ad = (A + D) % 2
    if parity_bc != parity_ad:
        return None
    return {"Fmin": Fmin, "Fmax": Fmax, "parity": parity_bc}


# Extended version of f_range_symbolic that also handles symbolic labels
# (e.g. a previous F-variable). When labels are numeric, delegates to
# f_range_symbolic for exact bounds. When some labels are symbolic, uses
# their known ranges (from known_ranges dict) to compute tighter numeric
# bounds than the conservative default [0, 40].
#
# Returns a dict with:
#   Fmin, Fmax  – tight bounds in doubled units
#   parity      – expected parity (0 if symbolic; exact if numeric)
#   symbolic    – True if any label was symbolic
#   depends_on  – list of symbolic variable names that affect this range
def f_range_with_symbolic(a, b, d, c, known_ranges=None):
    if known_ranges is None:
        known_ranges = {}

    all_numeric = all(map(is_numeric_label, [a, b, d, c]))

    if all_numeric:
        rng = f_range_symbolic(a, b, d, c)
        if rng is not None:
            rng["symbolic"] = False
            return rng
        else:
            return None

    symbolic_labels = [lbl for lbl in [a, b, d, c] if not is_numeric_label(lbl)]

    def get_value_range(x):
        # Return (min, max) in doubled units for a label.
        #
        # For a label whose value truly isn't known yet (a free network
        # argument, or an F-variable not yet in known_ranges), the honest
        # bound is [0, inf] -- NOT a finite guess. A finite placeholder here
        # (this used to be [0, 40], i.e. j up to 20) would make the interval
        # arithmetic below conclude "infeasible" for perfectly valid F-moves
        # whose true range depends on a free variable's eventual value,
        # discarding the correct *symbolic* Fmin/Fmax expression built below
        # in favour of a hard-coded numeric one -- silently truncating any
        # network evaluated at spin > 20. Using inf here only weakens the
        # (best-effort) early-elimination check and the nested-range hint
        # fed to later F-moves; it never reaches a runtime Sum bound, since
        # the runtime bound always comes from the symbolic_Fmin/symbolic_Fmax
        # expressions once symbolic=True (see the unit note below).
        if is_numeric_label(x):
            doubled = to_doubled(x)
            return (doubled, doubled)
        elif x in known_ranges:
            return known_ranges[x]
        else:
            return (0, math.inf)

    a_min, a_max = get_value_range(a)
    b_min, b_max = get_value_range(b)
    c_min, c_max = get_value_range(c)
    d_min, d_max = get_value_range(d)

    # The two conditions pair (b, c) and (a, d) -- the vertices the new F edge
    # touches.  See the comment on f_range_symbolic.
    bc_diff_min = max(
        0,
        abs(b_min - c_max) if b_min >= c_max else 0,
        abs(b_max - c_min) if b_max <= c_min else 0,
    )
    ad_diff_min = max(
        0,
        abs(a_min - d_max) if a_min >= d_max else 0,
        abs(a_max - d_min) if a_max <= d_min else 0,
    )

    bc_sum_max = b_max + c_max
    ad_sum_max = a_max + d_max

    fmin = max(bc_diff_min, ad_diff_min)
    fmax = min(bc_sum_max, ad_sum_max)

    if fmin > fmax:
        return None

    # IMPORTANT — units.  The integer Fmin/Fmax above are in DOUBLED units
    # (get_value_range doubles numeric labels), because they feed the
    # known_ranges tightening in graph_reducer.  The *string* expressions below
    # are used verbatim by terms_to_formula_string, which does NOT divide them
    # by 2, so they must be in ordinary spin units.  A symbolic name substitutes
    # to a spin value, so a numeric label must be emitted as its spin value too
    # -- using to_doubled() here would make one side of the max()/min() twice
    # the other.
    def num(x):
        v = float(x)
        return str(int(v)) if v == int(v) else str(v)

    bc_diff = (
        build_expr("abs_diff", b, c)
        if not is_numeric_label(b) or not is_numeric_label(c)
        else num(abs(float(b) - float(c)))
    )
    ad_diff = (
        build_expr("abs_diff", a, d)
        if not is_numeric_label(a) or not is_numeric_label(d)
        else num(abs(float(a) - float(d)))
    )
    fmin_expr = build_expr("max", bc_diff, ad_diff)

    bc_sum = (
        build_expr("sum", b, c)
        if not is_numeric_label(b) or not is_numeric_label(c)
        else num(float(b) + float(c))
    )
    ad_sum = (
        build_expr("sum", a, d)
        if not is_numeric_label(a) or not is_numeric_label(d)
        else num(float(a) + float(d))
    )
    fmax_expr = build_expr("min", bc_sum, ad_sum)

    return {
        "Fmin": fmin,
        "Fmax": fmax,
        "parity": 0,
        "symbolic": True,
        "symbolic_Fmin": fmin_expr,
        "symbolic_Fmax": fmax_expr,
        "depends_on": symbolic_labels,
    }


# Intersects two summation ranges for the SAME variable -- used when a
# Kronecker constraint identifies two different F-moves' summation
# variables (norm_reducer.apply_kroneckers). Must preserve any symbolic
# bound rather than collapsing to the internal numeric Fmin/Fmax estimate:
# that estimate can be math.inf for a not-yet-resolved dependency (see
# get_value_range above), and embedding inf as a literal runtime Sum bound
# would make the final evaluation loop forever instead of terminating.
# Returns None if the two ranges are numerically proven disjoint.
def merge_f_ranges(old_rng, rng):
    Fmin = max(old_rng["Fmin"], rng["Fmin"])
    Fmax = min(old_rng["Fmax"], rng["Fmax"])
    if Fmin > Fmax:
        return None

    parity = old_rng.get("parity", rng.get("parity"))
    is_symbolic = old_rng.get("symbolic", False) or rng.get("symbolic", False)

    if not is_symbolic:
        return {"Fmin": Fmin, "Fmax": Fmax, "parity": parity}

    def bound_source(one_rng, key):
        expr_key = "symbolic_" + key
        if expr_key in one_rng:
            return one_rng[expr_key]
        # No symbolic expression on this side: fall back to its literal
        # value, converted from doubled units to ordinary spin units.
        value = one_rng[key]
        if math.isinf(value):
            return "float('inf')"
        spin_value = value / 2
        if spin_value == int(spin_value):
            return str(int(spin_value))
        return str(spin_value)

    fmin_expr = build_expr(
        "max", bound_source(old_rng, "Fmin"), bound_source(rng, "Fmin")
    )
    fmax_expr = build_expr(
        "min", bound_source(old_rng, "Fmax"), bound_source(rng, "Fmax")
    )
    depends_on = sorted(
        set(old_rng.get("depends_on", [])) | set(rng.get("depends_on", []))
    )

    return {
        "Fmin": Fmin,
        "Fmax": Fmax,
        "parity": parity,
        "symbolic": True,
        "symbolic_Fmin": fmin_expr,
        "symbolic_Fmax": fmax_expr,
        "depends_on": depends_on,
    }


# When F-moves are nested (one F-variable appears in the range of another),
# we can tighten bounds by iterating outermost-first and recording each
# variable's numeric range as it is resolved. Returns {var: (Fmin, Fmax)}.
def compute_nested_ranges(summation_variables, all_ranges_info):
    known_ranges = {}

    for var in summation_variables:
        if var not in all_ranges_info:
            known_ranges[var] = (0, math.inf)
            continue

        range_info = all_ranges_info[var]

        if not range_info.get("symbolic", False):
            known_ranges[var] = (range_info["Fmin"], range_info["Fmax"])
        else:
            known_ranges[var] = (range_info["Fmin"], range_info["Fmax"])

    return known_ranges
