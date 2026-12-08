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
SpinNetworkCalculator – Public Library API
==========================================
This module is the main entry point for using SpinNetworkCalculator as a
Python library (e.g. in a Jupyter Notebook).  It wraps the mathematical
pipeline in a clean in-memory API.

Quick-start
-----------
    from src.api import new_network, load_network

    snet = new_network()                   # opens the drawing GUI
    args = snet.get_args()                 # list of free (symbolic) spin labels
    args[0].value = 1.5                    # assign a concrete spin value
    snet.set_args(args)                    # apply the assignment to the graph

    formula = snet.evaluate_symbolic()     # full graph reduction (expensive)
    formula.save("result.pdf", "pdf")      # save LaTeX expression
    result  = formula.evaluate_numeric()   # numerical value

    # Or load an existing graph from disk:
    snet = load_network("drawn_graph.graphml")

Classes
-------
UnitArg     – one free spin variable (label + assigned value)
Graph       – trivalent spin network graph with evaluation methods
SpinNetwork – user-facing wrapper around Graph (extend with future methods here)
Formula     – symbolic norm expression; supports numeric evaluation and saving

Jupyter / GUI note
------------------
display(), modify(), transition_to() and new_network() open Tkinter
windows.  Each window runs in its own Python process (scripts/gui_runner.py),
so no  %gui tk  is needed in Jupyter, and a Tk crash cannot kill the kernel.
"""

from __future__ import annotations

import copy
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import networkx as nx

# ---------------------------------------------------------------------------
# Path setup – makes "from src.X import ..." work from any working directory
# ---------------------------------------------------------------------------
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SRC_DIR)
for _p in (_SRC_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.evolution import LineageError, Transition  # noqa: E402

# ===========================================================================
# UnitArg  –  one free spin variable
# ===========================================================================


@dataclass
class UnitArg:
    """
    One free unit variable in a spin network.

    When a graph edge carries a *symbolic* label (e.g. "j_3") instead of a
    concrete number (e.g. 1.5), that label becomes a free variable represented
    by a UnitArg.  The user must assign a numeric value to every UnitArg
    before the norm can be evaluated numerically.

    Attributes
    ----------
    label : str
        The edge-label name as it appears in the graph (e.g. "j_3", "a").
    value : float or sympy expression
        Starts as a sympy.Symbol (symbolic); becomes a float once assigned.
    """

    label: str
    value: object  # float when assigned, sympy.Basic (a sympy Symbol) when free

    @property
    def is_numeric(self) -> bool:
        """
        True when this variable holds a concrete number (int or float).
        """
        from src.utils import is_numeric_label

        return is_numeric_label(self.value)

    def __repr__(self) -> str:
        status = "numeric" if self.is_numeric else "symbolic"
        return f"UnitArg(label={self.label!r}, value={self.value!r}, [{status}])"


# ===========================================================================
# Internal helpers  –  GraphML I/O and formula-string parsing
# ===========================================================================


def _load_graphml(path: str) -> nx.MultiGraph:
    """
    Load a .graphml file and return a NetworkX MultiGraph.

    Edge labels are parsed from their stored string form to the correct
    Python type (float, sympy.Symbol, or sympy expression).  Node
    positions stored as x/y attributes are converted to the 'pos' tuple
    attribute expected by the rest of the code.

    Parameters
    ----------
    path : str
        Path to a .graphml file saved by the drawing GUI or Graph.save().
    """
    from src.utils import parse_spin_label  # lazy import avoids circular deps

    graph = nx.read_graphml(path, force_multigraph=True)

    # Convert each edge label from string to its proper Python type
    for u, v, data in graph.edges(data=True):
        if "label" in data:
            data["label"] = parse_spin_label(str(data["label"]))

    # Restore node positions; fall back to layout algorithm if not stored
    fallback_pos = nx.kamada_kawai_layout(graph)
    for node in graph.nodes:
        attrs = graph.nodes[node]
        if "x" in attrs and "y" in attrs:
            attrs["pos"] = (float(attrs["x"]), float(attrs["y"]))
        else:
            attrs["pos"] = fallback_pos[node]

    return graph


def _is_xy(pos) -> bool:
    """True if `pos` is a 2-element sequence (tuple, list or numpy array)."""
    try:
        return len(pos) == 2 and not isinstance(pos, str)
    except TypeError:
        return False


def _gui_copy(graph: nx.MultiGraph) -> nx.MultiGraph:
    """
    Copy of `graph` whose positions are pixel-sized, for the Tkinter GUIs.

    The GUIs draw x / y as pixels.  A layout in [-1, 1] (e.g. from
    nx.kamada_kawai_layout) would be squeezed into a few pixels, so a
    drawing smaller than 50 units is scaled up to fit an 800 x 600 box.
    The scale is uniform and positive, so the cyclic order of edges at
    every vertex -- and hence every orientation sign -- is unchanged.
    """
    g = graph.copy()
    points = {n: tuple(float(v) for v in d["pos"])
              for n, d in g.nodes(data=True) if _is_xy(d.get("pos"))}
    if not points:
        return g
    # Store plain tuples: _save_graphml writes x / y (which the GUIs read)
    # only for tuple/list positions, not for numpy arrays.
    for n, p in points.items():
        g.nodes[n]["pos"] = p
    xs = [p[0] for p in points.values()]
    ys = [p[1] for p in points.values()]
    extent = max(max(xs) - min(xs), max(ys) - min(ys))
    if extent >= 50:
        return g  # already pixel-sized: leave the user's drawing alone
    scale = 600.0 / (extent or 1.0)
    for n, (x, y) in points.items():
        g.nodes[n]["pos"] = (100 + (x - min(xs)) * scale, 100 + (y - min(ys)) * scale)
    return g


def _run_gui(tool: str, path: str) -> int:
    """
    Open one Tkinter GUI in a child Python process and wait for it to close.

    The GUI must not run inside the Jupyter kernel: on macOS, repeatedly
    creating / destroying tk.Tk() in one process leaves Tk holding a pointer
    to a freed interpreter, and the kernel segfaults (see gui_runner.py).
    Data goes in and out through the .graphml file at `path`.

    Parameters
    ----------
    tool : str
        "inspect", "modify", "transition" or "new" (see gui_runner.py).
    path : str
        Graph file handed to the tool.

    Returns
    -------
    int
        The child's exit code (0 = normal close; negative = killed by a
        signal, e.g. -11 for a segfault).  Callers check their output files
        rather than trusting this code: Tk can crash *after* a save.
    """
    import subprocess
    import warnings

    runner = os.path.join(_ROOT_DIR, "scripts", "gui_runner.py")
    # sys.executable = the Python running this kernel, so the child sees the
    # same installed packages.  Output is captured and re-printed so that it
    # appears in the notebook rather than in the Jupyter server's terminal.
    result = subprocess.run(
        [sys.executable, runner, tool, path], capture_output=True, text=True
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode != 0:
        warnings.warn(f"GUI '{tool}' exited with code {result.returncode}")
    return result.returncode


def _save_graphml(graph: nx.MultiGraph, path: str) -> None:
    """
    Save a NetworkX MultiGraph to a .graphml file.

    GraphML does not support Python tuples or sympy expressions as attribute
    values, so they are converted to strings before writing.

    Parameters
    ----------
    graph : nx.MultiGraph
        The graph to save.
    path : str
        Destination file path (should end in .graphml).
    """
    graph_copy = graph.copy()

    # Graph-level attributes: complex phase → string
    if "phase" in graph_copy.graph:
        graph_copy.graph["phase"] = str(graph_copy.graph["phase"])

    # Node attributes: convert anything GraphML cannot serialise (tuples, lists,
    # numpy arrays, sympy expressions, …) to a plain string.
    _graphml_ok = (bool, int, float, str)
    for node, attrs in graph_copy.nodes(data=True):
        # "pos" is a tuple, which GraphML can't store; below it becomes the
        # string "(x, y)", which _load_graphml does NOT parse back.  Also
        # write separate float x / y attributes -- the form _load_graphml
        # reads -- so positions survive a save/load round trip instead of
        # being replaced by a fresh layout.  Positions matter: vertex
        # orientations (and hence signs on non-planar graphs) are derived
        # from them.
        pos = attrs.get("pos")
        if isinstance(pos, (tuple, list)) and len(pos) == 2:
            try:
                attrs["x"], attrs["y"] = float(pos[0]), float(pos[1])
            except (TypeError, ValueError):
                pass  # non-numeric position: leave it as a string only
        for key, value in list(attrs.items()):
            if not isinstance(value, _graphml_ok):
                graph_copy.nodes[node][key] = str(value)

    # Edge attributes: tuples and sympy expressions → string
    for u, v, k, attrs in graph_copy.edges(keys=True, data=True):
        for key, value in list(attrs.items()):
            if isinstance(value, tuple):
                graph_copy.edges[u, v, k][key] = str(value)
            elif hasattr(value, "free_symbols"):  # sympy expression
                graph_copy.edges[u, v, k][key] = str(value)

    nx.write_graphml(graph_copy, path)


def _open_end_labels(graph: nx.MultiGraph, node_names) -> Tuple:
    """
    Return the unit label carried by each named open end, in a stable order.

    An open end is a degree-1 node, so it has exactly one incident edge and
    that edge's label is the unit flowing out of the network there.

    Parameters
    ----------
    graph : nx.MultiGraph
        The graph the nodes belong to (here always the parent).
    node_names : iterable of str
        Node names as strings.  Callers compare node identities across a
        GraphML round trip, where numeric names may be int on one side and str
        on the other, so lookup is done through a str-keyed index.

    Returns
    -------
    tuple
        One label per resolvable node, ordered by node name for determinism.
        Nodes that cannot be resolved are skipped rather than raising: they
        are not open ends of this graph.
    """
    by_name = {str(n): n for n in graph.nodes()}
    labels = []
    for name in sorted(node_names):
        node = by_name.get(name)
        if node is None:
            continue
        for _u, _v, data in graph.edges(node, data=True):
            labels.append(data.get("label"))
            break  # degree 1: exactly one incident edge
    return tuple(labels)


def _atomic_label_tokens(label_str: str) -> List[str]:
    """
    Extract the atomic variable names from an edge-label string.

    Edge labels can be compound expressions such as "x'-n''" or "-n + x".
    A compound label is NOT an independent variable: its numeric value is
    determined by the atomic symbols inside it.  This helper returns those
    atoms, keeping prime notation attached to the name.

    Examples
    --------
        "x"        ->  ["x"]
        "x'-n''"   ->  ["x'", "n''"]
        "-n + x"   ->  ["n", "x"]
        "2*y'"     ->  ["y'"]
    """
    # One identifier = letter/underscore, then letters/digits/underscores,
    # then optionally a run of primes ("'").  Numbers and operators between
    # identifiers are skipped automatically because they cannot start a match.
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*'*", label_str)


def _float_to_log(value: float) -> Tuple[float, float]:
    """A float as (sign, log|value|), natural log; 0 -> (0.0, -inf)."""
    if math.isnan(value):
        return math.nan, math.nan
    if value == 0.0:
        return 0.0, -math.inf
    return math.copysign(1.0, value), math.log(abs(value))


def _log_to_float(sign: float, log_abs: float) -> float:
    """Back from (sign, log|value|): sign * e^log_abs, ±inf past float64."""
    if sign == 0.0:
        return 0.0
    if math.isnan(sign) or math.isnan(log_abs):
        return math.nan
    try:
        return sign * math.exp(log_abs)
    except OverflowError:  # math.exp raises instead of returning inf
        return sign * math.inf


def _resolve_atomic_values(variables: dict, needed: List[str]) -> dict:
    """
    Fill in formula variables that only appear INSIDE compound edge labels.

    A graph edge can carry a label such as '-n + x_p'.  The user (or
    args_list_from_args) then supplies a value for that whole label, e.g.
    {'n': 10, '-n + x_p': 15}, but the formula itself needs the atomic
    symbol 'x_p'.  Each compound label gives one linear equation
    (label_expr = value); solving them recovers x_p = 25.

    Parameters
    ----------
    variables : dict[str, float]
        Label (atomic or compound, prime-sanitised) -> numeric value.
    needed : list[str]
        Atomic variable names the formula requires.

    Returns
    -------
    dict
        A copy of `variables` with every solvable missing name added.
        Names that cannot be determined are simply left out; the caller's
        "unassigned" check then reports them.
    """
    import sympy as sp

    missing = [name for name in needed if name not in variables]
    if not missing:
        return variables  # common case: nothing to do

    # Atomic values already known, used to simplify the equations
    known = {sp.Symbol(k): v for k, v in variables.items() if re.fullmatch(r"\w+", k)}
    unknowns = {sp.Symbol(name) for name in missing}

    # One equation per compound label that involves a missing symbol
    equations = []
    for label, value in variables.items():
        if re.fullmatch(r"\w+", label):
            continue  # atomic label: already in `known`
        expr = sp.sympify(label).subs(known)
        if expr.free_symbols & unknowns:
            equations.append(sp.Eq(expr, value))
    if not equations:
        return variables

    # linsolve handles over-determined but consistent systems (e.g. both
    # '-n + x_p' and '-n + x_p - 0.5' given); returns EmptySet if inconsistent
    targets = sorted(unknowns, key=str)
    solutions = sp.linsolve(equations, targets)
    if not solutions:
        raise ValueError(f"Inconsistent label values for {sorted(missing)}")
    (solution,) = solutions  # FiniteSet with a single tuple

    resolved = dict(variables)
    for sym, val in zip(targets, solution):
        if val.is_number:  # skip symbols the equations left undetermined
            resolved[str(sym)] = float(val)
    return resolved


def _extract_free_variables(formula_string: str) -> List[str]:
    """
    Return all *free* variable names found in a formula string.

    A variable is 'free' (i.e. a user-supplied unit) when it:
      - appears as an identifier in the formula string, AND
      - is NOT a built-in function name (theta, delta, W6j, …), AND
      - is NOT a lambda-bound sum variable (e.g. 'lambda F_1:' makes F_1 bound).

    Parameters
    ----------
    formula_string : str
        A formula string produced by terms_to_formula_string() or loaded
        from a .txt file.

    Returns
    -------
    list[str]
        Sorted list of free variable names (e.g. ["a", "j_1", "j_2"]).
    """
    # Old .txt files may contain prime notation (e.g. n'').  Convert it to
    # the Python-safe form (n_p_p) first, otherwise the identifier regex
    # below would wrongly extract "n''" as just "n".
    from src.spin_evaluator import _sanitize_primes

    formula_string = _sanitize_primes(formula_string)

    # These identifiers are internal function/keyword names, not unit variables
    BUILTINS = {
        "theta",
        "delta",
        "chirality",
        "deltatheta",
        "safe_div",
        "W6j",
        "Sum",
        "lambda",
        "round",
        "abs",
        "max",
        "min",
        "int",
        "float",
        "str",
        "bool",
    }

    # Lambda-bound variables are NOT free: "lambda F_1:" means F_1 is bound
    # re.findall returns all matches of the capturing group
    bound_vars: set = set(re.findall(r"\blambda\s+(\w+)\s*:", formula_string))

    # All identifiers that appear anywhere in the formula
    all_identifiers: set = set(
        re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", formula_string)
    )

    free_vars = all_identifiers - BUILTINS - bound_vars
    return sorted(free_vars)


# ===========================================================================
# Formula  –  symbolic norm expression
# ===========================================================================


class Formula:
    """
    The symbolic norm expression for a spin network.

    A Formula is always created by Graph.evaluate_symbolic() and should
    never be instantiated directly by the user.  It holds the canonical
    list of reduction terms (Wigner 6j symbols, theta symbols, delta
    symbols, sign factors, …) and can evaluate them numerically once all
    free unit variables have been assigned numeric values.

    Workflow
    --------
        formula = graph.evaluate_symbolic()    # expensive; graph caches it
        args = formula.get_args()              # free edge variables
        args[0].value = 1.5
        formula.set_args(args)
        result = formula.evaluate_numeric()    # fast once args are assigned

    Persistence
    -----------
        formula.save("result.txt", "txt")      # plain-text Python expression
        formula.save("result.pdf", "pdf")      # LaTeX-rendered PDF
        f2 = Formula.load("result.txt")        # reload from text (eval only)

    Note: a Formula loaded from .txt supports evaluate_numeric() but NOT
    save(..., 'pdf'), because the original coefficient terms are not stored
    in the text file.
    """

    # What the reduction-order search did (reduction_order.py): a dict with
    # "trials", "chosen", "fixed_cost", "cost", "failed". Set by
    # Graph.evaluate_symbolic(); None for any other Formula. A class
    # attribute, so Formulas built without __init__ (load(), pickles) have it.
    reduction_info: Optional[dict] = None

    # Equivalent canonical term lists of the same norm (other reduction
    # orders), _terms first; None when there is only _terms. See
    # _terms_value(). Class attribute for the same reason as reduction_info.
    _order_candidates: Optional[List[list]] = None

    def __init__(
        self,
        terms: list,
        free_arg_labels: List[str],
    ) -> None:
        """
        Internal constructor.  Use Graph.evaluate_symbolic() instead.

        Parameters
        ----------
        terms : list
            Canonical coefficient terms from norm_reducer.canonicalise_terms().
        free_arg_labels : list[str]
            Names of symbolic edge labels that need numeric assignment.
        """
        import sympy

        # The canonical coefficient terms (list of dicts).
        # None when this Formula was loaded from a .txt file.
        self._terms: Optional[list] = terms

        # Set only by _from_components() (calculate_probability()'s
        # numerator/denominator Formula, see that method for why a flat
        # _terms list can't represent num/den of two independent sums).
        self._components: Optional[dict] = None

        # Pre-compute the formula string (Python expression used for evaluation
        # and for saving to .txt).
        if terms is not None:
            from src.LaTeX_rendering import terms_to_formula_string

            self._formula_string: str = terms_to_formula_string(terms)
        else:
            self._formula_string = ""  # will be set by load()

        # Determine the free variable names from the formula string itself,
        # not from free_arg_labels (the graph's ORIGINAL edge labels).
        #
        # Bug this fixes: when an edge label is a composite sympy expression
        # (e.g. "a - n", which happens on reconnected/non-planar transition
        # graphs), Graph._update_args() records ONE opaque UnitArg named
        # "a - n" -- but the reduction pipeline works with the expression's
        # individual atoms, so the printed formula string contains bare
        # identifiers "a" and "n" separately. free_arg_labels then omits "a"
        # entirely (it only ever existed inside the composite string), so
        # evaluate_numeric() had no way to ask the user for it and eval()
        # later failed with NameError: name 'a' is not defined.
        #
        # _extract_free_variables() scans the actual formula string for
        # identifiers, exactly like Formula._from_string() already does for
        # loaded formulas, so get_args() always matches what evaluate_numeric()
        # will actually need to substitute.
        if self._formula_string:
            free_names = _extract_free_variables(self._formula_string)
        else:
            free_names = sorted(free_arg_labels)

        # One UnitArg per free variable, initially holding a sympy.Symbol
        self._args: List[UnitArg] = [
            UnitArg(label=name, value=sympy.Symbol(name)) for name in free_names
        ]

    # ------------------------------------------------------------------
    # Argument management
    # ------------------------------------------------------------------

    def get_args(self) -> List[UnitArg]:
        """
        Return the list of free spin variables in this formula.

        Returns copies of both the list AND each UnitArg it contains, so
        mutating a returned UnitArg (args[0].value = 1.5) does NOT affect the
        Formula until you call set_args().  A plain list(self._args) would
        copy only the list — UnitArg is a mutable dataclass, so the list
        entries would still be the *same* objects as the Formula's internal
        ones, and args[0].value = 1.5 would silently mutate the Formula too
        (the C++ equivalent of returning a vector of pointers instead of a
        vector of copies).

        Returns
        -------
        list[UnitArg]
        """
        return [copy.copy(a) for a in self._args]

    def set_args(self, args: List[UnitArg]) -> None:
        """
        Assign numeric spin values to free variables in the formula.

        Only UnitArgs with is_numeric == True are applied.  Symbolic ones
        are silently skipped (the variable stays free).

        Parameters
        ----------
        args : list[UnitArg]
            The list returned by get_args(), with some values updated.

        Raises
        ------
        ValueError
            If len(args) > len(self.get_args()).
        ValueError
            If args contains a label not present in this formula.
        """
        if len(args) > len(self._args):
            raise ValueError(
                f"Too many arguments: received {len(args)}, "
                f"formula has {len(self._args)} free variables."
            )

        for incoming in args:
            if not incoming.is_numeric:
                continue  # skip symbolic values

            # Find the matching arg and update its value.
            # The for/else construct in Python: the else block runs only
            # when the loop ends WITHOUT hitting a break statement — i.e.
            # when no match was found.  This replaces a C++ bool-flag pattern.
            for existing in self._args:
                if existing.label == incoming.label:
                    existing.value = incoming.value
                    break
            else:
                raise ValueError(
                    f"Unknown variable '{incoming.label}'. "
                    f"Known variables: {[a.label for a in self._args]}"
                )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_numeric(
        self,
        args: Optional[List[UnitArg]] = None,
        backend: str = "auto",
        max_two_j: int = 200,
    ) -> float:
        """
        Evaluate the formula numerically.

        Parameters
        ----------
        args : list[UnitArg], optional
            Additional or overriding spin assignments.  If omitted, uses
            the values stored by previous set_args() calls.
        backend : {'auto', 'serial', 'multiprocessing'}, optional
            Computation backend for the summation over F-variables.

            - 'auto'            resolves to 'serial' (default)
            - 'serial'          single-threaded
            - 'multiprocessing' splits the outermost summation across CPU
                                cores. Only worth it for very large sums
                                (break-even ~350,000 terms) and only from a
                                script guarded by  if __name__ == "__main__":

        max_two_j : int, optional
            Pre-allocates wigxjpf tables up to spin j = max_two_j / 2.
            Increase this if your network contains spins larger than 100.
            Default: 200  (supports j up to 100).

        Returns
        -------
        float
            The numerical value of the spin network norm.

        Raises
        ------
        ValueError
            If any free variable is still unassigned (symbolic).
        """
        from src.spin_evaluator import FormulaEvaluator, _sanitize_primes

        # Build the variable substitution dictionary.
        # dict[str, float]  maps variable name → numeric spin value.
        # Names are normalised with _sanitize_primes ("n''" -> "n_p_p") so
        # that graph-style primed labels and formula-style _p labels are
        # interchangeable everywhere below.
        variables: dict = {}

        # First apply values stored from previous set_args() calls
        for arg in self._args:
            if arg.is_numeric:
                variables[_sanitize_primes(arg.label)] = float(arg.value)

        # Then apply the overrides passed directly to this call
        if args:
            for arg in args:
                if arg.is_numeric:
                    variables[_sanitize_primes(arg.label)] = float(arg.value)

        # Recover atomic symbols that only appear inside compound labels
        variables = _resolve_atomic_values(
            variables, [_sanitize_primes(a.label) for a in self._args]
        )

        # Check that every free variable now has a numeric assignment
        unassigned = [
            a.label for a in self._args if _sanitize_primes(a.label) not in variables
        ]
        if unassigned:
            raise ValueError(
                f"The following spin variables are still unassigned: {unassigned}.\n"
                f"Assign them with formula.set_args([UnitArg('name', value), ...])\n"
                f"or pass them directly: formula.evaluate_numeric([UnitArg(...)])."
            )

        evaluator = FormulaEvaluator(max_two_j=max_two_j, backend=backend)
        try:
            # The terms-based path (see evaluate_terms_numeric in
            # spin_evaluator.py) evaluates the same canonical coefficients
            # without ever building/eval()-ing a formula string, and
            # factors out F-variable-independent factors instead of
            # recomputing them at every point of the summation -- a large
            # speedup for graphs with several F-variables. It needs
            # self._terms, which is None for a Formula loaded from .txt
            # (backend='multiprocessing' also isn't wired up for it yet;
            # see PARALLEL_ACCELERATION.md), so both fall back to the
            # string path, which remains fully correct either way.
            if self._components is not None and evaluator.backend == "serial":
                # calculate_probability() result: ratio of two independent
                # sums, see _from_components(). Must be checked before the
                # plain _terms branch below -- self._terms is always None
                # here.
                result = self._evaluate_components(
                    evaluator, variables if variables else None
                )
            elif self._terms is not None and evaluator.backend == "serial":
                result = self._terms_value(evaluator, variables if variables else None)
            else:
                result = evaluator.evaluate(
                    self._formula_string,
                    # Pass None (not an empty dict) when there are no substitutions;
                    # FormulaEvaluator treats None and {} differently
                    variables=variables if variables else None,
                )
        finally:
            evaluator.cleanup()  # always release the underlying wigxjpf C++ resources

        # THE modulus, applied exactly once, here at the boundary.
        #
        # Every factor inside the formula (theta, delta, the (-1)^... signs)
        # carries its own sign and must keep it, because those signs cancel
        # against each other during the summation. Only the final quantity --
        # the norm -- is positive by definition, so abs() belongs here and
        # nowhere earlier. FormulaEvaluator.evaluate() returns the signed
        # value precisely so that this stays the single point of truncation.
        return abs(result)

    def evaluate_batch(
        self,
        args_list: List[List[UnitArg]],
        backend: str = "auto",
        max_two_j: int = 200,
        log: bool = False,
    ) -> List[float]:
        """
        Evaluate the formula for multiple sets of spin values in one call.

        The evaluator is initialised once and reused for every entry in
        args_list, which is more efficient than calling evaluate_numeric()
        in a Python loop for large batches.

        Parameters
        ----------
        args_list : list[list[UnitArg]]
            Each inner list is one complete set of spin assignments, in
            the same format as the args parameter of evaluate_numeric().
        backend : {'auto', 'serial', 'multiprocessing'}, optional
            See evaluate_numeric() for details.
        max_two_j : int, optional
            See evaluate_numeric() for details.
        log : bool, optional
            Return log|value| (natural log; -inf for 0) instead of |value|.
            Computed in log space, so it is finite even for a norm beyond
            float64's 1.8e308 (e.g. ‖n2zw‖ at X = 30): for scans that
            combine norms into probabilities themselves (scan_cache).

        Returns
        -------
        list[float]
            One float per element of args_list, in the same order.

        Example
        -------
            from src.api import UnitArg

            formula = snet.evaluate_symbolic()
            # Evaluate for j_1 in {0.5, 1.0, 1.5, 2.0}
            args_list = [
                [UnitArg("j_1", 0.5)],
                [UnitArg("j_1", 1.0)],
                [UnitArg("j_1", 1.5)],
                [UnitArg("j_1", 2.0)],
            ]
            results = formula.evaluate_batch(args_list, backend="multiprocessing")
        """
        from src.spin_evaluator import FormulaEvaluator, _sanitize_primes

        # Initialise once and reuse across all entries — avoids repeated
        # wigxjpf table allocation, which is the expensive part
        # Resolve every entry's variable bindings up front, so the whole batch
        # can be dispatched to the worker pool in one go rather than one
        # round-trip per entry.
        variable_sets: List[Optional[dict]] = []
        for single_args in args_list:
            # Build variable dict for this entry (same logic as
            # evaluate_numeric, including prime-name normalisation)
            variables: dict = {}
            for arg in self._args:
                if arg.is_numeric:
                    variables[_sanitize_primes(arg.label)] = float(arg.value)
            if single_args:
                for arg in single_args:
                    if arg.is_numeric:
                        variables[_sanitize_primes(arg.label)] = float(arg.value)

            # Recover atomic symbols that only appear inside compound labels
            variables = _resolve_atomic_values(
                variables, [_sanitize_primes(a.label) for a in self._args]
            )

            unassigned = [
                a.label
                for a in self._args
                if _sanitize_primes(a.label) not in variables
            ]
            if unassigned:
                raise ValueError(f"Unassigned variables in batch entry: {unassigned}")

            variable_sets.append(variables if variables else None)

        # Initialise once and reuse across all entries — avoids repeated
        # wigxjpf table allocation, which is the expensive part
        evaluator = FormulaEvaluator(max_two_j=max_two_j, backend=backend)
        if log:
            try:
                if evaluator.backend == "serial":
                    pairs = [self._log_value(evaluator, v) for v in variable_sets]
                else:
                    pairs = [
                        _float_to_log(x)
                        for x in evaluator.evaluate_many(
                            self._formula_string, variable_sets
                        )
                    ]
            finally:
                evaluator.cleanup()
            # The log of the absolute value: the sign is dropped (abs() at
            # the boundary, as below).
            return [log_abs for _sign, log_abs in pairs]
        try:
            # See evaluate_numeric() above for why the terms-based path is
            # preferred when available.
            if self._components is not None and evaluator.backend == "serial":
                signed = self._evaluate_components_many(evaluator, variable_sets)
            elif self._terms is not None and evaluator.backend == "serial":
                signed = self._terms_values(evaluator, variable_sets)
            else:
                signed = evaluator.evaluate_many(self._formula_string, variable_sets)
        finally:
            evaluator.cleanup()

        # abs() at the boundary, once per returned norm — see evaluate_numeric.
        return [abs(value) for value in signed]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str, format: str = "txt") -> None:
        """
        Save the formula to a file.

        Parameters
        ----------
        path : str
            Destination file path (e.g. "result.txt" or "result.pdf").
        format : {'txt', 'pdf'}
            'txt' saves a plain-text Python expression compatible with
            scripts/evaluate_formula.py.
            'pdf' saves a LaTeX-rendered PDF using matplotlib (requires
            a working LaTeX installation for best results).

        Raises
        ------
        ValueError
            If format is 'pdf' and this Formula was loaded from a .txt file
            (the original coefficient terms are not available).
        ValueError
            If an unrecognised format string is given.
        """
        if format not in ("txt", "pdf"):
            raise ValueError(f"Unknown format {format!r}. Use 'txt' or 'pdf'.")
        if format == "pdf" and self._terms is None:
            raise ValueError(
                "Cannot save as PDF: this Formula was loaded from a .txt file "
                "and the original coefficient terms are not available.\n"
                "Regenerate it via graph.evaluate_symbolic() if you need a PDF."
            )

        if format == "txt":
            from src.LaTeX_rendering import save_formula_txt

            # self._formula_string is always already available (built in
            # __init__ from terms, or set directly by load()/_from_string()
            # for formulas with no coefficient terms -- e.g. a probability
            # Formula from calculate_probability(), or a reloaded .txt one).
            # Passing it through avoids both the None-terms crash and
            # needlessly recomputing it from terms a second time.
            save_formula_txt(self._terms, path, formula_string=self._formula_string)
        else:
            from src.LaTeX_rendering import save_latex_pdf

            save_latex_pdf(self._terms, path)

    @classmethod
    def load(cls, path: str) -> "Formula":
        """
        Load a Formula from a plain-text .txt file.

        The loaded Formula supports evaluate_numeric() and evaluate_batch()
        but NOT save(..., 'pdf'), because the original coefficient terms
        are not stored in the text file format.

        Parameters
        ----------
        path : str
            Path to a .txt file produced by Formula.save(..., 'txt').

        Returns
        -------
        Formula

        Raises
        ------
        ValueError
            If the file contains no formula expression.

        --- Python note ---
        @classmethod is like a static factory method in C++.  The first
        parameter is cls (the class itself) instead of self (an instance).
        You call it as  Formula.load("file.txt"),  not on an instance.
        """
        with open(path, "r") as f:
            # Skip comment lines starting with '#'
            lines = [line for line in f if not line.startswith("#")]
        formula_string = "".join(lines).strip()

        if not formula_string:
            raise ValueError(
                f"File {path!r} contains no formula (only comments or empty lines)."
            )

        return cls._from_string(formula_string)

    @classmethod
    def _from_string(cls, formula_string: str) -> "Formula":
        """
        Internal factory: build a Formula purely from an expression string.

        Used by load() (reading a .txt file) and by calculate_probability()
        (combining the G_in / G_out / G_delta formula strings algebraically
        into one probability expression).  There are no coefficient terms in
        this case, so save(..., 'pdf') is unavailable; free variables are
        auto-detected from the string itself.

        Parameters
        ----------
        formula_string : str
            A Python expression using theta/delta/deltatheta/safe_div/W6j/Sum,
            as produced by terms_to_formula_string() or assembled manually.
        """
        import sympy

        # Build the object without calling __init__ by using object.__new__.
        # object.__new__(cls) allocates memory for the object but skips __init__.
        # This is a standard Python pattern when you need a factory method that
        # initialises the object differently from the normal constructor.
        formula = object.__new__(cls)
        formula._terms = None  # no coefficient terms available
        formula._components = None
        formula._formula_string = formula_string

        # Detect free variables from the formula string
        free_var_names = _extract_free_variables(formula_string)
        formula._args = [
            UnitArg(label=name, value=sympy.Symbol(name)) for name in free_var_names
        ]

        return formula

    @classmethod
    def _from_components(
        cls,
        formula_string: str,
        numerator_formula: Optional["Formula"],
        numerator_extra: str,
        denominator_formula: Optional["Formula"],
        denominator_extra_formula: Optional["Formula"] = None,
    ) -> "Formula":
        """
        Internal factory for calculate_probability(). A probability is
        (out * extra) / (in * delta): a RATIO of two independently-summed
        Formulas, not one flat sum-of-terms -- so it cannot get a single
        _terms list. Flattening it into one string (the old behaviour) threw
        away out/in's own _terms and forced the exponential, unfactored
        nested-Sum string path for every evaluation: with 7 nested F-sums
        (spin~50) that path never finishes. Keeping references to the
        numerator/denominator sub-Formulas lets evaluate_numeric()/
        evaluate_batch() fast-path each one via evaluate_terms() (factored,
        memoized -- see spin_evaluator.evaluate_terms_numeric) and recombine
        with plain division, matching safe_div's "0 in, 0 out" rule.
        formula_string (the fully flattened expression) is kept as-is for
        save()/load() round-tripping and as the backend='multiprocessing'
        fallback, which isn't wired up for the terms path yet (see
        PARALLEL_ACCELERATION.md).
        """
        import sympy

        formula = object.__new__(cls)
        formula._terms = None
        formula._formula_string = formula_string
        formula._components = {
            "numerator_formula": numerator_formula,
            "numerator_extra": numerator_extra,
            "denominator_formula": denominator_formula,
            "denominator_extra_formula": denominator_extra_formula,
        }

        free_var_names = _extract_free_variables(formula_string)
        formula._args = [
            UnitArg(label=name, value=sympy.Symbol(name)) for name in free_var_names
        ]
        return formula

    def _terms_value(self, evaluator, variables: Optional[dict]) -> float:
        """
        SIGNED value from the coefficient terms (serial fast path).

        With several equivalent reduction orders (_order_candidates), the
        one whose contraction is cheapest at THESE spins is evaluated
        (spin_evaluator.cheapest_terms): the best order depends on the
        spins, and choosing costs only milliseconds.
        """
        from src.spin_evaluator import cheapest_terms

        terms = self._terms
        if self._order_candidates:
            terms = cheapest_terms(self._order_candidates, variables)
        return evaluator.evaluate_terms(terms, variables=variables)

    def _terms_values(
        self, evaluator, variable_sets: List[Optional[dict]]
    ) -> List[float]:
        """Batch form of _terms_value(): the order is chosen per point."""
        if not self._order_candidates:
            return evaluator.evaluate_terms_many(self._terms, variable_sets)
        return [self._terms_value(evaluator, v) for v in variable_sets]

    def _log_value(
        self, evaluator, variables: Optional[dict]
    ) -> Tuple[float, float]:
        """
        (sign, log|value|), natural log, of this formula at one point.

        From the terms when there are any (never overflows, see
        spin_evaluator.evaluate_terms_log); for a formula loaded from text,
        the log of the float value (only small factors such as the
        numerator_extra of a probability take that path).
        """
        if self._components is not None:
            return self._components_log(evaluator, variables)
        if self._terms is not None:
            from src.spin_evaluator import cheapest_terms

            terms = self._terms
            if self._order_candidates:
                terms = cheapest_terms(self._order_candidates, variables)
            return evaluator.evaluate_terms_log(terms, variables)
        value = evaluator.evaluate(self._formula_string, variables=variables)
        return _float_to_log(value)

    def _components_log(
        self, evaluator, variables: Optional[dict]
    ) -> Tuple[float, float]:
        """
        (sign, log|P|) for a Formula built by _from_components():
        P = (num * extra) / (den * den_extra) as a sum and difference of
        logs. The norms themselves may be far beyond float64 (‖n2zw‖ ~
        10^264 at X=30, with a prefactor 10^309), but P fits: only the
        final exp has to. A zero denominator gives P = 0 (physically
        forbidden state, same convention as safe_div).
        """
        comp = self._components
        sign, log_p = 1.0, 0.0
        for role in ("numerator_formula", "numerator_extra",
                     "denominator_formula", "denominator_extra_formula"):
            part = comp[role]
            if part is None or (isinstance(part, str) and part == "1"):
                continue
            if isinstance(part, str):  # numerator_extra is formula text
                s, lg = _float_to_log(evaluator.evaluate(part, variables=variables))
            else:
                s, lg = part._log_value(evaluator, variables)
            if role.startswith("denominator"):
                if s == 0.0:
                    return 0.0, -math.inf
                lg = -lg
            sign *= s
            log_p += lg
        return sign, log_p

    def _evaluate_components(self, evaluator, variables: Optional[dict]) -> float:
        """Fast path for a Formula built by _from_components(): evaluate
        each sub-Formula via its own _terms instead of the flattened
        formula_string, then recombine in log space (_components_log).
        Returns the SIGNED ratio (same convention as
        evaluate()/evaluate_terms(); abs() is applied by the caller)."""
        return _log_to_float(*self._components_log(evaluator, variables))

    def _evaluate_components_many(
        self, evaluator, variable_sets: List[Optional[dict]]
    ) -> List[float]:
        """Batch form of _evaluate_components(); see that method."""
        return [self._evaluate_components(evaluator, v) for v in variable_sets]

    def __repr__(self) -> str:
        source = "loaded from file" if self._terms is None else "from graph"
        free = [a.label for a in self._args if not a.is_numeric]
        assigned = [a.label for a in self._args if a.is_numeric]
        n_terms = "?" if self._terms is None else len(self._terms)
        return (
            f"Formula({source}, terms={n_terms}, " f"free={free}, assigned={assigned})"
        )


# ===========================================================================
# Graph  –  trivalent spin network graph
# ===========================================================================


class Graph:
    """
    A trivalent spin network graph with symbolic and numeric evaluation.

    Wraps a NetworkX MultiGraph and provides:
      - display() / modify()      – GUI windows for inspection and editing
      - get_args() / set_args()   – manage free (symbolic) spin variables
      - save()                    – persist to .graphml
      - evaluate_symbolic()       – full reduction pipeline, result is cached
      - evaluate_numeric()        – shortcut for evaluate_symbolic().evaluate_numeric()

    State management and caching
    ----------------------------
    evaluate_symbolic() is expensive (F-moves, triangle reductions, …).
    Its result is cached in self._formula.  A boolean flag self._dirty
    controls whether the cache is valid:

      - _dirty starts as True (nothing computed yet)
      - evaluate_symbolic() sets _dirty = False after computing
      - modify() and set_args() set _dirty = True, invalidating the cache

    This ensures that in a Jupyter notebook, re-running a cell that calls
    evaluate_symbolic() does not redo the expensive computation unless the
    graph actually changed.

    --- Python note for C++ readers ---
    The underscore prefix _ marks members as 'internal'.  Python does not
    enforce this at the language level, but it is the universal convention
    that says "do not use this from outside the class."
    """

    def __init__(self, nx_graph: nx.MultiGraph) -> None:
        """
        Wrap an existing NetworkX MultiGraph.

        Parameters
        ----------
        nx_graph : nx.MultiGraph
            The underlying graph.  Must be trivalent for evaluate_symbolic()
            to succeed (every internal node has exactly 3 edges).
        """
        self._nx_graph: nx.MultiGraph = nx_graph

        # Cached symbolic result – None until evaluate_symbolic() is first called
        self._formula: Optional[Formula] = None

        # True means the graph changed since the last evaluate_symbolic() call
        self._dirty: bool = True

        # The order_trials the cached formula was built with: a call with
        # another value recomputes it.
        self._formula_trials: Optional[int] = None

        # Populated by _update_args(); one entry per symbolic edge label
        self._args: List[UnitArg] = []
        self._update_args()

    # ------------------------------------------------------------------
    # Internal: argument bookkeeping
    # ------------------------------------------------------------------

    def _update_args(self) -> None:
        """
        Rescan all edge labels and rebuild self._args.

        Called automatically by __init__ and after any mutation
        (modify(), set_args()).  Symbolic labels produce UnitArg entries;
        numeric labels are silently skipped.  Duplicate labels across
        multiple edges produce only one UnitArg entry.
        """
        import sympy
        from src.utils import is_numeric_label

        seen: set = set()
        args: List[UnitArg] = []

        for u, v, key, data in self._nx_graph.edges(keys=True, data=True):
            label = data.get("label")
            if label is None:
                continue
            if is_numeric_label(label):
                continue  # numeric label → not a free variable

            label_str = str(label)
            if label_str in seen:
                continue  # same symbol appears on multiple edges → one entry

            seen.add(label_str)

            # Preserve the label as a sympy expression if it already is one;
            # otherwise create a new sympy.Symbol from its string name
            sym_value = (
                label if hasattr(label, "free_symbols") else sympy.Symbol(label_str)
            )
            args.append(UnitArg(label=label_str, value=sym_value))

        self._args = args

    def _triangular_ok(self, label_str: str, new_value: float) -> bool:
        """
        Return True if assigning new_value to every edge labelled label_str
        still satisfies the triangular inequality at all affected vertices.

        Vertices where one or more edges still carry a symbolic label are
        skipped (they will be re-checked when the last symbol is assigned).

        Parameters
        ----------
        label_str : str
            The edge label being assigned (e.g. "j_3").
        new_value : float
            The proposed numeric spin value.
        """
        from src.utils import vertex_satisfies_triangular_conditions

        for u, v, k, data in self._nx_graph.edges(keys=True, data=True):
            if str(data.get("label")) != label_str:
                continue

            # Both endpoints are affected by this edge's label
            for node in (u, v):
                labels_at_node = []
                all_numeric = True

                for nbr, edge_dict in self._nx_graph[node].items():
                    for ek, edata in edge_dict.items():
                        lbl = edata.get("label")
                        if str(lbl) == label_str:
                            labels_at_node.append(new_value)
                        elif isinstance(lbl, (int, float)):
                            labels_at_node.append(lbl)
                        else:
                            all_numeric = False

                # Only validate when every edge at this vertex is now numeric
                if all_numeric and len(labels_at_node) == 3:
                    if not vertex_satisfies_triangular_conditions(labels_at_node):
                        return False

        return True

    # ------------------------------------------------------------------
    # Argument management (public)
    # ------------------------------------------------------------------

    def get_args(self) -> List[UnitArg]:
        """
        Return the list of free (symbolic) spin variables in this graph.

        Returns copies of both the list AND each UnitArg it contains, so
        mutating a returned UnitArg (args[0].value = 1.5) does NOT affect the
        Graph until you call set_args().  UnitArg is a mutable dataclass, so
        a plain list(self._args) would copy the list but not its entries —
        those would still be the Graph's own objects, and mutating one would
        silently mutate the Graph too.

        Returns
        -------
        list[UnitArg]
            One UnitArg per unique symbolic edge label.  Empty if the graph
            has only numeric labels.
        """
        return [copy.copy(a) for a in self._args]

    def set_args(self, args: List[UnitArg]) -> None:
        """
        Assign numeric spin values to symbolic edge labels.

        For each UnitArg with is_numeric == True:
          1. Validates that the assignment satisfies the triangular inequality
             at all vertices where all three edges are now numeric.
          2. Updates every edge in the graph that carries that label.

        Symbolic UnitArgs (is_numeric == False) are silently skipped.
        After the call, _update_args() is called and the formula cache is
        invalidated.

        Parameters
        ----------
        args : list[UnitArg]
            The list returned by get_args(), with some values updated.

        Raises
        ------
        ValueError
            If len(args) > len(self.get_args()) ("too many arguments").
        ValueError
            If an assignment would violate the triangular inequality.
        """
        if len(args) > len(self._args):
            raise ValueError(
                f"Too many arguments: received {len(args)}, "
                f"graph has {len(self._args)} free variables."
            )

        for arg in args:
            if not arg.is_numeric:
                continue  # only apply concrete numeric assignments

            if not self._triangular_ok(arg.label, float(arg.value)):
                raise ValueError(
                    f"Assigning {arg.value} to edge label '{arg.label}' would "
                    f"violate the triangular inequality |j1-j2| ≤ j3 ≤ j1+j2 "
                    f"at one or more vertices."
                )

            # Apply to every edge that carries this label
            for u, v, k, data in self._nx_graph.edges(keys=True, data=True):
                if str(data.get("label")) == arg.label:
                    self._nx_graph.edges[u, v, k]["label"] = float(arg.value)

        # Rebuild _args; newly numeric labels disappear from the list
        self._update_args()
        self._dirty = True
        self._formula = None  # invalidate the cached formula

    def get_edge_range(
        self, label: str, args: Optional[List[UnitArg]] = None
    ) -> Optional[Tuple[float, float]]:
        """
        Return the (j_min, j_max) range a free edge label may take without
        violating the triangular inequality at the vertex/vertices its
        edge touches, based on the OTHER (already numeric) edges there.

        Use this before scanning a symbolic label with evaluate_batch(), so
        you only try physically allowed spin values instead of an arbitrary
        hardcoded range.

        Parameters
        ----------
        label : str
            A label from get_args(), e.g. args[0].label.

        Returns
        -------
        (float, float) or None
            None if no vertex touching this edge could constrain it (e.g.
            every neighbouring edge is also symbolic) — pick a default
            range yourself in that case.

        Examples
        --------
            args = snet.get_args()
            rng = snet.get_edge_range(args[0].label)   # e.g. (0.5, 3.5)
            if rng is not None:
                from src.utils import spin_values_in_range
                spin_values = spin_values_in_range(*rng)
        """
        from src.utils import edge_triangle_range

        return edge_triangle_range(self._nx_graph, label, args)

    def args_list_from_args(
        self, args: List[UnitArg]
    ) -> Tuple[str, Tuple[float, float], List[List[UnitArg]]]:
        """
        Build one args list per allowed value of the single free SYMBOL.

        An edge label can be a whole expression, e.g. 'm - n_p + y_p'.  Once
        n_p and y_p are numeric, that edge is still symbolic, but the thing
        to scan is the symbol 'm', not the label.  So we:
          1. collect the free sympy symbols of every still-symbolic arg;
          2. require exactly one (the scanned symbol);
          3. intersect the triangle range of every edge whose label depends
             on it, mapped back from "edge value" to "symbol value";
          4. substitute each symbol value into every symbolic arg.

        Returns
        -------
        (scanned_symbol_name, (s_min, s_max), args_list), or None if no
        edge could constrain the symbol (neighbours still symbolic).
        """
        import sympy as sp
        from src.utils import spin_values_in_range, symbol_range_from_label

        free_args = [arg for arg in args if not arg.is_numeric]
        print(f"Free args: {free_args}")
        if not free_args:
            raise ValueError("No free variables — all are already assigned.")

        # Union of the free symbols appearing in every still-symbolic label
        symbols = set()
        for arg in free_args:
            symbols |= sp.sympify(arg.value).free_symbols
        if len(symbols) != 1:
            raise ValueError(
                f"Exactly one free symbol is needed to scan, found "
                f"{sorted(str(s) for s in symbols)}"
            )
        symbol = symbols.pop()
        print(f"Scanning variable: '{symbol}'")

        # Intersect the symbol ranges implied by each dependent edge
        s_min, s_max = None, None
        for arg in free_args:
            edge_rng = self.get_edge_range(arg.label, args)
            if edge_rng is None:
                continue  # this edge's neighbours are still symbolic
            lo, hi = symbol_range_from_label(sp.sympify(arg.value), symbol, edge_rng)
            s_min = lo if s_min is None else max(s_min, lo)
            s_max = hi if s_max is None else min(s_max, hi)

        if s_min is None:
            print(
                "Couldn't derive a triangle-allowed range "
                "(neighbouring edges still symbolic)"
            )
            return None
        rng = (s_min, s_max)
        print(f"Triangle-allowed range for '{symbol}': [{s_min}, {s_max}], step 1")

        # One args list per symbol value; numeric args are copied unchanged
        args_list = [
            [
                UnitArg(
                    arg.label,
                    arg.value
                    if arg.is_numeric
                    else float(sp.sympify(arg.value).subs(symbol, v)),
                )
                for arg in args
            ]
            for v in spin_values_in_range(*rng)
        ]
        return str(symbol), rng, args_list

    # ------------------------------------------------------------------
    # GUI methods
    # ------------------------------------------------------------------

    def display(self) -> None:
        """
        Open a visual inspector for this graph.

        Launches the GraphInspector Tkinter GUI in a separate process (see
        _run_gui).  The call blocks until the user closes the inspector
        window.  Structure and labels are NOT modified, but nodes the user
        dragged keep their new "pos" (and the formula cache is invalidated,
        since vertex orientations are derived from positions).
        """
        import json

        # Save to a temp file so GraphInspector (which expects a path) can load it
        with tempfile.NamedTemporaryFile(suffix=".graphml", delete=False) as f:
            temp_path = f.name
        pos_path = temp_path + ".pos.json"  # written by the GUI on close
        try:
            _save_graphml(_gui_copy(self._nx_graph), temp_path)
            _run_gui("inspect", temp_path)
            if not os.path.exists(pos_path):
                return  # nothing was moved
            with open(pos_path) as f:
                # {"<node id as string>": [x, y], ...}
                new_pos = json.load(f)
        finally:
            os.unlink(temp_path)  # always clean up, even if an exception occurs
            if os.path.exists(pos_path):
                os.unlink(pos_path)

        # JSON keys are strings, but node ids may be int or str: map
        # str(id) -> real id once (O(V)), then look each key up in O(1).
        by_str = {str(n): n for n in self._nx_graph.nodes}
        for key, (x, y) in new_pos.items():
            node = by_str.get(key)
            if node is not None:  # ignore unknown ids rather than crash
                self._nx_graph.nodes[node]["pos"] = (x, y)

        # Positions changed: orientations (and so the formula) may differ
        self._dirty = True
        self._formula = None

    def modify(self) -> None:
        """
        Open an interactive editor for this graph.

        Launches the GraphModifier Tkinter GUI in a separate process (see
        _run_gui).  The call blocks until the user saves and closes the
        editor.  The graph is updated in-place with any changes the user
        made, and the formula cache is invalidated.
        """
        with tempfile.NamedTemporaryFile(suffix=".graphml", delete=False) as f:
            temp_path = f.name
        try:
            _save_graphml(_gui_copy(self._nx_graph), temp_path)
            _run_gui("modify", temp_path)
            # Reload the (potentially modified) graph from the temp file
            self._nx_graph = _load_graphml(temp_path)
        finally:
            os.unlink(temp_path)

        # The graph may have changed; reset all derived state
        self._update_args()
        self._dirty = True
        self._formula = None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Save this graph to a .graphml file.

        Parameters
        ----------
        path : str
            Destination path, e.g. "my_network.graphml".
        """
        _save_graphml(self._nx_graph, path)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_symbolic(self, order_trials: Optional[int] = None) -> Formula:
        """
        Run the full symbolic reduction pipeline and return a Formula.

        This is the most expensive operation in the library.  It performs:
          1. Triangular inequality validation
          2. Open-edge gluing (creating the theta/closed graph)
          3. F-moves and triangle reductions  (graph_reducer.py), in the
             cheapest of several reduction orders (reduction_order.py)
          4. Kronecker delta simplifications   (norm_reducer.py)
          5. 6j → Wigner 6j expansion
          6. Canonicalisation (24-fold tetrahedral 6j symmetry, sorting)

        The result is cached.  Calling this again on an unchanged graph
        returns the cached Formula instantly.  The cache is invalidated
        by modify() and set_args().

        Parameters
        ----------
        order_trials : int, optional
            Most reduction orders to try (default
            reduction_order.DEFAULT_TRIALS); 1 = the fixed order only.
            Every order gives the same value, but not the same formula: the
            cheapest makes evaluate_numeric() faster (up to ~100x on large
            networks). formula.reduction_info says what the search did.

        Returns
        -------
        Formula
            The symbolic norm expression.

        Raises
        ------
        ValueError
            If the graph violates the triangular inequality.
        """
        # Lazy imports keep module load time short
        from src.gluer import glue_open_edges
        from src.norm_reducer import canonicalise_terms
        from src.reduction_order import DEFAULT_TRIALS, search_reduction_order
        from src.utils import check_triangular_condition

        trials = DEFAULT_TRIALS if order_trials is None else order_trials
        # getattr: a Graph unpickled from before _formula_trials existed
        cached_trials = getattr(self, "_formula_trials", None)
        if not self._dirty and self._formula is not None and cached_trials == trials:
            return self._formula  # return the cached result

        # Step 1: validate the graph
        check_triangular_condition(self._nx_graph)

        # Step 2: glue open edges to form the closed theta graph
        glued = glue_open_edges(self._nx_graph)

        # Steps 3-5: reduce (F-moves, triangles, ...), apply the Kronecker
        # deltas and expand the 6j symbols -- once per reduction order tried.
        # The cheapest orders are kept: equivalent formulas, cheapest first.
        # Terms that reduce to zero are discarded.
        candidates, info = search_reduction_order(glued, trials=trials)

        # Step 6: canonicalise. NOTE: norm_reducer applies the 24-element
        # tetrahedral symmetry group of the 6j symbol (column permutations
        # and upper/lower swaps), NOT Regge's additional 72-element group.
        canon = [canonicalise_terms(terms) for terms in candidates]

        # Build the Formula from the cheapest order, passing the names of
        # the graph's free variables. The other orders go along: at each
        # spin point the evaluator uses the cheapest one at those spins.
        free_labels = [a.label for a in self._args]
        self._formula = Formula(canon[0], free_labels)
        self._formula.reduction_info = info
        if len(canon) > 1:
            self._formula._order_candidates = canon
        self._formula_trials = trials
        self._dirty = False

        return self._formula

    def evaluate_numeric(self, args: Optional[List[UnitArg]] = None) -> float:
        """
        Compute the numerical value of the spin network norm.

        Validates triangular conditions for every assigned value before
        evaluating.  Raises ValueError if any assignment would violate
        |j1-j2| ≤ j3 ≤ j1+j2 or the integer-sum rule j1+j2+j3 ∈ ℤ at a
        trivalent vertex where all three edge labels are now numeric.

        Parameters
        ----------
        args : list[UnitArg], optional
            Spin value assignments.  Required unless all edge labels are
            already numeric or have been assigned via set_args().

        Returns
        -------
        float

        Raises
        ------
        ValueError
            If the assigned values violate the triangular inequality or
            integer-sum rule at any vertex.
        """
        if args:
            self._validate_args_triangular(args)
        return self.evaluate_symbolic().evaluate_numeric(args)

    def _validate_args_triangular(self, args: List[UnitArg]) -> None:
        """
        Check that the given assignments satisfy triangular conditions at
        every trivalent vertex once all symbolic labels are resolved.

        Raises ValueError with a descriptive message on the first violation.
        """
        from src.utils import vertex_satisfies_triangular_conditions, is_numeric_label

        # Build a substitution dict: symbolic label string -> float value
        subst: dict = {}
        for arg in args:
            if arg.is_numeric:
                subst[arg.label] = float(arg.value)

        def resolve(label):
            """Return numeric value if label is resolved, else the raw label."""
            if isinstance(label, str) and label in subst:
                return subst[label]
            if isinstance(label, (int, float)):
                return label
            # Numeric string or sympy number stored on the edge
            if is_numeric_label(label):
                return float(label)
            return label  # still symbolic

        for node in self._nx_graph.nodes:
            edges = list(self._nx_graph.edges(node, keys=True, data=True))
            if len(edges) != 3:
                continue
            resolved = [resolve(data.get("label")) for _, _, _, data in edges]
            if not all(isinstance(v, (int, float)) for v in resolved):
                continue  # vertex still has symbolic labels; skip
            if not vertex_satisfies_triangular_conditions(resolved):
                raise ValueError(
                    f"Assigned values violate the triangular inequality at "
                    f"node {node}: edge labels {resolved}.\n"
                    f"Required: each label ≤ sum of the other two, and "
                    f"their sum must be an integer.\n"
                    f"The norm is exactly 0 for these values — adjust "
                    f"the assignment or check your graph topology."
                )

    def __repr__(self) -> str:
        n_nodes = self._nx_graph.number_of_nodes()
        n_edges = self._nx_graph.number_of_edges()
        n_free = len(self._args)
        cache_status = (
            "formula cached"
            if (self._formula is not None and not self._dirty)
            else "no cached formula"
        )
        return (
            f"Graph(nodes={n_nodes}, edges={n_edges}, "
            f"free_args={n_free}, {cache_status})"
        )


# ===========================================================================
# SpinNetwork  –  user-facing wrapper
# ===========================================================================


class SpinNetwork:
    """
    A spin network state: the main object users interact with.

    Each SpinNetwork is a node in the evolutionary genealogy tree.  It wraps
    a Graph (the mathematical graph state) and carries links to its parent
    Transition (how it was created) and its child Transitions (how it evolved).

    All mathematical methods delegate to the underlying Graph object.  See
    Graph for full documentation on evaluate_symbolic(), evaluate_numeric(),
    display(), modify(), get_args(), set_args(), and save().

    Genealogy API
    -------------
        n1 = load_network("drawn_graph.graphml")   # root node (no parent)
        n2 = n1.transition_to()                    # opens editor, returns child
        n3 = n2.transition_to()                    # second generation

        from src.api import calculate_probability
        # symbolic P(n1 → n2), like evaluate_symbolic()
        formula = calculate_probability(n1, n2)
        p = formula.evaluate_numeric()              # numeric value
        # scan many spin assignments efficiently
        probs = formula.evaluate_batch(args_list)

        from src.api import TreeVisualizer
        TreeVisualizer.display_tree(n1)            # visualise the genealogy

    Jupyter display
    ---------------
        Displaying a SpinNetwork in a Jupyter cell automatically renders
        the graph as an embedded image via _repr_html_().
    """

    def __init__(
        self,
        graph: Graph,
        parent_transition: Optional[Transition] = None,
    ) -> None:
        """
        Parameters
        ----------
        graph : Graph
            The underlying trivalent spin network graph.
        parent_transition : Transition or None
            The incoming Transition that produced this state, or None for the
            root of the genealogy tree.
        """
        import uuid

        self._graph: Graph = graph
        self._parent_transition: Optional[Transition] = parent_transition
        self._children: List[Transition] = []
        # Short unique ID used in display and __repr__
        self._id: str = uuid.uuid4().hex[:8]
        # Pending (uncommitted) open-end operations, set only by split().
        # A pending network is NOT in the genealogy tree: it remembers the
        # committed network it came from (_pending_base) and the ops applied
        # so far (_pending_ops).  The next contract()/apply() replays these
        # ops plus its own on _pending_base, as ONE transition.
        self._pending_base: Optional["SpinNetwork"] = None
        self._pending_ops: list = []

    # ------------------------------------------------------------------
    # Genealogy properties
    # ------------------------------------------------------------------

    @property
    def parent_transition(self) -> Optional[Transition]:
        """The Transition that produced this state, or None if this is the root."""
        return self._parent_transition

    @property
    def children(self) -> Tuple[Transition, ...]:
        """Outgoing Transitions to child states (immutable view)."""
        return tuple(self._children)

    @property
    def root(self) -> "SpinNetwork":
        """The root (oldest ancestor) of the tree this network belongs to."""
        from src.tree_io import _root_of

        return _root_of(self)

    def _add_child_transition(self, t: Transition) -> None:
        """Internal: register a new outgoing Transition."""
        self._children.append(t)

    # ------------------------------------------------------------------
    # Evolution
    # ------------------------------------------------------------------

    def transition_to(self) -> "SpinNetwork":
        """
        Launch the interactive editor and return the resulting child SpinNetwork.

        Opens the TransitionTool GUI (Tkinter) loaded with the current graph.
        The user can add edges, perform reconnections, and press S to compute.
        The tool writes its results to a JSON file which this method reads back
        to construct the Transition and child SpinNetwork.

        Returns
        -------
        SpinNetwork
            The new child state produced by the transition.

        Raises
        ------
        RuntimeError
            If the editor is closed without completing a computation (S key).
        """
        import json

        # Save the current graph to a temp directory so TransitionTool can load it.
        # TransitionTool always writes its output to <same_dir>/transition_to_graph.*
        tmp_dir = tempfile.mkdtemp()
        tmp_input = os.path.join(tmp_dir, "input.graphml")
        self._graph.save(tmp_input)

        _run_gui("transition", tmp_input)  # separate process; see _run_gui

        json_path = os.path.join(tmp_dir, "transition_to_graph_transition.json")
        graphml_path = os.path.join(tmp_dir, "transition_to_graph.graphml")

        if not os.path.exists(json_path):
            raise RuntimeError(
                "Transition not completed.  Press S (Save) inside the editor "
                "before closing the window."
            )

        with open(json_path) as fh:
            data = json.load(fh)

        child = self.transition_from_metadata(_load_graphml(graphml_path), data)

        # Clean up temp directory
        try:
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass

        return child

    def transition_from_metadata(
        self,
        child_nx: nx.MultiGraph,
        data: dict,
    ) -> "SpinNetwork":
        """
        Build a child SpinNetwork from a child graph plus transition metadata.

        This is the headless equivalent of transition_to(): it performs exactly
        the parsing and linking that transition_to() does once the GUI has
        closed, so a transition can be scripted, replayed from saved files, or
        tested without a display.

        Parameters
        ----------
        child_nx : nx.MultiGraph
            The child graph (e.g. from _load_graphml on a saved .graphml).
        data : dict
            Transition metadata in the schema written by
            scripts/transition_to.py, i.e.

                {"added_edges":   [{"nodes": [u, v], "label": j}, ...],
                 "reconnections": [{"old_edges": [{"label": s}, {"label": t}],
                                    "new_edge":  {"label": c}}, ...]}

        Returns
        -------
        SpinNetwork
            The child, already linked into the genealogy tree.

        Example
        -------
            import json
            from src.api import load_network, _load_graphml

            n1 = load_network("drawn_graph.graphml")
            with open("transition_to_graph_transition.json") as fh:
                meta = json.load(fh)
            n2 = n1.transition_from_metadata(
                _load_graphml("transition_to_graph.graphml"), meta
            )
        """
        child_graph = Graph(child_nx)

        # Compute produced_open_ends: new degree-1 nodes in child not in parent
        parent_nx = self._graph._nx_graph
        child_nx_g = child_graph._nx_graph
        parent_open = frozenset(str(n) for n, d in parent_nx.degree() if d == 1)
        child_open = frozenset(str(n) for n, d in child_nx_g.degree() if d == 1)
        produced_open_ends = child_open - parent_open

        # Reconstruct G_Δ, the subgraph whose norm divides the probability.
        #
        # This is NOT just the edges the user drew.  An added edge attaches to a
        # node of the parent that was not yet saturated (degree < 3), and the
        # parent's own edge at that attachment point belongs to the subgraph
        # too -- otherwise the attachment node is left non-trivalent and its
        # norm is wrong.  In the recorded example, omitting step 2 gave
        # ‖G_Δ‖ = Δ(0.5) = 2 instead of Θ(0.5, 0.5, 1.0) = 6, making the
        # probability a factor of 3 too large.
        #
        # Node names are normalised with str(): scripts/transition_to.py stores
        # numeric names as int, while _load_graphml keeps them as str.
        added_nx: nx.MultiGraph = nx.MultiGraph()

        # 1) The edges the user explicitly added.
        for edge_info in data.get("added_edges", []):
            nodes = edge_info["nodes"]
            added_nx.add_edge(
                str(nodes[0]), str(nodes[1]), label=edge_info.get("label", 1.0)
            )

        # 2) The parent's open edges at each attachment node.  The same nodes
        #    supply the Δ(j) factors below, so the two stay consistent by
        #    construction.
        parent_by_name = {str(n): n for n in parent_nx.nodes()}
        attachment_nodes = [
            (name, parent_by_name[name])
            for name in sorted(added_nx.nodes())
            if name in parent_by_name and parent_nx.degree(parent_by_name[name]) < 3
        ]

        consumed_labels = []
        for name, node in attachment_nodes:
            for u, v, edge_data in parent_nx.edges(node, data=True):
                other = v if u == node else u
                label = edge_data.get("label", 1.0)
                consumed_labels.append(label)
                if not added_nx.has_edge(name, str(other)):
                    added_nx.add_edge(name, str(other), label=label)

        added_graph = Graph(added_nx)

        # Parse reconnection triplets (c, s, t).  Each becomes a
        # deltatheta(c, s, t) = Δ(c)/Θ(c, s, t) factor in the probability.
        theta_triplets = []
        for r in data.get("reconnections", []):
            new_edge = r.get("new_edge", {})
            old_edges = r.get("old_edges", [])
            if len(old_edges) == 2 and "label" in new_edge:
                theta_triplets.append(
                    (new_edge["label"], old_edges[0]["label"], old_edges[1]["label"])
                )
            else:
                # Never drop a reconnection silently: its Δ/Θ factor is part of
                # the probability, so a malformed record must be visible.
                raise ValueError(
                    "Malformed reconnection record in transition metadata: "
                    f"{r!r}. Expected exactly two 'old_edges' each with a "
                    "'label', and a 'new_edge' with a 'label'. Dropping it "
                    "would silently omit its Delta/Theta factor from the "
                    "transition probability."
                )

        # Δ(j) factors: the parent open ends consumed at the attachment points
        # of the added edges -- i.e. consumed OUTSIDE any reconnection.  Open
        # ends that took part in a reconnection are already represented by that
        # reconnection's Δ(c)/Θ(c,s,t) triplet and must not be counted twice;
        # they are excluded automatically here because a reconnection records no
        # 'added_edges', so its nodes are never attachment nodes.
        #
        # These are exactly the labels collected in step 2 above, which is why
        # the Δ(j) numerator and the ‖G_Δ‖ denominator always agree.
        old_open_end_labels = tuple(consumed_labels)

        t = Transition(
            parent=self,
            added_graph=added_graph,
            produced_open_ends=produced_open_ends,
            theta_triplets=tuple(theta_triplets),
            old_open_end_labels=old_open_end_labels,
        )

        child = SpinNetwork(child_graph, parent_transition=t)
        t._link_child(child)
        self._add_child_transition(t)
        return child

    # ------------------------------------------------------------------
    # Scripted transitions on open ends (src/open_end_ops.py)
    # ------------------------------------------------------------------

    def open_ends(self) -> list:
        """
        Return the open ends of this network as a list of OpenEnd
        (node, label, vertex), sorted by node name.

        Example
        -------
            n1.open_ends()
            # [OpenEnd('L0': x @ 'v0'), OpenEnd('L1': y @ 'v1')]
        """
        from src.open_end_ops import open_ends

        return open_ends(self._graph._nx_graph)

    def apply(self, ops: list) -> "SpinNetwork":
        """
        Apply a list of Split / Contract operations as ONE transition.

        All operations act on one copy of the graph, one after the other,
        so later ones can use open ends made by earlier ones.  Returns a
        single child, linked into the genealogy tree, ready for
        calculate_probability(self, child).

        Example
        -------
            from src.api import Split, Contract
            # {..., x, y} -> {..., x+m, y-m}
            n2 = n1.apply([Split("L1", "m"), Contract("L0", "L1_m", "x+m")])
        """
        from src.open_end_ops import apply_ops

        # If self is pending (made by split()), commit from its base network
        # with the pending ops first, so the whole chain is one transition.
        # `+` builds a NEW list, so the pending network's own list is untouched
        # (calling pending.contract(...) twice gives two independent children).
        if self._pending_base is not None:
            base, all_ops = self._pending_base, self._pending_ops + list(ops)
        else:
            base, all_ops = self, list(ops)

        child_nx, meta = apply_ops(base._graph._nx_graph, all_ops)
        return base.transition_from_metadata(child_nx, meta)

    def split(self, end, m, names=None) -> "SpinNetwork":
        """
        {..., y} -> {..., y-m, m}: open end `end` becomes a vertex (y, y-m, m).

        New open ends are named f"{end}_r" (label y-m) and f"{end}_m"
        (label m) unless `names` = (name_r, name_m) is given.

        split() does NOT create a child in the genealogy tree.  It returns a
        *pending* network (inspect it with open_ends(), display it, ...).
        The next contract() or apply() on it creates ONE child of the
        original network containing every operation.  Call commit() to turn
        a split alone into a transition.
        """
        from src.open_end_ops import Split, apply_ops

        base = self._pending_base if self._pending_base is not None else self
        ops = self._pending_ops + [Split(end, m, names)]
        child_nx, _ = apply_ops(base._graph._nx_graph, ops)

        pending = SpinNetwork(Graph(child_nx))
        pending._pending_base = base
        pending._pending_ops = ops
        return pending

    def commit(self) -> "SpinNetwork":
        """
        Turn a pending network (from split()) into a real child of its base
        network, linked into the genealogy tree.  Returns self unchanged if
        it is not pending.
        """
        if self._pending_base is None:
            return self
        return self.apply([])  # apply() replays self._pending_ops on the base

    def contract(self, a, b, z=None, name=None) -> "SpinNetwork":
        """
        {..., x, y} -> {..., z}: join open ends `a` and `b` into one.

        z defaults to a fresh symbol (z_1, z_2, ...), so the probability
        Formula keeps it as a free argument.  z can also be a function of
        the two old labels, e.g. z=lambda x, y: y + 0.5.  The new open end is named
        f"{a}+{b}" unless `name` is given.
        Shortcut for self.apply([Contract(a, b, z, name)]).
        """
        from src.open_end_ops import Contract

        return self.apply([Contract(a, b, z, name)])

    # ------------------------------------------------------------------
    # Lineage traversal
    # ------------------------------------------------------------------

    def lineage_to(self, other: "SpinNetwork") -> List[Transition]:
        """
        Return the ordered list of Transitions on the path from self to other.

        Walks up the parent chain from other until self is reached.

        Parameters
        ----------
        other : SpinNetwork
            Must be a descendant of self in the genealogy tree.

        Returns
        -------
        list of Transition
            The Transitions [T1, T2, …] such that
            self --T1--> … --Tn--> other.

        Raises
        ------
        LineageError
            If other is not a descendant of self.
        """
        path: List[Transition] = []
        current: SpinNetwork = other
        while current is not self:
            pt = current._parent_transition
            if pt is None:
                raise LineageError(
                    f"No lineage path found: {other!r} is not a descendant of {self!r}."
                )
            path.append(pt)
            current = pt.parent
        return list(reversed(path))

    def _genealogy_depth(self) -> int:
        """Return the number of transitions from the root to this node."""
        depth = 0
        current: SpinNetwork = self
        while current._parent_transition is not None:
            depth += 1
            current = current._parent_transition.parent
        return depth

    def find(self, net_id: str) -> "SpinNetwork":
        """
        Return the network with this id, searched in the WHOLE genealogy tree
        this network belongs to (ancestors, siblings and descendants).

        A unique prefix is enough: n0.find("a1b2") finds id "a1b2c3d4".
        Ids are the 8-character strings shown by repr() and ascii_tree().

        Example
        -------
            n0.find("e5f6a7b8").display()   # inspector window
            n0.find("e5f6")                 # Jupyter: inline picture

        Raises
        ------
        KeyError   if no network has an id starting with net_id.
        ValueError if several networks share that prefix (ambiguous).
        """
        from src.tree_io import _bfs_order, _root_of

        # Every network of the tree, root first: O(depth) + O(V).
        networks = _bfs_order(_root_of(self))

        # Keep the networks whose id starts with net_id (prefix match).
        matches = [n for n in networks if n._id.startswith(net_id)]
        if not matches:
            raise KeyError(f"No network found with id starting with '{net_id}'.")
        if len(matches) > 1:
            matching_ids = [n._id for n in matches]
            raise ValueError(
                f"Ambiguous id prefix '{net_id}': matches {matching_ids}."
            )
        return matches[0]

    def remove(self, net_id: str) -> "SpinNetwork":
        """
        Remove a network AND all its descendants from the genealogy tree.

        The network is found with find() (a unique id prefix is enough), then
        detached from its parent.  It is returned as the root of a separate,
        standalone tree, so nothing is lost if you change your mind.
        Call save_tree() afterwards to make the removal permanent on disk.

        Example
        -------
            gone = root.remove("7c0e")                # drop one branch
            # nets (from load_tree) still holds the removed networks, and
            # save_tree() refuses names outside the tree: keep only the
            # names whose network still has `root` as its root.
            nets = {k: n for k, n in nets.items() if n.root is root}
            root.save_tree("runs/delta_classical.tree", names=nets)

        Raises
        ------
        LineageError if net_id is the root (a tree must keep its root).
        """
        target = self.find(net_id)
        transition = target._parent_transition
        if transition is None:
            raise LineageError(
                f"{target!r} is the root of the tree and cannot be removed."
            )

        # Cut the edge parent --transition--> target in both directions.
        # Parent side: this is the list every tree walk (BFS) follows.
        # list.remove() compares with ==; Transition has no __eq__, so it
        # matches by identity, i.e. this exact object.  O(number of siblings).
        transition.parent._children.remove(transition)
        # Child side: target becomes the root of its own, standalone tree.
        target._parent_transition = None

        return target

    # ------------------------------------------------------------------
    # Delegation methods (Phase 1 API – unchanged)
    # ------------------------------------------------------------------
    # Python note: these one-liner methods are the "delegation" pattern.
    # In C++ you would do the same by holding a member object and calling
    # its methods.  The explicit delegation here (rather than inheritance)
    # is intentional: SpinNetwork IS NOT a Graph, it HAS a Graph.

    def display(self) -> None:
        """Open the read-only inspector window.  See Graph.display()."""
        self._graph.display()

    def modify(self) -> None:
        """Open the interactive editor window.  See Graph.modify()."""
        self._graph.modify()

    def get_args(self) -> List[UnitArg]:
        """Return free spin variables.  See Graph.get_args()."""
        return self._graph.get_args()

    def set_args(self, args: List[UnitArg]) -> None:
        """Assign numeric spin values.  See Graph.set_args()."""
        self._graph.set_args(args)

    def get_edge_range(
        self, label: str, args: Optional[List[UnitArg]] = None
    ) -> Optional[Tuple[float, float]]:
        """Triangle-inequality range for a free label.  See Graph.get_edge_range()."""
        return self._graph.get_edge_range(label, args)

    def args_list_from_args(
        self, args: List[UnitArg]
    ) -> Tuple[str, Tuple[float, float], List[List[UnitArg]]]:
        """List of all allowed args for a single symbolic label."""
        return self._graph.args_list_from_args(args)

    def save(self, path: str) -> None:
        """Save to a .graphml file.  See Graph.save()."""
        self._graph.save(path)

    def save_tree(self, path: str, names: Optional[dict] = None) -> None:
        """
        Save the whole genealogy tree this network belongs to (every
        ancestor and descendant, with the Transitions between them).
        Reload it with load_tree().  See src/tree_io.py for the format.

        Parameters
        ----------
        path : str
            Destination folder, e.g. "runs/delta_classical.tree".
            An existing folder with that name is replaced.
        names : dict[str, SpinNetwork], optional
            Human names, e.g. {"n0": n0, "n1xy": n1xy}.
        """
        from src.tree_io import save_tree

        save_tree(self, path, names=names)

    def evaluate_symbolic(self, order_trials: Optional[int] = None) -> Formula:
        """Run the symbolic reduction pipeline.  See Graph.evaluate_symbolic()."""
        return self._graph.evaluate_symbolic(order_trials=order_trials)

    def evaluate_numeric(self, args: Optional[List[UnitArg]] = None) -> float:
        """Evaluate numerically.  See Graph.evaluate_numeric()."""
        return self._graph.evaluate_numeric(args)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def _repr_html_(self) -> str:
        """
        Jupyter rich display: render the graph as an embedded PNG image.

        Shown automatically when a SpinNetwork is the last expression in a
        Jupyter cell.  Uses matplotlib + networkx for rendering.
        """
        import base64
        import io

        import matplotlib.pyplot as plt

        g = self._graph._nx_graph

        # Build node positions from stored attributes; fall back to spring layout
        pos = {}
        for n, attrs in g.nodes(data=True):
            raw = attrs.get("pos")
            if isinstance(raw, (list, tuple)) and len(raw) == 2:
                pos[n] = (float(raw[0]), float(raw[1]))
            elif "x" in attrs and "y" in attrs:
                pos[n] = (float(attrs["x"]), float(attrs["y"]))
        if len(pos) < g.number_of_nodes():
            pos = nx.spring_layout(g, seed=42)

        fig, ax = plt.subplots(figsize=(4, 3))
        nx.draw(
            g,
            pos=pos,
            ax=ax,
            with_labels=True,
            node_size=250,
            node_color="#aec6cf",
            font_size=7,
        )
        edge_labels = {
            (u, v): str(d.get("label", "")) for u, v, d in g.edges(data=True)
        }
        nx.draw_networkx_edge_labels(
            g, pos=pos, edge_labels=edge_labels, ax=ax, font_size=6
        )

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=80)
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode()

        depth = self._genealogy_depth()
        parent_id = (
            self._parent_transition.parent._id
            if self._parent_transition is not None
            else "root"
        )

        return (
            f'<div style="font-family:monospace;border:1px solid #ddd;'
            f'padding:6px;display:inline-block;margin:4px">'
            f"<b>SpinNetwork</b> <code>{self._id}</code><br>"
            f"Parent: <code>{parent_id}</code> | "
            f"Depth: {depth} | "
            f"Children: {len(self._children)}<br>"
            f'<img src="data:image/png;base64,{b64}"/>'
            f"</div>"
        )

    def __repr__(self) -> str:
        n_nodes = self._graph._nx_graph.number_of_nodes()
        n_edges = self._graph._nx_graph.number_of_edges()
        depth = self._genealogy_depth()
        return (
            f"SpinNetwork(id={self._id}, nodes={n_nodes}, "
            f"edges={n_edges}, depth={depth})"
        )


# ===========================================================================
# Factory functions  –  create or load a SpinNetwork
# ===========================================================================


def new_network() -> SpinNetwork:
    """
    Draw a new spin network interactively and return it as a SpinNetwork.

    Opens the graph-drawing GUI (Tkinter).  Keyboard shortcuts:
      N – add node    E – add edge    M – move node
      D – delete node X – delete edge Z – undo
    Click "Save & Exit" or press S when finished.

    The GUI runs in a separate process (see _run_gui) and blocks until the
    window is closed.  On Save it writes the graph to a temp .graphml file,
    which is read back and wrapped in a SpinNetwork.

    Returns
    -------
    SpinNetwork

    Raises
    ------
    RuntimeError
        If the window was closed without saving (via the OS close button).

    Example
    -------
        from src.api import new_network

        snet = new_network()     # blocks until you close the GUI
        print(snet)
    """
    # The editor runs in a child process (see _run_gui), so it cannot hand
    # back a Python object: it writes the drawn graph to a temp file on Save.
    with tempfile.NamedTemporaryFile(suffix=".graphml", delete=False) as f:
        temp_path = f.name
    os.unlink(temp_path)  # the file must exist only if the user saved
    try:
        _run_gui("new", temp_path)
        drawn = _load_graphml(temp_path) if os.path.exists(temp_path) else None
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    if drawn is None:
        raise RuntimeError(
            "No graph was saved.  Please click 'Save & Exit' (or press S) "
            "to return the graph.  Closing the window with the X button "
            "does not save."
        )

    return SpinNetwork(Graph(drawn))


def load_network(path: str) -> SpinNetwork:
    """
    Load a spin network from a .graphml file.

    Parameters
    ----------
    path : str
        Path to a .graphml file (e.g. "drawn_graph.graphml").

    Returns
    -------
    SpinNetwork

    Example
    -------
        from src.api import load_network

        snet = load_network("drawn_graph.graphml")
        formula = snet.evaluate_symbolic()
        print(formula.evaluate_numeric())
    """
    nx_graph = _load_graphml(path)
    return SpinNetwork(Graph(nx_graph))


# ===========================================================================
# Phase 2 re-exports  –  convenience imports from sub-modules
# ===========================================================================

from src.probability import calculate_probability  # noqa: E402
from src.visualizer import TreeVisualizer  # noqa: E402
from src.tree_io import load_tree  # noqa: E402
from src.open_end_ops import Contract, OpenEnd, Split  # noqa: E402

# LineageError and Transition are already imported at the top of this file
# (from src.evolution) and are therefore part of the public API automatically.

__all__ = [
    # Phase 1
    "UnitArg",
    "Formula",
    "Graph",
    "SpinNetwork",
    "new_network",
    "load_network",
    # Phase 2
    "Transition",
    "LineageError",
    "calculate_probability",
    "TreeVisualizer",
    "load_tree",
    # Scripted open-end transitions
    "OpenEnd",
    "Split",
    "Contract",
]
