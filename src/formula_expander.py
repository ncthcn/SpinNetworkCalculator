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
formula_expander.py -- expand a HAND-WRITTEN formula into explicit form.

The graph pipeline (api.Graph.evaluate_symbolic) produces formulas made of
6j symbols, thetas, deltas, signs and sums. This module lets you TYPE such a
formula directly and runs the same expansion/simplification passes on it:

    parse (sympy)  ->  flatten into terms  ->  coefficient dicts
        -> norm_reducer.expand_6j_symbolic      (6j -> Wigner 6j + thetas)
        -> norm_reducer.canonicalise_terms      (merge powers, 24-fold W6j
                                                 symmetry, merge signs)
        -> explicit rendering                   (|Θ| and Δ -> factorials,
                                                 (2j+1), signs)

The result is a sympy expression whose ONLY non-explicit pieces are Wigner
6j symbols; everything else is sums, factorials, powers and (-1)^(...).

Input syntax (a Python expression, same names as the saved .txt formulas):

    theta(a, b, c[, p])        SIGNED theta network θ = (-1)^(a+b+c) |Θ|, ^p
                               (with signed_theta=False -- as in the saved
                               .txt files -- theta means |Θ| instead)
    abstheta(a, b, c[, p])     |Θ(a,b,c)|^p, always the magnitude
    delta(j[, p])              Δ_j^p, Δ_j = (-1)^(2j) (2j+1)
    Kronecker(x, y)            δ_{x,y}: collapses a sum when x or y is a
                               summation variable, else stays explicit
    sixj(a, b, f, c, d, e[,p]) the codebase 6j {a b f; c d e} (Kauffman-Lins
                               normalisation, see expand_6j_symbolic)
    W6j(j1, ..., j6[, p])      Wigner 6j {j1 j2 j3; j4 j5 j6}
    sign(x)  or  (-1)**x       (-1)^x
    chirality(a, b, c)         vertex-flip sign (orientation.vertex_phase)
    deltatheta(c, s, t[, p])   Δ_c^p / θ(c,s,t)^p   (probability.py factor)
    Sum('F', lo, hi, lambda F: body)   sum over F = lo, lo+1, ..., hi
    Sum('F', lambda F: body)           same, range inferred from triangles
    safe_div(n, d), max, min, abs, round, sqrt, Rational, numbers ...

Every undefined name (a, j1, x_p, ...) automatically becomes a spin symbol.

ASSUMPTION used for sign simplification: every symbol takes half-integer
values (0, 1/2, 1, ...), so e.g. (-1)^(4a) = 1. Pass spin_reduce=False to
expand() if some symbol is not a spin.
"""

import ast
import itertools
import math

import sympy
from sympy import Function, Integer, Rational, S, Symbol, factorial

from .graph_reducer import (
    build_6j_coeff,
    build_delta_coeff,
    build_theta_coeff,
)
from .norm_reducer import canonicalise_terms, expand_6j_symbolic


# =======================================================================
# 1.  Symbolic placeholders
# =======================================================================
#
# These are sympy "undefined functions": they stay unevaluated and only
# carry their arguments. They exist so the user's input can be held as an
# ordinary sympy expression before we translate it into the pipeline's
# coefficient dicts. Each class customises its LaTeX / str printing.
#
# --- Python note ---
# `class X(Function)` with no `eval` method = a sympy function symbol that
# never simplifies itself, like an opaque C++ struct holding 3 or 6 fields.


def _wrap_power(body, printer, exp):
    """LaTeX helper: append ^{exp} to `body` when sympy prints a power."""
    if exp is None:
        return body
    return rf"\left({body}\right)^{{{exp}}}"


class ThetaSym(Function):
    """|Θ(a,b,c)|: the MAGNITUDE of the theta network (always >= 0)."""

    nargs = 3

    def _latex(self, printer, exp=None):
        a, b, c = (printer._print(x) for x in self.args)
        return _wrap_power(rf"\left|\Theta({a}, {b}, {c})\right|", printer, exp)

    def _sympystr(self, printer):
        return "theta(%s)" % ", ".join(printer._print(x) for x in self.args)


class DeltaSym(Function):
    """Δ_j = (-1)^(2j) (2j+1): the value of a loop of spin j."""

    nargs = 1

    def _latex(self, printer, exp=None):
        body = rf"\Delta_{{{printer._print(self.args[0])}}}"
        return body if exp is None else rf"{body}^{{{exp}}}"

    def _sympystr(self, printer):
        return "delta(%s)" % printer._print(self.args[0])


class SixJSym(Function):
    """The codebase's (Kauffman-Lins normalised) 6j symbol {a b f; c d e}.

    Argument order is exactly that of graph_reducer.build_6j_coeff:
    (a, b, f, c, d, e) = top row a b f, bottom row c d e.
    """

    nargs = 6

    def _latex(self, printer, exp=None):
        p = [printer._print(x) for x in self.args]
        body = (
            r"\begin{Bmatrix} %s & %s & %s \\ %s & %s & %s \end{Bmatrix}" % tuple(p)
        )
        return _wrap_power(body, printer, exp)

    def _sympystr(self, printer):
        return "sixj(%s)" % ", ".join(printer._print(x) for x in self.args)


class W6jSym(Function):
    """Wigner 6j symbol {j1 j2 j3; j4 j5 j6} (evaluated by wigxjpf)."""

    nargs = 6

    def _latex(self, printer, exp=None):
        p = [printer._print(x) for x in self.args]
        body = (
            r"\begin{Bmatrix} %s & %s & %s \\ %s & %s & %s \end{Bmatrix}"
            % tuple(p)
        )
        return _wrap_power(body, printer, exp)

    def _sympystr(self, printer):
        return "W6j(%s)" % ", ".join(printer._print(x) for x in self.args)


# The placeholder classes that become pipeline coefficients.
_SPECIAL = (ThetaSym, DeltaSym, SixJSym, W6jSym)


# =======================================================================
# 2.  Parsing: user string -> sympy expression
# =======================================================================


def _triads_containing(expr, var):
    """
    Collect every triad (x, y, var) in `expr` where `var` is one whole
    argument and x, y do not contain `var`. Used to infer a summation range
    from the triangle inequality |x-y| <= var <= x+y.
    """
    triads = []

    def add(t):
        for i in range(3):
            others = [t[k] for k in range(3) if k != i]
            if t[i] == var and not any(o.has(var) for o in others):
                triads.append(tuple(others))

    for f in expr.atoms(ThetaSym):
        add(f.args)
    for f in expr.atoms(W6jSym):
        j1, j2, j3, j4, j5, j6 = f.args
        # The four triads of a Wigner 6j {j1 j2 j3; j4 j5 j6}.
        for t in [(j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3)]:
            add(t)
    for f in expr.atoms(SixJSym):
        a, b, f_, c, d, e = f.args
        # The four thetas of expand_6j_symbolic's definition.
        for t in [(a, b, e), (c, d, e), (b, c, f_), (a, d, f_)]:
            add(t)
    return triads


def _common_factors(body):
    """
    The factors shared by EVERY term of `body` (body = Σ terms, each a
    product). Only these can restrict a summation range: a factor present
    in one term only says nothing about the other terms.
    """
    terms = sympy.Add.make_args(sympy.expand(body, deep=False))
    common = None
    for t in terms:
        fs = set(sympy.Mul.make_args(t))
        common = fs if common is None else common & fs
    return common or set()


def _infer_range(body, v, var):
    """
    Range (lo, hi) of a sum written Sum('F', lambda F: body), from the
    factors common to every term of body:

      * each triad (x, y, F) of a theta / 6j / W6j:  |x-y| <= F <= x+y
      * each Kronecker δ_{F,w} (w free of F):         w <= F <= w

    The bounds are intersected (Max of lows, Min of highs). With a δ the
    range shrinks to the single value w, so _resolve_kroneckers later
    removes the sum and keeps the triangle conditions on w as an explicit
    indicator.
    """
    factors = _common_factors(body)
    special = [
        f for f in factors
        if isinstance(f, _SPECIAL)
        or (isinstance(f, sympy.Pow) and isinstance(f.base, _SPECIAL))
    ]
    triads = _triads_containing(sympy.Mul(*special), v)
    lows = [sympy.Abs(x - y) for x, y in triads]
    highs = [x + y for x, y in triads]

    for f in factors:
        k = _kron_args(f)
        if k is None:
            continue
        x, y = k
        for s, w in ((x, y), (y, x)):
            if s == v and not w.has(v):
                lows.append(w)
                highs.append(w)

    if not lows:
        raise ValueError(
            f"Cannot infer the range of {var}: it is not a whole argument of "
            "a theta/6j triad or of a Kronecker delta common to every term "
            "of the sum. Give lo and hi."
        )
    return sympy.Max(*lows), sympy.Min(*highs)


def _make_namespace(signed_theta=True):
    """
    Build the dict of names visible to the user's formula string.

    Each entry builds a sympy expression out of the placeholder classes, so
    eval(formula, namespace) returns ONE sympy expression for the formula.

    signed_theta : True  -> `theta` is the signed theta network θ.
                   False -> `theta` is the magnitude |Θ| (the convention of
                            the .txt files written by Formula.save).
    """

    def abstheta(a, b, c, power=1):
        return ThetaSym(a, b, c) ** power

    def signedtheta(a, b, c, power=1):
        # θ = (-1)^(a+b+c) |Θ|. For a power p we follow the evaluator's
        # convention (spin_evaluator._theta_symbol_cached):
        # θ^p = (-1)^((a+b+c) p) |Θ|^p.
        return (-1) ** ((a + b + c) * power) * ThetaSym(a, b, c) ** power

    def delta(j, power=1):
        return DeltaSym(j) ** power

    def sixj(a, b, f, c, d, e, power=1):
        return SixJSym(a, b, f, c, d, e) ** power

    def W6j(j1, j2, j3, j4, j5, j6, power=1):
        return W6jSym(j1, j2, j3, j4, j5, j6) ** power

    def sign(x):
        return (-1) ** sympy.sympify(x)

    def chirality(a, b, c):
        # Same exponent as orientation.vertex_phase.
        return (-1) ** (a + b + c + 4 * (a * b + b * c + a * c))

    def deltatheta(c, s, t, power=1):
        # Mirrors spin_evaluator's deltatheta: Δ_c^p / θ_signed(c,s,t)^p.
        return delta(c, power) * signedtheta(c, s, t, -power)

    def safe_div(n, d):
        return n / d

    def Sum(var, *rest):
        """
        Sum('F', lo, hi, lambda F: body)   or   Sum('F', lambda F: body).
        A body may also be given directly as an expression in F.
        """
        v = Symbol(var) if isinstance(var, str) else var
        if len(rest) == 1:
            lo = hi = None
            body = rest[0]
        elif len(rest) == 3:
            lo, hi, body = rest
        else:
            raise TypeError("Sum('F', lo, hi, body) or Sum('F', body)")
        body = body(v) if callable(body) else sympy.sympify(body)

        if lo is None:
            lo, hi = _infer_range(body, v, var)
        return sympy.Sum(body, (v, lo, hi))

    ns = {
        "theta": signedtheta if signed_theta else abstheta,
        "abstheta": abstheta,
        "delta": delta,
        # sympy's KroneckerDelta already evaluates δ(a, a) = 1 and
        # δ(a, a+1) = 0; _resolve_kroneckers handles the rest.
        "Kronecker": sympy.KroneckerDelta,
        "sixj": sixj,
        "SixJ": sixj,
        "W6j": W6j,
        "sign": sign,
        "chirality": chirality,
        "deltatheta": deltatheta,
        "safe_div": safe_div,
        "Sum": Sum,
        "max": lambda *a: sympy.Max(*a),
        "min": lambda *a: sympy.Min(*a),
        "abs": sympy.Abs,
        # Saved formulas write (-1)**round(expr): round() must be a no-op on
        # a symbolic exponent (Python's round would try to evaluate it).
        "round": lambda x, n=None: x,
        "sqrt": sympy.sqrt,
        "Rational": Rational,
        "factorial": factorial,
        "pi": sympy.pi,
    }
    return ns


def _floats_to_rationals(expr):
    """Replace every Float (0.5 from a saved .txt file) by an exact Rational."""
    reps = {f: sympy.nsimplify(f, rational=True) for f in expr.atoms(sympy.Float)}
    return expr.xreplace(reps) if reps else expr


def parse(formula, signed_theta=True):
    """
    Turn a formula string (or an already-built sympy expression) into sympy.

    Unknown identifiers become plain sympy Symbols, so the user never has to
    declare their spins. See _make_namespace for `signed_theta`.
    """
    if not isinstance(formula, str):
        return _floats_to_rationals(sympy.sympify(formula))

    ns = _make_namespace(signed_theta)
    # Wrapping in parentheses lets a long formula span several lines freely
    # (inside brackets Python ignores line breaks).
    formula = "(" + formula.strip() + "\n)"
    # Find every identifier in the string; the ones we do not define are
    # spin labels -> Symbols. (Lambda parameters are found too; that is
    # harmless because the lambda's own parameter shadows the global.)
    for node in ast.walk(ast.parse(formula, mode="eval")):
        if isinstance(node, ast.Name) and node.id not in ns:
            ns[node.id] = Symbol(node.id)
    expr = eval(compile(formula, "<formula>", "eval"), ns)  # noqa: S307
    return _floats_to_rationals(sympy.sympify(expr))


def load_saved(path):
    """
    Parse a formula file written by Formula.save(path, "txt").

    Those files use theta(...) for the MAGNITUDE |Θ| (the theta signs are
    separate (-1)**round(...) factors), so they are read with
    signed_theta=False. Returns a sympy expression to pass to expand().
    """
    with open(path) as fh:
        text = "".join(line for line in fh if not line.startswith("#"))
    return parse(text, signed_theta=False)


# =======================================================================
# 3.  Flattening: sympy expression -> list of terms
# =======================================================================
#
# The pipeline's data model is a SUM of terms, each term being
#     (nested sums)  x  (product of factors).
# A Term below is that: `sums` = [(var, lo, hi), ...] outermost first, and
# `factors` = list of sympy factors (all multiplied).


class _Term:
    def __init__(self, sums=None, factors=None):
        self.sums = list(sums or [])
        self.factors = list(factors or [])

    def free_symbols(self):
        out = set()
        for v, lo, hi in self.sums:
            out |= {v} | lo.free_symbols | hi.free_symbols
        for f in self.factors:
            out |= f.free_symbols
        return out

    def subs(self, old, new):
        """Rename a summation variable (alpha-renaming)."""
        return _Term(
            [
                (new if v == old else v, lo.subs(old, new), hi.subs(old, new))
                for v, lo, hi in self.sums
            ],
            [f.subs(old, new) for f in self.factors],
        )


def _fresh(name, taken):
    """Return a Symbol named name_2, name_3, ... that is not in `taken`."""
    names = {str(s) for s in taken}
    for k in itertools.count(2):
        cand = f"{name}_{k}"
        if cand not in names:
            return Symbol(cand)


def _multiply(t1, t2):
    """
    Product of two terms. A summation variable is a BOUND (dummy) name, so
    once the sums are pulled out front it must not collide with any symbol
    of the other factor: such clashes are renamed F -> F_2, F_3, ...
    """
    for v, _lo, _hi in list(t2.sums):  # t2's dummies vs everything in t1
        if v in t1.free_symbols():
            t2 = t2.subs(v, _fresh(str(v), t1.free_symbols() | t2.free_symbols()))
    for v, _lo, _hi in list(t1.sums):  # t1's dummies vs t2's free symbols
        t2_free = t2.free_symbols() - {w for w, _a, _b in t2.sums}
        if v in t2_free:
            t1 = t1.subs(v, _fresh(str(v), t1.free_symbols() | t2.free_symbols()))
    return _Term(t1.sums + t2.sums, t1.factors + t2.factors)


def _has_special(e):
    return any(e.has(cls) for cls in _SPECIAL) or e.has(sympy.Sum)


def _is_sign(e):
    return isinstance(e, sympy.Pow) and e.base == -1


def _flatten(e, spin_reduce):
    """Expand `e` into a list of _Term (distributing products over sums)."""
    if isinstance(e, sympy.Add):
        return [t for a in e.args for t in _flatten(a, spin_reduce)]

    if isinstance(e, sympy.Mul):
        terms = [_Term()]
        for a in e.args:
            terms = [_multiply(t, u) for t in terms for u in _flatten(a, spin_reduce)]
        return terms

    if isinstance(e, sympy.Sum):
        # sympy stores limits innermost first; the LAST one is outermost.
        *inner, (v, lo, hi) = e.limits
        body = sympy.Sum(e.function, *inner) if inner else e.function
        return [
            _Term([(v, lo, hi)] + t.sums, t.factors)
            for t in _flatten(body, spin_reduce)
        ]

    if isinstance(e, sympy.Pow):
        base, ex = e.base, e.exp
        if isinstance(base, _SPECIAL) or base == -1:
            return [_Term(factors=[e])]  # a single pipeline coefficient
        if ex.is_Integer and ex > 0 and _has_special(base):
            # (A + B)^n or (Sum ...)^n: multiply n copies (with renaming).
            terms = [_Term()]
            for _ in range(int(ex)):
                terms = [
                    _multiply(t, u) for t in terms for u in _flatten(base, spin_reduce)
                ]
            return terms

    if isinstance(e, _SPECIAL):
        return [_Term(factors=[e])]

    if _has_special(e):
        # Something we cannot distribute (1/(sum), sqrt(sum), ...): expand
        # its arguments on their own and keep it as one opaque factor.
        rebuilt = e.func(*[expand(a, spin_reduce=spin_reduce) for a in e.args])
        return [_Term(factors=[rebuilt])]

    return [_Term(factors=[e])]  # plain scalar (number, symbol, sqrt(2) ...)


# -----------------------------------------------------------------------
# Kronecker deltas
# -----------------------------------------------------------------------
#
# norm_reducer.apply_kroneckers is NOT reused here: it treats δ_{x,y} as a
# graph identity (two edges are the same edge), substitutes, and DROPS the
# δ -- it never collapses a summation. For a hand-written formula that is
# wrong, e.g. Σ_F δ_{F,j} Δ_F would become Σ_F Δ_j. We implement the full
# meaning of δ instead:
#
#   * δ between a SUMMATION variable G and an expression v (free of G):
#       Σ_{G=lo}^{hi} δ_{G,v} f(G)  =  f(v) · [lo <= v <= hi, v - lo ∈ Z]
#     The sum disappears; the bracket is an explicit Piecewise indicator.
#     If two summed variables meet, the INNERMOST one is eliminated (its
#     range may depend on the outer one, never the reverse).
#   * δ between free labels: kept as an explicit δ_{x,y}, and a bare symbol
#     side is substituted in the remaining factors, which lets
#     canonicalise_terms merge them (δ_{a,b} f(a,b) = δ_{a,b} f(a,a)).


def _kron_args(f):
    """(x, y) if factor f is δ_{x,y} (or a positive power of it), else None."""
    if isinstance(f, sympy.Pow) and isinstance(f.base, sympy.KroneckerDelta):
        if not (f.exp.is_Integer and f.exp > 0):
            raise ValueError(f"Kronecker delta to a non-positive power: {f}")
        f = f.base  # δ^n = δ
    if isinstance(f, sympy.KroneckerDelta):
        return f.args
    return None


def _in_range(v, lo, hi):
    """Explicit indicator that v is one of lo, lo+1, ..., hi."""
    conds = []
    # v >= Max(l1, l2, ...)  <=>  v >= l1 and v >= l2 ...  (same for Min),
    # which reads far better once a δ has put v itself among the bounds.
    lows = lo.args if isinstance(lo, sympy.Max) else (lo,)
    highs = hi.args if isinstance(hi, sympy.Min) else (hi,)
    # Plain Symbols carry no "real" assumption, so sympy will not decide
    # j >= j by itself: test the DIFFERENCE, and drop conditions whose
    # difference is a known number (they are then simply true or false).
    for diff in [v - x for x in lows] + [x - v for x in highs]:
        diff = sympy.expand(diff)
        if diff.is_number:
            if diff < 0:
                return S.Zero
        else:
            conds.append(diff >= 0)
    # v must be lo + integer. If v is itself one of the lower bounds, then
    # lo = v as soon as the conditions above hold: the step is 0, no test.
    step = S.Zero if v in lows else sympy.expand(v - lo)
    if step.is_number:
        if not step.is_integer:
            return S.Zero
    else:
        conds.append(sympy.Eq(step, sympy.floor(step)))
    return sympy.Piecewise((1, sympy.And(*conds)), (0, True)) if conds else S.One


def _resolve_kroneckers(t):
    """Apply every δ of term t. Returns the new _Term, or None if it is 0."""
    krons = [_kron_args(f) for f in t.factors if _kron_args(f) is not None]
    others = [f for f in t.factors if _kron_args(f) is None]
    sums = list(t.sums)
    kept = []  # δ's between free labels, kept explicit (never substituted)

    def subs_all(old, new):
        # Rewrite everything still to be processed: old -> new.
        nonlocal others, krons, sums
        others = [f.subs(old, new) for f in others]
        krons = [(x.subs(old, new), y.subs(old, new)) for x, y in krons]
        sums = [(v, lo.subs(old, new), hi.subs(old, new)) for v, lo, hi in sums]

    while krons:
        x, y = krons.pop(0)
        value = sympy.KroneckerDelta(x, y)
        if value == 0:
            return None  # e.g. δ_{1,2} or δ_{a,a+1}: the term vanishes
        if value == 1:
            continue  # δ_{a,a}

        sum_vars = [v for v, _lo, _hi in sums]
        cands = [
            (sum_vars.index(s), s, o)
            for s, o in ((x, y), (y, x))
            if s in sum_vars and not o.has(s)
        ]
        if cands:
            i, g, v = max(cands, key=lambda c: c[0])  # innermost summed var
            if any(v.has(w) for w in sum_vars[i + 1:]):
                raise ValueError(
                    f"Kronecker({x}, {y}): cannot eliminate {g}, the other "
                    "side depends on a sum nested inside it."
                )
            _g, lo, hi = sums.pop(i)
            others.append(_in_range(v, lo, hi))
            subs_all(g, v)
        else:
            kept.append(sympy.KroneckerDelta(x, y))
            if y.is_Symbol:
                subs_all(y, x)
            elif x.is_Symbol:
                subs_all(x, y)

    return _Term(sums, others + kept)


# =======================================================================
# 4.  sympy <-> pipeline coefficient dicts
# =======================================================================
#
# The pipeline stores labels as Python numbers (1, 0.5) or strings ("a",
# "-n + x"). We keep a registry string -> sympy expression so that we can
# go back exactly (never re-parsing strings: names like E, I, S, N would
# otherwise be read as sympy constants).


class _Labels:
    def __init__(self):
        self.registry = {}

    def to_label(self, x):
        x = sympy.sympify(x)
        if x.is_Number:
            return int(x) if x.is_Integer else float(x)
        s = str(x)
        self.registry[s] = x
        return s

    def to_sym(self, label):
        if isinstance(label, str):
            return self.registry.get(label, Symbol(label))
        return sympy.nsimplify(label, rational=True)


def _sign_args(exponent, labels):
    """(-1)^exponent -> pipeline sign args [(coeff_str, label), ...]."""
    out = []
    for mono, c in sympy.expand(exponent).as_coefficients_dict().items():
        if mono == 1:
            out.append(("+", float(c)))  # numeric part of the exponent
        else:
            out.append((repr(float(c)), labels.to_label(mono)))
    return out


def _sign_exponent(args, labels):
    """Pipeline sign args -> sympy exponent (inverse of _sign_args)."""
    total = S.Zero
    for coeff_str, val in args:
        if coeff_str in ("+", None):
            k = 1
        elif coeff_str == "-":
            k = -1
        else:
            k = float(coeff_str)
        total += sympy.nsimplify(k, rational=True) * labels.to_sym(val)
    return sympy.expand(total)


def _factor_to_coeffs(f, labels):
    """
    One sympy factor -> (list of pipeline coeff dicts, leftover scalar).
    Factors that are not pipeline objects are returned as the scalar.
    """
    base, p = (f.base, f.exp) if isinstance(f, sympy.Pow) else (f, S.One)
    L = labels.to_label

    if base == -1:
        return [{"type": "sign", "fixed": {"args": _sign_args(p, labels)}}], S.One
    if isinstance(base, ThetaSym):
        return [build_theta_coeff(*map(L, base.args), power=p)], S.One
    if isinstance(base, DeltaSym):
        return [build_delta_coeff(L(base.args[0]), power=p)], S.One
    if isinstance(base, W6jSym):
        j1, j2, j3, j4, j5, j6 = map(L, base.args)
        # W6j fixed keys follow expand_6j_symbolic: {a b e; c d f}.
        fixed = {"a": j1, "b": j2, "e": j3, "c": j4, "d": j5, "f": j6}
        return [{"type": "W6j", "fixed": fixed, "power": p}], S.One
    if isinstance(base, SixJSym):
        # Reuse the pipeline's own definition of the 6j symbol.
        # expand_6j_symbolic ignores "power", so we raise each of its output
        # factors to p ourselves (exact for integer p).
        coeff = build_6j_coeff(*map(L, base.args))
        out = []
        for c in expand_6j_symbolic(coeff):
            c = dict(c)
            if c["type"] == "sign":
                exp_ = _sign_exponent(c["fixed"]["args"], labels) * p
                c = {"type": "sign", "fixed": {"args": _sign_args(exp_, labels)}}
            else:
                c["power"] = sympy.nsimplify(c.get("power", 1), rational=True) * p
            out.append(c)
        return out, S.One
    return [], f


# =======================================================================
# 5.  Explicit rendering: canonical terms -> sympy with factorials
# =======================================================================


def reduce_sign_exponent(exponent, spin_reduce=True):
    """
    Simplify the exponent E of (-1)^E.

    Always: the constant part is reduced mod 2, since (-1)^(x+2) = (-1)^x.
    With spin_reduce (every symbol half-integer): a monomial of degree d in
    the spins satisfies 2^d * monomial ∈ Z, so its coefficient can be
    reduced mod 2^(d+1); e.g. (-1)^(4j) = 1, (-1)^(8ab) = 1.
    Coefficients are brought into (-M/2, M/2] for readability.
    """
    out = S.Zero
    for mono, c in sympy.expand(exponent).as_coefficients_dict().items():
        if mono == 1:
            modulus = 2
        elif spin_reduce and mono.is_polynomial() and all(
            s.is_Symbol for s in mono.atoms(Symbol)
        ) and not mono.atoms(Function):
            # mono is a product of plain spin symbols, e.g. a, a*b, a**2.
            degree = sympy.Poly(mono).total_degree()
            modulus = 2 ** (degree + 1)
        else:
            modulus = None  # e.g. Abs(...), Max(...): leave untouched
        if modulus is not None and c.is_Rational:
            c = c % modulus
            if c > Rational(modulus, 2):
                c -= modulus
        out += c * mono
    return out


def _theta_factorials(a, b, c):
    """|Θ(a,b,c)| = (a+b+c+1)! / [(a+b-c)! (a-b+c)! (-a+b+c)!] as a dict."""
    e = sympy.expand
    return {e(a + b + c + 1): 1, e(a + b - c): -1, e(a - b + c): -1, e(-a + b + c): -1}


def _render_term(term, labels, spin_reduce):
    """One canonical pipeline term -> explicit sympy expression."""
    fact_pow = {}  # factorial argument -> accumulated exponent
    dim_pow = {}  # (2j+1) -> accumulated exponent
    sign_exp = S.Zero
    others = [term.get("scalar", S.One)]
    sums = []

    def add(dct, key, p):
        dct[key] = dct.get(key, S.Zero) + p

    for c in term["coeffs"]:
        typ = c.get("type")
        p = sympy.nsimplify(c.get("power", 1), rational=True)
        if typ == "theta":
            args = c.get("args") or tuple(c["fixed"][k] for k in "abc")
            a, b, cc = map(labels.to_sym, args)
            for arg, k in _theta_factorials(a, b, cc).items():
                add(fact_pow, arg, k * p)
        elif typ == "delta":
            j = labels.to_sym(c["fixed"].get("j", c["fixed"].get("J")))
            sign_exp += 2 * j * p  # Δ_j^p = (-1)^(2jp) (2j+1)^p
            add(dim_pow, sympy.expand(2 * j + 1), p)
        elif typ == "sign":
            sign_exp += _sign_exponent(c["fixed"]["args"], labels)
        elif typ == "sign_value":
            others.append(Integer(int(c.get("value", 1))))
        elif typ == "W6j":
            args = c.get("args")
            if not args:
                args = tuple(c["fixed"][k] for k in ("a", "b", "e", "c", "d", "f"))
            others.append(W6jSym(*map(labels.to_sym, args)) ** p)
        elif typ == "sum":
            sums.append(c["_sympy_range"])
        else:
            raise ValueError(f"Unexpected coefficient type {typ!r} after canonicalise")

    factors = [factorial(x) ** k for x, k in fact_pow.items() if k != 0]
    factors += [x**k for x, k in dim_pow.items() if k != 0]
    sign_exp = reduce_sign_exponent(sign_exp, spin_reduce)
    if sign_exp != 0:
        factors.append(sympy.Pow(-1, sign_exp, evaluate=False))
    factors += others

    # Place every factor just outside the innermost sum it depends on, so
    # constants appear in front of the sums (like canonicalise_terms does).
    sum_vars = [v for v, _lo, _hi in sums]
    levels = [[] for _ in range(len(sums) + 1)]
    for f in factors:
        deps = [i + 1 for i, v in enumerate(sum_vars) if f.has(v)]
        levels[max(deps, default=0)].append(f)

    expr = sympy.Mul(*levels[-1])
    for i in range(len(sums), 0, -1):
        v, lo, hi = sums[i - 1]
        expr = sympy.Mul(*levels[i - 1]) * sympy.Sum(expr, (v, lo, hi))
    return expr


# =======================================================================
# 6.  Public entry point
# =======================================================================


def expand(formula, spin_reduce=True, return_terms=False, signed_theta=True):
    """
    Expand a formula into explicit form (only Wigner 6j symbols left).

    Parameters
    ----------
    formula : str or sympy expression
        See the module docstring for the syntax.
    spin_reduce : bool
        Assume every symbol is a half-integer spin when simplifying signs.
    return_terms : bool
        Also return the canonical pipeline terms (for inspection).
    signed_theta : bool
        Meaning of `theta` in a formula STRING (see _make_namespace).

    Returns
    -------
    sympy expression  (and the canonical terms if return_terms=True)
    """
    expr = parse(formula, signed_theta)
    labels = _Labels()

    # --- Flatten into pipeline terms --------------------------------------
    pipeline_terms = []
    for t in _flatten(expr, spin_reduce):
        t = _resolve_kroneckers(t)
        if t is None:
            continue  # a δ made this term vanish
        coeffs, scalar = [], S.One
        for f in t.factors:
            cs, sc = _factor_to_coeffs(f, labels)
            coeffs.extend(cs)
            scalar *= sc
        for v, lo, hi in t.sums:
            # A "sum" coefficient as built by graph_reducer.build_sum_coeff;
            # we keep the exact sympy range alongside for rendering.
            coeffs.append(
                {"type": "sum", "index": labels.to_label(v), "range2": {},
                 "_sympy_range": (v, lo, hi)}
            )
        pipeline_terms.append({"coeffs": coeffs, "scalar": scalar})

    # --- The pipeline's own simplification --------------------------------
    # (expand_6j_symbolic was already applied in _factor_to_coeffs.)
    canon = canonicalise_terms(pipeline_terms)

    # --- Explicit rendering -------------------------------------------------
    result = sympy.Add(*[_render_term(t, labels, spin_reduce) for t in canon])
    return (result, canon) if return_terms else result


# =======================================================================
# 7.  Exact numeric evaluation (for checking an expansion)
# =======================================================================


def _admissible(a, b, c):
    return abs(a - b) <= c <= a + b and (a + b + c).is_integer


def _numeric_special(e):
    """Exact value of one placeholder with numeric arguments."""
    from sympy.physics.wigner import wigner_6j

    if isinstance(e, ThetaSym):
        a, b, c = e.args
        if not _admissible(a, b, c):
            return S.Zero
        return factorial(a + b + c + 1) / (
            factorial(a + b - c) * factorial(a - b + c) * factorial(-a + b + c)
        )
    if isinstance(e, DeltaSym):
        (j,) = e.args
        return (-1) ** (2 * j) * (2 * j + 1)
    if isinstance(e, W6jSym):
        try:
            return wigner_6j(*e.args)
        except ValueError:  # not half-integers / not triangular
            return S.Zero
    if isinstance(e, SixJSym):
        # Same definition as expand_6j_symbolic, evaluated directly.
        a, b, f, c, d, ee = e.args
        th = [ThetaSym(a, b, ee), ThetaSym(c, d, ee), ThetaSym(b, c, f), ThetaSym(a, d, f)]
        vals = [_numeric_special(t) for t in th]
        w = _numeric_special(W6jSym(a, b, ee, c, d, f))
        if w == 0 or 0 in vals:
            return S.Zero
        pref = (-1) ** (-a - b - c - d + 2 * f) * _numeric_special(DeltaSym(f))
        return pref * sympy.sqrt(vals[0] * vals[1] / (vals[2] * vals[3])) * w
    raise TypeError(e)


def _num(e, env, bad):
    """
    Recursive exact evaluator. `env` maps Symbol -> number.

    Values are substituted at the LEAVES (not with a global subs) so that we
    decide how products combine: an inadmissible theta / W6j gives 0, while
    the explicit form may meanwhile hold (negative)! = ∞ next to it. As in
    spin_evaluator, the zero wins (sympy alone would return 0*∞ = nan).

    `bad` is a set that collects every NON-INTEGER factorial argument met:
    the factorial form of |Θ(a,b,c)| is only valid when a+b+c is an integer.
    """
    if isinstance(e, Symbol):
        return env.get(e, e)
    if isinstance(e, sympy.Sum):
        *inner, (v, lo, hi) = e.limits
        body = sympy.Sum(e.function, *inner) if inner else e.function
        lo, hi = _num(lo, env, bad), _num(hi, env, bad)
        if hi < lo:
            return S.Zero  # empty sum (NOT sympy's Karr convention)
        n = int(math.floor(hi - lo + Rational(1, 10**9)))
        return sympy.Add(
            *[_num(body, {**env, v: lo + k}, bad) for k in range(n + 1)]
        )
    if isinstance(e, _SPECIAL):
        return _numeric_special(e.func(*[_num(a, env, bad) for a in e.args]))
    if isinstance(e, sympy.Mul):
        vals = [_num(a, env, bad) for a in e.args]
        return S.Zero if any(v == 0 for v in vals) else sympy.Mul(*vals)
    if isinstance(e, factorial):
        arg = _num(e.args[0], env, bad)
        if arg.is_number and not arg.is_integer:
            bad.add(arg)
        return factorial(arg)
    if not e.args:
        return e
    return e.func(*[_num(a, env, bad) for a in e.args])


def evaluate(expr, values, signed_theta=True, bad=None):
    """
    Exact value of a parsed or expanded formula at spin values.

    values : dict {name: number}, e.g. {"a": 1, "b": Rational(1, 2)}.
    bad    : optional set; receives the non-integer factorial arguments met.
    Returns a sympy number (call float() on it for a decimal).
    """
    expr = parse(expr, signed_theta) if isinstance(expr, str) else expr
    env = {Symbol(k): sympy.nsimplify(v, rational=True) for k, v in values.items()}
    return sympy.nsimplify(_num(expr, env, set() if bad is None else bad))


def check(formula, values, signed_theta=True):
    """
    Evaluate the input and its expansion at `values`; return both.

    Warns when the expansion meets a factorial of a non-integer: some theta
    then has a+b+c non-integer (inadmissible parity), where the explicit
    factorial form of |Θ| does NOT vanish although θ itself is 0, so the two
    values may legitimately differ there.
    """
    import warnings

    expr = parse(formula, signed_theta)
    bad = set()
    lhs = evaluate(expr, values)
    rhs = evaluate(expand(expr), values, bad=bad)
    if bad:
        shown = ", ".join(sorted(str(x) for x in bad))
        warnings.warn(
            f"Non-integer factorial arguments ({shown}) at {values}: some "
            "theta has a non-integer a+b+c there, where the explicit form is "
            "not valid. Choose spins with integer sums at every vertex.",
            stacklevel=2,
        )
    return lhs, rhs
