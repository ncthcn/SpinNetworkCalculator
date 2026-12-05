"""Tests for src/formula_expander.py (hand-written formula -> explicit form)."""

import sympy
from sympy import Rational, Symbol, factorial

from src.formula_expander import W6jSym, ThetaSym, check, expand


def _no_special_left(expr):
    """Only Wigner 6j symbols may survive the expansion."""
    from src.formula_expander import DeltaSym, SixJSym

    return not (expr.has(ThetaSym) or expr.has(DeltaSym) or expr.has(SixJSym))


def _abs_theta(a, b, c):
    return factorial(a + b + c + 1) / (
        factorial(a + b - c) * factorial(a - b + c) * factorial(-a + b + c)
    )


def test_abstheta_becomes_factorials():
    a, b, c = sympy.symbols("a b c")
    assert sympy.simplify(expand("abstheta(a, b, c)") - _abs_theta(a, b, c)) == 0


def test_theta_is_the_signed_network():
    a, b, c = sympy.symbols("a b c")
    expected = (-1) ** (a + b + c) * _abs_theta(a, b, c)
    assert sympy.simplify(expand("theta(a, b, c)") - expected) == 0
    # ... unless read with the saved-file convention.
    out = expand("theta(a, b, c)", signed_theta=False)
    assert sympy.simplify(out - _abs_theta(a, b, c)) == 0


def test_theta_powers_merge_across_argument_order():
    # theta is symmetric: θ(a,b,c) / θ(b,c,a) = 1 (canonicalise_terms).
    assert expand("theta(a,b,c) * theta(b,c,a,-1)") == 1


def test_w6j_tetrahedral_symmetry_cancels():
    # Column swap + upper/lower swap in two columns is a symmetry.
    assert expand("W6j(a,b,c,d,e,f) / W6j(b,a,c,e,d,f)") == 1


def test_delta_sign_reduced_for_spins():
    # Δ_j^2 = (2j+1)^2 since (-1)^(4j) = 1 for half-integer j.
    j = Symbol("j")
    assert expand("delta(j)**2") == (2 * j + 1) ** 2


def test_sixj_expansion_only_w6j_left_and_numerically_equal():
    f = "sixj(a, b, f, c, d, e)"
    out = expand(f)
    assert _no_special_left(out) and out.has(W6jSym)
    lhs, rhs = check(f, dict(a=1, b=1, f=1, c=1, d=1, e=1))
    assert lhs == rhs


def test_sum_with_inferred_range():
    f = "Sum('F', lambda F: delta(F) * sixj(a, b, F, a, b, e)) * theta(a, b, e)"
    lhs, rhs = check(f, dict(a=1, b=Rational(3, 2), e=Rational(1, 2)))
    assert lhs == rhs != 0


def test_product_of_sums_renames_dummy_variable():
    # Both sums use F: flattening must rename one of them.
    f = "Sum('F', 0, a, lambda F: delta(F)) * Sum('F', 0, b, lambda F: delta(F))"
    lhs, rhs = check(f, dict(a=1, b=2))
    assert lhs == rhs
    assert len(expand(f).atoms(sympy.Sum)) == 2


def test_saved_txt_syntax_is_accepted():
    # Floats, round() in sign exponents and safe_div, as in saved .txt files.
    f = "safe_div((-1)**round(2*a + 0.5*2) * theta(a, 0.5, a - 0.5), delta(a))"
    lhs, rhs = check(f, dict(a=Rational(3, 2)), signed_theta=False)
    assert lhs == rhs


def test_kronecker_collapses_a_sum():
    # Σ_{F=0}^{a} δ_{F,j} Δ_F = Δ_j · [0 <= j <= a, j integer]
    f = "Sum('F', 0, a, lambda F: Kronecker(F, j) * delta(F))"
    assert not expand(f).has(sympy.Sum)
    for a, j in [(2, 1), (2, 3), (2, Rational(1, 2))]:
        lhs, rhs = check(f, dict(a=a, j=j))
        assert lhs == rhs
    assert check(f, dict(a=2, j=3))[1] == 0  # j outside the range


def test_kronecker_between_two_sums_eliminates_one():
    f = ("Sum('F', 0, 2, lambda F: Sum('G', 1, 3, lambda G:"
         " Kronecker(F, G) * delta(F) * delta(G)))")
    out = expand(f)
    assert len(out.atoms(sympy.Sum)) == 1
    lhs, rhs = check(f, {})
    assert lhs == rhs == 34  # Δ_1² + Δ_2² = 9 + 25


def test_kronecker_between_free_labels_stays_explicit():
    a, b = sympy.symbols("a b")
    out = expand("Kronecker(a, b) * delta(a) / delta(b)")
    assert out == sympy.KroneckerDelta(a, b)  # Δ_a / Δ_a cancelled
    assert expand("Kronecker(a, a + 1) * delta(a)") == 0


def test_kronecker_alone_infers_the_range():
    # δ_{F,j} pins F = j: the sum disappears and nothing else is left over.
    j = Symbol("j")
    assert expand("Sum('F', lambda F: Kronecker(F, j) * delta(F))") == (
        (-1) ** (2 * j) * (2 * j + 1)
    )


def test_kronecker_and_triads_ranges_intersect():
    # F pinned to j AND in the triangle |a-b| <= F <= a+b: explicit indicator.
    f = "Sum('F', lambda F: Kronecker(F, j) * theta(a, b, F))"
    out = expand(f)
    assert not out.has(sympy.Sum) and out.has(sympy.Piecewise)
    for j in [Rational(1, 2), Rational(3, 2), Rational(5, 2)]:  # 5/2 > a+b
        lhs, rhs = check(f, dict(a=1, b=Rational(1, 2), j=j))
        assert lhs == rhs
    assert check(f, dict(a=1, b=Rational(1, 2), j=Rational(5, 2)))[1] == 0


def test_range_only_from_factors_common_to_every_term():
    # theta's triangle must not cut the range of the delta(F)*Kronecker term:
    # the Kronecker appears in both terms, theta in one only.
    f = "Sum('F', lambda F: Kronecker(F, j) * (theta(a, b, F) + delta(F)))"
    # j = 7/2: a+b+j is an integer (admissible parity) but j > a+b, so the
    # theta term vanishes and only Δ_{7/2} = (-1)^7 * 8 is left.
    lhs, rhs = check(f, dict(a=1, b=Rational(1, 2), j=Rational(7, 2)))
    assert lhs == rhs == -8


def test_check_warns_on_inadmissible_parity():
    import pytest

    f = "Kronecker(c, j) * theta(a, b, c)"
    # a+b+c = 1 + 1/2 + 3 is not an integer: the factorial form is invalid.
    with pytest.warns(UserWarning, match="Non-integer factorial"):
        check(f, dict(a=1, b=Rational(1, 2), c=3, j=3))
    # Admissible parity: no warning.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check(f, dict(a=1, b=Rational(1, 2), c=Rational(3, 2), j=Rational(3, 2)))
