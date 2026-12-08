#     SPDX-License-Identifier: GPL-3.0-or-later
#     Copyright (C) 2026, N. Cohen, University of Vienna & IQOQI Vienna

"""
Log-space evaluation: norms beyond float64 (1.8e308) must not break
probabilities, which are ratios of norms and always fit.

    theta_log_magnitude  log|Θ|^power from log-factorials
    signed_log_sum       sum of (sign, log|value|) pairs (log-sum-exp)
    evaluate_terms_log   a whole formula as (sign, log|value|)
    _ContractionPlan.evaluate  falls back to logs when the prefactor overflows
"""

import math

import pytest

from src.spin_evaluator import (
    SpinNetworkEvaluator,
    evaluate_terms_log,
    evaluate_terms_numeric,
    signed_log_sum,
    theta_log_magnitude,
)
from tests.ring_networks import ring_child, ring_parent
from src.api import Graph, SpinNetwork, calculate_probability


@pytest.fixture(scope="module")
def ev():
    evaluator = SpinNetworkEvaluator(max_two_j=200)
    yield evaluator
    evaluator.cleanup()


def theta_term(j, power):
    """A term made of one constant theta Θ(j, j, j)^power."""
    return {"coeffs": [{"type": "theta", "args": (j, j, j), "power": power}]}


# ---------------------------------------------------------------------------
# theta_log_magnitude
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "j1, j2, j3, power",
    [
        (1, 1, 1, 1), (0.5, 0.5, 1, 1), (3, 2.5, 1.5, -1),
        (10, 12, 7, 2), (40, 40, 40, 0.5),
    ],
)
def test_theta_log_matches_the_float_theta(ev, j1, j2, j3, power):
    _sign, magnitude = ev.theta_symbol(j1, j2, j3, power)
    assert theta_log_magnitude(j1, j2, j3, power) == pytest.approx(
        math.log(magnitude), rel=1e-13, abs=1e-13
    )


@pytest.mark.parametrize("args", [(1, 1, 3), (0.5, 1, 1)])  # triangle, parity
def test_theta_log_of_an_inadmissible_theta_is_minus_infinity(args):
    assert theta_log_magnitude(*args) == -math.inf


def test_theta_log_is_finite_where_the_float_theta_overflows(ev):
    # |Θ(300,300,300)| ~ 10^430: math.exp raises OverflowError.
    with pytest.raises(OverflowError):
        ev.theta_symbol(300, 300, 300, 1)
    assert 900 < theta_log_magnitude(300, 300, 300) < 1100


# ---------------------------------------------------------------------------
# signed_log_sum
# ---------------------------------------------------------------------------


def as_pairs(values):
    return [(math.copysign(1.0, v), math.log(abs(v))) if v else (0.0, -math.inf)
            for v in values]


@pytest.mark.parametrize(
    "values",
    [[3.0], [3.0, 4.0], [5.0, -2.0], [-5.0, 2.0], [1e-300, 1.0, -0.5], [0.0, 7.0]],
)
def test_signed_log_sum_matches_the_plain_sum(values):
    sign, log_abs = signed_log_sum(as_pairs(values))
    assert sign * math.exp(log_abs) == pytest.approx(sum(values), rel=1e-14)


@pytest.mark.parametrize("values", [[], [0.0], [2.0, -2.0]])
def test_signed_log_sum_of_zero(values):
    assert signed_log_sum(as_pairs(values)) == (0.0, -math.inf)


def test_signed_log_sum_of_values_beyond_float64():
    # e^1000 + e^1000 = e^(1000 + log 2): no exp(1000) may ever be formed.
    sign, log_abs = signed_log_sum([(1.0, 1000.0), (1.0, 1000.0)])
    assert sign == 1.0
    assert log_abs == pytest.approx(1000.0 + math.log(2.0), rel=1e-15)


def test_signed_log_sum_propagates_nan():
    sign, log_abs = signed_log_sum([(1.0, 2.0), (math.nan, math.nan)])
    assert math.isnan(sign) and math.isnan(log_abs)


# ---------------------------------------------------------------------------
# Whole terms
# ---------------------------------------------------------------------------


def test_overflowing_prefactor_cancels_in_log_space(ev):
    # Θ^1 · Θ^-1 = 1, but the float product is inf · 0 (or OverflowError).
    term = {"coeffs": theta_term(300, 1)["coeffs"] + theta_term(300, -1)["coeffs"]}
    assert evaluate_terms_numeric([term], None, ev) == pytest.approx(1.0, rel=1e-12)
    sign, log_abs = evaluate_terms_log([term], None, ev)
    assert sign == 1.0 and log_abs == pytest.approx(0.0, abs=1e-10)


def test_a_term_beyond_float64_is_inf_as_float_but_finite_as_log(ev):
    sign, log_abs = evaluate_terms_log([theta_term(300, 1)], None, ev)
    assert sign == 1.0 and log_abs == pytest.approx(theta_log_magnitude(300, 300, 300))
    assert evaluate_terms_numeric([theta_term(300, 1)], None, ev) == math.inf


def test_log_value_of_a_real_norm_matches_the_float_value(ev):
    snet = SpinNetwork(Graph(ring_parent(6, 1.0, 1.0)))
    terms = snet.evaluate_symbolic(order_trials=1)._terms
    value = evaluate_terms_numeric(terms, None, ev)
    sign, log_abs = evaluate_terms_log(terms, None, ev)
    assert sign * math.exp(log_abs) == pytest.approx(value, rel=1e-12)


def test_probability_is_unchanged_by_log_space():
    """Components combined as logs == the plain float ratio."""
    parent = ring_parent(6, 1.0, 1.0)
    n0 = SpinNetwork(Graph(parent))
    child, meta = ring_child(parent, 0, 3, 1.0)
    formula = calculate_probability(n0, n0.transition_from_metadata(child, meta))
    comp = formula._components

    def value(f):
        return f.evaluate_numeric() if f is not None else 1.0

    plain = value(comp["numerator_formula"]) / (
        value(comp["denominator_formula"]) * value(comp["denominator_extra_formula"])
    )
    if comp["numerator_extra"] not in (None, "1"):
        from src.api import Formula

        plain *= Formula._from_string(comp["numerator_extra"]).evaluate_numeric()
    assert formula.evaluate_numeric() == pytest.approx(plain, rel=1e-12)
    log_p = formula.evaluate_batch([[]], log=True)[0]
    assert math.exp(log_p) == pytest.approx(plain, rel=1e-12)


# ---------------------------------------------------------------------------
# scan_cache
# ---------------------------------------------------------------------------


def test_cached_probability_recomputes_a_cached_nan(tmp_path):
    from src.scan_cache import EvalCache, cached_probability, formula_labels, spin_key
    from tests.scan_fakes import FakeFormula

    f = FakeFormula()
    cache = EvalCache(str(tmp_path / "c.pkl"))
    point = {"x": 1.0, "y": 2.0}
    cache.store_for(f)[spin_key(formula_labels(f), point)] = math.nan
    value = cached_probability(f, [point], cache, report=False)[0]
    assert value == pytest.approx(21.0)  # x + 10 y, recomputed


def test_old_float_norms_move_to_the_log_store(tmp_path):
    from src.scan_cache import EvalCache, cached_evaluate, formula_labels, spin_key
    from tests.scan_fakes import FakeFormula

    f = FakeFormula()
    cache = EvalCache(str(tmp_path / "c.pkl"))
    labels = formula_labels(f)
    plain = cache.store_for(f)
    plain[spin_key(labels, {"x": 1.0, "y": 2.0})] = 21.0      # moved, not recomputed
    plain[spin_key(labels, {"x": 3.0, "y": 0.0})] = math.inf  # recomputed
    points = [{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 0.0}]
    logs = cached_evaluate(f, points, cache, log=True)
    assert f.calls == [(3.0, 0.0)]
    assert logs == pytest.approx([math.log(21.0), math.log(3.0)])


def test_auto_table_size_grows_on_a_table_size_error(tmp_path):
    """Only x = 2 needs a bigger table than auto_max_two_j gives."""
    from src.scan_cache import EvalCache, cached_evaluate
    from tests.scan_fakes import FakeFormula

    class NeedsBigTable(FakeFormula):
        def evaluate_batch(self, args_list, max_two_j=200, **kw):
            if max_two_j < 300 and any(a.value == 2.0 for a in args_list[0]):
                raise ValueError("wigner_6j argument(s) [260] (2*j) exceed the "
                                 "wigxjpf table size max_two_j=200")
            self.tables = getattr(self, "tables", []) + [max_two_j]
            return super().evaluate_batch(args_list, max_two_j, **kw)

    f = NeedsBigTable()
    points = [{"x": 1.0, "y": 0.0}, {"x": 2.0, "y": 0.0}]
    values = cached_evaluate(f, points, EvalCache(str(tmp_path / "c.pkl")), chunk=1)
    assert list(values) == [1.0, 2.0]
    assert f.tables == [200, 400]  # x=1 once at 200, x=2 once at max(2*200, 300)
