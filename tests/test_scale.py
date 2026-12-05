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
Regression tests for the large-graph / large-spin performance work.

WHY THIS FILE EXISTS
--------------------
Before this work, the largest graph anywhere in the test suite was a
pentagon-with-legs (needs 2 F-moves) and the largest spin exercised in an
actual reduction+evaluation was small. Two things changed:

  1. src/spin_evaluator.py gained a second, terms-based evaluation path
     (FormulaEvaluator.evaluate_terms / evaluate_terms_numeric) that factors
     independent F-variable sub-sums apart instead of nesting everything into
     one Python closure -- Formula.evaluate_numeric()/evaluate_batch() prefer
     it whenever Formula._terms is available. This file checks it against the
     original string/eval path on graphs well past the previous 2-F-move
     ceiling (up to 3+ F-moves).
  2. src/utils.py's F-range fallback changed from a hard-coded [0, 40]
     (spin <= 20) to an honest "unbounded until proven otherwise", and
     src/spin_evaluator.py's wigner_6j now raises instead of silently
     misbehaving when a spin exceeds the wigxjpf table. This file checks
     that a network with a free variable evaluated at spin > 20 (the old
     silent cap) still gives the right answer, and that exceeding the table
     size is a clear error rather than a wrong number.

tests/test_strand_reference.py's `ring_with_legs(n, j)` is reused as the
graph family: an n-cycle of trivalent vertices each carrying one open leg,
needing n-3 F-moves once glued.
"""

import os
import sys

import pytest
import sympy

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.api import Graph, UnitArg  # noqa: E402
from src.spin_evaluator import FormulaEvaluator  # noqa: E402
from tests.test_strand_reference import ring_with_legs  # noqa: E402


def _formula_for(n, j):
    return Graph(ring_with_legs(n, j=j)).evaluate_symbolic()


class TestTermsPathMatchesStringPath:
    """The terms-based evaluator (used by default whenever Formula._terms is
    available) must agree with the original formula-string/eval() path --
    the two are meant to be exactly the same computation, just restructured
    for speed. This is the direct regression guard for that restructuring,
    on graphs well beyond the old 2-F-move test ceiling."""

    @pytest.mark.parametrize("n", [6, 7, 8, 10, 12])
    def test_agrees_at_unit_spin(self, n):
        formula = _formula_for(n, j=1.0)
        assert formula._terms is not None, "expected a freshly-reduced Formula"

        fe = FormulaEvaluator(max_two_j=200, backend="serial", verbose=False)
        try:
            v_string = fe.evaluate(formula._formula_string, variables=None)
            v_terms = fe.evaluate_terms(formula._terms, variables=None)
        finally:
            fe.cleanup()

        assert v_string == pytest.approx(v_terms, rel=1e-9)

    @pytest.mark.parametrize("n", [6, 8, 10])
    def test_agrees_at_large_spin(self, n):
        """Same check with legs at spin 18 -- past the old [0, 40]-doubled
        (spin 20... actually spin 20 is the cap itself, 18 is comfortably
        past typical small-spin test coverage while avoiding a SEPARATE,
        pre-existing float64 overflow: canonicalisation can accumulate many
        identical theta factors on a highly symmetric ring into one
        theta(...)**10-or-more term, and raising an already-huge magnitude
        to a high power overflows well before spin 100 -- a real numerical-
        precision limitation independent of this file's terms-vs-string
        comparison, not something to paper over here by picking a
        conveniently small n."""
        formula = _formula_for(n, j=18.0)

        fe = FormulaEvaluator(max_two_j=400, backend="serial", verbose=False)
        try:
            v_string = fe.evaluate(formula._formula_string, variables=None)
            v_terms = fe.evaluate_terms(formula._terms, variables=None)
        finally:
            fe.cleanup()

        assert v_string != 0.0
        assert v_string == pytest.approx(v_terms, rel=1e-9)


class TestLargeSpinNoLongerSilentlyTruncated:
    """utils.get_value_range's fallback used to be a hard-coded [0, 40]
    (doubled units, i.e. spin <= 20): any F-move whose range depended on an
    unresolved free variable would silently ignore any actual value above
    spin 20. Evaluating the SAME physical graph two ways -- spin baked in
    numerically before reduction vs. left as a free variable and assigned
    afterwards at spin 30 -- must give identical results."""

    def test_free_variable_at_spin_above_old_cap(self):
        n = 5
        spin = 30.0  # > 20, the old silent cap

        v_numeric = _formula_for(n, j=spin).evaluate_numeric()

        j = sympy.Symbol("j")
        formula_free = _formula_for(n, j=j)
        assert formula_free.get_args(), "expected a free variable 'j'"
        v_free = formula_free.evaluate_numeric([UnitArg("j", spin)], max_two_j=400)

        assert v_numeric != 0.0
        assert v_free == pytest.approx(v_numeric, rel=1e-9)


class TestWignerBoundCheck:
    """wigner_6j must raise a clear error instead of silently returning a
    wrong value when a spin exceeds the wigxjpf table it was given."""

    def test_within_table_is_fine(self):
        formula_ev = FormulaEvaluator(max_two_j=200, backend="serial", verbose=False)
        try:
            # two_j = 200 == max_two_j: inclusive boundary, must not raise.
            formula_ev._ev.wigner_6j(100, 100, 0, 100, 100, 0)
        finally:
            formula_ev.cleanup()

    def test_beyond_table_raises_clearly(self):
        formula_ev = FormulaEvaluator(max_two_j=200, backend="serial", verbose=False)
        try:
            with pytest.raises(ValueError, match="exceed the wigxjpf table"):
                formula_ev._ev.wigner_6j(101, 100, 0, 100, 100, 0)
        finally:
            formula_ev.cleanup()
