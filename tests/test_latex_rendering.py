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
Regression tests for src/LaTeX_rendering.py's sign-exponent string building.

WHY THIS FILE EXISTS
--------------------
_sign_coeff_to_exponent_str() had zero test coverage before this file: a
composite edge label (e.g. "-n + x", which arises on reconnected/non-planar
transition graphs -- see Formula.__init__'s note on composite edge labels)
combined with an accumulated coefficient magnitude other than +1 produced a
Python expression string with a missing parenthesis, e.g.
"- 6*-n + x" instead of "- 6*(-n + x)". Python then parsed that as
(-6*-n) + x = 6n + x instead of the intended -6*(-n+x) = 6n - 6x -- a
silent, large, wrong contribution to the sign exponent feeding
(-1)**round(...), which was traced back from a user report of
calculate_probability() returning probabilities > 1.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.LaTeX_rendering import _sign_coeff_to_exponent_str  # noqa: E402
from src.norm_reducer import canonicalise_sign  # noqa: E402


class TestSignExponentCompositeLabels:
    def eval_expr(self, expr, **values):
        return eval(expr, {}, values)

    def test_bare_identifier_with_large_coefficient(self):
        """Sanity check: a plain identifier never needed the fix."""
        expr = _sign_coeff_to_exponent_str([("-6", "n")])
        assert self.eval_expr(expr, n=10) == -60

    def test_composite_label_with_coefficient_magnitude_greater_than_one(self):
        """The bug: a composite label like "-n + x" with an accumulated
        coefficient (here -6, as canonicalise_sign would produce from six
        occurrences of the same label) must still expand to
        coeff * (composite label), not silently drop the parentheses."""
        expr = _sign_coeff_to_exponent_str([("-6", "-n + x")])
        assert "(" in expr, f"composite label should be parenthesised: {expr!r}"
        n, x = 10, 50
        assert self.eval_expr(expr, n=n, x=x) == -6 * (-n + x)

    def test_composite_label_with_coefficient_minus_one(self):
        """Coefficient -1 is a separate code path ("- {val_str}") and was
        equally broken: "- -n + x" parses as -(-n) + x = n + x instead of
        the intended -(-n+x) = n - x."""
        expr = _sign_coeff_to_exponent_str([("-", "-n + x")])
        n, x = 10, 50
        assert self.eval_expr(expr, n=n, x=x) == -1 * (-n + x)

    def test_composite_label_with_positive_coefficient(self):
        expr = _sign_coeff_to_exponent_str([("3", "-n + x")])
        n, x = 10, 50
        assert self.eval_expr(expr, n=n, x=x) == 3 * (-n + x)

    def test_end_to_end_through_canonicalise_sign(self):
        """The same composite label appearing 6 times (as it would from
        six separate 6j-expansion sign factors all touching the same
        edge) accumulates to one coefficient=-6 entry; the merged exponent
        string must still be mathematically correct."""
        args = [("-", "-n + x")] * 6
        merged = canonicalise_sign({"type": "sign", "fixed": {"args": args}})
        expr = _sign_coeff_to_exponent_str(merged["fixed"]["args"])
        n, x = 10, 50
        assert self.eval_expr(expr, n=n, x=x) == -6 * (-n + x)

    def test_multiple_composite_labels_combine_correctly(self):
        expr = _sign_coeff_to_exponent_str(
            [("-2", "-n + x"), ("3", "-m + y"), ("+", "z")]
        )
        n, x, m, y, z = 10, 50, 2, 7, 3
        expected = -2 * (-n + x) + 3 * (-m + y) + z
        assert self.eval_expr(expr, n=n, x=x, m=m, y=y, z=z) == expected
