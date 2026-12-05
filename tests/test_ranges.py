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
Unit tests for F-variable range computation
"""

import math
import unittest
from src.utils import f_range_symbolic, f_range_with_symbolic, is_numeric_label


class TestFRangeSymbolic(unittest.TestCase):
    """Test F-range computation for numeric labels"""

    def test_numeric_simple_case(self):
        """Test F-range for simple numeric case"""
        # F-range for edges (1, 1, 1, 1)
        rng = f_range_symbolic(1, 1, 1, 1)
        self.assertIsNotNone(rng)
        self.assertIn("Fmin", rng)
        self.assertIn("Fmax", rng)
        # F must satisfy: |1-1| ≤ F ≤ 1+1 and |F-1| ≤ 1 ≤ F+1
        # So: 0 ≤ F ≤ 2
        self.assertEqual(rng["Fmin"], 0)
        self.assertEqual(rng["Fmax"], 4)  # 2*2 in 2j notation

    def test_numeric_half_integer(self):
        """Test F-range for half-integer spins"""
        rng = f_range_symbolic(0.5, 0.5, 0.5, 0.5)
        self.assertIsNotNone(rng)
        # Should handle half-integers correctly
        self.assertIsInstance(rng["Fmin"], int)
        self.assertIsInstance(rng["Fmax"], int)

    def test_numeric_parity(self):
        """Test parity computation"""
        rng = f_range_symbolic(1, 1, 1, 1)
        self.assertIsNotNone(rng)
        self.assertIn("parity", rng)
        # Parity should be 0 or 1
        self.assertIn(rng["parity"], [0, 1])


class TestFRangeWithSymbolic(unittest.TestCase):
    """Test F-range computation with symbolic labels"""

    def test_all_numeric(self):
        """Test with all numeric labels"""
        rng = f_range_with_symbolic(1, 1, 1, 1)
        self.assertIsNotNone(rng)
        self.assertFalse(rng.get("symbolic", True))
        # Should use exact range
        self.assertIn("Fmin", rng)
        self.assertIn("Fmax", rng)

    def test_one_symbolic(self):
        """Test with one symbolic label"""
        rng = f_range_with_symbolic("F_1", 1, 1, 1)
        self.assertIsNotNone(rng)
        self.assertTrue(rng.get("symbolic", False))
        # Should compute tighter range based on numeric labels
        self.assertEqual(rng["Fmin"], 0)
        # With improved algorithm, Fmax is computed from numeric labels
        self.assertLessEqual(rng["Fmax"], 40)  # At most conservative

    def test_all_symbolic(self):
        """Test with all symbolic labels"""
        rng = f_range_with_symbolic("F_1", "F_2", "F_3", "F_4")
        self.assertIsNotNone(rng)
        self.assertTrue(rng.get("symbolic", False))
        # Should use range based on default bounds for unknowns
        self.assertEqual(rng["Fmin"], 0)
        # With every label unresolved, no finite Fmax can be proven -- the
        # numeric estimate is honestly unbounded (see
        # utils.get_value_range's docstring). The ACTUAL runtime bound
        # still comes from symbolic_Fmax, checked below; this numeric
        # estimate is only used for early-elimination and nested-range
        # hints, so being unbounded here is correct, not a regression.
        self.assertTrue(math.isinf(rng["Fmax"]))
        self.assertIn("symbolic_Fmax", rng)

    def test_symbolic_dependencies(self):
        """Test tracking of symbolic dependencies"""
        rng = f_range_with_symbolic("F_1", "F_2", 1, 1)
        self.assertIsNotNone(rng)
        self.assertIn("depends_on", rng)
        # Should track which variables it depends on
        depends = rng["depends_on"]
        self.assertIn("F_1", depends)
        self.assertIn("F_2", depends)


class TestIsNumericLabel(unittest.TestCase):
    """Test numeric label detection"""

    def test_integer(self):
        """Test integer detection"""
        self.assertTrue(is_numeric_label(1))
        self.assertTrue(is_numeric_label(0))
        self.assertTrue(is_numeric_label(10))

    def test_float(self):
        """Test float detection"""
        self.assertTrue(is_numeric_label(1.0))
        self.assertTrue(is_numeric_label(0.5))
        self.assertTrue(is_numeric_label(1.5))

    def test_string_number(self):
        """Test string number detection"""
        self.assertTrue(is_numeric_label("1"))
        self.assertTrue(is_numeric_label("0.5"))
        self.assertTrue(is_numeric_label("1.5"))

    def test_symbolic_string(self):
        """Test symbolic string detection"""
        self.assertFalse(is_numeric_label("F_1"))
        self.assertFalse(is_numeric_label("F_2"))
        self.assertFalse(is_numeric_label("variable"))


if __name__ == "__main__":
    unittest.main()
