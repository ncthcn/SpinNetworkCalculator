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
A stand-in Formula for testing src/scan_cache.py and src/parallel_eval.py.

It lives in its own importable module (not inside a test file) because
worker processes started with "spawn" must be able to import its class to
unpickle it.
"""

import math

from src.api import UnitArg


class FakeFormula:
    """
    Duck-typed Formula: value = x + 10*y, with configurable failures.

    fail_on   : x values whose evaluation raises a plain ValueError
                (a "bad point", which must become NaN)
    too_large : x values that raise the wigxjpf table-size error
                (which must be re-raised, never cached)
    calls     : every (x, y) evaluated in THIS process, in order
    """

    def __init__(self, text="fake(x, y)", fail_on=(), too_large=()):
        self._formula_string = text
        self._components = None
        self.fail_on = set(fail_on)
        self.too_large = set(too_large)
        self.calls = []

    def get_args(self):
        return [UnitArg("x", None), UnitArg("y", None)]

    def evaluate_batch(self, args_list, max_two_j=200, backend="auto", log=False):
        out = []
        for args in args_list:
            v = {a.label: a.value for a in args}
            if v["x"] in self.too_large:
                raise ValueError("argument exceeds the table size max_two_j=200")
            if v["x"] in self.fail_on:
                raise ValueError("triangle inequality violated")
            self.calls.append((v["x"], v["y"]))
            value = v["x"] + 10 * v["y"]
            # log=True: log|value| like Formula.evaluate_batch(log=True)
            out.append((math.log(abs(value)) if value else -math.inf) if log else value)
        return out
