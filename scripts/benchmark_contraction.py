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
Time the tensor-contraction evaluator against the compiled nested loop on
the P2 numerator of the delta-classicality scan (runs/delta_classical.tree).

    python scripts/benchmark_contraction.py
    python scripts/benchmark_contraction.py --xs 8 12 16 20 24 32 --old-max 20

Columns: X, old (compiled loop) time, new (contraction) time, speed-up,
relative difference, and the local time exponent of the new path,
log(t_i / t_{i-1}) / log(X_i / X_{i-1}).
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import spin_evaluator as se
from src.api import calculate_probability, load_tree
from src.scan_cache import probability_parts


def scan_point(X, N):
    """x=y=z=X, n=n_p=n_pp=N, x_p=y_p=z_p=X+floor(N*cos(pi/3))."""
    xp = X + math.floor(N * math.cos(math.pi / 3))
    return dict(x=X, y=X, z=X, n=N, n_p=N, n_pp=N, x_p=xp, y_p=xp, z_p=xp)


def timed(fn, *args):
    """(result, seconds) of one call."""
    start = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tree", default="runs/delta_classical.tree")
    parser.add_argument("--xs", type=float, nargs="+", default=[8, 12, 16, 20, 24])
    parser.add_argument(
        "--old-max", type=float, default=20,
        help="skip the (slow) compiled loop above this X",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="N = floor(alpha*X)")
    args = parser.parse_args()

    _, nets = load_tree(args.tree)
    parts = dict(probability_parts(calculate_probability(nets["n1xy"], nets["n2xy"])))
    terms = parts["num"]._terms

    max_x = max(args.xs)
    evaluator = se.FormulaEvaluator(
        max_two_j=int(8 * max_x) + 20, backend="serial", verbose=False
    )
    ev = evaluator._ev

    print(f"{'X':>5} {'N':>4} {'old [s]':>9} {'new [s]':>9} {'speed-up':>9} "
          f"{'rel diff':>9} {'exponent':>9}")
    previous = None
    for X in args.xs:
        N = math.floor(args.alpha * X)
        spins = scan_point(X, N)
        se.CONTRACTION_STATS.update(contracted=0, fallback=0)
        new, t_new = timed(se.evaluate_terms_numeric, terms, spins, ev)
        if se.CONTRACTION_STATS["fallback"]:
            print(f"  warning: X={X} fell back to the nested loop")
        if X <= args.old_max:
            old, t_old = timed(se.evaluate_terms_numeric_compiled, terms, spins, ev)
            rel = abs(new - old) / abs(old) if old else abs(new)
            old_cols = f"{t_old:9.3f} {t_old / t_new:9.1f} {rel:9.1e}"
        else:
            old_cols = f"{'-':>9} {'-':>9} {'-':>9}"
        exponent = "-"
        if previous is not None:
            slope = math.log(t_new / previous[1]) / math.log(X / previous[0])
            exponent = f"{slope:.2f}"
        print(f"{X:5g} {N:4d} {old_cols[:9]} {t_new:9.3f} {old_cols[10:]} "
              f"{exponent:>9}")
        previous = (X, t_new)

    evaluator.cleanup()


if __name__ == "__main__":
    main()
