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
Spin Network Expression Evaluator

This module evaluates canonical spin network expressions numerically using wigxjpf.

EDUCATIONAL OVERVIEW:
====================

1. WHAT WE'RE COMPUTING:
   The norm of a spin network, which is a product of:
   - Wigner 6j symbols (SU(2) recoupling coefficients)
   - Theta symbols
         θ(j,k,l) = (-1)^(j+k+l) × (j+k+l+1)! / [(j+k-l)!(j-k+l)!(-j+k+l)!]
   - Delta symbols
         Δ_j = (-1)^(2j) × (2j+1)
   - Sign factors (-1)^(...)
   - Summations over intermediate spins

   SIGNS: every factor above carries its own sign and keeps it throughout the
   computation -- the signs cancel against one another, so discarding them
   early gives the wrong magnitude. The modulus is a property of the *norm*,
   not of the individual factors, and is therefore applied exactly once at the
   very end, by Formula.evaluate_numeric() in src/api.py, immediately before
   the norm is returned to the caller.

   THETA INSIDE A FORMULA IS A MAGNITUDE: theta_symbol() below returns the
   signed value θ(j,k,l) of a whole theta network, but a {"type": "theta"}
   coefficient inside a formula (and the theta() function of formula
   strings) means the MAGNITUDE |Θ(j,k,l)|^p, for every power p. Two
   reasons:
     - expand_6j_symbolic() (norm_reducer.py) emits Θ^(±1/2) factors that
       stand for square roots of magnitudes; (-1)^(p(j+k+l)) is not a
       meaningful sign for p = ±1/2.
     - canonicalise_terms() merges every Θ(j,k,l) into one factor by adding
       powers, mixing whole thetas (signed) with those square roots
       (unsigned). After merging, the power alone cannot tell how much of
       the sign belongs -- merging used to delete the (-1)^(j+k+l) of whole
       thetas, which made F-sums add terms with the wrong relative sign.
   So every reduction that produces a whole theta also emits an explicit
   (-1)^(j+k+l) sign coefficient (graph_reducer.build_theta_sign_coeff);
   signs merge safely because they add in the exponent.

2. WHY WIGXJPF:
   - Uses prime factorization to avoid overflow
   - Handles half-integer spins (stored as 2*j)
   - Industry standard, extensively tested
   - Much faster than naive implementations

3. OPTIMIZATION STRATEGIES:
   - Pre-initialize tables for maximum j value
   - Cache repeated calculations
   - Vectorize summations where possible
   - Reuse temporary arrays

4. INPUT FORMAT:
   Canonical terms from norm_reducer.py:
   [
       {
           "coeffs": [
               {"type": "sign_value", "value": -1},
               {"type": "theta", "args": (j1, j2, j3), "power": p},
               {"type": "sum", "index": "F_1", "range2": {...}},
               {"type": "delta", "fixed": {"j": "F_1"}, "power": p},
               {"type": "W6j", "args": (...), "power": p},
               ...
           ]
       }
   ]
"""

import pywigxjpf as wig
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import ast
import math
import itertools
from multiprocessing import Pool, cpu_count
import os
import sys
import time
import functools
from functools import lru_cache

# λ(a, b, c): the sign of a vertex flip, for "chirality" coefficients (see
# graph_reducer.build_chirality_coeff).
from .orientation import vertex_phase

# Whole families of 6j symbols by three-term recursion (contraction path).
from .wigner_recursion import sixj_sequences


# Cached factorial for performance optimization
@lru_cache(maxsize=512)
def cached_factorial(n: int) -> int:
    """
    Cached factorial computation for performance.

    For spin networks, j values are typically small (0 to ~20),
    so factorials up to ~60! are needed. Caching gives massive speedup.
    """
    return math.factorial(n)


# The three functions below are cached at MODULE level, not as methods, and
# take only their mathematical arguments (never `self`). Their results
# depend only on those arguments -- theta/delta are pure Python, and a 6j
# value is a pure function of its six 2*j's, independent of which
# evaluator/table computed it (as long as the table covers it, which
# wigner_6j checks before ever reaching the cache). Caching on `self` would
# key every entry to one evaluator instance and keep it alive as long as
# the cache holds a reference to it; caching on the bare arguments instead
# lets identical (j1..j6)/(j,k,l)/(j) lookups hit across every evaluator
# and every summation term that repeats them -- which happens constantly
# across an F-variable sum and across evaluate_batch() calls.
@lru_cache(maxsize=2**20)
def _wig6jj_cached(two_j1, two_j2, two_j3, two_j4, two_j5, two_j6):
    return wig.wig6jj(two_j1, two_j2, two_j3, two_j4, two_j5, two_j6)


@lru_cache(maxsize=2**18)
def _theta_symbol_cached(j1, j2, j3, power):
    # Check triangular inequality - if violated, theta = 0
    if not (abs(j1 - j2) <= j3 <= j1 + j2):
        return (0.0, 0.0)

    # The triangle inequality is necessary but NOT sufficient: the three
    # factorial arguments below (j1+j2-j3, j1-j2+j3, -j1+j2+j3) must be
    # non-negative INTEGERS, which requires j1+j2+j3 itself to be an
    # integer -- e.g. (j1,j2,j3)=(0.5,1.0,1.0) passes the inequality above
    # (sum=2.5) but is not a physically valid triangle. Without this check,
    # `int(...)` below silently TRUNCATES a non-integer factorial argument
    # instead of raising or recognising the triangle as invalid, producing
    # a wrong nonzero value rather than the correct theta=0. This mirrors
    # utils.vertex_satisfies_triangular_conditions's separate integer-sum
    # check on the same underlying rule.
    total = j1 + j2 + j3
    if abs(total - round(total)) > 1e-9:
        return (0.0, 0.0)

    sign_exponent = total * power

    # For large spins, use log-gamma to avoid overflow
    # factorial(~170) starts overflowing Python floats
    max_spin = max(j1, j2, j3)
    if max_spin > 50:
        from scipy.special import gammaln

        log_num = gammaln(j1 + j2 + j3 + 2)
        log_denom = (
            gammaln(j1 + j2 - j3 + 1)
            + gammaln(j1 - j2 + j3 + 1)
            + gammaln(-j1 + j2 + j3 + 1)
        )
        log_theta = log_num - log_denom
        magnitude = math.exp(power * log_theta)
    else:
        numerator = cached_factorial(int(j1 + j2 + j3 + 1))
        denom1 = cached_factorial(int(j1 + j2 - j3))
        denom2 = cached_factorial(int(j1 - j2 + j3))
        denom3 = cached_factorial(int(-j1 + j2 + j3))
        theta_magnitude = numerator / (denom1 * denom2 * denom3)
        magnitude = math.pow(theta_magnitude, power)

    return (sign_exponent, magnitude)


def theta_log_magnitude(j1, j2, j3, power=1.0):
    """
    log(|Θ(j1, j2, j3)|^power), natural log; -inf when Θ = 0.

    Θ = (j1+j2+j3+1)! / ((j1+j2-j3)! (j1-j2+j3)! (-j1+j2+j3)!), so its log
    is a sum of log-factorials: math.lgamma(n + 1) = log(n!), the same
    function as C++'s std::lgamma. Nothing is exponentiated, so this never
    overflows, while |Θ| itself passes float64's 1.8e308 for spins of a
    few hundred. Same admissibility rules as _theta_symbol_cached.
    """
    if not (abs(j1 - j2) <= j3 <= j1 + j2):
        return -math.inf
    total = j1 + j2 + j3
    if abs(total - round(total)) > 1e-9:
        return -math.inf
    return power * (
        math.lgamma(total + 2)
        - math.lgamma(j1 + j2 - j3 + 1)
        - math.lgamma(j1 - j2 + j3 + 1)
        - math.lgamma(-j1 + j2 + j3 + 1)
    )


@lru_cache(maxsize=2**18)
def _delta_symbol_cached(j, power):
    dimension = 2 * j + 1
    sign_exponent = 2 * j * power
    magnitude = math.pow(dimension, power)
    return (sign_exponent, magnitude)


class SpinNetworkEvaluator:
    """
    Evaluates canonical spin network expressions using wigxjpf.

    USAGE:
        evaluator = SpinNetworkEvaluator(max_two_j=200)
        result = evaluator.evaluate(canonical_terms)
        evaluator.cleanup()
    """

    def __init__(
        self,
        max_two_j: int = 200,
        backend: str = "auto",
        n_workers: Optional[int] = None,
        verbose: bool = True,
    ):
        """
        Initialize the evaluator with wigxjpf tables.

        Parameters:
        -----------
        max_two_j : int
            Maximum value of 2*j that will be used. Default 200 (j up to 100).

            WHY 2*j?: Spin can be half-integer
            (e.g., j = 1/2, 3/2, 5/2...). We store as 2*j to use integers:
            - j = 1/2  → 2*j = 1
            - j = 1    → 2*j = 2
            - j = 3/2  → 2*j = 3
            etc.

        backend : str
            Computation backend: 'auto', 'serial', or 'multiprocessing'
            - 'auto'            : resolves to 'serial' (the default). See the
                                  comment in the body for the measurements
                                  behind that choice.
            - 'serial'          : single-threaded.
            - 'multiprocessing' : split the outermost summation across CPU
                                  cores. Only worth it for very large sums
                                  (break-even ~350,000 terms); the evaluator
                                  times a pilot slice and falls back to serial
                                  below that. REQUIRES the calling script to
                                  guard its entry point with
                                  `if __name__ == "__main__":`, because the
                                  'spawn' start method re-imports __main__ in
                                  every worker. Automatically disabled in
                                  notebooks and interactive sessions, where
                                  that re-import cannot work.

        n_workers : int, optional
            Number of parallel workers for multiprocessing backend.
            Defaults to cpu_count() - 1.

        verbose : bool
            Print backend/table messages. Worker processes pass False so a
            parallel run does not emit one banner per core.

        MEMORY USAGE:
            The tables scale as O(max_two_j^2), so be mindful for large j.
            max_two_j=200 uses ~few MB.
            max_two_j=1000 uses ~hundreds of MB.
        """
        self.max_two_j = max_two_j
        self.initialized = False
        self.verbose = verbose
        self.n_workers = n_workers or max(1, cpu_count() - 1)

        def say(msg):
            if verbose:
                print(msg)

        # Backend selection.
        #
        # 'auto' resolves to SERIAL, deliberately. Two measured reasons:
        #
        #   1. Parallelism has a ~1 s fixed cost here (spawning workers and
        #      re-allocating the wigxjpf tables in each). At ~2.6 us per
        #      summation term that is a break-even of roughly 350,000 terms --
        #      more than almost any real formula reaches. Below that, the
        #      "parallel" backend is slower, by up to three orders of
        #      magnitude. Run scripts/benchmark_backends.py to reproduce.
        #
        #   2. On macOS and Windows the 'spawn' start method re-imports the
        #      caller's __main__ inside every worker. A user script without an
        #      `if __name__ == "__main__":` guard therefore RE-RUNS ITSELF once
        #      per worker. Defaulting to that would be a trap.
        #
        # Pass backend='multiprocessing' explicitly for the genuinely large
        # multi-variable summations where it pays off (measured 2.5x at 2.7M
        # terms). Even then the evaluator times a pilot slice first and stays
        # serial unless the work clearly exceeds the startup cost.
        if backend == "auto":
            self.backend = "serial"
            say(
                "Using serial backend "
                "(pass backend='multiprocessing' for very large summations)"
            )
        elif backend == "serial":
            self.backend = "serial"
            say("Using serial backend (single-threaded)")
        else:
            self.backend = backend
            say(f"🚀 Using {backend} backend")

        say(f"Initializing wigxjpf tables for max 2j = {max_two_j}...")

        # Initialize for 6j symbols (wigner_type=6)
        wig.wig_table_init(max_two_j, 6)

        # Allocate temporary calculation arrays
        # These are reused across calculations for efficiency
        wig.wig_temp_init(max_two_j)

        self.initialized = True
        say("✓ Wigxjpf initialized and ready")

    def cleanup(self):
        """
        Free wigxjpf memory. Call this when done with all calculations.

        IMPORTANT: Always call this to avoid memory leaks!
        """
        if self.initialized:
            wig.wig_temp_free()
            wig.wig_table_free()
            self.initialized = False
            if getattr(self, "verbose", True):
                print("✓ Wigxjpf memory freed")

    def __del__(self):
        """Destructor - cleanup if user forgets"""
        self.cleanup()

    @staticmethod
    def convert_to_two_j(value: Any) -> int:
        """
        Convert a spin value to 2*j representation.

        Parameters:
        -----------
        value : float, int, or str
            The spin value, could be:
            - Float: 1.5 → 3 (since 2*1.5 = 3)
            - Int: 2 → 4 (since 2*2 = 4)
            - Str: "F_1" → keep as variable name for later substitution

        Returns:
        --------
        int or str : The 2*j value (or variable name if symbolic)

        EXAMPLES:
            convert_to_two_j(0.5) → 1   (j=1/2)
            convert_to_two_j(1.0) → 2   (j=1)
            convert_to_two_j(2.5) → 5   (j=5/2)
            convert_to_two_j("F_1") → "F_1"  (variable)
        """
        if isinstance(value, str):
            return value  # Keep variables as strings

        # Convert numeric value to 2*j
        two_j = int(round(2 * float(value)))
        return two_j

    def theta_symbol(self, j1, j2, j3, power=1.0):
        """
        Compute θ(j1,j2,j3)^power using the full definition with factorials.

        Parameters:
        -----------
        j1, j2, j3 : numeric values (spin)
        power : float, exponent on the theta symbol

        Returns:
        --------
        tuple (sign_exponent, magnitude) where result = (-1)^sign_exponent * magnitude

        FORMULA:
            θ(j,k,l) = (-1)^(j+k+l) × (j+k+l+1)! / [(j+k-l)!(j-k+l)!(-j+k+l)!]
            θ(j,k,l)^p = (-1)^{p(j+k+l)} × |magnitude|^p

        NUMERICAL STABILITY:
            For large spins (j > 100), uses log-gamma to avoid overflow.
        """
        # Delegate to the module-level cached implementation (see its
        # definition near cached_factorial) -- identical (j1,j2,j3,power)
        # tuples recur constantly across a summation and across
        # evaluate_batch() calls, so this is a straight cache lookup on
        # every repeat instead of redoing the factorial/gammaln work.
        return _theta_symbol_cached(float(j1), float(j2), float(j3), float(power))

    def delta_symbol(self, j, power=1.0):
        """
        Compute Δ_j^power = [(-1)^(2j) × (2j+1)]^power

        Parameters:
        -----------
        j : numeric value or variable
        power : float, exponent

        Returns:
        --------
        tuple (sign_exponent, magnitude) where result = (-1)^sign_exponent * magnitude

        FORMULA:
            Δ_j = (-1)^(2j) × (2j+1)
            Δ_j^p = (-1)^{2jp} × (2j+1)^p

        NUMERICAL STABILITY:
            Simple formula, no overflow issues even for large j.
        """
        return _delta_symbol_cached(float(j), float(power))

    def theta_symbol_vectorized(self, j1_arr, j2_arr, j3_arr, power=1.0):
        """
        Vectorized theta computation for arrays of j values using full
        factorial formula.

        Parameters:
        -----------
        j1_arr, j2_arr, j3_arr : array-like of numeric values
        power : float

        Returns:
        --------
        np.ndarray : Array of theta values

        FORMULA:
            θ(j,k,l) = (-1)^(j+k+l) × (j+k+l+1)! / [(j+k-l)!(j-k+l)!(-j+k+l)!]
        """
        j1_arr = np.asarray(j1_arr, dtype=float)
        j2_arr = np.asarray(j2_arr, dtype=float)
        j3_arr = np.asarray(j3_arr, dtype=float)

        # Check triangular inequality AND integer-sum parity (necessary but
        # not sufficient on its own -- see _theta_symbol_cached's comment
        # on the same check for why both are required).
        total = j1_arr + j2_arr + j3_arr
        valid = (
            (np.abs(j1_arr - j2_arr) <= j3_arr)
            & (j3_arr <= j1_arr + j2_arr)
            & (np.abs(total - np.round(total)) <= 1e-9)
        )

        # Initialize result array
        result = np.zeros_like(j1_arr, dtype=float)

        # Only compute for valid triangles
        if np.any(valid):
            j_valid = j1_arr[valid]
            k_valid = j2_arr[valid]
            l_valid = j3_arr[valid]

            # Calculate sign: (-1)^(j+k+l)
            signs = np.power(-1.0, j_valid + k_valid + l_valid)

            # Calculate factorial terms using log-gamma for numerical stability
            # log(n!) = log(Γ(n+1)) → n! = exp(log(Γ(n+1)))
            # For large arrays, this is MUCH faster than computing
            # factorials individually
            from scipy.special import gammaln

            # log(numerator) = log((j+k+l+1)!)
            log_num = gammaln(j_valid + k_valid + l_valid + 2)

            # log(denominator) = log((j+k-l)!) + log((j-k+l)!) + log((-j+k+l)!)
            log_denom = (
                gammaln(j_valid + k_valid - l_valid + 1)
                + gammaln(j_valid - k_valid + l_valid + 1)
                + gammaln(-j_valid + k_valid + l_valid + 1)
            )

            # θ(j,k,l) = sign × exp(log_num - log_denom)
            theta_values = signs * np.exp(log_num - log_denom)

            # Apply power
            result[valid] = np.power(theta_values, power)

        return result

    def delta_symbol_vectorized(self, j_arr, power=1.0):
        """
        Vectorized delta computation for arrays of j values.

        Parameters:
        -----------
        j_arr : array-like of numeric values
        power : float

        Returns:
        --------
        np.ndarray : Array of delta values

        FORMULA:
            Δ_j = (-1)^(2j) × (2j+1)
            Δ_j^p = [(-1)^(2j) × (2j+1)]^p

        NUMERICAL STABILITY:
            Simple formula, no overflow issues.
        """
        j_arr = np.asarray(j_arr, dtype=float)
        dimensions = 2 * j_arr + 1
        signs = np.power(-1.0, 2 * j_arr)

        # Δ_j = (-1)^(2j) × (2j+1)
        delta_values = signs * dimensions

        # Apply power
        return np.power(delta_values, power)

    def wigner_6j(self, j1, j2, j3, j4, j5, j6, power=1.0):
        """
        Compute Wigner 6j symbol using wigxjpf.

        NOTATION: {j1 j2 j3}
                  {j4 j5 j6}

        TRIANGLE CONDITIONS: Must satisfy 4 triangle inequalities:
        - (j1, j2, j3) form a triangle
        - (j4, j5, j3) form a triangle
        - (j1, j5, j6) form a triangle
        - (j4, j2, j6) form a triangle

        Parameters:
        -----------
        j1-j6 : numeric spin values
        power : float, exponent on the 6j symbol

        Returns:
        --------
        float : The numerical value (0 if triangle conditions fail)

        COMPUTATIONAL NOTE:
            wigxjpf returns 0 automatically if triangle conditions aren't met.
            No need to check explicitly.
        """
        two_js = (
            self.convert_to_two_j(j1),
            self.convert_to_two_j(j2),
            self.convert_to_two_j(j3),
            self.convert_to_two_j(j4),
            self.convert_to_two_j(j5),
            self.convert_to_two_j(j6),
        )

        # wigxjpf's tables only cover 2*j up to self.max_two_j (set at
        # construction). Calling wig6jj beyond that is undefined behaviour
        # in the C library -- it does NOT raise, so without this check a
        # spin exceeding the table would silently return a wrong number
        # instead of a clear, actionable error.
        too_large = [tj for tj in two_js if tj > self.max_two_j]
        if too_large:
            raise ValueError(
                f"wigner_6j argument(s) {too_large} (2*j) exceed the "
                f"wigxjpf table size max_two_j={self.max_two_j}. "
                f"Recreate the evaluator/Formula.evaluate_numeric(...) with "
                f"a larger max_two_j (it must cover not just your input "
                f"spins but the largest intermediate/recoupled spin, which "
                f"can be as large as the sum of two adjacent input spins)."
            )

        # Call wigxjpf's 6j function (cached: see _wig6jj_cached above)
        # Arguments are all 2*j values (integers)
        value = _wig6jj_cached(*two_js)

        # Apply power if needed
        if power != 1.0:
            value = math.pow(value, power)

        return value

    def evaluate_term(self, term: Dict[str, Any]) -> float:
        """
        Evaluate a single canonical term.

        A term is a product of coefficients, some of which may be inside summations.

        Parameters:
        -----------
        term : dict with key "coeffs" containing list of coefficient dicts

        Returns:
        --------
        float : The numerical value of the term

        ALGORITHM:
        1. Extract summation variables and their ranges
        2. Separate coefficients into "before sum" and "inside sum"
        3. Compute pre-factors (constants, independent coefficients)
        4. Loop over summation indices
        5. For each sum value, compute product of dependent coefficients
        6. Accumulate the sum
        7. Multiply by pre-factors

        EXAMPLE STRUCTURE:
            -1 × θ(1,2,3) × θ(4,5,6) × ∑_{F=2..5} [Δ_F × {1 2 F; 3 4 5}_W]

            Pre-factors: -1 × θ(1,2,3) × θ(4,5,6)
            Sum over F from 2 to 5 of: Δ_F × {1 2 F; 3 4 5}
        """
        coeffs = term.get("coeffs", [])

        # Step 1: Extract summation information
        sum_vars = {}  # {variable_name: (min_value, max_value)}

        for c in coeffs:
            if isinstance(c, dict) and c.get("type") == "sum":
                var = c.get("index", "f")
                range_info = c.get("range2", {})

                # Extract min and max (stored as 2*j)
                min_two_j = range_info.get("Fmin", 0)
                max_two_j = range_info.get("Fmax", 0)

                # Convert back to j values
                min_j = min_two_j // 2
                max_j = max_two_j // 2

                sum_vars[var] = (min_j, max_j)
                print(f"  Summation: {var} from {min_j} to {max_j}")

        # Step 2: Evaluate constant pre-factors (coefficients not in sum)
        # Track sign exponents and magnitudes separately to avoid complex numbers
        pre_sign_exponent = 0.0
        pre_magnitude = 1.0

        for c in coeffs:
            if not isinstance(c, dict):
                continue

            typ = c.get("type")

            # Skip summations (already processed)
            if typ == "sum":
                continue

            # Check if this coefficient depends on sum variables
            depends_on_sum = self._depends_on_sum_var(c, sum_vars.keys())

            if not depends_on_sum:
                # Evaluate immediately and add to pre-factor
                result = self._evaluate_coefficient(c, {})
                # Handle (sign_exponent, magnitude) tuple
                if isinstance(result, tuple):
                    sign_exp, mag = result
                    pre_sign_exponent += sign_exp
                    pre_magnitude *= mag
                else:
                    pre_magnitude *= result

        # Step 3: If no summations, we're done
        if not sum_vars:
            # Combine sign and magnitude
            total_sign = (-1.0) ** int(round(pre_sign_exponent))
            return total_sign * pre_magnitude

        # Step 4: Perform summation (supports N variables)
        print(f"  Computing summation over {len(sum_vars)} variable(s)...")

        # Choose evaluation method based on backend and summation size
        if self.backend == "serial":
            sum_result = self._evaluate_sum_serial(coeffs, sum_vars)
        elif self.backend == "multiprocessing":
            sum_result = self._evaluate_sum_parallel(coeffs, sum_vars)
        else:
            # Fallback to serial
            sum_result = self._evaluate_sum_serial(coeffs, sum_vars)

        # Step 5: Combine pre-factor and sum
        # Pre-factor sign is computed here, sum already has sign resolved inside
        pre_sign = (-1.0) ** int(round(pre_sign_exponent))
        total = pre_sign * pre_magnitude * sum_result
        return total

    def _evaluate_sum_serial(self, coeffs, sum_vars):
        """
        Serial evaluation of N-variable summation.

        Uses itertools.product to generate all combinations of sum indices.
        """
        # Create list of (var_name, range) tuples
        var_names = list(sum_vars.keys())
        ranges = [range(min_val, max_val + 1) for min_val, max_val in sum_vars.values()]

        # Calculate total iterations for progress
        total_iters = 1
        for min_val, max_val in sum_vars.values():
            total_iters *= max_val - min_val + 1

        print(f"    Total iterations: {total_iters:,}")

        sum_result = 0.0
        count = 0

        # Generate all combinations using itertools.product
        for sum_values in itertools.product(*ranges):
            # Create substitution dict {var_name: value}
            substitutions = dict(zip(var_names, sum_values))

            # Evaluate all coefficients that depend on sum variables
            # Track sign exponents and magnitudes separately
            term_sign_exponent = 0.0
            term_magnitude = 1.0

            for c in coeffs:
                if not isinstance(c, dict):
                    continue

                typ = c.get("type")
                if typ == "sum":
                    continue

                depends_on_sum = self._depends_on_sum_var(c, sum_vars.keys())

                if depends_on_sum:
                    result = self._evaluate_coefficient(c, substitutions)
                    # Handle (sign_exponent, magnitude) tuple
                    if isinstance(result, tuple):
                        sign_exp, mag = result
                        term_sign_exponent += sign_exp
                        term_magnitude *= mag
                    else:
                        term_magnitude *= result

            # Combine sign and magnitude for this term
            # The total sign exponent should be an integer (spin network rule)
            term_sign = (-1.0) ** int(round(term_sign_exponent))
            term_value = term_sign * term_magnitude

            sum_result += term_value
            count += 1

            # Progress reporting for large sums
            if total_iters > 1000 and count % max(1, total_iters // 10) == 0:
                print(
                    f"    Progress: {count:,}/{total_iters:,} "
                    f"({100*count/total_iters:.1f}%)"
                )

        return sum_result

    def _evaluate_sum_parallel(self, coeffs, sum_vars):
        """
        Parallel evaluation of N-variable summation using multiprocessing.

        Chunks the summation space and evaluates chunks in parallel.
        """
        # Create list of (var_name, range) tuples
        var_names = list(sum_vars.keys())
        ranges = [range(min_val, max_val + 1) for min_val, max_val in sum_vars.values()]

        # Generate all combinations
        all_combinations = list(itertools.product(*ranges))
        total_iters = len(all_combinations)

        print(f"    Total iterations: {total_iters:,}")
        print(f"    Using {self.n_workers} parallel workers")

        # Chunk the combinations for parallel processing
        chunk_size = max(
            1, total_iters // (self.n_workers * 4)
        )  # 4x workers for load balancing
        chunks = [
            all_combinations[i : i + chunk_size]
            for i in range(0, total_iters, chunk_size)
        ]

        print(f"    Split into {len(chunks)} chunks of ~{chunk_size} iterations each")

        # The chunk worker MUST be a module-level function, not a closure.
        # This code previously defined evaluate_chunk() inline and handed it to
        # Pool.map; nested functions cannot be pickled, so it raised as soon as
        # it was reached. It went unnoticed because 'auto' used to select the
        # JAX backend, which silently fell back to the serial path (JAX has
        # since been removed entirely: it cannot trace the wigxjpf C library).
        if not _multiprocessing_is_usable():
            print("    Multiprocessing unavailable in this context; using serial.")
            return self._evaluate_sum_serial(coeffs, sum_vars)

        tasks = [
            (coeffs, sum_vars, var_names, chunk, self.max_two_j) for chunk in chunks
        ]
        try:
            with Pool(
                processes=min(self.n_workers, len(chunks)),
                initializer=_parallel_worker_init,
                initargs=(self.max_two_j,),
            ) as pool:
                chunk_results = pool.map(_legacy_worker_evaluate_chunk, tasks)
        except Exception as exc:
            # Never fail the calculation because parallelism is unavailable.
            print(f"    Parallel evaluation unavailable ({exc}); using serial.")
            return self._evaluate_sum_serial(coeffs, sum_vars)

        sum_result = sum(chunk_results)
        return sum_result

    def _depends_on_sum_var(self, coeff: Dict, sum_var_names: set) -> bool:
        """Check if a coefficient depends on any summation variable."""
        # Check in args
        args = coeff.get("args", ())
        for arg in args:
            if isinstance(arg, str) and arg in sum_var_names:
                return True

        # Check in fixed dict (including nested structures for sign coefficients)
        fixed = coeff.get("fixed", {})
        for val in fixed.values():
            if isinstance(val, str) and val in sum_var_names:
                return True
            elif isinstance(val, (list, tuple)):
                # For sign coefficients: {"args": [('-', 'F_1'), ('+', 'F_2'), ...]}
                for item in val:
                    if isinstance(item, (list, tuple)):
                        # Each item is (sign, value) tuple
                        for sub_item in item:
                            if isinstance(sub_item, str) and sub_item in sum_var_names:
                                return True
                    elif isinstance(item, str) and item in sum_var_names:
                        return True

        return False

    def _evaluate_coefficient(
        self, coeff: Dict, substitutions: Dict[str, int]
    ) -> float:
        """
        Evaluate a single coefficient with variable substitutions.

        Parameters:
        -----------
        coeff : dict describing the coefficient
        substitutions : dict mapping variable names to numeric values

        Returns:
        --------
        float : The numerical value
        """
        typ = coeff.get("type")

        if typ == "sign_value":
            # Return (0, value) tuple - no sign exponent
            return (0.0, float(coeff.get("value", 1)))

        elif typ == "theta":
            args = coeff.get("args", ())
            power = coeff.get("power", 1)

            # Substitute variables
            j1, j2, j3 = args
            j1 = substitutions.get(j1, j1) if isinstance(j1, str) else j1
            j2 = substitutions.get(j2, j2) if isinstance(j2, str) else j2
            j3 = substitutions.get(j3, j3) if isinstance(j3, str) else j3

            # A formula's theta coefficient is the magnitude |Θ|^power: its
            # sign, when it has one, is a separate sign coefficient (see the
            # module docstring). Hence sign exponent 0.
            _sign_exp, magnitude = self.theta_symbol(j1, j2, j3, power)
            return (0.0, magnitude)

        elif typ == "chirality":
            # λ(a, b, c) = ±1, the sign of a vertex flip (ribbon_reducer.py).
            fixed = coeff.get("fixed", {})
            labels = [fixed.get(k) for k in ("a", "b", "c")]
            labels = [
                substitutions.get(x, x) if isinstance(x, str) else x for x in labels
            ]
            return (0.0, vertex_phase(*(float(x) for x in labels)))

        elif typ == "delta":
            fixed = coeff.get("fixed", {})
            j = fixed.get("j")
            power = coeff.get("power", 1)

            # Substitute variable
            j = substitutions.get(j, j) if isinstance(j, str) else j

            # Returns (sign_exponent, magnitude) tuple
            return self.delta_symbol(j, power)

        elif typ == "W6j":
            args = coeff.get("args", ())
            power = coeff.get("power", 1)

            # Substitute variables
            j_vals = []
            for j in args:
                j_val = substitutions.get(j, j) if isinstance(j, str) else j
                j_vals.append(j_val)

            # W6j has no sign factor, return (0, value) tuple
            return (0.0, self.wigner_6j(*j_vals, power=power))

        elif typ == "sign":
            # Handle (-1)^{sum of terms}
            # Format: {"type": "sign", "fixed": {"args": [(sign, value), ...]}}
            fixed = coeff.get("fixed", {})
            args = fixed.get("args", [])

            # Compute the exponent
            exponent = 0
            for sgn, val in args:
                # Substitute symbolic variables
                val_subst = substitutions.get(val, val) if isinstance(val, str) else val

                # Apply sign (sgn can be '+', '-', or None which means '+')
                if sgn == "-":
                    exponent -= val_subst
                else:  # '+' or None
                    exponent += val_subst

            # Return (sign_exponent, 1.0) tuple - magnitude is 1
            return (exponent, 1.0)

        else:
            print(f"Warning: Unknown coefficient type '{typ}'")
            return (0.0, 1.0)

    def evaluate(self, canonical_terms: List[Dict]) -> float:
        """
        Evaluate a list of canonical terms (usually just one term).

        Parameters:
        -----------
        canonical_terms : list of term dicts from canonicalise_terms()

        Returns:
        --------
        float : The numerical value of the spin network norm

        USAGE:
            from norm_reducer import canonicalise_terms
            canon_terms = canonicalise_terms(clean_terms)
            result = evaluator.evaluate(canon_terms)
        """
        if not self.initialized:
            raise RuntimeError("Evaluator not initialized. Create new instance.")

        print("\n" + "=" * 70)
        print("EVALUATING SPIN NETWORK EXPRESSION")
        print("=" * 70)

        total_result = 0.0

        for i, term in enumerate(canonical_terms):
            print(f"\nEvaluating term {i + 1}/{len(canonical_terms)}...")
            term_value = self.evaluate_term(term)
            print(f"  Term value: {term_value:.10e}")
            total_result += term_value

        # Take absolute value since spin network norms are positive by definition
        # (sign conventions in the calculation can produce negative values)
        final_result = abs(total_result)

        # Round to nearest integer (spin network norms are integers)
        rounded_result = round(final_result)

        print("\n" + "=" * 70)
        print(f"FINAL RESULT: {rounded_result}")
        print(f"(Raw value before rounding: {final_result:.15e})")
        # Handle complex results (take absolute value)
        if isinstance(total_result, complex):
            print(f"(Note: Raw result was complex {total_result}, took absolute value)")
        elif total_result < 0:
            print(f"(Note: Raw result was {total_result:.15e}, took absolute value)")
        print("=" * 70)

        return rounded_result


# ============================================================================
# FORMULA EVALUATOR
# ============================================================================

# ---------------------------------------------------------------------------
# Multiprocessing workers
# ---------------------------------------------------------------------------
#
# These MUST live at module level. The previous implementation passed a nested
# closure to Pool.map, which is unpicklable and therefore could never have run
# on macOS (spawn start method). Module-level functions pickle by qualified
# name, so they work under both fork and spawn.
#
# Each worker process builds its own FormulaEvaluator once, in the Pool
# initializer, because allocating the wigxjpf tables is the expensive part and
# must not be repeated per task.

_WORKER_EVALUATOR: Optional["FormulaEvaluator"] = None


def _multiprocessing_is_usable() -> bool:
    """
    Is it safe to start a worker Pool in this process?

    On macOS (and Windows) Python's default start method is 'spawn', which
    re-imports the parent's __main__ module inside every child. That works for
    a normal script, but NOT when __main__ cannot be re-imported:

      * an interactive interpreter or a heredoc  (__main__.__file__ is absent
        or the literal '<stdin>')
      * a Jupyter notebook

    In those contexts each child fails to import __main__ and the Pool retries
    forever -- the process hangs rather than raising, so a try/except around
    Pool() cannot save us. This is the "multiprocessing freezes in Jupyter"
    problem noted in PARALLEL_ACCELERATION.md.

    We therefore check up front and fall back to serial evaluation, which is
    always correct, just slower.
    """
    try:
        import multiprocessing as _mp

        if _mp.get_start_method(allow_none=False) == "fork":
            # fork copies the parent wholesale; no re-import, always safe here.
            return True
    except Exception:
        return False

    main_module = sys.modules.get("__main__")
    main_file = getattr(main_module, "__file__", None)
    if not main_file:
        return False  # notebook / interactive / stdin
    try:
        return os.path.isfile(main_file)
    except Exception:
        return False


def _parallel_worker_init(max_two_j: int) -> None:
    """Pool initializer: build this process's evaluator exactly once."""
    global _WORKER_EVALUATOR
    _WORKER_EVALUATOR = FormulaEvaluator(
        max_two_j=max_two_j, backend="serial", verbose=False
    )


def _parallel_worker_evaluate_chunk(task) -> float:
    """Evaluate one sub-range of the outermost summation."""
    formula, variables, _max_two_j, chunk = task
    return _WORKER_EVALUATOR._evaluate_here(formula, variables, outer_chunk=chunk)


def _parallel_worker_evaluate_variables(task) -> float:
    """Evaluate the whole formula for one set of variable bindings."""
    formula, variables = task
    return _WORKER_EVALUATOR._evaluate_here(formula, variables)


def _legacy_worker_evaluate_chunk(task) -> float:
    """
    Evaluate one chunk of the Cartesian summation product for the legacy
    canonical-term path (SpinNetworkEvaluator.evaluate), used by scripts/.

    Replaces the unpicklable closure that made the multiprocessing backend
    unusable. All arguments are plain dicts/lists/tuples, so they pickle under
    both the fork and spawn start methods.
    """
    coeffs, sum_vars, var_names, chunk, _max_two_j = task
    ev = _WORKER_EVALUATOR._ev
    sum_var_names = set(sum_vars.keys())

    chunk_sum = 0.0
    for sum_values in chunk:
        substitutions = dict(zip(var_names, sum_values))

        # Sign exponents and magnitudes are tracked separately so that the
        # (-1)^... factors combine exactly instead of through repeated
        # floating-point multiplication.
        term_sign_exponent = 0.0
        term_magnitude = 1.0
        for c in coeffs:
            if not isinstance(c, dict) or c.get("type") == "sum":
                continue
            if not ev._depends_on_sum_var(c, sum_var_names):
                continue
            result = ev._evaluate_coefficient(c, substitutions)
            if isinstance(result, tuple):
                sign_exp, mag = result
                term_sign_exponent += sign_exp
                term_magnitude *= mag
            else:
                term_magnitude *= result

        chunk_sum += ((-1.0) ** int(round(term_sign_exponent))) * term_magnitude
    return chunk_sum


def _sanitize_primes(formula: str) -> str:
    """Replace prime notation in variable names with _p, skipping string literals.

    e.g. z' -> z_p, n'' -> n_p_p, but 'F_2' string literals are untouched.
    """
    result = []
    i = 0
    n = len(formula)
    while i < n:
        c = formula[i]
        if c in ('"', "'"):
            prev_is_word = bool(result) and (result[-1].isalnum() or result[-1] == "_")
            if prev_is_word:
                # Prime suffix on a variable name
                j = i
                while j < n and formula[j] == "'":
                    j += 1
                result.append("_p" * (j - i))
                i = j
            else:
                # String literal: copy until matching closing delimiter
                delim = c
                result.append(c)
                i += 1
                while i < n:
                    result.append(formula[i])
                    if formula[i] == delim:
                        i += 1
                        break
                    i += 1
        else:
            result.append(c)
            i += 1
    return "".join(result)


# -----------------------------------------------------------------------
# Terms-based fast path
# -----------------------------------------------------------------------
#
# WHY THIS EXISTS: FormulaEvaluator.evaluate() (below) works by building one
# big Python EXPRESSION STRING (terms_to_formula_string) with a Sum(...) for
# every F-variable nested inside the next, then eval()-ing it. That nesting
# is a chain of Python closures: for N summed F-variables each ranging over
# ~R values, the innermost closure body runs R^N times, and *every* factor
# that appears there -- even one that only actually depends on the
# OUTERMOST F-variable -- gets recomputed on all R^N combinations, because
# the string-building step (terms_to_formula_string) only sorts factors
# into "depends on some sum variable" vs "depends on none"; it does not
# distinguish *which* sum variable(s) a factor depends on.
#
# The functions below instead work directly from Formula._terms (the
# typed coefficient-dict list norm_reducer.canonicalise_terms() produces,
# before it is ever flattened into a string) and evaluate each canonical
# term by SUMMATION FACTORING / VARIABLE ELIMINATION: a coefficient is
# multiplied in at the level of the LAST (innermost, by F-move order)
# summed variable it actually references, not necessarily the innermost
# variable of the whole term. A 6j symbol touching only F_1 in a term
# summed over F_1 and F_2 is then computed once per F_1 value (R times)
# instead of once per (F_1, F_2) pair (R^2 times) -- and if that factor
# happens to be zero (a violated triangle inequality), the entire F_2
# sub-sum for that F_1 is skipped rather than evaluated and discarded.
#
# This is only available when Formula._terms is not None, i.e. not for a
# Formula loaded from a saved .txt file (see Formula.load(): the text
# format stores only the already-flattened expression string, so a loaded
# Formula falls back to FormulaEvaluator.evaluate() as before -- still
# correct, just without this speedup). Re-saving from a Formula that still
# has its terms (via .save(..., "txt") right after evaluate_symbolic())
# does not change this: the terms are simply not part of the .txt format.
#
# See Formula.evaluate_numeric()/evaluate_batch() in api.py for where this
# is selected over the string path.


def _sum_var_names_referenced(coeff, sum_var_names):
    """
    Return the SET of sum_var_names that coefficient `coeff` references.

    This mirrors LaTeX_rendering._coeff_depends_on_vars() /
    norm_reducer.canonicalise_terms.contains_summed_var(), which both only
    ask a yes/no question ("does this touch ANY summed variable?"). Here we
    need the full set, because a coefficient must be multiplied in at the
    level of the LAST summed variable it depends on -- not simply "inside
    the sum" or "outside the sum".
    """
    var_set = set(sum_var_names)
    found = set()

    def scan(val):
        if isinstance(val, str):
            if val in var_set:
                found.add(val)
        elif isinstance(val, (list, tuple)):
            for item in val:
                scan(item)

    for a in coeff.get("args", ()):
        scan(a)
    for v in coeff.get("fixed", {}).values():
        scan(v)

    return found


def _resolve_arg(val, bound):
    """Resolve one coefficient argument (a number, or a variable name
    string, or a live sympy expression) to a float using the current
    bindings (free network arguments plus any already-bound outer summed
    variables)."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        key = _sanitize_primes(val)
        if key in bound:
            return bound[key]
        # Not a bare identifier already in `bound`: fall through to the
        # expression path below, in case it's a compound string.
    # A composite edge label (e.g. "a - n" on a reconnected/non-planar
    # transition graph -- see Formula.__init__'s note on composite edge
    # labels) arrives here either as that Python-source STRING or as a
    # live, still-symbolic sympy expression object -- either way str()
    # recovers exactly the source terms_to_formula_string would have
    # embedded verbatim into the whole-formula string, so eval()-ing it
    # against `bound` reproduces the same substitution the old
    # whole-formula eval() did, just for one argument instead of the
    # entire formula.
    try:
        return float(eval(_sanitize_primes(str(val)), {"__builtins__": {}}, bound))
    except Exception as e:
        raise ValueError(
            f"Unbound variable or unresolvable expression '{val}' while "
            f"evaluating a spin network formula. Assign it via "
            f"Formula.set_args(...) or pass it to "
            f"evaluate_numeric()/evaluate_batch()."
        ) from e


def _coeff_numeric_value(coeff, bound, ev):
    """
    Compute one canonical coefficient's SIGNED numeric value directly --
    the terms-based-path equivalent of LaTeX_rendering._coeff_to_formula_str
    followed by eval(), but without ever building or parsing a string.

    `ev` is a SpinNetworkEvaluator (already table-initialised); `bound`
    maps every variable name this coefficient could reference (free
    network arguments and, for an "after-sum" coefficient, the currently
    bound outer F-variables) to its numeric spin value.
    """
    typ = coeff.get("type")

    if typ == "sign_value":
        return float(coeff.get("value", 1))

    if typ == "sign":
        exponent = 0.0
        for coeff_str, val in coeff.get("fixed", {}).get("args", []):
            if coeff_str == "-":
                factor = -1.0
            elif coeff_str in ("+", None):
                factor = 1.0
            else:
                try:
                    factor = float(coeff_str)
                except (TypeError, ValueError):
                    factor = 1.0
            exponent += factor * _resolve_arg(val, bound)
        return (-1.0) ** round(exponent)

    if typ == "theta":
        # Magnitude only: a whole theta's (-1)^(a+b+c) is carried by its own
        # sign coefficient (see the module docstring).
        a, b, c = coeff.get("args", ())
        power = coeff.get("power", 1)
        _sign_exp, mag = ev.theta_symbol(
            _resolve_arg(a, bound),
            _resolve_arg(b, bound),
            _resolve_arg(c, bound),
            power,
        )
        return mag

    if typ == "delta":
        fixed = coeff.get("fixed", {})
        j = fixed.get("j", fixed.get("J"))
        power = coeff.get("power", 1)
        sign_exp, mag = ev.delta_symbol(_resolve_arg(j, bound), power)
        return ((-1.0) ** int(round(sign_exp))) * mag

    if typ == "W6j":
        args = coeff.get("args", ())
        if not args:
            fixed = coeff.get("fixed", {})
            args = (
                fixed.get("a", fixed.get("A")),
                fixed.get("b", fixed.get("B")),
                fixed.get("e", fixed.get("E")),
                fixed.get("c", fixed.get("C")),
                fixed.get("d", fixed.get("D")),
                fixed.get("f", fixed.get("F")),
            )
        power = coeff.get("power", 1)
        resolved = [_resolve_arg(a, bound) for a in args]
        return ev.wigner_6j(*resolved, power)

    if typ == "chirality":
        # λ(a, b, c) = ±1, the sign of a vertex flip (ribbon_reducer.py).
        fixed = coeff.get("fixed", {})
        return vertex_phase(
            _resolve_arg(fixed.get("a"), bound),
            _resolve_arg(fixed.get("b"), bound),
            _resolve_arg(fixed.get("c"), bound),
        )

    # Unknown/no-op coefficient type: contributes a factor of 1, matching
    # _coeff_to_formula_str's fallback.
    return 1.0


def _resolve_sum_range(range_info, bound):
    """Return (lo, hi) in ordinary spin units for one F-variable's Sum,
    given the currently bound outer variables -- the numeric equivalent of
    the (fmin_expr, fmax_expr) strings terms_to_formula_string builds."""
    if (
        range_info.get("symbolic")
        and "symbolic_Fmin" in range_info
        and "symbolic_Fmax" in range_info
    ):
        ns = {"__builtins__": {}, "abs": abs, "max": max, "min": min}
        lo = float(eval(_sanitize_primes(range_info["symbolic_Fmin"]), ns, bound))
        hi = float(eval(_sanitize_primes(range_info["symbolic_Fmax"]), ns, bound))
    else:
        lo = range_info.get("Fmin", 0) / 2.0
        hi = range_info.get("Fmax", 0) / 2.0
    return lo, hi


def _sum_over(level, sum_vars, ready_at, invariant_suffix, bound, ev):
    """
    Recursively sum sum_vars[level:], multiplying in each coefficient in
    ready_at[level] exactly when its summed variable becomes bound.

    `bound` is mutated in place as we descend (bound[name] = v) and shared
    across the whole recursive walk: this is safe because the walk is
    depth-first and single-threaded, so a variable's binding is always
    exactly "the value of the branch we are currently inside" -- the same
    guarantee a closure capturing its loop variable gave in the old
    nested-Sum() string, just via a dict instead of nested functions.

    invariant_suffix[level] is True when NOTHING from level+1 onward (no
    coefficient, no later range) references sum_vars[level]'s name -- i.e.
    the entire level+1.. sub-sum's VALUE cannot change as this level's
    loop advances. Two completely independent F-moves in different parts
    of a large graph are exactly this case: without this, the inner
    sub-sum would be recomputed in full for every value of the outer
    variable (still cheap per call thanks to the wig6jj/theta/delta
    caches, but still R times the Python-level loop overhead for no
    reason). With it, the inner sub-sum is computed once and reused.
    """
    name, range_info = sum_vars[level]
    lo, hi = _resolve_sum_range(range_info, bound)
    has_inner = level + 1 < len(sum_vars)
    cache_this_level = has_inner and invariant_suffix[level]
    cached_inner = None
    inner_cached = False

    total = 0.0
    v = lo
    while v <= hi + 1e-9:
        bound[name] = v
        factor = 1.0
        for coeff in ready_at[level]:
            factor *= _coeff_numeric_value(coeff, bound, ev)
        # A zero factor here makes the whole branch zero regardless of the
        # remaining (possibly much larger) inner sum -- skip computing it.
        if factor != 0.0:
            if has_inner:
                if cache_this_level and inner_cached:
                    inner = cached_inner
                else:
                    inner = _sum_over(
                        level + 1, sum_vars, ready_at, invariant_suffix, bound, ev
                    )
                    if cache_this_level:
                        cached_inner, inner_cached = inner, True
                factor *= inner
            total += factor
        v += 1.0
    return total


def _eval_term_numeric(coeffs, bound, ev):
    """Evaluate one canonical term (a list of coefficient dicts) to a
    signed float, factoring out every coefficient that does not depend on
    the innermost summed variable it could otherwise be trapped under."""
    sum_vars = []  # [(name, range_info), ...] in F-move (declaration) order
    other_coeffs = []
    for c in coeffs:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "sum":
            sum_vars.append((c["index"], c.get("range2", {})))
        else:
            other_coeffs.append(c)

    sum_var_names = [name for name, _ in sum_vars]

    const_factor = 1.0
    dependent = []  # (coeff, set of sum-var names it references)
    for c in other_coeffs:
        refs = _sum_var_names_referenced(c, sum_var_names)
        if refs:
            dependent.append((c, refs))
        else:
            const_factor *= _coeff_numeric_value(c, bound, ev)

    if not sum_vars:
        return const_factor

    # ready_at[k]: coefficients whose full dependency set becomes bound
    # exactly when sum_vars[k] is bound (i.e. sum_vars[k] is the LAST -- by
    # declaration order -- variable any of them reference). Declaration
    # order matches F-move order, which is also the only order in which a
    # later variable's range can validly reference an earlier one, so this
    # is always well-defined.
    ready_at = [[] for _ in sum_vars]
    last_index_of = {}
    for coeff, refs in dependent:
        last_index = max(sum_var_names.index(r) for r in refs)
        ready_at[last_index].append(coeff)
        last_index_of[id(coeff)] = last_index

    # invariant_suffix[level]: does ANYTHING placed after this level (a
    # coefficient in ready_at[level+1:], or a later range's depends_on)
    # reference sum_var_names[level]? This relies on range depends_on
    # lists being an accurate, direct account of what a range expression
    # references -- true here because utils.f_range_with_symbolic and
    # utils.merge_f_ranges always build depends_on and the matching
    # symbolic_Fmin/Fmax expression together, from the same labels.
    n = len(sum_vars)
    invariant_suffix = [False] * n
    for level in range(n):
        name = sum_var_names[level]
        used_later = any(
            name in refs and last_index_of[id(coeff)] > level
            for coeff, refs in dependent
        )
        if not used_later:
            used_later = any(
                name in sum_vars[later][1].get("depends_on", [])
                for later in range(level + 1, n)
            )
        invariant_suffix[level] = not used_later

    return const_factor * _sum_over(0, sum_vars, ready_at, invariant_suffix, bound, ev)


# -----------------------------------------------------------------------
# Compiled terms path ("compile once, run many")
# -----------------------------------------------------------------------
#
# WHY: profiling a real 6-F-variable norm (X = 8) showed 96% of the run time
# inside _resolve_arg(): for EVERY argument of EVERY coefficient at EVERY
# iteration of the summation it rebuilt the string of a sympy expression
# (str(val)), sanitised it and eval()-ed it. The 6j symbols themselves --
# the actual physics -- were about 1% (only ~5,000 distinct symbols for
# ~85,000 evaluations, all cached).
#
# The summation ALGORITHM below is unchanged and performs the same floating-
# point operations in the same order, so results are bit-for-bit identical
# to the reference implementation above (the tests assert exact equality).
# What changes is that each argument is turned into a ready-to-run function
# ONCE per term (_compile_arg), and a term's whole summation structure --
# which coefficient is multiplied in at which level, which sub-sums are
# invariant, the compiled ranges -- is built ONCE (_TermPlan) and then
# reused for every grid point.
#
# C++ analogy: parsing an expression string inside the inner loop versus
# parsing it once into a lambda before the loop.

_ARG_GLOBALS = {"__builtins__": {}}
_RANGE_GLOBALS = {"__builtins__": {}, "abs": abs, "max": max, "min": min}


def _unresolvable(val, exc):
    """The error _resolve_arg raises for an argument it cannot evaluate."""
    return ValueError(
        f"Unbound variable or unresolvable expression '{val}' while "
        f"evaluating a spin network formula. Assign it via "
        f"Formula.set_args(...) or pass it to "
        f"evaluate_numeric()/evaluate_batch()."
    )


def _compile_arg(val):
    """
    Return resolve(bound) -> float, equivalent to _resolve_arg(val, bound)
    but with the parsing done once, here.

    Same three cases as _resolve_arg: a number (constant), a string that is
    directly a key of `bound` (dict lookup), or an expression (compiled to a
    code object; sympy objects are converted to source text ONCE).
    """
    if isinstance(val, (int, float)):
        const = float(val)
        return lambda bound: const

    key = _sanitize_primes(val) if isinstance(val, str) else None
    source = _sanitize_primes(str(val))
    try:
        code = compile(source, "<spin-arg>", "eval")
    except SyntaxError:
        code = None  # evaluation will raise the usual ValueError below

    def evaluate_expression(bound):
        try:
            return float(eval(code, _ARG_GLOBALS, bound))
        except Exception as exc:
            raise _unresolvable(val, exc) from exc

    if key is None:
        return evaluate_expression

    def resolve(bound):
        # A string may itself be a variable name (including a composite
        # label such as "a - n" registered as ONE variable): look it up
        # first, exactly like _resolve_arg does.
        if key in bound:
            return bound[key]
        return evaluate_expression(bound)

    return resolve


def _compile_range(range_info):
    """Return range(bound) -> (lo, hi), equivalent to _resolve_sum_range."""
    if (
        range_info.get("symbolic")
        and "symbolic_Fmin" in range_info
        and "symbolic_Fmax" in range_info
    ):
        lo_code = compile(
            _sanitize_primes(range_info["symbolic_Fmin"]), "<spin-range>", "eval"
        )
        hi_code = compile(
            _sanitize_primes(range_info["symbolic_Fmax"]), "<spin-range>", "eval"
        )

        def symbolic_range(bound):
            return (
                float(eval(lo_code, _RANGE_GLOBALS, bound)),
                float(eval(hi_code, _RANGE_GLOBALS, bound)),
            )

        return symbolic_range

    lo = range_info.get("Fmin", 0) / 2.0
    hi = range_info.get("Fmax", 0) / 2.0
    return lambda bound: (lo, hi)


def _compile_coeff(coeff):
    """
    Return value(bound, ev) -> float, equivalent to
    _coeff_numeric_value(coeff, bound, ev) with every argument pre-compiled.

    A coefficient that cannot be compiled (malformed record) falls back to
    the reference function, which then raises its usual error -- and only
    if that coefficient is actually reached, as before.
    """
    typ = coeff.get("type")
    try:
        if typ == "sign_value":
            const = float(coeff.get("value", 1))
            return lambda bound, ev: const

        if typ == "sign":
            parts = []
            for coeff_str, val in coeff.get("fixed", {}).get("args", []):
                if coeff_str == "-":
                    factor = -1.0
                elif coeff_str in ("+", None):
                    factor = 1.0
                else:
                    try:
                        factor = float(coeff_str)
                    except (TypeError, ValueError):
                        factor = 1.0
                parts.append((factor, _compile_arg(val)))

            def sign_value(bound, ev):
                exponent = 0.0
                for factor, resolve in parts:
                    exponent += factor * resolve(bound)
                return (-1.0) ** round(exponent)

            return sign_value

        if typ == "theta":
            a, b, c = coeff.get("args", ())
            ra, rb, rc = _compile_arg(a), _compile_arg(b), _compile_arg(c)
            power = coeff.get("power", 1)

            def theta_value(bound, ev):
                # Magnitude only: the sign lives in its own sign coefficient.
                return ev.theta_symbol(ra(bound), rb(bound), rc(bound), power)[1]

            return theta_value

        if typ == "delta":
            fixed = coeff.get("fixed", {})
            rj = _compile_arg(fixed.get("j", fixed.get("J")))
            power = coeff.get("power", 1)

            def delta_value(bound, ev):
                sign_exp, mag = ev.delta_symbol(rj(bound), power)
                return ((-1.0) ** int(round(sign_exp))) * mag

            return delta_value

        if typ == "W6j":
            args = coeff.get("args", ())
            if not args:
                fixed = coeff.get("fixed", {})
                args = (
                    fixed.get("a", fixed.get("A")),
                    fixed.get("b", fixed.get("B")),
                    fixed.get("e", fixed.get("E")),
                    fixed.get("c", fixed.get("C")),
                    fixed.get("d", fixed.get("D")),
                    fixed.get("f", fixed.get("F")),
                )
            resolvers = [_compile_arg(a) for a in args]
            power = coeff.get("power", 1)

            def w6j_value(bound, ev):
                return ev.wigner_6j(*[r(bound) for r in resolvers], power)

            return w6j_value

        if typ == "chirality":
            fixed = coeff.get("fixed", {})
            ra = _compile_arg(fixed.get("a"))
            rb = _compile_arg(fixed.get("b"))
            rc = _compile_arg(fixed.get("c"))
            return lambda bound, ev: vertex_phase(ra(bound), rb(bound), rc(bound))

        return lambda bound, ev: 1.0  # unknown type: factor of 1, as in the reference
    except Exception:
        return lambda bound, ev: _coeff_numeric_value(coeff, bound, ev)


def _compile_coeff_log(coeff):
    """
    Like _compile_coeff, but the compiled function returns (sign, log|value|)
    instead of the value: sign in {-1.0, 0.0, 1.0}, natural log, -inf for 0.

    Only a theta can overflow by itself (a delta is ±(2j+1), |6j| <= 1, a
    sign or chirality is ±1), so only a theta has a real log formula
    (theta_log_magnitude). Every other factor is computed as a float and
    its log taken. A theta is still computed as a float first while that
    fits, so a log-space result differs from the float one only by the
    rounding of log/exp (~1e-13 relative), never by a different formula.
    """
    value_fn = _compile_coeff(coeff)
    theta_args = None
    if isinstance(coeff, dict) and coeff.get("type") == "theta":
        a, b, c = coeff.get("args", ())
        theta_args = (_compile_arg(a), _compile_arg(b), _compile_arg(c))
        power = coeff.get("power", 1)

    def log_value(bound, ev):
        try:
            value = value_fn(bound, ev)
        except OverflowError:  # math.exp / math.pow raise, they never give inf
            value = math.inf
        if theta_args is not None and (value == 0.0 or not math.isfinite(value)):
            # A theta outside float64: too large (inf / OverflowError) or,
            # with a negative power, so small that math.exp returned 0.0
            # WITHOUT raising (underflow). Its log from log-factorials;
            # only an inadmissible theta (log = -inf) is a true zero. The
            # magnitude is positive (theta() carries no sign).
            ra, rb, rc = theta_args
            log_abs = theta_log_magnitude(ra(bound), rb(bound), rc(bound), power)
            return (0.0, -math.inf) if log_abs == -math.inf else (1.0, log_abs)
        if value == 0.0:
            return 0.0, -math.inf
        return math.copysign(1.0, value), math.log(abs(value))

    return log_value


class _TermPlan:
    """
    The evaluation recipe of ONE canonical term, built once and reused for
    every grid point (see the section comment above). It mirrors
    _eval_term_numeric / _sum_over exactly: same grouping of coefficients by
    the last summed variable they reference, same invariant-suffix reuse,
    same loop, same floating-point operation order.
    """

    __slots__ = (
        "names", "ranges", "const_fns", "const_coeffs", "ready_at", "invariant_suffix",
    )

    def __init__(self, coeffs):
        sum_vars = []
        other_coeffs = []
        for c in coeffs:
            if not isinstance(c, dict):
                continue
            if c.get("type") == "sum":
                sum_vars.append((c["index"], c.get("range2", {})))
            else:
                other_coeffs.append(c)

        self.names = [name for name, _ in sum_vars]
        self.ranges = [_compile_range(info) for _, info in sum_vars]

        self.const_fns = []
        # The coefficient dicts behind const_fns, same order: the log-space
        # prefactor (_ContractionPlan.evaluate_log) recompiles them.
        self.const_coeffs = []
        dependent = []  # (coeff, set of sum-var names it references)
        for c in other_coeffs:
            refs = _sum_var_names_referenced(c, self.names)
            if refs:
                dependent.append((c, refs))
            else:
                self.const_fns.append(_compile_coeff(c))
                self.const_coeffs.append(c)

        n = len(sum_vars)
        self.ready_at = [[] for _ in range(n)]
        last_index_of = {}
        for coeff, refs in dependent:
            last_index = max(self.names.index(r) for r in refs)
            self.ready_at[last_index].append(_compile_coeff(coeff))
            last_index_of[id(coeff)] = last_index

        self.invariant_suffix = [False] * n
        for level in range(n):
            name = self.names[level]
            used_later = any(
                name in refs and last_index_of[id(coeff)] > level
                for coeff, refs in dependent
            )
            if not used_later:
                used_later = any(
                    name in sum_vars[later][1].get("depends_on", [])
                    for later in range(level + 1, n)
                )
            self.invariant_suffix[level] = not used_later

    def evaluate(self, bound, ev):
        """Signed value of the term; `bound` is mutated (F values)."""
        const_factor = 1.0
        for fn in self.const_fns:
            const_factor *= fn(bound, ev)
        if not self.names:
            return const_factor
        # A zero prefactor (e.g. a violated triangle inequality) makes the
        # whole term zero: skip the entire summation.
        if const_factor == 0.0:
            return 0.0
        return const_factor * self._sum(0, bound, ev)

    def _sum(self, level, bound, ev):
        """Sum over names[level:]; see _sum_over for the invariants."""
        name = self.names[level]
        lo, hi = self.ranges[level](bound)
        fns = self.ready_at[level]
        has_inner = level + 1 < len(self.names)
        cache_this_level = has_inner and self.invariant_suffix[level]
        cached_inner = None
        inner_cached = False

        total = 0.0
        v = lo
        limit = hi + 1e-9
        while v <= limit:
            bound[name] = v
            factor = 1.0
            for fn in fns:
                factor *= fn(bound, ev)
            if factor != 0.0:
                if has_inner:
                    if cache_this_level and inner_cached:
                        inner = cached_inner
                    else:
                        inner = self._sum(level + 1, bound, ev)
                        if cache_this_level:
                            cached_inner, inner_cached = inner, True
                    factor *= inner
                total += factor
            v += 1.0
        return total


# Plans are keyed by id(term); the entry keeps a reference to the term, so
# the id cannot be recycled for a different object while it is cached (and
# the `is` check below guards against it anyway). Bounded, so a long session
# that builds thousands of formulas cannot grow it without limit.
_PLAN_CACHE: Dict[int, tuple] = {}
_PLAN_CACHE_MAX = 512


def _plan_for(term):
    """The cached _TermPlan of a canonical term (built on first use)."""
    entry = _PLAN_CACHE.get(id(term))
    if entry is not None and entry[0] is term:
        return entry[1]
    plan = _TermPlan(term.get("coeffs", []))
    if len(_PLAN_CACHE) >= _PLAN_CACHE_MAX:
        _PLAN_CACHE.clear()
    _PLAN_CACHE[id(term)] = (term, plan)
    return plan


# -----------------------------------------------------------------------
# Tensor-contraction path (variable elimination on numpy tables)
# -----------------------------------------------------------------------
#
# WHY: _TermPlan above is a nested loop. For the 6-variable P2 norm of the
# delta-classicality scan it visits ~R^6 points (R = size of one F range,
# ~N..2N), which gives the measured ~X^4.6 cost. But no single factor of
# that term references more than 4 of the 6 variables. Writing the term as
#
#     sum_{F_a..F_f}  T1[F_a,F_c] * T2[F_b] * ... * Tk[F_c,F_d,F_e,F_f]
#
# where every factor T is a numpy ARRAY (one axis per F it references), the
# sum can be done one variable at a time: multiply only the tables that
# contain that variable, sum its axis out, and put the smaller result back.
# This is "variable elimination" (Bayesian networks) or "tensor network
# contraction" (physics); np.einsum does each step. With a good order the
# largest intermediate table has 4 axes, so the cost is ~R^4 instead of R^6.
#
# The ranges of the F-variables become 0/1 "indicator" tables, so the set of
# summed values is exactly the reference's. The sign coefficient
# (-1)^round(sum c_i F_i + const) is split into one +-1 vector per variable.
# Only the summation ORDER changes, so results agree with the reference to
# rounding (~1e-15 relative), not bit-for-bit.
#
# Anything unexpected (a table above the size cap, a non-finite result, a
# range whose parity varies, a malformed coefficient, an evaluation error on
# a configuration the loop would never visit) falls back to _TermPlan, which
# is always correct -- and raises the usual error if the problem is real.

# Largest table (number of entries) a contraction step may create before we
# fall back to the nested loop. 5e7 float64 entries = 400 MB.
_CONTRACTION_MAX_ENTRIES = 50_000_000

# Above the cap the contraction is SLICED (see choose_slices): one smaller
# contraction per value of the sliced variables. More slices than this and
# we give up and fall back to the nested loop (the per-slice Python
# overhead would dominate).
_CONTRACTION_MAX_SLICES = 100_000

# How often each path ran; read by tests and scripts/benchmark_contraction.py
# to check that the fast path was really taken (a silent fallback would
# still give correct numbers, only slowly).
CONTRACTION_STATS = {
    "contracted": 0,
    "fallback": 0,
    "sliced": 0,  # contracted terms that needed slicing (counted in contracted too)
    "recursion_tables": 0,  # 6j tables filled by recursion
    "recursion_rejected": 0,  # ... rejected by the spot check (exact path)
}

# 6j tables by recursion (src/wigner_recursion.py) only from this many
# entries and this many values along the recursion axis: below that, the
# exact wigxjpf path is as fast and needs no checking.
_RECURSION_MIN_ENTRIES = 10_000
_RECURSION_MIN_LENGTH = 8
# Entries of each recursive table compared with wigxjpf.
_RECURSION_CHECKS = 64


def _sixj_permutation(p):
    """
    Index permutation bringing argument p of {a0 a1 a2; a3 a4 a5} to the
    first position without changing the 6j value. Two symmetries are used:
    permuting the columns, and swapping the upper and lower entries in TWO
    columns at once. Example: p = 4 (lower row, column 1) -> swap rows in
    columns 1 and 2, then put column 1 first: (4, 5, 0, 1, 2, 3).
    """
    col, lower = p % 3, p >= 3
    upper, below = [0, 1, 2], [3, 4, 5]
    if lower:
        other = (col + 1) % 3
        for c in (col, other):
            upper[c], below[c] = below[c], upper[c]
    order = [col] + [c for c in range(3) if c != col]
    return [upper[c] for c in order] + [below[c] for c in order]


class _ContractionFallback(Exception):
    """Internal signal: this term/point must use the nested loop instead."""


def _vmax(*args):
    """max() that works element-wise on numpy arrays (any number of args)."""
    return functools.reduce(np.maximum, args)


def _vmin(*args):
    """min() that works element-wise on numpy arrays (any number of args)."""
    return functools.reduce(np.minimum, args)


# Range strings use abs/max/min. Python's abs() already works on arrays; the
# built-in max/min do not (they compare whole arrays), hence _vmax/_vmin.
_ARRAY_RANGE_GLOBALS = {"__builtins__": {}, "abs": abs, "max": _vmax, "min": _vmin}


def elimination_order(scopes, sizes):
    """
    Greedy order in which to sum out the variables of a factor product.

    Parameters
    ----------
    scopes : list of sets
        The variables each factor (table) references.
    sizes : dict
        Number of values of every variable to eliminate. Its iteration order
        breaks ties, so the result is deterministic.

    Returns
    -------
    (order, peak) : (list of str, int)
        `order` lists every key of `sizes` once. `peak` is the number of
        entries of the largest table touched while eliminating in that order
        (the product of the sizes of the union of the merged scopes).

    At each step it picks the variable whose elimination touches the
    SMALLEST table ("min-size" heuristic; with equal domain sizes this is
    the classic min-degree rule). Finding the truly optimal order is
    NP-hard, but for a handful of variables greedy is what everyone uses.
    Cost: O(V^2 * F) for V variables and F factors -- negligible here.
    """
    scopes = [frozenset(s) for s in scopes]
    remaining = list(sizes)
    order, peak = [], 1
    while remaining:
        best, best_cost, best_union = None, None, None
        for var in remaining:
            union = frozenset().union(*(s for s in scopes if var in s))
            cost = math.prod(sizes.get(v, 1) for v in union | {var})
            if best_cost is None or cost < best_cost:
                best, best_cost, best_union = var, cost, union
        order.append(best)
        peak = max(peak, best_cost)
        remaining.remove(best)
        # The tables containing `best` are merged into ONE table over the
        # union of their scopes, minus the variable just summed out.
        scopes = [s for s in scopes if best not in s] + [best_union - {best}]
    return order, peak


def maximal_scopes(scopes):
    """
    The scopes not contained in another one, each once, as frozensets.

    Dropping a scope s contained in another scope t changes no elimination
    step: whenever a summed variable is in s it is also in t, so the union
    of the merged tables is the same, and after the merge t's table still
    contains what is left of s. elimination_order() and elimination_work()
    therefore give the same result on fewer sets (a 6j expansion alone
    brings four theta scopes inside the W6j scope).
    """
    # Largest first, so a kept set is never a subset of a later one; ties
    # sorted by content so the output order is fixed.
    unique = sorted(set(map(frozenset, scopes)), key=lambda s: (-len(s), sorted(s)))
    kept = []
    for s in unique:
        if not any(s <= k for k in kept):  # <= on sets: "is a subset of"
            kept.append(s)
    return kept


def elimination_work(scopes, sizes):
    """
    Number of table entries built when every variable of `sizes` is summed
    out in the order elimination_order() picks.

    Summing out v merges all tables containing v into ONE table over the
    union of their scopes; that table has prod(sizes) entries over
    union | {v}. The total over all steps models the time of the
    contraction (the peak returned by elimination_order models its memory).
    Used to compare equivalent formulas (reduction_order.py,
    cheapest_terms()); O(V^2 * F) like elimination_order.

    Parameters
    ----------
    scopes : list of sets
        The variables each factor references.
    sizes : dict
        Number of values of every variable to eliminate.

    Returns
    -------
    int
        0 when `sizes` is empty.
    """
    scopes = maximal_scopes(scopes)
    order, _peak = elimination_order(scopes, sizes)
    work = 0
    for var in order:
        touching = [s for s in scopes if var in s]
        union = frozenset().union(*touching) | {var}
        work += math.prod(sizes.get(v, 1) for v in union)
        # The merged table no longer has var: it was summed out.
        scopes = [s for s in scopes if var not in s] + [union - {var}]
    return work


def choose_slices(scopes, sizes, cap):
    """
    Variables to SLICE so that the contraction's peak table fits in `cap`.

    Slicing a variable v means: instead of summing over v inside the
    contraction, loop over its values outside it and contract once per
    value (with v's domain reduced to that single value), then add the
    results. Inside each slice v has size 1, so every table containing v
    shrinks by the factor sizes[v]; the total work stays about the same,
    only the memory drops. (This is the standard memory/time trade-off of
    tensor-network contraction.)

    Parameters
    ----------
    scopes : list of sets
        The variables each factor references (as for elimination_order).
    sizes : dict
        Number of values of every variable.
    cap : int
        Largest table (entries) the contraction may create.

    Returns
    -------
    list of str
        The variables to slice, in the order they were picked; [] when
        elimination_order(scopes, sizes) already fits in `cap`. Slicing
        every variable gives peak 1, so any cap >= 1 can be met.

    Greedy, one variable per step while the peak is above `cap`:
      * if slicing some variable alone brings the peak under `cap`, take
        the one with the FEWEST values (fewest slices);
      * otherwise take the one whose slicing gives the smallest peak.
    Fewest slices rather than smallest peak: on ‖n0‖ of the 4-end network
    at X = 18, slicing F_3 (27 values) instead of F_13 (51) is 1.5x faster,
    same value. (Slicing is not even a cost there: unsliced, the 1.2e7-entry
    6j table takes 2x longer than 27 slices of it -- smaller tables stay in
    the CPU cache.)
    Each candidate costs one elimination_order call, O(V^2 * F); V
    candidates per step, at most V steps: O(V^4 * F) in the worst case,
    a few ms for the 15 F-variables of the 4-end norms.
    """
    sizes = dict(sizes)  # local copy: sliced variables get size 1
    sliced = []
    peak = elimination_order(scopes, sizes)[1]
    while peak > cap:
        # Only variables with > 1 value: slicing a size-1 variable changes
        # nothing (and a sliced variable already has size 1).
        # {**sizes, v: 1} is a new dict with one entry overridden.
        peaks = {
            v: elimination_order(scopes, {**sizes, v: 1})[1]
            for v in sizes
            if sizes[v] > 1
        }
        if not peaks:
            break  # every variable has size 1: peak 1, so cap < 1
        fits = [v for v, p in peaks.items() if p <= cap]
        if fits:
            best = min(fits, key=sizes.get)  # ties: first in `sizes`
        else:
            best = min(peaks, key=peaks.get)
        sliced.append(best)
        sizes[best] = 1
        peak = peaks[best]
    return sliced


def _compile_arg_array(val):
    """
    Like _compile_arg, but the result may be a numpy array: F-variables are
    bound to arrays, and the (linear) argument expressions then broadcast.
    Returns (resolve(bound), referenced_names).
    """
    if isinstance(val, (int, float)):
        const = float(val)
        return (lambda bound: const), frozenset()
    key = _sanitize_primes(val) if isinstance(val, str) else None
    code = compile(_sanitize_primes(str(val)), "<spin-arg>", "eval")
    names = frozenset(code.co_names) | ({key} if key is not None else set())

    def resolve(bound):
        if key is not None and key in bound:
            return bound[key]
        return eval(code, _ARG_GLOBALS, bound)

    return resolve, names


def _sign_parts(coeff):
    """The (factor, argument) pairs of a "sign" coefficient, parsed exactly
    as _coeff_numeric_value does."""
    parts = []
    for coeff_str, val in coeff.get("fixed", {}).get("args", []):
        if coeff_str == "-":
            factor = -1.0
        elif coeff_str in ("+", None):
            factor = 1.0
        else:
            try:
                factor = float(coeff_str)
            except (TypeError, ValueError):
                factor = 1.0
        parts.append((factor, val))
    return parts


def _triangle_ok(a, b, c):
    """Element-wise triangle rule on 2j integer arrays: |a-b| <= c <= a+b and
    a+b+c even (i.e. j_a + j_b + j_c an integer)."""
    return (np.abs(a - b) <= c) & (c <= a + b) & ((a + b + c) % 2 == 0)


class _W6jFunction:
    """
    Scalar 6j^power (same as ev.wigner_6j) plus a vectorised shortcut for
    whole tables: rows violating a triangle rule are 0 without any call.
    Most entries of a 4-axis table are such rows, so this matters.
    """

    def __init__(self, power):
        self.power = power
        # [(argument position, table axis)] usable for recursion; set by
        # _ContractionPlan._prepare (empty: always the exact path).
        self.candidates = []

    def __call__(self, ev, *js):
        return ev.wigner_6j(*js, self.power)

    def recursive_table(self, ev, two_j):
        """
        6j^power of a whole table by recursion along one F axis
        (src/wigner_recursion.py), or None to use the exact path instead.

        `two_j` has shape table_shape + (6,): the six 2j arguments of every
        entry. Along the chosen axis only argument p changes (it IS that F);
        every other position of the table is one sequence. 64 random entries
        are compared with wigxjpf; any disagreement above 1e-10 (relative
        to the sequence's largest value) rejects the whole table.
        """
        shape = two_j.shape[:-1]
        p, axis = max(self.candidates, key=lambda c: shape[c[1]])
        R = shape[axis]
        if R < _RECURSION_MIN_LENGTH:
            return None
        # Put argument p in position j1 (a 6j symmetry: same value), then the
        # recursion axis last but one: shape (S, R, 6), S = sequences.
        seq = np.moveaxis(two_j[..., _sixj_permutation(p)], axis, -2)
        seq_shape = seq.shape[:-2]
        seq = seq.reshape(-1, R, 6)
        if not (seq[:, :, 1:] == seq[:, :1, 1:]).all():
            return None  # another argument also changes along this axis
        if seq.max(initial=0) > ev.max_two_j:
            return None  # the exact path raises the explanatory error
        tj1 = seq[0, :, 0]  # the F values, same for every sequence
        tj2, tj3, tl1, tl2, tl3 = seq[:, 0, 1:].T

        # The allowed j1 of each sequence: triangles (j1, j2, j3) and
        # (j1, l2, l3); the triangles without j1 must hold as well.
        lo = np.maximum(np.abs(tj2 - tj3), np.abs(tl2 - tl3))
        hi = np.minimum(tj2 + tj3, tl2 + tl3)
        ok = (
            (lo <= hi)
            & ((tj2 + tj3 + tl2 + tl3) % 2 == 0)
            & _triangle_ok(tl1, tj2, tl3)
            & _triangle_ok(tl1, tl2, tj3)
        )
        length = np.where(ok, (hi - lo) // 2 + 1, 0)

        def exact(rows):
            return np.array(
                [_wig6jj_cached(*r) for r in rows.tolist()], dtype=float
            )

        with np.errstate(all="ignore"):
            values = sixj_sequences(lo, length, tj2, tj3, tl1, tl2, tl3, exact)
        if not np.isfinite(values).all():
            CONTRACTION_STATS["recursion_rejected"] += 1
            return None

        # Scatter onto the table's F values: k = (2 F - 2 j1min) / 2.
        offset = tj1[None, :] - lo[:, None]
        k = offset // 2
        hit = (offset >= 0) & (offset % 2 == 0) & (k < length[:, None])
        rows = np.arange(len(lo))[:, None]
        if values.shape[1]:
            # Clip so every index is legal; `hit` masks the clipped ones.
            safe_k = np.clip(k, 0, values.shape[1] - 1)
            table = np.where(hit, values[rows, safe_k], 0.0)
        else:
            table = np.zeros((len(lo), R))

        # Spot check against wigxjpf (fixed seed: reproducible).
        rng = np.random.default_rng(0)
        s = rng.integers(0, len(lo), _RECURSION_CHECKS)
        r = rng.integers(0, R, _RECURSION_CHECKS)
        truth = exact(seq[s, r])
        top = np.abs(values).max(axis=1, initial=0.0)[s]
        if (np.abs(table[s, r] - truth) > 1e-10 * (top + np.abs(truth))).any():
            CONTRACTION_STATS["recursion_rejected"] += 1
            return None

        CONTRACTION_STATS["recursion_tables"] += 1
        table = np.moveaxis(table.reshape(seq_shape + (R,)), -1, axis)
        if self.power != 1:
            table = np.power(table, self.power)
        return table

    def table(self, ev, two_j):
        """6j^power of every row of the (n, 6) integer 2j array `two_j`."""
        j1, j2, j3, j4, j5, j6 = two_j.T
        ok = (
            _triangle_ok(j1, j2, j3)
            & _triangle_ok(j4, j5, j3)
            & _triangle_ok(j1, j5, j6)
            & _triangle_ok(j4, j2, j6)
        )
        out = np.zeros(len(two_j))
        if not ok.any():
            return out
        rows = two_j[ok]
        if rows.max() > ev.max_two_j:
            # Let the scalar path raise its usual, explanatory error (the
            # caller falls back to the loop, which raises only if reached).
            raise _ContractionFallback
        distinct, inverse = _unique_rows(rows)
        values = np.array(
            [_wig6jj_cached(*row) for row in distinct.tolist()], dtype=float
        )
        if self.power != 1:
            values = np.power(values, self.power)
        out[ok] = values[inverse]
        return out


def _unique_rows(rows):
    """
    np.unique(rows, axis=0, return_inverse=True) for small non-negative
    integer rows, done by packing each row into ONE int64 key (a mixed-radix
    number, like the digits of a number in base `base`). Sorting a 1-D int
    array is several times faster than sorting rows. Falls back to the row
    version if the key would not fit in 63 bits.
    """
    lo = rows.min(axis=0)
    base = int((rows.max(axis=0) - lo).max()) + 1
    if base ** rows.shape[1] >= 2**62:
        distinct, inverse = np.unique(rows, axis=0, return_inverse=True)
        return distinct, inverse.reshape(-1)
    shifted = rows - lo
    key = np.zeros(len(rows), dtype=np.int64)
    for col in range(rows.shape[1]):
        key = key * base + shifted[:, col]
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return rows[first], inverse.reshape(-1)


def _scalar_coeff_function(coeff):
    """
    (argument values, scalar function) for one non-sign coefficient type.
    The scalar function takes (ev, *floats) and returns the factor's value,
    using the SAME evaluator calls as _coeff_numeric_value. Returns None for
    an unknown type (a factor of 1, as in the reference).
    """
    typ = coeff.get("type")
    power = coeff.get("power", 1)
    if typ == "theta":
        return list(coeff.get("args", ())), (
            lambda ev, a, b, c: ev.theta_symbol(a, b, c, power)[1]
        )
    if typ == "delta":
        fixed = coeff.get("fixed", {})

        def delta_value(ev, j):
            sign_exp, mag = ev.delta_symbol(j, power)
            return ((-1.0) ** int(round(sign_exp))) * mag

        return [fixed.get("j", fixed.get("J"))], delta_value
    if typ == "W6j":
        args = coeff.get("args", ())
        if not args:
            fixed = coeff.get("fixed", {})
            args = tuple(
                fixed.get(k, fixed.get(k.upper()))
                for k in ("a", "b", "e", "c", "d", "f")
            )
        w6j = _W6jFunction(power)
        return list(args), w6j
    if typ == "chirality":
        fixed = coeff.get("fixed", {})
        args = [fixed.get("a"), fixed.get("b"), fixed.get("c")]
        return args, (lambda ev, a, b, c: vertex_phase(a, b, c))
    return None


class _ContractionPlan:
    """
    Everything about one canonical term that does not depend on the spin
    values, prepared once: compiled ranges, and for every coefficient that
    references an F-variable, its scope and how to fill its table. The
    spin-dependent work (domains, tables, contraction) is in evaluate().

    `self.loop` is the term's _TermPlan: it provides the constant prefactor
    and is the fallback. `self.ok` is False when the term has a shape the
    contraction does not handle; evaluate() then always uses the loop.
    """

    def __init__(self, coeffs, loop_plan):
        self.loop = loop_plan
        self.names = list(loop_plan.names)
        self.ok = True
        try:
            self._prepare(coeffs)
        except Exception:
            self.ok = False

    def _prepare(self, coeffs):
        names = self.names
        index = {name: i for i, name in enumerate(names)}

        # Ranges: (lo_code, hi_code, scope) or constant (lo, hi).
        self.ranges = []
        for c in coeffs:
            if not (isinstance(c, dict) and c.get("type") == "sum"):
                continue
            info = c.get("range2", {})
            if (
                info.get("symbolic")
                and "symbolic_Fmin" in info
                and "symbolic_Fmax" in info
            ):
                lo = compile(_sanitize_primes(info["symbolic_Fmin"]), "<r>", "eval")
                hi = compile(_sanitize_primes(info["symbolic_Fmax"]), "<r>", "eval")
                refs = set(lo.co_names) | set(hi.co_names)
                scope = sorted((n for n in refs if n in index), key=index.get)
                # A range may only reference variables declared BEFORE it
                # (they are what the nested loop has bound at that point).
                if any(index[n] >= len(self.ranges) for n in scope):
                    raise _ContractionFallback
                self.ranges.append(("symbolic", lo, hi, scope))
            else:
                lo = info.get("Fmin", 0) / 2.0
                hi = info.get("Fmax", 0) / 2.0
                self.ranges.append(("constant", lo, hi, []))

        # Factors that reference F-variables (the others are in loop.const_fns).
        self.factors = []  # (scope, arg resolvers, scalar fn)
        self.signs = []  # (const parts, {F name: summed integer factor})
        for c in coeffs:
            if not isinstance(c, dict) or c.get("type") == "sum":
                continue
            refs = _sum_var_names_referenced(c, names)
            if c.get("type") == "sign":
                const_parts, per_var = [], {}
                for factor, val in _sign_parts(c):
                    resolve, used = _compile_arg_array(val)
                    used_f = used & index.keys()
                    if not used_f:
                        const_parts.append((factor, resolve))
                    elif isinstance(val, str) and _sanitize_primes(val) in index:
                        name = _sanitize_primes(val)
                        per_var[name] = per_var.get(name, 0.0) + factor
                    else:
                        raise _ContractionFallback  # F inside an expression
                if per_var:
                    self.signs.append((const_parts, per_var))
                elif refs:
                    raise _ContractionFallback
                continue
            if not refs:
                continue  # constant: handled by the loop plan's const_fns
            spec = _scalar_coeff_function(c)
            if spec is None:
                continue  # unknown type: factor 1
            args, fn = spec
            resolvers, used = [], set()
            for a in args:
                resolve, names_in_arg = _compile_arg_array(a)
                resolvers.append(resolve)
                used |= names_in_arg & index.keys()
            if not used <= refs:
                # An F hidden inside an expression: the reference would
                # treat this coefficient differently; do not guess.
                raise _ContractionFallback
            scope = sorted(refs, key=index.get)
            if isinstance(fn, _W6jFunction):
                # Arguments that are a bare F appearing ONCE in the symbol:
                # the 6j can be computed along that F's axis by recursion.
                bare = [
                    _sanitize_primes(a) if isinstance(a, str) else None
                    for a in args
                ]
                fn.candidates = [
                    (p, scope.index(name))
                    for p, name in enumerate(bare)
                    if name in index and bare.count(name) == 1
                ]
            self.factors.append((scope, resolvers, fn))

    # -- per spin point ---------------------------------------------------

    def evaluate(self, bound, ev):
        """Signed value of the term, like _TermPlan.evaluate(bound, ev)."""
        loop = self.loop
        const_factor = 1.0
        try:
            for fn in loop.const_fns:
                const_factor *= fn(bound, ev)
        except OverflowError:
            const_factor = math.inf
        if const_factor == 0.0 or not math.isfinite(const_factor):
            # Either a true zero (violated triangle inequality) or the
            # prefactor left float64: past 1.8e308 (big thetas), or below
            # 1e-308 (a big theta to a negative power underflows to 0.0
            # silently), although the term itself may fit: the sum is
            # usually tiny. Redo the product in log space, which tells the
            # two apart, and exponentiate once at the end.
            sign, log_abs = self.evaluate_log(bound, ev)
            try:
                return sign * math.exp(log_abs)
            except OverflowError:  # the term itself is beyond float64
                return sign * math.inf
        if not loop.names:
            return const_factor
        return const_factor * self._sum_value(bound, ev)

    def evaluate_log(self, bound, ev):
        """
        The term as (sign, log|value|), natural log: the prefactor is a SUM
        of logs (a product of floats would overflow, see evaluate()), and
        the sum over the F's, which stays small, is computed as usual.
        (0.0, -inf) for a zero term; (nan, nan) if the sum is NaN.
        """
        loop = self.loop
        if not hasattr(self, "_const_log_fns"):
            self._const_log_fns = [_compile_coeff_log(c) for c in loop.const_coeffs]
        sign, log_abs = 1.0, 0.0
        for fn in self._const_log_fns:
            s, lg = fn(bound, ev)
            if s == 0.0:
                return 0.0, -math.inf
            sign *= s
            log_abs += lg
        if loop.names:
            total = self._sum_value(bound, ev)
            if math.isnan(total):
                return math.nan, math.nan
            if total == 0.0:
                return 0.0, -math.inf
            sign *= math.copysign(1.0, total)
            log_abs += math.log(abs(total))
        return sign, log_abs

    def _sum_value(self, bound, ev):
        """The sum over the F's alone (no prefactor): contraction, or the
        nested loop when the contraction cannot be used."""
        loop = self.loop
        if self.ok:
            try:
                total = self._contract(bound, ev)
                if math.isfinite(total):
                    CONTRACTION_STATS["contracted"] += 1
                    return total
            except Exception:
                pass  # any problem: the nested loop decides
        CONTRACTION_STATS["fallback"] += 1
        return loop._sum(0, dict(bound), ev)

    def work(self, bound):
        """
        Table entries the contraction would build at these spins
        (elimination_work), from the domain sizes alone: no coefficient
        table is filled, no 6j symbol computed.

        Returns 0 for a term without summation or whose sum is empty, and
        math.inf when the contraction cannot be used at these spins (the
        nested-loop fallback is far slower than any contraction).
        """
        if not self.loop.names:
            return 0
        if not self.ok:
            return math.inf
        try:
            result = self._domains(bound, with_indicators=False)
        except Exception:
            # Whatever went wrong, evaluate() falls back (or raises) the same
            # way for this term: never prefer it.
            return math.inf
        if result is None:
            return 0
        domains, _no_indicators = result
        sizes = {name: len(domains[name]) for name in self.names}
        return elimination_work(self._work_scopes(), sizes)

    def _work_scopes(self):
        """
        The scopes of every table _contract() multiplies, without the spins:
        each range indicator (its variable and the earlier ones its bounds
        use), each coefficient table, and each sign table over several
        variables (non-integer factors; integer ones give one-variable
        vectors, as do variables in no factor). Reduced by maximal_scopes()
        and computed once per plan.
        """
        if getattr(self, "_work_scopes_cache", None) is None:
            scopes = [frozenset([name]) for name in self.names]
            scopes += [
                frozenset(scope) | {name}
                for name, (_kind, _lo, _hi, scope) in zip(self.names, self.ranges)
            ]
            scopes += [frozenset(scope) for scope, _, _ in self.factors]
            scopes += [
                frozenset(per_var)
                for _const, per_var in self.signs
                if not all(float(c).is_integer() for c in per_var.values())
            ]
            self._work_scopes_cache = maximal_scopes(scopes)
        return self._work_scopes_cache

    @staticmethod
    def _bind(bound, scope, domains):
        """
        A copy of `bound` in which every variable of `scope` is an array
        shaped for its own axis: the i-th of k variables gets shape
        (1,..,R_i,..,1). Any expression of them then broadcasts to the full
        k-axis grid -- like nested loops, but done by numpy in C.
        """
        local = dict(bound)
        k = len(scope)
        for i, name in enumerate(scope):
            shape = [1] * k
            shape[i] = -1
            local[name] = domains[name].reshape(shape)
        return local, tuple(len(domains[n]) for n in scope)

    def _domains(self, bound, fixed=None, with_indicators=True):
        """
        Values of every F-variable, plus the 0/1 indicator tables of the
        ranges that depend on earlier variables.

        Each domain is a step-1 grid lo_min..hi_max over all configurations
        of the earlier variables; the indicator then keeps, per
        configuration, exactly the values the nested loop would visit.
        Returns (domains, indicator factors) or None for an empty sum.

        fixed: optional {F name: value} for slicing. That variable's domain
        is cut down to the single value (or the slice is empty -> None).
        Its indicator is still built, so configurations of earlier
        variables whose range excludes the value still get weight 0, and
        later variables' domains are computed from the cut domain (they can
        only shrink).

        with_indicators=False: the indicator list comes back empty (work()
        needs only the domain sizes; the tables are the costly part).
        """
        domains, indicators = {}, []
        for name, (kind, lo, hi, scope) in zip(self.names, self.ranges):
            if kind == "constant":
                lo_arr, hi_arr = np.array(lo), np.array(hi)
                shape = ()
            else:
                local, shape = self._bind(bound, scope, domains)
                lo_arr = np.broadcast_to(
                    np.asarray(eval(lo, _ARRAY_RANGE_GLOBALS, local), float), shape
                )
                hi_arr = np.broadcast_to(
                    np.asarray(eval(hi, _ARRAY_RANGE_GLOBALS, local), float), shape
                )
            valid = lo_arr <= hi_arr + 1e-9
            if not valid.any():
                return None  # this sum is empty for every configuration
            lo_ok, hi_ok = lo_arr[valid], hi_arr[valid]
            if not (np.isfinite(lo_ok).all() and np.isfinite(hi_ok).all()):
                raise _ContractionFallback
            # All valid lower bounds must share one parity (half-integer or
            # integer), else no single step-1 grid holds all visited values.
            two_lo = 2.0 * lo_ok
            if np.abs(two_lo - np.round(two_lo)).max() > 1e-9:
                raise _ContractionFallback
            if len(np.unique(np.round(two_lo) % 2)) != 1:
                raise _ContractionFallback
            start = lo_ok.min()
            count = int(math.floor(hi_ok.max() - start + 1e-9)) + 1
            dom = start + np.arange(count, dtype=float)
            if fixed is not None and name in fixed:
                # Boolean mask indexing keeps only the matching entry
                # (0 or 1 of them, since dom has step 1).
                dom = dom[np.abs(dom - fixed[name]) < 1e-9]
                if dom.size == 0:
                    return None  # the value is outside this range
            domains[name] = dom
            if scope and with_indicators:
                # Indicator over (scope..., name): lo <= F <= hi, i.e. the
                # loop "v = lo; while v <= hi + 1e-9: v += 1".
                f = dom.reshape((1,) * len(shape) + (-1,))
                lo_b, hi_b = lo_arr[..., None], hi_arr[..., None]
                table = (f >= lo_b - 1e-9) & (f <= hi_b + 1e-9)
                indicators.append((list(scope) + [name], table.astype(float)))
        return domains, indicators

    def _sign_factors(self, bound, domains):
        """
        (-1)^round(S), S = const + sum_i c_i F_i, as one +-1 vector per F
        and a scalar.  Write F_i = F_i[0] + k_i (k_i = 0, 1, 2, ...). With
        integer c_i, S = S0 + sum_i c_i k_i where S0 = const + sum c_i F_i[0]
        and the sum is an INTEGER, so

            (-1)^round(S) = (-1)^round(S0) * prod_i (-1)^(c_i k_i)

        exactly. One exception, matching Python's round-half-to-even: if S0
        ends in .5, round(S) is always the even neighbour, so the factor is
        +1 everywhere. A non-integer c_i gives a full table instead.
        """
        out = []
        for const_parts, per_var in self.signs:
            s0 = sum(factor * float(resolve(bound)) for factor, resolve in const_parts)
            if all(float(c).is_integer() for c in per_var.values()):
                for name, c in per_var.items():
                    s0 += c * domains[name][0]
                    k = np.arange(len(domains[name]))
                    out.append(([name], np.where((int(c) * k) % 2 == 0, 1.0, -1.0)))
                if abs(s0 - math.floor(s0) - 0.5) > 1e-9:
                    out.append(([], np.array((-1.0) ** round(s0))))
            else:
                scope = list(per_var)
                local, shape = self._bind(bound, scope, domains)
                exponent = s0 + sum(c * local[n] for n, c in per_var.items())
                exponent = np.broadcast_to(exponent, shape)
                out.append((scope, np.where(np.round(exponent) % 2 == 0, 1.0, -1.0)))
        return out

    def _factor_table(self, scope, resolvers, fn, bound, domains, ev):
        """
        Fill one coefficient's table. Its argument expressions are evaluated
        on the whole grid by broadcasting; the expensive symbol itself (6j,
        theta, ...) is called once per DISTINCT argument row only
        (np.unique), then scattered back. In a real P2 norm ~285,000 table
        entries need only ~13,000 distinct 6j symbols.
        """
        local, shape = self._bind(bound, scope, domains)
        columns = [
            np.broadcast_to(np.asarray(r(local), float), shape).ravel()
            for r in resolvers
        ]
        rows = np.stack(columns, axis=1)
        two_j = np.rint(2.0 * rows)
        half_integer = np.abs(2.0 * rows - two_j).max(initial=0.0) <= 1e-9
        if half_integer and isinstance(fn, _W6jFunction) and fn.power > 0:
            # power > 0 only: 0^power is then 0, as the scalar path gives.
            two_j = two_j.astype(np.int64)
            if fn.candidates and rows.shape[0] >= _RECURSION_MIN_ENTRIES:
                try:
                    table = fn.recursive_table(ev, two_j.reshape(shape + (6,)))
                except Exception:
                    # Never lose the whole term over this optimisation: the
                    # exact table below is always available.
                    CONTRACTION_STATS["recursion_rejected"] += 1
                    table = None
                if table is not None:
                    return table
            return fn.table(ev, two_j).reshape(shape)
        if half_integer:
            distinct, inverse = _unique_rows(two_j.astype(np.int64))
            distinct = distinct / 2.0
        else:
            distinct, inverse = np.unique(rows, axis=0, return_inverse=True)
        values = np.array([fn(ev, *row) for row in distinct.tolist()], dtype=float)
        return values[inverse.reshape(-1)].reshape(shape)

    def _cheap_factors(self, bound, domains, indicators):
        """
        The factors that cost (almost) nothing to build: the range
        indicators, the +-1 sign vectors, and a vector of ones for every
        variable in no factor at all (it still multiplies the sum by its
        number of values).
        """
        factors = list(indicators) + self._sign_factors(bound, domains)
        covered = set().union(
            *(s for s, _ in factors), *(s for s, _, _ in self.factors)
        )
        for name in self.names:
            if name not in covered:
                factors.append(([name], np.ones(len(domains[name]))))
        return factors

    def _contract(self, bound, ev):
        """
        Sum of the product of all F-dependent factors over all F's.

        If the largest table of the elimination would exceed
        _CONTRACTION_MAX_ENTRIES, the sum is SLICED (choose_slices): an
        outer loop over the values of a few variables, one smaller
        contraction per combination, results added. Like splitting
        sum_{a,b} f(a, b) into sum_a [sum_b f(a, b)].
        """
        result = self._domains(bound)
        if result is None:
            return 0.0
        domains, indicators = result
        factors = self._cheap_factors(bound, domains, indicators)

        sizes = {name: len(domains[name]) for name in self.names}
        scopes = [s for s, _ in factors] + [s for s, _, _ in self.factors]
        order, peak = elimination_order(scopes, sizes)
        if peak <= _CONTRACTION_MAX_ENTRIES:
            return self._eliminate(bound, ev, domains, factors, order)

        sliced = choose_slices(scopes, sizes, _CONTRACTION_MAX_ENTRIES)
        n_slices = math.prod(sizes[v] for v in sliced)
        # One order for every slice: inside a slice the sliced variables
        # have size 1 and every other domain can only be smaller than here
        # (it is the bounding box over fewer configurations), so no slice
        # can exceed the peak planned with these sizes.
        order, peak = elimination_order(scopes, {**sizes, **{v: 1 for v in sliced}})
        if peak > _CONTRACTION_MAX_ENTRIES or n_slices > _CONTRACTION_MAX_SLICES:
            raise _ContractionFallback  # cap < 1, or too many slices
        total = 0.0
        # itertools.product = the nested loops over the sliced variables
        for values in itertools.product(*(domains[v] for v in sliced)):
            result = self._domains(bound, fixed=dict(zip(sliced, values)))
            if result is None:
                continue  # this combination is outside the ranges: adds 0
            dom_s, ind_s = result
            total += self._eliminate(
                bound, ev, dom_s, self._cheap_factors(bound, dom_s, ind_s), order
            )
        CONTRACTION_STATS["sliced"] += 1
        return total

    def _eliminate(self, bound, ev, domains, factors, order):
        """Build the coefficient tables on `domains` and sum out every
        variable in `order` (variable elimination)."""
        factors = list(factors)  # do not grow the caller's list
        for scope, resolvers, fn in self.factors:
            factors.append(
                (scope, self._factor_table(scope, resolvers, fn, bound, domains, ev))
            )

        # Variable elimination. einsum's "sublist" form names axes by
        # integers: einsum(A, [0, 2], B, [2, 1], [0, 1]) multiplies A and B
        # and sums axis 2 -- a matrix product. Here: all tables containing
        # `var`, summed over var's axis.
        axis_id = {name: i for i, name in enumerate(self.names)}
        for var in order:
            touching = [f for f in factors if var in f[0]]
            factors = [f for f in factors if var not in f[0]]
            union = sorted(
                {n for s, _ in touching for n in s} - {var}, key=axis_id.get
            )
            operands = []
            for s, table in touching:
                operands += [table, [axis_id[n] for n in s]]
            merged = np.einsum(*operands, [axis_id[n] for n in union], optimize=True)
            factors.append((union, merged))

        total = 1.0
        for _, table in factors:
            total *= float(table)
        return total


_CONTRACTION_CACHE: Dict[int, tuple] = {}


def _contraction_plan_for(term):
    """The cached _ContractionPlan of a canonical term (built on first use)."""
    entry = _CONTRACTION_CACHE.get(id(term))
    if entry is not None and entry[0] is term:
        return entry[1]
    plan = _ContractionPlan(term.get("coeffs", []), _plan_for(term))
    if len(_CONTRACTION_CACHE) >= _PLAN_CACHE_MAX:
        _CONTRACTION_CACHE.clear()
    _CONTRACTION_CACHE[id(term)] = (term, plan)
    return plan


def evaluate_terms_numeric(terms, variables, ev):
    """
    Evaluate Formula._terms directly, returning the SIGNED total (same
    sign convention as FormulaEvaluator.evaluate() -- abs() is applied by
    the caller, at the api.py boundary, not here).

    Uses tensor contraction (_ContractionPlan), which falls back to the
    nested loop per term when needed. Agrees with
    evaluate_terms_numeric_reference() to rounding (~1e-15 relative);
    evaluate_terms_numeric_compiled() is the bit-identical loop.
    """
    base_bound = {
        _sanitize_primes(k): float(v) for k, v in (variables or {}).items()
    }
    total = 0.0
    for term in terms:
        total += _contraction_plan_for(term).evaluate(dict(base_bound), ev)
    return total


def signed_log_sum(pairs):
    """
    Sum of numbers given as (sign, log|value|) pairs, returned the same way.

    Parameters
    ----------
    pairs : list of (float, float)
        (sign, natural log of |value|); sign in {-1.0, 0.0, 1.0} or nan.
        A zero value is (0.0, -inf).

    Returns
    -------
    (sign, log|sum|) : (0.0, -inf) for an empty list or a zero sum;
    (nan, nan) if any pair is NaN.

    Each value may be far too large for a float (log|value| > 709), so the
    values must never be exponentiated as they are: factor out the largest,
    sum(v_i) = e^m * sum(s_i e^(l_i - m)) with m = max l_i, where every
    e^(l_i - m) <= 1 cannot overflow ("log-sum-exp" trick).
    """
    pairs = list(pairs)
    if any(math.isnan(s) or math.isnan(lg) for s, lg in pairs):
        return math.nan, math.nan
    # Zeros add nothing; dropping them also avoids -inf - (-inf) = nan below.
    live = [(s, lg) for s, lg in pairs if s != 0.0]
    if not live:
        return 0.0, -math.inf
    m = max(lg for _s, lg in live)
    # fsum: exactly rounded sum (no error build-up when terms cancel).
    total = math.fsum(s * math.exp(lg - m) for s, lg in live)
    if total == 0.0:  # exact cancellation, e.g. 2 - 2
        return 0.0, -math.inf
    return math.copysign(1.0, total), m + math.log(abs(total))


def evaluate_terms_log(terms, variables, ev):
    """
    evaluate_terms_numeric() in log space: (sign, log|value|), natural log.

    Never overflows: each term's prefactor is a sum of logs
    (_ContractionPlan.evaluate_log) and the terms are added by
    signed_log_sum. Used for probabilities, where huge norms cancel in the
    ratio: P = exp(log num - log den) fits even when the norms don't.
    """
    base_bound = {
        _sanitize_primes(k): float(v) for k, v in (variables or {}).items()
    }
    return signed_log_sum(
        [_contraction_plan_for(t).evaluate_log(dict(base_bound), ev) for t in terms]
    )


# Work (table entries, elimination_work) below which cheapest_terms() takes
# the first candidate without checking the others: such a contraction takes
# a few milliseconds, about what checking the other candidates costs.
_CHOICE_MIN_WORK = 30_000


def cheapest_terms(candidates, variables):
    """
    The candidate whose contraction builds the fewest table entries at
    these spins.

    Parameters
    ----------
    candidates : list of term lists
        Equivalent formulas of ONE norm (same value, different reduction
        orders, see reduction_order.py), the preferred one first: it wins
        ties.
    variables : dict or None
        The spins, as for evaluate_terms_numeric().

    Only domain sizes are computed (_ContractionPlan.work), so choosing
    costs about a millisecond per candidate, while the choice can save
    orders of magnitude: which order is cheapest depends on the spins
    (ranges bounded by a small spin are short), and the reduction had no
    spins to look at. When the first candidate is cheap anyway
    (_CHOICE_MIN_WORK), it is used without looking at the others.
    """
    base_bound = {
        _sanitize_primes(k): float(v) for k, v in (variables or {}).items()
    }

    def work(terms):
        return sum(_contraction_plan_for(t).work(dict(base_bound)) for t in terms)

    best, best_work = candidates[0], work(candidates[0])
    if best_work <= _CHOICE_MIN_WORK:
        return best
    for terms in candidates[1:]:
        w = work(terms)
        if w < best_work:
            best, best_work = terms, w
    return best


def evaluate_terms_numeric_compiled(terms, variables, ev):
    """
    The compiled nested loop (_TermPlan): bit-identical to the reference,
    ~45x faster than it, but ~R^(number of F's) per term.
    """
    base_bound = {
        _sanitize_primes(k): float(v) for k, v in (variables or {}).items()
    }
    total = 0.0
    for term in terms:
        # Fresh copy per term: F-variable names are globally unique (see
        # graph_reducer.F_COUNTER), so this is defensive rather than load
        # -bearing, but it keeps one term's bindings from ever being
        # visible while evaluating another.
        total += _plan_for(term).evaluate(dict(base_bound), ev)
    return total


def evaluate_terms_numeric_reference(terms, variables, ev):
    """The original (slow) implementation: re-parses every argument at every
    iteration. Kept unchanged as the oracle for tests/test_terms_compiled.py."""
    base_bound = {
        _sanitize_primes(k): float(v) for k, v in (variables or {}).items()
    }
    total = 0.0
    for term in terms:
        total += _eval_term_numeric(term.get("coeffs", []), dict(base_bound), ev)
    return total


class FormulaEvaluator:
    """
    Evaluate arbitrary spin network formulas from a string expression.

    Supported functions in formula strings:
      theta(j1, j2, j3)              - Theta symbol (signed)
      delta(j)                       - Delta symbol (signed)
      deltatheta(c, s, t)             - Δ(c)/Θ(c,s,t), 0 if inadmissible (used
                                        by calculate_probability())
      safe_div(num, den)              - num/den, 0 if den == 0
      W6j(j1, j2, j3, j4, j5, j6)   - Wigner 6j symbol
      Sum('F', min, max, lambda F: …) - Summation over half/integer steps
      Standard math: sqrt, abs, exp, log, sin, cos, pi, ...

    EXAMPLE:
        fe = FormulaEvaluator()
        fe.evaluate("theta(1, 1, 1)")
        fe.evaluate("Sum('F', 0, 2, lambda F: delta(F) * W6j(1, 2, F, 1, 2, 3))")
        fe.evaluate("theta(j, j, 0) * W6j(j, j, 0, j, j, 0)", variables={"j": 1.0})
        fe.cleanup()
    """

    def __init__(
        self, max_two_j: int = 200, backend: str = "auto", verbose: bool = True
    ):
        self._ev = SpinNetworkEvaluator(max_two_j, backend=backend, verbose=verbose)
        self._base_namespace = self._build_namespace()

    @property
    def backend(self) -> str:
        """The resolved backend ('serial' or 'multiprocessing'; 'auto' is
        never returned here -- SpinNetworkEvaluator.__init__ resolves it)."""
        return self._ev.backend

    def evaluate_terms(
        self, terms: list, variables: Optional[Dict[str, float]] = None
    ) -> float:
        """
        Evaluate Formula._terms directly (see evaluate_terms_numeric's
        module-level docstring for why this is faster than evaluate()).
        Serial only -- for backend='multiprocessing', Formula.evaluate_numeric()
        falls back to the string path, which still supports chunking.

        Returns the SIGNED value (abs() is applied by the caller in api.py).
        """
        return evaluate_terms_numeric(terms, variables, self._ev)

    def evaluate_terms_log(
        self, terms: list, variables: Optional[Dict[str, float]] = None
    ) -> Tuple[float, float]:
        """evaluate_terms() as (sign, log|value|): see evaluate_terms_log()."""
        return evaluate_terms_log(terms, variables, self._ev)

    def evaluate_terms_many(
        self, terms: list, variable_sets: List[Optional[Dict[str, float]]]
    ) -> List[float]:
        """Batch form of evaluate_terms(): one table allocation (self._ev,
        constructed once by Formula.evaluate_batch()) reused for every
        entry. Serial only, same reasoning as evaluate_terms()."""
        return [evaluate_terms_numeric(terms, v, self._ev) for v in variable_sets]

    def evaluate_many(
        self,
        formula: str,
        variable_sets: List[Optional[Dict[str, float]]],
    ) -> List[float]:
        """
        Evaluate one formula for many variable bindings, in parallel.

        This is the embarrassingly-parallel case -- scanning a formula over a
        range of spin assignments -- and it is what Formula.evaluate_batch()
        uses. Unlike splitting a single summation, no linearity argument is
        needed here: the evaluations are completely independent.

        Returns
        -------
        list[float]
            Signed values, one per entry of variable_sets, in the same order.
        """
        formula = _sanitize_primes(formula)

        serial = (
            self._ev.backend == "serial"
            or len(variable_sets) < 2
            or self._ev.n_workers < 2
            or not _multiprocessing_is_usable()
        )
        if not serial:
            tasks = [(formula, v) for v in variable_sets]
            try:
                with Pool(
                    processes=min(self._ev.n_workers, len(tasks)),
                    initializer=_parallel_worker_init,
                    initargs=(self._ev.max_two_j,),
                ) as pool:
                    return [
                        float(x)
                        for x in pool.map(_parallel_worker_evaluate_variables, tasks)
                    ]
            except Exception:
                pass  # fall through to the serial path below

        return [self._evaluate_here(formula, v) for v in variable_sets]

    def _build_namespace(self) -> dict:
        ev = self._ev

        def theta(j1, j2, j3, power=1.0):
            # |Θ|^power: in a formula string the sign of a whole theta is
            # written out as its own (-1)**round(...) factor (see the module
            # docstring), so theta() itself must not add one.
            _sign_exp, mag = ev.theta_symbol(j1, j2, j3, power)
            return mag

        def delta(j, power=1.0):
            sign_exp, mag = ev.delta_symbol(j, power)
            return ((-1.0) ** int(round(sign_exp))) * mag

        def deltatheta(c, s, t, power=1.0):
            """Δ(c) / Θ(c, s, t)^power for a reconnection triplet.

            Returns exactly 0 when Θ is inadmissible (triangle inequality
            violated) instead of raising a division error — this is the
            physical convention used for transition probabilities: an
            inadmissible reconnection contributes zero.

            Unlike theta() above, this uses the SIGNED whole theta
            θ(c,s,t) = (-1)^(c+s+t) |Θ(c,s,t)|: deltatheta is a standalone
            factor that canonicalisation never merges with anything, so
            its sign stays attached to it.
            """
            th_sign, th_mag = ev.theta_symbol(c, s, t, power)
            if th_mag == 0.0:
                return 0.0
            d_sign, d_mag = ev.delta_symbol(c, power)
            sign_exp = d_sign - th_sign
            return ((-1.0) ** int(round(sign_exp))) * (d_mag / th_mag)

        def safe_div(numerator, denominator):
            """numerator / denominator, defined as 0 when denominator == 0.

            A norm of exactly zero means the associated state/transition is
            physically forbidden, so the probability is 0 rather than
            undefined.
            """
            return 0.0 if denominator == 0.0 else numerator / denominator

        def W6j(j1, j2, j3, j4, j5, j6, power=1.0):
            return ev.wigner_6j(j1, j2, j3, j4, j5, j6, power)

        def Sum(var_name, min_val, max_val, func):
            """Summation with integer step (matches spin network coupling rule)."""
            total = 0.0
            v = float(min_val)
            while v <= max_val + 1e-9:
                total += func(v)
                v += 1.0
            return total

        ns = {
            name: getattr(math, name) for name in dir(math) if not name.startswith("_")
        }
        ns.update(
            {
                "theta": theta,
                "delta": delta,
                "chirality": vertex_phase,
                "deltatheta": deltatheta,
                "safe_div": safe_div,
                "W6j": W6j,
                "Sum": Sum,
                "abs": abs,
                "round": round,
                "max": max,
                "min": min,
            }
        )
        return ns

    def evaluate(
        self, formula: str, variables: Optional[Dict[str, float]] = None
    ) -> float:
        """
        Evaluate a formula string numerically, preserving its sign.

        SIGN CONVENTION
        ---------------
        This returns the SIGNED value. Individual factors (theta, delta, the
        (-1)^... prefactors) legitimately carry signs and must keep them all
        the way through the computation, because they cancel against each
        other. Taking the modulus is a property of the *norm*, not of formula
        evaluation, so it is applied once at the very end by
        Formula.evaluate_numeric() / evaluate_batch() in src/api.py -- right
        before the norm is handed back to the caller.

        (This function used to return abs(...), which made every sign error in
        the reduction pipeline invisible and prevented callers from inspecting
        intermediate quantities.)

        Parameters
        ----------
        formula : str
            Expression using theta, delta, W6j, Sum, and math functions.
        variables : dict, optional
            Variable bindings, e.g. {"j": 1.0, "k": 0.5}

        Returns
        -------
        float
            The signed value of the expression.
        """
        formula = _sanitize_primes(formula)

        # 'serial' means "evaluate it right here"; anything else may be
        # distributed across processes if the formula's shape allows it.
        if self._ev.backend != "serial":
            parallel = self._try_parallel_evaluate(formula, variables)
            if parallel is not None:
                return parallel

        return self._evaluate_here(formula, variables)

    # ------------------------------------------------------------------
    # Serial core
    # ------------------------------------------------------------------

    def _evaluate_here(
        self,
        formula: str,
        variables: Optional[Dict[str, float]] = None,
        outer_chunk: Optional[Tuple[float, float]] = None,
    ) -> float:
        """
        Evaluate the (already prime-sanitised) formula in this process.

        Parameters
        ----------
        outer_chunk : (lo, hi), optional
            Restrict the OUTERMOST Sum to this sub-range instead of its full
            range. Nested sums are unaffected. This is how a worker process
            evaluates its slice of a parallel run; see _try_parallel_evaluate
            for why summing the slices reproduces the whole.
        """
        ns = dict(self._base_namespace)
        if outer_chunk is not None:
            ns["Sum"] = self._make_chunked_sum(outer_chunk)
        if variables:
            # Sanitize the variable NAMES the same way the formula string is
            # sanitized below.  Graph edge labels may contain prime notation
            # (e.g. "n''"), but the formula string uses the Python-safe form
            # ("n_p_p"); without this, eval() cannot find the variable and
            # raises NameError.
            ns.update({_sanitize_primes(k): v for k, v in variables.items()})
        # Pass ns as globals (not locals) so that lambdas created inside eval
        # can resolve free variables (round, theta, W6j, ...) through their
        # __globals__, which is always the globals dict, never the locals dict.
        ns["__builtins__"] = {"__import__": None}
        try:
            return float(eval(formula, ns))
        except Exception as e:
            raise ValueError(f"Failed to evaluate formula '{formula}': {e}") from e

    @staticmethod
    def _make_chunked_sum(chunk):
        """
        Build a Sum() that restricts only its FIRST invocation to `chunk`.

        The first Sum call encountered during evaluation is the outermost one
        (a nested Sum can only be reached by calling the outer sum's lambda).
        We mark the outer call as consumed *before* invoking the lambda, so
        nested sums run over their full ranges as usual.
        """
        state = {"outer_consumed": False}
        lo_chunk, hi_chunk = chunk

        def Sum(var_name, min_val, max_val, func):
            if state["outer_consumed"]:
                lo, hi = float(min_val), float(max_val)
            else:
                state["outer_consumed"] = True
                lo, hi = float(lo_chunk), float(hi_chunk)
            total = 0.0
            v = lo
            while v <= hi + 1e-9:
                total += func(v)
                v += 1.0
            return total

        return Sum

    # ------------------------------------------------------------------
    # Parallel evaluation
    # ------------------------------------------------------------------

    # Fixed cost of going parallel: spawning the workers AND re-allocating the
    # wigxjpf tables inside each one. Measured at 0.97 s for 7 workers at
    # max_two_j=200 on an 8-core arm64 macOS box (see
    # scripts/benchmark_backends.py, which reproduces this number). It is
    # dominated by process startup, so it varies little with problem size.
    #
    # This is large: at ~2.6 us per summation term, roughly 435,000 terms of
    # serial work are needed before parallelism breaks even. A naive threshold
    # of a few dozen iterations -- which is what an untested implementation
    # tends to pick -- makes the "parallel" backend three orders of magnitude
    # SLOWER than serial on ordinary problems.
    _PARALLEL_STARTUP_SECONDS = 1.0

    # Safety margin on the break-even estimate: only parallelise when the
    # predicted saving clearly exceeds the startup cost.
    _PARALLEL_SPEEDUP_MARGIN = 1.5

    # How many outer-sum values to evaluate when timing the pilot.
    _PILOT_ITERATIONS = 2

    def _try_parallel_evaluate(
        self, formula: str, variables: Optional[Dict[str, float]]
    ) -> Optional[float]:
        """
        Attempt to evaluate `formula` by splitting its outermost summation
        across worker processes.

        WHY THIS IS CORRECT
        -------------------
        We only do this when the whole expression is a *product* in which the
        outermost Sum appears exactly once (checked with the ast module in
        _outer_sum_is_a_linear_factor). The expression is then

            value = C * S,      S = sum_{v in [lo, hi]} f(v)

        with C independent of v. Splitting [lo, hi] into disjoint chunks and
        summing the per-chunk evaluations gives

            sum_chunks C * S_chunk = C * sum_chunks S_chunk = C * S

        which is exactly the serial result. If the Sum is used non-linearly
        (raised to a power, in a denominator, passed as a function argument --
        as happens in the safe_div() form that calculate_probability()
        produces) the identity does not hold, so we return None and the caller
        falls back to serial rather than risk a wrong number.

        Returns
        -------
        float or None
            None means "not parallelisable, evaluate serially".
        """
        if not _multiprocessing_is_usable():
            return None

        if not self._outer_sum_is_a_linear_factor(formula):
            return None

        bounds = self._probe_outer_sum(formula, variables)
        if bounds is None:
            return None

        lo, hi = bounds
        n_iterations = int(math.floor(hi - lo + 1e-9)) + 1

        n_workers = max(1, min(self._ev.n_workers, n_iterations))
        if n_workers < 2:
            return None

        # Decide with a timed pilot rather than an iteration count.
        #
        # An iteration count is the wrong measure because the outer sum may be
        # short while each of its terms contains deeply nested sums -- the
        # expensive case this exists for. Timing a couple of real outer values
        # and extrapolating captures the nesting, and self-calibrates to the
        # machine instead of hard-coding one box's speed.
        pilot_n = min(self._PILOT_ITERATIONS, n_iterations)
        pilot_start = time.perf_counter()
        try:
            self._evaluate_here(formula, variables, outer_chunk=(lo, lo + pilot_n - 1))
        except Exception:
            return None
        pilot_seconds = time.perf_counter() - pilot_start

        estimated_serial = pilot_seconds * (n_iterations / pilot_n)
        # Parallel wins when  startup + T/n < T, i.e. T > startup*n/(n-1).
        break_even = (
            self._PARALLEL_STARTUP_SECONDS
            * n_workers
            / (n_workers - 1)
            * self._PARALLEL_SPEEDUP_MARGIN
        )
        if estimated_serial < break_even:
            return None

        # Split [lo, hi] into n_workers contiguous chunks on the integer grid
        # of offsets from lo (the summation steps by 1).
        per_worker = math.ceil(n_iterations / n_workers)
        chunks = []
        start = 0
        while start < n_iterations:
            stop = min(start + per_worker, n_iterations)
            chunks.append((lo + start, lo + stop - 1))
            start = stop

        tasks = [(formula, variables, self._ev.max_two_j, chunk) for chunk in chunks]
        try:
            with Pool(
                processes=len(chunks),
                initializer=_parallel_worker_init,
                initargs=(self._ev.max_two_j,),
            ) as pool:
                partials = pool.map(_parallel_worker_evaluate_chunk, tasks)
        except Exception:
            # Any multiprocessing problem (unavailable start method, pickling,
            # a sandbox that forbids fork) must degrade to a correct serial
            # answer rather than propagate.
            return None

        return float(sum(partials))

    @staticmethod
    def _outer_sum_is_a_linear_factor(formula: str) -> bool:
        """
        True if the formula's outermost Sum(...) occurs exactly once and only
        as a factor of a multiplication chain, so that chunking it is exact.

        See _try_parallel_evaluate for the algebra this guarantees.
        """
        try:
            tree = ast.parse(formula, mode="eval")
        except SyntaxError:
            return False

        # Record each Sum call together with its chain of ancestors.
        parents: Dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        def is_sum_call(node):
            return (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "Sum"
            )

        def enclosing_sum_count(node):
            """How many Sum calls this node sits inside."""
            count = 0
            cur = parents.get(node)
            while cur is not None:
                if is_sum_call(cur):
                    count += 1
                cur = parents.get(cur)
            return count

        top_level_sums = [
            node
            for node in ast.walk(tree)
            if is_sum_call(node) and enclosing_sum_count(node) == 0
        ]
        if len(top_level_sums) != 1:
            # Zero sums: nothing to split. More than one: the "first call"
            # identified at run time would be ambiguous under reordering.
            return False

        # Every ancestor up to the root must be a multiplication, so the sum's
        # value enters the result linearly.
        node = top_level_sums[0]
        cur = parents.get(node)
        while cur is not None and not isinstance(cur, ast.Expression):
            if not (isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Mult)):
                return False
            cur = parents.get(cur)
        return True

    def _probe_outer_sum(
        self, formula: str, variables: Optional[Dict[str, float]]
    ) -> Optional[Tuple[float, float]]:
        """
        Discover the outermost Sum's [lo, hi] without doing the work.

        We evaluate the formula with Sum replaced by a recorder that captures
        the bounds and returns 0.0 *without* calling the lambda -- so nested
        sums are never entered and the probe is cheap.
        """
        recorded: Dict[str, float] = {}

        def probe_sum(var_name, min_val, max_val, func):
            if not recorded:
                recorded["lo"] = float(min_val)
                recorded["hi"] = float(max_val)
            return 0.0

        ns = dict(self._base_namespace)
        ns["Sum"] = probe_sum
        if variables:
            ns.update({_sanitize_primes(k): v for k, v in variables.items()})
        ns["__builtins__"] = {"__import__": None}
        try:
            eval(formula, ns)
        except Exception:
            return None

        if not recorded:
            return None
        return recorded["lo"], recorded["hi"]

    def cleanup(self):
        self._ev.cleanup()

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass


# ============================================================================
# CONVENIENCE FUNCTION
# ============================================================================


def evaluate_spin_network(
    canonical_terms: List[Dict],
    max_two_j: int = 200,
    backend: str = "auto",
    n_workers: Optional[int] = None,
) -> float:
    """
    Convenience function to evaluate spin network in one call.

    Parameters:
    -----------
    canonical_terms : output from canonicalise_terms()
    max_two_j : maximum 2*j value expected
    backend : str
        Computation backend: 'auto', 'serial', or 'multiprocessing'
    n_workers : int, optional
        Number of parallel workers (for multiprocessing backend)

    Returns:
    --------
    float : numerical result

    EXAMPLE:
        # Auto-select best backend
        result = evaluate_spin_network(canon_terms, max_two_j=100)

        # Force multiprocessing with 8 workers
        result = evaluate_spin_network(canon_terms, max_two_j=100,
                                      backend='multiprocessing', n_workers=8)

        # Force CPU parallelism (large summations only)
        result = evaluate_spin_network(
            canon_terms, max_two_j=100, backend='multiprocessing'
        )
    """
    evaluator = SpinNetworkEvaluator(max_two_j, backend=backend, n_workers=n_workers)
    try:
        result = evaluator.evaluate(canonical_terms)
        return result
    finally:
        evaluator.cleanup()


def benchmark_backends(
    canonical_terms: List[Dict], max_two_j: int = 200
) -> Dict[str, float]:
    """
    Benchmark all available backends and compare performance.

    Parameters:
    -----------
    canonical_terms : output from canonicalise_terms()
    max_two_j : maximum 2*j value expected

    Returns:
    --------
    dict : {backend_name: execution_time_seconds}

    EXAMPLE:
        times = benchmark_backends(canon_terms)
        # Output: {'serial': 5.23, 'multiprocessing': 1.45}
    """
    import time

    results = {}
    backends_to_test = ["serial", "multiprocessing"]

    print("\n" + "=" * 70)
    print("BACKEND PERFORMANCE BENCHMARK")
    print("=" * 70)

    for backend in backends_to_test:
        print(f"\nTesting {backend} backend...")
        evaluator = SpinNetworkEvaluator(max_two_j, backend=backend)

        try:
            start_time = time.time()
            result = evaluator.evaluate(canonical_terms)
            elapsed = time.time() - start_time

            results[backend] = elapsed
            print(f"✓ {backend}: {elapsed:.3f} seconds (result: {result:.6e})")

        except Exception as e:
            print(f"✗ {backend} failed: {e}")
            results[backend] = float("inf")

        finally:
            evaluator.cleanup()

    # Find best backend
    best_backend = min(results, key=results.get)
    best_time = results[best_backend]

    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)

    for backend, elapsed in sorted(results.items(), key=lambda x: x[1]):
        if elapsed == float("inf"):
            print(f"  {backend}: FAILED")
        else:
            speedup = results["serial"] / elapsed if backend != "serial" else 1.0
            print(f"  {backend}: {elapsed:.3f}s (speedup: {speedup:.2f}x)")

    print(f"\n🏆 Best backend: {best_backend} ({best_time:.3f}s)")
    print("=" * 70)

    return results
