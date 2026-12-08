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
Choice of the reduction order: which cycle to F-move next, and on which edge.

WHY THIS MODULE EXISTS
----------------------
Every reduction order gives the same norm, but not the same formula. Each
F-move adds a summation variable F_k and a 6j symbol whose arguments may hold
earlier F's. The numeric evaluator sums the product of all factors by
variable elimination (spin_evaluator._ContractionPlan): its time is set by
the tables it builds, ~R^w entries for a table over w summation variables
with R values each. The reduction order decides w; the summation order
(spin_evaluator.elimination_order) cannot undo it.

Measured on the 4-end network (‖n0‖, X = 18, alpha = 0.5): the fixed order
builds tables over 5 F's and takes 6.1 s; a good order takes 0.09 s, for the
same value (relative difference 1e-15). A local rule ("fewest F's in each new
6j") does not work: it was worse than the fixed order on 3 of 6 norms,
because the width is a property of the whole formula, not of one move.

HOW
---
Random restarts, each scored on the whole formula:
  * trial 0 is the reducers' fixed order (rng=None), exactly as before;
  * trial t >= 1 draws its choices from random.Random(t), so the search is
    reproducible: the same graph gives the same formulas in every session;
  * a trial is scored by formula_cost(): the elimination work with every F
    given the same number of values UNIFORM_SIZE (no spins are needed);
  * the KEEP cheapest orders, plus the fixed one, are kept. They all go to
    the Formula, and the evaluator picks among them at the real spins
    (spin_evaluator.cheapest_terms): the uniform cost cannot see that a
    range bounded by a small spin is short, and it misranks now and then
    (one 4-end norm: its uniform-cheapest order is 1.5x slower than the
    fixed one at X = 30). With the fixed order always a candidate, the
    result is never slower than before the search existed.
The search is skipped when the fixed order is already cheap (SKIP_BELOW).
"""

import heapq
import random
import re

from .graph_reducer import F_COUNTER, ReductionError, reduce_all_cycles
from .norm_reducer import apply_kroneckers, expand_6j_symbolic
from .spin_evaluator import elimination_work

# Number of values every F-variable is given when scoring an order. Real
# ranges are ~2X+1 (large spins) or ~2N+1 (small ones); one common size needs
# no spins and ranks orders well enough to shortlist them.
UNIFORM_SIZE = 30

# Orders tried, the fixed one included. On the 13 norms of the 4-end network,
# the best of the KEEP + 1 candidates after 64 trials is within ~1.3x of what
# 256 trials give (measured 2026-12-08), at ~40 ms per trial.
DEFAULT_TRIALS = 64

# Cheapest orders (by uniform cost) handed to the evaluator, plus the fixed one.
KEEP = 4

# No search when the fixed order costs at most this much: such a formula is
# evaluated in milliseconds, so there is nothing to win.
SKIP_BELOW = UNIFORM_SIZE**3

# Summation variables are named "F_<n>" by the reducers (graph_reducer.F_COUNTER).
# \b on both sides: "xF_1" is not a match, and "F_12" is matched whole.
_F_NAME = re.compile(r"\bF_\d+\b")


def term_scopes(coeffs):
    """
    The summation variables each coefficient references.

    Parameters
    ----------
    coeffs : list of dict
        A term's coefficients, as built by the reducers.

    Returns
    -------
    list of frozenset
        One set per coefficient that references at least one F. repr() of a
        coefficient holds all its labels -- for a sum, its own index and the
        earlier F's its symbolic bounds depend on -- so one regex covers
        every coefficient type.
    """
    scopes = []
    for c in coeffs:
        found = frozenset(_F_NAME.findall(repr(c)))
        if found:
            scopes.append(found)
    return scopes


def formula_cost(terms, size=UNIFORM_SIZE):
    """
    Elimination work (spin_evaluator.elimination_work) of all terms, every
    F having `size` values.
    """
    total = 0
    for term in terms:
        scopes = term_scopes(term["coeffs"])
        # sorted(): elimination_order breaks ties in the iteration order of
        # `sizes`, and the order of a set of strings changes from one Python
        # session to the next (hash randomisation). Sorted, it is fixed.
        sizes = {v: size for v in sorted(set().union(*scopes))}
        total += elimination_work(scopes, sizes)
    return total


def reduced_terms(glued, rng=None):
    """
    Steps 3-5 of Graph.evaluate_symbolic(): reduce the glued graph, apply the
    Kronecker deltas, expand every 6j symbol.

    The terms are returned NOT canonicalised: canonicalisation only merges
    powers of identical factors, which leaves the summation structure as it
    is, and it is ~80% of the time of a trial. Only the kept orders need it.

    Parameters
    ----------
    glued : nx.MultiGraph
        Closed graph from gluer.glue_open_edges(); not modified.
    rng : random.Random, optional
        Passed to graph_reducer.reduce_all_cycles (None = fixed order).
    """
    clean = []
    for term in reduce_all_cycles(glued, rng=rng):
        term = apply_kroneckers(term)
        if term is None:
            continue  # this term is zero (contradictory Kronecker deltas)
        expanded = []
        for c in term["coeffs"]:
            if isinstance(c, dict) and c.get("type") == "6j":
                expanded.extend(expand_6j_symbolic(c))
            else:
                expanded.append(c)
        term["coeffs"] = expanded
        clean.append(term)
    return clean


def keep_cheapest(heap, keep, cost, trial, terms):
    """
    Offer one reduction order to `heap`, which holds the `keep` cheapest
    orders offered so far.

    `heap` is a list in heapq layout whose entries are (-cost, -trial, terms):
    heapq keeps the SMALLEST entry at heap[0], so with negated keys heap[0]
    is the most expensive order kept -- the one to evict when a cheaper one
    arrives. Cheaper = smaller cost; on equal cost the smaller trial index
    wins (trial 0, the fixed order, wins every tie).

    Parameters
    ----------
    heap : list
        Modified in place; at most `keep` entries.
    keep : int
        Capacity, >= 1.
    cost : int
        formula_cost() of the order.
    trial : int
        Its trial index (unique).
    terms : list
        Its reduced_terms().
    """
    # Negated keys: heap[0] is the most expensive order kept. A larger entry
    # is a cheaper order (or, at equal cost, an earlier trial). The trial
    # index is unique, so tuple comparison never reaches `terms`.
    entry = (-cost, -trial, terms)
    if len(heap) < keep:
        heapq.heappush(heap, entry)
    elif entry > heap[0]:
        heapq.heapreplace(heap, entry)  # pop the worst, push the new one


def search_reduction_order(glued, trials=DEFAULT_TRIALS, keep=KEEP):
    """
    Reduce `glued` in several orders and keep the cheapest ones.

    Parameters
    ----------
    glued : nx.MultiGraph
        Closed graph from gluer.glue_open_edges(); not modified.
    trials : int
        Orders to try, the fixed order included. 1 = fixed order only.
    keep : int
        Cheapest orders kept (the fixed order is kept in any case).

    Returns
    -------
    (candidates, info)
        candidates: list of reduced_terms() results, all the same norm: the
        kept orders, cheapest first by formula_cost(), then the fixed order
        if it is not among them. Not canonicalised.
        info: dict with "trials" (orders reduced), "chosen" (trial index of
        candidates[0]; 0 = fixed order), "fixed_cost" and "cost"
        (formula_cost() of the fixed order and of candidates[0]), "failed"
        (random orders that raised ReductionError; they are skipped).

    Raises
    ------
    ReductionError
        If the fixed order fails, exactly as reduce_all_cycles() would.

    Every trial numbers its F's from the same starting value of F_COUNTER;
    afterwards F_COUNTER is past every F name used by any candidate.
    """
    start = F_COUNTER["value"]

    def run(rng):
        F_COUNTER["value"] = start
        terms = reduced_terms(glued, rng)
        return terms, F_COUNTER["value"]

    fixed_terms, last = run(None)  # trial 0: errors propagate, as before
    fixed_cost = formula_cost(fixed_terms)
    info = {"trials": 1, "chosen": 0, "fixed_cost": fixed_cost, "cost": fixed_cost,
            "failed": 0}
    if trials <= 1 or fixed_cost <= SKIP_BELOW:
        F_COUNTER["value"] = last
        return [fixed_terms], info

    heap = []
    keep_cheapest(heap, keep, fixed_cost, 0, fixed_terms)
    for t in range(1, trials):
        try:
            terms, end = run(random.Random(t))
        except ReductionError:
            info["failed"] += 1
            continue
        info["trials"] += 1
        last = max(last, end)
        keep_cheapest(heap, keep, formula_cost(terms), t, terms)

    # Cheapest first. The (-cost, -trial) keys are unique, so sorting never
    # gets to compare two `terms` lists (dicts cannot be ordered).
    ranked = sorted(heap, reverse=True)
    candidates = [terms for _neg_cost, _neg_trial, terms in ranked]
    if all(neg_trial != 0 for _neg_cost, neg_trial, _terms in ranked):
        candidates.append(fixed_terms)  # trial 0 (-0 == 0) was evicted
    neg_cost, neg_trial, _terms = ranked[0]
    info["chosen"], info["cost"] = -neg_trial, -neg_cost
    F_COUNTER["value"] = last
    return candidates, info
