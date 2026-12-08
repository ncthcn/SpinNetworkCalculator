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
Persistent cache for parameter scans: never evaluate the same formula at the
same spins twice -- not in this session, not after a kernel restart.

Main entry points
-----------------
    cache = EvalCache("delta_classical_cache.pkl")
    P = cached_probability(formula, points, cache)              # serial
    P = cached_probability(formula, points, cache, parallel=True)
    save_scan(path, ...) / load_scan(path)                      # final arrays

Where repeated work comes from, and how each source is removed
---------------------------------------------------------------
1. Same spins at different grid points (two alphas giving the same N, two
   theta_xy giving the same floor(N cos θ), a formula without y_p ...):
   the cache key is the formula's own spin tuple, so they share one entry.
2. The same norm inside several probabilities:
       P = ‖out‖·extra / (‖in‖·‖Δ‖)
   ‖n0‖ appears in all three P1ij, ‖n1ij‖ in P1ij and P2ij.
   cached_probability() caches every norm separately and recombines.
3. The same formula rebuilt later (re-run cell, kernel restart + load_tree):
   graph_reducer numbers summation variables with a session-global counter,
   so the same formula may read F_4 one time and F_7 the next.  The key is
   computed on the text with F-variables renamed F_1, F_2, ... in order of
   first appearance (alpha-renaming: bound variable names don't change the
   value), so both spellings share one key.

Cache layout (a pickled dict)
-----------------------------
    {formula key: {spin tuple: value}}
    formula key : SHA-1 of the canonical formula text (str)
    spin tuple  : (("n", 2.0), ("n_p", 2.0), ..., ("z_p", 11.0))
A tuple of pairs is hashable, so it can be a dict key (a dict cannot).
Half-integers are exact in binary floating point, so == on them is safe.
"""

import contextlib
import hashlib
import io
import math
import os
import pickle
import re
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SpinKey = Tuple[Tuple[str, float], ...]

# Matches a summation variable name such as F_12 (whole word only).
_F_VAR = re.compile(r"\bF_(\d+)\b")


# ---------------------------------------------------------------------------
# Formula keys
# ---------------------------------------------------------------------------


def canonical_formula_string(text: str) -> str:
    """
    Rename summation variables F_<n> to F_1, F_2, ... in order of first
    appearance.

    Two formulas that differ only by those names are the same function of
    the spins, so they must get the same cache key.  One left-to-right pass
    with a dict for the renaming: O(len(text)).
    """
    renaming: Dict[str, str] = {}

    def rename(match):
        old = match.group(0)
        if old not in renaming:
            renaming[old] = f"F_{len(renaming) + 1}"
        return renaming[old]

    return _F_VAR.sub(rename, text)


def formula_key(formula) -> str:
    """SHA-1 of the canonical formula text (see canonical_formula_string)."""
    text = canonical_formula_string(formula._formula_string)
    return hashlib.sha1(text.encode()).hexdigest()


def _legacy_formula_key(formula) -> str:
    """Key used by the first notebook version: SHA-1 of the raw text."""
    return hashlib.sha1(formula._formula_string.encode()).hexdigest()


# ---------------------------------------------------------------------------
# The on-disk cache
# ---------------------------------------------------------------------------


class EvalCache:
    """
    {formula key: {spin tuple: value}}, persisted to a pickle file.

    Only the process that owns this object writes the file; worker
    processes just return values.
    """

    def __init__(self, path: str):
        self.path = path
        try:
            with open(path, "rb") as fh:
                self.data: Dict[str, Dict[SpinKey, float]] = pickle.load(fh)
        except FileNotFoundError:
            self.data = {}

    def store_for(self, formula) -> Dict[SpinKey, float]:
        """
        The {spin tuple: value} dict of one formula.

        Entries written under the old raw-text key are moved to the
        canonical key the first time the formula is seen, so a cache built
        by the first notebook version keeps being used.
        """
        key = formula_key(formula)
        store = self.data.setdefault(key, {})
        legacy = _legacy_formula_key(formula)
        if legacy != key and legacy in self.data:
            store.update(self.data.pop(legacy))
            self.save()
        return store

    def log_store_for(self, formula) -> Dict[SpinKey, float]:
        """
        The {spin tuple: log|value|} dict of one formula (natural log),
        under the key "log:" + formula key.

        Norms are cached as logs because they can pass float64's 1.8e308
        (‖n2zw‖ at X = 30) while the probabilities built from them fit.
        Every finite value already in the plain store is converted the
        first time (log 0 = -inf), so nothing computed before is redone;
        inf/NaN entries are not converted: they may be overflow leftovers
        (inf, inf/inf), so they are recomputed once in log space (a truly
        bad point then fails again and is stored as NaN here).
        """
        store = self.data.setdefault("log:" + formula_key(formula), {})
        plain = self.store_for(formula)
        moved = False
        for key, value in plain.items():
            if key in store or not math.isfinite(value):
                continue
            store[key] = math.log(abs(value)) if value else -math.inf
            moved = True
        if moved:
            self.save()
        return store

    def save(self) -> None:
        """
        Write to a temp file, then rename.  The rename is atomic, so an
        interrupt never leaves a half-written cache behind.
        """
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(self.data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path)

    def __len__(self) -> int:
        return sum(len(store) for store in self.data.values())


# ---------------------------------------------------------------------------
# Evaluating a list of spin tuples
# ---------------------------------------------------------------------------


def formula_labels(formula) -> List[str]:
    """The formula's free spin labels, sorted (fixes the spin-tuple order)."""
    return sorted(a.label for a in formula.get_args())


def spin_key(labels: Sequence[str], point: dict) -> SpinKey:
    """The cache key of one grid point for one formula."""
    return tuple((label, float(point[label])) for label in labels)


def auto_max_two_j(keys: Sequence[SpinKey], floor: int = 200) -> int:
    """
    wigxjpf table size large enough for these spins.

    A summation variable can reach the sum of two adjacent spins, so 2j can
    reach 2 * (2 * max spin) = 4 * max spin.  Never below `floor` (the
    library default) so small scans behave exactly as before.
    """
    largest = max((abs(v) for key in keys for _, v in key), default=0.0)
    return max(floor, int(math.ceil(4 * largest)) + 2)


def is_table_size_error(exc: BaseException) -> bool:
    """
    True for "spin too large for the wigxjpf table" errors
    (src/spin_evaluator.py).  Those must be raised, not cached as NaN:
    the point is fine, only max_two_j was too small.
    """
    return isinstance(exc, ValueError) and "max_two_j" in str(exc)


def evaluate_points(
    formula, keys: Sequence[SpinKey], max_two_j: int, log: bool = False
) -> List[float]:
    """
    Evaluate `formula` at each spin tuple, quietly.  log=True returns
    log|value| (Formula.evaluate_batch(log=True)).

    One evaluate_batch call for the whole list.  If it fails, retry point
    by point so one bad point (e.g. a triangle-inequality violation) costs
    only itself and is returned as NaN.  Table-size errors are re-raised.
    KeyboardInterrupt is not an Exception subclass, so it always
    propagates (an interrupted point is never stored as NaN).
    """
    from src.api import UnitArg

    args_list = [[UnitArg(label, value) for label, value in key] for key in keys]
    # `log` is passed only when asked for, so a formula-like object whose
    # evaluate_batch has no such parameter keeps working without it.
    extra = {"log": True} if log else {}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            return list(formula.evaluate_batch(args_list, max_two_j=max_two_j, **extra))
        except Exception as exc:
            if is_table_size_error(exc):
                raise
        values = []
        for args in args_list:
            try:
                values.append(
                    formula.evaluate_batch([args], max_two_j=max_two_j, **extra)[0]
                )
            except Exception as exc:
                if is_table_size_error(exc):
                    raise
                values.append(float("nan"))
        return values


def _todo_keys(store, keys) -> List[SpinKey]:
    """Distinct keys not yet in `store`, in first-seen order.
    dict.fromkeys removes duplicates in O(n) and, unlike set, keeps order."""
    return list(dict.fromkeys(k for k in keys if k not in store))


def cached_evaluate(
    formula,
    points: Sequence[dict],
    cache: EvalCache,
    chunk: int = 10,
    max_two_j: Optional[int] = None,
    parallel: bool = False,
    n_workers: Optional[int] = None,
    mem_fraction: float = 0.7,
    stats: Optional[dict] = None,
    tag: str = "",
    log: bool = False,
) -> np.ndarray:
    """
    Value of `formula` at every spin dict in `points`.  Each distinct spin
    tuple is computed at most once, ever; new values are saved to disk
    after every chunk, so an interrupt loses at most one chunk of work.

    parallel=True sends the missing points to worker processes
    (src/parallel_eval.py); the results and the cache are identical.

    stats (optional dict) accumulates "requested", "distinct", "computed".

    log=True returns and caches log|value| (natural log) instead, in its
    own store (EvalCache.log_store_for): finite for any norm.
    """
    labels = formula_labels(formula)
    store = cache.log_store_for(formula) if log else cache.store_for(formula)
    keys = [spin_key(labels, p) for p in points]
    todo = _todo_keys(store, keys)

    if stats is not None:
        stats["requested"] = stats.get("requested", 0) + len(keys)
        stats["distinct"] = stats.get("distinct", 0) + len(set(keys))
        stats["computed"] = stats.get("computed", 0) + len(todo)

    two_j = max_two_j if max_two_j is not None else auto_max_two_j(todo or keys)
    while todo:
        print(f"  {tag or formula_key(formula)[:8]}: {len(todo)} new "
              f"(of {len(set(keys))} distinct), max_two_j={two_j}")
        try:
            _evaluate_into(formula, todo, store, cache, two_j, chunk, parallel,
                           n_workers, mem_fraction, log)
        except ValueError as exc:
            # auto_max_two_j is a heuristic (4 x the largest input spin): in
            # the 4-end norms an F reaches 2j = 202 with inputs ~40. When
            # the size was chosen automatically, retry with the table the
            # error asks for (at least double); points already stored are
            # not redone. An explicit max_two_j is the user's: re-raise.
            if (not is_table_size_error(exc) or max_two_j is not None
                    or two_j >= _AUTO_TWO_J_LIMIT):
                raise
            two_j = min(_AUTO_TWO_J_LIMIT, max(2 * two_j, _needed_two_j(exc)))
            print(f"    table too small, retrying with max_two_j={two_j}")
        todo = _todo_keys(store, keys)

    return np.array([store[k] for k in keys], dtype=float)


# Largest table cached_evaluate grows to on its own (wigxjpf memory grows
# with it; measure_worker_bytes accounts for it when choosing workers).
_AUTO_TWO_J_LIMIT = 1600


def _needed_two_j(exc: BaseException) -> int:
    """The largest 2j listed in a wigxjpf table-size error
    ("argument(s) [202] (2*j) exceed ..."), rounded up to a multiple of
    50; 0 if the message lists none."""
    match = re.search(r"\[([\d,\s]+)\]", str(exc))
    if not match:
        return 0
    largest = max(int(x) for x in match.group(1).split(",") if x.strip())
    return -(-largest // 50) * 50  # ceiling division


def _evaluate_into(formula, todo, store, cache, two_j, chunk, parallel,
                   n_workers, mem_fraction, log) -> None:
    """Evaluate `todo` into `store`, saving the cache after every chunk
    (serially, or in worker processes)."""
    if parallel and len(todo) > chunk:
        from src.parallel_eval import evaluate_parallel

        evaluate_parallel(formula, todo, store, cache, two_j,
                          chunk=chunk, n_workers=n_workers,
                          mem_fraction=mem_fraction, log=log)
        return
    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        values = evaluate_points(formula, batch, two_j, log=log)
        store.update(zip(batch, values))
        cache.save()
        print(f"    {start + len(batch)}/{len(todo)} done")


# ---------------------------------------------------------------------------
# Probabilities: cache each norm separately
# ---------------------------------------------------------------------------


def probability_parts(formula) -> List[Tuple[str, object]]:
    """
    The separately cacheable factors of a calculate_probability() Formula,
    as [(role, Formula)], role in {"num", "extra", "den", "den_extra"}.

    P = (num * extra) / (den * den_extra), mirroring
    Formula._evaluate_components (src/api.py).  A formula without
    components is returned as a single "num" part.
    """
    from src.api import Formula

    comp = getattr(formula, "_components", None)
    if comp is None:
        return [("num", formula)]
    parts = []
    if comp["numerator_formula"] is not None:
        parts.append(("num", comp["numerator_formula"]))
    if comp["numerator_extra"] not in (None, "1"):
        parts.append(("extra", Formula._from_string(comp["numerator_extra"])))
    if comp["denominator_formula"] is not None:
        parts.append(("den", comp["denominator_formula"]))
    if comp["denominator_extra_formula"] is not None:
        parts.append(("den_extra", comp["denominator_extra_formula"]))
    return parts


def cached_probability(
    formula,
    points: Sequence[dict],
    cache: EvalCache,
    parallel: bool = False,
    report: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Like cached_evaluate(), but caches every norm of the probability
    separately, so a norm shared by several probabilities (‖n0‖ in all
    three P1ij, ‖n1ij‖ in P1ij and P2ij) is computed once.

    Probability-level entries already in the cache (from the first
    notebook version) are used first; only missing points go through the
    parts.  Each part is evaluated and cached as log|value| (cached_evaluate
    with log=True): a norm can pass float64's 1.8e308 while P fits, so
        P = exp(log num + log extra - log den - log den_extra)
    exponentiates only the final, small number.  Dropping signs is safe
    because |a·b/(c·d)| = |a|·|b|/(|c|·|d|).  The combined probabilities
    are stored too (as plain floats), so the next lookup is one dict
    access.

    kwargs are passed to cached_evaluate (chunk, max_two_j, n_workers, ...).
    """
    labels = formula_labels(formula)
    prob_store = cache.store_for(formula)
    keys = [spin_key(labels, p) for p in points]
    # A probability is in [0, 1]: a cached inf/NaN is a leftover of the
    # float-overflow era (norms past 1.8e308), so it is recomputed, from
    # the norms' log stores, where it costs nothing for cached norms.
    missing = list(dict.fromkeys(
        k for k in keys if not math.isfinite(prob_store.get(k, math.nan))
    ))
    stats: dict = {}

    if missing:
        # One representative grid point per missing key (any will do: the
        # parts only read the labels they need, all of which are in key).
        rep = {}
        for k, p in zip(keys, points):
            rep.setdefault(k, p)
        missing_points = [rep[k] for k in missing]

        values = {}
        for role, part in probability_parts(formula):
            values[role] = cached_evaluate(
                part, missing_points, cache, parallel=parallel,
                stats=stats, tag=role, log=True, **kwargs,
            )
        # Logs: a missing part is 1, i.e. log 0.0.
        log_num = values.get("num", 0.0) + values.get("extra", 0.0)
        log_den = values.get("den", 0.0) + values.get("den_extra", 0.0)
        # A zero denominator (log = -inf) means a forbidden state: P = 0.
        # np.where evaluates both branches, hence the errstate guard.
        with np.errstate(invalid="ignore", over="ignore"):
            prob = np.where(np.isneginf(log_den), 0.0, np.exp(log_num - log_den))
        prob_store.update(zip(missing, (float(v) for v in np.atleast_1d(prob))))
        cache.save()

    if report:
        n_parts = len(probability_parts(formula))
        no_cache = len(keys) * n_parts
        computed = stats.get("computed", 0)
        print(f"  {len(keys)} grid points, {len(set(keys))} distinct, "
              f"{len(missing)} not cached | norm evaluations: "
              f"{computed} computed, {no_cache - computed} saved "
              f"(of {no_cache} without any cache)")

    return np.array([prob_store[k] for k in keys], dtype=float)


# ---------------------------------------------------------------------------
# Final scan arrays
# ---------------------------------------------------------------------------

_SCAN_SCALARS = ("theta_xz", "theta_yz")
_SCAN_AXES = ("X_values", "alpha_values", "theta_xy_values")
_SCAN_FIELDS = ("P1", "P2", "d", "dist")


def save_scan(path: str, X_values, alpha_values, theta_xy_values,
              theta_xz, theta_yz, pairs, P1, P2, d, dist) -> None:
    """
    Save the arrays a plot needs into one .npz file (overwrites).
    P1, P2, d, dist are {pair: array} dicts with axes (theta_xy, alpha, X).
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    arrays = {
        "X_values": np.asarray(X_values),
        "alpha_values": np.asarray(alpha_values),
        "theta_xy_values": np.asarray(theta_xy_values),
        "theta_xz": np.asarray(theta_xz),
        "theta_yz": np.asarray(theta_yz),
        "PAIRS": np.asarray(list(pairs)),
    }
    for name, field in zip(_SCAN_FIELDS, (P1, P2, d, dist)):
        for ij in pairs:
            arrays[f"{name}_{ij}"] = np.asarray(field[ij])
    np.savez(path, **arrays)


def load_scan(path: str) -> dict:
    """
    Read a file written by save_scan() -- or the older
    delta_classical_scan.npz written by the first scan cell (keys X, alpha,
    theta_xy, d_<ij>, dist_<ij>; no P1/P2/theta_xz/theta_yz).

    Returns {"X_values", "alpha_values", "theta_xy_values", "theta_xz",
    "theta_yz", "PAIRS", "P1", "P2", "d", "dist"}; missing entries are None
    (or empty dicts for the fields), with a warning.
    """
    with np.load(path) as f:
        files = set(f.files)
        old = "X" in files and "X_values" not in files
        out = {}
        if old:
            out["X_values"] = f["X"]
            out["alpha_values"] = f["alpha"]
            out["theta_xy_values"] = f["theta_xy"]
            pairs = tuple(sorted({n.split("_", 1)[1] for n in files
                                  if n.startswith("d_")}))
        else:
            for name in _SCAN_AXES:
                out[name] = f[name]
            pairs = tuple(str(p) for p in f["PAIRS"])
        out["PAIRS"] = pairs

        missing = []
        for name in _SCAN_SCALARS:
            if name in files:
                out[name] = float(f[name])
            else:
                out[name] = None
                missing.append(name)
        for name in _SCAN_FIELDS:
            out[name] = {ij: f[f"{name}_{ij}"] for ij in pairs
                         if f"{name}_{ij}" in files}
            if len(out[name]) < len(pairs):
                missing.append(name)

    if missing:
        warnings.warn(
            f"{path}: no {', '.join(missing)} stored (older format); "
            "plots of d and dist still work.",
            stacklevel=2,
        )
    return out
