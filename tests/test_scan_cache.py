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

"""Tests for src/scan_cache.py (serial path)."""

import hashlib
import math
import warnings

import numpy as np
import pytest

from src.api import Graph, SpinNetwork, calculate_probability
from src.scan_cache import (
    EvalCache,
    auto_max_two_j,
    cached_evaluate,
    cached_probability,
    canonical_formula_string,
    evaluate_points,
    formula_key,
    load_scan,
    probability_parts,
    save_scan,
)
from tests.ring_networks import ring_child, ring_parent
from tests.scan_fakes import FakeFormula


def grid(xs, ys):
    return [{"x": float(x), "y": float(y)} for x in xs for y in ys]


# ---------------------------------------------------------------------------
# Formula keys
# ---------------------------------------------------------------------------


def test_canonical_renames_in_order_of_first_appearance():
    text = "Sum('F_7', 0, 1, lambda F_7: Sum('F_12', 0, F_7, lambda F_12: F_12 + F_7))"
    assert canonical_formula_string(text) == (
        "Sum('F_1', 0, 1, lambda F_1: Sum('F_2', 0, F_1, lambda F_2: F_2 + F_1))"
    )


def test_canonical_does_not_touch_partial_matches():
    # F_1 must not match inside F_10 / XF_1 (whole-word only)
    assert canonical_formula_string("F_10 + XF_1 + F_1") == "F_1 + XF_1 + F_2"


def test_recomputed_formula_gets_the_same_key():
    """
    graph_reducer numbers F-variables with a session-global counter, so
    two identical networks reduced one after the other give different raw
    text but must give the same key.
    """
    def make():
        p = ring_parent(4, 0.5, 1.0)
        n0 = SpinNetwork(Graph(p))
        child, meta = ring_child(p, 0, 1, 1.0)
        return calculate_probability(n0, n0.transition_from_metadata(child, meta))

    first, second = make(), make()
    assert first._formula_string != second._formula_string  # the counter moved
    assert formula_key(first) == formula_key(second)


def test_legacy_raw_key_entries_are_migrated(tmp_path):
    f = FakeFormula("fake F_3 + F_3")  # raw text differs from canonical
    legacy = hashlib.sha1(f._formula_string.encode()).hexdigest()
    cache = EvalCache(str(tmp_path / "c.pkl"))
    cache.data[legacy] = {(("x", 1.0), ("y", 2.0)): 42.0}

    store = cache.store_for(f)
    assert store == {(("x", 1.0), ("y", 2.0)): 42.0}
    assert legacy not in cache.data
    # and the migration is on disk
    assert formula_key(f) in EvalCache(str(tmp_path / "c.pkl")).data


# ---------------------------------------------------------------------------
# Never compute twice
# ---------------------------------------------------------------------------


def test_duplicates_are_computed_once(tmp_path):
    f = FakeFormula()
    cache = EvalCache(str(tmp_path / "c.pkl"))
    points = grid([1, 2], [0, 1]) * 3  # every point three times
    values = cached_evaluate(f, points, cache, chunk=3)

    assert len(f.calls) == 4
    assert values.tolist() == [p["x"] + 10 * p["y"] for p in points]


def test_second_run_and_new_session_compute_nothing(tmp_path):
    path = str(tmp_path / "c.pkl")
    f = FakeFormula()
    cached_evaluate(f, grid([1, 2, 3], [0, 1]), EvalCache(path))

    g = FakeFormula()  # "after a kernel restart": new objects, same text
    values = cached_evaluate(g, grid([1, 2, 3], [0, 1]), EvalCache(path))
    assert g.calls == []
    assert values[0] == 1.0


def test_extra_labels_in_points_are_ignored(tmp_path):
    """Points carry every scan label; a formula keys only on its own."""
    f = FakeFormula()
    cache = EvalCache(str(tmp_path / "c.pkl"))
    points = [{"x": 1.0, "y": 2.0, "theta": t} for t in (0.1, 0.2, 0.3)]
    cached_evaluate(f, points, cache)
    assert len(f.calls) == 1


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


def test_bad_point_becomes_nan_and_others_survive():
    f = FakeFormula(fail_on={2.0})
    keys = [(("x", x), ("y", 0.0)) for x in (1.0, 2.0, 3.0)]
    values = evaluate_points(f, keys, max_two_j=200)
    assert values[0] == 1.0 and math.isnan(values[1]) and values[2] == 3.0


def test_table_size_error_is_raised_not_cached(tmp_path):
    f = FakeFormula(too_large={2.0})
    cache = EvalCache(str(tmp_path / "c.pkl"))
    with pytest.raises(ValueError, match="max_two_j"):
        cached_evaluate(f, grid([2], [0]), cache)
    assert (("x", 2.0), ("y", 0.0)) not in cache.store_for(f)


def test_auto_max_two_j():
    assert auto_max_two_j([(("x", 10.0),)]) == 200          # never below default
    assert auto_max_two_j([(("x", 120.0),), (("y", 1.0),)]) == 482


# ---------------------------------------------------------------------------
# Probabilities through cached norms
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ring_formulas():
    """P(n0 -> n1a) and P(n0 -> n1b): they share the denominator ‖n0‖."""
    p = ring_parent(4, 0.5, 1.0)
    n0 = SpinNetwork(Graph(p))
    ca, ma = ring_child(p, 0, 1, 1.0)
    cb, mb = ring_child(p, 0, 2, 1.0)
    fa = calculate_probability(n0, n0.transition_from_metadata(ca, ma))
    fb = calculate_probability(n0, n0.transition_from_metadata(cb, mb))
    return fa, fb


def test_parts_recombine_to_evaluate_numeric(ring_formulas, tmp_path):
    for f in ring_formulas:
        cache = EvalCache(str(tmp_path / "c.pkl"))
        got = cached_probability(f, [{}], cache, report=False)
        assert got[0] == pytest.approx(f.evaluate_numeric(), rel=1e-12)


def test_shared_norm_is_computed_once(ring_formulas, tmp_path, capsys):
    fa, fb = ring_formulas
    roles_a = dict(probability_parts(fa))
    roles_b = dict(probability_parts(fb))
    assert formula_key(roles_a["den"]) == formula_key(roles_b["den"])

    cache = EvalCache(str(tmp_path / "c.pkl"))
    cached_probability(fa, [{}], cache)
    capsys.readouterr()
    cached_probability(fb, [{}], cache)
    out = capsys.readouterr().out
    # fb's denominator was already cached by fa: no "den:" evaluation line
    assert "den:" not in out
    assert "num:" in out


def test_probability_level_entries_are_used_first(ring_formulas, tmp_path):
    fa, _ = ring_formulas
    cache = EvalCache(str(tmp_path / "c.pkl"))
    cache.store_for(fa)[()] = 0.123  # as written by the first notebook version
    assert cached_probability(fa, [{}], cache, report=False)[0] == 0.123


# ---------------------------------------------------------------------------
# Scan files
# ---------------------------------------------------------------------------


def test_save_and_load_scan_round_trip(tmp_path):
    pairs = ("xy", "xz")
    shape = (2, 3, 4)
    rng = np.random.default_rng(0)
    fields = [{ij: rng.random(shape) for ij in pairs} for _ in range(4)]
    path = str(tmp_path / "runs" / "s.npz")
    save_scan(path, np.arange(4.0), np.linspace(0, 1, 3), np.array([0.0, 1.0]),
              0.5, 0.7, pairs, *fields)

    s = load_scan(path)
    assert s["PAIRS"] == pairs
    assert s["theta_xz"] == 0.5 and s["theta_yz"] == 0.7
    for name, field in zip(("P1", "P2", "d", "dist"), fields):
        for ij in pairs:
            np.testing.assert_array_equal(s[name][ij], field[ij])


def test_load_scan_reads_the_first_notebook_format(tmp_path):
    path = str(tmp_path / "old.npz")
    np.savez(path, X=np.arange(3.0), alpha=np.array([0.5]),
             theta_xy=np.array([0.0]), d_xy=np.zeros((1, 1, 3)),
             dist_xy=np.ones((1, 1, 3)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = load_scan(path)
    assert caught, "missing fields should be reported"
    assert s["PAIRS"] == ("xy",)
    assert s["d"]["xy"].shape == (1, 1, 3)
    assert s["P1"] == {} and s["theta_xz"] is None
