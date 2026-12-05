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
Tests for src/parallel_eval.py: parallel results == serial results, the
cache is filled the same way, and the worker count respects the memory
budget.  Workers are real spawned processes.
"""

import math
import os

import pytest

import src.parallel_eval as pe
from src.api import Formula, Graph, SpinNetwork, calculate_probability
from src.scan_cache import EvalCache, cached_evaluate, cached_probability
from tests.ring_networks import ring_child, ring_parent
from tests.scan_fakes import FakeFormula

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TXT_FORMULA = os.path.join(ROOT, "delta-classical-test-formula_xy.txt")


def delta_points():
    """Small grid in the notebook's parametrisation (cheap spins)."""
    points = []
    for X in (3.0, 4.0, 5.0):
        for N in (1.0, 2.0):
            c = math.floor(N * math.cos(math.pi / 3) + 1e-9)
            for cxy in (c, c - 1):
                points.append({
                    "x": X, "y": X, "z": X, "n": N, "n_p": N, "n_pp": N,
                    "x_p": X + c, "y_p": X + cxy, "z_p": X + c,
                })
    return points


@pytest.mark.skipif(not os.path.exists(TXT_FORMULA), reason="formula file missing")
def test_parallel_equals_serial_for_a_loaded_formula(tmp_path):
    formula = Formula.load(TXT_FORMULA)
    points = delta_points()

    serial = cached_evaluate(formula, points, EvalCache(str(tmp_path / "s.pkl")),
                             chunk=3)
    parallel = cached_evaluate(formula, points, EvalCache(str(tmp_path / "p.pkl")),
                               chunk=3, parallel=True, n_workers=2)
    assert parallel.tolist() == pytest.approx(serial.tolist(), rel=1e-12)

    # the parallel run left a complete cache on disk
    reloaded = EvalCache(str(tmp_path / "p.pkl"))
    assert len(reloaded) == len({tuple(sorted(p.items())) for p in points})


def test_parallel_equals_serial_for_a_probability_formula(tmp_path):
    """Covers pickling of calculate_probability() formulas (_components)."""
    p = ring_parent(4, 0.5, 1.0)
    n0 = SpinNetwork(Graph(p))
    child, meta = ring_child(p, 0, 2, 1.0)  # non-planar child
    formula = calculate_probability(n0, n0.transition_from_metadata(child, meta))

    payload, is_pickle = pe._formula_payload(formula)
    assert is_pickle, "probability formulas should pickle (fast path)"

    # no free spins: force several chunks by repeating keys explicitly
    todo = [()]
    store = {}
    pe.evaluate_parallel(formula, todo, store, EvalCache(str(tmp_path / "c.pkl")),
                         max_two_j=200, chunk=1, n_workers=2)
    assert store[()] == pytest.approx(formula.evaluate_numeric(), rel=1e-12)

    serial = cached_probability(formula, [{}], EvalCache(str(tmp_path / "s.pkl")),
                                report=False)
    assert store[()] == pytest.approx(serial[0], rel=1e-12)


def test_parallel_bad_points_become_nan(tmp_path):
    f = FakeFormula(fail_on={2.0})
    points = [{"x": float(x), "y": 1.0} for x in range(6)]
    values = cached_evaluate(f, points, EvalCache(str(tmp_path / "c.pkl")),
                             chunk=2, parallel=True, n_workers=2)
    assert math.isnan(values[2])
    assert [v for i, v in enumerate(values) if i != 2] == [10.0, 11.0, 13.0, 14.0, 15.0]


def test_parallel_table_size_error_propagates(tmp_path):
    f = FakeFormula(too_large={3.0})
    points = [{"x": float(x), "y": 1.0} for x in range(6)]
    cache = EvalCache(str(tmp_path / "c.pkl"))
    with pytest.raises(ValueError, match="max_two_j"):
        cached_evaluate(f, points, cache, chunk=2, parallel=True, n_workers=2)
    assert (("x", 3.0), ("y", 1.0)) not in cache.store_for(f)


def test_workers_are_reduced_to_fit_memory(monkeypatch, capsys):
    gib = 1024 ** 3
    monkeypatch.setattr(pe, "_physical_ram", lambda: 10 * gib)
    monkeypatch.setattr(pe, "measure_worker_bytes", lambda two_j: 2 * gib)
    # budget 7 GiB / 2 GiB per worker -> 3 workers
    assert pe.choose_n_workers(8, 200, payload_bytes=0, mem_fraction=0.7) == 3
    assert "reduced from 8 to 3" in capsys.readouterr().out


def test_never_more_workers_than_chunks(monkeypatch):
    monkeypatch.setattr(pe, "_physical_ram", lambda: 64 * 1024 ** 3)
    monkeypatch.setattr(pe, "measure_worker_bytes", lambda two_j: 1)
    assert pe.choose_n_workers(8, 200, 0, n_tasks=2) == 2


def test_memory_probe_is_measured_and_memoised():
    pe._WORKER_BYTES.pop(200, None)
    first = pe.measure_worker_bytes(200)
    assert first > 10 * 1024 ** 2  # an interpreter + numpy is > 10 MB
    assert pe.measure_worker_bytes(200) == first
    assert 200 in pe._WORKER_BYTES
