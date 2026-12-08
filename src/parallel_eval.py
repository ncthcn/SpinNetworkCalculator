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
Evaluate many DISTINCT grid points of one formula in parallel processes.

Used by src/scan_cache.cached_evaluate(..., parallel=True).  This is a
different axis of parallelism from FormulaEvaluator(backend=
"multiprocessing"): that one splits the summation of ONE evaluation and
falls back to the slow string path for calculate_probability() formulas.
Here every worker runs ordinary serial evaluate_batch() calls (fast
_components / _terms path) on its own chunk of points.

Design
------
* Worker functions are top-level in this module, because macOS starts
  workers with "spawn": a fresh interpreter that must IMPORT the function
  by name (lambdas or notebook-defined functions can't be found).
* The formula is pickled once and sent to each worker once, through the
  pool's initializer -- not with every chunk.
* Only the main process writes the cache, after each completed chunk, so
  an interrupt loses at most the chunks still running.
* The worker count is capped so the wigxjpf tables of all workers fit in
  `mem_fraction` of physical RAM (each worker allocates its own tables).
"""

import os
import pickle
import resource
import subprocess
import sys
import textwrap
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------

# Per-worker state, set once by _init_worker (one dict per process).
_WORKER: dict = {}


def _init_worker(
    payload: bytes, is_pickle: bool, max_two_j: int, log: bool = False
) -> None:
    """Runs once in each worker: rebuild the formula, silence output."""
    from src.api import Formula

    sys.stdout = open(os.devnull, "w")  # evaluator banners stay quiet
    if is_pickle:
        _WORKER["formula"] = pickle.loads(payload)
    else:
        _WORKER["formula"] = Formula._from_string(payload.decode())
    _WORKER["max_two_j"] = max_two_j
    _WORKER["log"] = log  # return log|value| (scan_cache log stores)


def _eval_chunk(keys: list) -> list:
    """Evaluate one chunk of spin tuples in a worker."""
    from src.scan_cache import evaluate_points

    return evaluate_points(
        _WORKER["formula"], keys, _WORKER["max_two_j"], log=_WORKER.get("log", False)
    )


# ---------------------------------------------------------------------------
# Memory budget
# ---------------------------------------------------------------------------

# Peak memory of one worker, measured once per max_two_j (memoisation).
_WORKER_BYTES: Dict[int, int] = {}


def _physical_ram() -> int:
    """Total RAM in bytes, from the OS (no psutil needed)."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _maxrss_bytes(value: int) -> int:
    """ru_maxrss is in bytes on macOS but in kilobytes on Linux."""
    return value if sys.platform == "darwin" else value * 1024


def measure_worker_bytes(max_two_j: int) -> int:
    """
    Peak memory of a fresh interpreter that imports the evaluator and
    allocates wigxjpf tables of size max_two_j -- i.e. what one worker
    costs before it receives its formula.  Measured in a short
    subprocess (so the tables are freed again) and memoised per max_two_j.
    """
    if max_two_j in _WORKER_BYTES:
        return _WORKER_BYTES[max_two_j]
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = textwrap.dedent(f"""
        import contextlib, io, resource
        with contextlib.redirect_stdout(io.StringIO()):
            from src.spin_evaluator import FormulaEvaluator
            FormulaEvaluator(max_two_j={max_two_j}, backend="serial")
        print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    """)
    env = dict(os.environ, PYTHONPATH=project_root)
    try:
        out = subprocess.run(
            [sys.executable, "-c", code], cwd=project_root, env=env,
            capture_output=True, text=True, timeout=300, check=True,
        )
        measured = _maxrss_bytes(int(out.stdout.strip().splitlines()[-1]))
    except (subprocess.SubprocessError, ValueError, IndexError) as exc:
        # Fall back to this process's own footprint as a rough estimate.
        warnings.warn(f"Could not measure worker memory ({exc}); estimating.")
        own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        measured = _maxrss_bytes(own)
    _WORKER_BYTES[max_two_j] = measured
    return measured


def choose_n_workers(
    requested: Optional[int], max_two_j: int, payload_bytes: int,
    mem_fraction: float = 0.7, n_tasks: Optional[int] = None,
) -> int:
    """
    Number of workers: the request (default cpu_count - 2, keeping the
    notebook responsive), lowered so that all workers fit in
    mem_fraction x physical RAM, and never more than there are chunks.
    Prints why when it lowers the request.
    """
    if requested is None:
        requested = max(1, (os.cpu_count() or 2) - 2)
    # The formula is unpickled in each worker: count it a few times over
    # for the Python objects it expands into.
    per_worker = measure_worker_bytes(max_two_j) + 4 * payload_bytes
    budget = int(mem_fraction * _physical_ram())
    fit = max(1, budget // per_worker)
    n = max(1, min(requested, fit))
    gib = 1024 ** 3
    print(f"    workers: {n} x ~{per_worker / gib:.2f} GB "
          f"(max_two_j={max_two_j}) = ~{n * per_worker / gib:.2f} GB "
          f"of {budget / gib:.1f} GB budget")
    if n < requested:
        print(f"    reduced from {requested} to {n} workers to stay within "
              f"{mem_fraction:.0%} of RAM")
    if n_tasks is not None:
        n = max(1, min(n, n_tasks))
    return n


# ---------------------------------------------------------------------------
# Main-process driver
# ---------------------------------------------------------------------------


def _formula_payload(formula):
    """(bytes, is_pickle): the pickled formula, or its text as a fallback."""
    try:
        payload = pickle.dumps(formula, protocol=pickle.HIGHEST_PROTOCOL)
        pickle.loads(payload)  # make sure it round-trips
        return payload, True
    except Exception as exc:  # noqa: BLE001 -- any pickling failure
        warnings.warn(
            f"Formula could not be pickled ({exc}); sending its text "
            "instead.  Workers will use the slower string evaluation path."
        )
        return formula._formula_string.encode(), False


def evaluate_parallel(
    formula,
    todo: Sequence[tuple],
    store: dict,
    cache,
    max_two_j: int,
    chunk: int = 10,
    n_workers: Optional[int] = None,
    mem_fraction: float = 0.7,
    log: bool = False,
) -> None:
    """
    Evaluate the spin tuples `todo` in worker processes, writing each
    finished chunk into `store` (the formula's dict inside `cache`) and
    saving `cache` to disk right away.

    On KeyboardInterrupt the pending chunks are cancelled, the running
    workers are stopped, and the interrupt is re-raised; every chunk that
    finished before is already on disk.
    """
    chunks: List[list] = [list(todo[i:i + chunk]) for i in range(0, len(todo), chunk)]
    payload, is_pickle = _formula_payload(formula)
    n = choose_n_workers(n_workers, max_two_j, len(payload), mem_fraction,
                         n_tasks=len(chunks))

    pool = ProcessPoolExecutor(
        max_workers=n,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(payload, is_pickle, max_two_j, log),
    )
    done_points = 0
    try:
        # Future -> its chunk, so a finished result knows its keys.
        pending = {pool.submit(_eval_chunk, c): c for c in chunks}
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                keys = pending.pop(fut)
                store.update(zip(keys, fut.result()))  # re-raises worker errors
                cache.save()
                done_points += len(keys)
                print(f"    {done_points}/{len(todo)} done")
    except BaseException:
        # Jupyter's Interrupt reaches only the kernel, not the workers:
        # stop them explicitly, or they would finish their chunks unseen.
        # (_processes is private, hence the getattr guard.)
        for proc in list((getattr(pool, "_processes", None) or {}).values()):
            proc.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
