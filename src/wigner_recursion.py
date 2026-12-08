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
Whole families of Wigner 6j symbols by three-term recursion.

WHY: the contraction evaluator (spin_evaluator._ContractionPlan) fills
tables of 6j symbols over up to 4 summed spins. One wigxjpf call per entry
(~2 us, and slower for large j) dominated the run time. For fixed
(j2, j3, l1, l2, l3), the values

    f(j1) = {j1 j2 j3; l1 l2 l3},   j1 = j1min, j1min + 1, ..., j1max

obey the Schulten-Gordon recurrence (J. Math. Phys. 16, 1961 (1975)):

    A(j1) f(j1+1) + B(j1) f(j1) + C(j1) f(j1-1) = 0

    A(j1) = j1 E(j1+1),   C(j1) = (j1+1) E(j1),   B(j1) = F(j1)
    E(j)  = sqrt([j^2-(j2-j3)^2][(j2+j3+1)^2-j^2][j^2-(l2-l3)^2][(l2+l3+1)^2-j^2])
    F(j)  = (2j+1) { a(-a+b+c-2d) + e(a+b-c) + f(a-b+c) },
            a = j(j+1), b = j2(j2+1), c = j3(j3+1), d = l1(l1+1),
            e = l2(l2+1), f = l3(l3+1).

So a whole family costs O(length) multiply-adds instead of `length` wigxjpf
calls -- and numpy runs many families ("sequences") side by side: arrays
have shape (S, L), one row per sequence, padded to the longest length L.

STABILITY (Luscombe & Luban, Phys. Rev. E 57, 7274 (1998)): near both ends
of the range the values are small and grow towards the middle. A recursion
is stable in the direction in which the solution GROWS, so we run it
forward from j1min and backward from j1max, and glue the two halves in the
middle. Neither run knows the overall scale or sign; the caller fixes them
with ONE exact wigxjpf value per sequence (see sixj_sequences).
"""

import numpy as np


def recursion_coefficients(J, j2, j3, l1, l2, l3):
    """
    (A, B, C) of the recurrence at the spins J (arrays broadcasting
    together; usually J has shape (S, L) and the others shape (S, 1)).

    Plain floats: spins are half-integers, exactly representable. E is 0 at
    j1min (so C[:, 0] = 0) and at j1max + 1 (so A[:, length-1] = 0): the
    recurrence knows by itself where the family stops.
    """

    def E(j):
        value = (
            (j * j - (j2 - j3) ** 2)
            * ((j2 + j3 + 1) ** 2 - j * j)
            * (j * j - (l2 - l3) ** 2)
            * ((l2 + l3 + 1) ** 2 - j * j)
        )
        # Rounding can make an exact 0 slightly negative: clamp before sqrt.
        return np.sqrt(np.maximum(value, 0.0))

    a = J * (J + 1)
    b = j2 * (j2 + 1)
    c = j3 * (j3 + 1)
    d = l1 * (l1 + 1)
    e = l2 * (l2 + 1)
    f = l3 * (l3 + 1)
    A = J * E(J + 1)
    B = (2 * J + 1) * (a * (-a + b + c - 2 * d) + e * (a + b - c) + f * (a - b + c))
    C = (J + 1) * E(J)
    return A, B, C


def forward_sweep(A, B, C, f0, f1, length):
    """
    Run the recurrence UPWARDS for S sequences at once.

    Parameters
    ----------
    A, B, C : (S, L) arrays
        Coefficients at k = 0..L-1 (k = j1 - j1min); see
        recursion_coefficients.
    f0, f1 : (S,) arrays
        Starting values f[:, 0] and f[:, 1] (f1 is ignored where length < 2).
    length : (S,) int array
        Number of valid entries of each row (0 <= length <= L).

    Returns
    -------
    (S, L) array f with f[s, k] for k < length[s], and 0 beyond.

    Recurrence solved for the next value:
        f[k+1] = -(B[k] f[k] + C[k] f[k-1]) / A[k]
    """
    S, L = A.shape
    f = np.zeros((S, L))
    # Seeds only where the row has that entry (length 0: no f0, length 1:
    # no f1); `if L > 1` because column 1 does not exist when L == 1.
    f[:, 0] = np.where(length >= 1, f0, 0.0)
    if L > 1:
        f[:, 1] = np.where(length >= 2, f1, 0.0)
    for k in range(1, L - 1):
        go = k < length - 1
        f[go, k + 1] = -(B[go, k] * f[go, k] + C[go, k] * f[go, k - 1]) / A[go, k]
    return f


def backward_sweep(A, B, C, length):
    """
    Run the recurrence DOWNWARDS for S sequences at once, starting from
    f[length-1] = 1 (arbitrary scale) and f[length] = 0. Each row starts at
    its own top index, so rows are addressed with fancy indexing
    f[rows, k_rows] (one column index per row) instead of a whole column.

    Solved for the previous value:
        f[k-1] = -(A[k] f[k+1] + B[k] f[k]) / C[k]

    C[k] = (k + j1min + 1) E(j1) is never 0 for k >= 1, so there is no
    division by zero (the forward direction has one when j1min = 0).
    """
    S, L = A.shape
    # One spare zero column, so f[r, k+1] exists even at the top (= 0).
    f = np.zeros((S, L + 1))
    rows = np.arange(S)
    live = length > 0
    f[rows[live], length[live] - 1] = 1.0
    for d in range(L - 1):  # d = distance below the top of each row
        k = length - 1 - d
        go = k >= 1
        r, kk = rows[go], k[go]
        f[r, kk - 1] = -(A[r, kk] * f[r, kk + 1] + B[r, kk] * f[r, kk]) / C[r, kk]
    return f[:, :L]


def glue(forward, backward, length):
    """
    One solution from the two sweeps: forward values up to the middle index
    m = (length-1)//2, backward values (rescaled to match) above it.

    The scale is the least-squares ratio over the window m-1..m+1:
        s = sum(fwd * bwd) / sum(bwd^2)
    A single point could sit on a zero of the oscillating solution; three
    consecutive values of a non-trivial solution are never all zero.
    """
    S, L = forward.shape
    k = np.arange(L)[None, :]
    m = ((length - 1) // 2)[:, None]
    window = (np.abs(k - m) <= 1) & (k < length[:, None])
    num = np.where(window, forward * backward, 0.0).sum(axis=1)
    den = np.where(window, backward * backward, 0.0).sum(axis=1)
    scale = np.divide(num, den, out=np.zeros(S), where=den > 0)
    return np.where(k <= m, forward, backward * scale[:, None])


def sixj_sequences(two_j1min, length, two_j2, two_j3, two_l1, two_l2, two_l3, exact):
    """
    f[s, k] = {j1min_s + k, j2_s, j3_s; l1_s, l2_s, l3_s} for k < length[s].

    Arguments are (S,) integer arrays of 2j values (like wigxjpf). `exact`
    maps an (n, 6) integer array of 2j rows to their n exact 6j values; it
    is called for ONE row per sequence (the anchor: the largest entry, which
    fixes sign and scale) plus two seed rows per sequence with j1min = 0.

    Returns an (S, L) array, L = max(length), 0 beyond each row's length.
    """
    S = len(length)
    L = int(length.max(initial=0))
    if S == 0 or L == 0:
        return np.zeros((S, L))
    k = np.arange(L)[None, :]
    J = two_j1min[:, None] / 2.0 + k
    col = [x[:, None] / 2.0 for x in (two_j2, two_j3, two_l1, two_l2, two_l3)]
    A, B, C = recursion_coefficients(J, *col)

    # Seeds of the forward sweep: f0 = 1 and f1 from the recurrence at k=0
    # (its C term is 0 there). With j1min = 0, A[:, 0] = 0 * E(1) = 0 too,
    # the first step is 0/0: take both seeds exact from wigxjpf instead.
    f0 = np.ones(S)
    f1 = np.zeros(S)
    regular = A[:, 0] != 0
    f1[regular] = -B[regular, 0] / A[regular, 0]
    special = ~regular & (length >= 2)
    if special.any():
        others = np.stack(
            [two_j2, two_j3, two_l1, two_l2, two_l3], axis=1
        )[special]
        seeds = exact(
            np.vstack(
                [
                    np.column_stack([two_j1min[special], others]),
                    np.column_stack([two_j1min[special] + 2, others]),
                ]
            )
        )
        n = int(special.sum())
        f0[special], f1[special] = seeds[:n], seeds[n:]

    values = glue(
        forward_sweep(A, B, C, f0, f1, length),
        backward_sweep(A, B, C, length),
        length,
    )

    # Anchor: one exact value per sequence, at its largest entry.
    live = np.flatnonzero(length > 0)
    peak = np.abs(values[live]).argmax(axis=1)
    rows = np.column_stack(
        [two_j1min[live] + 2 * peak]
        + [x[live] for x in (two_j2, two_j3, two_l1, two_l2, two_l3)]
    )
    truth = exact(rows)
    approx = values[live, peak]
    scale = np.divide(truth, approx, out=np.zeros(len(live)), where=approx != 0)
    values[live] *= scale[:, None]
    values[k >= length[:, None]] = 0.0
    return values
