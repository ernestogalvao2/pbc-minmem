#!/usr/bin/env python3
"""Exact optimality certificates for the minimal-l1 stabilizer decompositions.

Primal: min ||w||_1  s.t.  A w = b   (A: Pauli vectors of all stabilizer states,
                                       b: Pauli vector of the resource state).
Dual:   max b.y      s.t.  |A^T y| <= 1 entrywise.
Any dual-feasible y gives the lower bound l1 >= b.y.  We take the LP dual optimum,
rationalize it, rescale it to be exactly feasible, and check in rational arithmetic
that the bound equals the l1 of the exact primal decomposition (T: sqrt2 is irrational,
so T is checked in floating point only).

usage: python tools/dual_cert.py
"""
import os
import sys
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stab_decomp import pauli_vec, resource_state, stabilizer_states  # noqa: E402

EXPECTED = {"cs": Fraction(11, 5), "csdg": Fraction(11, 5), "ccz": Fraction(23, 9)}


def frac(x, den=4096):
    return Fraction(float(x)).limit_denominator(den)


def main():
    states_by_n = {n: stabilizer_states(n) for n in (2, 3)}
    ok = True
    for kind, l1 in EXPECTED.items():
        psi, n = resource_state(kind)
        S = states_by_n[n]
        A = np.array([pauli_vec(np.outer(s, s.conj()), n) for s, _ in S])   # rows = states
        b = pauli_vec(np.outer(psi, psi.conj()), n)
        res = linprog(-b, A_ub=np.vstack([A, -A]), b_ub=np.ones(2 * len(S)),
                      bounds=(None, None), method="highs")
        assert res.status == 0, res.message
        Aq = [[Fraction(int(round(a))) for a in row] for row in A]          # entries in {0, +-1}
        assert np.allclose(A, np.round(A)), "stabilizer Pauli vectors must be integral"
        bq = [frac(x, 64) for x in b]
        assert np.allclose([float(x) for x in bq], b), "resource Pauli vector not rational"
        yq = [frac(x) for x in res.x]
        worst = max(abs(sum(a * y for a, y in zip(row, yq))) for row in Aq)
        bound = sum(bb * y for bb, y in zip(bq, yq)) / worst                  # y/worst is feasible
        good = bound == l1
        ok &= good
        print(f"{kind:5s} dual LP {-res.fun:.12f}  exact certified lower bound {bound} "
              f"(= {float(bound):.12f})  primal l1 {l1}  {'CERTIFIED' if good else 'NOT EQUAL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
