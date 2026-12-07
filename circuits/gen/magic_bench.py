#!/usr/bin/env python3
"""magic_bench.py — Toffoli-rich benchmark circuits for PBC_cpp_magic (M4).

Every circuit is emitted in up to three forms implementing the SAME unitary:

  ccz : Toffoli as `ccx` (one CCZ gadget = 3 magic qubits), CCZ as `ccz`;
  rel : Toffolis whose relative phase cancels elsewhere (compute/uncompute pairs;
        in mcx_dirty all Toffolis not acting on the target) as the 4-T
        relative-phase Toffoli (Margolus gate; Qiskit `rccx`), all others as 7-T
        (form omitted for the cascade, which has no such Toffolis);
  7t  : every Toffoli/CCZ as the 7-T decomposition (Nielsen & Chuang Fig. 4.9).

Families (qubit 0 first; every circuit measures all qubits at the end):
  cascade   two passes of ccx(i,i+1,i+2), no pairs;
  mcx_clean k-control Toffoli, V-chain with k-2 clean auxiliary qubits (2k-3 Toffolis);
  mcx_dirty k-control Toffoli, Barenco et al. Lemma 7.2 with k-2 borrowed qubits (4(k-2));
  cuccaro   n-bit ripple-carry adder of Cuccaro et al., quant-ph/0410184 (2n Toffolis);
  grover    n-qubit search, oracle + diffusion with V-chain multi-controlled Z.
Clifford "prep" and "readout" layers around the core make the output distribution
phase-sensitive (used by the chi-squared validation); they contain no magic.

Extra family, NOT among the 52 benchmarks (written by --adders, to circuits/adders/):
  and_adder n-bit ripple-carry adder with temporary logical-AND qubits (Gidney,
            arXiv:1709.06648), written as a unitary circuit; the AND qubits are not read
            out, so --free-groups removes every uncompute written as ccx (see
            run_adders.py, README). Its rel form = 4-T AND computes + ccx uncomputes.

usage: magic_bench.py <outdir>            write all circuits
       magic_bench.py <outdir> --check    also verify the forms are equal (numpy)
       magic_bench.py <outdir> --adders [--check]   write (and check) the and_adder family
"""
import itertools
import math
import os
import sys

import numpy as np

FORMS = ("ccz", "rel", "7t")


class Circ:
    def __init__(self, n, form):
        self.n, self.form, self.ops = n, form, []
        self.has_rel = False
        self.meas = None                      # qubits read out (None = all, in order)

    def g(self, op, *qs):
        self.ops.append((op, qs))

    def h(self, q): self.g("h", q)
    def s(self, q): self.g("s", q)
    def cx(self, a, b): self.g("cx", a, b)

    def x(self, q):                       # X = H S S H (no `x` in the input gate set)
        self.h(q); self.s(q); self.s(q); self.h(q)

    def _ccz7(self, a, b, c):             # CCZ, 7 T (N&C Fig. 4.9 without the H's)
        g = self.g
        g("cx", b, c); g("tdg", c); g("cx", a, c); g("t", c); g("cx", b, c); g("tdg", c)
        g("cx", a, c); g("t", b); g("t", c); g("cx", a, b); g("t", a); g("tdg", b); g("cx", a, b)

    def _rccx(self, a, b, c):             # relative-phase Toffoli, 4 T; self-inverse
        g = self.g
        g("h", c); g("t", c); g("cx", b, c); g("tdg", c); g("cx", a, c); g("t", c)
        g("cx", b, c); g("tdg", c); g("h", c)

    def toffoli(self, a, b, c, rel_ok=False):
        # rel_ok: a relative-phase Toffoli is valid at this position (its phase is
        # cancelled elsewhere in the circuit); checked numerically by --check.
        self.has_rel |= rel_ok
        if self.form == "ccz":
            self.g("ccx", a, b, c)
        elif self.form == "rel" and rel_ok:
            self._rccx(a, b, c)
        else:
            self.h(c); self._ccz7(a, b, c); self.h(c)

    def ccz(self, a, b, c):
        if self.form == "ccz":
            self.g("ccz", a, b, c)
        else:
            self._ccz7(a, b, c)

    def and_compute(self, a, b, c):
        # c <- a AND b, for c in |0> (temporary logical AND). rel: the 4-T relative-phase
        # Toffoli maps |110> to i|111> and fixes the other inputs with c = 0, so S^dag on c
        # makes it exact on this subspace (Jones, arXiv:1212.5069).
        self.has_rel = True                   # (in every form, as toffoli() does: keeps "rel")
        if self.form == "rel":
            self._rccx(a, b, c); self.s(c); self.s(c); self.s(c)
        else:
            self.toffoli(a, b, c)

    def and_uncompute(self, a, b, c):
        # c <- c xor (a AND b), for c = a AND b (c returns to |0>). rel: written as ccx, because
        # --free-groups removes an unread uncompute only when it is one CCZ block (then no CCZ
        # state is consumed); written in T gates (7-T, or S + the 4-T relative-phase Toffoli,
        # which is exact here) it keeps 3-5 T gates (NOTES.md, "Temporary-AND adder").
        self.has_rel = True
        if self.form == "rel":
            self.g("ccx", a, b, c)
        else:
            self.toffoli(a, b, c)

    def qasm(self):
        meas = list(range(self.n)) if self.meas is None else list(self.meas)
        out = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{self.n}];", f"creg c[{len(meas)}];"]
        for op, qs in self.ops:
            out.append(f"{op} " + ",".join(f"q[{q}]" for q in qs) + ";")
        out += [f"measure q[{q}] -> c[{i}];" for i, q in enumerate(meas)]
        return "\n".join(out) + "\n"


# ── families ──────────────────────────────────────────────────────────────────
# Each builder takes (size, form, core) and returns a Circ; core=True omits the
# Clifford prep/readout layers (used for the classical-function checks).

def cascade(n, form, core=False):
    c = Circ(n, form)
    if not core:
        for q in range(n):
            if q % 3 != 2: c.h(q)
    for _ in range(2):
        for i in range(n - 2):
            c.toffoli(i, i + 1, i + 2)
    if not core:
        for q in range(n):
            if q % 3 == 0: c.h(q)
    return c


def mcx_clean(k, form, core=False):
    ctl = list(range(k)); aux = list(range(k, 2 * k - 2)); tgt = 2 * k - 2
    c = Circ(2 * k - 1, form)
    if not core:
        for q in ctl: c.h(q)
        c.h(tgt); c.s(tgt)
    chain = [(ctl[0], ctl[1], aux[0])] + [(ctl[j + 1], aux[j - 1], aux[j]) for j in range(1, k - 2)]
    for t in chain: c.toffoli(*t, rel_ok=True)
    c.toffoli(ctl[k - 1], aux[k - 3], tgt)
    for t in reversed(chain): c.toffoli(*t, rel_ok=True)
    if not core:
        for q in ctl: c.h(q)
        c.h(tgt)
    return c


def mcx_dirty(k, form, core=False):
    ctl = list(range(k)); b = list(range(k, 2 * k - 2)); tgt = 2 * k - 2
    c = Circ(2 * k - 1, form)
    if not core:
        for q in ctl: c.h(q)
        for q in b + [tgt]: c.h(q); c.s(q)
    for _ in range(2):   # only the two Toffolis on the target must be exact
        c.toffoli(ctl[k - 1], b[k - 3], tgt)
        for i in range(k - 2, 1, -1): c.toffoli(ctl[i], b[i - 2], b[i - 1], rel_ok=True)
        c.toffoli(ctl[0], ctl[1], b[0], rel_ok=True)
        for i in range(2, k - 1): c.toffoli(ctl[i], b[i - 2], b[i - 1], rel_ok=True)
    if not core:
        for q in ctl + b + [tgt]: c.h(q)
    return c


def cuccaro(n, form, core=False):
    cin, z = 0, 2 * n + 1
    bq = [1 + 2 * i for i in range(n)]; aq = [2 + 2 * i for i in range(n)]
    c = Circ(2 * n + 2, form)
    if not core:
        for q in aq + bq: c.h(q)
        c.h(z); c.s(z)

    def maj(x, y, w): c.cx(w, y); c.cx(w, x); c.toffoli(x, y, w, rel_ok=True)
    def uma(x, y, w): c.toffoli(x, y, w, rel_ok=True); c.cx(w, x); c.cx(x, y)

    maj(cin, bq[0], aq[0])
    for i in range(1, n): maj(aq[i - 1], bq[i], aq[i])
    c.cx(aq[n - 1], z)
    for i in range(n - 1, 0, -1): uma(aq[i - 1], bq[i], aq[i])
    uma(cin, bq[0], aq[0])
    if not core:
        for q in aq + [z]: c.h(q)
    return c


def and_adder(n, form, core=False):
    """n-bit ripple-carry adder with temporary logical-AND qubits (Gidney, arXiv:1709.06648),
    written as a UNITARY circuit: carry i is computed into a fresh AND qubit t_i in |0> by a
    Toffoli and uncomputed later by the same Toffoli; t_i ends in |0> and is NOT read out.
    Same function as cuccaro(n): (a, b, z) -> (a, a + b mod 2^n, z xor carry-out).
    Qubits a_i = 2i, b_i = 2i + 1, z = 2n, t_i = 2n + 1 + i (n AND qubits, 3n + 1 in all).
    Forms: ccz, 7t as usual; rel = every AND compute as the 4-T relative-phase Toffoli plus
    S^dag on t_i (exact because t_i starts in |0>, Circ.and_compute), every uncompute as ccx
    (removed by --free-groups, so only T states are consumed: 4 per AND).
    Up pass: t_i = MAJ(a_i, b_i, t_{i-1}) via (a_i + c)(b_i + c) + c."""
    a = [2 * i for i in range(n)]; b = [2 * i + 1 for i in range(n)]; z = 2 * n
    t = [2 * n + 1 + i for i in range(n)]
    c = Circ(3 * n + 1, form)
    if not core:
        for q in a + b: c.h(q)
        c.h(z); c.s(z)
    c.and_compute(a[0], b[0], t[0])
    for i in range(1, n):
        c.cx(t[i - 1], a[i]); c.cx(t[i - 1], b[i])
        c.and_compute(a[i], b[i], t[i])
        c.cx(t[i - 1], t[i])
    c.cx(t[n - 1], z)
    for i in range(n - 1, 0, -1):
        c.cx(t[i - 1], t[i])
        c.and_uncompute(a[i], b[i], t[i])
        c.cx(t[i - 1], a[i]); c.cx(a[i], b[i])
    c.and_uncompute(a[0], b[0], t[0])
    c.cx(a[0], b[0])
    if not core:
        for q in a + [z]: c.h(q)
    c.meas = list(range(2 * n + 1))       # the AND qubits are not read out
    return c


GROVER_MARK = {3: 0b101, 4: 0b1011, 5: 0b10110}


def grover(n, form, core=False):
    nx = max(0, n - 3)
    c = Circ(n + nx, form)
    qs = list(range(n)); aux = list(range(n, n + nx))

    def mcz():
        if n == 3:
            c.ccz(0, 1, 2); return
        chain = [(qs[0], qs[1], aux[0])] + [(qs[j + 1], aux[j - 1], aux[j]) for j in range(1, n - 3)]
        for t in chain: c.toffoli(*t, rel_ok=True)
        c.ccz(aux[n - 4], qs[n - 2], qs[n - 1])
        for t in reversed(chain): c.toffoli(*t, rel_ok=True)

    m = GROVER_MARK[n]
    for q in qs: c.h(q)
    for _ in range(int(math.pi / 4 * math.sqrt(2 ** n))):
        zeros = [q for q in qs if not (m >> q) & 1]
        for q in zeros: c.x(q)
        mcz()
        for q in zeros: c.x(q)
        for q in qs: c.h(q); c.x(q)
        mcz()
        for q in qs: c.x(q); c.h(q)
    return c


FAMILIES = {
    "cascade":   (cascade,   [4, 6, 8, 10]),
    "mcx_clean": (mcx_clean, [3, 4, 6, 8]),
    "mcx_dirty": (mcx_dirty, [3, 4, 5, 6]),
    "cuccaro":   (cuccaro,   [2, 3, 4, 6]),
    "grover":    (grover,    [3, 4, 5]),
}

# --adders only (kept out of circuits/bench/, whose 52 circuits the tests and tables count)
ADDER_FAMILIES = {
    "and_adder": (and_adder, [2, 3, 4, 6, 8, 10, 12]),
}


# ── exact simulation (batched statevector) ─────────────────────────────────────

_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_ONE = {"h": _H, "s": np.diag([1, 1j]), "t": np.diag([1, np.exp(1j * np.pi / 4)]),
        "tdg": np.diag([1, np.exp(-1j * np.pi / 4)])}
_PHASE = {"ccz": -1, "cs": 1j, "csdg": -1j}


def apply(psi, n, op, qs):
    """psi has shape (2,)*n + (batch,)."""
    if op in _ONE:
        a = qs[0]
        return np.moveaxis(np.tensordot(_ONE[op], psi, axes=([1], [a])), 0, a)
    if op in ("cx", "ccx"):
        *ctl, t = qs
        idx = [slice(None)] * (n + 1)
        for q in ctl: idx[q] = 1
        tt = t - sum(t > q for q in ctl)
        psi = psi.copy(); psi[tuple(idx)] = np.flip(psi[tuple(idx)], axis=tt)
        return psi
    if op in _PHASE:
        idx = [slice(None)] * (n + 1)
        for q in qs: idx[q] = 1
        psi = psi.copy(); psi[tuple(idx)] *= _PHASE[op]
        return psi
    raise ValueError(op)


def run(c, psi):
    for op, qs in c.ops:
        psi = apply(psi, c.n, op, qs)
    return psi


def distribution(c):
    """Exact output distribution: outcome string (char j = qubit j) -> probability."""
    psi = np.zeros((2,) * c.n + (1,), complex); psi[(0,) * c.n] = 1
    p = np.abs(run(c, psi)[..., 0]) ** 2
    return {"".join(map(str, b)): float(p[b]) for b in np.ndindex(*([2] * c.n)) if p[b] > 1e-12}


def same_unitary(c1, c2, rng):
    """True if c1, c2 agree up to a global phase (full unitary if n <= 10, else 4 random states)."""
    n = c1.n
    if n <= 10:
        psi = np.eye(2 ** n, dtype=complex).reshape((2,) * n + (2 ** n,))
    else:
        psi = rng.normal(size=(2 ** n, 4)) + 1j * rng.normal(size=(2 ** n, 4))
        psi = (psi / np.linalg.norm(psi, axis=0)).reshape((2,) * n + (4,))
    a = run(c1, psi).reshape(2 ** n, -1); b = run(c2, psi).reshape(2 ** n, -1)
    ov = np.vdot(a[:, 0], b[:, 0]); ph = ov / abs(ov)
    return np.allclose(a * ph, b, atol=1e-9)


def same_on_clean(c1, c2, clean, rng):
    """Like same_unitary, restricted to the inputs with the qubits in `clean` in |0> (every
    such basis state if at most 10 qubits are free, else 4 random states of the subspace)."""
    n = c1.n
    free = [q for q in range(n) if q not in clean]
    k = len(free)
    if k <= 10:
        coef = np.eye(2 ** k, dtype=complex)
    else:
        coef = rng.normal(size=(2 ** k, 4)) + 1j * rng.normal(size=(2 ** k, 4))
        coef /= np.linalg.norm(coef, axis=0)
    psi = np.zeros((2,) * n + (coef.shape[1],), dtype=complex)
    for x in range(2 ** k):
        idx = [0] * n
        for j, q in enumerate(free):
            idx[q] = (x >> (k - 1 - j)) & 1
        psi[tuple(idx)] = coef[x]
    a = run(c1, psi).reshape(2 ** n, -1); b = run(c2, psi).reshape(2 ** n, -1)
    ov = np.vdot(a[:, 0], b[:, 0]); ph = ov / abs(ov)
    return np.allclose(a * ph, b, atol=1e-9)


def check_and_adder():
    """Classical truth table of the CCX-form core: a + b, carry into z, AND qubits back to 0."""
    for nb in [2, 3, 4, 5]:
        c = and_adder(nb, "ccz", core=True)
        for x in itertools.product([0, 1], repeat=2 * nb + 1):
            a = sum(x[2 * i] << i for i in range(nb)); b = sum(x[2 * i + 1] << i for i in range(nb))
            y = classical_map(c, tuple(x) + (0,) * nb)
            assert all(y[2 * i] == x[2 * i] for i in range(nb)), (nb, x)
            assert sum(y[2 * i + 1] << i for i in range(nb)) == (a + b) % (1 << nb), (nb, x)
            assert y[2 * nb] == x[2 * nb] ^ ((a + b) >> nb) and not any(y[2 * nb + 1:]), (nb, x)
    print("and_adder truth tables (n = 2..5, AND qubits return to 0): OK")


def classical_map(c, x):
    """Image of basis state x (tuple of bits) under a circuit of cx/ccx/x gates only."""
    x = list(x)
    for op, qs in c.ops:
        if op == "cx": x[qs[1]] ^= x[qs[0]]
        elif op == "ccx": x[qs[2]] ^= x[qs[0]] & x[qs[1]]
        else: raise ValueError(op)
    return tuple(x)


def check_functions():
    """Classical truth tables of the CCX-form cores (validates the constructions)."""
    for k in [3, 4, 5, 6]:
        for fam in (mcx_clean, mcx_dirty):
            c = fam(k, "ccz", core=True); n = c.n
            for x in itertools.product([0, 1], repeat=n):
                if fam is mcx_clean and any(x[k:2 * k - 2]): continue   # clean auxiliary
                y = list(x); y[n - 1] ^= int(all(x[:k]))
                assert classical_map(c, x) == tuple(y), (fam.__name__, k, x)
    for nb in [2, 3, 4]:
        c = cuccaro(nb, "ccz", core=True)
        for x in itertools.product([0, 1], repeat=c.n):
            if x[0] or x[-1]: continue                                # carry in = z = 0
            a = sum(x[2 + 2 * i] << i for i in range(nb)); b = sum(x[1 + 2 * i] << i for i in range(nb))
            y = classical_map(c, x)
            s = sum(y[1 + 2 * i] << i for i in range(nb)) + (y[-1] << nb)
            assert s == a + b and all(y[2 + 2 * i] == x[2 + 2 * i] for i in range(nb)), (nb, x)
    for n, m in GROVER_MARK.items():
        d = distribution(grover(n, "ccz"))
        best = max(d, key=d.get)
        assert best[:n] == "".join(str((m >> q) & 1) for q in range(n)) and d[best] > 0.9, (n, best)
    print("classical truth tables + Grover peaks: OK")


def main():
    outdir = sys.argv[1]
    check = "--check" in sys.argv
    rng = np.random.default_rng(1)
    if "--adders" in sys.argv:
        # AND qubits start in |0> and are not read out: the forms agree on that subspace only
        if check:
            check_and_adder()
        for fam, (builder, sizes) in ADDER_FAMILIES.items():
            os.makedirs(os.path.join(outdir, fam), exist_ok=True)
            for size in sizes:
                circs = {f: builder(size, f) for f in FORMS}
                for f, c in circs.items():
                    with open(os.path.join(outdir, fam, f"{fam}_{size}_{f}.qasm"), "w") as fh:
                        fh.write(c.qasm())
                if check and circs["ccz"].n > 20:          # statevector of 2^n amplitudes
                    print(f"{fam:10s} {size:2d}  n={circs['ccz'].n:2d}  (too large for the check: skipped)", flush=True)
                elif check:
                    clean = [q for q in range(circs["ccz"].n) if q not in circs["ccz"].meas]
                    res = {f: same_on_clean(circs["ccz"], c, clean, rng) for f, c in circs.items() if f != "ccz"}
                    print(f"{fam:10s} {size:2d}  n={circs['ccz'].n:2d}  " +
                          "  ".join(f"{f}=={'ccz' if ok else 'ccz FAILED'}" for f, ok in res.items()) +
                          "  (inputs with the AND qubits in |0>)", flush=True)
        return
    if check:
        check_functions()
    for fam, (builder, sizes) in FAMILIES.items():
        os.makedirs(os.path.join(outdir, fam), exist_ok=True)
        for size in sizes:
            circs = {f: builder(size, f) for f in FORMS}
            if not circs["ccz"].has_rel:
                del circs["rel"]
            for f, c in circs.items():
                with open(os.path.join(outdir, fam, f"{fam}_{size}_{f}.qasm"), "w") as fh:
                    fh.write(c.qasm())
            if check:
                res = {f: same_unitary(circs["ccz"], c, rng) for f, c in circs.items() if f != "ccz"}
                print(f"{fam:10s} {size:2d}  n={circs['ccz'].n:2d}  " +
                      "  ".join(f"{f}=={'ccz' if ok else 'ccz FAILED'}" for f, ok in res.items()))


if __name__ == "__main__":
    main()
