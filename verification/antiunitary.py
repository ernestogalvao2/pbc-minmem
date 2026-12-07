"""Session 2 (A7): the antiunitary miss, checked exactly.

Rotation frame on 2 qubits, input |00>:
    G1 = diagonal function of X1 (random phases), G2 = of X2 (the element tested), G3 = of Y1Y2,
    readout O = X1 Y2.
(1) brute force over a in F_2^2: no decomposition X2 = Z^a h passes the single-pass test; the same
    for X1 and Y1Y2 (so the closure = single pass = nothing).
(2) dephasing in X2 right after G2 leaves the law of O unchanged for random phases (max deviation).
(3) CONTROL (must change the law): dephasing in X1 right after G1.
Usage: quantum-venv/bin/python antiunitary.py [n_draws] [seed]
"""
import sys
import numpy as np

ND = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
I = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
P1 = {"I": I, "X": X, "Y": Y, "Z": Z}


def pauli(s):
    return np.kron(P1[s[0]], P1[s[1]]).astype(complex)


def sym(s, t):  # symplectic product of two-letter Pauli strings
    anti = sum(1 for a, b in zip(s, t) if a != "I" and b != "I" and a != b)
    return anti % 2


def mul(s, t):
    tab = {("I", c): c for c in "IXYZ"}
    tab.update({(c, "I"): c for c in "IXYZ"})
    tab.update({(c, c): "I" for c in "XYZ"})
    tab.update({("X", "Y"): "Z", ("Y", "X"): "Z", ("Y", "Z"): "X", ("Z", "Y"): "X",
                ("X", "Z"): "Y", ("Z", "X"): "Y"})
    return "".join(tab[(a, b)] for a, b in zip(s, t))


def free(R, before, after):
    for a in ["II", "IZ", "ZI", "ZZ"]:
        h = mul(a, R)
        if all(sym(a, B) == 0 for B in before) and all(sym(h, A) == 0 for A in after):
            return a
    return None


def diag_fn(Pstr, ph):
    P = pauli(Pstr)
    return np.exp(1j * ph[0]) * (np.eye(4) + P) / 2 + np.exp(1j * ph[1]) * (np.eye(4) - P) / 2


def deph(rho, Pstr):
    P = pauli(Pstr)
    return (rho + P @ rho @ P) / 2


def law(phs, dephase_after=None):
    psi = np.zeros(4, complex); psi[0] = 1
    rho = np.outer(psi, psi.conj())
    for j, (ax, ph) in enumerate(zip(["XI", "IX", "YY"], phs)):
        U = diag_fn(ax, ph)
        rho = U @ rho @ U.conj().T
        if dephase_after and dephase_after[0] == j:
            rho = deph(rho, dephase_after[1])
    O = pauli("XY")
    return np.real(np.trace((np.eye(4) + O) / 2 @ rho))


def main():
    axes, outs = ["XI", "IX", "YY"], ["XY"]
    for j, R in enumerate(axes):
        a = free(R, axes[: j + 1], axes[j + 1:] + outs)
        print(f"single-pass test for {R} at gate {j + 1}: {'free, a=' + a if a else 'NOT free'}")
    dmax = cmax = 0.0
    for _ in range(ND):
        phs = rng.uniform(0, 2 * np.pi, (3, 2))
        p = law(phs)
        dmax = max(dmax, abs(law(phs, (1, "IX")) - p))
        cmax = max(cmax, abs(law(phs, (0, "XI")) - p))
    print(f"max |law change| dephasing IX after G2 over {ND} draws: {dmax:.2e} (harmless: ~1e-16)")
    print(f"CONTROL max |law change| dephasing XI after G1: {cmax:.3f} (must be > 0)")


if __name__ == "__main__":
    main()
