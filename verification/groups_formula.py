"""Session 2 (A3): independent exact check of the restriction of a commuting group of pi/8
rotations to the branches of a subgroup F (not using groups.py / rotframe.py).

Random instance: n <= 4 qubits, random Clifford U (H, S, CX word), members R_r = s_r U Z^{a_r} U^dag
(random signs s_r, random a_r != 0, repetitions allowed), coefficients c_r in {1..7};
G = prod_r exp(i pi/8 c_r (1 - R_r)). F = <f_1, f_2> with f_i random products of members.
For every branch y (joint eigenspace Pi_y of the f_i, if nonzero):
   classes mod F: R_r ~ R_s iff R_r R_s in +-F; representative = first member; eps_r = +-1 with
   R_r Pi_y = eps_r R_rep Pi_y; classes inside F act as scalars on Pi_y.
   claim:  G Pi_y = e^{i phi} prod_{classes not in F} exp(i pi/8 C_k (1 - R_k)) Pi_y,
           C_k = sum_{r in k} eps_r c_r ;  #non-Clifford factors = #classes with odd sum c_r.
CONTROL (must FAIL on some branches): C_k = sum c_r without the signs eps_r.
Usage: quantum-venv/bin/python groups_formula.py [n_inst] [seed]
"""
import sys
import numpy as np

NI = int(sys.argv[1]) if len(sys.argv) > 1 else 500
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
I2 = np.eye(2, dtype=complex)
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.diag([1, 1j])


def kron_list(ms):
    out = np.array([[1]], dtype=complex)
    for m in ms:
        out = np.kron(out, m)
    return out


def one(n, q, U):
    return kron_list([U if i == q else I2 for i in range(n)])


def cx(n, c, t):
    d = 2 ** n
    M = np.zeros((d, d), dtype=complex)
    for b in range(d):
        bits = [(b >> (n - 1 - i)) & 1 for i in range(n)]
        if bits[c]:
            bits[t] ^= 1
        M[sum(v << (n - 1 - i) for i, v in enumerate(bits)), b] = 1
    return M


def rand_clifford(n):
    U = np.eye(2 ** n, dtype=complex)
    for _ in range(6 * n):
        r = rng.random()
        if r < 0.35:
            U = one(n, int(rng.integers(n)), H) @ U
        elif r < 0.6:
            U = one(n, int(rng.integers(n)), S) @ U
        elif n > 1:
            c, t = rng.choice(n, 2, replace=False)
            U = cx(n, int(c), int(t)) @ U
    return U


def zpauli(n, a):
    return kron_list([Z if a[i] else I2 for i in range(n)])


def rot(R, c):
    d = R.shape[0]
    P_minus = (np.eye(d) - R) / 2
    return np.eye(d) + (np.exp(1j * np.pi / 4 * c) - 1) * P_minus     # exp(i pi/8 c (1-R))


def eq_up_to_phase(A, B, tol=1e-9):
    i = np.unravel_index(np.argmax(np.abs(B)), B.shape)
    if abs(B[i]) < tol:
        return np.allclose(A, 0, atol=tol)
    ph = A[i] / B[i]
    return abs(abs(ph) - 1) < 1e-7 and np.allclose(A, ph * B, atol=1e-8)


def main():
    stats = dict(inst=0, branches=0, ok=0, bad=0, ctrl_bad=0, tcount_ok=0, tcount_bad=0)
    for _ in range(NI):
        n = int(rng.integers(2, 5))
        U = rand_clifford(n)
        m = int(rng.integers(2, 7))
        avecs = []
        for _ in range(m):
            a = rng.integers(0, 2, n)
            while not a.any():
                a = rng.integers(0, 2, n)
            avecs.append(a)
        sg = rng.choice([1, -1], m)
        Rs = [sg[r] * U @ zpauli(n, avecs[r]) @ U.conj().T for r in range(m)]
        cs = rng.integers(1, 8, m)
        G = np.eye(2 ** n, dtype=complex)
        for R, c in zip(Rs, cs):
            G = rot(R, c) @ G
        # F: products of random subsets of members (unsigned bookkeeping via a-vectors)
        nf = int(rng.integers(1, 3))
        fsub = [rng.integers(0, 2, m) for _ in range(nf)]
        fs, fa = [], []
        for sub in fsub:
            P = np.eye(2 ** n, dtype=complex); a = np.zeros(n, int)
            for r in range(m):
                if sub[r]:
                    P = P @ Rs[r]; a = (a + avecs[r]) % 2
            fs.append(P); fa.append(a)
        # F as a set of a-vectors (span)
        span = {tuple(np.zeros(n, int))}
        for a in fa:
            span |= {tuple((np.array(s) + a) % 2) for s in span}
        stats["inst"] += 1
        # classes mod F
        rep, cls = [], []
        for r in range(m):
            if tuple(avecs[r]) in span:
                cls.append(-1)
                continue
            for k, r0 in enumerate(rep):
                if tuple((avecs[r] + avecs[r0]) % 2) in span:
                    cls.append(k); break
            else:
                rep.append(r); cls.append(len(rep) - 1)
        for y in range(2 ** nf):
            Pi = np.eye(2 ** n, dtype=complex)
            for i, f in enumerate(fs):
                Pi = Pi @ (np.eye(2 ** n) + (-1) ** ((y >> i) & 1) * f) / 2
            if np.linalg.norm(Pi) < 1e-9:
                continue
            stats["branches"] += 1
            C = np.zeros(len(rep)); Cu = np.zeros(len(rep))
            for r in range(m):
                k = cls[r]
                if k < 0:
                    continue
                M = Rs[r] @ Rs[rep[k]] @ Pi          # = eps_r Pi
                eps = np.real(np.trace(M)) / np.real(np.trace(Pi))
                assert abs(abs(eps) - 1) < 1e-9 and np.allclose(M, eps * Pi, atol=1e-9)
                C[k] += eps * cs[r]; Cu[k] += cs[r]
            rhs = np.eye(2 ** n, dtype=complex); rhs_u = rhs.copy()
            for k, r0 in enumerate(rep):
                rhs = rot(Rs[r0], C[k]) @ rhs
                rhs_u = rot(Rs[r0], Cu[k]) @ rhs_u
            if eq_up_to_phase(G @ Pi, rhs @ Pi):
                stats["ok"] += 1
            else:
                stats["bad"] += 1
            if not eq_up_to_phase(G @ Pi, rhs_u @ Pi):
                stats["ctrl_bad"] += 1
            # T count: odd classes
            odd = sum(int(round(C[k])) % 2 for k in range(len(rep)))
            oddu = sum(int(sum(cs[r] for r in range(m) if cls[r] == k)) % 2 for k in range(len(rep)))
            stats["tcount_ok" if odd == oddu else "tcount_bad"] += 1
    for k, v in stats.items():
        print(f"{k:12s} {v}")
    print("RESULT:", "PASS" if stats["bad"] == 0 and stats["tcount_bad"] == 0 else "FAIL",
          "| CONTROL (signs dropped) wrong on", stats["ctrl_bad"], "branches (must be > 0)")


if __name__ == "__main__":
    main()
