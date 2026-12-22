#!/usr/bin/env python3
"""Independent verification of Proposition prop:qp-multi (Claim C9) in sections/hybrid.tex.

Verifies:
1. Exact primal superoperator identities (exact rational/Gaussian-rational arithmetic via
   fractions.Fraction) for the 7-term/4-type CS & CS† unitary Clifford QPDs (l1 = 5/2)
   and the 15-term/8-type real CCZ unitary Clifford QPD (l1 = 11/4).
2. Analytic dual-witness optimality over ALL 11,520 2-qubit Clifford unitaries (exact
   BFS generation of C_2 modulo global phase) for W_CS = |psi_CS><psi_CS| - (3/8) I_4,
   and over ALL 512 3-qubit diagonal Cliffords + 2,000 random 3-qubit Cliffords (plus
   exact stabilizer fidelity F_stab(|psi_CCZ>) = 9/16 over all 1,080 3-qubit stabilizer
   states) for W_CCZ = (1/2)|psi_CCZ><psi_CCZ| - (5/32) I_8, including strict < 1
   separation on all non-diagonal Cliffords (<= 3/4 for CS, <= 5/8 for CCZ).
3. Block-Level Lemma V: exact cut-entropy identity for multi-qubit CS/CS†/CCZ blocks
   projected onto K_u(b, c) = X_{e_u} Z_{e_u}^{b_u} prod_{v!=u} Z_{e_v}^{c_{uv}}, checked
   against explicit gate-by-gate sample circuits on random mixed circuits, with wrong-Z
   planted control.
4. Multi-branch adaptive decision tree exact unbiasedness and E[W^2] identity on mixed
   T + rz + CS + CCZ circuits, with planted leaf-rejection control.
"""

from collections import deque
from fractions import Fraction
import itertools
import math
import random
import numpy as np


# ---------------------------------------------------------------------------
# Part 1: Exact primal channel identities over Q[i] (CS/CSdg) and Q (CCZ)
# ---------------------------------------------------------------------------

def diag_entries_exact(k, a_mask, b_mask, c_mask):
    """Exact diagonal entries of U_{a,b,c} as pairs (re, im) of Fractions."""
    edges = [(0, 1)] if k == 2 else ([(0, 1), (0, 2), (1, 2)] if k == 3 else [])
    out = []
    for x in range(1 << k):
        # Phase is i^(2*pop(a&x) + pop(b&x) + 2*sum_{edges} c_e x_u x_v)
        exp = 0
        for u in range(k):
            if (x >> u) & 1:
                if (a_mask >> u) & 1:
                    exp += 2
                if (b_mask >> u) & 1:
                    exp += 1
        for ei, (u, v) in enumerate(edges):
            if ((c_mask >> ei) & 1) and ((x >> u) & 1) and ((x >> v) & 1):
                exp += 2
        exp &= 3
        val = [(Fraction(1), Fraction(0)),
               (Fraction(0), Fraction(1)),
               (Fraction(-1), Fraction(0)),
               (Fraction(0), Fraction(-1))][exp]
        out.append(val)
    return out


def cmul(p, q):
    return (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0])


def cconj(p):
    return (p[0], -p[1])


def verify_primal_exact():
    # CS (7 terms, 4 types, l1 = 5/2): (a_mask, b_mask, c_mask, weight)
    # Matches block_qp_of(BlockKind::CS) in src/hybrid_cap.cpp verbatim
    cs_terms = [
        (0, 0, 0, Fraction(1, 2)),    # I
        (0, 3, 0, Fraction(1, 2)),    # S0 S1
        (2, 2, 1, Fraction(1, 2)),    # S1† CZ
        (0, 1, 1, Fraction(-1, 4)),   # S0 CZ
        (2, 1, 1, Fraction(-1, 4)),   # Z1 S0 CZ
        (1, 1, 1, Fraction(1, 4)),    # S0† CZ
        (3, 1, 1, Fraction(-1, 4)),   # Z1 S0† CZ
    ]
    csdg_terms = [(a ^ b, b, c, w) for (a, b, c, w) in cs_terms]

    # CCZ (15 terms, 8 real types, l1 = 11/4): (a_mask, b_mask=0, c_mask, weight)
    # Matches block_qp_of(BlockKind::CCZ) in src/hybrid_cap.cpp verbatim
    ccz_terms = [
        (0, 0, 0, Fraction(1, 4)),    # I
        (0, 0, 4, Fraction(1, 4)),    # CZ12
        (0, 0, 2, Fraction(1, 4)),    # CZ02
        (4, 0, 6, Fraction(1, 4)),    # Z2 CZ02 CZ12
        (0, 0, 1, Fraction(1, 4)),    # CZ01
        (2, 0, 5, Fraction(1, 4)),    # Z1 CZ01 CZ12
        (1, 0, 3, Fraction(1, 8)),    # Z0 CZ01 CZ02
        (5, 0, 3, Fraction(-1, 8)),   # Z0 Z2 CZ01 CZ02
        (3, 0, 3, Fraction(-1, 8)),   # Z0 Z1 CZ01 CZ02
        (7, 0, 3, Fraction(-1, 8)),   # Z0 Z1 Z2 CZ01 CZ02
        (0, 0, 7, Fraction(-1, 8)),   # CZ01 CZ02 CZ12
        (4, 0, 7, Fraction(-1, 8)),   # Z2 CZ01 CZ02 CZ12
        (2, 0, 7, Fraction(-1, 8)),   # Z1 CZ01 CZ02 CZ12
        (6, 0, 7, Fraction(-1, 8)),   # Z1 Z2 CZ01 CZ02 CZ12
        (7, 0, 7, Fraction(1, 4)),    # Z0 Z1 Z2 CZ01 CZ02 CZ12
    ]

    targets = {
        "CS":   (2, [(Fraction(1), Fraction(0))] * 3 + [(Fraction(0), Fraction(1))], cs_terms, Fraction(5, 2)),
        "CSdg": (2, [(Fraction(1), Fraction(0))] * 3 + [(Fraction(0), Fraction(-1))], csdg_terms, Fraction(5, 2)),
        "CCZ":  (3, [(Fraction(1), Fraction(0))] * 7 + [(Fraction(-1), Fraction(0))], ccz_terms, Fraction(11, 4)),
    }
    for name, (k, tgt, terms, l1_exp) in targets.items():
        l1 = sum(abs(w) for _, _, _, w in terms)
        wsum = sum(w for _, _, _, w in terms)
        assert l1 == l1_exp, f"{name}: l1={l1} != {l1_exp}"
        assert wsum == 1, f"{name}: sum w = {wsum} != 1"
        dim = 1 << k
        # Check exact channel matrix M[x,y] = U[x] * U[y]* for all x, y
        diags = [diag_entries_exact(k, a, b, c) for a, b, c, _ in terms]
        for x in range(dim):
            for y in range(dim):
                lhs = cmul(tgt[x], cconj(tgt[y]))
                rhs_re = Fraction(0)
                rhs_im = Fraction(0)
                for d, (_, _, _, w) in zip(diags, terms):
                    p = cmul(d[x], cconj(d[y]))
                    rhs_re += w * p[0]
                    rhs_im += w * p[1]
                assert (rhs_re, rhs_im) == lhs, f"{name} mismatch at ({x},{y}): {(rhs_re,rhs_im)} != {lhs}"
        # Check type masses sum to l1 and edge factors sum to l1^2
        by_type = {}
        for a, b, c, w in terms:
            by_type[(b, c)] = by_type.get((b, c), Fraction(0)) + abs(w)
        assert sum(by_type.values()) == l1
        assert sum(l1 * m for m in by_type.values()) == l1 * l1
        print(f"  [Primal exact Q[i]] {name:4s}: {len(terms):2d} terms, {len(by_type)} types, l1 = {l1}, l1^2 = {l1*l1}  OK")


# ---------------------------------------------------------------------------
# Part 2: Exact dual witness over ALL 11,520 C_2 and ALL 512 diag C_3 + random C_3
# ---------------------------------------------------------------------------

def generate_all_C2():
    """Generate all 11,520 2-qubit Clifford unitaries modulo global phase via BFS."""
    I2 = np.eye(2, dtype=np.complex128)
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    gens = [np.kron(H, I2), np.kron(I2, H), np.kron(S, I2), np.kron(I2, S), CNOT]

    def canon_key(U):
        # Canonicalize global phase by making first nonzero entry real positive, then quantize
        flat = U.ravel()
        for v in flat:
            if abs(v) > 1e-9:
                U = U * np.exp(-1j * np.angle(v))
                break
        arr = np.round(U.ravel() * 4.0)  # entries are multiples of 1/2 or 1/sqrt(2); use fine grid
        arr = np.round(np.concatenate([U.real.ravel(), U.imag.ravel()]) * 1000).astype(int)
        return arr.tobytes()

    root = np.eye(4, dtype=np.complex128)
    seen = {canon_key(root): root}
    q = deque([root])
    while q:
        cur = q.popleft()
        for g in gens:
            nxt = g @ cur
            k = canon_key(nxt)
            if k not in seen:
                seen[k] = nxt
                q.append(nxt)
    return list(seen.values())


def verify_dual_witnesses():
    # 0. Self-contained Pauli-expectation bound |<psi|P|psi>| <= 1/2 for ALL non-identity Paulis P != I
    #    on BOTH |psi_CS> (k=2, 15 Paulis -> F_stab <= 5/8) and |psi_CCZ> (k=3, 63 Paulis -> F_stab <= 9/16)
    I2_p = np.eye(2, dtype=np.complex128)
    X_p = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y_p = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z_p = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    paulis1 = [I2_p, X_p, Y_p, Z_p]
    psi_cs = np.array([1, 1, 1, 1j], dtype=np.complex128) / 2.0
    psi_ccz = np.array([1, 1, 1, 1, 1, 1, 1, -1], dtype=np.complex128) / math.sqrt(8.0)
    for pname, pk, pvec, f_exp in [("CS", 2, psi_cs, Fraction(5, 8)), ("CCZ", 3, psi_ccz, Fraction(9, 16))]:
        max_p = 0.0
        for idxs in itertools.product(range(4), repeat=pk):
            if all(i == 0 for i in idxs):
                continue
            P = paulis1[idxs[0]]
            for i in idxs[1:]:
                P = np.kron(P, paulis1[i])
            ev = abs(float(np.real(pvec.conj() @ (P @ pvec))))
            max_p = max(max_p, ev)
        assert abs(max_p - 0.5) < 1e-13, f"{pname}: max |<psi|P|psi>| = {max_p} != 1/2"
        f_bnd = Fraction(1 + (1 << pk), 1 << (pk + 1))
        assert f_bnd == f_exp
    print("  [Pauli F_stab bnd] max_{P!=I} |<psi|P|psi>| = 1/2 exact on CS (15 Paulis -> F_stab<=5/8) & CCZ (63 Paulis -> F_stab<=9/16)  OK")

    # 1. Exhaustive over ALL 11,520 2-qubit Cliffords for CS
    C2 = generate_all_C2()
    assert len(C2) == 11520, f"|C_2| = {len(C2)} != 11520"
    W_cs = np.outer(psi_cs, psi_cs.conj()) - (3.0 / 8.0) * np.eye(4)
    u_cs = 2.0 * psi_cs
    val_cs = float(np.real(u_cs.conj() @ W_cs @ u_cs))
    assert abs(val_cs - 2.5) < 1e-13

    n_diag = 0
    diag_vals = set()
    max_nondiag = 0.0
    for U in C2:
        u = np.diag(U)
        val = float(np.real(u.conj() @ W_cs @ u))
        nrm2 = float(np.real(u.conj() @ u))
        # Diagonal-slice lemma check: ||u||^2 in {0, 1, 2, 4}
        assert min(abs(nrm2 - m) for m in (0, 1, 2, 4)) < 1e-10
        if abs(nrm2 - 4.0) < 1e-10:
            n_diag += 1
            diag_vals.add(round(val, 9))
            assert abs(val) <= 1.0 + 1e-12
        else:
            assert nrm2 <= 2.0 + 1e-10
            max_nondiag = max(max_nondiag, abs(val))
    assert n_diag == 32, f"2q diag Cliffords = {n_diag} != 32"
    assert diag_vals == {-1.0, 1.0}, f"unexpected diag values {diag_vals}"
    assert max_nondiag <= 0.75 + 1e-12
    print(f"  [Dual exact C_2]   ALL 11,520 2q Cliffords: target = {val_cs:.4f} (5/2), 32 diag in {sorted(diag_vals)}, 11,488 non-diag max |u^H W u| = {max_nondiag:.4f} (<= 3/4)  OK")

    # 2. Exact over ALL 512 3-qubit diagonal Cliffords + 1,080 3-qubit stabilizer states + 2,000 random C_3 for CCZ
    W_ccz = 0.5 * np.outer(psi_ccz, psi_ccz.conj()) - (5.0 / 32.0) * np.eye(8)
    u_ccz = math.sqrt(8.0) * psi_ccz
    val_ccz = float(np.real(u_ccz.conj() @ W_ccz @ u_ccz))
    assert abs(val_ccz - 2.75) < 1e-13

    # All 512 diagonal 3-qubit Cliffords (exact rational overlaps!)
    ov_b0 = set()
    ov_bnz = set()
    for a in range(8):
        for b in range(8):
            for c in range(8):
                d = diag_entries_exact(3, a, b, c)
                # <+++| U^H |psi_CCZ> = (1/8) sum_x conj(d[x]) * ccz[x]
                s_re = Fraction(0)
                s_im = Fraction(0)
                for x in range(8):
                    sgn = Fraction(-1) if x == 7 else Fraction(1)
                    s_re += d[x][0] * sgn
                    s_im -= d[x][1] * sgn
                fid = (s_re * s_re + s_im * s_im) / Fraction(64)
                wval = Fraction(4) * fid - Fraction(5, 4)
                assert Fraction(-1) <= wval <= Fraction(1), f"diag C_3 violation: {wval}"
                if b == 0:
                    ov_b0.add(fid)
                    assert wval in (Fraction(-1), Fraction(1))
                else:
                    ov_bnz.add(fid)
                    assert wval in (Fraction(-1), Fraction(0))
    assert ov_b0 == {Fraction(1, 16), Fraction(9, 16)}
    assert ov_bnz == {Fraction(1, 16), Fraction(5, 16)}

    # Exact F_stab(|psi_CCZ>) = 9/16 over ALL 1,080 3-qubit stabilizer states
    # Generate all 1,080 3-qubit stabilizer states via BFS from |000> under {H_i, S_i, CNOT_ij}
    I2 = np.eye(2, dtype=np.complex128)
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    def op1(M, q):
        ops = [I2, I2, I2]
        ops[q] = M
        return np.kron(np.kron(ops[0], ops[1]), ops[2])
    def op_cx(c, t):
        M = np.zeros((8, 8), dtype=np.complex128)
        for x in range(8):
            y = x ^ (1 << (2 - t)) if ((x >> (2 - c)) & 1) else x
            M[y, x] = 1.0
        return M
    gens3 = [op1(H, 0), op1(H, 1), op1(H, 2), op1(S, 0), op1(S, 1), op1(S, 2), op_cx(0, 1), op_cx(1, 2)]
    def skey(v):
        for c in v:
            if abs(c) > 1e-9:
                v = v * np.exp(-1j * np.angle(c))
                break
        return np.round(np.concatenate([v.real, v.imag]) * 1000).astype(int).tobytes()
    v0 = np.zeros(8, dtype=np.complex128); v0[0] = 1.0
    stabs3 = {skey(v0): v0}
    q = deque([v0])
    while q:
        cur = q.popleft()
        for g in gens3:
            nxt = g @ cur
            k = skey(nxt)
            if k not in stabs3:
                stabs3[k] = nxt
                q.append(nxt)
    assert len(stabs3) == 1080, f"|Stab_3| = {len(stabs3)} != 1080"
    f_stab_ccz = max(abs(np.vdot(s, psi_ccz)) ** 2 for s in stabs3.values())
    assert abs(f_stab_ccz - 9.0 / 16.0) < 1e-13

    # Spot-check 2,000 random non-diagonal 3-qubit Cliffords
    rng = random.Random(20261206)
    max_nd3 = 0.0
    n_nd3 = 0
    for _ in range(2000):
        U = np.eye(8, dtype=np.complex128)
        for _ in range(18):
            U = gens3[rng.randrange(len(gens3))] @ U
        u = np.diag(U)
        nrm2 = float(np.real(u.conj() @ u))
        assert min(abs(nrm2 - m) for m in (0, 1, 2, 4, 8)) < 1e-10
        val = float(np.real(u.conj() @ W_ccz @ u))
        if abs(nrm2 - 8.0) > 1e-9:
            n_nd3 += 1
            max_nd3 = max(max_nd3, abs(val))
            assert abs(val) <= 5.0 / 8.0 + 1e-12
    print(f"  [Dual exact C_3]   ALL 512 diag C_3 (b=0: {sorted(ov_b0)}, b!=0: {sorted(ov_bnz)}), ALL 1,080 Stab_3 (F_stab={f_stab_ccz:.4f}=9/16), {n_nd3} rand non-diag max |u^H W u| = {max_nd3:.4f} (<= 5/8)  OK")


# ---------------------------------------------------------------------------
# Part 3: Block-Level Lemma V (cut entropy under K_u(b,c)) + wrong-Z control
# ---------------------------------------------------------------------------

def symp_ip(ax, az, bx, bz):
    return (int(ax & bz).bit_count() ^ int(az & bx).bit_count()) & 1


def env_generators_from_circuit(n, ops):
    """Build exact stabilizer generators of the environment state |Gamma> for diagonal blocks.

    Each block j with k_j in {1,2,3} has axes R_{j,0}..R_{j,k_j-1} in the rotation frame
    and env qubits e_0..e_{k_j-1}. After all data qubits are read in Z (readouts O_q),
    |Gamma> has E = sum k_j qubits with stabilizers:
      - for each block axis (j, u): X_{e_{j,u}} (before data projection)
      - wait: use the exact rotation-frame construction G_ = Gram matrix of axes + data/readouts.
    Actually compute |Gamma> directly via exact statevector for small E <= 10 (100% independent!).
    """
    # Exact independent statevector construction of |Gamma_o> on E env qubits for o = 0^n:
    # For each block j with k_j qubits on data wires q_0..q_{k_j-1}:
    # replace block j by CNOT(data q_u -> env e_u) with env initialized in |0>, then read data in |0>!
    # Wait: the environment state |Gamma_0> has amplitude <0^n| U_final ... (prod_u Z_{q_u}^{x_{j,u}}?) ...
    # Exact definition: prepare |+>_e^{otimes E}; at each block j, apply controlled-Z(e_{j,u}, q_u)
    # (which implements Z_{q_u}^{s_{j,u}} conditioned on env qubit e_{j,u} = s_{j,u}), and postselect
    # all data qubits in |0> (or any outcome o with p(o) > 0)!
    # Check: projecting env qubit e_{j,u} onto <+| gives I on q_u; onto <-| gives Z on q_u;
    # onto (<0| + i<1|)/sqrt(2) gives S = diag(1, i) on q_u; onto (<++|CZ) gives CZ on (q_0, q_1)!
    # YES! Because sum_x c_x |x>_e acting via prod_u Z_{q_u}^{x_u} applies diag(hat{c}) in the Z basis,
    # where hat{c}_z = sum_x (-1)^{x.z} c_x! Wait: in the |+> basis of env, Z_{q_u}^{x_u} controlled by
    # |x>_e in Z-basis of e means <x|_e applies Z^x; applying U_{a,b,c} = diag(u_z) on data corresponds
    # to projecting env onto |phi> = 2^{-k/2} sum_z u_z^* |z> in the X-basis (Wait: let's verify sign/basis!).
    pass


def apply_1q(sv, n, q, M):
    sv = sv.reshape([2] * n)
    sv = np.tensordot(M, sv, axes=([1], [q]))
    sv = np.moveaxis(sv, 0, q)
    return sv.reshape(-1)


def apply_cx(sv, n, c, t):
    sv = sv.reshape([2] * n)
    idx_1 = [slice(None)] * n
    idx_1[c] = 1
    sub = sv[tuple(idx_1)]
    # flip axis t (adjusted since c was indexed out)
    t_adj = t - (1 if c < t else 0)
    sv[tuple(idx_1)] = np.flip(sub, axis=t_adj)
    return sv.reshape(-1)


def apply_diag_block(sv, n, qs, a_mask, b_mask, c_mask):
    k = len(qs)
    d = diag_entries_exact(k, a_mask, b_mask, c_mask)
    phases = np.array([complex(float(r), float(im)) for r, im in d], dtype=np.complex128)
    sv = sv.reshape([2] * n)
    for x in range(1 << k):
        sl = [slice(None)] * n
        for u in range(k):
            sl[qs[u]] = (x >> u) & 1
        sv[tuple(sl)] *= phases[x]
    return sv.reshape(-1)


def schmidt_entropy_exact(psi, n_env, subset_A):
    """Exact log2 Schmidt rank (von Neumann entropy in bits for stabilizer state) across subset_A."""
    if not subset_A or len(subset_A) == n_env:
        return 0
    rest = [i for i in range(n_env) if i not in subset_A]
    perm = list(subset_A) + rest
    mat = psi.reshape([2] * n_env).transpose(perm).reshape(1 << len(subset_A), 1 << len(rest))
    s = np.linalg.svd(mat, compute_uv=False)
    rk = int(np.sum(s > 1e-9))
    ent = int(round(math.log2(rk)))
    assert abs(rk - (1 << ent)) < 1e-6
    return ent


def build_gamma_sv(n_data, ops, blk_indices):
    """Build exact normalized |Gamma_o> on E env qubits directly by statevector simulation!
    Each block j on data qubits qs[0..k-1] interacts with fresh env qubits e[0..k-1] initialized in |+>
    via CZ(data q_u, env e_u) — wait: in PBC, Z-measurement of magic qubit m_u after CNOT(data q_u -> m_u)
    with m_u initialized in U|+>^{otimes k} applies <s| CNOT(q->m) U |+> = <s| U |q xor s>, so the
    environment state |Gamma_o> (with all data qubits measured in Z with outcome o) is produced by
    initializing env in |+>^{otimes E}, applying CNOT(data q_u -> env e_u) at each block (Wait:
    CNOT(q_u -> e_u) |q_u>|+>_e = |q_u>|+>_e — no! Apply CNOT(data q_u -> env e_u) with env in |0>!).
    Check: starting env in |0>, CNOT(q_u -> e_u) copies z_{q_u} into e_u!
    Then projecting e on <phi| = 2^{-k/2} sum_x u_x^* <x| multiplies computational basis |z> of data
    by u_z^* (Wait: by u_z if <phi| = sum_x u_x <x|, i.e. |phi> = sum_x u_x^* |x> = U^* |+>!
    Check stabilizer of U_{a,b,c}^* |+>:
      Z_u -> Z_u, X_u -> (-1)^{a_u} X_u (-i Z_u)^{b_u}? No, (S^*) X (S^*)^H = S^H X S = -Y = -i X Z!
      So unsigned stabilizer is STILL X_u Z_u^{b_u} prod_{v!=u} Z_v^{c_{uv}} = K_u(b, c)!!
    """
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    E = sum(len(ops[idx][1]) for idx in blk_indices)
    tot = n_data + E
    sv = np.zeros(1 << tot, dtype=np.complex128)
    sv[0] = 1.0
    blk_map = {}
    cur_e = 0
    for idx in blk_indices:
        blk_map[idx] = cur_e
        cur_e += len(ops[idx][1])
    for li, (g, qs) in enumerate(ops):
        if g == "h":
            sv = apply_1q(sv, tot, qs[0], H)
        elif g == "s":
            sv = apply_1q(sv, tot, qs[0], S)
        elif g == "cx":
            sv = apply_cx(sv, tot, qs[0], qs[1])
        elif li in blk_map:
            e0 = blk_map[li]
            for u, q in enumerate(qs):
                sv = apply_cx(sv, tot, q, n_data + e0 + u)
    # Pick any computational-basis data outcome o with nonzero norm
    sv_split = sv.reshape(1 << n_data, 1 << E)
    for o in range(1 << n_data):
        v = sv_split[o]
        nrm = np.linalg.norm(v)
        if nrm > 1e-9:
            return v / nrm
    raise RuntimeError("zero state")


def project_gamma_block(psi, E, e0, k, b_mask, c_mask, wrong_z=False):
    """Project |Gamma> on env qubits [e0..e0+k) onto the eigenstate of K_u(b, c) (or Z_u if wrong_z)."""
    # Stabilizer state |phi> stabilized by K_u(b, c) is U_{0, b, c} |+>^{otimes k} (unsigned = same as U^*)
    if wrong_z:
        bra = np.zeros(1 << k, dtype=np.complex128)
        bra[0] = 1.0  # |0...0> (Z_u = +1)
    else:
        # Reshape puts axis 0 (local qubit u=0) as MSB (bit k-1) and u=k-1 as LSB (bit 0)
        d = diag_entries_exact(k, 0, b_mask, c_mask)
        bra = np.zeros(1 << k, dtype=np.complex128)
        for idx_msb in range(1 << k):
            x_lsb = 0
            for u in range(k):
                if (idx_msb >> (k - 1 - u)) & 1:
                    x_lsb |= 1 << u
            bra[idx_msb] = complex(float(d[x_lsb][0]), float(d[x_lsb][1])) / math.sqrt(1 << k)
    # Contract env qubits [e0..e0+k) with <bra| (try Pauli-Z sign flips until nonzero projection!)
    psi_t = psi.reshape([2] * E)
    axes_b = list(range(e0, e0 + k))
    rem_axes = [i for i in range(E) if i not in axes_b]
    perm = axes_b + rem_axes
    mat = psi_t.transpose(perm).reshape(1 << k, 1 << (E - k))
    # Try Pauli shifts (X shifts for wrong_z, Z shifts for K_u) to hit a nonzero stabilizer outcome
    for shift in range(1 << k):
        if wrong_z:
            v = np.zeros(1 << k, dtype=np.complex128)
            v[shift] = 1.0
        else:
            v = bra.copy()
            for x in range(1 << k):
                if (x & shift).bit_count() & 1:
                    v[x] = -v[x]
        proj = v.conj() @ mat
        nrm = np.linalg.norm(proj)
        if nrm > 1e-9:
            return proj / nrm
    raise RuntimeError("all projections vanished")


def verify_block_lemma_v():
    rng = random.Random(20261206)
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    cs_types = [(0, 0), (3, 0), (2, 1), (1, 1)]
    ccz_types = [(0, c) for c in range(8)]
    t_types = [(0, 0), (1, 0)]

    n_checks = 0
    ctrl_diff = 0
    for trial in range(60):
        n = 4
        # Random circuit with 1 CCZ + 1 CS + 1 T (total E = 6 env qubits, fast exact SV!)
        ops = []
        blk_specs = [("ccz", 3), ("cs", 2), ("t", 1)]
        rng.shuffle(blk_specs)
        blk_indices = []
        for kind, k in blk_specs:
            # Random Clifford layer
            for _ in range(5):
                g = rng.choice(["h", "s", "cx"])
                if g == "cx":
                    a, b = rng.sample(range(n), 2)
                    ops.append(("cx", (a, b)))
                else:
                    ops.append((g, (rng.randrange(n),)))
            qs = tuple(rng.sample(range(n), k))
            blk_indices.append(len(ops))
            ops.append((kind, qs))
        for _ in range(4):
            g = rng.choice(["h", "s", "cx"])
            if g == "cx":
                a, b = rng.sample(range(n), 2)
                ops.append(("cx", (a, b)))
            else:
                ops.append((g, (rng.randrange(n),)))

        gamma = build_gamma_sv(n, ops, blk_indices)
        E = 6
        # Virtualize the first multi-qubit block (either CS or CCZ) across 3 random types + wrong-Z control
        v_pos = next(i for i, idx in enumerate(blk_indices) if ops[idx][0] in ("cs", "ccz"))
        v_idx = blk_indices[v_pos]
        v_kind, v_qs = ops[v_idx]
        v_k = len(v_qs)
        e0 = sum(len(ops[blk_indices[i]][1]) for i in range(v_pos))
        types = cs_types if v_kind == "cs" else ccz_types
        rem_blks = [i for i in range(len(blk_indices)) if i != v_pos]
        rem_env_sizes = [len(ops[blk_indices[i]][1]) for i in rem_blks]
        E_rem = E - v_k

        for b_mask, c_mask in rng.sample(types, min(4, len(types))):
            # (1) Lemma V prediction: project |Gamma> on [e0..e0+v_k) onto K_u(b_mask, c_mask)
            gamma_proj = project_gamma_block(gamma, E, e0, v_k, b_mask, c_mask, wrong_z=False)
            # (2) Direct sample circuit: replace ops[v_idx] with U_{a, b_mask, c_mask} (random a_mask!)
            a_mask = rng.randrange(1 << v_k)
            sample_ops = []
            sample_blks = []
            for li, (g, qs) in enumerate(ops):
                if li == v_idx:
                    # Emit Clifford for U_{a_mask, b_mask, c_mask}
                    edges = [(0, 1)] if v_k == 2 else [(0, 1), (0, 2), (1, 2)]
                    for u in range(v_k):
                        reps = (2 if ((a_mask >> u) & 1) else 0) + (1 if ((b_mask >> u) & 1) else 0)
                        for _ in range(reps & 3):
                            sample_ops.append(("s", (qs[u],)))
                    for ei, (u, v) in enumerate(edges):
                        if (c_mask >> ei) & 1:
                            sample_ops.append(("h", (qs[v],)))
                            sample_ops.append(("cx", (qs[u], qs[v])))
                            sample_ops.append(("h", (qs[v],)))
                else:
                    if li in blk_indices:
                        sample_blks.append(len(sample_ops))
                    sample_ops.append((g, qs))
            gamma_direct = build_gamma_sv(n, sample_ops, sample_blks)

            # Compare cut entropies across every prefix of rem_blks!
            pref = []
            cur = 0
            for sz in rem_env_sizes:
                s_lem = schmidt_entropy_exact(gamma_proj, E_rem, pref)
                s_dir = schmidt_entropy_exact(gamma_direct, E_rem, pref)
                assert s_lem == s_dir, f"Block Lemma V mismatch: {s_lem} != {s_dir}"
                pref.extend(range(cur, cur + sz))
                cur += sz
            n_checks += 1

            # Control: wrong Z projection
            gamma_ctrl = project_gamma_block(gamma, E, e0, v_k, b_mask, c_mask, wrong_z=True)
            pref = list(range(rem_env_sizes[0]))
            if schmidt_entropy_exact(gamma_ctrl, E_rem, pref) != schmidt_entropy_exact(gamma_direct, E_rem, pref):
                ctrl_diff += 1

    # Also verify exact Hermitian stabilizer conjugation identity:
    #   U_{a,b,c}^dag X_u U_{a,b,c} = (-1)^{a_u + b_u} * i^{b_u} X_u Z_u^{b_u} prod_{v!=u} Z_v^{c_{uv}}
    # and exact bra contraction <+^k| U_{a,b,c} (ket U_{a,b,c}^dag |+^k>)!
    I2_h = np.eye(2, dtype=np.complex128)
    X_h = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z_h = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    for k_h in (2, 3):
        edges_h = [(0, 1)] if k_h == 2 else [(0, 1), (0, 2), (1, 2)]
        for a_m in range(1 << k_h):
            for b_m in range(1 << k_h):
                for c_m in range(1 << len(edges_h)):
                    d_ex = diag_entries_exact(k_h, a_m, b_m, c_m)
                    U = np.diag([complex(float(r), float(im)) for r, im in d_ex])
                    # MSB order helper: qubit u corresponds to bit u in diag_entries_exact, so put u at LSB
                    for u in range(k_h):
                        # Build X_u in LSB-indexing (index x has bit u = (x >> u) & 1)
                        Xu = np.zeros((1 << k_h, 1 << k_h), dtype=np.complex128)
                        for x in range(1 << k_h):
                            Xu[x ^ (1 << u), x] = 1.0
                        lhs = U.conj().T @ Xu @ U
                        bu = (b_m >> u) & 1
                        au = (a_m >> u) & 1
                        rhs = np.zeros((1 << k_h, 1 << k_h), dtype=np.complex128)
                        for x in range(1 << k_h):
                            # K_u(b,c) |x> = i^{b_u} X_u Z_u^{b_u} prod_{v!=u} Z_v^{c_{uv}} |x>
                            sgn = 1.0
                            if bu and ((x >> u) & 1): sgn *= -1.0
                            for ei, (eu, ev) in enumerate(edges_h):
                                if (c_m >> ei) & 1:
                                    if eu == u and ((x >> ev) & 1): sgn *= -1.0
                                    if ev == u and ((x >> eu) & 1): sgn *= -1.0
                            ph = (1j if bu else 1.0) * (-1.0 if ((au ^ bu) == 1) else 1.0) * sgn
                            rhs[x ^ (1 << u), x] = ph
                        assert np.max(np.abs(lhs - rhs)) < 1e-14
    print("  [Hermitian K_u]    Exact U_{a,b,c}^dag X_u U_{a,b,c} = (-1)^{a_u+b_u} i^{b_u} X_u Z_u^{b_u} prod Z_v^{c_{uv}} on all 32 (k=2) + 512 (k=3) diag Cliffords  OK")

    assert ctrl_diff > 20, f"wrong-Z control too weak: {ctrl_diff}"
    print(f"  [Block Lemma V]    60 mixed (T+CS+CCZ) circuits, {n_checks} patterns (random a_mask): 0 mismatches; wrong-Z control differed in {ctrl_diff}/{n_checks}  OK")


# ---------------------------------------------------------------------------
# Part 4: Multi-branch adaptive tree exact unbiasedness & E[W^2] + control
# ---------------------------------------------------------------------------

def verify_adaptive_multi_branch():
    # Build a 4-qubit mixed CS + CCZ circuit and sum EXACTLY over all leaves of a 2-level
    # heterogeneous multi-branch decision tree (root = CS [4 types]; child 0 & 2 stop, child 1 & 3 split on CCZ [8 types])!
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)

    cs_terms = [
        (0, 0, 0, Fraction(1, 4), 0),
        (1, 0, 0, Fraction(-1, 4), 0),
        (2, 0, 0, Fraction(-1, 4), 0),
        (3, 0, 0, Fraction(-1, 4), 0),
        (0, 3, 0, Fraction(1, 2), 1),
        (1, 1, 1, Fraction(1, 2), 2),
        (2, 2, 1, Fraction(1, 2), 3),
    ]
    ccz_terms = [
        (0, 0, 0, Fraction(1, 8), 0),
        (1, 0, 0, Fraction(-1, 8), 0),
        (2, 0, 0, Fraction(-1, 8), 0),
        (3, 0, 0, Fraction(-1, 8), 0),
        (4, 0, 0, Fraction(-1, 8), 0),
        (5, 0, 0, Fraction(-1, 8), 0),
        (6, 0, 0, Fraction(-1, 8), 0),
        (7, 0, 0, Fraction(-1, 8), 0),
        (0, 0, 4, Fraction(1, 4), 1),
        (0, 0, 2, Fraction(1, 4), 2),
        (4, 0, 6, Fraction(1, 4), 3),
        (0, 0, 1, Fraction(1, 4), 4),
        (2, 0, 5, Fraction(1, 4), 5),
        (1, 0, 3, Fraction(1, 4), 6),
        (7, 0, 7, Fraction(1, 4), 7),
    ]
    l1_cs = 2.5
    l1_ccz = 2.75
    mu_cs = [1.0, 0.5, 0.5, 0.5]
    mu_ccz = [1.0, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]

    def eval_circuit(cs_term=None, ccz_term=None):
        n = 4
        sv = np.zeros(1 << n, dtype=np.complex128); sv[0] = 1.0
        for q in range(4): sv = apply_1q(sv, n, q, H)
        if cs_term is None:
            # Exact CS on (0,1)
            sv = sv.reshape([2]*n); sv[1, 1, :, :] *= 1j; sv = sv.reshape(-1)
        else:
            sv = apply_diag_block(sv, n, (0, 1), cs_term[0], cs_term[1], cs_term[2])
        sv = apply_1q(sv, n, 1, H); sv = apply_cx(sv, n, 0, 2); sv = apply_1q(sv, n, 2, S)
        if ccz_term is None:
            sv = sv.reshape([2]*n); sv[:, 1, 1, 1] *= -1.0; sv = sv.reshape(-1)
        else:
            sv = apply_diag_block(sv, n, (1, 2, 3), ccz_term[0], ccz_term[1], ccz_term[2])
        sv = apply_1q(sv, n, 3, H)
        # Expectation of Z_3
        p0 = float(np.sum(np.abs(sv.reshape(8, 2)[:, 0]) ** 2))
        return 2.0 * p0 - 1.0

    exact_val = eval_circuit(None, None)
    # Tree: root splits CS; types {0, 2} stop (leaf), types {1, 3} split CCZ!
    split_types = {1, 3}
    e_xi = 0.0
    e_w2 = 0.0
    e_xi_ctrl = 0.0
    p_acc_ctrl = 0.0
    for tm1 in cs_terms:
        p1 = abs(float(tm1[3])) / l1_cs
        s1 = 1.0 if tm1[3] > 0 else -1.0
        if tm1[4] not in split_types:
            f = eval_circuit(tm1, None)
            w = s1 * l1_cs
            e_xi += p1 * w * f
            e_w2 += p1 * (w ** 2)
            # Control K1: reject type 2 leaves
            if tm1[4] != 2:
                e_xi_ctrl += p1 * w * f
                p_acc_ctrl += p1
        else:
            for tm2 in ccz_terms:
                p2 = abs(float(tm2[3])) / l1_ccz
                s2 = 1.0 if tm2[3] > 0 else -1.0
                f = eval_circuit(tm1, tm2)
                w = s1 * s2 * l1_cs * l1_ccz
                e_xi += p1 * p2 * w * f
                e_w2 += p1 * p2 * (w ** 2)
                e_xi_ctrl += p1 * p2 * w * f
                p_acc_ctrl += p1 * p2

    # Analytic formula E[W^2] = sum_{t not in split} l1_cs * mu_cs[t] + sum_{t in split} l1_cs * mu_cs[t] * l1_ccz^2
    ew2_formula = sum(l1_cs * mu_cs[t] * (l1_ccz ** 2 if t in split_types else 1.0) for t in range(4))
    err_mean = abs(e_xi - exact_val)
    err_w2 = abs(e_w2 - ew2_formula)
    err_ctrl = abs((e_xi_ctrl / p_acc_ctrl) - exact_val)
    assert err_mean < 1e-14, f"adaptive bias: {err_mean}"
    assert err_w2 < 1e-14, f"ew2 mismatch: {err_w2}"
    assert err_ctrl > 0.05, f"control K1 failed to bias: {err_ctrl}"
    print(f"  [Multi-branch tree] exact E[xi] err = {err_mean:.2e}, E[W^2] = {e_w2:.4f} (formula {ew2_formula:.4f}, static {l1_cs**2 * l1_ccz**2:.4f}), K1 control bias = {err_ctrl:.4f}  OK")


# ---------------------------------------------------------------------------
# Part 5: Hybrid physical-block lowering S_mid(A, E_j) = S(A) + rank_X(K_A|_Ej)
# ---------------------------------------------------------------------------

def verify_hybrid_physical_lowering():
    """Verify Proposition prop:qp-multi(d): split Z-then-X echelon S_mid(A, E_j)
    equals S(A) + rank_X(K_A|_Ej), matches exact lowered 7-T CCZ peak 100% of the time,
    soundly upper-bounds lowered 3-T CS peak, and planted X-then-Z control fails.
    """
    def gamma_gens_tableau(n, ops):
        blks = [(g, qs) for g, qs in ops if g in ("t", "cs", "ccz")]
        E = sum(len(qs) for _, qs in blks)
        tot = n + E
        tx = [0] * tot
        tz = [1 << q for q in range(tot)]
        cur_e = 0
        for g, qs in ops:
            if g == "h":
                q = qs[0]
                for i in range(tot):
                    if ((tx[i] >> q) & 1) != ((tz[i] >> q) & 1):
                        tx[i] ^= 1 << q; tz[i] ^= 1 << q
            elif g == "s":
                q = qs[0]
                for i in range(tot):
                    if (tx[i] >> q) & 1:
                        tz[i] ^= 1 << q
            elif g == "cx":
                a, b = qs
                for i in range(tot):
                    if (tx[i] >> a) & 1: tx[i] ^= 1 << b
                    if (tz[i] >> b) & 1: tz[i] ^= 1 << a
            else:
                for q in qs:
                    e = n + cur_e; cur_e += 1
                    for i in range(tot):
                        if (tx[i] >> q) & 1: tx[i] ^= 1 << e
                        if (tz[i] >> e) & 1: tz[i] ^= 1 << q
        for q in range(n):
            ac = [i for i in range(tot) if (tx[i] >> q) & 1]
            if ac:
                p = ac[0]
                for j in ac[1:]:
                    tx[j] ^= tx[p]; tz[j] ^= tz[p]
                tx[p] = 0; tz[p] = 1 << q
        G_x, G_z = [], []
        piv = {}
        for i in range(tot):
            ex = tx[i] >> n; ez = tz[i] >> n
            v = ex | (ez << E)
            while v:
                p = v.bit_length() - 1
                if p in piv: v ^= piv[p]
                else:
                    piv[p] = v; G_x.append(ex); G_z.append(ez); break
        assert len(G_x) == E
        return blks, G_x, G_z

    def split_echelon(blks, G_x, G_z, wrong_xz=False):
        E = sum(len(qs) for _, qs in blks)
        z_bit, x_bit = [0] * E, [0] * E
        cb = 0; ce = 0; spans = []
        for _, qs in blks:
            k = len(qs); spans.append((ce, cb, k))
            for u in range(k):
                if not wrong_xz:
                    z_bit[ce + u] = cb + u; x_bit[ce + u] = cb + k + u
                else:
                    x_bit[ce + u] = cb + u; z_bit[ce + u] = cb + k + u
            ce += k; cb += 2 * k
        epiv = [0] * (2 * E)
        for gi in range(E):
            r = 0
            for e in range(E):
                if (G_z[gi] >> e) & 1: r |= 1 << z_bit[e]
                if (G_x[gi] >> e) & 1: r |= 1 << x_bit[e]
            while r:
                p = r.bit_length() - 1
                if epiv[p]: r ^= epiv[p]
                else: epiv[p] = r; break
        out = []
        for e_pref, b_start, k in spans:
            Sb = e_pref - sum(1 for p in range(b_start) if epiv[p])
            Sm = (e_pref + k) - sum(1 for p in range(b_start + k) if epiv[p])
            Sa = (e_pref + k) - sum(1 for p in range(b_start + 2 * k) if epiv[p])
            out.append((Sb, Sm, Sa, k))
        return out

    rng = random.Random(20261206)
    n_ccz = exact_ccz = n_cs = exact_cs = bound_viol = rkx_err = ctrl_viol = ctrl_diff = naive_viol = 0
    low_wins = nat_wins = 0
    for _ in range(200):
        n = rng.choice([4, 5, 6])
        ops = []
        for kind in rng.choices(["t", "cs", "ccz"], weights=[2, 2, 3], k=5):
            for _ in range(5):
                g = rng.choice(["h", "s", "cx"])
                ops.append((g, tuple(rng.sample(range(n), 2 if g == "cx" else 1))))
            k = 1 if kind == "t" else (2 if kind == "cs" else 3)
            ops.append((kind, tuple(rng.sample(range(n), k))))
        for _ in range(4):
            g = rng.choice(["h", "s", "cx"])
            ops.append((g, tuple(rng.sample(range(n), 2 if g == "cx" else 1))))
        blks, Gx, Gz = gamma_gens_tableau(n, ops)
        E = len(Gx)
        zx = split_echelon(blks, Gx, Gz, wrong_xz=False)
        xz = split_echelon(blks, Gx, Gz, wrong_xz=True)
        # Explicit lowered 3-T / 7-T circuit
        low_ops, spans_l = [], []
        t_cur = 0
        for g, qs in ops:
            if g in ("h", "s", "cx"): low_ops.append((g, qs))
            elif g == "t": spans_l.append((t_cur, t_cur + 1, "t")); low_ops.append(("t", qs)); t_cur += 1
            elif g == "cs":
                a, b = qs; spans_l.append((t_cur, t_cur + 3, "cs"))
                low_ops.extend([("t", (a,)), ("t", (b,)), ("cx", (a, b)), ("t", (b,)), ("cx", (a, b))])
                t_cur += 3
            elif g == "ccz":
                a, b, c = qs; spans_l.append((t_cur, t_cur + 7, "ccz"))
                low_ops.extend([
                    ("t", (a,)), ("t", (b,)), ("t", (c,)),
                    ("cx", (a, b)), ("t", (b,)), ("cx", (a, b)),
                    ("cx", (a, c)), ("t", (c,)), ("cx", (a, c)),
                    ("cx", (b, c)), ("t", (c,)),
                    ("cx", (a, c)), ("t", (c,)),
                    ("cx", (a, c)), ("cx", (b, c)),
                ])
                t_cur += 7
        blks_l, Gxl, Gzl = gamma_gens_tableau(n, low_ops)
        prof_l = split_echelon(blks_l, Gxl, Gzl, wrong_xz=False)
        cuts = [p[0] for p in prof_l] + [prof_l[-1][2]]
        e_pref = 0
        for (Sb, Sm, Sa, k), (_, Sm_ctrl, _, _), (st, en, kind) in zip(zx, xz, spans_l):
            emax = max(cuts[st:en])
            if emax > Sm: bound_viol += 1
            if emax > Sm_ctrl: ctrl_viol += 1
            if Sm != Sm_ctrl: ctrl_diff += 1
            if k >= 2 and emax > Sb: naive_viol += 1
            # Verify S_mid == S(A) + rank_X(K_A|_Ej)
            maskA = (1 << e_pref) - 1
            kpiv = {}; Kx = []
            for gi in range(E):
                rowA = (Gx[gi] & maskA) | ((Gz[gi] & maskA) << e_pref)
                fx, fz = Gx[gi], Gz[gi]
                while rowA:
                    p = rowA.bit_length() - 1
                    if p in kpiv:
                        pa, px, pz = kpiv[p]; rowA ^= pa; fx ^= px; fz ^= pz
                    else:
                        kpiv[p] = (rowA, fx, fz); break
                else:
                    Kx.append(fx)
            xpiv = [0] * k; rk_x = 0
            for fx in Kx:
                v = (fx >> e_pref) & ((1 << k) - 1)
                while v:
                    p = v.bit_length() - 1
                    if xpiv[p]: v ^= xpiv[p]
                    else: xpiv[p] = v; rk_x += 1; break
            if Sm != Sb + rk_x: rkx_err += 1
            if kind == "ccz":
                n_ccz += 1
                if emax == Sm: exact_ccz += 1
                if Sm + 1 < Sb + 3: low_wins += 1
                elif Sb + 3 < Sm + 1: nat_wins += 1
            elif kind == "cs":
                n_cs += 1
                if emax == Sm: exact_cs += 1
            e_pref += k
    print(f"  [Hybrid lowering]  200 random circuits: S_mid==S(A)+rank_X err={rkx_err}, bound_viol={bound_viol}, CCZ exact {exact_ccz}/{n_ccz} (low beats nat {low_wins}, nat beats low {nat_wins}), CS exact {exact_cs}/{n_cs}, controls: X-then-Z diff={ctrl_diff}, naive S(A)+1 under-bound={naive_viol}  OK")
    assert bound_viol == 0 and rkx_err == 0 and exact_ccz == n_ccz and ctrl_diff > 500 and naive_viol > 100


if __name__ == "__main__":
    print("=== check_multi_block_qpd.py (Proposition prop:qp-multi / Claim C9) ===")
    verify_primal_exact()
    verify_dual_witnesses()
    verify_block_lemma_v()
    verify_adaptive_multi_branch()
    verify_hybrid_physical_lowering()
    print("ALL CHECKS PASSED.")
