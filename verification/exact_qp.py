"""Exact checks for C1 (virtual T) and C6 (virtual P(theta)) of sections/hybrid.tex.

All arithmetic is exact (sympy): rational numbers and sqrt(2). Angles are parametrised by the
Weierstrass substitution u = tan(theta/2) in Q, so cos = (1-u^2)/(1+u^2), sin = 2u/(1+u^2) are
rational and every quadrant is covered (theta = pi separately).

 (1) The 24 one-qubit Clifford unitaries (generated from H, S, phases removed) have Pauli transfer
     matrices 1 (+) Q with Q running over the 24 signed permutation matrices of determinant +1.
 (2) Primal: P(theta) = a I + b Z + c S + d S^dagger as channels (Pauli transfer matrices), with
     the weights of Lemma C6 (hybrid.tex), sum |weights| = |cos| + |sin|; T and T^dagger exactly
     (weights 1/2, -(sqrt2-1)/2, sqrt2/2), l1 = sqrt2.
 (3) Dual 1 (state witness): w = (sgn cos, sgn sin, 0); |w . r| <= 1 on the six stabilizer states
     (hence on the octahedron), and w . r(P(theta)|+>) = |cos| + |sin|.
 (4) Dual 2 (channel LP over the 24 Clifford channels): W = 1/2[sgn(cos)(E11+E22)+sgn(sin)(E21-E12)]
     on the Bloch block; |<W, PTM(C)>| <= 1 for all 24 C, and <W, PTM(P(theta))> = |cos| + |sin|.
 Controls (each must FAIL): P1 Z weight with the wrong sign (identity breaks); D1 witness without
 the sign adaptation, used at a theta with cos < 0 (value below the primal l1: no certificate);
 D2 channel witness with an extra 0.6*E33 entry (violates a Clifford constraint);
 D3 a claimed optimum |cos|+|sin| - 1/100 (below the dual value, so it must be refuted).
Usage: python -I -B exact_qp.py
"""
import itertools
import sys

import sympy as sp

I2 = sp.eye(2)
X = sp.Matrix([[0, 1], [1, 0]])
Y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
Z = sp.Matrix([[1, 0], [0, -1]])
PAULIS = [I2, X, Y, Z]
H = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
S = sp.Matrix([[1, 0], [0, sp.I]])
SD = S.H


def ptm(U):
    return sp.Matrix(4, 4, lambda i, j: sp.nsimplify(sp.simplify(((PAULIS[i] * U * PAULIS[j] * U.H).trace() / 2))))


def ptm_mix(terms):
    """terms: list of (weight, unitary) -> sum_w w * PTM(U)"""
    M = sp.zeros(4, 4)
    for w, U in terms:
        M += w * ptm(U)
    return M.applyfunc(sp.simplify)


def P_of(c, s):
    """PTM of P(theta) given exact cos, sin (Bloch block: rotation about z)."""
    M = sp.zeros(4, 4)
    M[0, 0] = 1
    M[3, 3] = 1
    M[1, 1], M[1, 2], M[2, 1], M[2, 2] = c, -s, s, c
    return M


def sgn(x):
    return 1 if x > 0 else (-1 if x < 0 else 1)


def weights(c, s):
    """Lemma C6 weights for I, Z, S, S^dagger (sigma = sgn sin picks S or S^dagger)."""
    a = (1 - abs(s) + c) / 2
    b = (1 - abs(s) - c) / 2
    if s >= 0:
        return a, b, abs(s), 0
    return a, b, 0, abs(s)


def cliffords():
    gens = [H, S]
    out = [I2]
    keys = set()

    def key(U):
        for v in U:
            if v != 0:
                ph = v / sp.Abs(v)
                break
        return tuple(sp.nsimplify(sp.simplify(x / ph)) for x in U)

    keys.add(key(I2))
    i = 0
    while i < len(out):
        for g in gens:
            U = (g * out[i]).applyfunc(sp.simplify)
            k = key(U)
            if k not in keys:
                keys.add(k)
                out.append(U)
        i += 1
    return out


def angles():
    us = [sp.Rational(p, q) for p in range(-12, 13) for q in (1, 2, 3, 5, 7) if sp.gcd(p, q) == 1]
    us = sorted(set(us))
    out = [((1 - u ** 2) / (1 + u ** 2), 2 * u / (1 + u ** 2)) for u in us]
    out.append((sp.Integer(-1), sp.Integer(0)))          # theta = pi
    return out


def main():
    fails = 0
    # (1) Clifford PTMs
    cl = cliffords()
    blocks = []
    for U in cl:
        M = ptm(U)
        assert M[0, 0] == 1 and all(M[0, j] == 0 and M[j, 0] == 0 for j in (1, 2, 3))
        blocks.append(M[1:, 1:])
    signed = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            Q = sp.zeros(3, 3)
            for i in range(3):
                Q[i, perm[i]] = sg[i]
            if Q.det() == 1:
                signed.append(Q)
    same = {tuple(b) for b in blocks} == {tuple(q) for q in signed}
    print(f'(1) Clifford unitaries mod phase: {len(cl)}; Bloch blocks = the 24 proper signed permutations: {same}')
    fails += (len(cl) != 24) or not same

    # (2) primal, T and T^dagger
    r2 = sp.sqrt(2)
    wT = (sp.Rational(1, 2), -(r2 - 1) / 2, r2 / 2)
    T = sp.Matrix([[1, 0], [0, sp.exp(sp.I * sp.pi / 4)]])
    okT = ptm_mix([(wT[0], I2), (wT[1], Z), (wT[2], S)]) == ptm(T).applyfunc(sp.simplify)
    okTd = ptm_mix([(wT[0], I2), (wT[1], Z), (wT[2], SD)]) == ptm(T.H).applyfunc(sp.simplify)
    l1T = sp.simplify(sum(abs(w) for w in wT))
    print(f'(2) T = 1/2 I - (sqrt2-1)/2 Z + sqrt2/2 S: {okT}; T^dagger with S^dagger: {okTd}; l1 = {l1T}; '
          f'P(type S) = {sp.simplify(wT[2] / l1T)}')
    fails += not (okT and okTd and l1T == r2)
    ctrlP1 = ptm_mix([(wT[0], I2), (-wT[1], Z), (wT[2], S)]) == ptm(T).applyfunc(sp.simplify)
    print(f'    control P1 (Z weight sign flipped) still an identity: {ctrlP1}  [must be False]')
    fails += ctrlP1

    # (2)-(4) rotations at exact angles
    PTM_C = [ptm(U) for U in cl]
    PTM_I, PTM_Z, PTM_S, PTM_SD = ptm(I2), ptm(Z), ptm(S), ptm(SD)
    stab_bloch = [sp.Matrix(v) for v in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]
    n_ang = bad_primal = bad_d1 = bad_d2 = 0
    ctrl_D1 = ctrl_D2 = ctrl_D3 = n_neg = 0
    for c, s in angles():
        n_ang += 1
        assert c ** 2 + s ** 2 == 1
        l1 = abs(c) + abs(s)
        a, b, cc, d = weights(c, s)
        mix = a * PTM_I + b * PTM_Z + cc * PTM_S + d * PTM_SD
        if mix != P_of(c, s) or abs(a) + abs(b) + abs(cc) + abs(d) != l1:
            bad_primal += 1
        # dual 1: state witness
        w = sp.Matrix([sgn(c), sgn(s), 0])
        r_plus = sp.Matrix([c, s, 0])                           # Bloch vector of P(theta)|+>
        if any(abs(w.dot(v)) > 1 for v in stab_bloch) or w.dot(r_plus) != l1:
            bad_d1 += 1
        # dual 2: channel LP over the 24 Clifford channels
        W = sp.zeros(4, 4)
        W[1, 1] = W[2, 2] = sp.Rational(sgn(c), 2)
        W[2, 1] = sp.Rational(sgn(s), 2)
        W[1, 2] = -sp.Rational(sgn(s), 2)

        def ip(A, B):
            return sum(A[i, j] * B[i, j] for i in range(4) for j in range(4))

        if any(abs(ip(W, M)) > 1 for M in PTM_C) or ip(W, P_of(c, s)) != l1:
            bad_d2 += 1
        # controls
        if c < 0:
            n_neg += 1
            w0 = sp.Matrix([1, sgn(s), 0])
            ctrl_D1 += w0.dot(r_plus) == l1                     # must never equal l1
        W2 = W.copy()
        W2[3, 3] = sp.Rational(3, 5)
        ctrl_D2 += bool(all(abs(ip(W2, M)) <= 1 for M in PTM_C))      # must never be feasible
        ctrl_D3 += bool((l1 - sp.Rational(1, 100)) >= w.dot(r_plus))  # claimed optimum below the dual value: refuted
    print(f'(2) rotations: {n_ang} exact angles (all quadrants, theta = pi): primal identity or l1 wrong in {bad_primal}')
    print(f'(3) state witness: fails in {bad_d1}/{n_ang}')
    print(f'(4) channel-LP witness over the 24 Clifford channels: fails in {bad_d2}/{n_ang}')
    print(f'    control D1 (unsigned witness, cos < 0): certificate closes in {ctrl_D1}/{n_neg}  [must be 0]')
    print(f'    control D2 (witness + 3/5 E33): dual feasible in {ctrl_D2}/{n_ang}  [must be 0]')
    print(f'    control D3 (claimed l1 - 1/100): consistent with the dual in {ctrl_D3}/{n_ang}  [must be 0]')
    fails += bad_primal + bad_d1 + bad_d2 + ctrl_D1 + ctrl_D2 + ctrl_D3
    print('ALL OK' if fails == 0 else f'FAILURES: {fails}')
    return 0 if fails == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
