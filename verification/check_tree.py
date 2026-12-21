"""Exact check of C5 (adaptive selection of virtual gadgets, sections/hybrid.tex).

For random small T/T^dagger circuits (all or some qubits read, exact laws by rotframe.law) and a
random DECISION TREE whose next virtual gadget (or stop) depends only on the TYPES drawn so far:
  (a) unbiasedness: sum over all kind paths of P(path) * W(path) * law(sample of the path)
      == exact law of the circuit;
  (b) second moment: E[W^2] = sum_paths P(path) W(path)^2 == number of leaves of the type tree;
  (c) generalized monotonicity / lower bound of C3 for EVERY W subset of V (not only W = {} and V):
      S_b(A) <= S_Gamma(A u W) and S_b(A) >= S_Gamma(A u W) - |V|, on random T circuits with full
      readout (Gamma, peaklib's all-pattern profiles).
Controls (must FAIL (a)): K1 rejection of some leaves (redraw = conditioning) with the weights
unchanged; K2 kinds drawn uniformly (1/3 each) with W = prod sqrt2 * sign unchanged.
Positive control (must PASS (a)): K3 next gadget chosen from the KINDS drawn (I vs Z too).
Usage: python -I -B check_tree.py [ncirc] [ncirc_mono]
"""
import itertools
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PV = os.environ.get("PBC_PEAKVIRT", os.path.join(HERE, '..', '..', '..', 'peakvirt_2026-12-04'))
sys.path.insert(0, PV)
import numpy as np  # noqa: E402
import peaklib as pk  # noqa: E402
from peaklib import cl, rf  # noqa: E402

SQ2 = 2 ** 0.5
KINDS = (('i', 0.5, 0), ('z', -(SQ2 - 1) / 2, 0), ('s', SQ2 / 2, 1))


def tree_moments(n, ops, meas, t, seed, ctrl=None):
    """returns (E[xi] as a law vector, E[W^2], number of type-leaves)"""
    leaves = set()

    def decide(path_kinds):
        """next gadget or None (stop). Depends on types only (K3: on kinds)."""
        key = tuple(k for _, k in path_kinds) if ctrl == 'K3' else tuple(1 if k == 's' else 0 for _, k in path_kinds)
        used = {j for j, _ in path_kinds}
        rng = random.Random(f'{seed}|{key}')
        free = [j for j in range(t) if j not in used]
        if not free or (path_kinds and rng.random() < 0.35) or len(path_kinds) >= 4:
            return None
        return rng.choice(free)

    def probs():
        if ctrl == 'K2':
            return [1 / 3] * 3
        return [abs(w) / SQ2 for _, w, _ in KINDS]

    def rejected(path_kinds):
        rng = random.Random(f'rej|{seed}|{tuple(k for _, k in path_kinds)}')
        return rng.random() < 0.3

    acc = 0
    m2 = 0.0
    ptot = 0.0

    def rec(path_kinds, P, W):
        nonlocal acc, m2, ptot
        j = decide(path_kinds)
        if j is None:
            if ctrl == 'K1' and rejected(path_kinds):
                return
            types = tuple(1 if k == 's' else 0 for _, k in path_kinds)
            leaves.add(types)
            law = rf.law(n, pk.sample_ops(ops, dict(path_kinds)), meas)
            acc = acc + P * W * law
            m2 += P * W * W
            ptot += P
            return
        for (k, w, _), p in zip(KINDS, probs()):
            rec(path_kinds + [(j, k)], P * p, W * SQ2 * (1 if w > 0 else -1))

    rec([], 1.0, 1.0)
    if ctrl == 'K1':
        if ptot == 0:
            return None, None, 0           # every leaf rejected: no estimator, control not run
        acc = acc / ptot                   # rejection sampling = conditioning on acceptance
        m2 = m2 / ptot
    return acc, m2, len(leaves)


def mask(js):
    return sum(1 << j for j in set(js))


def main():
    nc = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    nmono = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rng = random.Random(41)
    worst = worst_m2 = 0.0
    det = dict(K1=0, K2=0)
    runs = dict(K1=0, K2=0)
    k3_worst = 0.0
    leaves_tot = depth_hist = 0
    for ci in range(nc):
        n, ops = cl.random_small(rng, tmax=7)
        ops = [('tdg', op[1]) if op[0] == 't' and rng.random() < 0.4 else op for op in ops]
        meas = list(range(n)) if rng.random() < 0.6 else sorted(rng.sample(range(n), rng.randint(1, n - 1)))
        t = sum(op[0] in pk.TG for op in ops)
        if t == 0:
            continue
        exact = rf.law(n, ops, meas)
        e, m2, L = tree_moments(n, ops, meas, t, ci)
        worst = max(worst, float(np.abs(e - exact).max()))
        worst_m2 = max(worst_m2, abs(m2 - L))
        leaves_tot += L
        for k in ('K1', 'K2'):
            ek, _, _ = tree_moments(n, ops, meas, t, ci, ctrl=k)
            if ek is None:
                continue
            runs[k] += 1
            det[k] += float(np.abs(ek - exact).max()) > 1e-6
        e3, _, _ = tree_moments(n, ops, meas, t, ci, ctrl='K3')
        k3_worst = max(k3_worst, float(np.abs(e3 - exact).max()))
    print(f'(a,b) {nc} circuits, {leaves_tot} type-leaves in all: max |E[xi] - exact law| = {worst:.2e}; '
          f'max |E[W^2] - #leaves| = {worst_m2:.2e}')
    print(f'    controls: K1 (rejection of leaves) biased in {det["K1"]}/{runs["K1"]}; K2 (uniform kinds) biased in '
          f'{det["K2"]}/{runs["K2"]}  [both must be > 0]; K3 (decisions on kinds) max error {k3_worst:.2e}  [must be ~0]')

    # (c) generalized monotonicity / lower bound for every W subset of V
    rng = random.Random(43)
    checked = up_bad = lo_bad = tight_up = 0
    ctrl_up = 0
    for _ in range(nmono):
        n, ops = cl.random_small(rng, tmax=10)
        meas = list(range(n))
        cut = pk.cut_of(n, ops, meas)
        t = cut.t
        if t < 3:
            continue
        env = pk.Env(cut)
        G = env.G
        v = rng.randint(1, min(4, t - 1))
        V = rng.sample(range(t), v)
        rest = [j for j in range(t) if j not in V]
        rng.shuffle(rest)
        B, P = env.profiles(V, rest)
        for bi in range(len(B)):
            for k in range(len(rest) + 1):
                A = rest[:k]
                sb = int(P[bi][k])
                for r in range(v + 1):
                    for Wset in itertools.combinations(V, r):
                        s_aw = cut.gamma_entropy(G, mask(set(A) | set(Wset)))
                        checked += 1
                        up_bad += sb > s_aw
                        lo_bad += sb < s_aw - v
                        tight_up += sb == s_aw
        # control: the (false) claim S_b(A) <= S_Gamma(A) - 1 whenever S_Gamma(A) > 0
        for bi in range(len(B)):
            for k in range(1, len(rest) + 1):
                sA = cut.gamma_entropy(G, mask(rest[:k]))
                ctrl_up += sA > 0 and int(P[bi][k]) > sA - 1
    print(f'(c) {checked} (pattern, prefix A, W subset of V) triples: S_b(A) > S(A u W) in {up_bad}; '
          f'S_b(A) < S(A u W) - |V| in {lo_bad}; equality S_b(A) = S(A u W) in {tight_up}')
    print(f'    control (false claim S_b(A) <= S(A) - 1 when S(A) > 0): violated in {ctrl_up} cases  [must be > 0]')
    ok = (worst < 1e-12 and worst_m2 < 1e-9 and det['K1'] > 0 and det['K2'] > 0 and k3_worst < 1e-12
          and up_bad == 0 and lo_bad == 0 and ctrl_up > 0)
    print('ALL OK' if ok else 'FAILURES')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
