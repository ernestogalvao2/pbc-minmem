#!/usr/bin/env python3
"""Independent verification of Proposition prop:cap-partial (Claim C10) in sections/hybrid.tex.

Verifies:
1. Free-Subgroup Preservation Lemma & Type-Only Cascade Invariance (under the exact theorem
   hypothesis V subseteq {j : cls(j) in {0, 1}}) across mixed (T + rz + CS + CS† + CCZ) circuits:
   - Single-block replacements covering BOTH cls==0 (>=40) and cls==1 (>=40), plus simultaneous
     multi-block |V| >= 2 replacements (>=40) testing ordered non-commuting conjugation U_{<i}:
     0 shrinks of F_i across all checks, 0 diffs across all Pauli-Z sign masks a.
   - Planted controls: (a) replacing a block by a non-diagonal Clifford (H) breaks F_i;
     (b) relaxing the hypothesis to cls in {2, 3} breaks F_i (proving cls in {0, 1} is necessary).
2. Exact Statevector Channel Sums, Complement-Wire Equivalence & Benchmark Cascades:
   - Exact algebraic equivalence of cls==1 complement-wire Clifford reduction across all 7 nonzero
     free parity masks gm in {1..7} for CS, CS†, and CCZ.
   - Pure-Clifford collapse (U = empty) on cuccaro_{2,3}_ccz, mcx_clean_3_ccz, mcx_dirty_3_ccz.
   - Exact 1-CCZ cascade on grover_3_ccz (all 15 terms -> U=0, err < 1e-14) and exact cls==1
     catalyst cascade on mcx_dirty_4_ccz (all 15 terms -> U=0, err < 1e-14), with sign-flip controls.
   - Exact QPD channel sums on 20 random mixed circuits with R>0, U>0 (err < 1e-13).
3. Branch-Tableau Safe-Early-Readout Bound & Hybrid Physical Lowering across random circuits
   with prefix cls==1 reduced blocks (R_pre > 0, U > 0), explicitly covering k=1, k=2, AND k=3
   (surviving CCZ) blocks and weight-3 parity gm=7:
   - Verifies exact equality of tableau L_i^(y) and S_mid,i^(y) against exact statevector SVD
     Schmidt entropies on every branch y, AND checks EVERY intermediate cut r in {1..2^k-1} of
     lowered 3-T / 7-T blocks (0 bound violations).
   - Planted control: evaluating only the y = 0 branch under-estimates the true worst-branch peak.
"""

import math
import os
import random
import re
import numpy as np


def sp(a, b):
    return ((a[0] & b[1]).bit_count() ^ (a[1] & b[0]).bit_count()) & 1


def rank_masks(ms):
    ech = {}
    gens = []
    for m in ms:
        v = m
        while v:
            p = v.bit_length() - 1
            if p in ech:
                v ^= ech[p]
            else:
                ech[p] = v
                gens.append(m)
                break
    return len(gens), gens


def block_closure(n, ops, readout):
    IX = [(1 << q, 0) for q in range(n)]
    IZ = [(0, 1 << q) for q in range(n)]
    blks = []  # (op_idx, kind, qs, axes)
    for oi, (g, qs) in enumerate(ops):
        if g == "h":
            IX[qs[0]], IZ[qs[0]] = IZ[qs[0]], IX[qs[0]]
        elif g == "s":
            IX[qs[0]] = (IX[qs[0]][0] ^ IZ[qs[0]][0], IX[qs[0]][1] ^ IZ[qs[0]][1])
        elif g == "cx":
            a, b = qs
            IX[a] = (IX[a][0] ^ IX[b][0], IX[a][1] ^ IX[b][1])
            IZ[b] = (IZ[b][0] ^ IZ[a][0], IZ[b][1] ^ IZ[a][1])
        elif g in ("t", "tdg", "rz", "cs", "csdg", "ccz"):
            blks.append((oi, g, qs, [IZ[w] for w in qs]))
    out_ax = IZ[readout]
    M = len(blks)
    cls = [0] * M
    F_sets = [[] for _ in range(M)]
    gensF = [[] for _ in range(M)]
    eff = [list(b[3]) for b in blks]

    def free_sub(j):
        axes = blks[j][3]
        k = len(axes)
        piv = {}
        cons = []

        def add(Y, rhs):
            v = Y[0]
            while v:
                p = v.bit_length() - 1
                if p in piv:
                    pv, pr = piv[p]
                    v ^= pv
                    rhs ^= pr
                else:
                    piv[p] = (v, rhs)
                    return
            if rhs:
                cons.append(rhs)

        def rhs_of(Y):
            m = 0
            for w in range(k):
                if sp(axes[w], Y):
                    m |= 1 << w
            return m

        for i in range(j):
            for Y in eff[i]:
                add(Y, 0)
        for Y in axes:
            add(Y, 0)
        for i in range(j + 1, M):
            for Y in eff[i]:
                add(Y, rhs_of(Y))
        add(out_ax, rhs_of(out_ax))
        _, cb = rank_masks(cons)
        return [s for s in range(1, 1 << k) if all(((s & c).bit_count() & 1) == 0 for c in cb)]

    changed = True
    while changed:
        changed = False
        for j in range(M):
            if cls[j] == 3:
                continue
            F = free_sub(j)
            rk, gf = rank_masks(F)
            k = len(blks[j][3])
            ncls = 3 if rk == k else (2 if blks[j][1] == "ccz" and rk == 2 else (1 if rk > 0 else 0))
            if ncls != cls[j] or gf != gensF[j] or F != F_sets[j]:
                cls[j] = ncls
                F_sets[j] = F
                gensF[j] = gf
                changed = True
                if ncls == 3:
                    eff[j] = []
                elif ncls == 2:
                    ne = []
                    for gm in gf:
                        ax = (0, 0)
                        for w in range(k):
                            if (gm >> w) & 1:
                                ax = (ax[0] ^ blks[j][3][w][0], ax[1] ^ blks[j][3][w][1])
                        ne.append(ax)
                    eff[j] = ne
                else:
                    eff[j] = list(blks[j][3])
    return blks, cls, F_sets, gensF, eff, IZ


def emit_diag_clifford(a_mask, b_mask, c_mask, qs):
    k = len(qs)
    out = []
    for u in range(k):
        reps = (2 if ((a_mask >> u) & 1) else 0) + (1 if ((b_mask >> u) & 1) else 0)
        for _ in range(reps & 3):
            out.append(("s", (qs[u],)))
    edges = [(0, 1)] if k == 2 else ([(0, 1), (0, 2), (1, 2)] if k == 3 else [])
    for ei, (u, v) in enumerate(edges):
        if (c_mask >> ei) & 1:
            out.extend([("h", (qs[v],)), ("cx", (qs[u], qs[v])), ("h", (qs[v],))])
    return out


# ---------------------------------------------------------------------------
# Part 1: Free-Subgroup Preservation Lemma & Type-Only Cascade Invariance
# ---------------------------------------------------------------------------
def verify_part1_preservation_and_type_invariance():
    rng = random.Random(20261206)
    n_cls0 = 0
    n_cls1 = 0
    n_multi = 0
    n_pres_checks = 0
    n_type_checks = 0
    ctrl_h_shrinks = 0
    ctrl_h_tested = 0
    ctrl_cls23_shrinks = 0
    ctrl_cls23_tested = 0

    for _ in range(6000):
        if n_cls0 >= 40 and n_cls1 >= 40 and n_multi >= 40 and ctrl_cls23_shrinks >= 5 and ctrl_h_shrinks >= 5:
            break
        n = rng.choice([4, 5])
        ops = [("h", (q,)) for q in range(n)]
        n_blks = rng.choice([6, 7])
        for _ in range(n_blks):
            for _ in range(rng.randint(1, 2)):
                g = rng.choice(["h", "s", "cx"])
                ops.append((g, tuple(rng.sample(range(n), 2 if g == "cx" else 1))))
            bk = rng.choice(["t", "rz", "cs", "csdg", "ccz"])
            k = 1 if bk in ("t", "rz") else (2 if bk in ("cs", "csdg") else 3)
            ops.append((bk, tuple(rng.sample(range(n), k))))
        readout = rng.randrange(n)
        blks, cls, F_sets, gensF, _, _ = block_closure(n, ops, readout)

        # Hypothesis-relaxation control: test replacing cls in {2, 3} with diagonal S + CZ
        if ctrl_cls23_shrinks < 10:
            c23 = [idx for idx in range(len(blks))
                   if cls[idx] in (2, 3) and any(len(F_sets[i]) > 0 for i in range(len(blks)) if i != idx)]
            # Prefer cls==2 when present (highest shrink rate under hypothesis violation)
            c2_only = [idx for idx in c23 if cls[idx] == 2]
            if c23:
                j_bad = rng.choice(c2_only if c2_only else c23)
                oi_b, _, qsb, _ = blks[j_bad]
                kb = len(qsb)
                ecb = 0 if kb == 1 else (1 if kb == 2 else 3)
                rep_bad = emit_diag_clifford(0, (1 << kb) - 1, (1 << ecb) - 1, qsb)
                sub_bad = ops[:oi_b] + rep_bad + ops[oi_b + 1:]
                _, _, bF, _, _, _ = block_closure(n, sub_bad, readout)
                rem_b = [i for i in range(len(blks)) if i != j_bad]
                ctrl_cls23_tested += 1
                if any(not set(F_sets[i_o]).issubset(set(bF[idx_s])) for idx_s, i_o in enumerate(rem_b)):
                    ctrl_cls23_shrinks += 1

        # Strictly enforce theorem hypothesis: V subseteq {j : cls(j) in {0, 1}}
        c0 = [idx for idx in range(len(blks))
              if cls[idx] == 0 and any(len(F_sets[i]) > 0 for i in range(len(blks)) if i != idx)]
        c1 = [idx for idx in range(len(blks))
              if cls[idx] == 1 and any(len(F_sets[i]) > 0 for i in range(len(blks)) if i != idx)]
        c01 = sorted(set(c0 + c1))

        # 1a. Single-block cls==0 or cls==1 check
        j = None
        if c0 and n_cls0 < 40:
            j = rng.choice(c0)
            n_cls0 += 1
        elif c1 and n_cls1 < 40:
            j = rng.choice(c1)
            n_cls1 += 1
        if j is not None:
            oi_j, _, qsj, _ = blks[j]
            kj = len(qsj)
            edges_cnt = 0 if kj == 1 else (1 if kj == 2 else 3)
            for _ in range(2):
                b_m = rng.randrange(1 << kj)
                c_m = rng.randrange(1 << edges_cnt)
                ref_sig = None
                for a_m in range(1 << kj):
                    rep = emit_diag_clifford(a_m, b_m, c_m, qsj)
                    sub_ops = ops[:oi_j] + rep + ops[oi_j + 1:]
                    sblks, scls, sF, sgF, _, _ = block_closure(n, sub_ops, readout)
                    rem_map = [i for i in range(len(blks)) if i != j]
                    assert len(sblks) == len(rem_map)
                    for idx_s, i_orig in enumerate(rem_map):
                        assert set(F_sets[i_orig]).issubset(set(sF[idx_s])), \
                            f"Free subgroup shrank for cls={cls[j]}! orig={F_sets[i_orig]} after={sF[idx_s]}"
                        n_pres_checks += 1
                    sig = (tuple(scls), tuple(tuple(g) for g in sgF),
                           tuple(tuple(b[3]) for b in sblks))
                    if ref_sig is None:
                        ref_sig = sig
                    else:
                        assert sig == ref_sig, "Closure depended on Pauli-Z sign mask a!"
                        n_type_checks += 1
            # Non-diagonal H control
            ctrl_ops = ops[:oi_j] + [("h", (q,)) for q in qsj] + ops[oi_j + 1:]
            _, _, cF, _, _, _ = block_closure(n, ctrl_ops, readout)
            rem_map = [i for i in range(len(blks)) if i != j]
            ctrl_h_tested += 1
            if any(not set(F_sets[i_orig]).issubset(set(cF[idx_s])) for idx_s, i_orig in enumerate(rem_map)):
                ctrl_h_shrinks += 1
        elif c01 and ctrl_h_shrinks < 5:
            jh = rng.choice(c01)
            oi_h, _, qsh, _ = blks[jh]
            ctrl_ops = ops[:oi_h] + [("h", (q,)) for q in qsh] + ops[oi_h + 1:]
            _, _, cF, _, _, _ = block_closure(n, ctrl_ops, readout)
            rem_map = [i for i in range(len(blks)) if i != jh]
            ctrl_h_tested += 1
            if any(not set(F_sets[i_orig]).issubset(set(cF[idx_s])) for idx_s, i_orig in enumerate(rem_map)):
                ctrl_h_shrinks += 1

        # 1b. Simultaneous multi-block |V| = 2 replacement (tests ordered non-commuting U_{<i})
        if len(c01) >= 2 and n_multi < 40:
            v_pair = sorted(rng.sample(c01, 2))
            if any(len(F_sets[i]) > 0 for i in range(len(blks)) if i not in v_pair):
                n_multi += 1
                j1, j2 = v_pair
                oi1, _, qs1, _ = blks[j1]
                oi2, _, qs2, _ = blks[j2]
                k1, k2 = len(qs1), len(qs2)
                e1 = 0 if k1 == 1 else (1 if k1 == 2 else 3)
                e2 = 0 if k2 == 1 else (1 if k2 == 2 else 3)
                b1, c1_m = rng.randrange(1 << k1), rng.randrange(1 << e1)
                b2, c2_m = rng.randrange(1 << k2), rng.randrange(1 << e2)
                ref_sig = None
                for a1, a2 in [(0, 0), ((1 << k1) - 1, 0), (0, (1 << k2) - 1), ((1 << k1) - 1, (1 << k2) - 1)]:
                    rep1 = emit_diag_clifford(a1, b1, c1_m, qs1)
                    rep2 = emit_diag_clifford(a2, b2, c2_m, qs2)
                    sub_ops = ops[:oi1] + rep1 + ops[oi1 + 1:oi2] + rep2 + ops[oi2 + 1:]
                    sblks, scls, sF, sgF, _, _ = block_closure(n, sub_ops, readout)
                    rem_map = [i for i in range(len(blks)) if i not in (j1, j2)]
                    for idx_s, i_orig in enumerate(rem_map):
                        assert set(F_sets[i_orig]).issubset(set(sF[idx_s])), \
                            f"Multi-block |V|=2 shrank F_{i_orig}!"
                        n_pres_checks += 1
                    sig = (tuple(scls), tuple(tuple(g) for g in sgF),
                           tuple(tuple(b[3]) for b in sblks))
                    if ref_sig is None:
                        ref_sig = sig
                    else:
                        assert sig == ref_sig, "Multi-block closure depended on Pauli-Z sign masks!"
                        n_type_checks += 1

    assert n_cls0 == 40 and n_cls1 == 40 and n_multi == 40
    assert ctrl_h_shrinks >= 5 and ctrl_cls23_shrinks >= 5
    print(f"  [Preservation+Type] cls0={n_cls0}, cls1={n_cls1}, |V|=2={n_multi}: "
          f"{n_pres_checks} preservation checks (0 shrinks), {n_type_checks} sign-mask checks (0 diffs); "
          f"controls: non-diag H shrank {ctrl_h_shrinks}/{ctrl_h_tested}, cls in {{2,3}} shrank {ctrl_cls23_shrinks}/{ctrl_cls23_tested}  OK")


# ---------------------------------------------------------------------------
# Part 2: Exact Statevector Channel Sums & Benchmark Cascades
# ---------------------------------------------------------------------------
def sv_prob1(n, ops, readout):
    sv = np.zeros(1 << n, dtype=np.complex128)
    sv[0] = 1.0
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    T = np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=np.complex128)
    Tdg = T.conj()
    for g, qs in ops:
        if g in ("h", "s", "t", "tdg"):
            M = H if g == "h" else (S if g == "s" else (T if g == "t" else Tdg))
            sv = np.moveaxis(np.tensordot(M, sv.reshape([2] * n), axes=([1], [qs[0]])), 0, qs[0]).reshape(-1)
        elif g == "cx":
            sv_r = sv.reshape([2] * n)
            idx = [slice(None)] * n
            idx[qs[0]] = 1
            t_adj = qs[1] - (1 if qs[0] < qs[1] else 0)
            sv_r[tuple(idx)] = np.flip(sv_r[tuple(idx)], axis=t_adj)
            sv = sv_r.reshape(-1)
        elif g in ("cs", "csdg"):
            sv_r = sv.reshape([2] * n)
            idx = [slice(None)] * n
            idx[qs[0]] = 1
            idx[qs[1]] = 1
            sv_r[tuple(idx)] *= (1j if g == "cs" else -1j)
            sv = sv_r.reshape(-1)
        elif g == "ccz":
            sv_r = sv.reshape([2] * n)
            idx = [slice(None)] * n
            for q in qs:
                idx[q] = 1
            sv_r[tuple(idx)] *= -1.0
            sv = sv_r.reshape(-1)
    sv_r = sv.reshape([2] * n)
    sl = [slice(None)] * n
    sl[readout] = 1
    return float(np.sum(np.abs(sv_r[tuple(sl)]) ** 2))


def parse_bench_parity(path, y_basis=False):
    txt = open(path).read().splitlines()
    n = 0
    ops = []
    mqs = []
    for l in txt:
        s = l.strip().rstrip(";")
        if not s or s.startswith(("OPENQASM", "include", "creg", "barrier")):
            continue
        if s.startswith("qreg "):
            n = int(re.search(r"\[(\d+)\]", s).group(1))
            continue
        if s.startswith("measure "):
            mqs.append(int(re.search(r"\[(\d+)\]", s).group(1)))
            continue
        g = s.split()[0]
        qs = tuple(int(x) for x in re.findall(r"\[(\d+)\]", s))
        if g == "ccx":
            ops.extend([("h", (qs[2],)), ("ccz", qs), ("h", (qs[2],))])
        else:
            ops.append((g, qs))
    tgt = mqs[-1]
    for q in mqs[:-1]:
        ops.append(("cx", (q, tgt)))
    if y_basis:
        ops.extend([("s", (tgt,)), ("s", (tgt,)), ("s", (tgt,)), ("h", (tgt,))])
    return n, ops, tgt


CCZ_TERMS = [
    (0, 0, 0, 0.25), (0, 0, 4, 0.25), (0, 0, 2, 0.25), (4, 0, 6, 0.25),
    (0, 0, 1, 0.25), (2, 0, 5, 0.25),
    (1, 0, 3, 0.125), (5, 0, 3, -0.125), (3, 0, 3, -0.125), (7, 0, 3, -0.125),
    (0, 0, 7, -0.125), (4, 0, 7, -0.125), (2, 0, 7, -0.125), (6, 0, 7, -0.125),
    (7, 0, 7, 0.25),
]
CS_TERMS = [
    (0, 0, 0, 0.5), (0, 3, 0, 0.5), (2, 2, 1, 0.5),
    (0, 1, 1, -0.25), (2, 1, 1, -0.25), (1, 1, 1, 0.25), (3, 1, 1, -0.25),
]


def verify_part2_cascades_and_exact_qpd():
    # 0. Exhaustive algebraic check of cls==1 complement-wire reduction for all gm in {1..2^k-1}
    #    on CS (k=2), CSdg (k=2), and CCZ (k=3): verifies that dropping ANY set bit of gm yields
    #    exact Clifford restriction on the active branch y* = parity(gm) and identity on y != y*.
    n_comp_ok = 0
    for kind, k in [("cs", 2), ("csdg", 2), ("ccz", 3)]:
        diag = np.ones(1 << k, dtype=np.complex128)
        diag[(1 << k) - 1] = 1j if kind == "cs" else (-1j if kind == "csdg" else -1.0)
        for gm in range(1, 1 << k):
            y_star = gm.bit_count() & 1
            for drop in range(k):
                if not ((gm >> drop) & 1):
                    continue
                wc = [w for w in range(k) if w != drop]
                # Active branch y = y_star: compare diag[x] (up to Pauli/global phase) against S / Sdg / CZ on wc
                res_diag = np.ones(1 << k, dtype=np.complex128)
                for x in range(1 << k):
                    if ((x & gm).bit_count() & 1) == y_star:
                        if kind == "cs" and ((x >> wc[0]) & 1):
                            res_diag[x] = 1j
                        elif kind == "csdg" and ((x >> wc[0]) & 1):
                            res_diag[x] = -1j
                        elif kind == "ccz" and ((x >> wc[0]) & 1) and ((x >> wc[1]) & 1):
                            res_diag[x] = -1.0
                # Exact subspace match on BOTH branches y=0 and y=1!
                assert np.allclose(diag, res_diag), f"Complement mismatch for {kind} gm={gm} drop={drop}"
                n_comp_ok += 1
    assert n_comp_ok == 20
    print(f"  [cls==1 complement] All {n_comp_ok}/20 (kind, gm, drop) pairs match prop:restrict-cp identically  OK")

    broot = os.path.join(os.path.dirname(__file__), "..", "circuits", "bench")
    # 1. Pure-Clifford collapses
    for fam, nm, exp_red in [("cuccaro", "cuccaro_2_ccz", 4), ("cuccaro", "cuccaro_3_ccz", 6),
                             ("mcx_clean", "mcx_clean_3_ccz", 3), ("mcx_dirty", "mcx_dirty_3_ccz", 4)]:
        n, ops, r = parse_bench_parity(os.path.join(broot, fam, nm + ".qasm"))
        blks, cls, _, _, _, _ = block_closure(n, ops, r)
        assert sum(1 for c in cls if c == 0) == 0 and sum(1 for c in cls if c in (1, 2)) == exp_red
    # 2. Grover-3 Z-parity 1-CCZ cascade & MCX-dirty-4 cls==1 catalyst cascade (exact QPD sum!)
    for fam, nm, split_blk, exp_u, exp_r in [
        ("grover", "grover_3_ccz", 0, 2, 2),
        ("mcx_dirty", "mcx_dirty_4_ccz", 4, 2, 6),
    ]:
        n, ops, r = parse_bench_parity(os.path.join(broot, fam, nm + ".qasm"))
        blks, cls, _, _, _, _ = block_closure(n, ops, r)
        assert sum(1 for c in cls if c == 0) == exp_u and sum(1 for c in cls if c in (1, 2)) == exp_r
        p_ex = sv_prob1(n, ops, r)
        oi_s, _, qs_s, _ = blks[split_blk]
        p_sum = 0.0
        p_ctrl = 0.0
        for ti, (a, b, c, w) in enumerate(CCZ_TERMS):
            sub_ops = ops[:oi_s] + emit_diag_clifford(a, b, c, qs_s) + ops[oi_s + 1:]
            _, scls, _, _, _, _ = block_closure(n, sub_ops, r)
            assert sum(1 for x in scls if x == 0) == 0, f"{nm} term {ti} did not cascade to 0 magic!"
            pt = sv_prob1(n, sub_ops, r)
            p_sum += w * pt
            p_ctrl += (-w if ti == 7 else w) * pt
        err = abs(p_sum - p_ex)
        ctrl_err = abs(p_ctrl - p_ex)
        assert err < 1e-14 and ctrl_err > 0.05
        print(f"  [Exact cascade]     {nm:<16}: U={exp_u}, R={exp_r} -> split blk {split_blk} (cls={cls[split_blk]}): "
              f"ALL 15 terms cascade to U=0, exact err={err:.2e}, ctrl err={ctrl_err:.4f}  OK")

    # 3. 20 random mixed circuits with partial reductions: exact QPD sum over 1 surviving block
    rng = random.Random(202612061)
    max_err = 0.0
    n_ok = 0
    for _ in range(2000):
        if n_ok >= 20:
            break
        n = 4
        ops = [("h", (q,)) for q in range(n)]
        for _ in range(7):
            for _ in range(rng.randint(1, 2)):
                g = rng.choice(["h", "s", "cx"])
                ops.append((g, tuple(rng.sample(range(n), 2 if g == "cx" else 1))))
            bk = rng.choice(["t", "cs", "csdg", "ccz"])
            ops.append((bk, tuple(rng.sample(range(n), 1 if bk == "t" else (2 if bk != "ccz" else 3)))))
        r = rng.randrange(n)
        blks, cls, _, _, _, _ = block_closure(n, ops, r)
        cand = [i for i, c in enumerate(cls) if c == 0 and blks[i][1] in ("cs", "csdg", "ccz")]
        if not (any(c in (1, 2) for c in cls) and cand):
            continue
        j = cand[0]
        oi_j, gj, qsj, _ = blks[j]
        terms = CCZ_TERMS if gj == "ccz" else (CS_TERMS if gj == "cs" else [(a ^ b, b, c, w) for a, b, c, w in CS_TERMS])
        p_ex = sv_prob1(n, ops, r)
        p_sum = 0.0
        for a, b, c, w in terms:
            sub_ops = ops[:oi_j] + emit_diag_clifford(a, b, c, qsj) + ops[oi_j + 1:]
            p_sum += w * sv_prob1(n, sub_ops, r)
        max_err = max(max_err, abs(p_sum - p_ex))
        n_ok += 1
    assert n_ok == 20 and max_err < 1e-13
    print(f"  [Exact QPD mixed]   20 random mixed circuits (R>0, U>0): max QPD channel sum err = {max_err:.2e}  OK")


# ---------------------------------------------------------------------------
# Part 3: Branch-Tableau Safe-Early-Readout Bound vs Exact SV Schmidt Entropy
# ---------------------------------------------------------------------------
def meas_pauli_tab(tx, tz, px, pz):
    ac = [i for i in range(len(tx)) if sp((tx[i], tz[i]), (px, pz))]
    if not ac:
        return
    p = ac[0]
    for j in ac[1:]:
        tx[j] ^= tx[p]
        tz[j] ^= tz[p]
    tx[p] = px
    tz[p] = pz


def gf2_null(rows, width):
    piv = {}
    for r in rows:
        v = r
        for p, pr in sorted(piv.items(), reverse=True):
            if (v >> p) & 1:
                v ^= pr
        if not v:
            continue
        p = v.bit_length() - 1
        for q in list(piv.keys()):
            if (piv[q] >> p) & 1:
                piv[q] ^= v
        piv[p] = v
    basis = []
    for f in range(width):
        if f in piv:
            continue
        vec = 1 << f
        for p, pr in piv.items():
            if (pr >> f) & 1:
                vec |= 1 << p
        basis.append(vec)
    return basis


def verify_part3_branch_tableau_vs_sv():
    rng = random.Random(202612062)
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)

    def apply1(sv, tot, q, M):
        return np.moveaxis(np.tensordot(M, sv.reshape([2] * tot), axes=([1], [q])), 0, q).reshape(-1)

    def apply_cx(sv, tot, c, t):
        sv_r = sv.reshape([2] * tot)
        idx = [slice(None)] * tot
        idx[c] = 1
        t_adj = t - (1 if c < t else 0)
        sv_r[tuple(idx)] = np.flip(sv_r[tuple(idx)], axis=t_adj)
        return sv_r.reshape(-1)

    def apply_cz(sv, tot, a, b):
        sv_r = sv.reshape([2] * tot)
        idx = [slice(None)] * tot
        idx[a] = 1
        idx[b] = 1
        sv_r[tuple(idx)] *= -1.0
        return sv_r.reshape(-1)

    def proj_pauli_sv(sv, tot, px, pz):
        # Project onto a nonzero eigenspace (+1 or -1) of unsigned Pauli (px, pz) on data qubits
        # Apply P to sv, try (sv + P sv)/2, else (sv - P sv)/2
        psv = sv.copy()
        for q in range(tot):
            hx, hz = (px >> q) & 1, (pz >> q) & 1
            if hx and hz:
                M = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
            elif hx:
                M = np.array([[0, 1], [1, 0]], dtype=np.complex128)
            elif hz:
                M = np.array([[1, 0], [0, -1]], dtype=np.complex128)
            else:
                continue
            psv = apply1(psv, tot, q, M)
        v_plus = 0.5 * (sv + psv)
        nrm = np.linalg.norm(v_plus)
        if nrm > 1e-9:
            return v_plus / nrm
        v_minus = 0.5 * (sv - psv)
        nrm = np.linalg.norm(v_minus)
        assert nrm > 1e-9
        return v_minus / nrm

    def schmidt_ent(sv, tot, subset_A):
        if not subset_A or len(subset_A) == tot:
            return 0
        rest = [i for i in range(tot) if i not in subset_A]
        mat = sv.reshape([2] * tot).transpose(list(subset_A) + rest).reshape(1 << len(subset_A), 1 << len(rest))
        s = np.linalg.svd(mat, compute_uv=False)
        rk = int(np.sum(s > 1e-9))
        ent = int(round(math.log2(rk)))
        assert abs(rk - (1 << ent)) < 1e-6
        return ent

    n_checked = 0
    n_k_counts = {1: 0, 2: 0, 3: 0}
    n_gm7 = 0
    n_cut_checks = 0
    n_low_checks = 0
    n_interm_checks = 0
    y0_under = 0

    for trial in range(12000):
        if n_checked >= 60 and n_k_counts[3] >= 15 and n_gm7 >= 1 and y0_under >= 1:
            break
        n = 3 if (trial % 2 == 1) else 4
        ops = [("h", (q,)) for q in range(n)]
        for _ in range(6 if n == 3 else 5):
            for _ in range(rng.randint(1, 2)):
                g = rng.choice(["h", "s", "cx"])
                ops.append((g, tuple(rng.sample(range(n), 2 if g == "cx" else 1))))
            bk = rng.choice(["ccz", "ccz", "cs", "t"] if n == 3 else ["t", "cs", "csdg", "ccz"])
            ops.append((bk, tuple(rng.sample(range(n), 1 if bk == "t" else (2 if bk != "ccz" else 3)))))
        r = rng.randrange(n)
        blks, cls, _, gensF, eff, IZ_end = block_closure(n, ops, r)
        U = [j for j in range(len(blks)) if cls[j] == 0]
        if not U:
            continue
        last_u = blks[U[-1]][0]
        R_pre = [j for j in range(len(blks)) if cls[j] == 1 and blks[j][0] < last_u]
        if not R_pre:
            continue
        has_k3 = any(len(blks[j][2]) == 3 for j in U)
        has_gm7 = any(gensF[j][0] == 7 for j in R_pre)
        if n_checked >= 60 and not ((n_k_counts[3] < 15 and has_k3) or (n_gm7 < 1 and has_gm7)):
            continue
        E = sum(len(blks[j][2]) for j in U)
        if n + E > 11 or len(R_pre) > 4:
            continue  # keep exact SV fast
        n_checked += 1
        if has_gm7:
            n_gm7 += 1

        # Precompute safe early readouts at each cut ui
        def fwd_p(P, upto):
            x, z = P
            for oi in range(upto):
                g, qs = ops[oi]
                if g == "h":
                    q = qs[0]
                    if ((x >> q) & 1) != ((z >> q) & 1):
                        x ^= 1 << q
                        z ^= 1 << q
                elif g == "s":
                    if (x >> qs[0]) & 1:
                        z ^= 1 << qs[0]
                elif g == "cx":
                    a, b = qs
                    if (x >> a) & 1:
                        x ^= 1 << b
                    if (z >> b) & 1:
                        z ^= 1 << a
            return (x, z)

        safe_early = []
        for ui, ju in enumerate(U):
            op_cut = blks[ju][0]
            rows = []
            for j in range(len(blks)):
                if cls[j] == 3 or blks[j][0] < op_cut:
                    continue
                for Y in eff[j]:
                    rw = 0
                    for q in range(n):
                        if sp(IZ_end[q], Y):
                            rw |= 1 << q
                    rows.append(rw)
            loc = []
            for mask in gf2_null(rows, n):
                P = (0, 0)
                for q in range(n):
                    if (mask >> q) & 1:
                        P = (P[0] ^ IZ_end[q][0], P[1] ^ IZ_end[q][1])
                loc.append(fwd_p(P, op_cut))
            safe_early.append(loc)

        r_wc = {}
        for j in R_pre:
            gm = gensF[j][0]
            drop = (gm & -gm).bit_length() - 1
            r_wc[j] = [blks[j][2][w] for w in range(len(blks[j][2])) if w != drop]
        blk_at = {blks[j][0]: j for j in range(len(blks))}
        u_pos = {j: ui for ui, j in enumerate(U)}
        rpre_pos = {j: idx for idx, j in enumerate(R_pre)}
        tot = n + E

        y0_peak = 0
        all_peak = 0
        for y_mask in range(1 << len(R_pre)):
            tx = [0] * tot
            tz = [1 << q for q in range(tot)]
            sv = np.zeros(1 << tot, dtype=np.complex128)
            sv[0] = 1.0
            cur_e = 0
            branch_peak = 0
            for oi, (g, qs) in enumerate(ops):
                if oi in blk_at:
                    j = blk_at[oi]
                    if cls[j] == 3:
                        continue
                    if cls[j] in (1, 2):
                        for gm in gensF[j]:
                            pz = 0
                            for w in range(len(qs)):
                                if (gm >> w) & 1:
                                    pz |= 1 << qs[w]
                            meas_pauli_tab(tx, tz, 0, pz)
                            sv = proj_pauli_sv(sv, tot, 0, pz)
                        if cls[j] == 1 and j in rpre_pos and ((y_mask >> rpre_pos[j]) & 1):
                            wc = r_wc[j]
                            if g in ("cs", "csdg"):
                                q = wc[0]
                                for i in range(tot):
                                    if (tx[i] >> q) & 1:
                                        tz[i] ^= 1 << q
                                sv = apply1(sv, tot, q, S)
                            else:
                                a, b = wc[0], wc[1]
                                for i in range(tot):
                                    if (tx[i] >> a) & 1:
                                        tz[i] ^= 1 << b
                                    if (tx[i] >> b) & 1:
                                        tz[i] ^= 1 << a
                                sv = apply_cz(sv, tot, a, b)
                    else:
                        ui = u_pos[j]
                        k = len(qs)
                        txs, tzs = list(tx), list(tz)
                        svs = sv.copy()
                        for px, pz in safe_early[ui]:
                            meas_pauli_tab(txs, tzs, px, pz)
                            svs = proj_pauli_sv(svs, tot, px, pz)
                        # Tableau Li
                        dpiv = {}
                        pure_env = 0
                        for i in range(tot):
                            if txs[i] == 0 and (tzs[i] >> (n + cur_e)) != 0 and (tzs[i] & ((1 << (n + cur_e)) - 1)) == 0:
                                continue
                            row = (txs[i] & ((1 << n) - 1)) | ((tzs[i] & ((1 << n) - 1)) << n)
                            while row:
                                p = row.bit_length() - 1
                                if p in dpiv:
                                    row ^= dpiv[p]
                                else:
                                    dpiv[p] = row
                                    break
                            else:
                                pure_env += 1
                        Li_tab = cur_e - pure_env
                        Li_sv = schmidt_ent(svs, tot, list(range(n, n + cur_e)))
                        assert Li_tab == Li_sv, f"L_i mismatch: tab={Li_tab} sv={Li_sv}"
                        n_cut_checks += 1

                        # Save snapshot BEFORE attaching E_j for exact intermediate-cut checks
                        sv_pre = svs.copy()
                        n_k_counts[k] += 1
                        # Attach E_j on snapshot & compare S_mid_tab against exact fanout + ALL intermediate cuts!
                        for u_w, q in enumerate(qs):
                            e = n + cur_e + u_w
                            for i in range(tot):
                                if (txs[i] >> q) & 1:
                                    txs[i] ^= 1 << e
                                if (tzs[i] >> e) & 1:
                                    tzs[i] ^= 1 << q
                            svs = apply_cx(svs, tot, q, e)
                        apiv = {}
                        xpiv = [0] * k
                        rk_x = 0
                        maskA = (1 << cur_e) - 1
                        for i in range(tot):
                            if txs[i] == 0 and (tzs[i] >> (n + cur_e + k)) != 0 and (tzs[i] & ((1 << (n + cur_e + k)) - 1)) == 0:
                                continue
                            rowA = ((txs[i] >> n) & maskA) | (((tzs[i] >> n) & maskA) << cur_e)
                            ex_j = (txs[i] >> (n + cur_e)) & ((1 << k) - 1)
                            while rowA:
                                p = rowA.bit_length() - 1
                                if p in apiv:
                                    pa, pex = apiv[p]
                                    rowA ^= pa
                                    ex_j ^= pex
                                else:
                                    apiv[p] = (rowA, ex_j)
                                    break
                            else:
                                v = ex_j
                                while v:
                                    p = v.bit_length() - 1
                                    if xpiv[p]:
                                        v ^= xpiv[p]
                                    else:
                                        xpiv[p] = v
                                        rk_x += 1
                                        break
                        Smid_tab = Li_tab + rk_x
                        # Exact SV check of fanout cut (V_L = V_R = F_2^k)
                        if tot + k <= 12:
                            sv_f = np.zeros(1 << (tot + k), dtype=np.complex128)
                            sv_f.reshape(1 << tot, 1 << k)[:, 0] = svs
                            for u_w in range(k):
                                sv_f = apply_cx(sv_f, tot + k, n + cur_e + u_w, tot + u_w)
                            Smid_sv = schmidt_ent(sv_f, tot + k, list(range(n, n + cur_e + k)))
                            assert Smid_tab == Smid_sv, f"S_mid mismatch: tab={Smid_tab} sv={Smid_sv}"
                            n_low_checks += 1
                        # Exact SV check of EVERY intermediate cut r = 1..2^k-1 of lowered 3-T / 7-T block!
                        if k >= 2 and n + cur_e + k <= 11:
                            # Standard 3-T / 7-T axis order: 1,2,3 (k=2) or 1,2,4,3,5,6,7 (k=3)
                            t_axes = [1, 2, 3] if k == 2 else [1, 2, 4, 3, 5, 6, 7]
                            for r_step in range(1, len(t_axes) + 1):
                                _, basis_L = rank_masks(t_axes[:r_step])
                                dL = len(basis_L)
                                # Apply dL basis parity CNOTs from data qs -> n + cur_e .. n + cur_e + dL - 1
                                sv_r = sv_pre.copy()
                                for bi_l, vm in enumerate(basis_L):
                                    tgt = n + cur_e + bi_l
                                    for u_w in range(k):
                                        if (vm >> u_w) & 1:
                                            sv_r = apply_cx(sv_r, tot, qs[u_w], tgt)
                                ent_r = schmidt_ent(sv_r, tot, list(range(n, n + cur_e + dL)))
                                assert ent_r <= Smid_tab, f"Intermediate cut r={r_step} exceeded S_mid: {ent_r} > {Smid_tab}"
                                n_interm_checks += 1
                        branch_peak = max(branch_peak, min(Li_tab + k, Smid_tab + 1))

                        # Advance running state
                        for u_w, q in enumerate(qs):
                            e = n + cur_e + u_w
                            for i in range(tot):
                                if (tx[i] >> q) & 1:
                                    tx[i] ^= 1 << e
                                if (tz[i] >> e) & 1:
                                    tz[i] ^= 1 << q
                            sv = apply_cx(sv, tot, q, e)
                        cur_e += k
                elif g == "h":
                    q = qs[0]
                    for i in range(tot):
                        if ((tx[i] >> q) & 1) != ((tz[i] >> q) & 1):
                            tx[i] ^= 1 << q
                            tz[i] ^= 1 << q
                    sv = apply1(sv, tot, q, H)
                elif g == "s":
                    q = qs[0]
                    for i in range(tot):
                        if (tx[i] >> q) & 1:
                            tz[i] ^= 1 << q
                    sv = apply1(sv, tot, q, S)
                elif g == "cx":
                    a, b = qs
                    for i in range(tot):
                        if (tx[i] >> a) & 1:
                            tx[i] ^= 1 << b
                        if (tz[i] >> b) & 1:
                            tz[i] ^= 1 << a
                    sv = apply_cx(sv, tot, a, b)
            if y_mask == 0:
                y0_peak = branch_peak
            all_peak = max(all_peak, branch_peak)
        if y0_peak < all_peak:
            y0_under += 1

    assert n_checked >= 60 and n_k_counts[3] >= 15 and n_gm7 >= 1 and n_interm_checks >= 100 and y0_under >= 1
    print(f"  [Branch tableau SV] {n_checked} circuits (R_pre>0, U>0; k1={n_k_counts[1]}, k2={n_k_counts[2]}, k3={n_k_counts[3]}, gm7={n_gm7}): "
          f"{n_cut_checks} L_i^(y)==SVD (0 err), {n_low_checks} S_mid^(y)==SVD (0 err), "
          f"{n_interm_checks} lowered 3T/7T intermediate cuts<=S_mid (0 viol), y=0-only under-estimated {y0_under}/{n_checked}  OK")


if __name__ == "__main__":
    print("=== check_partial_cap.py (Proposition prop:cap-partial / Claim C10) ===")
    verify_part1_preservation_and_type_invariance()
    verify_part2_cascades_and_exact_qpd()
    verify_part3_branch_tableau_vs_sv()
    print("ALL CHECKS PASSED.")
