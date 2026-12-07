"""Session 3 (2026-12-04) checks for sections/register.tex (ledger rows B1-B11).
Independent of the brainstorm / cutfn code (own generators, own group routines).
Unsigned Paulis on N qubits are ints: bit i = x_i, bit N+i = z_i.

Part 1  Lemma (skeleton, stepwise) on GADGETIZED circuits in the circuit frame, one random shot:
        a PBC (stabilizer group G, start <Z on data and auxiliary qubits>, magic qubits maximally
        mixed) processes U^dag Z_k U in circuit order; at every step
            g - r == (n + a) - rank S_{data+aux}   and   == n - rank S_data,
        S = unsigned stabilizer group of the dephased skeleton (gadget = Z-dephasing of its wire,
        auxiliary measurement = measurement of the data Pauli, Cliffords incl. this shot's
        corrections as gates).  Also: a gadget step anticommutes iff its wire's Z anticommutes
        with S.  Gates: T (one gadget, random S correction), ladders (1-4 rungs on one wire, final
        S^a), CS and CCZ blocks (all CNOTs first, corrections partly BETWEEN the block's
        measurements), auxiliary Pauli measurements (fork's measure_pauli circuit), partial readout.
        Controls: (c1) skeleton skips one gadget's dephasing; (c2) magic qubits start in |0>.
Part 2  Proposition (cut function) in the rotation frame, gates with 1, 2 or 3 commuting axes, any
        m <= n, random valid orders, abstract two-sided schedule: n - rank S after every gate and
        its early readouts == n - rank<S_D cap C_D^perp, C_D>, and <= min(nu_D, n-m+rank Om_{>D}).
        Control (c3): early readouts of each cut taken one gate too early.
Part 3  Time reversal (all m): rank<S_D cap C_D^perp, C_D> == rank<C_D cap S_D^perp, S_D>.
        Control (c4): intersection dropped.
Part 4  Free first rungs (single-axis gates): at a fixed order, axis anticommutes with S after the
        early readouts  ==>  anticommutes with S_D (no early readouts).  Control (c5): early
        readouts one gate too early.
Part 5  Reduction for hardness: axes X_j, readouts Z_q X^{A_q} (A symmetric, zero diagonal) give
        L(D) == rank_F2 A[D, D^c] for every D.  Control (c6): rank A[D, D].
Usage: python -I -B check_register.py <ncirc> <seed>
"""
import random
import sys


# ---------------------------------------------------------------- Pauli / group helpers
def par(v):
    return bin(v).count('1') & 1


def sp(N, a, b):
    m = (1 << N) - 1
    return par((a & m) & (b >> N)) ^ par((a >> N) & (b & m))


def reduce_basis(vs):
    """Echelon basis (dict pivot -> vector) of the span of vs."""
    piv = {}
    for v in vs:
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    return piv


def rank(vs):
    return len(reduce_basis(vs))


def in_span(piv, v):
    while v:
        p = v.bit_length() - 1
        if p not in piv:
            return False
        v ^= piv[p]
    return True


def perp_intersect(N, gens, R):
    """Generators of <gens> cap R^perp (gens independent)."""
    gens = list(gens)
    anti = [g for g in gens if sp(N, g, R)]
    if not anti:
        return gens
    g0 = anti[0]
    return [g ^ g0 if sp(N, g, R) else g for g in gens if g != g0]


def measure(N, gens, z):
    """Unsigned stabilizer group after measuring z: <S cap z^perp, z>."""
    out = perp_intersect(N, gens, z) + [z]
    return list(reduce_basis(out).values())


def nullspace(rows, ncols):
    """Basis of {b in F2^ncols : r.b = 0 for every row r} (rows are ints over ncols bits)."""
    piv = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p in piv:
                r ^= piv[p]
            else:
                piv[p] = r
                break
    # reduced row echelon
    for p in sorted(piv):
        for q in piv:
            if q != p and (piv[q] >> p) & 1:
                piv[q] ^= piv[p]
    out = []
    for f in range(ncols):
        if f in piv:
            continue
        b = 1 << f
        for p, r in piv.items():
            if (r >> f) & 1:
                b |= 1 << p
        out.append(b)
    return out


# ---------------------------------------------------------------- Clifford conjugation (unsigned)
def conj(N, P, op):
    """g P g^dag for a Clifford op; unsigned action is the same for g and g^dag."""
    kind = op[0]
    X = lambda q: (P >> q) & 1
    Z = lambda q: (P >> (N + q)) & 1
    if kind == 'h':
        q = op[1]
        x, z = X(q), Z(q)
        P &= ~((1 << q) | (1 << (N + q)))
        return P | (z << q) | (x << (N + q))
    if kind == 's':
        q = op[1]
        return P ^ (X(q) << (N + q))
    if kind == 'cx':
        c, t = op[1], op[2]
        P ^= X(c) << t
        P ^= Z(t) << (N + c)
        return P
    if kind == 'cz':
        a, b = op[1], op[2]
        xa, xb = X(a), X(b)
        return P ^ (xb << (N + a)) ^ (xa << (N + b))
    raise ValueError(kind)


# ---------------------------------------------------------------- Part 1
def gen_gadgetized(rng):
    n = rng.randrange(2, 7)
    ops = []            # ('h',q) ('s',q) ('cx',c,t) ('cz',a,b) ('meas', q, kind, wire)
    nmag = 0
    naux = 0
    pending_aux = []    # aux qubits are numbered after the magic ones at the end
    def cliff():
        k = rng.randrange(4)
        if k == 0:
            ops.append(('h', rng.randrange(n)))
        elif k == 1:
            ops.append(('s', rng.randrange(n)))
        else:
            a, b = rng.sample(range(n), 2)
            ops.append(('cx' if k == 2 else 'cz', a, b))
    events = rng.randrange(3, 12)
    kinds = set()
    for _ in range(events):
        for _ in range(rng.randrange(0, 5)):
            cliff()
        kind = rng.choices(['t', 'ladder', 'cs', 'ccz', 'aux'], [5, 2, 2, 2, 3])[0]
        if kind == 'cs' and n < 2 or kind == 'ccz' and n < 3:
            kind = 't'
        kinds.add(kind)
        if kind == 't':
            w = rng.randrange(n)
            m = ('M', nmag); nmag += 1
            ops += [('cx', w, m), ('meas', m, 'gadget', w)]
            if rng.random() < 0.5:
                ops.append(('s', w))
        elif kind == 'ladder':
            w = rng.randrange(n)
            for _ in range(rng.randrange(1, 5)):
                m = ('M', nmag); nmag += 1
                ops += [('cx', w, m), ('meas', m, 'gadget', w)]
            if rng.random() < 0.5:
                ops.append(('s', w))
        elif kind in ('cs', 'ccz'):
            k = 2 if kind == 'cs' else 3
            ws = rng.sample(range(n), k)
            ms = []
            for w in ws:
                m = ('M', nmag); nmag += 1
                ms.append(m)
                ops.append(('cx', w, m))
            diag = [('s', w) for w in ws] + [('cz', a, b) for i, a in enumerate(ws) for b in ws[i + 1:]]
            for w, m in zip(ws, ms):
                ops.append(('meas', m, 'gadget', w))
                if rng.random() < 0.4:          # part of the correction before the block ends
                    ops.append(rng.choice(diag))
            for d in diag:
                if rng.random() < 0.5:
                    ops.append(d)
        else:                                   # auxiliary measurement of a random data Pauli
            M = 0
            while M == 0:
                M = rng.getrandbits(2 * n)
            a = ('A', naux); naux += 1
            pre, post, cxs = [], [], []
            for q in range(n):
                xb, zb = (M >> q) & 1, (M >> (n + q)) & 1
                if xb and not zb:
                    pre.append(('h', q, 'pp')); post.append(('h', q, 'pp'))
                elif xb and zb:
                    pre += [('s', q, 'pp')] * 3 + [('h', q, 'pp')]
                    post += [('h', q, 'pp'), ('s', q, 'pp')]
                if xb or zb:
                    cxs.append(('cx', q, a))
            ops += pre + cxs + [('meas', a, 'aux', M)] + post
    for _ in range(rng.randrange(0, 4)):
        cliff()
    mq = rng.sample(range(n), rng.randrange(1, n + 1))
    for q in mq:
        ops.append(('meas', q, 'readout', None))
    return n, nmag, naux, ops, kinds


def run_part1(n, nmag, naux, ops, rng, control=None):
    """Returns (#steps, #mismatches, #classification mismatches)."""
    N = n + nmag + naux
    def idx(q):
        if isinstance(q, tuple):
            return n + q[1] if q[0] == 'M' else n + nmag + q[1]
        return q
    cops = []
    for op in ops:
        if op[0] == 'meas':
            cops.append(('meas', idx(op[1]), op[2], op[3]))
        elif op[0] in ('h', 's'):
            cops.append((op[0], idx(op[1])) + tuple(op[2:]))
        else:
            cops.append((op[0], idx(op[1]), idx(op[2])))
    # PBC
    init = [1 << (N + q) for q in range(n)] + [1 << (N + n + nmag + a) for a in range(naux)]
    if control == 'c2':
        init += [1 << (N + n + j) for j in range(nmag)]
    G = list(init)
    # skeleton on data + aux (Z on all)
    Sda = [1 << (N + q) for q in range(n)] + [1 << (N + n + nmag + a) for a in range(naux)]
    # skeleton on data only (n qubits)
    Sd = [1 << (n + q) for q in range(n)]
    skip = None
    gadget_ix = [i for i, op in enumerate(cops) if op[0] == 'meas' and op[2] == 'gadget']
    if control == 'c1' and gadget_ix:
        skip = rng.choice(gadget_ix)
    g = r = 0
    steps = mism = cls_mism = 0
    def to_data(P):
        # restrict an N-qubit Pauli supported on data qubits to n qubits
        xs = P & ((1 << n) - 1)
        zs = (P >> N) & ((1 << n) - 1)
        return xs | (zs << n)
    for i, op in enumerate(cops):
        if op[0] != 'meas':
            # Cliffords: data/aux skeleton conjugation (gadget CNOTs onto magic qubits skipped)
            touches_magic = any(isinstance(q, int) and n <= q < n + nmag for q in op[1:])
            if not touches_magic:
                Sda = [conj(N, s, op) for s in Sda]
                if 'pp' not in op and all(q < n for q in op[1:]):
                    Sd = [conj(n, s, op) for s in Sd]
            continue
        q, kind, extra = op[1], op[2], op[3]
        # processed Pauli U^dag Z_q U
        P = 1 << (N + q)
        for prev in reversed(cops[:i]):
            if prev[0] != 'meas':
                P = conj(N, P, prev)
        # classify
        anti = [h for h in G if sp(N, h, P)]
        piv = reduce_basis(G)
        if anti:
            cl = 'anti'
            g0 = anti[0]
            G = [h ^ g0 if sp(N, h, P) else h for h in G if h != g0] + [P]
        elif in_span(piv, P):
            cl = 'det'
        else:
            cl = 'quantum'
            G = G + [P]
        if kind == 'gadget':
            g += 1
            w = extra
            Zw_da, Zw_d = 1 << (N + w), 1 << (n + w)
            sk_anti = any(sp(N, s, Zw_da) for s in Sda)
            cls_mism += (cl == 'anti') != sk_anti or cl == 'det'
            if i != skip:
                Sda = perp_intersect(N, Sda, Zw_da)
                Sd = perp_intersect(n, Sd, Zw_d)
        elif kind == 'aux':
            Sda = measure(N, Sda, 1 << (N + q))
            Sd = measure(n, Sd, extra)
        else:
            Sda = measure(N, Sda, 1 << (N + q))
            Sd = measure(n, Sd, 1 << (n + q))
        if cl == 'quantum':
            r += 1
        L = g - r
        steps += 1
        mism += (L != n + naux - rank(Sda)) or (L != n - rank(Sd))
    return steps, mism, cls_mism


# ---------------------------------------------------------------- Part 2-5 (rotation frame)
def gen_frame(rng, single=False):
    """Random circuit in the rotation frame: gates = lists of commuting axes (n-qubit ints)."""
    n = rng.randrange(2, 7)
    cl_ops = []
    gates = []
    def back(P):
        for op in reversed(cl_ops):
            P = conj(n, P, op)
        return P
    for _ in range(rng.randrange(2, 11)):
        for _ in range(rng.randrange(0, 6)):
            k = rng.randrange(4)
            if k == 0:
                cl_ops.append(('h', rng.randrange(n)))
            elif k == 1:
                cl_ops.append(('s', rng.randrange(n)))
            else:
                a, b = rng.sample(range(n), 2)
                cl_ops.append(('cx' if k == 2 else 'cz', a, b))
        k = 1 if single else rng.choices([1, 2, 3], [5, 2, 1])[0]
        k = min(k, n)
        ws = rng.sample(range(n), k)
        gates.append([back(1 << (n + w)) for w in ws])
    for _ in range(rng.randrange(0, 6)):
        a, b = rng.sample(range(n), 2)
        cl_ops.append(rng.choice([('h', a), ('s', a), ('cx', a, b), ('cz', a, b)]))
    mq = rng.sample(range(n), rng.randrange(1, n + 1))
    outs = [back(1 << (n + q)) for q in mq]
    return n, gates, outs


class Cut:
    def __init__(self, n, gates, outs):
        self.n, self.gates, self.outs = n, gates, outs
        self.t, self.m = len(gates), len(outs)
        t = self.t
        self.pred = [0] * t
        for k in range(t):
            for j in range(k):
                if any(sp(n, a, b) for a in gates[j] for b in gates[k]):
                    self.pred[k] |= 1 << j

    def S(self, D):
        n = self.n
        rows = []
        for j in range(self.t):
            if (D >> j) & 1:
                rows += [a & ((1 << n) - 1) for a in self.gates[j]]   # X parts
        return [a << n for a in nullspace(rows, n)]                    # Z^a

    def C(self, D):
        n = self.n
        rows = []
        for j in range(self.t):
            if not (D >> j) & 1:
                for a in self.gates[j]:
                    rows.append(sum(sp(n, o, a) << q for q, o in enumerate(self.outs)))
        out = []
        for b in nullspace(rows, self.m):
            P = 0
            for q, o in enumerate(self.outs):
                if (b >> q) & 1:
                    P ^= o
            out.append(P)
        return out

    def L(self, D):
        n = self.n
        S, C = self.S(D), self.C(D)
        X = S
        for c in C:
            X = perp_intersect(n, X, c)
        return n - rank(X + C)

    def Lrev(self, D, drop=False):
        n = self.n
        S, C = self.S(D), self.C(D)
        X = C
        if not drop:
            for s in S:
                X = perp_intersect(n, X, s)
        return n - rank(X + S)

    def nu(self, D):
        return self.n - len(self.S(D))

    def h(self, D):
        return self.n - self.m + (self.m - len(self.C(D)))

    def random_order(self, rng):
        D, order = 0, []
        while len(order) < self.t:
            av = [j for j in range(self.t) if not (D >> j) & 1 and self.pred[j] & ~D == 0]
            j = rng.choice(av)
            order.append(j)
            D |= 1 << j
        return order


def run_part2(c, rng, st, early_shift=False):
    n = c.n
    order = c.random_order(rng)
    S = [1 << (n + q) for q in range(n)]
    S0 = list(S)                    # same order, no early readouts
    measured = {}
    D = 0
    for k, j in enumerate(order):
        # early readouts at the cut D (before gate j); control: one gate too early
        Dm = D | (1 << j) if early_shift else D
        for z in c.C(Dm):
            if not in_span(measured, z):
                measured = reduce_basis(list(measured.values()) + [z])
                S = measure(n, S, z)
        if len(c.gates[j]) == 1:
            R = c.gates[j][0]
            f2 = any(sp(n, s, R) for s in S)
            f0 = any(sp(n, s, R) for s in S0)
            st['rung_steps'] += 1
            st['rung_viol'] += f2 and not f0
            st['rung_removed'] += f0 and not f2
        for a in c.gates[j]:
            S = perp_intersect(n, S, a)
            S0 = perp_intersect(n, S0, a)
        D |= 1 << j
        # the early readouts of the next cut, if any gate is left
        if True:
            Dm2 = D | (1 << order[k + 1]) if (early_shift and k + 1 < c.t) else D
            for z in c.C(Dm2):      # next cut's early readouts; after the last gate: the readouts
                if not in_span(measured, z):
                    measured = reduce_basis(list(measured.values()) + [z])
                    S = measure(n, S, z)
        L = c.L(D)
        st['steps'] += 1
        st['mism'] += (n - rank(S)) != L
        st['over'] += L > min(c.nu(D), c.h(D))
        st['rev'] += L != c.Lrev(D)
        st['rev_ctrl'] += L != c.Lrev(D, drop=True)
    st['circ'] += 1
    st['partial'] += c.m < n
    st['multi'] += any(len(g) > 1 for g in c.gates)


def cut_rank(A, D, t):
    rows = []
    for i in range(t):
        if (D >> i) & 1:
            rows.append(sum(A[i][j] << j for j in range(t) if not (D >> j) & 1))
    return rank(rows)


def run_part5(rng, st):
    t = rng.randrange(2, 11)
    A = [[0] * t for _ in range(t)]
    for i in range(t):
        for j in range(i + 1, t):
            A[i][j] = A[j][i] = rng.randrange(2)
    n = t
    gates = [[1 << j] for j in range(t)]                       # X_j
    outs = [(1 << (n + q)) | sum(A[q][k] << k for k in range(t)) for q in range(t)]
    assert all(sp(n, a, b) == 0 for a in outs for b in outs)
    c = Cut(n, gates, outs)
    for _ in range(20):
        D = rng.getrandbits(t)
        L = c.L(D)
        st['sets'] += 1
        st['mism'] += L != cut_rank(A, D, t)
        st['ctrl'] += L != rank([sum(A[i][j] << j for j in range(t) if (D >> j) & 1)
                                 for i in range(t) if (D >> i) & 1])
    # the operational schedule along a random order (all axes commute: every order is valid)
    run_part2(c, rng, st['sched'])


def main():
    nc, seed = int(sys.argv[1]), int(sys.argv[2])
    rng = random.Random(seed)
    # Part 1
    tot = dict(circ=0, steps=0, mism=0, cls_mism=0, partial=0, blocks=0, ladders=0, aux=0)
    ctl = {c: dict(circ=0, steps=0, mism=0, cls_mism=0) for c in ('c1', 'c2')}
    for _ in range(nc):
        n, nmag, naux, ops, kinds = gen_gadgetized(rng)
        tot['blocks'] += bool(kinds & {'cs', 'ccz'}); tot['ladders'] += 'ladder' in kinds
        s, mm, cm = run_part1(n, nmag, naux, ops, rng)
        tot['circ'] += 1; tot['steps'] += s; tot['mism'] += mm; tot['cls_mism'] += cm
        nread = sum(1 for op in ops if op[0] == 'meas' and op[2] == 'readout')
        tot['partial'] += nread < n
        tot['aux'] += naux > 0
        for c in ('c1', 'c2'):
            s, mm, cm = run_part1(n, nmag, naux, ops, rng, control=c)
            ctl[c]['circ'] += 1; ctl[c]['steps'] += s; ctl[c]['mism'] += mm > 0; ctl[c]['cls_mism'] += cm > 0
    print('Part 1 (stepwise skeleton lemma, gadget-level PBC):', tot)
    print('  control c1 (one gadget dephasing skipped), circuits with a mismatch:', ctl['c1'])
    print('  control c2 (magic qubits start in |0>), circuits with a mismatch:', ctl['c2'])
    # Parts 2-4
    keys = dict(circ=0, steps=0, mism=0, over=0, rev=0, rev_ctrl=0, partial=0, multi=0,
                rung_steps=0, rung_viol=0, rung_removed=0)
    st, st1, ctl3 = dict(keys), dict(keys), dict(keys)
    for _ in range(nc):
        n, gates, outs = gen_frame(rng)
        run_part2(Cut(n, gates, outs), rng, st)
        n, gates, outs = gen_frame(rng, single=True)
        c = Cut(n, gates, outs)
        run_part2(c, rng, st1)
        run_part2(c, rng, ctl3, early_shift=True)
    print('Part 2-4, gates with 1-3 axes:', st)
    print('Part 2-4, single-axis gates:  ', st1)
    print('  control c3/c5 (early readouts one gate too early), single-axis:', ctl3)
    # Part 5
    st5 = dict(sets=0, mism=0, ctrl=0, sched=dict(keys))
    for _ in range(nc):
        run_part5(rng, st5)
    print('Part 5 (graph instances: L(D) = cut-rank of A):', {k: v for k, v in st5.items() if k != 'sched'})
    print('  schedule on the graph instances:', st5['sched'])


if __name__ == '__main__':
    main()
