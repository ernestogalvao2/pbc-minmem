"""2026-12-05 (external review, fix M2).  Is reg(pi) = max_{k<t} L(pi_{<=k}) + 1 (Section 6) an upper
bound on the peak live register when rotations are realised by repeat-until-success ladders?

Session 6b said no (referee B2, checks/review6b/B2/ladder_register_check.py): on
|0>, H, P(theta), H, read, the first rung is an anticommuting step, and "in the branch where it
fails" the second rung is a quantum measurement on two magic qubits: peak 2 > reg(pi) = 1.
But the note's shot model (Section 3, sec:cnt-model) and the fork set an anticommuting GADGET
outcome to 0, as PBC allows, and outcome 0 of a rung is success: that branch does not exist.

This script runs a first-principles PBC (Bravyi-Smith-Smolin, unsigned Paulis; the referee's
engine rewritten on integers, with dynamic ladders and the two-sided schedule's early readouts)
in two modes:
  postselect = True   anticommuting gadget outcomes are 0 (the note's model, the fork);
  postselect = False  they are fair coins (a PBC that does not post-select; Definition
                      reg-complete allows it).
Live register as in the referee's script (Definition live): (#magic qubits touched by quantum
measurements) - (#quantum measurements); while a quantum measurement is processed,
|touched u supp| - (#quantum before).

Part 1  the referee's example, both modes.
Part 2  random circuits: Clifford gates, T / T^dag gadgets (correction S on outcome 1) and generic
        rotations (ladders, rung j+1 only after a failure of rung j, at most CAP rungs), all or
        some qubits read, early readouts of the two-sided schedule in circuit order; several
        outcome records per circuit.  L(D) from the cut formula (check_register.Cut, independent
        of this engine).  Checked in every record:
          (i)   register count g - r before gate k+1 (after its early readouts) == L(D_k)
                [Theorem reg-cut: ties the engine to the formula];
          (ii)  postselect: peak <= reg(pi);
          (iii) coin flips: peak <= max_k [L(D_k) + 1 + f_{k+1}], f_{k+1} = 1 iff gate k+1 is a
                rotation whose first rung is an anticommuting step ("free");
          (iv)  a later rung is never an anticommuting or deterministic step (Prop. ladder).
        Reported: records with peak > reg(pi) in each mode (0 expected with post-selection; the
        coin-flip mode is the control: it must exceed reg(pi) somewhere).
Usage: python3 -I -B check_ladder_postselect.py <ncirc> <seed> [records per circuit]
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'register'))
from check_register import Cut, nullspace, reduce_basis, in_span, sp   # noqa: E402

CAP = 8          # rungs per ladder (a generic angle; after CAP failures the ladder is abandoned)


def conj1(N, P, op):
    """U^dag P U for one gate, unsigned (equal to U P U^dag for H, S, CX up to sign)."""
    k = op[0]
    if k == 'H':
        q = op[1]
        x, z = (P >> q) & 1, (P >> (N + q)) & 1
        P &= ~((1 << q) | (1 << (N + q)))
        return P | (z << q) | (x << (N + q))
    if k == 'S':
        q = op[1]
        return P ^ (((P >> q) & 1) << (N + q))
    a, b = op[1], op[2]                                   # CX a -> b
    P ^= ((P >> a) & 1) << b
    P ^= ((P >> (N + b)) & 1) << (N + a)
    return P


class Pbc:
    """Sequential PBC on N = nd + nm qubits: data (and auxiliary) qubits 0..nd-1 start in |0>,
    magic qubits nd.. are resources.  ops = the Clifford gates applied so far."""

    def __init__(self, nd, nm):
        self.nd, self.N = nd, nd + nm
        self.ops = []
        self.G = [1 << (self.N + q) for q in range(nd)]   # Z on every data / auxiliary qubit
        self.Vs = []
        self.touched = set()
        self.g = self.r = 0
        self.peak = 0

    def gate(self, *op):
        self.ops.append(op)

    def measure(self, q, gadget):
        """Process the measurement of qubit q now.  Returns 'anti', 'det' or 'quantum'."""
        N = self.N
        P = 1 << (N + q)
        for op in reversed(self.ops):
            P = conj1(N, P, op)
        for A, B in self.Vs:
            if sp(N, P, A) != sp(N, P, B):
                P ^= A ^ B
        anti = [h for h in self.G if sp(N, P, h)]
        if gadget:
            self.g += 1
        if anti:
            self.Vs.append((P, anti[0]))
            kind = 'anti'
            during = len(self.touched) - self.r
        elif in_span(reduce_basis(self.G), P):
            kind = 'det'
            during = len(self.touched) - self.r
        else:
            assert (P & ((1 << self.nd) - 1)) == 0, 'data X part in a commuting Pauli'
            supp = {m for m in range(self.nd, N) if (P >> m) & 1 or (P >> (N + m)) & 1}
            during = len(self.touched | supp) - self.r
            self.touched |= supp
            self.r += 1
            self.G.append(P)
            kind = 'quantum'
        self.peak = max(self.peak, during, len(self.touched) - self.r)
        return kind

    def count(self):
        return self.g - self.r


def run_record(rng, tmpl, postselect):
    """One outcome record of the template.  Returns dict(peak, counts[k], first[k], bad_rung)."""
    n, steps, meas, early = tmpl['n'], tmpl['steps'], tmpl['meas'], tmpl['early']
    n_aux = sum(len(e) for e in early)
    n_magic = sum(1 if s[0] == 'T' else CAP for s in steps if s[0] in ('T', 'R'))
    pbc = Pbc(n + n_aux, n_magic)
    aux, magic = n, n + n_aux
    counts, first = [], []
    bad_rung = 0
    k = 0
    for s in steps:
        if s[0] in ('H', 'S', 'CX'):
            pbc.gate(*s)
            continue
        # early readouts before gate k+1 (auxiliary measurements, outcome never used)
        for z in early[k]:
            pre = []
            for q in range(n):
                x, zz = (z >> q) & 1, (z >> (n + q)) & 1
                if x and zz:
                    pre += [('S', q), ('H', q)]
                elif x:
                    pre += [('H', q)]
            for op in pre:
                pbc.gate(*op)
            for q in range(n):
                if (z >> q) & 1 or (z >> (n + q)) & 1:
                    pbc.gate('CX', q, aux)
            pbc.measure(aux, gadget=False)
            aux += 1
            for op in reversed(pre):
                pbc.gate(*op)
        counts.append(pbc.count())
        w = s[1]
        if s[0] == 'T':
            pbc.gate('CX', w, magic)
            kind = pbc.measure(magic, gadget=True)
            magic += 1
            first.append(kind)
            bad_rung += kind == 'det'
            outcome = 0 if (kind == 'anti' and postselect) else rng.randrange(2)
            if outcome:
                pbc.gate('S', w)                           # the gadget's Clifford correction
        else:                                              # ladder
            base = magic
            for j in range(CAP):
                pbc.gate('CX', w, base + j)
                kind = pbc.measure(base + j, gadget=True)
                if j == 0:
                    first.append(kind)
                    bad_rung += kind == 'det'
                else:
                    bad_rung += kind != 'quantum'
                outcome = 0 if (kind == 'anti' and postselect) else rng.randrange(2)
                if outcome == 0:
                    break
            magic += CAP
        k += 1
    for q in meas:
        pbc.measure(q, gadget=False)
    return dict(peak=pbc.peak, counts=counts, first=first, bad_rung=bad_rung)


def gen_template(rng, idx):
    n = rng.randrange(1, 6)
    steps = []
    t = rng.randrange(1, 8)
    for _ in range(t):
        for _ in range(rng.randrange(0, 6)):
            c = rng.randrange(3 if n > 1 else 2)
            if c == 0:
                steps.append(('H', rng.randrange(n)))
            elif c == 1:
                steps.append(('S', rng.randrange(n)))
            else:
                a, b = rng.sample(range(n), 2)
                steps.append(('CX', a, b))
        steps.append((rng.choice(['T', 'R', 'R']), rng.randrange(n)))
    for _ in range(rng.randrange(0, 5)):
        steps.append(('H', rng.randrange(n)) if rng.randrange(2) or n == 1 else ('CX', *rng.sample(range(n), 2)))
    meas = list(range(n)) if idx % 2 == 0 else sorted(rng.sample(range(n), rng.randrange(1, n + 1)))
    return finish_template(n, steps, meas)


def finish_template(n, steps, meas):
    """Rotation-frame axes, readouts, the two-sided schedule's early readouts in the circuit frame."""
    cl = [s for s in steps if s[0] in ('H', 'S', 'CX')]
    # axes: Z_w at the gate, back through the unconditioned Cliffords before it
    axes, pos_cl = [], []
    c = 0
    for s in steps:
        if s[0] in ('H', 'S', 'CX'):
            c += 1
            continue
        P = 1 << (n + s[1])
        for op in reversed(cl[:c]):
            P = conj1(n, P, op)
        axes.append(P)
        pos_cl.append(c)
    outs = []
    for q in meas:
        P = 1 << (n + q)
        for op in reversed(cl):
            P = conj1(n, P, op)
        outs.append(P)
    t, m = len(axes), len(meas)
    early, done = [], {}
    for k in range(t):
        rows = [sum(sp(n, o, a) << i for i, o in enumerate(outs)) for a in axes[k:]]
        here = []
        for b in nullspace(rows, m):
            v = b
            while v:
                p = v.bit_length() - 1
                if p not in done:
                    break
                v ^= done[p]
            if not v:
                continue
            done[v.bit_length() - 1] = v
            # the readout product at the position of gate k+1: Z^b at the end, back through the
            # Cliffords that follow that position
            P = 0
            for i, q in enumerate(meas):
                if (b >> i) & 1:
                    P ^= 1 << (n + q)
            for op in reversed(cl[pos_cl[k]:]):
                P = conj1(n, P, op)
            here.append(P)
        early.append(here)
    cut = Cut(n, [[a] for a in axes], outs)
    Lk = [cut.L((1 << k) - 1) for k in range(t)]
    return dict(n=n, steps=steps, meas=meas, early=early, t=t, Lk=Lk,
                rot=[s[0] == 'R' for s in steps if s[0] in ('T', 'R')])


def part1():
    print("Part 1: the referee's example  |0>, H, P(theta), H, read  (reg(pi) = 1)")
    tmpl = finish_template(1, [('H', 0), ('R', 0), ('H', 0)], [0])
    assert tmpl['Lk'] == [0] and tmpl['early'] == [[]]
    ok = True
    for post in (True, False):
        peaks = {}
        for seed in range(200):
            rec = run_record(random.Random(seed), tmpl, post)
            assert rec['first'] == ['anti']
            peaks[rec['peak']] = peaks.get(rec['peak'], 0) + 1
        mode = 'post-selected (first rung outcome 0: one rung)' if post else 'coin flips for anticommuting outcomes'
        print(f'  {mode}: peak live register over 200 records: {dict(sorted(peaks.items()))}')
        ok = ok and (max(peaks) == 1 if post else max(peaks) == 2)
    return ok


def part2(ncirc, seed, nrec):
    rng = random.Random(seed)
    st = {True: dict(rec=0, over=0, viol=0, eq=0), False: dict(rec=0, over=0, viol=0, eq=0)}
    cnt_bad = rung_bad = 0
    circ_over = {True: 0, False: 0}
    with_rot = with_free = with_early = 0
    for i in range(ncirc):
        tmpl = gen_template(rng, i)
        reg = max(tmpl['Lk']) + 1
        with_rot += any(tmpl['rot'])
        with_early += any(tmpl['early'])
        free_seen = False
        for post in (True, False):
            over = False
            for _ in range(nrec):
                rec = run_record(random.Random(rng.randrange(1 << 30)), tmpl, post)
                cnt_bad += rec['counts'] != tmpl['Lk']
                rung_bad += rec['bad_rung']
                f = [int(tmpl['rot'][k] and rec['first'][k] == 'anti') for k in range(tmpl['t'])]
                free_seen = free_seen or any(f)
                bound = reg if post else max(tmpl['Lk'][k] + 1 + f[k] for k in range(tmpl['t']))
                s = st[post]
                s['rec'] += 1
                s['over'] += rec['peak'] > reg
                s['viol'] += rec['peak'] > bound
                s['eq'] += rec['peak'] == reg
                over = over or rec['peak'] > reg
            circ_over[post] += over
        with_free += free_seen
    print(f'Part 2: {ncirc} random circuits ({with_rot} with a rotation, {with_free} with a free first rung, '
          f'{with_early} with early readouts), {nrec} outcome records each and mode')
    print(f'  (i)   register count before a gate != L(D_k): {cnt_bad} records')
    print(f'  (iv)  later rungs not quantum, or a dependent gadget step: {rung_bad}')
    a, b = st[True], st[False]
    print(f'  (ii)  post-selected: peak > reg(pi) in {a["over"]} of {a["rec"]} records ({circ_over[True]} circuits); '
          f'peak = reg(pi) in {a["eq"]}')
    print(f'  (iii) coin flips:    peak > reg(pi) in {b["over"]} of {b["rec"]} records ({circ_over[False]} circuits); '
          f'peak > max_k[L+1+f] in {b["viol"]}')
    ok = cnt_bad == 0 and rung_bad == 0 and a['over'] == 0 and a['viol'] == 0 and b['viol'] == 0
    control = b['over'] > 0
    return ok, control


def main():
    ncirc = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261205
    nrec = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    print(f'check_ladder_postselect.py {ncirc} {seed} {nrec}   (ladder cap {CAP} rungs)')
    ok1 = part1()
    ok2, control = part2(ncirc, seed, nrec)
    good = ok1 and ok2 and control
    print('RESULT:', 'PASS' if good else 'FAIL',
          f'(example {ok1}, bounds {ok2}, coin-flip mode exceeds reg(pi) somewhere {control})')
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
