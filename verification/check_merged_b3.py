"""2026-12-05 (external review, fix M1).  Proposition reg-twosided (ledger B3) with merged classes.

The backward step of its proof needs: every operation of a class is a dephasing in, a
measurement of, or a function of elements of <E_j>, E_j = the member axes of the class.  The
fork's group pass measures, for a class with members R_0, R_1, ..., only the products R_i R_0
(PBC_cpp_magic_2b/src/rot_reduce.cpp, T-group emission of free_group_pass), never a generator of
the free subgroup F that combines members of several classes.

Part A  (model, rotation frame)  Random instances: commuting groups of T gates split into classes
        of 1-3 members, with the pairwise emission: on the axis R_0 a gadget (odd number of
        members) or a Clifford (even), then for each other member the measurement of R_i R_0
        followed by an S on R_0 if its outcome is 1; two-sided schedule in circuit order.  The
        unsigned skeleton S is simulated step by step (start <Z_q>, L = n - rank S):
          (a)  every class measurement commutes with every earlier early readout;
          (a') every early readout stays in S;
          (b)  before each class, after its early readouts:
               L <= min(g_k, n - m + rank Omega_{>k})  and  L <= floor((t + n - m) / 2).
        Control (c): at the third class of a commuting group ALSO measure the cross-class product
        R_a R_b R_c (first members of three classes), as an abstract emission of Proposition
        groups could (a generator of F combining three classes, measured with the last of them).
        Counted: how often it anticommutes with an earlier early readout, and the failures of
        (a') and (b) that follow.  This is a sensitivity test of the check: the product is not
        required to be free (Part C has instances where it is).
Part B  (fork)  Random Clifford+T circuits compiled by `build/pbc --two-sided`; the emitted
        MSI.qasm is parsed and its skeleton simulated in the circuit frame on the data qubits for
        one random outcome record (Lemma skeleton: gadget = dephasing of its wire, auxiliary
        measurement = measurement of the data parity, this record's conditioned Cliffords as
        gates).  A class measurement = an auxiliary measurement whose bit conditions a Clifford;
        an early readout = one whose bit is never read.  Checked: (a), (a') as above, and before
        every gadget  L <= min(g_k, n - e_k)  (e_k = early readouts made so far, independent;
        e_k = m - rank Omega_{>k} is the schedule's definition) and L <= floor((t + n - m) / 2),
        t = T gates entering the pass and not deleted (from the fork's summary line).
        Part B needs the fork binary: third argument = fork root (default ../../../PBC_cpp_magic_2b).
        Its scratch files go to the fourth argument (default: a fresh temporary directory).
Part C  (two explicit instances; added after the referee report ../review_2026-12-05/REPORT.md, which
        pointed out that the control of Part A does not test that the cross-class product is FREE,
        and found instance 2).  Each: T gates with commuting axes R_1, R_2, R_3 whose free subgroup,
        computed by the free test for the group as one gate (R = Z^a h, Z^a commuting with the
        axes up to and including the group, h with the later axes and every readout), is
        <R_1 R_2 R_3>: three classes of one member each, and the free generator combines all three.
          instance 1  n = 4, m = 3 (checkable by hand): both early readouts made before the third
                      class anticommute with R_1 R_2 R_3;
          instance 2  n = m = 4, a fourth gate after the group: with R_1 R_2 R_3 measured with the
                      third class the register before the fourth gate is above the bound.
        Also (needs numpy; skipped without it): the readout law of the circuit with the early
        readouts and that late measurement equals the law of the original circuit (density matrices).
Usage: python3 -I -B check_merged_b3.py <ncirc> <seed> [fork root] [scratch dir]
       (the recorded outputs were made with ~/Documents/Claude/quantum-venv/bin/python, for numpy)
"""
import os
import random
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_register import conj, in_span, measure, nullspace, perp_intersect, rank, reduce_basis, sp  # noqa: E402


# ---------------------------------------------------------------- Part A: model
def random_ops(rng, n, k):
    ops = []
    for _ in range(k):
        c = rng.randrange(4)
        if c == 0:
            ops.append(('h', rng.randrange(n)))
        elif c == 1:
            ops.append(('s', rng.randrange(n)))
        else:
            a, b = rng.sample(range(n), 2)
            ops.append(('cx' if c == 2 else 'cz', a, b))
    return ops


def gen_instance(rng):
    """n, classes (list of dicts: axes, group index), readouts (independent, commuting)."""
    n = rng.randrange(2, 7)
    classes = []
    for gi in range(rng.randrange(1, 5)):
        ops = random_ops(rng, n, rng.randrange(4, 20))

        def axis():
            P = rng.randrange(1, 1 << n) << n            # a Z string ...
            for op in ops:                               # ... in a random Clifford frame:
                P = conj(n, P, op)                       # all axes of the group commute
            return P
        for _ in range(rng.randrange(1, 5)):
            s = rng.choices([1, 2, 3], [4, 3, 1])[0]
            r0 = axis()
            axes = [r0]
            for _ in range(s - 1):
                # another member: a different axis, or (1 in 5) the same axis again
                axes.append(r0 if rng.randrange(5) == 0 else axis())
            classes.append(dict(axes=axes, group=gi))
    ops = random_ops(rng, n, rng.randrange(0, 20))
    outs = []
    for q in rng.sample(range(n), rng.randrange(1, n + 1)):
        P = 1 << (n + q)
        for op in ops:
            P = conj(n, P, op)
        outs.append(P)
    return n, classes, outs


def run_model(rng, n, classes, outs, control):
    """One outcome record.  Returns a dict of counters."""
    m = len(outs)
    t = sum(len(c['axes']) for c in classes)
    S = [1 << (n + q) for q in range(n)]
    early, measured_b = [], {}                # early readouts (Paulis); echelon of their coefficients
    g = 0
    st = dict(class_meas=0, a_viol=0, ap_viol=0, checks=0, b_viol=0, peak_viol=0, early=0,
              ctrl=0, ctrl_anti=0)
    seen_in_group = {}

    def stay():
        piv = reduce_basis(S)
        return sum(not in_span(piv, z) for z in early)

    def s_on(R):                              # S or S^dag on the axis R (unsigned action)
        return [s ^ R if sp(n, s, R) else s for s in S]

    for k, cl in enumerate(classes):
        # early readouts before class k: readout products commuting with every later axis
        rows = []
        for later in classes[k:]:
            for a in later['axes']:
                rows.append(sum(sp(n, o, a) << q for q, o in enumerate(outs)))
        for b in nullspace(rows, m):
            v = b
            while v:
                p = v.bit_length() - 1
                if p not in measured_b:
                    break
                v ^= measured_b[p]
            if not v:
                continue
            measured_b[v.bit_length() - 1] = v
            z = 0
            for q, o in enumerate(outs):
                if (b >> q) & 1:
                    z ^= o
            S = measure(n, S, z)
            early.append(z)
            st['early'] += 1
        # (b) at this point
        L = n - rank(S)
        bound = min(g, n - m + rank(rows))
        st['checks'] += 1
        st['b_viol'] += L > bound
        st['peak_viol'] += L > (t + n - m) // 2
        # the class: gadget or Clifford on R_0, then the measured members
        axes = cl['axes']
        r0 = axes[0]
        if len(axes) % 2 == 1:
            S = perp_intersect(n, S, r0)
            g += 1
        elif rng.randrange(2):                # unconditioned part S^{C/2}: S or Z on R_0
            S = s_on(r0)
        for a in axes[1:]:
            w = a ^ r0
            if w == 0:
                continue                      # same axis: plain merge, nothing measured
            st['class_meas'] += 1
            st['a_viol'] += any(sp(n, w, z) for z in early)
            S = measure(n, S, w)
            if rng.randrange(2):              # outcome 1: conditioned S on R_0
                S = s_on(r0)
        seen = seen_in_group.setdefault(cl['group'], [])
        seen.append(r0)
        if control and len(seen) == 3:        # (c) cross-class product, measured with class 3
            w = seen[0] ^ seen[1] ^ seen[2]
            if w:
                st['ctrl'] += 1
                st['ctrl_anti'] += any(sp(n, w, z) for z in early)
                S = measure(n, S, w)
        st['ap_viol'] += stay()
    return st


def part_a(ncirc, seed):
    rng = random.Random(seed)
    tot = {}
    ctl = {}
    merged = 0
    for _ in range(ncirc):
        n, classes, outs = gen_instance(rng)
        merged += any(len(c['axes']) > 1 for c in classes)
        rec = random.Random(rng.randrange(1 << 30))
        for dst, control in ((tot, False), (ctl, True)):
            st = run_model(random.Random(rec.random()), n, classes, outs, control)
            for key, v in st.items():
                dst[key] = dst.get(key, 0) + v
    print(f'Part A (model): {ncirc} instances, {merged} with a merged class; {tot["early"]} early readouts, '
          f'{tot["class_meas"]} class measurements R_i R_0')
    print(f'  (a)  class measurement anticommuting with an earlier early readout: {tot["a_viol"]}')
    print(f"  (a') early readouts that left S: {tot['ap_viol']}")
    print(f'  (b)  bound checks {tot["checks"]}: L > min(g_k, n-m+rank Omega) in {tot["b_viol"]}, '
          f'L > floor((t+n-m)/2) in {tot["peak_viol"]}')
    print(f'  control (c): {ctl["ctrl"]} cross-class products R_a R_b R_c measured with the third class: '
          f'{ctl["ctrl_anti"]} anticommute with an earlier early readout; then early readouts out of S: '
          f'{ctl["ap_viol"]} (class-step counts), bound violated at {ctl["b_viol"]} of {ctl["checks"]} checks')
    ok = tot['a_viol'] == 0 and tot['ap_viol'] == 0 and tot['b_viol'] == 0 and tot['peak_viol'] == 0
    ctl_ok = ctl['ctrl_anti'] > 0 and ctl['ap_viol'] > 0 and ctl['b_viol'] > 0
    return ok, ctl_ok


# ---------------------------------------------------------------- Part B: the fork's emission
def gen_qasm(rng, idx):
    """Clifford+T circuits with commuting layers (ZZ and Z rotations by pi/4 between H layers)
    or dense random ones; all or some qubits read."""
    n = rng.randrange(3, 7)
    lines = []
    if idx % 3 != 2:
        for q in range(n):
            if rng.randrange(3):
                lines.append(f'h q[{q}];')
        for _ in range(rng.randrange(2, 5)):
            for _ in range(rng.randrange(2, 3 + n)):
                c = rng.randrange(6)
                t = rng.choice(['t', 't', 'tdg'])
                if c <= 1:
                    lines.append(f'{t} q[{rng.randrange(n)}];')
                elif c <= 3:
                    a, b = rng.sample(range(n), 2)
                    lines += [f'cx q[{a}],q[{b}];', f'{t} q[{b}];', f'cx q[{a}],q[{b}];']
                elif c == 4:
                    a, b = rng.sample(range(n), 2)
                    lines.append(f'cx q[{a}],q[{b}];')
                else:
                    lines.append(f's q[{rng.randrange(n)}];')
            for q in range(n):
                if rng.randrange(2):
                    lines.append(f'h q[{q}];')
    else:
        nt = rng.randrange(3, 9)
        g = ['t'] * nt + [rng.choice(['h', 's', 'cx', 'cx', 'h']) for _ in range(rng.randrange(10, 36))]
        rng.shuffle(g)
        for x in g:
            if x == 'cx':
                a, b = rng.sample(range(n), 2)
                lines.append(f'cx q[{a}],q[{b}];')
            else:
                lines.append(f'{rng.choice(["t", "tdg"]) if x == "t" else x} q[{rng.randrange(n)}];')
    meas = list(range(n)) if idx % 2 == 0 else sorted(rng.sample(range(n), rng.randrange(1, n + 1)))
    head = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{n}];', f'creg c[{len(meas)}];']
    return n, len(meas), '\n'.join(head + lines + [f'measure q[{q}] -> c[{i}];' for i, q in enumerate(meas)]) + '\n'


STAT = re.compile(r'Two-sided \(--two-sided\): (\d+) T-group\(s\) \(largest (\d+)\); (\d+) T gate\(s\) merged, '
                  r'(\d+) deleted; .*?; (\d+) auxiliary measurement\(s\), of which (\d+) early readout\(s\); '
                  r'magic qubits (\d+) -> (\d+)')


def idx_of(tok):
    return int(tok[tok.index('[') + 1:tok.index(']')])


def check_msi(rng, n, m, t, msi_lines):
    """Skeleton of the emitted circuit on the data qubits, one random outcome record."""
    read_bits = set()
    for l in msi_lines:
        if l.startswith('if('):
            read_bits.update(re.findall(r'(c_aux\[\d+\])==1', l[:l.index(')')]))
    S = [1 << (n + q) for q in range(n)]
    early, pending, bits = [], {}, {}
    g = 0
    st = dict(class_meas=0, a_viol=0, ap_viol=0, checks=0, b_viol=0, peak_viol=0, early=0,
              class_after_early=0, dep_early=0, readouts=0)

    def gate(op):
        nonlocal S, early
        S = [conj(n, s, op) for s in S]
        early = [conj(n, z, op) for z in early]

    def stay():
        piv = reduce_basis(S)
        return sum(not in_span(piv, z) for z in early)

    for raw in msi_lines:
        l = raw.strip()
        if not l or l.startswith(('OPENQASM', 'include', 'qreg', 'creg', 'barrier')):
            continue
        if l.startswith('if('):
            close = l.index(')')
            conds = re.findall(r'(c_(?:aux|magic)\[\d+\])==1', l[:close])
            if not all(bits.get(c, 0) == 1 for c in conds):
                continue
            l = l[close + 1:].strip()
        name, args = l.rstrip(';').split(' ', 1)
        if name == 'measure':
            src, dst = [x.strip() for x in args.split('->')]
            if src.startswith('q_magic'):
                bits[dst] = rng.randrange(2)
                continue
            q = idx_of(src)
            if dst.startswith('c_aux'):
                w = pending.pop(q, 0) << n
                if dst in read_bits:
                    st['class_meas'] += 1
                    st['class_after_early'] += bool(early)
                    st['a_viol'] += any(sp(n, w, z) for z in early)
                else:
                    st['early'] += 1
                    st['dep_early'] += in_span(reduce_basis(early), w) if w else 1
                S = measure(n, S, w) if w else S
                if dst not in read_bits:
                    early.append(w)
                bits[dst] = rng.randrange(2)
            else:
                assert q < n
                st['readouts'] += 1
                S = measure(n, S, 1 << (n + q))
            st['ap_viol'] += stay()
            continue
        qs = [x.strip() for x in args.split(',')]
        if name == 'cx' and qs[1].startswith('q_magic'):
            a = idx_of(qs[0])
            L = n - rank(S)
            st['checks'] += 1
            st['b_viol'] += L > min(g, n - len(early))
            st['peak_viol'] += L > (t + n - m) // 2
            S = perp_intersect(n, S, 1 << (n + a))
            g += 1
        elif name == 'cx':
            a, b = idx_of(qs[0]), idx_of(qs[1])
            assert a < n, 'auxiliary qubit as control'
            if b >= n:
                pending[b] = pending.get(b, 0) ^ (1 << a)
            else:
                gate(('cx', a, b))
        elif name in ('h', 's'):
            a = idx_of(qs[0])
            assert a < n, 'gate on an auxiliary qubit'
            gate((name, a))
        else:
            raise ValueError('unexpected line: ' + raw)
        st['ap_viol'] += stay()
    assert not pending and st['readouts'] == m
    st['gadgets'] = g
    return st


def part_b(ncirc, seed, fork, work):
    pbc = os.path.join(fork, 'build', 'pbc')
    if not os.path.exists(pbc):
        print('Part B skipped: no fork binary at', pbc)
        return None
    rng = random.Random(seed + 1)
    tot = {}
    ran = skipped = with_class = relevant = 0
    for i in range(ncirc):
        n, m, text = gen_qasm(rng, i)
        d = os.path.join(work, f'c{i}') + '/'
        os.makedirs(d, exist_ok=True)
        with open(d + 'circ.qasm', 'w') as f:
            f.write(text)
        r = subprocess.run([pbc, '--task1', d, 'circ', '--dummy', '--shots', '1', '--seed', '1', '--two-sided'],
                           capture_output=True, text=True)
        mt = STAT.search(r.stdout)
        if r.returncode != 0 or mt is None:
            skipped += 1                      # stabilizer input, or the pass was skipped
            continue
        merged, deleted, n_aux, n_early, magic_in = (int(mt.group(k)) for k in (3, 4, 5, 6, 7))
        t = magic_in - deleted
        with open(d + 'MSI.qasm') as f:
            st = check_msi(random.Random(rng.randrange(1 << 30)), n, m, t, f.read().split('\n'))
        assert st['early'] == n_early and st['class_meas'] == n_aux - n_early, (i, st, n_aux, n_early)
        ran += 1
        with_class += st['class_meas'] > 0
        relevant += st['class_after_early'] > 0
        for key, v in st.items():
            tot[key] = tot.get(key, 0) + v
    print(f'Part B (fork, --two-sided): {ran} circuits compiled ({skipped} skipped: stabilizer input or pass idle); '
          f'{with_class} with a class measurement, {relevant} with one made after an early readout')
    print(f'  emitted: {tot["gadgets"]} gadgets, {tot["early"]} early readouts ({tot["dep_early"]} dependent on earlier ones), '
          f'{tot["class_meas"]} class measurements ({tot["class_after_early"]} after an early readout)')
    print(f'  (a)  class measurement anticommuting with an earlier early readout: {tot["a_viol"]}')
    print(f"  (a') early readouts that left the skeleton group: {tot['ap_viol']}")
    print(f'  (b)  before each gadget, {tot["checks"]} checks: L > min(g_k, n-e_k) in {tot["b_viol"]}, '
          f'L > floor((t+n-m)/2) in {tot["peak_viol"]}')
    return (tot['a_viol'] == 0 and tot['ap_viol'] == 0 and tot['b_viol'] == 0 and tot['peak_viol'] == 0 and
            tot['dep_early'] == 0 and relevant > 0)


# ---------------------------------------------------------------- Part C: explicit instances
def pauli(s):
    """Pauli string, qubit 1 first -> unsigned int."""
    n, v = len(s), 0
    for q, c in enumerate(s):
        if c in 'XY':
            v |= 1 << q
        if c in 'ZY':
            v |= 1 << (n + q)
    return v


def pauli_str(n, v):
    return ''.join('IXZY'[((v >> q) & 1) | (((v >> (n + q)) & 1) << 1)] for q in range(n))


def instance(name, axes, outs, expect_L, expect_L_late, expect_anti):
    n, m, t = len(axes[0]), len(outs), len(axes)
    A, O = [pauli(a) for a in axes], [pauli(o) for o in outs]
    group = [0, 1, 2]
    ok = all(not sp(n, a, b) for a in O for b in O) and all(not sp(n, A[i], A[j]) for i in group for j in group)
    # free elements of the group
    zs = [sum(((b >> q) & 1) << (n + q) for q in range(n)) for b in range(1 << n)]
    zs = [z for z in zs if all(not sp(n, z, a) for a in A[:3])]
    free = []
    for sub in range(1, 8):
        R = 0
        for i in range(3):
            if (sub >> i) & 1:
                R ^= A[i]
        if any(all(not sp(n, R ^ z, x) for x in A[3:] + O) for z in zs):
            free.append(sub)
    f = A[0] ^ A[1] ^ A[2]

    def schedule(late):
        S = [1 << (n + q) for q in range(n)]
        early, done, Ls, bounds, g = [], {}, [], [], 0
        for k in range(t):
            rows = [sum(sp(n, o, a) << i for i, o in enumerate(O)) for a in A[k:]]
            for b in nullspace(rows, m):
                v = b
                while v:
                    pv = v.bit_length() - 1
                    if pv not in done:
                        break
                    v ^= done[pv]
                if not v:
                    continue
                done[v.bit_length() - 1] = v
                z = 0
                for i in range(m):
                    if (b >> i) & 1:
                        z ^= O[i]
                S = measure(n, S, z)
                early.append((k, z))
            Ls.append(n - rank(S))
            bounds.append(min(g, n - m + rank(rows)))
            S = perp_intersect(n, S, A[k])
            g += 1
            if late and k == 2:
                S = measure(n, S, f)
        return Ls, bounds, early

    L0, B0, early = schedule(False)
    L1, B1, _ = schedule(True)
    before = [z for k, z in early if k <= 2]
    anti = sum(sp(n, z, f) for z in before)
    viol = [(k + 1, L1[k], B1[k]) for k in range(t) if L1[k] > B1[k]]
    print(f'  {name}: axes {" ".join(axes)}; readouts {" ".join(outs)}')
    print(f'    free elements of the group <R1,R2,R3>: {["".join("R%d" % (i + 1) for i in range(3) if (s >> i) & 1) for s in free]}')
    print(f'    two-sided schedule: L before each gate {L0}, bound {B0}')
    print(f'    R1R2R3 = {pauli_str(n, f)} measured with the third class: L {L1}; above the bound at (gate, L, bound) {viol}; '
          f'{anti} of {len(before)} early readouts made before anticommute with it')
    ok = ok and free == [7] and L0 == expect_L and all(a <= b for a, b in zip(L0, B0)) and L1 == expect_L_late and anti == expect_anti
    try:
        import itertools
        import numpy as np
    except ImportError:
        print('    law: not checked (numpy missing)')
        return ok
    mats = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]], complex), 'Y': np.array([[0, -1j], [1j, 0]]),
            'Z': np.diag([1, -1]).astype(complex)}

    def M(st):
        out = np.array([[1]], complex)
        for c in st:
            out = np.kron(out, mats[c])
        return out
    N = 1 << n

    def T(st):
        R = M(st)
        return (np.eye(N) + R) / 2 + np.exp(1j * np.pi / 4) * (np.eye(N) - R) / 2

    def law(rho):
        out = []
        for bits in itertools.product([0, 1], repeat=m):
            Pi = np.eye(N, dtype=complex)
            for i, o in enumerate(outs):
                Pi = Pi @ (np.eye(N) + (-1) ** bits[i] * M(o)) / 2
            out.append(np.trace(Pi @ rho).real)
        return np.array(out)
    rho0 = np.zeros((N, N), complex)
    rho0[0, 0] = 1
    rho = rho0.copy()
    for a in axes:
        rho = T(a) @ rho @ T(a).conj().T
    ref = law(rho)
    rho = rho0.copy()
    for k, a in enumerate(axes):
        for kk, z in early:
            if kk == k:
                Z_ = M(pauli_str(n, z))
                rho = (rho + Z_ @ rho @ Z_) / 2
        rho = T(a) @ rho @ T(a).conj().T
        if k == 2:
            F_ = M(pauli_str(n, f))
            rho = (rho + F_ @ rho @ F_) / 2
    dev = float(np.max(np.abs(ref - law(rho))))
    print(f'    readout law, original circuit against (early readouts + R1R2R3 measured late): max deviation {dev:.1e}')
    return ok and dev < 1e-12


def part_c():
    print('Part C (explicit instances with a FREE cross-class generator)')
    a = instance('instance 1', ['XIII', 'IXII', 'IIXI'], ['ZIIX', 'IZZI', 'IZIX'], [0, 1, 1], [0, 1, 1], 2)
    b = instance('instance 2', ['IYYY', 'YZXY', 'XYII', 'ZIXI'], ['XYYX', 'ZIXX', 'IYIX', 'IXYZ'], [0, 1, 2, 1], [0, 1, 2, 2], 1)
    return a and b


def main():
    ncirc = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261205
    fork = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, '..', '..', '..', 'PBC_cpp_magic_2b')
    print(f'check_merged_b3.py {ncirc} {seed}')
    ok_a, ctl_a = part_a(ncirc, seed)
    if len(sys.argv) > 4:
        os.makedirs(sys.argv[4], exist_ok=True)
        ok_b = part_b(ncirc, seed, fork, sys.argv[4])
    else:
        with tempfile.TemporaryDirectory() as work:
            ok_b = part_b(ncirc, seed, fork, work)
    ok_c = part_c()
    print('RESULT:', 'PASS' if ok_a and ctl_a and ok_b is not False and ok_c else 'FAIL',
          '(Part A ok %s, control detected %s, Part B %s, Part C %s)' % (ok_a, ctl_a, 'not run' if ok_b is None else ok_b, ok_c))
    return 0 if ok_a and ctl_a and ok_b is not False and ok_c else 1


if __name__ == '__main__':
    sys.exit(main())
