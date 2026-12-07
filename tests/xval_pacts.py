"""[2b, 2026-12-03] Cross-check of --free-gadgets / --nf-tree against F. C. R. Peres's PACTS
(github.com/fcrperes/PACTS, read-only clone in ../../PACTS).  Not part of `make test`: it
needs the PACTS environment.

Run from the fork root:
    ../PACTS_venv/bin/python -I -B tests/xval_pacts.py <scratch_dir> [n_random]

For each circuit (PACTS toys translated to {h, s, cx, t}, the DJ example of arXiv:2610.30315
SM F, random circuits) it compares, after free-qubit removal:
    magic qubits left, quantum measurements r, deterministic/dependent count D,
    adaptive layers (PACTS prints none: computed from its tree as in the paper).
Our T-count/phase-polynomial optimizers run before the pass and PACTS has none, so a
circuit whose T count our optimizer already lowered is reported apart ("optimizer ahead"):
there our magic count may be smaller than PACTS's.  Everything else must agree exactly.
"""
import ast
import os
import random
import re
import shutil
import subprocess
import sys

FORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACTS = os.path.join(FORK, '..', 'PACTS')
sys.path.insert(0, PACTS)
import tree  # noqa: E402

PBC = os.path.join(FORK, 'build', 'pbc')


def to_common(text):
    """x, z, sdg, cz -> {h, s, cx}; registers kept."""
    out = []
    for line in text.split('\n'):
        st = line.strip()
        m = re.match(r'^(x|z|sdg|cz)\s+(.*);', st)
        if not m:
            out.append(line)
            continue
        g, args = m.group(1), m.group(2)
        if g == 'x':
            out += [f'h {args};', f's {args};', f's {args};', f'h {args};']
        elif g == 'z':
            out += [f's {args};', f's {args};']
        elif g == 'sdg':
            out += [f's {args};'] * 3
        else:
            a, b = [x.strip() for x in args.split(',')]
            out += [f'h {b};', f'cx {a},{b};', f'h {b};']
    return '\n'.join(out)


def pacts_side(d, name):
    tree.get_pbc_tree(d, name, name + '_MSIp', name + '_pacts')
    info = {}
    paulis = []
    for line in open(os.path.join(d, 'output', name + '_pacts.txt')):
        line = line.rstrip('\n')
        if re.fullmatch(r'[+-][IXYZ]*', line):
            paulis.append(line)
        elif ': ' in line:
            k, v = line.split(': ', 1)
            info[k] = ast.literal_eval(v)
    types = info['Type of each of the measurements']
    pipc = info['Identifying PIPC']
    br = info['Branching at gadget measurements']
    trk = info['Reassignment of qubits for branchers (i.e., Sdg gates)']
    qubit_of = {b: trk[b] for b in br}
    layers, cur = 0, set()
    for P, idx in zip(paulis, pipc):
        if layers == 0 or any(P[1 + q] in 'XY' for q in cur):
            layers += 1
            cur = set()
        if idx in qubit_of:
            cur.add(qubit_of[idx])
    t_eff = len(paulis[0]) - 1 if paulis else 0
    return dict(t_eff=t_eff, r=types.count('q'),
                D=types.count('d1') + types.count('d2'), layers=layers)


def our_side(d, name):
    out = subprocess.run([PBC, '--task1', d, name, '--dummy', '--shots', '1', '--seed', '1',
                          '--free-gadgets', '--nf-tree'], capture_output=True, text=True,
                         check=True).stdout
    # [review 2026-12-05, bug 9] T count after our optimizers = deleted + left.  The line used to
    # read "N of M T-type gadgets deleted"; since S3 (2026-12-03) main.cpp prints
    # "N T-type gadget(s) deleted (magic indices ...); M magic qubits left", and the old
    # pattern no longer matched (AttributeError on the first circuit).
    m = re.search(r'Free gadgets \(--free-gadgets\): (\d+) T-type gadget\(s\) deleted'
                  r'.*?; (\d+) magic qubits left', out)
    if m is None:
        raise RuntimeError('unexpected --free-gadgets line in:\n' + out)
    t_in = int(m.group(1)) + int(m.group(2))
    txt = open(os.path.join(d, 'output', 'NF_tree.txt')).read()
    m = re.search(r'Counts: A = (\d+), D = (\d+), r = (\d+) \(magic qubits (\d+)\)', txt)
    lay = int(re.search(r'Adaptive layers \(contiguous\): (\d+)', txt).group(1))
    return dict(t_eff=int(m.group(4)), r=int(m.group(3)), D=int(m.group(2)), layers=lay,
                t_after_opt=t_in)


def rand_circuit(rng, n, ng, nt, meas):
    g = ['t'] * nt + [rng.choice(['h', 's', 'cx', 'cx', 'h']) for _ in range(ng - nt)]
    rng.shuffle(g)
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{n}];', f'creg c[{len(meas)}];']
    for x in g:
        if x == 'cx':
            a, b = rng.sample(range(n), 2)
            lines.append(f'cx q[{a}],q[{b}];')
        else:
            lines.append(f'{x} q[{rng.randrange(n)}];')
    lines += [f'measure q[{m}] -> c[{i}];' for i, m in enumerate(meas)]
    return '\n'.join(lines) + '\n'


def main():
    work = sys.argv[1]
    n_rand = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    os.makedirs(work, exist_ok=True)
    circuits = []
    toys = os.path.join(PACTS, 'toy_examples')
    for root, _, files in sorted(os.walk(toys)):
        for f in sorted(files):
            if f.endswith('.qasm'):
                circuits.append((f[:-5], to_common(open(os.path.join(root, f)).read())))
    dj = os.path.join(FORK, '..', 'pacts_review_2026-12-03', 'circuits')
    for v in ['mall', 'mq0', 'mq1', 'mq2']:
        circuits.append((f'DJ-{v}', open(os.path.join(dj, f'DJ-{v}-common.qasm')).read()))
    rng = random.Random(20261203)
    for i in range(n_rand):
        n = rng.randint(2, 6)
        nt = rng.randint(1, 10)
        meas = list(range(n)) if i % 2 == 0 else sorted(rng.sample(range(n), rng.randint(1, n)))
        circuits.append((f'rand{i}', rand_circuit(rng, n, rng.randint(nt + 3, nt + 60), nt, meas)))

    agree = ahead = fewer = 0
    sum_p = sum_o = 0
    bad = []
    for name, text in circuits:
        d = os.path.join(work, name) + '/'
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)
        open(d + name + '.qasm', 'w').write(text)
        t_in = len(re.findall(r'^\s*t\s', text, re.M))
        p = pacts_side(d, name)
        o = our_side(d, name)
        same = all(p[k] == o[k] for k in ('t_eff', 'r', 'D', 'layers'))
        if o['t_after_opt'] < t_in:
            ahead += 1
            sum_p += p['t_eff']
            sum_o += o['t_eff']
            fewer += o['t_eff'] < p['t_eff']
            if o['t_eff'] > p['t_eff']:
                bad.append((name, 'optimizer ahead but more magic qubits', p, o))
        elif same:
            agree += 1
        else:
            bad.append((name, 'mismatch', p, o))
    print(f'{len(circuits)} circuits: {agree} agree exactly, {ahead} where our optimizer '
          f'lowered T first, {len(bad)} problems')
    if ahead:
        print(f'  where our optimizer acted: fewer magic qubits than PACTS in {fewer}/{ahead}; '
              f'magic qubits left, total: ours {sum_o}, PACTS {sum_p}')
    for b in bad[:20]:
        print('  ', b)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
