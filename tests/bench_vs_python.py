#!/usr/bin/env python3
"""Benchmark C++ PBC (optimized fork) vs Python on Task 1 and Task 2.

Measures wall-clock time for both implementations on progressively larger
circuits.  Then runs C++ alone on circuits too large for Python.

Usage:
    source ~/Documents/Claude/quantum-venv/bin/activate
    cd PBC_cpp_opt
    make clean && make pbc
    python3 tests/bench_vs_python.py
"""

import sys
import os
import subprocess
import json
import time
import tempfile
import shutil
import random
import math

# ── paths ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CPP_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
CPP_BIN = os.path.join(CPP_DIR, 'build', 'pbc')
PYTHON_DIR = os.path.abspath(os.path.join(CPP_DIR, '..', 'PBC_python'))
PY_CIRCUITS = os.path.join(PYTHON_DIR, 'PBComp')

BENCH_DIR = tempfile.mkdtemp(prefix='pbc_bench_')

# ── Qiskit compatibility shim ─────────────────────────────────────────
QISKIT_SHIM = """
import sys, types
sys.path.insert(0, '{python_dir}')
import qiskit.providers
try:
    import qiskit.providers.aer
except ModuleNotFoundError:
    import qiskit_aer
    qiskit.providers.aer = qiskit_aer
    sys.modules['qiskit.providers.aer'] = qiskit_aer
""".format(python_dir=PYTHON_DIR)


# ── Circuit generators ─────────────────────────────────────────────────

def generate_random_circuit(path, name, n_qubits, n_gates, t_prob=0.3,
                            cx_prob=0.3, seed=None, allow_tdg=False):
    """Generate a random Clifford+T QASM circuit. Returns actual T-count.

    Python's input_prep_t1 only accepts 't', not 'tdg', so by default
    we only emit T gates.  Set allow_tdg=True for C++-only circuits.
    """
    rng = random.Random(seed)
    lines = [
        'OPENQASM 2.0;',
        'include "qelib1.inc";',
        f'qreg q[{n_qubits}];',
        f'creg c[{n_qubits}];',
    ]
    t_count = 0
    for _ in range(n_gates):
        if n_qubits >= 2 and rng.random() < cx_prob:
            c = rng.randrange(n_qubits)
            t = rng.randrange(n_qubits)
            while t == c:
                t = rng.randrange(n_qubits)
            lines.append(f'cx q[{c}],q[{t}];')
        else:
            q = rng.randrange(n_qubits)
            r = rng.random()
            if r < t_prob:
                if allow_tdg:
                    g = 't' if rng.random() < 0.5 else 'tdg'
                else:
                    g = 't'
                    rng.random()  # consume the coin flip to keep seed alignment
                lines.append(f'{g} q[{q}];')
                t_count += 1
            elif r < t_prob + (1 - t_prob) / 2:
                lines.append(f'h q[{q}];')
            else:
                lines.append(f's q[{q}];')
    if t_count == 0:
        q = rng.randrange(n_qubits)
        lines += [f'h q[{q}];', f't q[{q}];', f'h q[{q}];']
        t_count = 1
    for q in range(n_qubits):
        lines.append(f'measure q[{q}] -> c[{q}];')

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, name + '.qasm'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return t_count


def emit_toffoli(lines, a, b, c):
    """Append standard Toffoli decomposition (7 T/Tdg gates)."""
    lines += [
        f'h q[{c}];',
        f'cx q[{b}],q[{c}];', f'tdg q[{c}];',
        f'cx q[{a}],q[{c}];', f't q[{c}];',
        f'cx q[{b}],q[{c}];', f'tdg q[{c}];',
        f'cx q[{a}],q[{c}];',
        f't q[{b}];', f't q[{c}];', f'h q[{c}];',
        f'cx q[{a}],q[{b}];', f't q[{a}];', f'tdg q[{b}];',
        f'cx q[{a}],q[{b}];',
    ]


def generate_toffoli_cascade(path, name, n_tof):
    """Chain of n_tof Toffoli gates. Qubits: n_tof + 2."""
    nq = n_tof + 2
    lines = [
        'OPENQASM 2.0;', 'include "qelib1.inc";',
        f'qreg q[{nq}];', f'creg c[{nq}];',
        'h q[0];', 'h q[1];',
    ]
    for i in range(n_tof):
        if i == 0:
            c1, c2 = 0, 1
        else:
            c1 = 2 + i - 1
            c2 = 0 if (i % 2 == 1) else 1
        emit_toffoli(lines, c1, c2, 2 + i)
    for q in range(nq):
        lines.append(f'measure q[{q}] -> c[{q}];')
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, name + '.qasm'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def generate_hybrid_circuit(path, name, n_qubits, n_gates, t_prob=0.3,
                            cx_prob=0.3, seed=None):
    """Random single-measurement Clifford+T circuit for Task 2 (hybrid PBC).

    Emits only T (not Tdg) for Python compatibility. Ensures t_count >= 2
    so that vq=1 is valid.  Adds H bookends on q[0] for non-trivial P(0).
    """
    rng = random.Random(seed)
    lines = [
        'OPENQASM 2.0;',
        'include "qelib1.inc";',
        f'qreg q[{n_qubits}];',
        'creg c[1];',
        'h q[0];',
    ]
    t_count = 0
    for _ in range(n_gates):
        if n_qubits >= 2 and rng.random() < cx_prob:
            c = rng.randrange(n_qubits)
            t = rng.randrange(n_qubits)
            while t == c:
                t = rng.randrange(n_qubits)
            lines.append(f'cx q[{c}],q[{t}];')
        else:
            q = rng.randrange(n_qubits)
            r = rng.random()
            if r < t_prob:
                lines.append(f't q[{q}];')  # T only, for Python compatibility
                rng.random()                 # consume coin flip to keep alignment
                t_count += 1
            elif r < t_prob + (1 - t_prob) / 2:
                lines.append(f'h q[{q}];')
            else:
                lines.append(f's q[{q}];')
    lines.append('h q[0];')
    # Ensure t_count >= 2 (need vq=1 valid, i.e. t_count >= 2)
    while t_count < 2:
        q = rng.randrange(n_qubits)
        lines.insert(-1, f't q[{q}];')
        t_count += 1
    lines.append('measure q[0] -> c[0];')

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, name + '.qasm'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return t_count


def generate_t_layer_cake(path, name, n_qubits, n_layers):
    """Alternating CX-ladder + T-layer structure."""
    lines = [
        'OPENQASM 2.0;', 'include "qelib1.inc";',
        f'qreg q[{n_qubits}];', f'creg c[{n_qubits}];',
    ]
    for i in range(n_qubits):
        lines.append(f'h q[{i}];')
    for layer in range(n_layers):
        for i in range(n_qubits - 1):
            lines.append(f'cx q[{i}],q[{i+1}];')
        for i in range(n_qubits):
            lines.append(f't q[{i}];')
        if layer < n_layers - 1:
            for i in range(n_qubits):
                lines.append(f'h q[{i}];')
    for i in range(n_qubits):
        lines.append(f'h q[{i}];')
    for q in range(n_qubits):
        lines.append(f'measure q[{q}] -> c[{q}];')
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, name + '.qasm'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ── Runners ────────────────────────────────────────────────────────────

def run_cpp_task1(circ_dir, circ_name, shots=1024, dummy=True,
                  greedy_order=-1, precompile=None, threads=1, mbqc=False):
    """Run C++ PBC Task 1. Returns (wall_seconds, t_count) or None."""
    args = [CPP_BIN, '--task1',
            circ_dir + '/', circ_name,
            '--shots', str(shots),
            '--seed', '77777',
            '--threads', str(threads)]
    if dummy:
        args.append('--dummy')
    if greedy_order >= 0:
        args += ['--greedy-order', str(greedy_order)]
    if precompile:
        args += ['--precompile', precompile]
    if mbqc:
        args.append('--mbqc')

    t0 = time.perf_counter()
    result = subprocess.run(args, capture_output=True, text=True, timeout=600)
    t1 = time.perf_counter()

    if result.returncode != 0:
        print(f"  C++ error: {result.stderr[:500]}")
        return None

    # Parse t_count from output
    t_count = 0
    for line in result.stdout.splitlines():
        if 'T gates' in line or 't_count' in line.lower():
            parts = line.split()
            for i, p in enumerate(parts):
                if p.isdigit():
                    t_count = int(p)
                    break

    return (t1 - t0, t_count)


def run_cpp_task2(circ_dir, circ_name, virtual_qubits=1, greedy_order=-1,
                  threads=1, mbqc=False):
    """Run C++ PBC Task 2 (hybrid). Returns wall_seconds or None."""
    args = [CPP_BIN, '--task2',
            circ_dir + '/', circ_name,
            '--vq', str(virtual_qubits),
            '--seed', '77777',
            '--threads', str(threads)]
    if greedy_order >= 0:
        args += ['--greedy-order', str(greedy_order)]
    if mbqc:
        args.append('--mbqc')

    t0 = time.perf_counter()
    result = subprocess.run(args, capture_output=True, text=True, timeout=600)
    t1 = time.perf_counter()

    if result.returncode != 0:
        print(f"  C++ Task 2 error: {result.stderr[:500]}")
        return None

    return t1 - t0


def run_python_task1(circ_dir, circ_name, shots=1024, dummy=False,
                     greedy_order=-1, timeout_sec=600):
    """Run Python PBC Task 1 via subprocess. Returns wall_seconds or None."""
    dummy_str = 'True' if dummy else 'False'
    script = QISKIT_SHIM + f"""
import c_and_c as cc
import input_prep_t1 as inp1
import time, json

file_loc = '{circ_dir}/'
t0 = time.perf_counter()

qc = inp1.QuCirc(file_loc, '{circ_name}')
clifford, q_count, t_count, cx_count, hs_count, nr_mmts = qc.msi_circuit(
    file_loc, 'MSI_bench')

for line in clifford:
    if line.startswith('h ') or line.startswith('s ') or line.startswith('cx '):
        first_gate_index = clifford.index(line)
        break
else:
    first_gate_index = 0

results = {{}}
for i in range({shots}):
    clist = clifford.copy()
    all_Ps, all_outcs = cc.initialize_lists(q_count, t_count)
    pipc_Ps, pipc_outcs = cc.initialize_lists(q_count, t_count)
    mat = []
    fqm = False
    for j in range(nr_mmts):
        clist, current_Pauli = cc.find_new_Pauli(clist, q_count, t_count)
        clist, pipc_Ps, mat, pipc_outcs, all_Ps, all_outcs, fqm = cc.compiling(
            clist, q_count, t_count, first_gate_index,
            pipc_Ps, mat, pipc_outcs, all_Ps, all_outcs,
            current_Pauli, fqm, dummy={dummy_str}, greedy_order={greedy_order})

    computation_outcome = ''
    for j in range(len(all_outcs[q_count + t_count:])):
        computation_outcome += str(int(all_outcs[q_count + t_count + j]))
    results[computation_outcome] = results.get(computation_outcome, 0) + 1

t1 = time.perf_counter()
print("TIME:" + str(t1 - t0))
print("META:" + json.dumps({{"q_count": q_count, "t_count": t_count,
                             "nr_mmts": nr_mmts}}))
"""
    try:
        result = subprocess.run(
            [sys.executable, '-c', script],
            capture_output=True, text=True, timeout=timeout_sec,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    except subprocess.TimeoutExpired:
        return None  # timed out

    if result.returncode != 0:
        # Check for common errors
        if 'ModuleNotFoundError' in result.stderr:
            print(f"  Python missing module: {result.stderr[:200]}")
        else:
            print(f"  Python error: {result.stderr[:300]}")
        return None

    for line in result.stdout.splitlines():
        if line.startswith('TIME:'):
            return float(line[5:])
    return None


def run_python_task2(circ_dir, circ_name, virtual_qubits=1, greedy_order=-1,
                     timeout_sec=600):
    """Run Python PBC Task 2 via subprocess. Returns wall_seconds or None."""
    script = QISKIT_SHIM + f"""
import c_and_c as cc
import input_prep_t1 as inp1
import input_prep_t2 as inp2
import time, json

file_loc = '{circ_dir}/'
t0 = time.perf_counter()

cc.hybrid_pbc(
    file_loc,
    '{circ_name}',
    'MSI_bench',
    'Resources_bench',
    greedy_order={greedy_order},
    virtual_qubits={virtual_qubits},
    precision=0.1,
    confidence_level=0.99)

t1 = time.perf_counter()
print("TIME:" + str(t1 - t0))
"""
    try:
        result = subprocess.run(
            [sys.executable, '-c', script],
            capture_output=True, text=True, timeout=timeout_sec,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    except subprocess.TimeoutExpired:
        return None

    if result.returncode != 0:
        print(f"  Python Task 2 error: {result.stderr[:300]}")
        return None

    for line in result.stdout.splitlines():
        if line.startswith('TIME:'):
            return float(line[5:])
    return None


# ── Formatting ─────────────────────────────────────────────────────────

def fmt_time(seconds):
    """Format seconds nicely."""
    if seconds is None:
        return "TIMEOUT"
    if seconds < 0.01:
        return f"{seconds*1000:.2f}ms"
    if seconds < 1:
        return f"{seconds*1000:.1f}ms"
    if seconds < 60:
        return f"{seconds:.2f}s"
    return f"{seconds/60:.1f}min"


def fmt_speedup(py_time, cpp_time):
    if py_time is None or cpp_time is None or cpp_time == 0:
        return "—"
    return f"{py_time/cpp_time:.0f}x"


# ═══════════════════════════════════════════════════════════════════════
def main():
    print("=" * 78)
    print(" C++ (OPTIMIZED) vs PYTHON — PBC PERFORMANCE BENCHMARK")
    print("=" * 78)
    print(f"C++ binary: {CPP_BIN}")
    print(f"Python dir: {PYTHON_DIR}")
    print(f"Temp dir:   {BENCH_DIR}")
    print()

    # Verify C++ binary exists
    if not os.path.isfile(CPP_BIN):
        print("ERROR: C++ binary not found. Run 'make pbc' first.")
        sys.exit(1)

    # ═══════════════════════════════════════════════════════════════════
    # PART 1: Task 1 — Hand-crafted circuits (dummy mode for pure speed)
    # ═══════════════════════════════════════════════════════════════════
    print("─" * 78)
    print(" PART 1: Task 1 — Hand-crafted circuits (dummy mode, 1024 shots)")
    print("─" * 78)
    print()

    hand_circuits = [
        ('ToyExample1', 'Toy1-input',  'Toy1 (1q, 1T)'),
        ('ToyExample2', 'Toy2-input',  'Toy2 (2q, 2T)'),
        ('ToyExample3', 'Toffoli0',    'Toffoli0 (3q, 7T)'),
        ('ToyExample3', 'Toffoli6',    'Toffoli6 (3q, 7T)'),
    ]

    SHOTS_HAND = 1024
    print(f"{'Circuit':<25} {'Python':>10} {'C++(1T)':>10} {'C++(4T)':>10} {'Speedup':>10}")
    print("-" * 65)

    for subdir, name, label in hand_circuits:
        circ_dir = os.path.join(PY_CIRCUITS, subdir)
        py_t = run_python_task1(circ_dir, name, shots=SHOTS_HAND, dummy=True)
        cpp_t1 = run_cpp_task1(circ_dir, name, shots=SHOTS_HAND, dummy=True, threads=1)
        cpp_t4 = run_cpp_task1(circ_dir, name, shots=SHOTS_HAND, dummy=True, threads=4)

        py_s = fmt_time(py_t)
        cpp1_s = fmt_time(cpp_t1[0] if cpp_t1 else None)
        cpp4_s = fmt_time(cpp_t4[0] if cpp_t4 else None)
        su = fmt_speedup(py_t, cpp_t1[0] if cpp_t1 else None)
        print(f"{label:<25} {py_s:>10} {cpp1_s:>10} {cpp4_s:>10} {su:>10}")
        sys.stdout.flush()

    print()

    # ═══════════════════════════════════════════════════════════════════
    # PART 2: Task 1 — Hand-crafted with real simulation (statevector)
    # ═══════════════════════════════════════════════════════════════════
    print("─" * 78)
    print(" PART 2: Task 1 — Hand-crafted circuits (statevector sim, 1024 shots)")
    print("─" * 78)
    print()

    print(f"{'Circuit':<25} {'Python':>10} {'C++(1T)':>10} {'C++(4T)':>10} {'Speedup':>10}")
    print("-" * 65)

    for subdir, name, label in hand_circuits:
        circ_dir = os.path.join(PY_CIRCUITS, subdir)
        py_t = run_python_task1(circ_dir, name, shots=SHOTS_HAND, dummy=False)
        cpp_t1 = run_cpp_task1(circ_dir, name, shots=SHOTS_HAND, dummy=False, threads=1)
        cpp_t4 = run_cpp_task1(circ_dir, name, shots=SHOTS_HAND, dummy=False, threads=4)

        py_s = fmt_time(py_t)
        cpp1_s = fmt_time(cpp_t1[0] if cpp_t1 else None)
        cpp4_s = fmt_time(cpp_t4[0] if cpp_t4 else None)
        su = fmt_speedup(py_t, cpp_t1[0] if cpp_t1 else None)
        print(f"{label:<25} {py_s:>10} {cpp1_s:>10} {cpp4_s:>10} {su:>10}")
        sys.stdout.flush()

    print()

    # ═══════════════════════════════════════════════════════════════════
    # PART 3: Task 1 — Random circuits, scaling with T-count
    # ═══════════════════════════════════════════════════════════════════
    print("─" * 78)
    print(" PART 3: Task 1 — Random circuits, scaling (dummy, 512 shots)")
    print("─" * 78)
    print()

    SHOTS_RAND = 512
    PY_TIMEOUT = 120  # 2 minutes per circuit for Python

    random_configs = [
        # (label, nq, ng, t_prob, cx_prob, seed)
        ("2q / 8g",    2,  8,  0.3, 0.3, 1001),
        ("3q / 15g",   3,  15, 0.3, 0.3, 1002),
        ("4q / 20g",   4,  20, 0.3, 0.3, 1003),
        ("5q / 30g",   5,  30, 0.3, 0.3, 1004),
        ("5q / 50g",   5,  50, 0.4, 0.3, 1005),
        ("8q / 40g",   8,  40, 0.3, 0.3, 1006),
        ("10q / 50g", 10,  50, 0.3, 0.3, 1007),
        ("10q / 80g", 10,  80, 0.4, 0.3, 1008),
        ("15q / 80g", 15,  80, 0.3, 0.3, 1009),
        ("20q / 100g",20, 100, 0.3, 0.3, 1010),
    ]

    print(f"{'Circuit':<18} {'rawT':>5} {'Python':>10} {'C++(1T)':>10} {'C++(4T)':>10} {'Speedup':>10}")
    print("-" * 63)

    for label, nq, ng, tp, cxp, seed in random_configs:
        raw_t = generate_random_circuit(BENCH_DIR, "bench_rand", nq, ng, tp, cxp, seed)

        py_t = run_python_task1(BENCH_DIR, "bench_rand", shots=SHOTS_RAND,
                                dummy=True, timeout_sec=PY_TIMEOUT)
        cpp_t1 = run_cpp_task1(BENCH_DIR, "bench_rand", shots=SHOTS_RAND,
                               dummy=True, threads=1)
        cpp_t4 = run_cpp_task1(BENCH_DIR, "bench_rand", shots=SHOTS_RAND,
                               dummy=True, threads=4)

        py_s = fmt_time(py_t)
        cpp1_s = fmt_time(cpp_t1[0] if cpp_t1 else None)
        cpp4_s = fmt_time(cpp_t4[0] if cpp_t4 else None)
        su = fmt_speedup(py_t, cpp_t1[0] if cpp_t1 else None)
        print(f"{label:<18} {raw_t:>5} {py_s:>10} {cpp1_s:>10} {cpp4_s:>10} {su:>10}")
        sys.stdout.flush()

    print()

    # ═══════════════════════════════════════════════════════════════════
    # PART 4: Task 1 with greedy optimizer
    # ═══════════════════════════════════════════════════════════════════
    print("─" * 78)
    print(" PART 4: Task 1 — With greedy optimizer (dummy, 512 shots, order=1)")
    print("─" * 78)
    print()

    greedy_configs = [
        ("3q / 15g",   3,  15, 0.3, 0.3, 2001),
        ("5q / 30g",   5,  30, 0.3, 0.3, 2002),
        ("5q / 50g",   5,  50, 0.4, 0.3, 2003),
        ("8q / 40g",   8,  40, 0.3, 0.3, 2004),
        ("10q / 50g", 10,  50, 0.3, 0.3, 2005),
    ]

    print(f"{'Circuit':<18} {'rawT':>5} {'Python':>10} {'C++(1T)':>10} {'C++(4T)':>10} {'Speedup':>10}")
    print("-" * 63)

    for label, nq, ng, tp, cxp, seed in greedy_configs:
        raw_t = generate_random_circuit(BENCH_DIR, "bench_greedy", nq, ng, tp, cxp, seed)

        py_t = run_python_task1(BENCH_DIR, "bench_greedy", shots=SHOTS_RAND,
                                dummy=True, greedy_order=1, timeout_sec=PY_TIMEOUT)
        cpp_t1 = run_cpp_task1(BENCH_DIR, "bench_greedy", shots=SHOTS_RAND,
                               dummy=True, greedy_order=1, threads=1)
        cpp_t4 = run_cpp_task1(BENCH_DIR, "bench_greedy", shots=SHOTS_RAND,
                               dummy=True, greedy_order=1, threads=4)

        py_s = fmt_time(py_t)
        cpp1_s = fmt_time(cpp_t1[0] if cpp_t1 else None)
        cpp4_s = fmt_time(cpp_t4[0] if cpp_t4 else None)
        su = fmt_speedup(py_t, cpp_t1[0] if cpp_t1 else None)
        print(f"{label:<18} {raw_t:>5} {py_s:>10} {cpp1_s:>10} {cpp4_s:>10} {su:>10}")
        sys.stdout.flush()

    print()

    # ═══════════════════════════════════════════════════════════════════
    # PART 5: Task 2 — Hybrid PBC
    # ═══════════════════════════════════════════════════════════════════
    print("─" * 78)
    print(" PART 5: Task 2 — Hybrid PBC (Toy2 and Toffoli0)")
    print("─" * 78)
    print()

    hybrid_circuits = [
        ('ToyExample2', 'Toy2-input-hybrid',  1, 'Toy2-hybrid (vq=1)'),
        ('ToyExample3', 'Toffoli0-hybrid',    1, 'Toffoli0-hyb (vq=1)'),
        ('ToyExample3', 'Toffoli0-hybrid',    2, 'Toffoli0-hyb (vq=2)'),
    ]

    print(f"{'Circuit':<25} {'Python':>10} {'C++(1T)':>10} {'C++(4T)':>10} {'Speedup':>10}")
    print("-" * 55)

    for subdir, name, vq, label in hybrid_circuits:
        circ_dir = os.path.join(PY_CIRCUITS, subdir)
        py_t = run_python_task2(circ_dir, name, virtual_qubits=vq, timeout_sec=PY_TIMEOUT)
        cpp_t1 = run_cpp_task2(circ_dir, name, virtual_qubits=vq, threads=1)
        cpp_t4 = run_cpp_task2(circ_dir, name, virtual_qubits=vq, threads=4)

        py_s = fmt_time(py_t)
        cpp1_s = fmt_time(cpp_t1 if cpp_t1 else None)
        cpp4_s = fmt_time(cpp_t4 if cpp_t4 else None)
        su = fmt_speedup(py_t, cpp_t1)
        print(f"{label:<25} {py_s:>10} {cpp1_s:>10} {cpp4_s:>10} {su:>10}")
        sys.stdout.flush()

    print()

    # ═══════════════════════════════════════════════════════════════════
    # PART 6: C++ only — beyond Python's reach
    # ═══════════════════════════════════════════════════════════════════
    print("─" * 78)
    print(" PART 6: C++ only — larger circuits (dummy, 1024 shots, greedy=1)")
    print("─" * 78)
    print()

    # For large circuits, use fewer shots and no greedy for the biggest.
    large_configs = [
        # (label, nq, ng, t_prob, cx_prob, seed, shots, go)
        ("Rand 10q/50g",   10,  50, 0.3, 0.3, 3001, 512, 1),
        ("Rand 15q/80g",   15,  80, 0.3, 0.3, 3002, 512, 1),
        ("Rand 20q/100g",  20, 100, 0.3, 0.3, 3003, 512, 1),
        ("Rand 30q/150g",  30, 150, 0.3, 0.3, 3004, 256, 1),
        ("Rand 50q/200g",  50, 200, 0.3, 0.3, 3005, 256, 1),
        ("Rand 50q/300g",  50, 300, 0.4, 0.3, 3006, 128, -1),
        ("Rand 80q/300g",  80, 300, 0.3, 0.3, 3007, 128, -1),
        ("Rand 100q/400g",100, 400, 0.3, 0.3, 3008, 64,  -1),
    ]

    print(f"{'Circuit':<20} {'rawT':>5} {'shots':>5} {'C++(1T)':>10} {'C++(4T)':>10} {'w/precomp':>10}")
    print("-" * 60)

    for label, nq, ng, tp, cxp, seed, shots, go in large_configs:
        raw_t = generate_random_circuit(BENCH_DIR, "bench_large", nq, ng, tp, cxp, seed,
                                        allow_tdg=True)

        cpp_t1 = run_cpp_task1(BENCH_DIR, "bench_large", shots=shots,
                               dummy=True, greedy_order=go, threads=1)
        cpp_t4 = run_cpp_task1(BENCH_DIR, "bench_large", shots=shots,
                               dummy=True, greedy_order=go, threads=4)
        cpp_pre = run_cpp_task1(BENCH_DIR, "bench_large", shots=shots,
                                dummy=True, greedy_order=go, precompile='o1', threads=4)

        cpp1_s = fmt_time(cpp_t1[0] if cpp_t1 else None)
        cpp4_s = fmt_time(cpp_t4[0] if cpp_t4 else None)
        cppp_s = fmt_time(cpp_pre[0] if cpp_pre else None)
        go_str = f"go={go}" if go >= 0 else "no-go"
        print(f"{label:<20} {raw_t:>5} {shots:>5} {cpp1_s:>10} {cpp4_s:>10} {cppp_s:>10}")
        sys.stdout.flush()

    print()

    # ═══════════════════════════════════════════════════════════════════
    # PART 7: Structured circuits — C++ only, larger sizes
    # ═══════════════════════════════════════════════════════════════════
    print("─" * 78)
    print(" PART 7: Structured circuits — C++ only (dummy, 1024 shots, greedy=1)")
    print("─" * 78)
    print()

    print(f"{'Circuit':<25} {'C++(1T)':>10} {'C++(4T)':>10} {'w/precomp':>10}")
    print("-" * 55)

    struct_circuits = [
        # (label, gen_fn, shots, go)
        ("TofCascade(5)",  lambda: generate_toffoli_cascade(BENCH_DIR, "struct", 5),  512, 1),
        ("TofCascade(10)", lambda: generate_toffoli_cascade(BENCH_DIR, "struct", 10), 256, 1),
        ("TofCascade(15)", lambda: generate_toffoli_cascade(BENCH_DIR, "struct", 15), 128, 1),
        ("TLayer(10q,3L)", lambda: generate_t_layer_cake(BENCH_DIR, "struct", 10, 3), 256, 1),
        ("TLayer(20q,3L)", lambda: generate_t_layer_cake(BENCH_DIR, "struct", 20, 3), 128, -1),
        ("TLayer(30q,2L)", lambda: generate_t_layer_cake(BENCH_DIR, "struct", 30, 2), 128, -1),
    ]

    for label, gen_fn, shots, go in struct_circuits:
        gen_fn()
        cpp_t1 = run_cpp_task1(BENCH_DIR, "struct", shots=shots,
                               dummy=True, greedy_order=go, threads=1)
        cpp_t4 = run_cpp_task1(BENCH_DIR, "struct", shots=shots,
                               dummy=True, greedy_order=go, threads=4)
        cpp_pre = run_cpp_task1(BENCH_DIR, "struct", shots=shots,
                                dummy=True, greedy_order=go, precompile='o1', threads=4)

        cpp1_s = fmt_time(cpp_t1[0] if cpp_t1 else None)
        cpp4_s = fmt_time(cpp_t4[0] if cpp_t4 else None)
        cppp_s = fmt_time(cpp_pre[0] if cpp_pre else None)
        print(f"{label:<25} {cpp1_s:>10} {cpp4_s:>10} {cppp_s:>10}")
        sys.stdout.flush()

    print()

    # ═══════════════════════════════════════════════════════════════════
    # PART 8: Python vs C++ standard vs C++ MBQC — Task 1 and Task 2
    # ═══════════════════════════════════════════════════════════════════
    print("─" * 78)
    print(" PART 8: Python vs C++ vs C++(MBQC) — Task 1 and Task 2")
    print(" (Task 1: dummy mode, go=1; Task 2: real sim, vq=1, ε=0.1, CL=0.99)")
    print("─" * 78)
    print()

    SHOTS_P8 = 512
    PY_TIMEOUT_P8 = 180

    # ── Task 1 ──────────────────────────────────────────────────────────
    print(f"  Task 1  ({SHOTS_P8} shots, dummy mode, greedy order 1)")
    print(f"  {'Circuit':<22} {'t':>3}  {'Python':>10} {'C++':>10} {'C++ MBQC':>10}"
          f"  {'Py→C++':>7} {'Py→MBQC':>8} {'C++→MBQC':>9}")
    print("  " + "─" * 74)

    t1_configs = [
        # (label, nq, ng, t_prob, cx_prob, seed)
        ("3q / 20g",  3,  20, 0.35, 0.3, 8001),
        ("4q / 30g",  4,  30, 0.30, 0.3, 8002),
        ("4q / 50g",  4,  50, 0.35, 0.3, 8003),
        ("5q / 50g",  5,  50, 0.30, 0.3, 8004),
        ("5q / 70g",  5,  70, 0.35, 0.3, 8005),
        ("6q / 80g",  6,  80, 0.30, 0.3, 8006),
        ("8q / 80g",  8,  80, 0.30, 0.3, 8007),
    ]

    for label, nq, ng, tp, cxp, seed in t1_configs:
        t_count = generate_random_circuit(BENCH_DIR, "p8_t1", nq, ng, tp, cxp, seed)
        py  = run_python_task1(BENCH_DIR, "p8_t1", shots=SHOTS_P8, dummy=True,
                               greedy_order=1, timeout_sec=PY_TIMEOUT_P8)
        cpp = run_cpp_task1(BENCH_DIR, "p8_t1", shots=SHOTS_P8, dummy=True,
                            greedy_order=1, threads=1)
        mbq = run_cpp_task1(BENCH_DIR, "p8_t1", shots=SHOTS_P8, dummy=True,
                            greedy_order=1, threads=1, mbqc=True)

        def fu(a, b):
            if a and b and b[0] > 0:
                return f'{a/b[0]:5.1f}×'
            if a and b is None:
                return '     ?'
            return '     —'
        def fu2(a, b):
            if a and b and a[0] > 0 and b[0] > 0:
                return f'{a[0]/b[0]:5.1f}×'
            return '     —'
        def ft(v):
            if v is None: return '   TIMEOUT'
            return fmt_time(v)
        def ftc(v):
            if v is None: return '   TIMEOUT'
            return fmt_time(v[0])

        print(f"  {label:<22} {t_count:>3}  {ft(py):>10} {ftc(cpp):>10} {ftc(mbq):>10}"
              f"  {fu(py,cpp):>7} {fu(py,mbq):>8} {fu2(cpp,mbq):>9}")
        sys.stdout.flush()

    print()

    # ── Task 2 ──────────────────────────────────────────────────────────
    print(f"  Task 2  (vq=1, ε=0.1, CL=0.99, real statevector)")
    print(f"  {'Circuit':<22} {'t':>3}  {'Python':>10} {'C++':>10} {'C++ MBQC':>10}"
          f"  {'Py→C++':>7} {'Py→MBQC':>8} {'C++→MBQC':>9}")
    print("  " + "─" * 74)

    # Named circuits first
    named_hyb = [
        (os.path.join(PY_CIRCUITS, 'ToyExample2'), 'Toy2-input-hybrid',
         'Toy2-hybrid    ', None),
        (os.path.join(PY_CIRCUITS, 'ToyExample3'), 'Toffoli0-hybrid',
         'Toffoli0-hybrid', None),
    ]

    for circ_dir, name, label, _ in named_hyb:
        py  = run_python_task2(circ_dir, name, virtual_qubits=1,
                               timeout_sec=PY_TIMEOUT_P8)
        cpp = run_cpp_task2(circ_dir, name, virtual_qubits=1, threads=1)
        mbq = run_cpp_task2(circ_dir, name, virtual_qubits=1, threads=1, mbqc=True)

        def fts(v): return fmt_time(v) if v else '   TIMEOUT'
        def sus(a, b):
            if a and b and b > 0: return f'{a/b:5.1f}×'
            return '     —'

        print(f"  {label:<22}  {'?':>3}  {fts(py):>10} {fts(cpp):>10} {fts(mbq):>10}"
              f"  {sus(py,cpp):>7} {sus(py,mbq):>8} {sus(cpp,mbq):>9}")
        sys.stdout.flush()

    # Random hybrid circuits
    t2_configs = [
        # (label, nq, ng, t_prob, cx_prob, seed)
        ("3q / 20g",  3,  20, 0.35, 0.3, 9001),
        ("4q / 30g",  4,  30, 0.30, 0.3, 9002),
        ("4q / 50g",  4,  50, 0.35, 0.3, 9003),
        ("5q / 50g",  5,  50, 0.30, 0.3, 9004),
        ("5q / 60g",  5,  60, 0.30, 0.3, 9005),
    ]

    for label, nq, ng, tp, cxp, seed in t2_configs:
        t_count = generate_hybrid_circuit(BENCH_DIR, "p8_t2", nq, ng, tp, cxp, seed)
        py  = run_python_task2(BENCH_DIR, "p8_t2", virtual_qubits=1,
                               timeout_sec=PY_TIMEOUT_P8)
        cpp = run_cpp_task2(BENCH_DIR, "p8_t2", virtual_qubits=1, threads=1)
        mbq = run_cpp_task2(BENCH_DIR, "p8_t2", virtual_qubits=1, threads=1, mbqc=True)

        def fts(v): return fmt_time(v) if v else '   TIMEOUT'
        def sus(a, b):
            if a and b and b > 0: return f'{a/b:5.1f}×'
            return '     —'

        print(f"  {label:<22} {t_count:>3}  {fts(py):>10} {fts(cpp):>10} {fts(mbq):>10}"
              f"  {sus(py,cpp):>7} {sus(py,mbq):>8} {sus(cpp,mbq):>9}")
        sys.stdout.flush()

    print()
    print("  Columns: Py→C++ = Python/C++ speedup ratio; Py→MBQC = Python/MBQC;")
    print("           C++→MBQC = C++/MBQC (internal optimization gain).")
    print()

    # ═══════════════════════════════════════════════════════════════════
    print("=" * 78)
    print(" BENCHMARK COMPLETE")
    print("=" * 78)

    # Cleanup
    shutil.rmtree(BENCH_DIR, ignore_errors=True)


if __name__ == '__main__':
    main()
