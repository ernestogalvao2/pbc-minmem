#!/usr/bin/env python3
"""Scalability benchmarks for the C++ PBC port.

Generates Clifford+T circuits with increasing T-gate counts and measures
C++ execution time.  Tests three families:

  A) Single-qubit T-chain:  H T^k H |0>  (1 qubit, k T gates)
  B) Multi-qubit linear:    n qubits, linear CX chain, 1 T per qubit
  C) Dense multi-T:         n qubits, multiple T gates per qubit + CX mesh

For each circuit we run Task 1 (with a fixed small shot count for timing)
and Task 2 where applicable.

Usage:
    cd PBC_cpp
    python3 tests/scalability_bench.py
"""

import os
import sys
import subprocess
import json
import time
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CPP_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
CPP_BIN = os.path.join(CPP_DIR, 'build', 'pbc')
CIRCUIT_DIR = os.path.join(SCRIPT_DIR, 'scale_circuits')
os.makedirs(CIRCUIT_DIR, exist_ok=True)


def write_qasm(name, n_qubits, gates):
    """Write a QASM file. gates is a list of gate strings."""
    path = os.path.join(CIRCUIT_DIR, f'{name}.qasm')
    with open(path, 'w') as f:
        f.write('OPENQASM 2.0;\n')
        f.write('include "qelib1.inc";\n')
        f.write(f'qreg q[{n_qubits}];\n')
        f.write(f'creg c[{n_qubits}];\n')
        for g in gates:
            f.write(g + '\n')
        for i in range(n_qubits):
            f.write(f'measure q[{i}] -> c[{i}];\n')
    return path


def write_qasm_hybrid(name, n_qubits, gates):
    """Write a QASM file with single measurement (for Task 2)."""
    path = os.path.join(CIRCUIT_DIR, f'{name}.qasm')
    with open(path, 'w') as f:
        f.write('OPENQASM 2.0;\n')
        f.write('include "qelib1.inc";\n')
        f.write(f'qreg q[{n_qubits}];\n')
        f.write('creg c[1];\n')
        for g in gates:
            f.write(g + '\n')
        f.write('measure q[0] -> c[0];\n')
    return path


# ── Circuit family A: single-qubit T-chain ───────────────────────────

def gen_tchain(k):
    """H T^k H on 1 qubit."""
    gates = ['h q[0];']
    for _ in range(k):
        gates.append('t q[0];')
    gates.append('h q[0];')
    return gates


# ── Circuit family B: linear chain ───────────────────────────────────

def gen_linear(n):
    """n qubits, linear CX chain, 1 T per qubit, H bookends."""
    gates = ['h q[0];']
    for i in range(n - 1):
        gates.append(f'cx q[{i}],q[{i+1}];')
    for i in range(n):
        gates.append(f't q[{i}];')
    for i in range(n):
        gates.append(f'h q[{i}];')
    return gates


# ── Circuit family C: dense multi-T ─────────────────────────────────

def gen_dense(n, t_per_qubit):
    """n qubits, t_per_qubit T gates on each, CX mesh between neighbors."""
    gates = []
    for i in range(n):
        gates.append(f'h q[{i}];')
    for rnd in range(t_per_qubit):
        for i in range(n):
            gates.append(f't q[{i}];')
        # CX sweep
        for i in range(n - 1):
            gates.append(f'cx q[{i}],q[{i+1}];')
    for i in range(n):
        gates.append(f'h q[{i}];')
    return gates


# ── Runner ───────────────────────────────────────────────────────────

def run_cpp_task1(name, shots=256, timeout=300):
    """Run C++ Task 1 and return (time_s, n_outcomes, meta, histogram)."""
    try:
        result = subprocess.run(
            [CPP_BIN, '--task1', CIRCUIT_DIR + '/', name,
             '--shots', str(shots)],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, None, None, None

    if result.returncode != 0:
        return None, None, None, None

    t = None
    meta = {}
    hist = {}
    in_hist = False
    for line in result.stdout.splitlines():
        m = re.search(r'Time:\s*([\d.e+-]+)\s*s', line)
        if m:
            t = float(m.group(1))
        m = re.match(
            r'Qubits:\s*(\d+)\s+T-gates:\s*(\d+)\s+CNOTs:\s*(\d+)\s+H\+S:\s*(\d+)',
            line)
        if m:
            meta = {'q': int(m.group(1)), 't': int(m.group(2)),
                    'cx': int(m.group(3)), 'hs': int(m.group(4))}
        m2 = re.match(r'Measurements.*:\s*(\d+)', line)
        if m2:
            meta['mmts'] = int(m2.group(1))
        if 'Histogram:' in line:
            in_hist = True; continue
        if in_hist:
            m3 = re.match(r'\s*(\S+)\s*:\s*(\d+)', line)
            if m3:
                hist[m3.group(1)] = int(m3.group(2))

    return t, len(hist), meta, hist


def run_cpp_task2(name, vq, precision=0.05, timeout=300):
    """Run C++ Task 2 and return (time_s, prob, n_samples)."""
    try:
        result = subprocess.run(
            [CPP_BIN, '--task2', CIRCUIT_DIR + '/', name,
             '--vq', str(vq), '--precision', str(precision)],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, None, None

    if result.returncode != 0:
        return None, None, None

    t, prob, n_samples = None, None, None
    for line in result.stdout.splitlines():
        m = re.search(r'Time:\s*([\d.e+-]+)\s*s', line)
        if m:
            t = float(m.group(1))
        m2 = re.search(r'Estimated probability:\s*([\d.e+-]+)', line)
        if m2:
            prob = float(m2.group(1))
        m3 = re.search(r'Samples:\s*(\d+)', line)
        if m3:
            n_samples = int(m3.group(1))

    return t, prob, n_samples


def main():
    # Build
    print("Building C++ (make clean && make pbc)...")
    subprocess.run(['make', 'clean'], capture_output=True, cwd=CPP_DIR)
    r = subprocess.run(['make', 'pbc'], capture_output=True, text=True,
                       cwd=CPP_DIR)
    if r.returncode != 0:
        print(f"Build failed:\n{r.stderr}")
        return 1

    all_results = []
    shots_task1 = 256  # enough for timing, not too slow

    # ── Family A: single-qubit T-chain ──
    print(f"\n{'='*60}")
    print("FAMILY A: Single-qubit T-chain (H T^k H), 256 shots")
    print(f"{'='*60}")

    for k in [1, 2, 5, 8, 10, 12, 14, 16, 18, 20, 22]:
        name = f'tchain_{k}'
        gates = gen_tchain(k)
        write_qasm(name, 1, gates)

        t, n_out, meta, hist = run_cpp_task1(name, shots_task1)
        if t is None:
            print(f"  T={k:4d}:  FAILED")
            all_results.append({
                'family': 'A', 'label': name, 'k': k,
                'nq': 1, 'nt': k, 'status': 'FAIL'})
            break

        print(f"  T={k:4d}:  mmts={meta.get('mmts','?'):4d}  "
              f"outcomes={n_out:3d}  time={t:.4f}s")
        all_results.append({
            'family': 'A', 'label': name, 'k': k,
            'nq': 1, 'nt': k, 'mmts': meta.get('mmts'),
            'outcomes': n_out, 'time': t, 'status': 'PASS',
            'shots': shots_task1})

    # ── Family B: linear chain ──
    print(f"\n{'='*60}")
    print("FAMILY B: Linear chain (n qubits, n T gates), 256 shots")
    print(f"{'='*60}")

    for n in [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20]:
        name = f'linear_{n}q'
        gates = gen_linear(n)
        write_qasm(name, n, gates)

        t, n_out, meta, hist = run_cpp_task1(name, shots_task1)
        if t is None:
            print(f"  n={n:3d}:  FAILED")
            all_results.append({
                'family': 'B', 'label': name,
                'nq': n, 'nt': n, 'status': 'FAIL'})
            break

        print(f"  n={n:3d}:  T={meta.get('t','?'):3d}  mmts={meta.get('mmts','?'):4d}  "
              f"outcomes={n_out:5d}  time={t:.4f}s")
        all_results.append({
            'family': 'B', 'label': name,
            'nq': n, 'nt': n, 'mmts': meta.get('mmts'),
            'outcomes': n_out, 'time': t, 'status': 'PASS',
            'shots': shots_task1})

    # ── Family C: dense multi-T ──
    print(f"\n{'='*60}")
    print("FAMILY C: Dense multi-T (n qubits, t_per_qubit rounds), 256 shots")
    print(f"{'='*60}")

    configs_c = [
        (2, 2), (2, 5), (2, 8), (2, 10),
        (3, 2), (3, 4), (3, 6),
        (4, 2), (4, 3), (4, 5),
        (5, 2), (5, 3), (5, 4),
        (6, 2), (6, 3),
        (8, 2),
        (10, 2),
    ]

    for n, tpq in configs_c:
        total_t = n * tpq
        name = f'dense_{n}q_{tpq}t'
        gates = gen_dense(n, tpq)
        write_qasm(name, n, gates)

        t, n_out, meta, hist = run_cpp_task1(name, shots_task1)
        if t is None:
            print(f"  {n}q x {tpq}T (total={total_t:3d}):  FAILED")
            all_results.append({
                'family': 'C', 'label': name,
                'nq': n, 'nt': total_t, 'tpq': tpq,
                'status': 'FAIL'})
            continue

        print(f"  {n}q x {tpq}T (total={total_t:3d}):  mmts={meta.get('mmts','?'):4d}  "
              f"outcomes={n_out:5d}  time={t:.4f}s")
        all_results.append({
            'family': 'C', 'label': name,
            'nq': n, 'nt': total_t, 'tpq': tpq,
            'mmts': meta.get('mmts'),
            'outcomes': n_out, 'time': t, 'status': 'PASS',
            'shots': shots_task1})

    # ── Family D: Task 2 scaling (hybrid) ──
    print(f"\n{'='*60}")
    print("FAMILY D: Task 2 hybrid scaling (dense circuits, single meas)")
    print(f"{'='*60}")

    configs_d = [
        (2, 3, [1, 2]),
        (3, 3, [1, 2]),
        (3, 5, [1, 4]),
        (4, 3, [1, 5]),
        (5, 3, [1, 7]),
    ]

    for n, tpq, vq_list in configs_d:
        total_t = n * tpq
        name = f'hyb_dense_{n}q_{tpq}t'
        gates = gen_dense(n, tpq)
        # Remove the final H on q[0] so it stays in computational basis for measurement
        write_qasm_hybrid(name, n, gates)

        for vq in vq_list:
            if vq >= total_t:
                continue  # vq must be < t_count

            t, prob, n_samples = run_cpp_task2(name, vq, precision=0.05)
            if t is None:
                print(f"  {n}q x {tpq}T (total={total_t:3d}), vq={vq:2d}:  FAILED")
                all_results.append({
                    'family': 'D', 'label': f'{name}_vq{vq}',
                    'nq': n, 'nt': total_t, 'tpq': tpq, 'vq': vq,
                    'status': 'FAIL'})
                continue

            print(f"  {n}q x {tpq}T (total={total_t:3d}), vq={vq:2d}:  "
                  f"N={n_samples:6d}  p={prob:.4f}  time={t:.4f}s")
            all_results.append({
                'family': 'D', 'label': f'{name}_vq{vq}',
                'nq': n, 'nt': total_t, 'tpq': tpq, 'vq': vq,
                'n_samples': n_samples, 'prob': prob,
                'time': t, 'status': 'PASS'})

    # ── High-shot stress test on selected circuits ──
    print(f"\n{'='*60}")
    print("STRESS: High-shot runs on selected circuits")
    print(f"{'='*60}")

    stress_configs = [
        ('tchain_10',   10000),
        ('tchain_50',   10000),
        ('linear_10q',   4096),
        ('dense_5q_5t',  4096),
        ('dense_8q_3t',  2048),
    ]

    for name, shots in stress_configs:
        qasm_path = os.path.join(CIRCUIT_DIR, f'{name}.qasm')
        if not os.path.exists(qasm_path):
            continue
        t, n_out, meta, hist = run_cpp_task1(name, shots)
        if t is None:
            print(f"  {name} ({shots} shots):  FAILED")
            all_results.append({
                'family': 'S', 'label': name, 'shots': shots,
                'status': 'FAIL'})
            continue
        print(f"  {name} ({shots} shots):  "
              f"outcomes={n_out:5d}  time={t:.4f}s  "
              f"({shots/t:.0f} shots/s)")
        all_results.append({
            'family': 'S', 'label': name, 'shots': shots,
            'outcomes': n_out, 'time': t, 'status': 'PASS',
            'nt': meta.get('t'), 'nq': meta.get('q'),
            'rate': shots / t if t > 0 else 0})

    # ── Summary ──
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    n_pass = sum(1 for r in all_results if r['status'] == 'PASS')
    n_fail = sum(1 for r in all_results if r['status'] == 'FAIL')
    print(f"  {n_pass} passed, {n_fail} failed")

    if n_fail > 0:
        print("  Failed:")
        for r in all_results:
            if r['status'] == 'FAIL':
                print(f"    {r['label']}")

    # Find limits
    max_t_pass = max((r['nt'] for r in all_results
                      if r['status'] == 'PASS' and 'nt' in r), default=0)
    max_q_pass = max((r.get('nq', 0) for r in all_results
                      if r['status'] == 'PASS'), default=0)
    print(f"  Max T-gates (passing): {max_t_pass}")
    print(f"  Max qubits (passing):  {max_q_pass}")

    # Save
    json_path = os.path.join(CPP_DIR, 'tests', 'scalability_results.json')
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved to {json_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
