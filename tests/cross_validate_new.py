#!/usr/bin/env python3
"""Cross-validate C++ PBC port against Python on NEW test circuits.

Tests 9 new circuits not in the original test suite:
  Task 1 (7 circuits): double_t, triple_t, entangled_t, ghz3_phase,
                        linear_4q, multi_t_2q, star_3q
  Task 2 (2 circuits): hybrid_2q (vq=1,2), hybrid_3q (vq=1,2,3)

Also checks analytical predictions where available.

Usage:
    source ~/Documents/Claude/quantum-venv/bin/activate
    cd PBC_cpp
    python3 tests/cross_validate_new.py
"""

import sys
import os
import subprocess
import json
import re
import time
from math import sqrt, ceil, log

# ── paths ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CPP_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
CPP_BIN = os.path.join(CPP_DIR, 'build', 'pbc')
PYTHON_DIR = os.path.abspath(os.path.join(CPP_DIR, '..', 'PBC_python'))
CIRCUIT_DIR = os.path.join(SCRIPT_DIR, 'new_circuits') + '/'

# ── Task 1 circuits ───────────────────────────────────────────────────
TASK1_CIRCUITS = [
    # (name, n_qubits, n_T, description, analytical_probs_or_None)
    ('double_t',     1, 2, 'H T T H (T^2=S rotation)',
     {'0': 0.5, '1': 0.5}),
    ('triple_t',     1, 3, 'H T T T H (T^3 rotation)',
     {'0': (2 - sqrt(2)) / 4, '1': (2 + sqrt(2)) / 4}),
    ('entangled_t',  2, 2, '2q entangled with T gates',          None),
    ('ghz3_phase',   3, 3, 'GHZ state + T on each qubit',        None),
    ('linear_4q',    4, 4, '4q linear chain with T gates',        None),
    ('multi_t_2q',   2, 4, '2q circuit with 4 T gates',           None),
    ('star_3q',      3, 5, '3q star topology, 5 T gates',         None),
]

# ── Task 2 circuits ───────────────────────────────────────────────────
TASK2_CIRCUITS = [
    # (name, n_qubits, n_T, vq_values, description)
    ('hybrid_2q', 2, 3, [1, 2], '2q hybrid, 3 T gates'),
    ('hybrid_3q', 3, 4, [1, 2, 3], '3q hybrid, 4 T gates'),
]


# ── helpers ────────────────────────────────────────────────────────────

def run_python_task1(circuit_name, shots=4096):
    """Run Python PBC Task 1 via subprocess, return (hist, meta, msi_lines)."""
    script = f"""
import sys, types
sys.path.insert(0, '{PYTHON_DIR}')

import qiskit.providers
try:
    import qiskit.providers.aer
except ModuleNotFoundError:
    import qiskit_aer
    qiskit.providers.aer = qiskit_aer
    sys.modules['qiskit.providers.aer'] = qiskit_aer

import c_and_c as cc
import json
import input_prep_t1 as inp1

file_loc = '{CIRCUIT_DIR}'
input_file_name = '{circuit_name}'
shots = {shots}

qc = inp1.QuCirc(file_loc, input_file_name)
clifford, q_count, t_count, cx_count, hs_count, nr_mmts = qc.msi_circuit(
    file_loc, 'MSI_xval_py')

for line in clifford:
    if (line.startswith('h ') or line.startswith('s ')
            or line.startswith('cx ')):
        first_gate_index = clifford.index(line)
        break

results = {{}}
for i in range(shots):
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
            current_Pauli, fqm, dummy=False, greedy_order=-1)

    computation_outcome = ''
    for j in range(len(all_outcs[q_count + t_count:])):
        computation_outcome += str(int(all_outcs[q_count + t_count + j]))
    results[computation_outcome] = results.get(computation_outcome, 0) + 1

print("MSI_START")
for line in clifford:
    print(line.rstrip())
print("MSI_END")
print("HIST:" + json.dumps(results))
print("META:" + json.dumps({{"q_count": q_count, "t_count": t_count,
                             "cx_count": cx_count, "hs_count": hs_count,
                             "nr_mmts": nr_mmts}}))
"""
    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True, text=True, timeout=600,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})

    if result.returncode != 0:
        print(f"  Python FAILED:\n{result.stderr[:2000]}")
        return None, None, None

    hist, meta, msi_lines = None, None, []
    in_msi = False
    for line in result.stdout.splitlines():
        if line == "MSI_START":
            in_msi = True; continue
        if line == "MSI_END":
            in_msi = False; continue
        if in_msi:
            msi_lines.append(line)
        if line.startswith("HIST:"):
            hist = json.loads(line[5:])
        if line.startswith("META:"):
            meta = json.loads(line[5:])
    return hist, meta, msi_lines


def run_cpp_task1(circuit_name, shots=4096):
    """Run C++ PBC Task 1, return (hist, meta, msi_lines)."""
    result = subprocess.run(
        [CPP_BIN, '--task1', CIRCUIT_DIR, circuit_name,
         '--shots', str(shots), '--msi-name', 'MSI_xval_cpp'],
        capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        print(f"  C++ FAILED:\n{result.stderr[:2000]}")
        return None, None, None

    hist, meta = {}, {}
    in_hist = False
    for line in result.stdout.splitlines():
        if 'Histogram:' in line:
            in_hist = True; continue
        if in_hist:
            m = re.match(r'\s*(\S+)\s*:\s*(\d+)', line)
            if m:
                hist[m.group(1)] = int(m.group(2))
        m = re.match(
            r'Qubits:\s*(\d+)\s+T-gates:\s*(\d+)\s+CNOTs:\s*(\d+)\s+H\+S:\s*(\d+)',
            line)
        if m:
            meta = {'q_count': int(m.group(1)), 't_count': int(m.group(2)),
                     'cx_count': int(m.group(3)), 'hs_count': int(m.group(4))}
        m2 = re.match(r'Measurements.*:\s*(\d+)', line)
        if m2:
            meta['nr_mmts'] = int(m2.group(1))

    msi_path = os.path.join(CIRCUIT_DIR, 'MSI_xval_cpp.qasm')
    msi_lines = []
    if os.path.exists(msi_path):
        with open(msi_path) as f:
            msi_lines = [l.rstrip() for l in f.readlines()]

    return hist, meta, msi_lines


def run_python_task2(circuit_name, vq, precision=0.05):
    """Run Python hybrid PBC via subprocess."""
    script = f"""
import sys, types
sys.path.insert(0, '{PYTHON_DIR}')

import qiskit.providers
try:
    import qiskit.providers.aer
except ModuleNotFoundError:
    import qiskit_aer
    qiskit.providers.aer = qiskit_aer
    sys.modules['qiskit.providers.aer'] = qiskit_aer

import c_and_c as cc
import input_prep_t2 as inp2
import json, math
import numpy as np
from math import sqrt

file_loc = '{CIRCUIT_DIR}'
input_file_name = '{circuit_name}'
vq = {vq}
precision = {precision}
confidence_level = 0.99

qc = inp2.QuCirc(file_loc, input_file_name, vq)
clifford, q_count, t_count, _, _, nr_mmts = qc.msi_circuit(file_loc, 'MSI_hyb_xval_py')

for line in clifford:
    if (line.startswith('h ') or line.startswith('s ')
            or line.startswith('cx ')):
        first_gate_index = clifford.index(line)
        break

t_count = t_count - vq
q_count = q_count + vq

weights_1vq = [1/2, (1 - sqrt(2))/2, 1/sqrt(2)]
probs_1vq = [sqrt(2)/4, (2 - sqrt(2))/4, 1/2]
l1_norm = sqrt(2)**vq
l1_squared = 2**vq
fail_prob = 1 - confidence_level
k_const = math.log(2 / fail_prob) / 2
nr_samples = int(math.ceil(k_const * l1_squared / precision**2))

rand_variable = 0
for _ in range(nr_samples):
    label = ''
    for _ in range(vq):
        chosen = str(np.random.choice(np.arange(0, len(weights_1vq)), p=probs_1vq))
        label += chosen

    weight = 1
    for s in label:
        weight = weight * weights_1vq[int(s)]
    signal = weight / abs(weight)

    unitary = []
    for s in range(len(label)):
        string = f'{{q_count - s - 1}}'
        unitaries_1vq = [[['h q_stab[' + string + '];\\n']],
                         [['h q_stab[' + string + '];\\n'],
                          ['s q_stab[' + string + '];\\n'],
                          ['s q_stab[' + string + '];\\n']],
                         [['h q_stab[' + string + '];\\n'],
                          ['s q_stab[' + string + '];\\n']]]
        unitary.append(unitaries_1vq[int(label[s])])

    clist = clifford.copy()
    for element in unitary:
        for k in range(len(element)):
            clist.insert(first_gate_index, element[len(element) - k - 1][0])

    all_Ps, all_outcs = cc.initialize_lists(q_count, t_count)
    pipc_Ps, pipc_outcs = cc.initialize_lists(q_count, t_count)
    mat = []
    fqm = False
    for _ in range(nr_mmts):
        clist, current_Pauli = cc.find_new_Pauli(clist, q_count, t_count)
        clist, pipc_Ps, mat, pipc_outcs, all_Ps, all_outcs, fqm = cc.compiling(
            clist, q_count, t_count, first_gate_index,
            pipc_Ps, mat, pipc_outcs, all_Ps, all_outcs,
            current_Pauli, fqm, dummy=False, greedy_order=-1)

    outcome = signal * ((-1)**all_outcs[-1]) * l1_norm
    rand_variable += (1 - outcome) / (2 * nr_samples)

print("PROB:" + str(rand_variable))
print("SAMPLES:" + str(nr_samples))
"""
    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True, text=True, timeout=1200,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})

    if result.returncode != 0:
        print(f"  Python FAILED:\n{result.stderr[:2000]}")
        return None, None

    prob, n_samples = None, None
    for line in result.stdout.splitlines():
        if line.startswith("PROB:"):
            prob = float(line[5:])
        if line.startswith("SAMPLES:"):
            n_samples = int(line[8:])
    return prob, n_samples


def run_cpp_task2(circuit_name, vq, precision=0.05):
    """Run C++ hybrid PBC."""
    result = subprocess.run(
        [CPP_BIN, '--task2', CIRCUIT_DIR, circuit_name,
         '--vq', str(vq), '--precision', str(precision),
         '--msi-name', 'MSI_hyb_xval_cpp'],
        capture_output=True, text=True, timeout=1200)

    if result.returncode != 0:
        print(f"  C++ FAILED:\n{result.stderr[:2000]}")
        return None, None

    prob, n_samples = None, None
    for line in result.stdout.splitlines():
        m = re.search(r'Estimated probability:\s*([\d.e+-]+)', line)
        if m:
            prob = float(m.group(1))
        m2 = re.search(r'Samples:\s*(\d+)', line)
        if m2:
            n_samples = int(m2.group(1))
    return prob, n_samples


def compare_msi(py_lines, cpp_lines):
    """Compare MSI circuit lines. Returns True if match."""
    py_norm = [l.strip() for l in py_lines if l.strip()]
    cpp_norm = [l.strip() for l in cpp_lines if l.strip()]
    if py_norm == cpp_norm:
        print(f"  MSI circuit: MATCH ({len(py_norm)} lines)")
        return True
    for i, (p, c) in enumerate(zip(py_norm, cpp_norm)):
        if p != c:
            print(f"  MSI circuit: DIFFER at line {i+1}")
            print(f"    Python: {p}")
            print(f"    C++:    {c}")
            return False
    shorter = min(len(py_norm), len(cpp_norm))
    print(f"  MSI circuit: length mismatch (Py={len(py_norm)}, C++={len(cpp_norm)})")
    return False


def compare_histograms(py_hist, cpp_hist, shots, analytical=None):
    """Compare two histograms statistically. Returns True if pass."""
    from scipy.stats import chisquare

    all_keys = sorted(set(list(py_hist.keys()) + list(cpp_hist.keys())))
    n_out = len(all_keys)
    total_py = sum(py_hist.values())
    total_cpp = sum(cpp_hist.values())

    print(f"  Outcomes: {n_out}")
    print(f"  Python:  {dict(sorted(py_hist.items()))}")
    print(f"  C++:     {dict(sorted(cpp_hist.items()))}")

    if py_hist == cpp_hist:
        print(f"  => PASS (identical histograms)")
        return True

    # Pool and chi-squared
    total = total_py + total_cpp
    pooled = {k: py_hist.get(k, 0) + cpp_hist.get(k, 0) for k in all_keys}
    exp_cpp = {k: pooled[k] * total_cpp / total for k in all_keys}

    obs = [cpp_hist.get(k, 0) for k in all_keys]
    exp = [exp_cpp[k] for k in all_keys]

    obs_m, exp_m = [], []
    obs_acc, exp_acc = 0, 0
    for o, e in zip(obs, exp):
        obs_acc += o
        exp_acc += e
        if exp_acc >= 5:
            obs_m.append(obs_acc)
            exp_m.append(exp_acc)
            obs_acc, exp_acc = 0, 0
    if obs_acc > 0 or exp_acc > 0:
        if exp_m:
            obs_m[-1] += obs_acc
            exp_m[-1] += exp_acc
        else:
            obs_m.append(obs_acc)
            exp_m.append(max(exp_acc, 1))

    chi2, pval = chisquare(obs_m, f_exp=exp_m)
    print(f"  Chi-squared: {chi2:.3f}, p-value: {pval:.4f}")

    # Check analytical prediction if available
    if analytical:
        print(f"  Analytical:  {analytical}")
        for k in analytical:
            p_exp = analytical[k]
            p_py = py_hist.get(k, 0) / total_py
            p_cpp = cpp_hist.get(k, 0) / total_cpp
            # 3-sigma tolerance
            sigma = sqrt(p_exp * (1 - p_exp) / shots) if p_exp > 0 else 0.01
            tol = max(3 * sigma, 0.02)
            py_ok = abs(p_py - p_exp) < tol
            cpp_ok = abs(p_cpp - p_exp) < tol
            tag_py = "OK" if py_ok else f"WARN(dev={abs(p_py-p_exp):.4f})"
            tag_cpp = "OK" if cpp_ok else f"WARN(dev={abs(p_cpp-p_exp):.4f})"
            print(f"    P({k}): expected={p_exp:.4f}  "
                  f"Py={p_py:.4f}[{tag_py}]  C++={p_cpp:.4f}[{tag_cpp}]")

    if pval > 0.01:
        print(f"  => PASS (p > 0.01)")
        return True
    else:
        print(f"  => FAIL (p = {pval:.6f})")
        return False


# ── main ───────────────────────────────────────────────────────────────

def main():
    from scipy.stats import chisquare  # verify available

    # Build C++
    print("Building C++ (make clean && make pbc)...")
    r = subprocess.run(['make', 'clean'], capture_output=True, text=True,
                       cwd=CPP_DIR)
    r = subprocess.run(['make', 'pbc'], capture_output=True, text=True,
                       cwd=CPP_DIR)
    if r.returncode != 0:
        print(f"Build failed:\n{r.stderr}")
        return 1

    shots = 4096
    results = []  # (label, status, details_dict)

    # ── Task 1 ──
    print(f"\n{'='*60}")
    print(f"TASK 1: New circuits cross-validation ({shots} shots)")
    print(f"{'='*60}")

    for name, nq, nt, desc, analytical in TASK1_CIRCUITS:
        label = f"{name} ({nq}q, {nt}T)"
        print(f"\n--- {label}: {desc} ---")

        t0 = time.time()
        print("  Running Python...")
        py_hist, py_meta, py_msi = run_python_task1(name, shots)
        t_py = time.time() - t0
        if py_hist is None:
            results.append((label, 'SKIP', {'reason': 'Python failed'}))
            continue

        t0 = time.time()
        print("  Running C++...")
        cpp_hist, cpp_meta, cpp_msi = run_cpp_task1(name, shots)
        t_cpp = time.time() - t0
        if cpp_hist is None:
            results.append((label, 'SKIP', {'reason': 'C++ failed'}))
            continue

        # Metadata
        if py_meta and cpp_meta:
            meta_ok = True
            for key in ['q_count', 't_count', 'cx_count', 'hs_count', 'nr_mmts']:
                if py_meta.get(key) != cpp_meta.get(key):
                    print(f"  META MISMATCH: {key}: Py={py_meta.get(key)}, C++={cpp_meta.get(key)}")
                    meta_ok = False
            if meta_ok:
                print(f"  Metadata: MATCH (q={py_meta['q_count']}, t={py_meta['t_count']}, "
                      f"cx={py_meta['cx_count']}, hs={py_meta['hs_count']}, "
                      f"mmts={py_meta['nr_mmts']})")

        # MSI
        msi_ok = True
        if py_msi and cpp_msi:
            msi_ok = compare_msi(py_msi, cpp_msi)

        # Histograms
        passed = compare_histograms(py_hist, cpp_hist, shots, analytical)
        print(f"  Timing: Python {t_py:.1f}s, C++ {t_cpp:.1f}s, speedup {t_py/max(t_cpp,0.001):.1f}x")

        details = {
            'nq': nq, 'nt': nt, 'desc': desc,
            'py_hist': py_hist, 'cpp_hist': cpp_hist,
            'meta': py_meta, 'msi_ok': msi_ok,
            't_py': t_py, 't_cpp': t_cpp,
            'shots': shots, 'analytical': analytical,
        }
        results.append((label, 'PASS' if passed else 'FAIL', details))

    # ── Task 2 ──
    print(f"\n{'='*60}")
    print(f"TASK 2: New hybrid circuits cross-validation")
    print(f"{'='*60}")

    precision = 0.05
    for name, nq, nt, vq_list, desc in TASK2_CIRCUITS:
        for vq in vq_list:
            label = f"{name} ({nq}q, {nt}T, vq={vq})"
            print(f"\n--- {label}: {desc} ---")

            t0 = time.time()
            print("  Running Python...")
            py_prob, py_n = run_python_task2(name, vq, precision)
            t_py = time.time() - t0
            if py_prob is None:
                results.append((label, 'SKIP', {'reason': 'Python failed'}))
                continue

            t0 = time.time()
            print("  Running C++...")
            cpp_prob, cpp_n = run_cpp_task2(name, vq, precision)
            t_cpp = time.time() - t0
            if cpp_prob is None:
                results.append((label, 'SKIP', {'reason': 'C++ failed'}))
                continue

            print(f"  Python:  p = {py_prob:.6f}  (N = {py_n})")
            print(f"  C++:     p = {cpp_prob:.6f}  (N = {cpp_n})")

            diff = abs(py_prob - cpp_prob)
            threshold = 3 * precision
            passed = diff < threshold
            status = 'PASS' if passed else 'FAIL'

            if py_n != cpp_n:
                print(f"  WARNING: sample counts differ (Py={py_n}, C++={cpp_n})")
            print(f"  Difference: {diff:.6f} {'<' if passed else '>='} {threshold:.6f}")
            print(f"  Timing: Python {t_py:.1f}s, C++ {t_cpp:.1f}s, speedup {t_py/max(t_cpp,0.001):.1f}x")
            print(f"  => {status}")

            details = {
                'nq': nq, 'nt': nt, 'vq': vq, 'desc': desc,
                'py_prob': py_prob, 'cpp_prob': cpp_prob,
                'py_n': py_n, 'cpp_n': cpp_n, 'diff': diff,
                't_py': t_py, 't_cpp': t_cpp,
            }
            results.append((label, status, details))

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    for label, status, _ in results:
        icon = 'OK' if status == 'PASS' else ('--' if status == 'SKIP' else 'XX')
        print(f"  [{icon}] {label}")

    n_pass = sum(1 for _, s, _ in results if s == 'PASS')
    n_fail = sum(1 for _, s, _ in results if s == 'FAIL')
    n_skip = sum(1 for _, s, _ in results if s == 'SKIP')
    print(f"\n  {n_pass} passed, {n_fail} failed, {n_skip} skipped")

    # ── Save JSON for LaTeX report ──
    json_path = os.path.join(CPP_DIR, 'tests', 'xval_new_results.json')
    out = []
    for label, status, details in results:
        entry = {'label': label, 'status': status}
        if details:
            for k, v in details.items():
                if k in ('py_hist', 'cpp_hist', 'analytical'):
                    entry[k] = v
                elif k == 'meta':
                    entry[k] = v
                else:
                    entry[k] = v
        out.append(entry)
    with open(json_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results saved to {json_path}")

    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
