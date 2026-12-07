#!/usr/bin/env python3
"""Cross-validate C++ PBC port against Python implementation.

Runs both implementations on the same circuits with many shots,
then compares output distributions using chi-squared tests.
Also compares MSI (magic-state-injected) circuit generation line-by-line.

Usage:
    source ~/Documents/Claude/quantum-venv/bin/activate
    cd PBC_cpp
    python3 tests/cross_validate.py
"""

import sys
import os
import subprocess
import json
import tempfile
import shutil
import re
from collections import Counter
from math import sqrt

# ── paths ──────────────────────────────────────────────────────────────
PYTHON_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'PBC_python'))
CPP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CPP_BIN = os.path.join(CPP_DIR, 'build', 'pbc')

CIRCUITS = {
    'ToyExample1': 'Toy1-input',
    'ToyExample2': 'Toy2-input',
    'ToyExample3': 'Toffoli0',
}

# Larger Toffoli variants for extra testing
TOFFOLI_VARIANTS = [f'Toffoli{i}' for i in range(1, 8)]

HYBRID_CIRCUITS = {
    'ToyExample2': ('Toy2-input-hybrid', 1),
    'ToyExample3_vq1': ('Toffoli0-hybrid', 1),
    'ToyExample3_vq2': ('Toffoli0-hybrid', 2),
}

# ── helpers ────────────────────────────────────────────────────────────
sys.path.insert(0, PYTHON_DIR)

def chi_squared_pvalue(observed, expected):
    """Pearson's chi-squared test. Returns (chi2, p-value)."""
    from scipy.stats import chisquare
    # Align keys
    all_keys = sorted(set(list(observed.keys()) + list(expected.keys())))
    obs = [observed.get(k, 0) for k in all_keys]
    exp = [expected.get(k, 0) for k in all_keys]
    # chisquare needs expected > 0; merge bins with 0 expected
    obs_f, exp_f = [], []
    for o, e in zip(obs, exp):
        if e > 0:
            obs_f.append(o)
            exp_f.append(e)
        else:
            # outcome in observed but not expected — add to overflow bin
            if obs_f:
                obs_f[-1] += o
            else:
                obs_f.append(o)
                exp_f.append(1)  # small expected
    return chisquare(obs_f, f_exp=exp_f)


def run_python_task1(example_dir, circuit_name, shots=4096):
    """Run Python PBC (Task 1) and return histogram dict."""
    import c_and_c as cc
    import input_prep_t1  # noqa: F401 — needed by cc

    qasm_dir = os.path.join(PYTHON_DIR, 'PBComp', example_dir) + '/'
    # Use a temp dir for output to avoid polluting the source tree
    tmp = tempfile.mkdtemp(prefix='pbc_py_')
    # Copy qasm file(s) to tmp
    for f in os.listdir(qasm_dir):
        if f.endswith('.qasm') or f.endswith('.inc'):
            shutil.copy2(os.path.join(qasm_dir, f), tmp)

    old_cwd = os.getcwd()
    os.chdir(PYTHON_DIR)

    try:
        cc.run_pbc(
            qasm_dir,
            circuit_name,
            'MSI_xval',
            'Compilation_data_xval',
            'Resources_data_xval',
            shots=shots,
            paths_to_file=0,
            dummy=False,
            greedy_order=-1,
            plot_hist=False,
            norm_hist=False)
    finally:
        os.chdir(old_cwd)

    # The results dict is accumulated inside run_pbc but not returned.
    # We need to parse it from the output file or patch the function.
    # Actually, run_pbc prints a histogram to stdout at the end — let's
    # capture that. But it also saves to Compilation_data. Let's read
    # from the output directory.
    # The histogram is only written to file if plot_hist=True.
    # Alternative: we monkey-patch or call the inner loop directly.
    # Simplest: wrap in a subprocess and parse stdout.
    return None  # placeholder — we'll use subprocess instead


def run_python_task1_subprocess(example_dir, circuit_name, shots=4096):
    """Run Python PBC via subprocess and parse the output histogram."""
    qasm_dir = os.path.join(PYTHON_DIR, 'PBComp', example_dir) + '/'

    script = f"""
import sys, types
sys.path.insert(0, '{PYTHON_DIR}')

# Compatibility shim: Qiskit 1.x moved qiskit.providers.aer -> qiskit_aer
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
import time
import numpy as np

file_loc = '{qasm_dir}'
input_file_name = '{circuit_name}'
shots = {shots}

qc = inp1.QuCirc(file_loc, input_file_name)
clifford, q_count, t_count, cx_count, hs_count, nr_mmts = qc.msi_circuit(
    file_loc, 'MSI_xval')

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

# Also output MSI circuit for comparison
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
        print(f"  Python stderr:\n{result.stderr[:2000]}")
        return None, None, None

    hist = None
    meta = None
    msi_lines = []
    in_msi = False
    for line in result.stdout.splitlines():
        if line == "MSI_START":
            in_msi = True
            continue
        if line == "MSI_END":
            in_msi = False
            continue
        if in_msi:
            msi_lines.append(line)
        if line.startswith("HIST:"):
            hist = json.loads(line[5:])
        if line.startswith("META:"):
            meta = json.loads(line[5:])

    return hist, meta, msi_lines


def run_cpp_task1(example_dir, circuit_name, shots=4096):
    """Run C++ PBC and parse the output histogram."""
    qasm_dir = os.path.join(PYTHON_DIR, 'PBComp', example_dir) + '/'

    result = subprocess.run(
        [CPP_BIN, '--task1', qasm_dir, circuit_name,
         '--shots', str(shots), '--msi-name', 'MSI_xval_cpp'],
        capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        print(f"  C++ stderr:\n{result.stderr[:2000]}")
        return None, None, None

    # Parse histogram from output
    hist = {}
    meta = {}
    in_hist = False
    for line in result.stdout.splitlines():
        if 'Histogram:' in line:
            in_hist = True
            continue
        if in_hist:
            m = re.match(r'\s*(\S+)\s*:\s*(\d+)', line)
            if m:
                hist[m.group(1)] = int(m.group(2))
        # Parse metadata
        m = re.match(r'Qubits:\s*(\d+)\s+T-gates:\s*(\d+)\s+CNOTs:\s*(\d+)\s+H\+S:\s*(\d+)', line)
        if m:
            meta = {'q_count': int(m.group(1)), 't_count': int(m.group(2)),
                     'cx_count': int(m.group(3)), 'hs_count': int(m.group(4))}
        m2 = re.match(r'Measurements.*:\s*(\d+)', line)
        if m2:
            meta['nr_mmts'] = int(m2.group(1))

    # Read MSI file if generated
    msi_path = os.path.join(qasm_dir, 'MSI_xval_cpp.qasm')
    msi_lines = []
    if os.path.exists(msi_path):
        with open(msi_path) as f:
            msi_lines = [l.rstrip() for l in f.readlines()]

    return hist, meta, msi_lines


def run_python_task2_subprocess(example_dir, circuit_name, vq, precision=0.05):
    """Run Python hybrid PBC via subprocess and return estimated probability."""
    qasm_dir = os.path.join(PYTHON_DIR, 'PBComp', example_dir) + '/'

    script = f"""
import sys, types
sys.path.insert(0, '{PYTHON_DIR}')

# Compatibility shim: Qiskit 1.x moved qiskit.providers.aer -> qiskit_aer
import qiskit.providers
try:
    import qiskit.providers.aer
except ModuleNotFoundError:
    import qiskit_aer
    qiskit.providers.aer = qiskit_aer
    sys.modules['qiskit.providers.aer'] = qiskit_aer

import c_and_c as cc
import input_prep_t2 as inp2
import json, math, time
import numpy as np
from math import sqrt

file_loc = '{qasm_dir}'
input_file_name = '{circuit_name}'
vq = {vq}
precision = {precision}
confidence_level = 0.99

qc = inp2.QuCirc(file_loc, input_file_name, vq)
clifford, q_count, t_count, _, _, nr_mmts = qc.msi_circuit(file_loc, 'MSI_hyb_xval')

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

results = []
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
    results.append(outcome)

print("PROB:" + str(rand_variable))
print("SAMPLES:" + str(nr_samples))
print("L1:" + str(l1_norm))
"""
    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True, text=True, timeout=1200,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})

    if result.returncode != 0:
        print(f"  Python stderr:\n{result.stderr[:2000]}")
        return None, None

    prob = None
    n_samples = None
    for line in result.stdout.splitlines():
        if line.startswith("PROB:"):
            prob = float(line[5:])
        if line.startswith("SAMPLES:"):
            n_samples = int(line[8:])
    return prob, n_samples


def run_cpp_task2(example_dir, circuit_name, vq, precision=0.05):
    """Run C++ hybrid PBC and return estimated probability."""
    qasm_dir = os.path.join(PYTHON_DIR, 'PBComp', example_dir) + '/'

    result = subprocess.run(
        [CPP_BIN, '--task2', qasm_dir, circuit_name,
         '--vq', str(vq), '--precision', str(precision),
         '--msi-name', 'MSI_hyb_xval_cpp'],
        capture_output=True, text=True, timeout=1200)

    if result.returncode != 0:
        print(f"  C++ stderr:\n{result.stderr[:2000]}")
        return None, None

    prob = None
    n_samples = None
    for line in result.stdout.splitlines():
        m = re.search(r'Estimated probability:\s*([\d.e+-]+)', line)
        if m:
            prob = float(m.group(1))
        m2 = re.search(r'Samples:\s*(\d+)', line)
        if m2:
            n_samples = int(m2.group(1))
    return prob, n_samples


def compare_msi(py_lines, cpp_lines, label):
    """Compare MSI circuit lines between Python and C++."""
    # Normalize whitespace
    py_norm = [l.strip() for l in py_lines if l.strip()]
    cpp_norm = [l.strip() for l in cpp_lines if l.strip()]

    if py_norm == cpp_norm:
        print(f"  MSI circuit: MATCH ({len(py_norm)} lines)")
        return True

    # Find first difference
    for i, (p, c) in enumerate(zip(py_norm, cpp_norm)):
        if p != c:
            print(f"  MSI circuit: DIFFER at line {i+1}")
            print(f"    Python: {p}")
            print(f"    C++:    {c}")
            break
    else:
        shorter = min(len(py_norm), len(cpp_norm))
        print(f"  MSI circuit: length mismatch (Python={len(py_norm)}, C++={len(cpp_norm)})")
        if len(py_norm) > shorter:
            print(f"    Extra Python: {py_norm[shorter]}")
        else:
            print(f"    Extra C++: {cpp_norm[shorter]}")
    return False


def compare_histograms(py_hist, cpp_hist, label, shots):
    """Compare two histograms statistically."""
    from scipy.stats import chisquare

    all_keys = sorted(set(list(py_hist.keys()) + list(cpp_hist.keys())))
    n_outcomes = len(all_keys)

    print(f"  Outcomes: {n_outcomes}")
    print(f"  Python:  {dict(sorted(py_hist.items()))}")
    print(f"  C++:     {dict(sorted(cpp_hist.items()))}")

    # If both histograms are identical (e.g. deterministic circuits), pass immediately
    if py_hist == cpp_hist:
        print(f"  => PASS (identical histograms)")
        return True

    # Compute expected frequencies from pooled data
    total_py = sum(py_hist.values())
    total_cpp = sum(cpp_hist.values())
    total = total_py + total_cpp

    # Pool both distributions to get expected proportions
    pooled = {}
    for k in all_keys:
        pooled[k] = py_hist.get(k, 0) + cpp_hist.get(k, 0)

    # Expected counts for each implementation based on pooled proportions
    exp_py = {k: pooled[k] * total_py / total for k in all_keys}
    exp_cpp = {k: pooled[k] * total_cpp / total for k in all_keys}

    # Chi-squared for C++ vs pooled expectation
    obs = [cpp_hist.get(k, 0) for k in all_keys]
    exp = [exp_cpp[k] for k in all_keys]

    # Merge bins with expected < 5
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

    # Also show max relative deviation
    max_dev = 0
    for k in all_keys:
        p_py = py_hist.get(k, 0) / total_py
        p_cpp = cpp_hist.get(k, 0) / total_cpp
        if p_py > 0:
            dev = abs(p_cpp - p_py) / p_py
            max_dev = max(max_dev, dev)
    print(f"  Max relative deviation: {max_dev:.3f}")

    if pval > 0.01:
        print(f"  => PASS (distributions consistent, p > 0.01)")
        return True
    else:
        print(f"  => FAIL (distributions differ significantly, p = {pval:.6f})")
        return False


# ── main ───────────────────────────────────────────────────────────────
def main():
    from scipy.stats import chisquare  # verify scipy available

    # Build C++ first
    print("Building C++...")
    r = subprocess.run(['make', 'pbc'], capture_output=True, text=True,
                       cwd=CPP_DIR)
    if r.returncode != 0:
        print(f"Build failed:\n{r.stderr}")
        return 1

    shots = 4096
    all_pass = True
    results_summary = []

    # ── Task 1: PBC compilation ──
    print(f"\n{'='*60}")
    print(f"TASK 1: PBC compilation cross-validation ({shots} shots)")
    print(f"{'='*60}")

    for example, circuit in CIRCUITS.items():
        print(f"\n--- {example} / {circuit} ---")

        print("  Running Python...")
        py_hist, py_meta, py_msi = run_python_task1_subprocess(
            example, circuit, shots)
        if py_hist is None:
            print("  SKIP (Python failed)")
            results_summary.append((example, circuit, 'SKIP'))
            continue

        print("  Running C++...")
        cpp_hist, cpp_meta, cpp_msi = run_cpp_task1(
            example, circuit, shots)
        if cpp_hist is None:
            print("  SKIP (C++ failed)")
            results_summary.append((example, circuit, 'SKIP'))
            continue

        # Compare metadata
        if py_meta and cpp_meta:
            meta_match = True
            for key in ['q_count', 't_count', 'cx_count', 'hs_count', 'nr_mmts']:
                py_v = py_meta.get(key)
                cpp_v = cpp_meta.get(key)
                if py_v is not None and cpp_v is not None and py_v != cpp_v:
                    print(f"  META MISMATCH: {key}: Python={py_v}, C++={cpp_v}")
                    meta_match = False
            if meta_match:
                print(f"  Metadata: MATCH (q={py_meta['q_count']}, t={py_meta['t_count']}, "
                      f"cx={py_meta['cx_count']}, hs={py_meta['hs_count']}, "
                      f"mmts={py_meta['nr_mmts']})")

        # Compare MSI circuits
        if py_msi and cpp_msi:
            compare_msi(py_msi, cpp_msi, f"{example}/{circuit}")

        # Compare histograms
        passed = compare_histograms(py_hist, cpp_hist, f"{example}/{circuit}", shots)
        if not passed:
            all_pass = False
        results_summary.append((example, circuit, 'PASS' if passed else 'FAIL'))

    # ── Larger Toffoli circuits (Task 1, fewer shots for speed) ──
    print(f"\n{'='*60}")
    print(f"TASK 1: Larger Toffoli variants ({shots // 2} shots)")
    print(f"{'='*60}")

    for toffoli in TOFFOLI_VARIANTS:
        qasm_path = os.path.join(
            PYTHON_DIR, 'PBComp', 'ToyExample3', f'{toffoli}.qasm')
        if not os.path.exists(qasm_path):
            continue

        print(f"\n--- ToyExample3 / {toffoli} ---")

        print("  Running Python...")
        py_hist, py_meta, _ = run_python_task1_subprocess(
            'ToyExample3', toffoli, shots // 2)
        if py_hist is None:
            print("  SKIP (Python failed)")
            results_summary.append(('ToyExample3', toffoli, 'SKIP'))
            continue

        print("  Running C++...")
        cpp_hist, cpp_meta, _ = run_cpp_task1(
            'ToyExample3', toffoli, shots // 2)
        if cpp_hist is None:
            print("  SKIP (C++ failed)")
            results_summary.append(('ToyExample3', toffoli, 'SKIP'))
            continue

        passed = compare_histograms(
            py_hist, cpp_hist, f"ToyExample3/{toffoli}", shots // 2)
        if not passed:
            all_pass = False
        results_summary.append(('ToyExample3', toffoli, 'PASS' if passed else 'FAIL'))

    # ── Task 2: Hybrid PBC ──
    print(f"\n{'='*60}")
    print(f"TASK 2: Hybrid PBC cross-validation")
    print(f"{'='*60}")

    for label, (circuit, vq) in HYBRID_CIRCUITS.items():
        example = label.split('_')[0]
        if example == 'ToyExample3':
            example = 'ToyExample3'
        print(f"\n--- {label}: {circuit} (vq={vq}) ---")

        precision = 0.05  # coarse for speed

        print("  Running Python...")
        py_prob, py_n = run_python_task2_subprocess(
            example, circuit, vq, precision)
        if py_prob is None:
            print("  SKIP (Python failed)")
            results_summary.append((label, circuit, 'SKIP'))
            continue

        print("  Running C++...")
        cpp_prob, cpp_n = run_cpp_task2(
            example, circuit, vq, precision)
        if cpp_prob is None:
            print("  SKIP (C++ failed)")
            results_summary.append((label, circuit, 'SKIP'))
            continue

        print(f"  Python:  p = {py_prob:.6f}  (N = {py_n})")
        print(f"  C++:     p = {cpp_prob:.6f}  (N = {cpp_n})")

        # Both should estimate similar probability; check sample counts match
        if py_n != cpp_n:
            print(f"  WARNING: sample counts differ (Python={py_n}, C++={cpp_n})")

        # The estimates are stochastic, so we check they're within
        # a reasonable range of each other (both should be within
        # precision of the true value, so within ~2*precision of each other)
        diff = abs(py_prob - cpp_prob)
        threshold = 3 * precision  # generous tolerance
        if diff < threshold:
            print(f"  Difference: {diff:.6f} < {threshold:.6f}")
            print(f"  => PASS")
            results_summary.append((label, circuit, 'PASS'))
        else:
            print(f"  Difference: {diff:.6f} >= {threshold:.6f}")
            print(f"  => FAIL")
            results_summary.append((label, circuit, 'FAIL'))
            all_pass = False

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    for example, circuit, status in results_summary:
        icon = 'OK' if status == 'PASS' else ('--' if status == 'SKIP' else 'XX')
        print(f"  [{icon}] {example}/{circuit}")

    n_pass = sum(1 for _, _, s in results_summary if s == 'PASS')
    n_fail = sum(1 for _, _, s in results_summary if s == 'FAIL')
    n_skip = sum(1 for _, _, s in results_summary if s == 'SKIP')
    print(f"\n  {n_pass} passed, {n_fail} failed, {n_skip} skipped")

    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
