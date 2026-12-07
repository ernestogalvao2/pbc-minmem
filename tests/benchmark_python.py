#!/usr/bin/env python3
"""Python benchmark — runs the same circuits as benchmark.cpp for speed comparison."""

import sys
import os
import time

# Qiskit compatibility shim (newer qiskit-aer uses qiskit_aer, not qiskit.providers.aer)
import qiskit_aer
sys.modules['qiskit.providers.aer'] = qiskit_aer
sys.modules['qiskit.providers'] = type(sys)('qiskit.providers')
sys.modules['qiskit.providers'].aer = qiskit_aer

# Add Python source to path
pydir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'PBC_python')
sys.path.insert(0, pydir)
os.chdir(pydir)

import qiskit
if not hasattr(qiskit, '__qiskit_version__'):
    qiskit.__qiskit_version__ = qiskit.__version__

import c_and_c as cc

BASE = 'PBComp/'
GO = 1

def timed_run_pbc(dir_path, circ, shots, dummy=False):
    t0 = time.perf_counter()
    cc.run_pbc(dir_path, circ, 'MSI_pybench', 'Out_pybench', 'Res_pybench',
               shots=shots, paths_to_file=0, dummy=dummy, greedy_order=GO,
               plot_hist=False, norm_hist=False)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000  # ms

def timed_hybrid_pbc(dir_path, circ, vq, prec, cl):
    t0 = time.perf_counter()
    cc.hybrid_pbc(dir_path, circ, 'MSI_pybench', 'Res_pybench',
                  greedy_order=GO, virtual_qubits=vq,
                  precision=prec, confidence_level=cl)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000  # ms

print("=" * 64)
print(" Python Benchmark (speed comparison)")
print("=" * 64)
print()

# ── Task 1: varying circuits, 1024 shots ──
circuits = [
    (BASE + 'ToyExample1/', 'Toy1-input', '1q,1T'),
    (BASE + 'ToyExample2/', 'Toy2-input', '2q,2T'),
    (BASE + 'ToyExample3/', 'Toffoli0',   '3q,7T'),
]

print("Task 1 (statevector, 1024 shots):")
for dir_path, circ, desc in circuits:
    ms = timed_run_pbc(dir_path, circ, 1024)
    print(f"  {circ:20s} ({desc}):  {ms:10.1f} ms")
print()

# ── Task 1: varying shots ──
shot_counts = [256, 1024, 4096, 16384]
print("Task 1 scaling (Toffoli0, statevector):")
for s in shot_counts:
    ms = timed_run_pbc(BASE + 'ToyExample3/', 'Toffoli0', s)
    print(f"  shots={s:5d}  time={ms:10.1f} ms  per_shot={ms/s:.4f} ms")
print()

# ── Task 2: Hybrid ──
print("Task 2 (Toy2-hybrid, vq=1, varying precision):")
for prec in [0.1, 0.05]:
    ms = timed_hybrid_pbc(BASE + 'ToyExample2/', 'Toy2-input-hybrid', 1, prec, 0.99)
    print(f"  prec={prec}  time={ms:10.1f} ms")
print()

print("Task 2 (Toffoli0-hybrid, vq=1, varying precision):")
for prec in [0.1, 0.05]:
    ms = timed_hybrid_pbc(BASE + 'ToyExample3/', 'Toffoli0-hybrid', 1, prec, 0.99)
    print(f"  prec={prec}  time={ms:10.1f} ms")
print()

print("=" * 64)
print(" Python Benchmark COMPLETE")
print("=" * 64)
