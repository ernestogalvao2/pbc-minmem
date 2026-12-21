"""Session 2 (A7 control): run T5's complete.py with a planted error that must break soundness.
The free test is monkeypatched to ignore the readouts (outs = []); complete.py must then report
SOUNDNESS_FAIL_generic > 0. T5 scripts are not modified.
Usage: quantum-venv/bin/python complete_control.py [n_circ] [seed]
"""
import os, sys, runpy
T5 = os.environ.get("PBC_T5", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "T5_retest_2026-12-03"))
sys.path.insert(0, T5)
import rotframe as rf
_fs, _ff = rf.free_subgroup, rf.free_subgroup_fast
rf.free_subgroup = lambda gates, st, j, outs, *a, **k: _fs(gates, st, j, [], *a, **k)
rf.free_subgroup_fast = lambda gates, st, j, outs: _ff(gates, st, j, [])
nc = sys.argv[1] if len(sys.argv) > 1 else "300"
seed = sys.argv[2] if len(sys.argv) > 2 else "21"
sys.argv = [os.path.join(T5, "complete.py"), nc, seed, "6"]
runpy.run_path(sys.argv[0], run_name="__main__")
