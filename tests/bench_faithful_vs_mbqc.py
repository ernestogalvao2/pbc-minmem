#!/usr/bin/env python3
"""
Direct head-to-head: PBC_cpp faithful port vs PBC_cpp_opt --mbqc.

Generates large random T-heavy QASM circuits and times dummy-mode
compilation (greedy order 1, single-threaded for a fair comparison,
since the faithful port has no threading).

Reports per-circuit wall time, ratio, and a summary.
"""
from __future__ import annotations
import os
import random
import subprocess
import time
from pathlib import Path

ROOT = Path("/Users/ernesto/Documents/Claude/Projects/PBC")
FAITHFUL = ROOT / "PBC_cpp" / "build" / "pbc"
OPT      = ROOT / "PBC_cpp_opt" / "build" / "pbc"
DIR      = Path("/tmp/pbc_head_to_head")
SHOTS    = 256
SEED     = 12345

DIR.mkdir(parents=True, exist_ok=True)


def gen_random(name: str, n_qubits: int, n_gates: int,
               t_prob: float = 0.30, cx_prob: float = 0.30,
               rng: random.Random | None = None) -> int:
    rng = rng or random.Random(42)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";',
             f"qreg q[{n_qubits}];", f"creg c[{n_qubits}];"]
    t_count = 0
    for _ in range(n_gates):
        r = rng.random()
        if n_qubits >= 2 and r < cx_prob:
            c, t = rng.randrange(n_qubits), rng.randrange(n_qubits)
            while t == c:
                t = rng.randrange(n_qubits)
            lines.append(f"cx q[{c}],q[{t}];")
        else:
            q = rng.randrange(n_qubits)
            r2 = rng.random()
            if r2 < t_prob:
                lines.append(f"{'t' if rng.random() < 0.5 else 'tdg'} q[{q}];")
                t_count += 1
            elif r2 < t_prob + (1 - t_prob) / 2:
                lines.append(f"h q[{q}];")
            else:
                lines.append(f"s q[{q}];")
    if t_count == 0:
        lines += ["h q[0];", "t q[0];", "h q[0];"]
        t_count = 1
    lines += [f"measure q[{q}] -> c[{q}];" for q in range(n_qubits)]
    (DIR / f"{name}.qasm").write_text("\n".join(lines) + "\n")
    return t_count


def run_once(binary: Path, name: str, extra: list[str]) -> float:
    cmd = [str(binary), "--task1", str(DIR) + "/", name,
           "--shots", str(SHOTS), "--dummy", "--greedy-order", "1",
           "--seed", str(SEED), *extra]
    # Redirect output files to tmp to avoid clutter.
    cmd += ["--output-name", f"/tmp/pbc_ht_out_{os.getpid()}",
            "--resources-name", f"/tmp/pbc_ht_res_{os.getpid()}",
            "--msi-name", f"/tmp/pbc_ht_msi_{os.getpid()}"]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"{binary.name} failed on {name}:\n{r.stderr}")
    return dt


def main():
    assert FAITHFUL.exists(), f"faithful port not built: {FAITHFUL}"
    assert OPT.exists(),      f"opt port not built:      {OPT}"

    rng = random.Random(2026)
    configs = [
        # (n_qubits, n_gates, t_prob, label)
        ( 6,  40, 0.30, "small"),
        ( 8,  60, 0.30, "med-1"),
        ( 8,  80, 0.30, "med-2"),
        (10,  80, 0.30, "lg-1"),
        (12, 100, 0.30, "lg-2"),
        (14, 120, 0.30, "lg-3"),
        (16, 150, 0.30, "xl-1"),
        (18, 180, 0.30, "xl-2"),
        (20, 200, 0.30, "xl-3"),
        (24, 250, 0.30, "xxl-1"),
        (28, 300, 0.30, "xxl-2"),
        # Higher T-density to push t toward ~100.
        (20, 250, 0.40, "huge-1"),
        (22, 300, 0.40, "huge-2"),
        (24, 350, 0.40, "huge-3"),
        (28, 400, 0.40, "huge-4"),
        (30, 450, 0.40, "huge-5"),
        (32, 500, 0.40, "huge-6"),
    ]

    print(f"\nDirect benchmark: PBC_cpp (faithful) vs PBC_cpp_opt --mbqc")
    print(f"  shots={SHOTS}, dummy, greedy order 1, single-threaded, seed={SEED}\n")
    print(f"  {'label':<8}{'q':>4}{'gates':>7}{'t':>5}"
          f"{'faith (s)':>14}{'opt-mbqc (s)':>16}{'speedup':>12}")
    print("  " + "-" * 66)

    ratios = []
    for n, g, t_prob, label in configs:
        name = f"ht_{label}_{n}q_{g}g"
        t_count = gen_random(name, n, g, t_prob=t_prob, rng=rng)
        try:
            t_faith = run_once(FAITHFUL, name, [])
            t_opt   = run_once(OPT, name, ["--mbqc"])
        except RuntimeError as e:
            print(f"  {label:<8}{n:>4}{g:>7}{t_count:>5}  ERROR: {e}")
            continue
        ratio = t_faith / t_opt if t_opt > 0 else float("inf")
        ratios.append(ratio)
        print(f"  {label:<8}{n:>4}{g:>7}{t_count:>5}"
              f"{t_faith:>14.2f}{t_opt:>16.2f}{ratio:>11.1f}x")

    if ratios:
        print("  " + "-" * 66)
        print(f"  geomean speedup: {(lambda xs: pow(1, 1) and _gm(xs))(ratios):.2f}x")
        print(f"  min / max      : {min(ratios):.2f}x / {max(ratios):.2f}x")


def _gm(xs):
    from math import log, exp
    return exp(sum(log(x) for x in xs) / len(xs))


if __name__ == "__main__":
    main()
