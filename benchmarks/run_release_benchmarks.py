#!/usr/bin/env python3
"""Reproducible release benchmark suite for PBC-MinMem v1.0.0.

Generates clean, provenance-tagged JSON datasets under `--out-dir` (default:
`build/benchmarks`, leaving tracked `results/` untouched unless `--out-dir results`
is explicitly passed).

Sections:
  1. latency   -> bench_latency_vs_t.json
     Inter-step controller latency vs. growing depth d at fixed n (W also grows with d).
  2. dp        -> bench_dp_fair.json
     Fair post-reduction exact bottleneck DP vs. beam-only, greedy-only,
     qubit-reuse-only, and combined --reorder (incl. five_t, mixed CS/CCZ,
     and the 200-graph gen_rankwidth_graph stress suite).
  3. hero      -> bench_hardware_inspired.json
     5-rotation separation, Task 1 xyz vs. joint widths, Regime-B wide profiles
     (native --null-backend for W<=63; wide_profiler.py only for Eagle Z62 d=20
     local xyz at W=66>63), Task 2 live-cap rows (incl. symmetric CS/CCZ mixed),
     and exact laptop simulations (incl. 8-angle IBM Eagle curves vs. exact 19q
     statevector). Use `--section wide` to refresh only `wide_regime_b`.
  4. sycamore  -> bench_sycamore_transition.json
     10-seed Sycamore-inspired 53q OTOC transition (N_D = 20..40) with per-shot
     all-to-all and routed 2Q counts and single-clock hardware timing metrics.
  5. suite     -> bench_release_suite.json
     Multi-thread CPU scaling (5-repeat medians), >=50-shot pivot-policy Pareto
     tables with SEs, 4-architecture routing, demo_adapter 5-platform scorecards,
     15-term TFIM-6 QWC batch estimation, --hw-virt, and 50k-shot noisy Helios
     trajectories / blast-radius / REM normalized to exact 19q <Z_62>.
  6. boundaries -> bench_continuous_boundaries.json
     Continuous-angle RUS structural boundaries: Willow-inspired 64q (8x8) OTOC
     lightcone sweep (c=6,8; phi=0.35,0.0) and Quantinuum-inspired 98q Haar-1Q
     RCS sweep (l=1,2,3,4,6; Clifford+T vs. native RUS).
  7. external  -> bench_external_audit.json
     Live external-tool comparisons against Qiskit Aer and Clifft (when
     installed) alongside PBC-MinMem v1.0.0 runs on the identical circuits.
  8. readout_only_m1 -> bench_readout_only_m1.json
     Opt-in single-readout (m=1) Clifford+T readout-only compiler and sampler
     head-to-head vs. standard Task 1 (joint) and Task 2 --cap.

Usage (from repository root after `make -j4 pbc libpbc bench-dp-fair demo-adapter`):
  python3 benchmarks/run_release_benchmarks.py --section all
  python3 benchmarks/run_release_benchmarks.py --section all --out-dir results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
PBC_BIN = REPO / "build" / "pbc"
DP_BIN = REPO / "build" / "bench_dp_fair"
DEMO_BIN = REPO / "build" / "demo_adapter"
HERO_DIR = REPO / "benchmarks" / "hero"

sys.path.insert(0, str(HERO_DIR / "generators"))
sys.path.insert(0, str(HERO_DIR / "tools"))

from gen_ibm_ising import generate_ibm_ising_qasm  # noqa: E402
from gen_harvard_hiqp import generate_hiqp_qasm  # noqa: E402
from gen_google_otoc import generate_sycamore_otoc_qasm  # noqa: E402
from gen_synthesis_bench import (  # noqa: E402
    generate_helios_rcs_qasm,
    generate_ibm_continuous_qasm,
    generate_willow_otoc_qasm,
)
from fixed_circuit_metrics import parse_qasm, prune_backward_lightcone  # noqa: E402
from wide_profiler import profile_wide_circuit  # noqa: E402


# ---------------------------------------------------------------------------
# Provenance & subprocess helpers
# ---------------------------------------------------------------------------

def cmd_out(args: List[str]) -> str:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception:
        return ""


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def count_qasm_original_qubits(qasm: str) -> int:
    m = re.search(r"qreg\s+\w+\[(\d+)\]", qasm)
    return int(m.group(1)) if m else 0


def count_qasm_magic_in(qasm: str) -> int:
    total = 0
    for raw in qasm.splitlines():
        s = raw.strip()
        if s.startswith(("t ", "tdg ")):
            total += 1
        elif s.startswith(("cs ", "csdg ")):
            total += 2
        elif s.startswith("ccz "):
            total += 3
        elif s.startswith(("rz(", "p(", "u1(")):
            total += 1
    return total


def host_meta() -> Dict[str, Any]:
    cxx = os.environ.get("CXX", "g++")
    is_mac = platform.system() == "Darwin"
    cpu = cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]) if is_mac else ""
    if not cpu:
        try:
            for ln in Path("/proc/cpuinfo").read_text().splitlines():
                if ln.startswith("model name") and ":" in ln:
                    cpu = ln.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
    ram_gb = 0.0
    if is_mac:
        try:
            ram_gb = round(int(cmd_out(["sysctl", "-n", "hw.memsize"])) / (1024 ** 3), 1)
        except Exception:
            pass
    else:
        try:
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    ram_gb = round(int(ln.split()[1]) / (1024 ** 2), 1)
                    break
        except Exception:
            pass
    git_commit = cmd_out(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]) or "exported"
    git_dirty = bool(cmd_out(["git", "-C", str(REPO), "status", "--porcelain"]))
    power = (cmd_out(["pmset", "-g", "ps"]).splitlines()[0] if is_mac and cmd_out(["pmset", "-g", "ps"]) else "n/a")
    comp = (cmd_out([cxx, "--version"]).splitlines()[0] if cmd_out([cxx, "--version"]) else "unknown")
    ver = cmd_out([str(PBC_BIN), "--version"]) or "1.0.0"
    return {
        "pbc_minmem_version": ver,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "binary_sha256": sha256_file(PBC_BIN),
        "dp_binary_sha256": sha256_file(DP_BIN),
        "cpu": cpu or platform.processor() or "unknown",
        "ncpu": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "platform": platform.platform(),
        "compiler": comp,
        "python": platform.python_version(),
        "power_source": power,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _sanitize_temp_paths(obj: Any) -> Any:
    td_root = os.path.realpath(tempfile.gettempdir())
    prefixes = sorted({td_root, tempfile.gettempdir(), "/private/tmp", "/tmp"}, key=len, reverse=True)
    if isinstance(obj, dict):
        return {k: _sanitize_temp_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_temp_paths(x) for x in obj]
    if isinstance(obj, str):
        s = obj
        for pfx in prefixes:
            if pfx and pfx in s:
                s = re.sub(re.escape(pfx) + r"/[^/\s\"']+/", "", s)
        return s
    return obj


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_sanitize_temp_paths(data), indent=2) + "\n")
    tmp.replace(path)
    print(f"  [saved] {path}", flush=True)


def run_pbc_json(
    qasm: str,
    task_flag: str,
    extra_flags: List[str],
    *,
    timeout_s: float = 300.0,
    obs_text: Optional[str] = None,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="pbc-rel-") as td:
        td_p = Path(td)
        circ = td_p / "circ.qasm"
        circ.write_text(qasm)
        jout = td_p / "out.json"
        cmd = [str(PBC_BIN), task_flag, str(circ), *extra_flags]
        if obs_text is not None:
            obs_f = td_p / "obs.txt"
            obs_f.write_text(obs_text)
            cmd.extend(["--observables", str(obs_f)])
        cmd.extend(["--json", str(jout)])
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "status": "timeout",
                "timeout_s": timeout_s,
                "flags": extra_flags,
                "input_sha256": sha16(qasm),
                "n_qubits_original": count_qasm_original_qubits(qasm),
                "magic_in_qasm": count_qasm_magic_in(qasm),
            }
        subproc_ms = (time.perf_counter() - t0) * 1000.0
        if not jout.exists() or not jout.read_text().strip():
            return {
                "status": "error",
                "rc": p.returncode,
                "stderr": (p.stderr or p.stdout)[-400:],
                "subproc_wall_ms": round(subproc_ms, 3),
                "flags": extra_flags,
                "input_sha256": sha16(qasm),
                "n_qubits_original": count_qasm_original_qubits(qasm),
                "magic_in_qasm": count_qasm_magic_in(qasm),
            }
        d = json.loads(jout.read_text())
        d["status"] = "ok" if p.returncode == 0 else f"exit_{p.returncode}"
        d["rc"] = p.returncode
        d["subproc_wall_ms"] = round(subproc_ms, 3)
        d["flags"] = extra_flags
        d["input_sha256"] = sha16(qasm)
        d["n_qubits_original"] = count_qasm_original_qubits(qasm)
        d["n_qubits_post"] = d.get("q_count", d["n_qubits_original"])
        d["magic_in_qasm"] = count_qasm_magic_in(qasm)
        if "total_wall_s" not in d and "offline_compile_ms" in d and "shots_wall_s" in d:
            d["total_wall_s"] = round(d["offline_compile_ms"] / 1000.0 + d["shots_wall_s"], 6)
        return d


def run_dp_fair(qasm: str, complete_mode: int | str = 0, dp_limit: int = 250000) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="pbc-dp-") as td:
        circ = Path(td) / "circ.qasm"
        circ.write_text(qasm)
        p = subprocess.run(
            [str(DP_BIN), str(circ), "--complete-readouts", str(complete_mode), "--dp-limit", str(dp_limit)],
            capture_output=True, text=True, check=True, timeout=180,
        )
        d = json.loads(p.stdout.strip())
        d["input_sha256"] = sha16(qasm)
        d["complete_readouts"] = str(complete_mode)
        return d


# ---------------------------------------------------------------------------
# Circuit generators (self-contained)
# ---------------------------------------------------------------------------

def gen_tfim1d(n: int, steps: int) -> str:
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for _ in range(steps):
        for i in range(n - 1):
            lines += [f"cx q[{i}],q[{i+1}];", f"t q[{i+1}];", f"cx q[{i}],q[{i+1}];"]
        for i in range(n):
            lines += [f"h q[{i}];", f"t q[{i}];", f"h q[{i}];"]
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_tfim2d(rows: int, cols: int, steps: int) -> str:
    n = rows * cols
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    bonds = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                bonds.append((u, u + 1))
            if r + 1 < rows:
                bonds.append((u, u + cols))
    for _ in range(steps):
        for u, v in bonds:
            lines += [f"cx q[{u}],q[{v}];", f"t q[{v}];", f"cx q[{u}],q[{v}];"]
        for i in range(n):
            lines += [f"h q[{i}];", f"t q[{i}];", f"h q[{i}];"]
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_heis1d(n: int, steps: int) -> str:
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i in range(0, n, 2):
        lines.append(f"h q[{i}];")
    for _ in range(steps):
        for i in range(n - 1):
            lines += [f"cx q[{i}],q[{i+1}];", f"t q[{i+1}];", f"cx q[{i}],q[{i+1}];"]
            lines += [
                f"h q[{i}];", f"h q[{i+1}];",
                f"cx q[{i}],q[{i+1}];", f"t q[{i+1}];", f"cx q[{i}],q[{i+1}];",
                f"h q[{i}];", f"h q[{i+1}];",
            ]
            lines += [
                f"sdg q[{i}];", f"h q[{i}];", f"sdg q[{i+1}];", f"h q[{i+1}];",
                f"cx q[{i}],q[{i+1}];", f"t q[{i+1}];", f"cx q[{i}],q[{i+1}];",
                f"h q[{i}];", f"s q[{i}];", f"h q[{i+1}];", f"s q[{i+1}];",
            ]
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_rqc_5x5(t_cnt: int, seed: int) -> str:
    rng = random.Random(seed)
    n = 25
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i in range(n):
        lines.append(f"h q[{i}];")
    edges = []
    for r in range(5):
        for c in range(5):
            u = r * 5 + c
            if c + 1 < 5:
                edges.append((u, u + 1))
            if r + 1 < 5:
                edges.append((u, u + 5))
    t_cycles = sorted(rng.sample(range(40), min(40, t_cnt)))
    rem_t = t_cnt
    for cyc in range(40):
        u, v = rng.choice(edges)
        lines.append(f"cx q[{u}],q[{v}];")
        for _ in range(3):
            q = rng.randrange(n)
            lines.append(f"{rng.choice(['h', 's'])} q[{q}];")
        if rem_t > 0 and (cyc in t_cycles or 40 - cyc <= rem_t):
            q = rng.randrange(n)
            lines.append(f"t q[{q}];")
            rem_t -= 1
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_rankwidth_graph(n: int, seed: int) -> str:
    """Canonical random graph-state circuit with commuting T gates (all 2^n prefixes legal)."""
    rng = random.Random(seed)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i in range(n):
        lines.append(f"h q[{i}];")
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.5:
                lines.append(f"cz q[{i}],q[{j}];")
    for i in range(n):
        lines.append(f"t q[{i}];")
    for i in range(n):
        lines.append(f"h q[{i}];")
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def exact_19q_z62(qasm: str) -> float:
    """Exact dense NumPy statevector <Z_meas> for 19-qubit lightcone Eagle Z62."""
    import numpy as np

    c = parse_qasm(qasm)
    n = c.n_qubits
    assert n <= 20 and len(c.measures) == 1
    meas_q = c.measures[0][0]
    sv = np.zeros(1 << n, dtype=np.complex128)
    sv[0] = 1.0
    sv = sv.reshape((2,) * n)

    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    S = np.array([1.0, 1j], dtype=np.complex128)
    SDG = np.array([1.0, -1j], dtype=np.complex128)
    T = np.array([1.0, np.exp(1j * math.pi / 4.0)], dtype=np.complex128)
    TDG = np.array([1.0, np.exp(-1j * math.pi / 4.0)], dtype=np.complex128)

    def apply_diag(q: int, d: np.ndarray) -> None:
        sl = [slice(None)] * n
        sl[q] = 1
        sv[tuple(sl)] *= d[1]

    for op in c.gates:
        g = op.name
        qs = op.qubits
        if g == "h":
            q = qs[0]
            sl0 = [slice(None)] * n; sl0[q] = 0
            sl1 = [slice(None)] * n; sl1[q] = 1
            a = sv[tuple(sl0)].copy()
            b = sv[tuple(sl1)].copy()
            inv_s2 = 1.0 / math.sqrt(2.0)
            sv[tuple(sl0)] = (a + b) * inv_s2
            sv[tuple(sl1)] = (a - b) * inv_s2
        elif g == "x":
            q = qs[0]
            sv = np.flip(sv, axis=q)
        elif g == "z":
            apply_diag(qs[0], np.array([1.0, -1.0]))
        elif g == "s":
            apply_diag(qs[0], S)
        elif g == "sdg":
            apply_diag(qs[0], SDG)
        elif g == "t":
            apply_diag(qs[0], T)
        elif g == "tdg":
            apply_diag(qs[0], TDG)
        elif g.startswith(("rz(", "p(", "u1(")):
            ang = float(g.split("(", 1)[1].rstrip(")"))
            apply_diag(qs[0], np.array([1.0, np.exp(1j * ang)]))
        elif g == "cz":
            sl = [slice(None)] * n
            sl[qs[0]] = 1
            sl[qs[1]] = 1
            sv[tuple(sl)] *= -1.0
        elif g == "cx":
            ctrl, tgt = qs
            sl1 = [slice(None)] * n
            sl1[ctrl] = 1
            sv[tuple(sl1)] = np.flip(sv[tuple(sl1)], axis=tgt if tgt < ctrl else tgt - 1)
        else:
            raise ValueError(f"Unsupported gate in exact_19q_z62: {g}")

    sl1 = [slice(None)] * n
    sl1[meas_q] = 1
    p1 = float(np.sum(np.abs(sv[tuple(sl1)]) ** 2))
    return 1.0 - 2.0 * p1


# ---------------------------------------------------------------------------
# Section 1: Inter-step controller latency vs. growing depth d at fixed n (W also grows with d)
# ---------------------------------------------------------------------------

def run_section_latency(out_dir: Path, quick: bool = False) -> None:
    print("\n=== Section 1: Controller Latency vs. Growing t at Fixed (n, W) ===", flush=True)
    cases = [
        ("1D Ising n=24", 24, d, gen_tfim1d(24, d), 10 if quick else 50)
        for d in ([1, 2, 4] if quick else [1, 2, 4, 6, 8])
    ] + [
        ("2D 4x4 grid", 16, d, gen_tfim2d(4, 4, d), 10 if quick else 50)
        for d in ([1, 2] if quick else [1, 2, 3, 4])
    ] + [
        ("2D 8x8 grid", 64, d, gen_tfim2d(8, 8, d), 5 if quick else (20 if d >= 3 else 50))
        for d in ([1, 2] if quick else [1, 2, 3])
    ]

    rows = []
    for family, n, depth, qasm, shots in cases:
        for pol in ("newest", "oldest"):
            flags = [
                "--mbqc", "--reorder", "--null-backend", "--profile-latency",
                "--pivot-policy", pol, "--shots", str(shots), "--threads", "1", "--seed", "7",
            ]
            d = run_pbc_json(qasm, "--task1", flags)
            lp = d["latency_profile"]
            row = {
                "family": family,
                "n_qubits": n,
                "depth": depth,
                "pivot_policy": pol,
                "shots": shots,
                "seed": 7,
                "threads": 1,
                "input_sha256": d["input_sha256"],
                "t_in": d["group_pass"]["magic_in"],
                "t_out": d["t_count"],
                "peak_live": lp["peak_live"],
                "parity_cx_per_shot": round(lp["parity_cx"] / max(1, lp["sessions"]), 2),
                "inter_step_ctrl_us": lp["inter_step_ctrl_us"],
                "qubit_lifetime_steps": lp["qubit_lifetime_steps"],
                "offline_compile_ms": d["offline_compile_ms"],
                "synthetic": True,
                "status": d["status"],
            }
            rows.append(row)
            print(
                f"  {family:15s} d={depth} ({pol:6s}) t={row['t_in']:4d}->{row['t_out']:4d} "
                f"W={row['peak_live']:2d} p50={row['inter_step_ctrl_us']['p50']:.3f}us "
                f"p95={row['inter_step_ctrl_us']['p95']:.3f}us maxAge={row['qubit_lifetime_steps']['max']:.0f}",
                flush=True,
            )

    save_json(out_dir / "bench_latency_vs_t.json", {
        "meta": host_meta(),
        "description": "Inter-step classical controller latency across growing depth d at fixed n (W also grows with d) under NullBackend",
        "rows": rows,
    })


# ---------------------------------------------------------------------------
# Section 2: Fair Same-Instance Post-Reduction DP vs. --reorder Audit
# ---------------------------------------------------------------------------

def run_section_dp_fair(out_dir: Path, quick: bool = False) -> None:
    print("\n=== Section 2: Fair Post-Reduction Exact DP vs. --reorder ===", flush=True)
    cases: List[Tuple[str, str, str, int | str]] = [
        ("Five-T (3q, 5T, off)", "partial_readout", (REPO / "examples/five_t.qasm").read_text(), "off"),
        ("Five-T (3q, 5T, joint)", "partial_readout", (REPO / "examples/five_t.qasm").read_text(), "joint"),
        ("Mixed CS+CCZ (3q, off)", "multi_block", (REPO / "examples/paper/mixed.qasm").read_text(), "off"),
        ("Mixed CS+CCZ (3q, joint)", "multi_block", (REPO / "examples/paper/mixed.qasm").read_text(), "joint"),
        ("Chain4 layers (4q, 7T)", "structured", (REPO / "examples/paper/chain_layers.qasm").read_text(), "off"),
        ("Chain4 sweep (4q, 7T)", "structured", (REPO / "examples/paper/chain_sweep.qasm").read_text(), "off"),
        ("Ising 2x3 d=1 (6q, 13T)", "structured_grid", gen_tfim2d(2, 3, 1), "off"),
        ("Ising 2x4 d=1 (8q, 18T)", "structured_grid", gen_tfim2d(2, 4, 1), "off"),
        ("Ising 3x3 d=1 (9q, 21T)", "structured_grid", gen_tfim2d(3, 3, 1), "off"),
        ("Ising 1D n=8 d=1 (8q, 15T)", "structured", gen_tfim1d(8, 1), "off"),
        ("Heis 1D n=6 d=1 (6q, 15T)", "structured", gen_heis1d(6, 1), "off"),
        ("IBM Eagle Z62 d=3 LC (7q)", "hardware_inspired", generate_ibm_ising_qasm(chip="eagle127", steps=3, observable_name="Z62", theta="pi4", lightcone_prune=True)[0], "xyz"),
        ("IBM Eagle Z62 d=3 LC (7q, joint)", "hardware_inspired", generate_ibm_ising_qasm(chip="eagle127", steps=3, observable_name="Z62", theta="pi4", lightcone_prune=True)[0], "joint"),
    ]
    for s in (5, 11, 17, 19, 23):
        cases.append((f"RQC 5x5 10T s={s}", "rqc_5x5", gen_rqc_5x5(10, s), "off"))
        cases.append((f"RQC 5x5 16T s={s}", "rqc_5x5", gen_rqc_5x5(16, s), "off"))
    for n, seeds in [(9, [101, 102, 103]), (10, [201, 202, 203]), (11, [301, 302, 303, 7026]), (12, [7014, 7039])]:
        for s in seeds:
            cases.append((f"RankWidth n={n} s={s}", "rankwidth_graph", gen_rankwidth_graph(n, s), "off"))

    rows = []
    for label, family, qasm, cm in cases:
        d = run_dp_fair(qasm, complete_mode=cm, dp_limit=250000)
        d["circuit"] = label
        d["family"] = family
        d["status"] = "ok" if d["dp_solved"] else "dp_limit_exceeded"
        rows.append(d)
        print(
            f"  {label:35s} K={d['k_events']:2d} in={d['input_peak']} dp={d['dp_peak']} "
            f"beam={d['beam_only_peak']} grd={d['greedy_only_peak']} qru={d['qreuse_only_peak']} "
            f"comb={d['combined_peak']} gap={d['gap_combined']} ({d['dp_ms']:.2f}ms)",
            flush=True,
        )

    # Full 200-graph RankWidth stress sweep (n=9..12, seeds 7001..7050)
    stress_misses = []
    stress_nontrivial = 0
    stress_total = 0
    if not quick:
        print("  Running 200-graph RankWidth stress sweep (n=9..12, s=7001..7050)...", flush=True)
        for n in (9, 10, 11, 12):
            for s in range(7001, 7051):
                qasm = gen_rankwidth_graph(n, s)
                d = run_dp_fair(qasm, complete_mode="off", dp_limit=250000)
                assert d["dp_solved"], f"DP exceeded limit on n={n} s={s}"
                stress_total += 1
                if d["input_peak"] > d["dp_peak"]:
                    stress_nontrivial += 1
                if d["combined_peak"] != d["dp_peak"] or d["beam_only_peak"] != d["dp_peak"]:
                    stress_misses.append({
                        "n": n, "seed": s, "input_peak": d["input_peak"],
                        "dp_peak": d["dp_peak"], "beam_only_peak": d["beam_only_peak"],
                        "combined_peak": d["combined_peak"], "input_sha256": d["input_sha256"],
                    })
        print(
            f"  200-graph RankWidth sweep: {stress_total - len(stress_misses)}/{stress_total} exact "
            f"(misses={len(stress_misses)}: {[(m['n'], m['seed'], m['dp_peak'], m['combined_peak']) for m in stress_misses]})",
            flush=True,
        )

    solved = [r for r in rows if r["dp_solved"]]
    nontrivial_k = [r for r in solved if r["k_events"] > 1]
    nontrivial_imp = [r for r in solved if r["input_peak"] > r["dp_peak"]]
    summary = {
        "total_curated_cases": len(rows),
        "dp_solved": len(solved),
        "nontrivial_k_gt_1": len(nontrivial_k),
        "nontrivial_input_gt_dp": len(nontrivial_imp),
        "beam_exact_matches": sum(1 for r in solved if r["beam_only_peak"] == r["dp_peak"]),
        "combined_exact_matches": sum(1 for r in solved if r["combined_peak"] == r["dp_peak"]),
        "max_gap_beam": max((r["gap_beam"] for r in solved), default=0),
        "max_gap_combined": max((r["gap_combined"] for r in solved), default=0),
        "rankwidth_200_sweep": {
            "total": stress_total,
            "nontrivial_input_gt_dp": stress_nontrivial,
            "exact_matches": stress_total - len(stress_misses),
            "misses": stress_misses,
        },
    }
    print(f"  Summary: {summary}", flush=True)
    save_json(out_dir / "bench_dp_fair.json", {
        "meta": host_meta(),
        "description": "Same-instance post-reduction exact DP vs. beam-only, greedy-only, qubit-reuse-only, and combined --reorder",
        "summary": summary,
        "rows": rows,
    })


# ---------------------------------------------------------------------------
# Section 3: Hardware-Inspired Benchmarks (Task 1, Regime-B, Task 2, Laptop)
# ---------------------------------------------------------------------------

def run_section_hero(out_dir: Path, quick: bool = False) -> None:
    print("\n=== Section 3: Hardware-Inspired Benchmarks & Exact Laptop Simulations ===", flush=True)

    # 3A: 5-rotation separation
    five_t = (REPO / "examples/five_t.qasm").read_text()
    sep_rows = []
    for mode in ("off", "z", "xyz", "joint"):
        flags = [
            "--mbqc", "--two-sided", "--complete-readouts", mode,
            "--shots", "256" if quick else "4096", "--threads", "1", "--seed", "7", "--reference-backend",
        ]
        d = run_pbc_json(five_t, "--task1", flags)
        sep_rows.append({
            "mode": mode,
            "input_sha256": d["input_sha256"],
            "n_qubits_original": d["n_qubits_original"],
            "n_qubits_post": d["n_qubits_post"],
            "live_probe": d["live_probe"],
            "sv_max_live": d["sv_max_live"],
            "histogram": d["histogram"],
            "flags": flags,
            "status": d["status"],
        })
        print(f"  [3A five_t] {mode:5s}: live_probe={d['live_probe']} sv_max_live={d['sv_max_live']} hist={d['histogram']}", flush=True)

    # 3B: Task 1 completion widths (xyz vs joint) with explicit original vs post qubits
    t1_specs: List[Tuple[str, str, Dict[str, Any], int, int]] = [
        ("IBM Eagle Z62 d=5 LC", *generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="Z62", theta="pi4", lightcone_prune=True), 100 if not quick else 10, 1),
        ("IBM Eagle O10 d=5 LC", *generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O10", theta="pi4", lightcone_prune=True), 100 if not quick else 10, 1),
        ("IBM Eagle O17 d=5 LC", *generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O17", theta="pi4", lightcone_prune=True), 50 if not quick else 10, 1),
        ("IBM Eagle full d=5 (127q)", *generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="full", theta="pi4", lightcone_prune=False), 4 if not quick else 1, 4),
        ("IBM Heron full d=5 (156q)", *generate_ibm_ising_qasm(chip="heron156", steps=5, observable_name="full", theta="pi4", lightcone_prune=False), 4 if not quick else 1, 4),
        ("QuEra hIQP 48q (Bluvstein2024)", *generate_hiqp_qasm(variant="bluvstein2024", h_dim=4, hyperdepth=1, ccz_mode="native", seed=2024), 50 if not quick else 10, 4),
        ("QuEra hIQP 48q (Hangleiter2025)", *generate_hiqp_qasm(variant="hangleiter2025", h_dim=4, hyperdepth=1, ccz_mode="native", seed=2024), 50 if not quick else 10, 4),
        ("Sycamore 53q K=20 N_D=24 s=2028", *generate_sycamore_otoc_qasm(cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2028), 50 if not quick else 10, 4),
        ("Sycamore 53q K=18 N_D=40 s=2021", *generate_sycamore_otoc_qasm(cycles=18, n_nonclifford_u=40, q_b_coord=(4, 7), lightcone_filter=True, seed=2021), 20 if not quick else 4, 4),
        ("Sycamore 53q K=18 N_D=50 s=2021", *generate_sycamore_otoc_qasm(cycles=18, n_nonclifford_u=50, q_b_coord=(4, 7), lightcone_filter=True, seed=2021), 20 if not quick else 4, 4),
    ]
    t1_rows = []
    for label, qasm, meta, shots, thr in t1_specs:
        entry: Dict[str, Any] = {
            "circuit": label,
            "input_sha256": sha16(qasm),
            "n_qubits_original": count_qasm_original_qubits(qasm),
            "magic_in_qasm": count_qasm_magic_in(qasm),
            "generator_meta": meta,
            "shots": shots,
            "threads": thr,
            "seed": 7,
        }
        for cm in ("xyz", "joint"):
            # Skip full-chip xyz duplicate since all qubits are measured (completion is no-op)
            if "full" in label and cm == "xyz":
                continue
            flags = ["--mbqc", "--reorder", "--complete-readouts", cm, "--shots", str(shots), "--threads", str(thr), "--seed", "7"]
            if ("Sycamore" in label and "N_D=40" in label and cm == "xyz") or ("Bluvstein2024" in label):
                flags.append("--dummy")
            d = run_pbc_json(qasm, "--task1", flags)
            entry[cm] = {
                "status": d["status"],
                "synthetic": d.get("synthetic", "--dummy" in flags),
                "n_qubits_post": d.get("n_qubits_post"),
                "magic_in": d.get("group_pass", {}).get("magic_in"),
                "magic_out": d.get("group_pass", {}).get("magic_out"),
                "live_probe": d.get("live_probe"),
                "sv_max_live": d.get("sv_max_live"),
                "compile_ms": d.get("offline_compile_ms"),
                "shots_wall_s": d.get("shots_wall_s"),
                "total_wall_s": d.get("total_wall_s"),
                "subproc_wall_ms": d.get("subproc_wall_ms"),
                "flags": flags,
            }
            print(
                f"  [3B] {label:32s} [{cm:5s}] n={entry['n_qubits_original']}->{entry[cm]['n_qubits_post']} "
                f"magic={entry[cm]['magic_in']}->{entry[cm]['magic_out']} "
                f"probe={entry[cm]['live_probe']} sv={entry[cm]['sv_max_live']}",
                flush=True,
            )
        t1_rows.append(entry)

    # 3B-wide: Regime-B wide profiles (native --null-backend for W<=63;
    # wide_profiler.py strictly for W>63 such as Eagle Z62 d=20 local xyz at W=66)
    wide_rows = collect_wide_regime_b(quick=quick)

    # 3C: Task 2 live-cap hybrid estimation (hero circuits + symmetric CS/CCZ mixed)
    t2_specs = [
        ("Mixed CS+CCZ native", (REPO / "examples/paper/mixed.qasm").read_text(), [3, 2], 0.05, 0.99, 1, "joint"),
        ("Mixed CS+CCZ T-synth", (REPO / "examples/paper/mixed_synth.qasm").read_text(), [3, 2], 0.05, 0.99, 1, "joint"),
        ("IBM Eagle Z62 d=5 LC", generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="Z62", theta="pi4", lightcone_prune=True)[0], [5, 4], 0.05, 0.99, 1, "joint"),
        ("IBM Eagle O10 d=5 LC", generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O10", theta="pi4", lightcone_prune=True)[0], [7], 0.05, 0.99, 1, "joint"),
        ("IBM Eagle O17 d=5 LC", generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O17", theta="pi4", lightcone_prune=True)[0], [9], 0.05, 0.99, 1, "joint"),
        ("IBM Eagle Z62 d=8 LC", generate_ibm_ising_qasm(chip="eagle127", steps=8, observable_name="Z62", theta="pi4", lightcone_prune=True)[0], [11], 0.05, 0.99, 4, "joint"),
        ("Sycamore 53q K=20 N_D=24 s=2028", generate_sycamore_otoc_qasm(cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2028)[0], [6, 5, 4], 0.05, 0.99, 4, "joint"),
    ]
    if quick:
        t2_specs = t2_specs[:3]
    t2_rows = []
    for label, qasm, caps, prec, conf, thr, cm in t2_specs:
        for cap in caps:
            flags = [
                "--cap", str(cap), "--adaptive", "--opt-sampling",
                "--complete-readouts", cm,
                "--precision", str(prec), "--confidence", str(conf),
                "--threads", str(thr), "--seed", "7",
            ]
            d = run_pbc_json(qasm, "--task2", flags)
            plan_kind = ("tree" if d.get("used_adaptive") else "fixed") if d["status"] == "ok" else None
            row = {
                "circuit": label,
                "input_sha256": d["input_sha256"],
                "n_qubits_original": d["n_qubits_original"],
                "cap": cap,
                "complete_readouts": cm,
                "precision": prec,
                "confidence": conf,
                "threads": thr,
                "seed": 7,
                "flags": flags,
                "status": d["status"],
                "selected_plan": plan_kind,
                "reg_base": d.get("reg_base"),
                "worst_reg": d.get("worst_reg"),
                "live_max": d.get("live_max"),
                "n_compiled": d.get("n_compiled"),
                "l1_norm": d.get("l1_norm"),
                "samples": d.get("samples"),
                "static_samples_ref": d.get("static_samples_ref"),
                "probability": d.get("probability"),
                "expectation_z": d.get("expectation_z"),
                "offline_plan_ms": d.get("offline_plan_ms"),
                "total_wall_s": d.get("total_wall_s"),
                "subproc_wall_ms": d.get("subproc_wall_ms"),
                "error": d.get("stderr") if d["status"] != "ok" else None,
            }
            t2_rows.append(row)
            if d["status"] == "ok":
                print(
                    f"  [3C] {label:32s} cap={cap:2d} plan={plan_kind:5s} "
                    f"live={row['live_max']} L1={row['l1_norm']:.4f} N={row['samples']} "
                    f"p={row['probability']:.5f} wall={row['total_wall_s']:.4f}s",
                    flush=True,
                )
            else:
                print(f"  [3C] {label:32s} cap={cap:2d} STATUS={d['status']}: {d.get('stderr', '')[:120]}", flush=True)

    # 3D: Exact laptop simulations + 8-angle IBM Eagle continuous-angle curves
    laptop_rows = []
    ibm_curves: Dict[str, List[Dict[str, Any]]] = {"Z62_d5": [], "O10_d5": [], "O17_d5": []}
    if not quick:
        laptop_specs = [
            ("IBM Eagle full d=3 (127q)", generate_ibm_ising_qasm(chip="eagle127", steps=3, observable_name="full", theta="pi4", lightcone_prune=False)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "2000", "--threads", "8", "--seed", "7"]),
            ("IBM Heron full d=3 (156q)", generate_ibm_ising_qasm(chip="heron156", steps=3, observable_name="full", theta="pi4", lightcone_prune=False)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "2000", "--threads", "8", "--seed", "7"]),
            ("IBM Eagle full d=5 (127q)", generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="full", theta="pi4", lightcone_prune=False)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "16", "--threads", "4", "--seed", "7"]),
            ("IBM Heron full d=5 (156q)", generate_ibm_ising_qasm(chip="heron156", steps=5, observable_name="full", theta="pi4", lightcone_prune=False)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "16", "--threads", "4", "--seed", "7"]),
            ("QuEra hIQP 48q (Hangleiter2025, 1k, 4T)", generate_hiqp_qasm(variant="hangleiter2025", h_dim=4, hyperdepth=1, ccz_mode="native", seed=2024)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "1000", "--threads", "4", "--seed", "7"]),
            ("QuEra hIQP 48q (Hangleiter2025, 1k, 1T)", generate_hiqp_qasm(variant="hangleiter2025", h_dim=4, hyperdepth=1, ccz_mode="native", seed=2024)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "1000", "--threads", "1", "--seed", "7"]),
            ("Sycamore 53q K=20 N_D=24 (100k, 8T)", generate_sycamore_otoc_qasm(cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2028)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "100000", "--threads", "8", "--seed", "7"]),
            ("Sycamore 53q K=18 N_D=40 (100k, 8T)", generate_sycamore_otoc_qasm(cycles=18, n_nonclifford_u=40, q_b_coord=(4, 7), lightcone_filter=True, seed=2021)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "100000", "--threads", "8", "--seed", "7"]),
            ("Sycamore 53q K=18 N_D=50 (1k, 8T)", generate_sycamore_otoc_qasm(cycles=18, n_nonclifford_u=50, q_b_coord=(4, 7), lightcone_filter=True, seed=2021)[0], ["--mbqc", "--reorder", "--complete-readouts", "joint", "--shots", "1000", "--threads", "8", "--seed", "7"]),
        ]
        for label, qasm, flags in laptop_specs:
            d = run_pbc_json(qasm, "--task1", flags)
            h = d.get("histogram", {})
            c0, c1 = h.get("0", 0), h.get("1", 0)
            ez = round((c0 - c1) / (c0 + c1), 6) if (c0 + c1) > 0 and set(h) <= {"0", "1"} else None
            row = {
                "circuit": label,
                "input_sha256": d["input_sha256"],
                "n_qubits_original": d["n_qubits_original"],
                "n_qubits_post": d["n_qubits_post"],
                "t_count": d.get("t_count"),
                "shots": d.get("shots"),
                "threads": d.get("threads"),
                "live_probe": d.get("live_probe"),
                "sv_max_live": d.get("sv_max_live"),
                "compile_ms": d.get("offline_compile_ms"),
                "shots_wall_s": d.get("shots_wall_s"),
                "total_wall_s": d.get("total_wall_s"),
                "subproc_wall_ms": d.get("subproc_wall_ms"),
                "expectation_z": ez,
                "rus_failures": d.get("rus_failures", 0),
                "flags": flags,
                "status": d["status"],
            }
            laptop_rows.append(row)
            print(
                f"  [3D] {label:42s} W={row['sv_max_live']:2d} "
                f"shots={row['shots_wall_s']:.3f}s total={row['total_wall_s']:.3f}s",
                flush=True,
            )

        # 8-angle IBM Eagle d=5 curves (Z62, O10, O17) with exact 19q SV for Z62
        angles = [
            ("pi/16", math.pi / 16.0, False),
            ("pi/8", math.pi / 8.0, False),
            ("3pi/16", 3.0 * math.pi / 16.0, False),
            ("pi/4", math.pi / 4.0, True),
            ("5pi/16", 5.0 * math.pi / 16.0, False),
            ("3pi/8", 3.0 * math.pi / 8.0, False),
            ("7pi/16", 7.0 * math.pi / 16.0, False),
            ("pi/2-1e-3", math.pi / 2.0 - 1e-3, False),
        ]
        for obs_name, key, nshots in [("Z62", "Z62_d5", 50000), ("O10", "O10_d5", 20000), ("O17", "O17_d5", 20000)]:
            for alabel, aval, is_pi4 in angles:
                if is_pi4:
                    qasm, _ = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name=obs_name, theta="pi4", lightcone_prune=True)
                else:
                    qasm, _ = generate_ibm_continuous_qasm(chip="eagle127", steps=5, obs=obs_name, theta_rad=aval, synth_k=None, lightcone_prune=True)
                flags = ["--mbqc", "--reorder", "--complete-readouts", "joint", "--rus-cap", "25", "--shots", str(nshots), "--threads", "8", "--seed", "7"]
                d = run_pbc_json(qasm, "--task1", flags)
                h = d["histogram"]
                c0, c1 = h.get("0", 0), h.get("1", 0)
                p1 = c1 / (c0 + c1)
                ez = (c0 - c1) / (c0 + c1)
                se = 2.0 * math.sqrt(max(0.0, p1 * (1.0 - p1)) / (c0 + c1))
                entry_c: Dict[str, Any] = {
                    "observable": obs_name,
                    "theta_label": alabel,
                    "theta_rad": round(aval, 8),
                    "shots": nshots,
                    "threads": 8,
                    "seed": 7,
                    "input_sha256": d["input_sha256"],
                    "live_probe": d["live_probe"],
                    "sv_max_live": d["sv_max_live"],
                    "expectation_z": round(ez, 6),
                    "stderr_z": round(se, 6),
                    "rus_failures": d.get("rus_failures", 0),
                    "compile_ms": d["offline_compile_ms"],
                    "shots_wall_s": d["shots_wall_s"],
                    "total_wall_s": d["total_wall_s"],
                    "status": d["status"],
                }
                if obs_name == "Z62":
                    ex = exact_19q_z62(qasm)
                    ex_p1 = 0.5 * (1.0 - ex)
                    ex_se = 2.0 * math.sqrt(max(1e-12, ex_p1 * (1.0 - ex_p1)) / nshots)
                    entry_c["exact_19q_z"] = round(ex, 6)
                    entry_c["z_score"] = round(abs(ez - ex) / ex_se, 3)
                ibm_curves[key].append(entry_c)
            print(
                f"  [3D-curve] {key}: W_peaks={[r['sv_max_live'] for r in ibm_curves[key]]}, "
                f"total_s={sum(r['total_wall_s'] for r in ibm_curves[key]):.2f}s, "
                f"rus_fail={sum(r['rus_failures'] for r in ibm_curves[key])}",
                flush=True,
            )

    save_json(out_dir / "bench_hardware_inspired.json", {
        "meta": host_meta(),
        "description": "Hardware-inspired Task 1, Regime-B wide profiler, Task 2 live-cap, and exact laptop simulation suite",
        "five_t_separation": sep_rows,
        "task1_completion": t1_rows,
        "wide_regime_b": wide_rows,
        "task2_cap": t2_rows,
        "laptop_exact": laptop_rows,
        "ibm_d5_curves": ibm_curves,
    })


# ---------------------------------------------------------------------------
# Section 4: 10-Seed Sycamore Transition (Per-Shot Routed CX & Single Clock)
# ---------------------------------------------------------------------------

def run_section_sycamore(out_dir: Path, quick: bool = False) -> None:
    print("\n=== Section 4: 10-Seed Sycamore-Inspired N_D=20..40 Transition ===", flush=True)
    nd_list = [20, 28] if quick else [20, 24, 28, 32, 36, 40]
    seeds = [2021, 2022] if quick else list(range(2021, 2031))
    summary_rows = []
    per_seed = []

    for nd in nd_list:
        for mode in ("xyz", "joint"):
            w_vals, all2all_cx, routed_cx_ps, shot_ms_vals, age_t2_vals, proxy_vals = [], [], [], [], [], []
            native_2q_ref = None
            n_iswap_ref = None
            n_cz_ref = None
            for s in seeds:
                qasm, meta = generate_sycamore_otoc_qasm(
                    cycles=20, n_nonclifford_u=nd, q_b_coord=(5, 7), lightcone_filter=True, seed=s,
                )
                native_2q_ref = meta["native_2q_gates"]
                n_iswap_ref = meta["n_iswap_total"]
                n_cz_ref = meta["native_2q_gates"] - meta["n_iswap_total"]
                flags = [
                    "--mbqc", "--reorder", "--complete-readouts", mode,
                    "--null-backend", "--profile-latency",
                    "--hw-report", "--target-arch", "sc-heavyhex",
                    "--shots", "10", "--threads", "1", "--seed", "7",
                ]
                d = run_pbc_json(qasm, "--task1", flags)
                if d["status"] != "ok":
                    per_seed.append({"nd": nd, "mode": mode, "seed": s, "status": d["status"]})
                    continue
                lp = d["latency_profile"]
                ns = max(1, int(lp["sessions"]))
                rr = d.get("routed_report", {})
                a2a = lp["parity_cx"] / ns
                rcx = (rr["routed_cx"] / ns) if "routed_cx" in rr else a2a
                w_vals.append(lp["peak_live"])
                all2all_cx.append(a2a)
                routed_cx_ps.append(rcx)
                if rr:
                    shot_ms_vals.append(rr["shot_ms"])
                    age_t2_vals.append(rr["max_age_over_t2"])
                    proxy_vals.append(rr.get("heuristic_survival_proxy", 0.0))
                per_seed.append({
                    "nd": nd, "mode": mode, "seed": s,
                    "input_sha256": d["input_sha256"],
                    "fixed_native_2q": native_2q_ref,
                    "fixed_n_iswap": n_iswap_ref,
                    "fixed_n_cz": n_cz_ref,
                    "sessions": ns,
                    "peak_live": lp["peak_live"],
                    "all_to_all_cx_per_shot": round(a2a, 2),
                    "routed_cx_per_shot": round(rcx, 2),
                    "routed_cx_total": rr.get("routed_cx"),
                    "cx_overhead": round(rcx / max(1e-9, a2a), 4),
                    "sc_shot_ms": rr.get("shot_ms"),
                    "sc_hw_only_shot_ms": rr.get("hw_only_shot_ms"),
                    "sc_mean_age_us": rr.get("mean_age_us"),
                    "sc_max_age_us": rr.get("max_age_us"),
                    "sc_max_age_over_t2": rr.get("max_age_over_t2"),
                    "sc_hw_only_max_age_over_t2": rr.get("hw_only_max_age_over_t2"),
                    "sc_heuristic_survival_proxy": rr.get("heuristic_survival_proxy"),
                    "effective_pivot_policy": rr.get("effective_pivot_policy", d.get("pivot_policy")),
                    "host_ctrl_us": rr.get("host_ctrl_us"),
                    "routing_ctrl_us_mean": rr.get("routing_ctrl_us_mean"),
                    "applied_ctrl_us": rr.get("applied_ctrl_us"),
                    "includes_host_ctrl_latency": rr.get("includes_host_ctrl_latency"),
                    "includes_routing_ctrl_latency": rr.get("includes_routing_ctrl_latency"),
                    "timing_components": rr.get("timing_components"),
                    "status": "ok",
                })
            if w_vals:
                med_a2a = statistics.median(all2all_cx)
                med_rcx = statistics.median(routed_cx_ps)
                srow = {
                    "nd": nd,
                    "mode": mode,
                    "n_seeds": len(w_vals),
                    "fixed_native_2q": native_2q_ref,
                    "fixed_n_iswap": n_iswap_ref,
                    "fixed_n_cz": n_cz_ref,
                    "w_min": min(w_vals),
                    "w_median": statistics.median(w_vals),
                    "w_max": max(w_vals),
                    "all_to_all_cx_median": round(med_a2a, 2),
                    "all_to_all_cx_min": round(min(all2all_cx), 2),
                    "all_to_all_cx_max": round(max(all2all_cx), 2),
                    "routed_cx_per_shot_median": round(med_rcx, 2),
                    "routed_cx_per_shot_min": round(min(routed_cx_ps), 2),
                    "routed_cx_per_shot_max": round(max(routed_cx_ps), 2),
                    "beats_native_2q_all_to_all": med_a2a < native_2q_ref,
                    "beats_native_2q_routed": med_rcx < native_2q_ref,
                    "sc_shot_ms_median": round(statistics.median(shot_ms_vals), 4) if shot_ms_vals else None,
                    "sc_max_age_over_t2_median": round(statistics.median(age_t2_vals), 4) if age_t2_vals else None,
                    "sc_heuristic_survival_proxy_median": round(statistics.median(proxy_vals), 6) if proxy_vals else None,
                    "effective_pivot_policy": per_seed[-1].get("effective_pivot_policy") if per_seed else None,
                    "timing_components": per_seed[-1].get("timing_components") if per_seed else None,
                }
                summary_rows.append(srow)
                print(
                    f"  N_D={nd:2d} [{mode:5s}] W={srow['w_min']}..{srow['w_max']} (med {srow['w_median']:.1f}) | "
                    f"2Q_all2all={srow['all_to_all_cx_median']:.1f} | 2Q_routed={srow['routed_cx_per_shot_median']:.1f} "
                    f"(fixed={native_2q_ref}: {n_iswap_ref} iSWAP + {n_cz_ref} CZ) | "
                    f"SC shot={srow['sc_shot_ms_median']}ms age/T2={srow['sc_max_age_over_t2_median']}",
                    flush=True,
                )

    save_json(out_dir / "bench_sycamore_transition.json", {
        "meta": host_meta(),
        "description": "10-seed Sycamore-inspired 53q OTOC (K=20, N_D=20..40) with per-shot all-to-all & routed 2Q counts under sc-heavyhex default hw-aware pivot policy and unified single-clock hardware + host/routing controller timing",
        "effective_pivot_policy": "hw-aware",
        "includes_host_ctrl_latency": True,
        "includes_routing_ctrl_latency": True,
        "summary": summary_rows,
        "per_seed": per_seed,
    })


# ---------------------------------------------------------------------------
# Section 5: Reproducible Release Feature & Scaling Suite
# ---------------------------------------------------------------------------

def run_section_release_suite(out_dir: Path, quick: bool = False) -> None:
    print("\n=== Section 5: Reproducible Feature & Scaling Suite ===", flush=True)
    repeats = 1 if quick else 5

    # 5A: Multi-thread CPU scaling (median of 5 repeats)
    eagle_full_qasm, _ = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="full", theta="pi4", lightcone_prune=False)
    hiqp48_qasm, _ = generate_hiqp_qasm(variant="hangleiter2025", h_dim=4, hyperdepth=1, ccz_mode="native", seed=2024)
    syc40_qasm, _ = generate_sycamore_otoc_qasm(cycles=18, n_nonclifford_u=40, q_b_coord=(4, 7), lightcone_filter=True, seed=2021)
    ising100_3_qasm = (REPO / "examples/large/tfim1d_100_3.qasm").read_text()
    ising8x8_2_qasm = (REPO / "examples/large/tfim2d_8x8_2.qasm").read_text()

    scaling_specs = [
        ("eagle_full_d5", eagle_full_qasm, 1, [1, 4, 8], ["--mbqc", "--reorder", "--complete-readouts", "joint"]),
        ("harvard_hiqp_48_100", hiqp48_qasm, 100, [1, 4, 8], ["--mbqc", "--reorder", "--complete-readouts", "joint"]),
        ("sycamore_k18_nd40_joint", syc40_qasm, 1000, [1, 4, 8], ["--mbqc", "--reorder", "--complete-readouts", "joint"]),
        ("ising1d_100_3_1k", ising100_3_qasm, 1000, [1, 4, 8], ["--mbqc", "--reorder"]),
    ]
    if not quick:
        scaling_specs.extend([
            ("harvard_hiqp_48_1000", hiqp48_qasm, 1000, [1, 4], ["--mbqc", "--reorder", "--complete-readouts", "joint"]),
            ("ising1d_100_3_10k", ising100_3_qasm, 10000, [1, 4, 8], ["--mbqc", "--reorder"]),
        ])
    else:
        scaling_specs = [(k, q, min(s, 100), [1, 4], fl) for k, q, s, _, fl in scaling_specs[:2]]

    cpu_scaling: Dict[str, Any] = {}
    for key, qasm, shots, thread_list, base_flags in scaling_specs:
        n_rep = 3 if (not quick and key in ("harvard_hiqp_48_1000", "ising1d_100_3_10k")) else repeats
        cpu_scaling[key] = {"input_sha256": sha16(qasm), "shots": shots, "repeats": n_rep, "by_threads": {}}
        for thr in thread_list:
            runs = []
            for rep in range(n_rep):
                flags = base_flags + ["--shots", str(shots), "--threads", str(thr), "--seed", "7"]
                d = run_pbc_json(qasm, "--task1", flags)
                runs.append(d)
            med = {
                "shots": shots,
                "threads": thr,
                "repeats": n_rep,
                "peak_live": runs[0]["sv_max_live"],
                "compile_ms_median": round(statistics.median(r["offline_compile_ms"] for r in runs), 3),
                "shots_wall_s_median": round(statistics.median(r["shots_wall_s"] for r in runs), 6),
                "total_wall_s_median": round(statistics.median(r["total_wall_s"] for r in runs), 6),
                "subproc_wall_s_median": round(statistics.median(r["subproc_wall_ms"] / 1000.0 for r in runs), 6),
                "shots_wall_s_all": [round(r["shots_wall_s"], 6) for r in runs],
                "total_wall_s_all": [round(r["total_wall_s"], 6) for r in runs],
            }
            cpu_scaling[key]["by_threads"][str(thr)] = med
            print(
                f"  [5A scale] {key:26s} {thr}T (med/{n_rep}): W={med['peak_live']:2d} "
                f"compile={med['compile_ms_median']:.1f}ms shots={med['shots_wall_s_median']:.4f}s "
                f"total={med['total_wall_s_median']:.4f}s",
                flush=True,
            )

    # 5B: Pivot-policy & budget Pareto (>=50 shots + SE across 5 independent 10-shot blocks)
    def run_pareto_case(qasm: str, extra_flags: List[str], n_blocks: int, shots_per_block: int) -> Dict[str, Any]:
        cx_blocks, max_age_blocks, p95_age_blocks, layers_blocks = [], [], [], []
        last_lp = None
        for b in range(n_blocks):
            flags = [
                "--mbqc", "--reorder", "--null-backend", "--profile-latency",
                *extra_flags, "--shots", str(shots_per_block), "--threads", "1", "--seed", str(7 + 100 * b),
            ]
            d = run_pbc_json(qasm, "--task1", flags)
            lp = d["latency_profile"]
            last_lp = lp
            ns = max(1, lp["sessions"])
            cx_blocks.append(lp["parity_cx"] / ns)
            max_age_blocks.append(lp["qubit_lifetime_steps"]["max"])
            p95_age_blocks.append(lp["qubit_lifetime_steps"]["p95"])
            layers_blocks.append(lp.get("parallel_readout_layers", 0.0))
        total_shots = n_blocks * shots_per_block
        cx_mean = statistics.mean(cx_blocks)
        cx_se = statistics.stdev(cx_blocks) / math.sqrt(len(cx_blocks)) if len(cx_blocks) > 1 else 0.0
        ma_mean = statistics.mean(max_age_blocks)
        ma_se = statistics.stdev(max_age_blocks) / math.sqrt(len(max_age_blocks)) if len(max_age_blocks) > 1 else 0.0
        assert last_lp is not None
        return {
            "total_shots": total_shots,
            "blocks": n_blocks,
            "shots_per_block": shots_per_block,
            "peak_live": last_lp["peak_live"],
            "reads_per_shot": round(last_lp["read_release"] / max(1, last_lp["sessions"]), 2),
            "fb_reads_per_shot": round(last_lp["feedback_reads"] / max(1, last_lp["sessions"]), 2),
            "frame_reads_per_shot": round(last_lp["frame_only_reads"] / max(1, last_lp["sessions"]), 2),
            "parity_cx_per_shot": round(cx_mean, 2),
            "parity_cx_se": round(cx_se, 2),
            "mean_age": round(last_lp["qubit_lifetime_steps"]["mean"], 3),
            "p95_age": round(statistics.mean(p95_age_blocks), 1),
            "max_age_mean": round(ma_mean, 1),
            "max_age_se": round(ma_se, 1),
            "max_age_worst": max(max_age_blocks),
            "causal_fb_depth_mean": last_lp.get("causal_feedback_depth_mean"),
            "causal_fb_depth_max": last_lp.get("causal_feedback_depth_max"),
            "parallel_layers_mean": round(statistics.mean(layers_blocks), 2),
            "inter_step_p50_us": last_lp["inter_step_ctrl_us"]["p50"],
            "inter_step_p95_us": last_lp["inter_step_ctrl_us"]["p95"],
        }

    nb = 2 if quick else 5
    pareto: Dict[str, Any] = {}
    pareto_specs = [
        ("ising8x8_2", ising8x8_2_qasm, [
            ("newest", ["--pivot-policy", "newest"]),
            ("oldest", ["--pivot-policy", "oldest"]),
            ("weighted_2.0", ["--pivot-policy", "weighted", "--age-weight", "2.0"]),
            ("deadline_40", ["--pivot-policy", "deadline", "--max-age", "40"]),
            ("target_w12_max_age", ["--target-width", "12", "--opt", "max-age", "--pivot-policy", "oldest"]),
        ]),
        ("eagle_full_d5", eagle_full_qasm, [
            ("newest", ["--pivot-policy", "newest"]),
            ("oldest", ["--pivot-policy", "oldest"]),
            ("weighted_2.0", ["--pivot-policy", "weighted", "--age-weight", "2.0"]),
            ("deadline_100", ["--pivot-policy", "deadline", "--max-age", "100"]),
        ]),
    ]
    for cname, qasm, policies in pareto_specs:
        pareto[cname] = {"input_sha256": sha16(qasm), "policies": {}}
        for pname, pflags in policies:
            res = run_pareto_case(qasm, pflags, n_blocks=nb, shots_per_block=10)
            pareto[cname]["policies"][pname] = res
            print(
                f"  [5B pareto] {cname:14s} {pname:18s} ({res['total_shots']}sh): W={res['peak_live']:2d} "
                f"CX={res['parity_cx_per_shot']:.1f}+-{res['parity_cx_se']:.1f} "
                f"maxAge={res['max_age_mean']:.1f}+-{res['max_age_se']:.1f} (worst {res['max_age_worst']:.0f})",
                flush=True,
            )

    # 5C: 4-architecture routing overhead (single-clock + per-shot routed CX)
    routing: Dict[str, Any] = {}
    arch_presets = ["ion-qccd", "neutral-atom", "sc-heavyhex", "ftqc-lattice"]
    routing_specs = [
        ("ising1d_100_3", ising100_3_qasm, 10 if quick else 50),
        ("ising8x8_2", ising8x8_2_qasm, 10 if quick else 50),
        ("eagle_full_d5", eagle_full_qasm, 5 if quick else 20),
    ]
    for cname, qasm, nshots in routing_specs:
        routing[cname] = {"input_sha256": sha16(qasm), "shots": nshots, "architectures": {}}
        for arch in arch_presets:
            flags = [
                "--mbqc", "--reorder", "--null-backend", "--profile-latency",
                "--hw-report", "--target-arch", arch,
                "--shots", str(nshots), "--threads", "1", "--seed", "7",
            ]
            d = run_pbc_json(qasm, "--task1", flags)
            lp = d["latency_profile"]
            ns = max(1, int(lp["sessions"]))
            rr = d["routed_report"]
            routing[cname]["architectures"][arch] = {
                "peak_live": lp["peak_live"],
                "pivot_policy": d.get("pivot_policy"),
                "effective_pivot_policy": rr.get("effective_pivot_policy", d.get("pivot_policy")),
                "topology": rr.get("topology"),
                "sessions": ns,
                "logical_cx_total": rr["all_to_all_cx"],
                "routed_cx_total": rr["routed_cx"],
                "logical_cx_per_shot": round(rr["all_to_all_cx"] / ns, 2),
                "routed_cx_per_shot": round(rr["routed_cx"] / ns, 2),
                "cx_overhead": rr["cx_overhead"],
                "routed_2q_depth_per_shot": round(rr["routed_2q_depth"] / ns, 2),
                "live_bystander_passes_per_shot": round(rr["live_bystander_passes"] / ns, 2),
                "routing_us_per_step": rr["routing_ctrl_us_mean"],
                "host_ctrl_us": rr.get("host_ctrl_us"),
                "applied_ctrl_us": rr.get("applied_ctrl_us"),
                "includes_host_ctrl_latency": rr.get("includes_host_ctrl_latency"),
                "includes_routing_ctrl_latency": rr.get("includes_routing_ctrl_latency"),
                "timing_components": rr.get("timing_components"),
                "mean_age_steps": lp["qubit_lifetime_steps"]["mean"],
                "max_age_steps": lp["qubit_lifetime_steps"]["max"],
                "shot_ms": rr.get("shot_ms"),
                "hw_only_shot_ms": rr.get("hw_only_shot_ms"),
                "mean_age_us": rr.get("mean_age_us"),
                "max_age_us": rr.get("max_age_us"),
                "max_age_over_t2": rr.get("max_age_over_t2"),
                "hw_only_max_age_over_t2": rr.get("hw_only_max_age_over_t2"),
                "heuristic_survival_proxy": rr.get("heuristic_survival_proxy"),
            }
            rec = routing[cname]["architectures"][arch]
            print(
                f"  [5C route] {cname:14s} {arch:13s}: cx_ov={rec['cx_overhead']:.2f}x "
                f"routed_cx/sh={rec['routed_cx_per_shot']:.1f} shot={rec['shot_ms']}ms "
                f"age/T2={rec['max_age_over_t2']} proxy={rec['heuristic_survival_proxy']}",
                flush=True,
            )

    # 5D: demo_adapter 5-platform scorecards (directly backs tab:platforms)
    platforms_demo: Dict[str, Any] = {}
    if DEMO_BIN.exists():
        for cname, cpath, nshots in [
            ("tfim1d_100_3", REPO / "examples/large/tfim1d_100_3.qasm", 20 if quick else 50),
            ("tfim2d_8x8_2", REPO / "examples/large/tfim2d_8x8_2.qasm", 20 if quick else 50),
        ]:
            for pol in ("newest", "oldest"):
                with tempfile.TemporaryDirectory(prefix="pbc-demo-") as td:
                    shutil.copy2(cpath, Path(td) / cpath.name)
                    p = subprocess.run(
                        [str(DEMO_BIN), td + "/", cpath.stem, "--shots", str(nshots), "--pivot-policy", pol],
                        capture_output=True, text=True, check=True,
                    )
                    # Parse table rows from demo_adapter output
                    plat_rows = []
                    for ln in p.stdout.splitlines():
                        m = re.match(
                            r"^(.+?)\s{2,}([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$",
                            ln,
                        )
                        if m and not m.group(1).startswith("---"):
                            plat_rows.append({
                                "platform": m.group(1).strip(),
                                "shot_ms": float(m.group(2)),
                                "hw_only_shot_ms": float(m.group(3)),
                                "mean_age_us": float(m.group(4)),
                                "max_age_us": float(m.group(5)),
                                "max_age_over_t2": float(m.group(6)),
                            })
                    clean_stdout = p.stdout.replace(td + "/", "").replace(os.path.realpath(td) + "/", "")
                    platforms_demo[f"{cname}_{pol}"] = {
                        "circuit": str(cpath.relative_to(REPO)),
                        "input_sha256": sha256_file(cpath)[:16],
                        "shots": nshots,
                        "pivot_policy": pol,
                        "platforms": plat_rows,
                        "raw_stdout": clean_stdout,
                    }
                    print(f"  [5D demo_adapter] {cname} ({pol}): {len(plat_rows)} platform rows parsed", flush=True)

    # 5E: Task 2 extensions (shipped examples/tfim6.qasm QWC batch + --hw-virt)
    tfim6_qasm = (REPO / "examples/tfim6.qasm").read_text()
    tfim6_obs = (REPO / "examples/observables_tfim6.txt").read_text()
    qwc_res = run_pbc_json(
        tfim6_qasm, "--task2",
        ["--cap", "2", "--adaptive", "--opt-sampling", "--precision", "0.05", "--confidence", "0.99", "--threads", "1", "--seed", "7"],
        obs_text=tfim6_obs,
    )
    print(
        f"  [5E QWC] tfim6 (15 terms, cap=2): groups={qwc_res.get('n_groups')} "
        f"compiled={qwc_res.get('n_compiled')} shots={qwc_res.get('total_shots')} "
        f"H={qwc_res.get('weighted_sum'):.4f}+-{qwc_res.get('weighted_stderr'):.4f} "
        f"wall={qwc_res.get('total_wall_s', 0)*1000:.2f}ms",
        flush=True,
    )

    ising6_qasm = (REPO / "tests/cap/e2e_ising6x3.qasm").read_text()
    hw_virt_rows: Dict[str, Any] = {}
    for k in (0, 1, 2):
        d = run_pbc_json(
            ising6_qasm, "--task2",
            ["--cap", "10", "--adaptive", "--opt-sampling", "--target-arch", "sc-heavyhex",
             "--hw-virt", "--w-cx", "0.8", "--w-age", "0.5", "--w-fb", "1.0",
             "--over-cap", str(k), "--over-cap-l1", "2.5",
             "--precision", "0.05", "--confidence", "0.99", "--threads", "1", "--seed", "7"],
        )
        hw_virt_rows[str(k)] = {
            "over_cap": k,
            "cap": 10,
            "reg_base": d.get("reg_base"),
            "live_max": d.get("live_max"),
            "over_cap_virtualized": d.get("over_cap_virtualized"),
            "l1_norm": d.get("l1_norm"),
            "hw_cost_before": d.get("hw_cost_before"),
            "hw_cost_after": d.get("hw_cost_after"),
            "samples": d.get("samples"),
            "probability": d.get("probability"),
            "total_wall_s": d.get("total_wall_s"),
        }
        print(
            f"  [5E hw-virt] e2e_ising6x3 k={k}: reg_base={d.get('reg_base')} over_cap={d.get('over_cap_virtualized')} "
            f"L1={d.get('l1_norm')} cost={d.get('hw_cost_before')}->{d.get('hw_cost_after')} N={d.get('samples')}",
            flush=True,
        )

    # 5F: Noisy Helios closed-loop trajectories + blast-radius + REM on Eagle Z62 d=5
    z62_qasm, _ = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="Z62", theta="pi4", lightcone_prune=True)
    exact_z62 = exact_19q_z62(z62_qasm)
    noisy_shots = 2000 if quick else 50000
    blast_shots = 1000 if quick else 10000
    helios_flags = ["--noisy-backend", "--noise-preset", "helios"]
    helios_rows: Dict[str, Any] = {}
    for cm in ("off", "xyz", "joint"):
        flags = [
            "--mbqc", "--reorder", "--complete-readouts", cm, *helios_flags,
            "--shots", str(noisy_shots), "--threads", "1", "--seed", "7",
        ]
        d = run_pbc_json(z62_qasm, "--task1", flags)
        h = d["histogram"]
        c0, c1 = h.get("0", 0), h.get("1", 0)
        p1 = c1 / (c0 + c1)
        ez = (c0 - c1) / (c0 + c1)
        se = 2.0 * math.sqrt(max(0.0, p1 * (1.0 - p1)) / (c0 + c1))
        nr = d["noisy_report"]
        ns = max(1, nr["sessions"])
        helios_rows[cm] = {
            "shots": noisy_shots,
            "peak_live": nr["peak_live"],
            "noisy_exp_z": round(ez, 6),
            "noisy_stderr": round(se, 6),
            "retention_vs_exact_19q": round(ez / exact_z62, 5),
            "parity_cx_per_shot": round(nr["cx"] / ns, 2),
            "reads_per_shot": round(nr["reads"] / ns, 2),
            "fb_reads_per_shot": round(nr["fb_reads"] / ns, 2),
            "noisy_flips": nr["noisy_flips"],
            "depol_2q_hits": nr["depol_2q_hits"],
            "t2_hits": nr["t2_hits"],
            "proj_faults": nr["proj_faults"],
            "total_wall_s": d["total_wall_s"],
            "raw_noisy": nr,
        }
        print(
            f"  [5F Helios {noisy_shots}] Z62 [{cm:5s}]: W={nr['peak_live']:2d} <Z>={ez:.5f}+-{se:.5f} "
            f"ret={ez/exact_z62:.4f} (exact={exact_z62:.6f}) CX/sh={nr['cx']/ns:.2f}",
            flush=True,
        )

    blast_rows: Dict[str, Any] = {}
    for cm in ("xyz", "joint"):
        flags = [
            "--mbqc", "--reorder", "--complete-readouts", cm, *helios_flags,
            "--blast-radius", "--mitigate", "rem",
            "--shots", str(blast_shots), "--threads", "1", "--seed", "7",
        ]
        d = run_pbc_json(z62_qasm, "--task1", flags)
        h = d["histogram"]
        c0, c1 = h.get("0", 0), h.get("1", 0)
        ez = (c0 - c1) / (c0 + c1)
        blast_rows[cm] = {
            "shots": blast_shots,
            "noisy_exp_z": round(ez, 6),
            "blast_radius": d.get("blast_radius"),
            "mitigation": d.get("mitigation"),
            "noisy_report": d.get("noisy_report"),
        }
        mit = d.get("mitigation", {})
        print(
            f"  [5F Blast+REM {blast_shots}] Z62 [{cm:5s}]: noisy={ez:.5f} -> "
            f"REM={mit.get('mitigated_exp_z')} (scale={mit.get('scale_factor')}, active_frame={mit.get('active_frame_reads')})",
            flush=True,
        )

    save_json(out_dir / "bench_release_suite.json", {
        "meta": host_meta(),
        "description": "Fully reproducible v1.0.0 CPU scaling, Pareto, routing, platform demo, QWC batch, hw-virt, and noisy Helios suite",
        "cpu_scaling": cpu_scaling,
        "pareto": pareto,
        "routing": routing,
        "platforms_demo": platforms_demo,
        "task2": {
            "qwc_tfim6_15terms_cap2": qwc_res,
            "hw_virt_ising6x3_cap10": hw_virt_rows,
        },
        "noise_and_blast": {
            "exact_19q_exp_z": round(exact_z62, 6),
            "eagle_z62_helios": helios_rows,
            "blast_and_rem": blast_rows,
        },
    })


# ---------------------------------------------------------------------------
# Section 6: Live External-Tool Comparisons (Qiskit Aer and Clifft)
# ---------------------------------------------------------------------------

def detect_python_with(module_expr: str, explicit: Optional[str] = None, env_var: Optional[str] = None) -> Optional[str]:
    cands = [explicit] if explicit else [
        os.environ.get(env_var) if env_var else None,
        sys.executable,
        str(REPO.parents[1] / ".venv_extbench" / "bin" / "python"),
        str(REPO.parents[1] / ".venv_pacts" / "bin" / "python"),
    ]
    for c in cands:
        if not c or not os.path.exists(c):
            continue
        p = subprocess.run([c, "-c", module_expr], capture_output=True)
        if p.returncode == 0:
            return c
    return None


def detect_aer_python(explicit: Optional[str] = None) -> Optional[str]:
    return detect_python_with("import qiskit, qiskit_aer", explicit=explicit, env_var="PBC_AER_PYTHON")


def qasm2_to_stim(qasm: str) -> str:
    """Convert Clifford+T OpenQASM 2.0 (with terminal measurements) to Stim format for Clifft."""
    gate_map = {
        "h": "H", "s": "S", "sdg": "S_DAG", "x": "X", "y": "Y", "z": "Z",
        "t": "T", "tdg": "T_DAG", "cx": "CX", "cz": "CZ",
    }
    lines: List[str] = []
    meas: List[str] = []
    for raw in qasm.splitlines():
        raw = raw.split("//")[0].strip()
        if not raw:
            continue
        for stmt in raw.split(";"):
            stmt = stmt.strip()
            if not stmt or stmt.startswith(("OPENQASM", "include", "qreg", "creg", "barrier")):
                continue
            m = re.match(r"^measure\s+\w+\[(\d+)\]", stmt)
            if m:
                meas.append(m.group(1))
                continue
            m = re.match(r"^([a-zA-Z0-9_]+)\s+\w+\[(\d+)\](?:\s*,\s*\w+\[(\d+)\])?$", stmt)
            if m:
                g = m.group(1).lower()
                if g not in gate_map:
                    raise ValueError(f"Unsupported gate for Stim/Clifft: {stmt}")
                if m.group(3) is not None:
                    lines.append(f"{gate_map[g]} {m.group(2)} {m.group(3)}")
                else:
                    lines.append(f"{gate_map[g]} {m.group(2)}")
                continue
            raise ValueError(f"Unrecognized QASM statement for Stim/Clifft: {stmt}")
    if meas:
        lines.append("M " + " ".join(meas))
    return "\n".join(lines) + "\n"


def run_clifft_method(ext_py: str, qasm: str, shots: int, timeout_s: float = 60.0) -> Dict[str, Any]:
    stim_txt = qasm2_to_stim(qasm)
    code = (
        "import clifft, json, sys, time\n"
        "stim_txt = open(sys.argv[1]).read()\n"
        "shots = int(sys.argv[2])\n"
        "t0 = time.perf_counter()\n"
        "prog = clifft.compile(stim_txt)\n"
        "t1 = time.perf_counter()\n"
        "res = clifft.sample(prog, shots=shots, seed=7, threads=1)\n"
        "t2 = time.perf_counter()\n"
        "print(json.dumps({\n"
        "  'status': 'ok',\n"
        "  'compile_ms': round((t1 - t0) * 1000.0, 2),\n"
        "  'sample_ms': round((t2 - t1) * 1000.0, 2),\n"
        "  'total_ms': round((t2 - t0) * 1000.0, 2),\n"
        "  'active_width_max': int(prog.peak_active_width),\n"
        "  'n_shots': shots,\n"
        "}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="pbc-clifft-") as td:
        sf = Path(td) / "circ.stim"
        sf.write_text(stim_txt)
        t0 = time.perf_counter()
        try:
            p = subprocess.run([ext_py, "-B", "-c", code, str(sf), str(shots)], capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "timeout_s": timeout_s, "wall_ms": round(timeout_s * 1000.0, 1)}
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if p.returncode != 0:
            err = (p.stderr or p.stdout).strip()[-300:]
            st = "measured_oom" if ("bad_alloc" in err or "MemoryError" in err or "memory" in err.lower()) else "error"
            return {"status": st, "error": err, "wall_ms": wall_ms}
        d = json.loads(p.stdout.strip().splitlines()[-1])
        d["wall_ms"] = wall_ms
        return d


def run_aer_method(aer_py: str, qasm: str, method: str, shots: int, timeout_s: float = 60.0) -> Dict[str, Any]:
    n = count_qasm_original_qubits(qasm)
    if method == "statevector" and n >= 30:
        vec_gib = (1 << n) * 16 // (1024**3)
        return {
            "status": "policy_excluded",
            "reason": f"excluded by n>=30 policy ({vec_gib} GiB dense 2^{n} complex128 vector plus Aer workspace)",
            "n_qubits": n,
        }
    code = (
        "import json, sys, time\n"
        "from qiskit import QuantumCircuit, transpile\n"
        "from qiskit_aer import AerSimulator\n"
        "qasm = open(sys.argv[1]).read()\n"
        "method = sys.argv[2]\n"
        "shots = int(sys.argv[3])\n"
        "qc = QuantumCircuit.from_qasm_str(qasm)\n"
        "sim = AerSimulator(method=method, max_parallel_threads=1, max_parallel_experiments=1, max_parallel_shots=1)\n"
        "t0 = time.perf_counter()\n"
        "tqc = transpile(qc, sim, optimization_level=0)\n"
        "t_tr = (time.perf_counter() - t0) * 1000.0\n"
        "t1 = time.perf_counter()\n"
        "res = sim.run(tqc, shots=shots, seed_simulator=7).result()\n"
        "t_run = (time.perf_counter() - t1) * 1000.0\n"
        "counts = res.get_counts()\n"
        "print(json.dumps({'ok': True, 'n_qubits': qc.num_qubits, 'transpile_ms': round(t_tr, 3), 'run_ms': round(t_run, 3), 'total_ms': round(t_tr+t_run, 3), 'unique_outcomes': len(counts)}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="pbc-aer-") as td:
        qf = Path(td) / "circ.qasm"
        qf.write_text(qasm)
        t0 = time.perf_counter()
        try:
            p = subprocess.run([aer_py, "-B", "-c", code, str(qf), method, str(shots)], capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "timeout_s": timeout_s, "n_qubits": n}
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if p.returncode != 0:
            err = (p.stderr or p.stdout).strip()[-300:]
            st = "measured_oom" if ("Insufficient memory" in err or "bad_alloc" in err) else "error"
            return {"status": st, "error": err, "wall_ms": wall_ms, "n_qubits": n}
        d = json.loads(p.stdout.strip().splitlines()[-1])
        d["status"] = "ok"
        d["wall_ms"] = wall_ms
        return d


def run_section_external(
    out_dir: Path,
    aer_python: Optional[str] = None,
    ext_python: Optional[str] = None,
    quick: bool = False,
) -> None:
    print("\n=== Section 6: Live External-Tool Comparisons (Aer and Clifft) ===", flush=True)
    aer_py = detect_aer_python(aer_python)
    aer_ver = cmd_out([aer_py, "-c", "import qiskit, qiskit_aer; print(qiskit.__version__, qiskit_aer.__version__)"]) if aer_py else "not_installed"
    clifft_py = detect_python_with("import clifft", explicit=ext_python, env_var="PBC_EXT_PYTHON")
    clifft_ver = cmd_out([clifft_py, "-c", "import clifft; print(clifft.version())"]) if clifft_py else "not_installed"

    # Shared circuit corpus
    q_toy2 = (REPO / "circuits/ToyExample2/Toy2-input.qasm").read_text()
    q_chain4 = (REPO / "examples/paper/chain_layers.qasm").read_text()
    q_toff0 = (REPO / "circuits/ToyExample3/Toffoli0.qasm").read_text()
    q_grover = (REPO / "circuits/bench/grover/grover_3_7t.qasm").read_text()
    q_rqc10 = gen_rqc_5x5(10, 5)
    q_rqc16 = gen_rqc_5x5(16, 5)
    q_heis12 = gen_heis1d(12, 1)
    q_ising24 = gen_tfim1d(24, 2)
    q_ising100 = (REPO / "examples/large/tfim1d_100_3.qasm").read_text()
    q_eagle_z62 = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="Z62", theta="pi4", lightcone_prune=True)[0]
    q_eagle_o10 = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O10", theta="pi4", lightcone_prune=True)[0]
    q_eagle_o17 = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O17", theta="pi4", lightcone_prune=True)[0]
    q_eagle_full = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="full", theta="pi4", lightcone_prune=False)[0]
    q_syc_k20_24 = generate_sycamore_otoc_qasm(cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2028)[0]
    q_syc_k18_40 = generate_sycamore_otoc_qasm(cycles=18, n_nonclifford_u=40, q_b_coord=(4, 7), lightcone_filter=True, seed=2021)[0]
    q_syc_k18_50 = generate_sycamore_otoc_qasm(cycles=18, n_nonclifford_u=50, q_b_coord=(4, 7), lightcone_filter=True, seed=2021)[0]
    q_hiqp_native = generate_hiqp_qasm(variant="hangleiter2025", h_dim=4, hyperdepth=1, ccz_mode="native", seed=2024)[0]
    q_hiqp_tsynth = generate_hiqp_qasm(variant="hangleiter2025", h_dim=4, hyperdepth=1, ccz_mode="tsynth", seed=2024)[0]

    def pbc_summary(qasm: str, cm: str, shots: int, timeout_s: float = 60.0) -> Dict[str, Any]:
        pbc_flags = ["--mbqc", "--reorder", "--complete-readouts", cm, "--shots", str(shots), "--threads", "1", "--seed", "7"]
        d = run_pbc_json(qasm, "--task1", pbc_flags, timeout_s=timeout_s)
        return {
            "status": d["status"],
            "complete_readouts": cm,
            "w_peak": d.get("sv_max_live"),
            "t_out": d.get("t_count"),
            "num_measured": d.get("num_measured"),
            "compile_ms": d.get("offline_compile_ms"),
            "shots_ms": round(d["shots_wall_s"] * 1000.0, 3) if "shots_wall_s" in d else None,
            "total_ms": round(d["total_wall_s"] * 1000.0, 3) if "total_wall_s" in d else None,
            "subproc_wall_ms": d.get("subproc_wall_ms"),
        }

    # 1. Live Qiskit Aer comparison
    aer_rows = []
    if aer_py:
        print(f"  Running live Qiskit Aer comparison ({aer_ver})...", flush=True)
        aer_circuits = [
            ("Toy2 (2q, 2T)", q_toy2, "off"),
            ("Chain4 (4q, 7T)", q_chain4, "off"),
            ("Toffoli0 (3q, 7T)", q_toff0, "off"),
            ("Grover (3q, 28T)", q_grover, "off"),
            ("RQC 5x5 (25q, 10T)", q_rqc10, "off"),
            ("RQC 5x5 (25q, 16T)", q_rqc16, "off"),
            ("Heis-1D (12q, 33T)", q_heis12, "off"),
            ("Ising-1D (24q, 94T)", q_ising24, "off"),
            ("Ising-1D (100q, 597T)", q_ising100, "off"),
            ("IBM Eagle Z62 d=5 (19q LC, 44T)", q_eagle_z62, "joint"),
            ("IBM Eagle O10 d=5 (30q LC, 105T)", q_eagle_o10, "joint"),
            ("IBM Eagle O17 d=5 (59q LC, 200T)", q_eagle_o17, "joint"),
            ("Sycamore 53q OTOC (K20, nd24)", q_syc_k20_24, "joint"),
            ("Sycamore 53q OTOC (K18, nd40)", q_syc_k18_40, "joint"),
        ]
        if quick:
            aer_circuits = aer_circuits[:4]
        shots = 100 if quick else 1000
        for label, qasm, cm in aer_circuits:
            pbc_s = pbc_summary(qasm, cm, shots, timeout_s=60.0)
            sv_d = run_aer_method(aer_py, qasm, "statevector", shots, timeout_s=60.0)
            es_d = run_aer_method(aer_py, qasm, "extended_stabilizer", shots, timeout_s=60.0)
            mps_d = run_aer_method(aer_py, qasm, "matrix_product_state", shots, timeout_s=60.0)
            aer_rows.append({
                "circuit": label,
                "input_sha256": sha16(qasm),
                "n_qubits_original": count_qasm_original_qubits(qasm),
                "shots": shots,
                "pbc_minmem": pbc_s,
                "aer_statevector": sv_d,
                "aer_extended_stabilizer": es_d,
                "aer_mps": mps_d,
            })
            print(
                f"  [6-Aer] {label:34s} | PBC={pbc_s.get('total_ms') or 0:6.1f}ms (W={pbc_s.get('w_peak')}) | "
                f"SV={sv_d.get('run_ms', sv_d['status'])} | ES={es_d.get('run_ms', es_d['status'])} | MPS={mps_d.get('run_ms', mps_d['status'])}",
                flush=True,
            )

    # 2. Live Clifft comparison
    clifft_rows = []
    if clifft_py:
        print(f"  Running live Clifft comparison ({clifft_ver})...", flush=True)
        clifft_circuits = [
            ("Chain4 (4q, 7T)", q_chain4, q_chain4, "off", 1000),
            ("Heis-1D (12q, 33T)", q_heis12, q_heis12, "off", 1000),
            ("Eagle Z62 d=5 (19q LC, 44T)", q_eagle_z62, q_eagle_z62, "joint", 1000),
            ("Ising-1D (24q, 94T)", q_ising24, q_ising24, "off", 1000),
            ("RQC 5x5 (25q, 10T)", q_rqc10, q_rqc10, "off", 1000),
            ("RQC 5x5 (25q, 16T)", q_rqc16, q_rqc16, "off", 1000),
            ("Eagle O10 d=5 (30q LC, 105T)", q_eagle_o10, q_eagle_o10, "joint", 1000),
            ("Harvard hIQP 48q (in-block CX)", q_hiqp_native, q_hiqp_tsynth, "joint", 1000),
            ("Sycamore K20/nd24 (53q, 96T)", q_syc_k20_24, q_syc_k20_24, "joint", 1000),
            ("Sycamore K18/nd40 (53q, 160T)", q_syc_k18_40, q_syc_k18_40, "joint", 1000),
            ("Sycamore K18/nd50 (53q, 200T)", q_syc_k18_50, q_syc_k18_50, "joint", 1000),
            ("Eagle O17 d=5 (59q LC, 200T)", q_eagle_o17, q_eagle_o17, "joint", 1000),
            ("Ising-1D (100q, 597T)", q_ising100, q_ising100, "off", 1000),
            ("Eagle full d=5 (127q, 635T, 1sh)", q_eagle_full, q_eagle_full, "joint", 1),
        ]
        if quick:
            clifft_circuits = clifft_circuits[:3]
        for label, q_pbc, q_cf, cm, shots in clifft_circuits:
            s_use = min(shots, 100) if quick else shots
            pbc_s = pbc_summary(q_pbc, cm, s_use, timeout_s=60.0)
            cf_d = run_clifft_method(clifft_py, q_cf, s_use, timeout_s=60.0)
            clifft_rows.append({
                "circuit": label,
                "input_sha256": sha16(q_pbc),
                "shots": s_use,
                "pbc_minmem": pbc_s,
                "clifft": cf_d,
            })
            print(
                f"  [6-Clifft] {label:34s} | PBC={pbc_s.get('total_ms') or 0:7.1f}ms (W={pbc_s.get('w_peak')}) | "
                f"Clifft={cf_d.get('total_ms', cf_d['status'])} (r={cf_d.get('active_width_max')}, wall={cf_d.get('wall_ms')})",
                flush=True,
            )

    save_json(out_dir / "bench_external_audit.json", {
        "meta": host_meta(),
        "versions": {
            "qiskit_aer": aer_ver,
            "clifft": clifft_ver,
        },
        "aer_live": aer_rows,
        "clifft_live": clifft_rows,
    })


def collect_wide_regime_b(quick: bool = False) -> List[Dict[str, Any]]:
    if quick:
        return []
    wide_rows: List[Dict[str, Any]] = []
    wide_specs = [
        ("IBM Eagle Z62 d=20 LC", *generate_ibm_ising_qasm(chip="eagle127", steps=20, observable_name="Z62", theta="pi4", lightcone_prune=True), 1, ["xyz", "joint"]),
        ("IBM Heron full d=8 (156q)", *generate_ibm_ising_qasm(chip="heron156", steps=8, observable_name="full", theta="pi4", lightcone_prune=False), 1, ["joint"]),
        ("QuEra hIQP 48q d_h=2 (Hangleiter2025)", *generate_hiqp_qasm(variant="hangleiter2025", h_dim=4, hyperdepth=2, ccz_mode="native", seed=2024), 3, ["joint"]),
    ]
    for label, qasm, meta, bsize, modes in wide_specs:
        entry_w: Dict[str, Any] = {
            "circuit": label,
            "input_sha256": sha16(qasm),
            "n_qubits_original": count_qasm_original_qubits(qasm),
            "magic_in_qasm": count_qasm_magic_in(qasm),
            "generator_meta": meta,
            "block_size": bsize,
        }
        for cm in modes:
            print(f"  [3B-wide] {label} [{cm}]...", flush=True)
            if cm == "joint":
                flags = [
                    "--mbqc", "--reorder", "--complete-readouts", cm,
                    "--null-backend", "--profile-latency", "--pivot-policy", "oldest",
                    "--shots", "10", "--threads", "1", "--seed", "7",
                ]
                d = run_pbc_json(qasm, "--task1", flags, timeout_s=600)
                if d.get("status") != "ok":
                    raise RuntimeError(f"Native --null-backend failed on {label} [{cm}]: {d}")
                lp = d["latency_profile"]
                ns = max(1, int(lp["sessions"]))
                entry_w[cm] = {
                    "backend": "null-controller",
                    "w_peak_pbc": lp["peak_live"],
                    "t_count": d.get("magic_out", lp.get("prepared_qubits", 0) // ns),
                    "shots_replayed": ns,
                    "compile_ms": lp.get("offline_compile_ms", d.get("compile_ms")),
                    "shots_wall_s": d.get("shots_wall_s"),
                    "total_wall_s": d.get("total_wall_s"),
                    "parity_cx_mean": round(lp["parity_cx"] / ns, 2),
                    "age_mean": round(lp["qubit_lifetime_steps"]["mean"], 2),
                    "age_max": lp["qubit_lifetime_steps"]["max"],
                    "inter_step_p50_us": round(lp["inter_step_ctrl_us"]["p50"], 3),
                    "flags": flags,
                    "synthetic": True,
                }
                w = entry_w[cm]
                print(
                    f"    -> [native null] w_peak={w['w_peak_pbc']} m_out={w['t_count']} "
                    f"cx={w['parity_cx_mean']} max_age={w['age_max']} compile_ms={w['compile_ms']}",
                    flush=True,
                )
            else:
                with tempfile.TemporaryDirectory(prefix="pbc-wide-") as td:
                    qp = Path(td) / "circ.qasm"
                    qp.write_text(qasm)
                    wp = profile_wide_circuit(
                        qp, extra_flags=["--reorder", "--complete-readouts", cm],
                        block_size=bsize, shots=10, seed=7, timeout_s=600,
                    )
                    wp["backend"] = "wide_profiler"
                    entry_w[cm] = wp
                    print(
                        f"    -> [wide_profiler] w_peak={wp['w_peak_pbc']} t_out={wp['t_count']} "
                        f"oldest_cx={wp['oldest']['parity_cx_mean']} max_age={wp['oldest']['age_max']}",
                        flush=True,
                    )
        wide_rows.append(entry_w)
    return wide_rows


def run_section_wide(out_dir: Path, quick: bool = False) -> None:
    print("\n=== Section 3B-wide: Native --null-backend Wide Regime-B Profiles ===", flush=True)
    wide_rows = collect_wide_regime_b(quick=quick)
    target = out_dir / "bench_hardware_inspired.json"
    if target.exists():
        data = json.loads(target.read_text())
        data["meta"] = host_meta()
        data["wide_regime_b"] = wide_rows
        save_json(target, data)
    else:
        save_json(target, {
            "meta": host_meta(),
            "description": "Wide Regime-B profiles (native --null-backend for W<=63; wide_profiler.py for W>63)",
            "wide_regime_b": wide_rows,
        })


def run_section_boundaries(out_dir: Path, quick: bool = False) -> None:
    print("\n=== Section 6: Continuous-Angle RUS Structural Boundaries ===", flush=True)
    willow_rows: List[Dict[str, Any]] = []
    willow_specs = [(6, (2, 2)), (8, (3, 3))]
    for cycles, qb_coord in willow_specs:
        for phi in (0.35, 0.0):
            qasm, meta = generate_willow_otoc_qasm(
                grid_shape=(8, 8), cycles=cycles, order_k=1, phi=phi,
                synth_k=None, seed=2025, q_b_coord=qb_coord,
            )
            lc_qasm, lc_circ = prune_backward_lightcone(parse_qasm(qasm))
            flags = [
                "--mbqc", "--reorder", "--complete-readouts", "z", "--rus-cap", "20",
                "--null-backend", "--profile-latency", "--pivot-policy", "oldest",
                "--shots", "10", "--threads", "1", "--seed", "7",
            ]
            d = run_pbc_json(lc_qasm, "--task1", flags, timeout_s=120)
            if d.get("status") != "ok":
                raise RuntimeError(f"Willow c={cycles} phi={phi} failed: {d}")
            lp = d["latency_profile"]
            ns = max(1, int(lp["sessions"]))
            row = {
                "name": f"willow_8x8_c{cycles}_o1_phi{int(round(phi * 100)):03d}_rus",
                "cycles_u": cycles,
                "phi": phi,
                "q_b_coord": list(qb_coord),
                "orig_n": meta["n_qubits"],
                "lc_n": lc_circ.n_qubits,
                "input_sha256": d["input_sha256"],
                "peak_live": lp["peak_live"],
                "prepared_per_shot": round(lp["prepared_qubits"] / ns, 2),
                "parity_cx_per_shot": round(lp["parity_cx"] / ns, 2),
                "rus_failures": d.get("rus_failures", 0),
                "compile_ms": lp.get("offline_compile_ms", d.get("compile_ms")),
                "total_wall_s": d.get("total_wall_s"),
                "flags": flags,
                "synthetic": True,
            }
            willow_rows.append(row)
            print(
                f"  [Willow] c={cycles} phi={phi:.2f} lc_n={row['lc_n']} "
                f"W={row['peak_live']} rus_fail={row['rus_failures']} compile={row['compile_ms']}ms",
                flush=True,
            )

    helios_rows: List[Dict[str, Any]] = []
    layers_list = (1, 2) if quick else (1, 2, 3, 4, 6)
    for layers in layers_list:
        for mode_label, synth_k in (("clifford_t_k1", 1), ("native_rus", None)):
            qasm, meta = generate_helios_rcs_qasm(
                n_qubits=98, layers=layers, synth_k=synth_k, seed=2025,
            )
            modes_to_run = [("reorder", "--reorder")]
            if layers == 6:
                modes_to_run.append(("two_sided_no_reorder", "--two-sided"))
            for sched_label, sched_flag in modes_to_run:
                flags = [
                    "--mbqc", sched_flag, "--complete-readouts", "off", "--rus-cap", "20",
                    "--dummy", "--shots", "5", "--threads", "1", "--seed", "7",
                ]
                d = run_pbc_json(qasm, "--task1", flags, timeout_s=120)
                if d.get("status") != "ok":
                    raise RuntimeError(f"Helios l={layers} {mode_label} {sched_label} failed: {d}")
                row = {
                    "name": f"helios98_l{layers}_{mode_label}_{sched_label}",
                    "n_qubits": 98,
                    "layers": layers,
                    "gate_mode": mode_label,
                    "synth_k": synth_k,
                    "schedule": sched_label,
                    "input_sha256": d["input_sha256"],
                    "peak_live": d.get("live_probe"),
                    "magic_in": d.get("magic_in"),
                    "magic_out": d.get("magic_out"),
                    "compile_ms": d.get("compile_ms"),
                    "total_wall_s": d.get("total_wall_s"),
                    "flags": flags,
                    "synthetic": True,
                }
                helios_rows.append(row)
                print(
                    f"  [Helios] l={layers} {mode_label:12s} {sched_label:20s} "
                    f"W={row['peak_live']} compile={row['compile_ms']}ms",
                    flush=True,
                )

    save_json(out_dir / "bench_continuous_boundaries.json", {
        "meta": host_meta(),
        "description": "Continuous-angle RUS structural boundary checks: Willow-inspired 64q (8x8) OTOC and Quantinuum-inspired 98q Haar-1Q RCS",
        "willow_64q_otoc": willow_rows,
        "quantinuum_98q_rcs": helios_rows,
    })


def _single_meas_qasm(qasm_text: str, qubit_idx: int) -> str:
    """Replace all `measure` statements with a single readout on `q[qubit_idx]`."""
    out = [ln for ln in qasm_text.splitlines() if not ln.strip().startswith("measure ")]
    out.append(f"measure q[{qubit_idx}] -> c[0];")
    return "\n".join(out) + "\n"


def _exp_o_from_hist(d: Dict[str, Any]) -> Optional[float]:
    hist = d.get("histogram")
    if not isinstance(hist, dict):
        return None
    n0 = int(hist.get("0", 0))
    n1 = int(hist.get("1", 0))
    tot = n0 + n1
    if tot <= 0:
        return None
    return (n0 - n1) / tot


def _two_sample_z(p1: Optional[float], n1: int, p2: Optional[float], n2: int) -> Optional[float]:
    if p1 is None or p2 is None or n1 <= 0 or n2 <= 0:
        return None
    p_pool = max(0.0, min(1.0, (p1 * n1 + p2 * n2) / (n1 + n2)))
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se <= 0.0:
        return 0.0 if abs(p1 - p2) < 1e-12 else None
    return round((p1 - p2) / se, 3)


def _two_sample_z_t2(
    p1: Optional[float], l1_1: Optional[float], n1: int,
    p2: Optional[float], l1_2: Optional[float], n2: int,
) -> Optional[float]:
    """Conservative z-score for signed quasiprobability estimates:
    Var(p_hat) <= L1^2 / (4 N) for each sampled arm, and 0 for an exact zero-shot arm (N=0, L1=0)."""
    if p1 is None or p2 is None or l1_1 is None or l1_2 is None:
        return None
    if n1 < 0 or n2 < 0:
        return None
    if n1 == 0 and l1_1 != 0.0:
        return None
    if n2 == 0 and l1_2 != 0.0:
        return None
    se1 = 0.0 if n1 == 0 else l1_1 / (2.0 * math.sqrt(n1))
    se2 = 0.0 if n2 == 0 else l1_2 / (2.0 * math.sqrt(n2))
    se = math.hypot(se1, se2)
    if se <= 0.0:
        return 0.0 if abs(p1 - p2) < 1e-12 else None
    return round((p1 - p2) / se, 3)


def run_section_readout_only_m1(out_dir: Path, quick: bool = False) -> None:
    print("\n=== Section 8: Opt-in --readout-only-m1 (Task 1 & Task 2 --cap) ===", flush=True)
    t0_sec = time.perf_counter()
    shots = 2000 if quick else 20000
    heis_raw = (REPO / "examples/large/heis1d_80_1.qasm").read_text()

    circuits: Dict[str, str] = {
        "five_t": (REPO / "examples/five_t.qasm").read_text(),
        "mixed_synth": (REPO / "examples/paper/mixed_synth.qasm").read_text(),
        "e2e_ising8": (REPO / "tests/cap/e2e_ising8.qasm").read_text(),
        "e2e_ising6x3": (REPO / "tests/cap/e2e_ising6x3.qasm").read_text(),
        "heis1d_80_1[q0]": _single_meas_qasm(heis_raw, 0),
        "heis1d_80_1[q40]": _single_meas_qasm(heis_raw, 40),
        "ibm_eagle_d3_Z62": generate_ibm_ising_qasm(
            chip="eagle127", steps=3, observable_name="Z62", theta="pi4", lightcone_prune=True
        )[0],
        "ibm_eagle_d3_O10": generate_ibm_ising_qasm(
            chip="eagle127", steps=3, observable_name="O10", theta="pi4", lightcone_prune=True
        )[0],
        "syc_k20_nd24_s2025": generate_sycamore_otoc_qasm(
            cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2025
        )[0],
        "syc_k20_nd24_s2027": generate_sycamore_otoc_qasm(
            cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2027
        )[0],
        "syc_k20_nd40_s2026": generate_sycamore_otoc_qasm(
            cycles=20, n_nonclifford_u=40, q_b_coord=(5, 7), lightcone_filter=True, seed=2026
        )[0],
    }

    t1_names = [
        "five_t",
        "mixed_synth",
        "heis1d_80_1[q0]",
        "heis1d_80_1[q40]",
        "ibm_eagle_d3_Z62",
        "ibm_eagle_d3_O10",
        "syc_k20_nd24_s2025",
        "syc_k20_nd24_s2027",
        "syc_k20_nd40_s2026",
    ]
    t1_rows: List[Dict[str, Any]] = []
    for name in t1_names:
        qasm = circuits[name]
        base = run_pbc_json(
            qasm, "--task1",
            ["--mbqc", "--reorder", "--complete-readouts", "joint",
             "--shots", str(shots), "--seed", "7", "--threads", "1"],
            timeout_s=15.0,
        )
        ro = run_pbc_json(
            qasm, "--task1",
            ["--mbqc", "--reorder", "--complete-readouts", "joint", "--readout-only-m1",
             "--shots", str(shots), "--seed", "7", "--threads", "1"],
            timeout_s=60.0,
        )
        rb = ro.get("readout_only_m1", {})
        eo_b = _exp_o_from_hist(base)
        eo_r = _exp_o_from_hist(ro)
        p1_b = None if eo_b is None else 0.5 * (1.0 - eo_b)
        p1_r = None if eo_r is None else 0.5 * (1.0 - eo_r)
        z = _two_sample_z(p1_r, shots, p1_b, shots) if base["status"] == "ok" and ro["status"] == "ok" else None
        row = {
            "circuit": name,
            "n_qubits": ro.get("n_qubits_original"),
            "input_sha256": ro.get("input_sha256"),
            "shots": shots,
            "base_status": base["status"],
            "base_live": base.get("live_probe"),
            "base_compile_ms": base.get("offline_compile_ms"),
            "base_shots_s": base.get("shots_wall_s"),
            "base_wall_ms": base.get("subproc_wall_ms"),
            "base_exp_o": None if eo_b is None else round(eo_b, 6),
            "ro_status": ro["status"],
            "ro_method": rb.get("method"),
            "d_x": rb.get("d_x"),
            "magic_in": rb.get("magic_in"),
            "magic_out": rb.get("magic_out"),
            "n_aux": rb.get("n_aux"),
            "w_joint": rb.get("w_joint"),
            "w_sim": rb.get("w_sim"),
            "w_ret": rb.get("w_ret"),
            "ro_compile_ms": ro.get("offline_compile_ms"),
            "ro_shots_s": ro.get("shots_wall_s"),
            "ro_wall_ms": ro.get("subproc_wall_ms"),
            "ro_exp_o": None if eo_r is None else round(eo_r, 6),
            "z_score": z,
        }
        t1_rows.append(row)
        print(
            f"  [RO-T1] {name:20s} d_X={row['d_x']} W={row['w_joint']}->{row['w_sim']} "
            f"(ret={row['w_ret']}) method={row['ro_method']} "
            f"base={row['base_status']}({row['base_exp_o']}) ro={row['ro_exp_o']} z={z}",
            flush=True,
        )

    t2_specs: List[Tuple[str, int]] = [
        ("five_t", 1),
        ("e2e_ising8", 1),
        ("mixed_synth", 2),
        ("ibm_eagle_d3_Z62", 1),
        ("ibm_eagle_d3_Z62", 2),
        ("heis1d_80_1[q40]", 1),
        ("heis1d_80_1[q40]", 2),
        ("e2e_ising6x3", 2),
        ("e2e_ising6x3", 3),
        ("syc_k20_nd24_s2025", 1),
        ("syc_k20_nd24_s2025", 2),
        ("syc_k20_nd24_s2027", 1),
        ("syc_k20_nd24_s2027", 2),
        ("syc_k20_nd40_s2026", 2),
    ]
    t2_rows: List[Dict[str, Any]] = []
    for name, cap_val in t2_specs:
        qasm = circuits[name]
        base = run_pbc_json(
            qasm, "--task2",
            ["--cap", str(cap_val), "--adaptive", "--opt-sampling",
             "--precision", "0.05", "--confidence", "0.99", "--seed", "42", "--threads", "1"],
            timeout_s=15.0,
        )
        ro = run_pbc_json(
            qasm, "--task2",
            ["--cap", str(cap_val), "--adaptive", "--opt-sampling", "--readout-only-m1",
             "--precision", "0.05", "--confidence", "0.99", "--seed", "42", "--threads", "1"],
            timeout_s=60.0,
        )
        ro_samp = run_pbc_json(
            qasm, "--task2",
            ["--cap", str(cap_val), "--adaptive", "--opt-sampling", "--readout-only-m1",
             "--ro-force-sample",
             "--precision", "0.05", "--confidence", "0.99", "--seed", "42", "--threads", "1"],
            timeout_s=60.0,
        )
        rb = ro.get("readout_only_m1", {})
        rbs = ro_samp.get("readout_only_m1", {})
        nb = int(base.get("samples", 0) or 0) if base["status"] == "ok" else 0
        nr = int(ro.get("samples", 0) or 0) if ro["status"] == "ok" else 0
        ns = int(ro_samp.get("samples", 0) or 0) if ro_samp["status"] == "ok" else 0
        pb = base.get("probability") if base["status"] == "ok" else None
        pr = ro.get("probability") if ro["status"] == "ok" else None
        ps = ro_samp.get("probability") if ro_samp["status"] == "ok" else None
        lb = base.get("l1_norm") if base["status"] == "ok" else None
        lr = ro.get("l1_norm") if ro["status"] == "ok" else None
        ls = ro_samp.get("l1_norm") if ro_samp["status"] == "ok" else None
        z = _two_sample_z_t2(pr, lr, nr, pb, lb, nb)
        z_samp = _two_sample_z_t2(ps, ls, ns, pb, lb, nb)
        row = {
            "circuit": name,
            "cap": cap_val,
            "input_sha256": ro.get("input_sha256"),
            "base_status": base["status"],
            "base_l1": base.get("l1_norm"),
            "base_samples": base.get("samples"),
            "base_n_compiled": base.get("n_compiled"),
            "base_wall_ms": base.get("subproc_wall_ms"),
            "base_prob": pb,
            "ro_status": ro["status"],
            "ro_method": rb.get("method"),
            "ro_exact_mean": rb.get("exact_mean"),
            "ro_exact_mu_a_hex": rb.get("exact_mu_a_hex"),
            "ro_exact_mu_b_hex": rb.get("exact_mu_b_hex"),
            "ro_exact_mu_exp2": rb.get("exact_mu_exp2"),
            "ro_fourier_peak_entries": rb.get("fourier_peak_entries"),
            "ro_l1": ro.get("l1_norm"),
            "ro_samples": ro.get("samples"),
            "ro_n_compiled": ro.get("n_compiled"),
            "ro_live_max": ro.get("live_max"),
            "ro_n_over_cap": ro.get("n_over_cap"),
            "ro_fair_dropped": rb.get("fair_dropped"),
            "ro_baseline_fallback": rb.get("baseline_fallback"),
            "ro_wall_ms": ro.get("subproc_wall_ms"),
            "ro_prob": pr,
            "z_score": z,
            "ro_samp_status": ro_samp["status"],
            "ro_samp_method": rbs.get("method"),
            "ro_samp_l1": ro_samp.get("l1_norm"),
            "ro_samp_samples": ro_samp.get("samples"),
            "ro_samp_live_max": ro_samp.get("live_max"),
            "ro_samp_n_over_cap": ro_samp.get("n_over_cap"),
            "ro_samp_fair_dropped": rbs.get("fair_dropped"),
            "ro_samp_baseline_fallback": rbs.get("baseline_fallback"),
            "ro_samp_wall_ms": ro_samp.get("subproc_wall_ms"),
            "ro_samp_prob": ps,
            "z_score_samp": z_samp,
        }
        t2_rows.append(row)
        print(
            f"  [RO-T2] {name:20s} cap={cap_val} base={row['base_status']} L1={row['base_l1']} "
            f"({row['base_samples']}) -> ro={row['ro_method']} exact={row['ro_exact_mean']} "
            f"L1={row['ro_l1']} ({row['ro_samples']}) live={row['ro_live_max']}/{cap_val} "
            f"wall={row['ro_wall_ms']}ms z={z} | samp={row['ro_samp_method']} "
            f"L1={row['ro_samp_l1']} ({row['ro_samp_samples']}) z_s={z_samp}",
            flush=True,
        )

    elapsed_s = round(time.perf_counter() - t0_sec, 3)
    save_json(out_dir / "bench_readout_only_m1.json", {
        "meta": host_meta(),
        "description": "Opt-in --readout-only-m1 benchmarks across Task 1 (joint) and Task 2 --cap (adaptive opt-sampling, eps=0.05, conf=0.99)",
        "elapsed_s": elapsed_s,
        "task1_shots": shots,
        "task1_ro_m1": t1_rows,
        "task2_ro_m1": t2_rows,
    })
    print(f"  [RO] saved bench_readout_only_m1.json in {elapsed_s:.2f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--section",
        choices=["latency", "dp", "hero", "wide", "sycamore", "suite", "boundaries", "external", "readout_only_m1", "all"],
        default="all",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "build" / "benchmarks",
        help="Destination directory for JSON files (default: build/benchmarks; pass results only to refresh release archive).",
    )
    ap.add_argument("--aer-python", default=None, help="Optional Python interpreter with qiskit_aer installed.")
    ap.add_argument("--ext-python", default=None, help="Optional Python interpreter with clifft installed.")
    ap.add_argument("--quick", action="store_true", help="Fast smoke subset for testing.")
    args = ap.parse_args()

    if not PBC_BIN.exists():
        raise SystemExit(f"Missing {PBC_BIN}. Run `make -j4 pbc bench-dp-fair demo-adapter` first.")
    if args.section in ("dp", "all") and not DP_BIN.exists():
        raise SystemExit(f"Missing {DP_BIN}. Run `make -j4 bench-dp-fair` first.")

    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[release-bench] version={host_meta()['pbc_minmem_version']} commit={host_meta()['git_commit']} dirty={host_meta()['git_dirty']} out={out_dir}", flush=True)

    sec = args.section
    if sec in ("latency", "all"):
        run_section_latency(out_dir, quick=args.quick)
    if sec in ("dp", "all"):
        run_section_dp_fair(out_dir, quick=args.quick)
    if sec in ("hero", "all"):
        run_section_hero(out_dir, quick=args.quick)
    if sec == "wide":
        run_section_wide(out_dir, quick=args.quick)
    if sec in ("sycamore", "all"):
        run_section_sycamore(out_dir, quick=args.quick)
    if sec in ("suite", "all"):
        run_section_release_suite(out_dir, quick=args.quick)
    if sec in ("boundaries", "all"):
        run_section_boundaries(out_dir, quick=args.quick)
    if sec in ("readout_only_m1", "all"):
        run_section_readout_only_m1(out_dir, quick=args.quick)
    if sec in ("external", "all"):
        run_section_external(out_dir, aer_python=args.aer_python, ext_python=args.ext_python, quick=args.quick)
    print("\nALL REQUESTED BENCHMARK SECTIONS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
