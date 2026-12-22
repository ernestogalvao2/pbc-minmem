#!/usr/bin/env python3
"""Session 2 audited v2.0 benchmark driver addressing Referee Items 2, 5, 9, 10, and 15.

Writes up to five self-contained, SHA-256 hash-tagged JSON datasets under results/:
  - results/referee_latency_vs_t.json      (Item 5: latency vs growing t at fixed n, W)
  - results/referee_dp_fair.json           (Item 15: fair post-reduction DP vs beam-only vs combined)
  - results/referee_hero_reconciled.json   (Items 2 & 9: five_t, xyz vs joint, Table 3, laptop sims)
  - results/referee_sycamore_transition.json (Item 10: 10-seed N_D=20..40 transition + hw_report)
  - results/referee_external_audit.json    (Item 15: status classification of external comparisons)

Usage (from repository root after `make -j4 pbc bench-dp-fair`):
  python3 benchmarks/run_referee_benchmarks.py --section all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO = Path(__file__).resolve().parent.parent
BIN_PBC = REPO / "build" / "pbc"
BIN_DP = REPO / "build" / "bench_dp_fair"
RESULTS_DIR = REPO / "results"
HERO_GEN = REPO / "benchmarks" / "hero" / "generators"
HERO_RES = REPO / "benchmarks" / "hero" / "results"

sys.path.insert(0, str(HERO_GEN))
sys.path.insert(0, str(REPO / "benchmarks"))

from gen_google_otoc import generate_sycamore_otoc_qasm, sycamore_53_grid
from gen_harvard_hiqp import generate_hiqp_qasm
from gen_ibm_ising import generate_ibm_ising_qasm
from run_software_paper_bench import gen_heis1d, gen_rqc_5x5, gen_tfim1d, machine_meta


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def replace_t_with_rz(qasm: str, theta_rad: float) -> str:
    return re.sub(r"\bt\s+(q\[\d+\]);", rf"rz({theta_rad:.10f}) \1;", qasm)


def gen_tfim2d_rect(rows: int, cols: int, steps: int = 1, seed: int = 0) -> str:
    """Open-boundary rectangular rows x cols TFIM Trotter circuit (ZZ then X=H T H)."""
    n = rows * cols
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i in range(n):
        lines.append(f"h q[{i}];")
    for _ in range(steps):
        for r in range(rows):
            for c in range(cols):
                u = r * cols + c
                if c + 1 < cols:
                    v = u + 1
                    lines.extend([f"cx q[{u}],q[{v}];", f"t q[{v}];", f"cx q[{u}],q[{v}];"])
                if r + 1 < rows:
                    v = u + cols
                    lines.extend([f"cx q[{u}],q[{v}];", f"t q[{v}];", f"cx q[{u}],q[{v}];"])
        for i in range(n):
            lines.extend([f"h q[{i}];", f"t q[{i}];", f"h q[{i}];"])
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


def run_pbc_json(qasm: str, task: str, flags: list[str], timeout_s: float = 180.0) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="pbc-ref-") as td:
        qp = Path(td) / "circ.qasm"
        jp = Path(td) / "out.json"
        qp.write_text(qasm, encoding="utf-8")
        cmd = [str(BIN_PBC), task, str(qp), *flags, "--json", str(jp)]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "flags": flags, "process_wall_ms": timeout_s * 1000.0}
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            return {
                "status": "error",
                "returncode": proc.returncode,
                "flags": flags,
                "stderr": (proc.stderr or proc.stdout)[-400:],
                "process_wall_ms": round(wall_ms, 3),
            }
        data = json.loads(jp.read_text(encoding="utf-8"))
        data["status"] = "ok"
        data["flags"] = flags
        data["input_sha256"] = sha16(qasm)
        data["process_wall_ms"] = round(wall_ms, 3)
        return data


def run_dp_fair(qasm: str, complete_mode: int = 0, dp_limit: int = 250000, timeout_s: float = 60.0) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="pbc-dp-") as td:
        qp = Path(td) / "circ.qasm"
        qp.write_text(qasm, encoding="utf-8")
        cmd = [str(BIN_DP), str(qp), "--complete-readouts", str(complete_mode), "--dp-limit", str(dp_limit)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(f"bench_dp_fair failed: {proc.stderr or proc.stdout}")
        data = json.loads(proc.stdout.strip())
        data["input_sha256"] = sha16(qasm)
        data["complete_readouts"] = complete_mode
        data["dp_limit"] = dp_limit
        return data


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"  [saved] {path.relative_to(REPO)}", flush=True)


# ---------------------------------------------------------------------------
# Section 1: Controller latency vs increasing t at fixed (n, W) (Item 5)
# ---------------------------------------------------------------------------
def run_latency() -> None:
    print("\n=== Section: latency (Item 5) ===", flush=True)
    rows = []
    for n in (16, 24):
        for steps in (1, 2, 4, 8, 16, 32):
            qasm = gen_tfim1d(n, steps)
            flags = ["--mbqc", "--reorder", "--null-backend", "--profile-latency",
                     "--shots", "20", "--threads", "1", "--seed", "7"]
            d = run_pbc_json(qasm, "--task1", flags)
            assert d["status"] == "ok", d
            lp = d["latency_profile"]
            rows.append({
                "circuit": f"TFIM-1D n={n} steps={steps}",
                "n": n,
                "steps": steps,
                "input_sha256": d["input_sha256"],
                "flags": flags,
                "seed": 7,
                "threads": 1,
                "synthetic": True,
                "t_in": d.get("group_pass", {}).get("magic_in", d["t_count"]),
                "t_out": d["t_count"],
                "num_measured": d["num_measured"],
                "peak_live": lp["peak_live"],
                "peak_convention": "NullBackend peak_live across 20 shots",
                "elapsed_time_def": "steady_clock outside inner LiveBackend calls (us)",
                "inter_step_ctrl_us": lp["inter_step_ctrl_us"],
                "feedback_step_ctrl_us": lp["feedback_step_ctrl_us"],
                "all_step_ctrl_us": lp["in_shot_all_step_ctrl_us"],
                "offline_compile_ms": d["offline_compile_ms"],
                "status": "ok",
            })
            print(f"    n={n:2d} s={steps:2d} t_out={d['t_count']:4d} W={lp['peak_live']:2d} "
                  f"inter_p50={lp['inter_step_ctrl_us']['p50']:.3f}us p99={lp['inter_step_ctrl_us']['p99']:.3f}us",
                  flush=True)
    save_json(RESULTS_DIR / "referee_latency_vs_t.json", {
        "schema": 1,
        "item": "Referee Item 5",
        "meta": machine_meta(),
        "note": "Shipped MBQC tableau is sized q_count + t_local (normally full_t); this sweep measures actual inter-step latency vs growing t at fixed (n, W).",
        "rows": rows,
    })


# ---------------------------------------------------------------------------
# Section 2: Fair post-reduction DP vs beam-only vs combined (Item 15)
# ---------------------------------------------------------------------------
def run_dp() -> None:
    print("\n=== Section: dp (Item 15) ===", flush=True)
    cases: list[tuple[str, str]] = [
        ("Chain4 (4q, 7T)", (REPO / "examples/paper/chain_layers.qasm").read_text()),
        ("Ising-1D 6q 1step", gen_tfim1d(6, 1)),
        ("Ising-1D 8q 1step", gen_tfim1d(8, 1)),
        ("Heis-1D 6q 1step", gen_heis1d(6, 1)),
    ]
    for t_cnt in (10, 12, 14, 16):
        for sd in (5, 11, 19):
            cases.append((f"RQC 5x5 (25q, {t_cnt}T, s={sd})", gen_rqc_5x5(t_cnt, seed=sd)))
    cases.extend([
        ("Grid 2x3 Ising 1step", gen_tfim2d_rect(2, 3, 1)),
        ("Grid 2x4 Ising 1step", gen_tfim2d_rect(2, 4, 1)),
        ("Grid 3x3 Ising 1step", gen_tfim2d_rect(3, 3, 1)),
    ])
    for n in (10, 12, 14):
        for sd in (1, 2, 3):
            cases.append((f"RankWidth Graph ({n}q, {n}T, s={sd})", gen_rankwidth_graph(n, seed=100 * n + sd)))

    # Keep exact 27 instances (drop one redundant? Count: 4 + 12 + 3 + 9 = 28, all useful!).
    rows = []
    for label, qasm in cases:
        d = run_dp_fair(qasm, complete_mode=0, dp_limit=250000)
        d["circuit"] = label
        d["peak_convention"] = "max cut L(D) + 1 over the identical post-reduction event DAG (0 if K=0)"
        d["elapsed_time_def"] = "dp_ms = steady_clock over exact downset DP"
        d["status"] = "ok" if d["dp_solved"] else "dp_limit_exceeded"
        rows.append(d)
        print(f"    {label:30s} K={d['k_events']:2d} in={d['input_peak']} dp={d['dp_peak']} "
              f"beam={d['beam_only_peak']} comb={d['combined_peak']} "
              f"pref={d['dp_prefixes']:6d} solved={d['dp_solved']}", flush=True)

    solved = [r for r in rows if r["dp_solved"]]
    summary = {
        "n_total": len(rows),
        "n_solved": len(solved),
        "beam_exact_matches": sum(1 for r in solved if r["beam_only_peak"] == r["dp_peak"]),
        "combined_exact_matches": sum(1 for r in solved if r["combined_peak"] == r["dp_peak"]),
        "max_gap_beam": max((r["gap_beam"] for r in solved), default=0),
        "max_gap_combined": max((r["gap_combined"] for r in solved), default=0),
        "n_greedy_helped": sum(1 for r in solved if r["combined_peak"] < r["beam_only_peak"]),
    }
    print(f"  Summary: {summary}", flush=True)
    save_json(RESULTS_DIR / "referee_dp_fair.json", {
        "schema": 1,
        "item": "Referee Item 15",
        "meta": machine_meta(),
        "summary": summary,
        "rows": rows,
    })


# ---------------------------------------------------------------------------
# Section 3: Reconciled Hero Benchmarks (Items 2 & 9)
# ---------------------------------------------------------------------------
def run_hero() -> None:
    print("\n=== Section: hero (Items 2 & 9) ===", flush=True)
    five_t_qasm = (REPO / "examples/five_t.qasm").read_text()

    # Block A: 5-rotation separation (Item 2)
    five_t_rows = []
    for cm in ("off", "z", "xyz", "joint"):
        flags = ["--mbqc", "--two-sided", "--complete-readouts", cm,
                 "--shots", "10000", "--threads", "1", "--seed", "7"]
        d = run_pbc_json(five_t_qasm, "--task1", flags)
        assert d["status"] == "ok", d
        hist = d["histogram"]
        tot = sum(hist.values())
        p1 = sum(v for k, v in hist.items() if k[0] == "1") / tot
        five_t_rows.append({
            "complete_readouts": cm,
            "mode": "two-sided",
            "shots": 10000,
            "seed": 7,
            "threads": 1,
            "input_sha256": d["input_sha256"],
            "flags": flags,
            "live_probe": d["live_probe"],
            "sv_max_live": d["sv_max_live"],
            "magic_out": d["t_count"],
            "p1_empirical": round(p1, 6),
            "p1_exact": 0.375,
            "offline_compile_ms": d["offline_compile_ms"],
            "shots_wall_s": d["shots_wall_s"],
            "status": "ok",
        })
        print(f"    [five_t] cm={cm:5s} live_probe={d['live_probe']} sv_max_live={d['sv_max_live']} p1={p1:.4f}", flush=True)

    # Block B: Task 1 xyz vs joint (Items 9a & 9b)
    o17_d5, _ = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O17", theta="pi4", lightcone_prune=True)
    z62_d5, _ = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="Z62", theta="pi4", lightcone_prune=True)
    z62_d8, _ = generate_ibm_ising_qasm(chip="eagle127", steps=8, observable_name="Z62", theta="pi4", lightcone_prune=True)
    syc_k20, _ = generate_sycamore_otoc_qasm(cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2028)

    task1_cmp_cases = [
        ("five_t (3q, 5T)", five_t_qasm, {"ts_xyz": 1000, "ts_joint": 1000, "re_xyz": 1000, "re_joint": 1000}),
        ("Eagle O17 d=5 (59q LC, 200T)", o17_d5, {"ts_xyz": 0, "ts_joint": 50, "re_xyz": 1000, "re_joint": 1000}),
        ("Eagle Z62 d=5 (19q LC, 44T)", z62_d5, {"ts_xyz": 1000, "ts_joint": 1000, "re_xyz": 1000, "re_joint": 1000}),
        ("Eagle Z62 d=8 (54q LC, 169T)", z62_d8, {"ts_xyz": 0, "ts_joint": 50, "re_xyz": 1000, "re_joint": 1000}),
        ("Sycamore-inspired 53q K=20 N_D=24 (s=2028)", syc_k20, {"ts_xyz": 1000, "ts_joint": 1000, "re_xyz": 1000, "re_joint": 1000}),
    ]
    t1_cmp_rows = []
    for label, qasm, shot_plan in task1_cmp_cases:
        entry: dict[str, Any] = {"circuit": label, "input_sha256": sha16(qasm)}
        for key, (gflag, cm, nsh) in {
            "ts_xyz": ("--two-sided", "xyz", shot_plan["ts_xyz"]),
            "ts_joint": ("--two-sided", "joint", shot_plan["ts_joint"]),
            "re_xyz": ("--reorder", "xyz", shot_plan["re_xyz"]),
            "re_joint": ("--reorder", "joint", shot_plan["re_joint"]),
        }.items():
            use_null = (nsh == 0)
            shots = 10 if use_null else nsh
            flags = ["--mbqc", gflag, "--complete-readouts", cm, "--shots", str(shots), "--threads", "1", "--seed", "7"]
            if use_null:
                flags.extend(["--null-backend", "--profile-latency"])
            d = run_pbc_json(qasm, "--task1", flags)
            assert d["status"] == "ok", d
            obs_w = d["latency_profile"]["peak_live"] if use_null else d["sv_max_live"]
            entry[key] = {
                "synthetic": use_null,
                "shots": shots,
                "threads": 1,
                "seed": 7,
                "flags": flags,
                "n_qubits": d["q_count"],
                "t_in": d.get("group_pass", {}).get("magic_in", d["t_count"]),
                "magic_out": d["t_count"],
                "live_probe": d["live_probe"],
                "w_observed_max": obs_w,
                "offline_compile_ms": d["offline_compile_ms"],
                "shots_wall_s": d["shots_wall_s"],
                "process_wall_ms": d["process_wall_ms"],
                "status": "ok",
            }
            print(f"    [cmp] {label:38s} {key:8s} synth={str(use_null):5s} out={d['t_count']:3d} "
                  f"probe={d['live_probe']:2d} max={obs_w:2d}", flush=True)
        t1_cmp_rows.append(entry)

    # Block C: Task 2 Table 3 (Item 9c)
    o10_d5, _ = generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O10", theta="pi4", lightcone_prune=True)
    t2_cases = [
        ("Sycamore-inspired 53q K=20 N_D=24 (s=2028)", syc_k20, 6),
        ("Sycamore-inspired 53q K=20 N_D=24 (s=2028)", syc_k20, 5),
        ("Sycamore-inspired 53q K=20 N_D=24 (s=2028)", syc_k20, 4),
        ("Eagle Z62 d=8 (54q LC)", z62_d8, 11),
        ("Eagle O17 d=5 (59q LC)", o17_d5, 9),
        ("Eagle O10 d=5 (30q LC)", o10_d5, 7),
        ("Eagle Z62 d=5 (19q LC)", z62_d5, 5),
        ("Eagle Z62 d=5 (19q LC)", z62_d5, 4),
    ]
    t2_rows = []
    for label, qasm, cap in t2_cases:
        row: dict[str, Any] = {"circuit": label, "cap": cap, "input_sha256": sha16(qasm)}
        for tag, extra in [("adaptive_joint", ["--adaptive", "--opt-sampling"]), ("static_joint", ["--opt-sampling"])]:
            flags = ["--cap", str(cap), *extra, "--precision", "0.05", "--confidence", "0.99",
                     "--threads", "4", "--seed", "7"]
            d = run_pbc_json(qasm, "--task2", flags)
            assert d["status"] == "ok", d
            row[tag] = {
                "flags": flags,
                "threads": 4,
                "seed": 7,
                "used_adaptive": d["used_adaptive"],
                "t_in": d["t_in"],
                "t_red": d["t_red"],
                "reg_base": d["reg_base"],
                "live_max": d["live_max"],
                "n_over_cap": d["n_over_cap"],
                "n_compiled": d["n_compiled"],
                "samples": d["samples"],
                "l1_norm": d["l1_norm"],
                "probability": d["probability"],
                "expectation_z": d["expectation_z"],
                "offline_plan_ms": d["offline_plan_ms"],
                "total_wall_s": d["total_wall_s"],
                "status": "ok",
            }
        print(f"    [T2] {label:42s} cap={cap:2d} adapt={row['adaptive_joint']['total_wall_s']:.3f}s "
              f"stat={row['static_joint']['total_wall_s']:.3f}s N={row['adaptive_joint']['samples']}", flush=True)
        t2_rows.append(row)

    # Block D: Laptop exact simulations (Item 9c & 9d) — both shots_wall_s and total_wall_s
    z62_d10, _ = generate_ibm_ising_qasm(chip="eagle127", steps=10, observable_name="Z62", theta="pi4", lightcone_prune=True)
    hiqp_bluv, _ = generate_hiqp_qasm(h_dim=4, hyperdepth=1, ccz_mode="native", variant="bluvstein2024", seed=2024)
    hiqp_hang, _ = generate_hiqp_qasm(h_dim=4, hyperdepth=1, ccz_mode="native", variant="hangleiter2025", seed=2024)
    e127_d3, _ = generate_ibm_ising_qasm(chip="eagle127", steps=3, observable_name="full", theta="pi4", lightcone_prune=False)
    h156_d3, _ = generate_ibm_ising_qasm(chip="heron156", steps=3, observable_name="full", theta="pi4", lightcone_prune=False)

    laptop_specs = [
        ("Eagle Z62 d=10 pi/4 (81q LC)", z62_d10, 1000, 8, [], False),
        ("Eagle Z62 d=10 theta=0.5 (81q LC)", replace_t_with_rz(z62_d10, 0.5), 1000, 8, ["--rus-cap", "28"], False),
        ("Harvard-inspired hIQP 48q bluvstein2024 (native CCZ, W=27 structural)", hiqp_bluv, 10, 1, ["--null-backend", "--profile-latency"], True),
        ("Harvard-inspired hIQP 48q hangleiter2025 (native CCZ)", hiqp_hang, 100, 4, [], False),
        ("Eagle 127q full d=3 pi/4", e127_d3, 1000, 8, [], False),
        ("Heron 156q full d=3 pi/4 (extension)", h156_d3, 1000, 8, [], False),
    ]
    laptop_rows = []
    for label, qasm, nsh, thr, extra, use_null in laptop_specs:
        flags = ["--mbqc", "--reorder", "--complete-readouts", "joint",
                 "--shots", str(nsh), "--threads", str(thr), "--seed", "7", *extra]
        d = run_pbc_json(qasm, "--task1", flags)
        assert d["status"] == "ok", d
        obs_w = d["latency_profile"]["peak_live"] if use_null else d["sv_max_live"]
        laptop_rows.append({
            "circuit": label,
            "synthetic": use_null,
            "input_sha256": d["input_sha256"],
            "flags": flags,
            "shots": nsh,
            "threads": thr,
            "seed": 7,
            "n_qubits": d["q_count"],
            "magic_out": d["t_count"],
            "live_probe": d["live_probe"],
            "sv_max_live": obs_w,
            "rus_failures": d.get("rus_failures", 0),
            "offline_compile_ms": d["offline_compile_ms"],
            "shots_wall_s": d["shots_wall_s"],
            "total_wall_s": round(d["offline_compile_ms"] / 1000.0 + d["shots_wall_s"], 6),
            "process_wall_ms": d["process_wall_ms"],
            "status": "ok",
        })
        print(f"    [laptop] {label:58s} synth={str(use_null):5s} W={obs_w:2d} "
              f"shots={d['shots_wall_s']:.4f}s total={d['offline_compile_ms']/1000.0 + d['shots_wall_s']:.4f}s", flush=True)

    # O17 d=5 8-angle sweep (exact sum of shots_wall_s and total_wall_s)
    o17_angles = [
        ("pi/16", math.pi / 16), ("pi/8", math.pi / 8), ("3pi/16", 3 * math.pi / 16),
        ("pi/4", math.pi / 4), ("5pi/16", 5 * math.pi / 16), ("3pi/8", 3 * math.pi / 8),
        ("7pi/16", 7 * math.pi / 16), ("pi/2-e", math.pi / 2 - 1e-4),
    ]
    o17_sweep = []
    for alabel, aval in o17_angles:
        q = o17_d5 if alabel == "pi/4" else replace_t_with_rz(o17_d5, aval)
        extra = [] if alabel == "pi/4" else ["--rus-cap", "28"]
        flags = ["--mbqc", "--reorder", "--complete-readouts", "joint",
                 "--shots", "2000", "--threads", "8", "--seed", "7", *extra]
        d = run_pbc_json(q, "--task1", flags)
        assert d["status"] == "ok", d
        o17_sweep.append({
            "angle_label": alabel,
            "theta_rad": round(aval, 6),
            "input_sha256": d["input_sha256"],
            "sv_max_live": d["sv_max_live"],
            "rus_failures": d.get("rus_failures", 0),
            "offline_compile_ms": d["offline_compile_ms"],
            "shots_wall_s": d["shots_wall_s"],
            "total_wall_s": round(d["offline_compile_ms"] / 1000.0 + d["shots_wall_s"], 6),
            "status": "ok",
        })
    o17_sum = {
        "n_angles": len(o17_sweep),
        "shots_per_angle": 2000,
        "threads": 8,
        "sum_shots_wall_s": round(sum(x["shots_wall_s"] for x in o17_sweep), 4),
        "sum_total_wall_s": round(sum(x["total_wall_s"] for x in o17_sweep), 4),
        "w_live_set": sorted({x["sv_max_live"] for x in o17_sweep}),
        "total_rus_failures": sum(x["rus_failures"] for x in o17_sweep),
    }
    print(f"    [O17 8-angle] {o17_sum}", flush=True)

    save_json(RESULTS_DIR / "referee_hero_reconciled.json", {
        "schema": 1,
        "items": ["Referee Item 2", "Referee Item 9"],
        "meta": machine_meta(),
        "five_t_separation": five_t_rows,
        "task1_xyz_vs_joint": t1_cmp_rows,
        "task2_table3_joint": t2_rows,
        "laptop_exact_sims": laptop_rows,
        "o17_8angle_sweep": {"summary": o17_sum, "rows": o17_sweep},
    })


# ---------------------------------------------------------------------------
# Section 4: Sycamore-inspired 53q N_D = 20..40 transition (Item 10)
# ---------------------------------------------------------------------------
def run_sycamore() -> None:
    print("\n=== Section: sycamore (Item 10) ===", flush=True)
    _, pats = sycamore_53_grid()
    n_grid_edges = sum(len(v) for v in pats.values())
    assert n_grid_edges == 91
    groups = []
    for nd in (20, 24, 28, 32, 36, 40):
        insts = []
        for sd in range(2021, 2031):
            qasm, meta = generate_sycamore_otoc_qasm(
                cycles=20, n_nonclifford_u=nd, q_b_coord=(5, 7), lightcone_filter=True, seed=sd
            )
            fixed_native_2q = int(meta.get("n_iswap_kept", meta.get("n_2q_native", 0))) + int(meta.get("n_cz_kept", 2))
            if fixed_native_2q <= 2:
                # Count directly from emitted QASM as fallback.
                fixed_native_2q = qasm.count("cx q[") // 2 + 2
            flags = ["--mbqc", "--reorder", "--complete-readouts", "joint",
                     "--pivot-policy", "oldest", "--null-backend", "--profile-latency",
                     "--hw-report", "--target-arch", "sc-heavyhex",
                     "--shots", "10", "--threads", "1", "--seed", "7"]
            d = run_pbc_json(qasm, "--task1", flags)
            assert d["status"] == "ok", d
            lp = d["latency_profile"]
            rr = d.get("routed_report", {})
            hw_map = {r["platform"]: r for r in d.get("hw_report", [])}
            sc_fpga = hw_map.get("Superconducting (FPGA, 0.2us)", {})
            # Fixed-circuit time in same superconducting FPGA units (0.1us 2q, 0.03us 1q, 1.0us readout)
            fixed_cycles = 42
            fixed_sc_shot_us = fixed_cycles * (0.10 + 0.03) + 1.0
            pbc_cx = lp["parity_cx"] / max(1, lp["sessions"])
            insts.append({
                "seed": sd,
                "input_sha256": d["input_sha256"],
                "fixed_n": 53,
                "fixed_cycles": fixed_cycles,
                "fixed_native_2q": fixed_native_2q,
                "fixed_sc_fpga_shot_us": round(fixed_sc_shot_us, 3),
                "magic_in": d.get("group_pass", {}).get("magic_in", d["t_count"]),
                "magic_out": d["t_count"],
                "w_peak": lp["peak_live"],
                "pbc_cx_logical": round(pbc_cx, 2),
                "pbc_cx_routed": rr.get("routed_cx_mean", rr.get("routed_cx")),
                "reads": round(lp["read_release"] / max(1, lp["sessions"]), 2),
                "fb_reads": round(lp["feedback_reads"] / max(1, lp["sessions"]), 2),
                "ctrl_p50_us": lp["inter_step_ctrl_us"]["p50"],
                "ctrl_p99_us": lp["inter_step_ctrl_us"]["p99"],
                "beats_native_2q": bool(pbc_cx < fixed_native_2q),
                "sc_fpga_shot_ms": sc_fpga.get("shot_ms"),
                "sc_fpga_max_age_us": sc_fpga.get("max_age_us"),
                "sc_fpga_max_age_over_t2": sc_fpga.get("max_age_over_t2"),
                "hw_report": d.get("hw_report", []),
            })
        grp = {
            "K": 20,
            "N_D": nd,
            "q_b_coord": [5, 7],
            "grid_edges_before_ancilla": n_grid_edges,
            "n_seeds": len(insts),
            "n_beats_native_2q": sum(1 for x in insts if x["beats_native_2q"]),
            "w_peak_median": statistics.median([x["w_peak"] for x in insts]),
            "w_peak_min": min(x["w_peak"] for x in insts),
            "w_peak_max": max(x["w_peak"] for x in insts),
            "pbc_cx_logical_median": round(statistics.median([x["pbc_cx_logical"] for x in insts]), 2),
            "fixed_native_2q_median": statistics.median([x["fixed_native_2q"] for x in insts]),
            "sc_fpga_shot_ms_median": round(statistics.median([x["sc_fpga_shot_ms"] for x in insts if x["sc_fpga_shot_ms"] is not None]), 4),
            "sc_fpga_max_age_us_median": round(statistics.median([x["sc_fpga_max_age_us"] for x in insts if x["sc_fpga_max_age_us"] is not None]), 2),
            "instances": insts,
        }
        print(f"    N_D={nd:2d}: beats_2q={grp['n_beats_native_2q']:2d}/10 "
              f"W_med={grp['w_peak_median']:.1f} cx_med={grp['pbc_cx_logical_median']:.1f} "
              f"vs fixed={grp['fixed_native_2q_median']:.0f} "
              f"shot={grp['sc_fpga_shot_ms_median']*1000:.1f}us age_max={grp['sc_fpga_max_age_us_median']:.1f}us",
              flush=True)
        groups.append(grp)

    save_json(RESULTS_DIR / "referee_sycamore_transition.json", {
        "schema": 1,
        "item": "Referee Item 10",
        "meta": machine_meta(),
        "ensemble_description": "Sycamore-inspired 53-qubit punctured 6x9 grid (91 nearest-neighbor edges across A-D before ancilla isolation; NOT the literal 86-coupler 2019 Google Sycamore chip).",
        "note": "Model timing profiles use common microsecond units and separate total shot time from maximum qubit dwell time. No 2.27x fidelity win is claimed.",
        "groups": groups,
    })


# ---------------------------------------------------------------------------
# Section 5: Audited External Simulator Status Manifest (Item 15)
# ---------------------------------------------------------------------------
def run_audit() -> None:
    print("\n=== Section: audit (Item 15) ===", flush=True)
    manifest: dict[str, Any] = {
        "schema": 1,
        "item": "Referee Item 15",
        "meta": machine_meta(),
        "clifft_0_15_0": [],
        "pennylane_catalyst": [],
        "qiskit_aer": [],
        "v1_historical_lineage": {"version_tag": "v1_historical", "source": "results/software-paper-bench.json"},
    }

    clifft_p = HERO_RES / "e5_bench_clifft.json"
    if clifft_p.exists():
        raw = json.loads(clifft_p.read_text())
        for r in raw.get("rows", []):
            cf = r.get("clifft", {})
            if cf.get("ok"):
                st = "ok"
            elif cf.get("timeout"):
                st = "timeout"
            elif "bad_alloc" in str(cf.get("error", "")) or "MemoryError" in str(cf.get("error", "")):
                st = "measured_oom"
            else:
                st = "error"
            manifest["clifft_0_15_0"].append({
                "circuit": r["circuit"],
                "status": st,
                "active_width_max": cf.get("active_width_max") if st == "ok" else None,
                "total_ms": cf.get("total_ms") if st == "ok" else None,
                "wall_ms": cf.get("wall_ms"),
                "version_tag": "v1_historical_comparison",
            })

    pl_p = HERO_RES / "bench_option2_pennylane.json"
    if pl_p.exists():
        raw = json.loads(pl_p.read_text())
        for r in raw.get("rows", []):
            pc = r.get("pennylane_catalyst", {})
            if not pc:
                st = "not_run"
            elif pc.get("ok") and pc.get("exec_warm_ms") is not None:
                st = "ok"
            elif pc.get("ok"):
                st = "compile_only_no_warm_exec"
            elif pc.get("timeout"):
                st = "timeout"
            else:
                st = "error"
            manifest["pennylane_catalyst"].append({
                "circuit": r["circuit"],
                "status": st,
                "mlir_compile_ms": pc.get("mlir_compile_ms"),
                "exec_warm_ms": pc.get("exec_warm_ms"),
                "version_tag": "v1_historical_comparison",
            })

    aer_p = HERO_RES / "bench_option1_aer.json"
    if aer_p.exists():
        raw = json.loads(aer_p.read_text())
        for r in raw.get("rows", []):
            entry = {"circuit": r.get("circuit"), "backends": {}}
            for bk, v in r.items():
                if not isinstance(v, dict):
                    continue
                if v.get("ok"):
                    st = "ok"
                elif v.get("timeout"):
                    st = "timeout"
                elif "Insufficient memory" in str(v.get("error", "")) or "bad_alloc" in str(v.get("error", "")):
                    st = "measured_oom"
                elif v.get("skipped") or v.get("oom_2t"):
                    st = "predicted_infeasible"
                else:
                    st = "other"
                entry["backends"][bk] = {"status": st, "wall_ms": v.get("wall_ms")}
            manifest["qiskit_aer"].append(entry)

    save_json(RESULTS_DIR / "referee_external_audit.json", manifest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=("latency", "dp", "hero", "sycamore", "audit", "all"), default="all")
    args = ap.parse_args()
    if not BIN_PBC.exists() or not BIN_DP.exists():
        raise SystemExit("Run `make -j4 pbc bench-dp-fair` from repository root first.")
    t0 = time.perf_counter()
    if args.section in ("latency", "all"):
        run_latency()
    if args.section in ("dp", "all"):
        run_dp()
    if args.section in ("hero", "all"):
        run_hero()
    if args.section in ("sycamore", "all"):
        run_sycamore()
    if args.section in ("audit", "all"):
        run_audit()
    print(f"\nCompleted section={args.section} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
