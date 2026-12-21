#!/usr/bin/env python3
"""Isolated hero-circuit benchmark harness for PBC-MinMem.

Strictly read-only with respect to /Users/ernesto/Documents/Antigravity/Projects/PBC.
Invokes the prebuilt `build/pbc` binary against ephemeral scratch directories inside
`PBC-hero-circuits/runs/` and reports unified apples-to-apples metrics across:
  - Fixed circuit (full & backward lightcone-pruned)
  - Dynamic adaptive PBC (--dummy for unlimited width; --null-backend --profile-latency
    for exact destructive parity CNOTs, controller latency, and newest/oldest qubit
    dwell time whenever W_peak <= 31; optional --reference-backend exact validation)
  - 4-platform hardware timing budgets (matching PBC-MinMem's custom_backend_demo.cpp)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

TOOLS_DIR = Path(__file__).resolve().parent
HERO_ROOT = TOOLS_DIR.parent
RUNS_DIR = Path(tempfile.gettempdir()) / "pbc-minmem-hero-runs"
PBC_BINARY = HERO_ROOT.parents[1] / "build" / "pbc"

sys.path.insert(0, str(TOOLS_DIR))
from fixed_circuit_metrics import (  # noqa: E402
    compute_fixed_metrics,
    parse_qasm,
    prune_backward_lightcone,
)


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    prep_us: float
    gate_1q_us: float
    gate_2q_us: float
    readout_us: float
    link_rtt_us: float
    t2_us: float


# Identical to Software/pbc-minmem/examples/custom_backend_demo.cpp
HARDWARE_PROFILES: List[HardwareProfile] = [
    HardwareProfile("Trapped ion (NISQ)",      50.0, 10.0, 200.0,  300.0, 10.0, 1_000_000.0),
    HardwareProfile("Neutral atom (NISQ)",    100.0,  2.0,   1.0, 1000.0, 10.0,   100_000.0),
    HardwareProfile("Superconducting (NISQ)",   0.1,  0.03,  0.1,    1.0,  5.0,       150.0),
    HardwareProfile("Logical FTQC (d=17)",     17.0, 17.0,  34.0,   17.0,  5.0, 10_000_000.0),
]


def evaluate_trace_hardware_budgets(
    trace_jsonl_path: Path,
    ctrl_step_p50_us: float = 5.0,
) -> List[Dict[str, Any]]:
    """Compute exact 4-platform shot duration and MaxAge/T2 from a PBC-MinMem shot-0 JSONL trace."""
    events = [json.loads(line) for line in trace_jsonl_path.read_text().splitlines() if line.strip()]
    out: List[Dict[str, Any]] = []
    for prof in HARDWARE_PROFILES:
        clock_us = 0.0
        births: List[float] = []
        ages: List[float] = []
        fb_reads = 0
        for ev in events:
            op = ev.get("op")
            if op == "prepare":
                clock_us += prof.prep_us
                size = int(ev.get("size", 1))
                for _ in range(size):
                    births.append(clock_us)
            elif op == "measure_release":
                h_mask = int(ev.get("h_mask", ev.get("h", 0)))
                sh_mask = int(ev.get("sh_mask", ev.get("sh", 0)))
                ctrl_mask = int(ev.get("controls_mask", ev.get("controls", 0)))
                n_1q = bin(h_mask | sh_mask).count("1")
                n_cx = bin(ctrl_mask).count("1")
                if n_1q > 0:
                    clock_us += prof.gate_1q_us
                clock_us += n_cx * prof.gate_2q_us
                clock_us += prof.readout_us
                if ev.get("gates_feedback", False):
                    clock_us += prof.link_rtt_us
                    fb_reads += 1
                pivot = int(ev["pivot"])
                if 0 <= pivot < len(births):
                    ages.append(clock_us - births.pop(pivot))
        shot_us = max(1.0, clock_us)
        mean_age_us = (sum(ages) / len(ages)) if ages else 0.0
        max_age_us = max(ages) if ages else 0.0
        extra_ctrl_us = fb_reads * ctrl_step_p50_us
        max_age_with_ctrl = max_age_us + (max_age_us / shot_us) * extra_ctrl_us if ages else 0.0
        out.append({
            "platform": prof.name,
            "shot_ms": round(clock_us / 1e3, 3),
            "mean_age_us": round(mean_age_us, 2),
            "max_age_us": round(max_age_with_ctrl, 2),
            "max_age_over_t2": round(max_age_with_ctrl / prof.t2_us, 5) if prof.t2_us > 0 else 0.0,
        })
    return out


def _run_pbc(
    qasm_path: Path,
    extra_args: List[str],
    *,
    timeout_s: int = 300,
    trace_shot: bool = False,
) -> Dict[str, Any]:
    """Execute build/pbc in an isolated temp directory under PBC-hero-circuits/runs/."""
    if not PBC_BINARY.exists():
        raise FileNotFoundError(f"Prebuilt PBC-MinMem binary not found at {PBC_BINARY}")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hero-", dir=RUNS_DIR) as work_str:
        work = Path(work_str)
        dst = work / qasm_path.name
        shutil.copy2(qasm_path, dst)
        json_out = work / "summary.json"
        trace_out = work / "shot0.jsonl"

        cmd = [
            str(PBC_BINARY),
            "--task1",
            str(work) + "/",
            qasm_path.stem,
            "--mbqc",
            *extra_args,
            "--json",
            str(json_out),
        ]
        if trace_shot:
            cmd.extend(["--trace-shot", str(trace_out)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"pbc failed (rc={proc.returncode}) on {qasm_path.name}:\n"
                f"CMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout[-1500:]}"
            )
        summary = json.loads(json_out.read_text())
        # Parse continuous-angle RUS metadata printed to stdout when n_rot > 0
        m_rot = re.search(
            r"rotations:\s*(\d+)(?:\s+of\s+(\d+)\s+after merging)?\s+\(ladder qubits\s+(\d+)\)",
            proc.stdout,
        )
        m_gm = re.search(r"Gadget measurements per shot:\s*([0-9.]+)\s+RUS failures:\s*(\d+)", proc.stdout)
        m_sk = re.search(r"Dephased skeleton.*A = (\d+), D = (\d+) per shot", proc.stdout)
        if m_rot or m_gm:
            summary["rus_info"] = {
                "n_rot": int(m_rot.group(1)) if m_rot else None,
                "n_rot_input": int(m_rot.group(2)) if (m_rot and m_rot.group(2)) else (int(m_rot.group(1)) if m_rot else None),
                "n_rus_qubits": int(m_rot.group(3)) if m_rot else None,
                "avg_gadget_meas": float(m_gm.group(1)) if m_gm else None,
                "rus_failures": int(m_gm.group(2)) if m_gm else None,
                "skel_A": int(m_sk.group(1)) if m_sk else None,
                "skel_D": int(m_sk.group(2)) if m_sk else None,
            }
        # Keep histograms out of large-width structural summaries to avoid megabyte bloat
        if len(summary.get("histogram", {})) > 32:
            summary["histogram_unique"] = len(summary["histogram"])
            summary["histogram"] = {}
        if trace_shot and trace_out.exists():
            lp = summary.get("latency_profile", {})
            ctrl_p50 = float(lp.get("inter_step_ctrl_us", {}).get("p50", 5.0))
            summary["hardware_budgets_measured_ctrl"] = evaluate_trace_hardware_budgets(
                trace_out, ctrl_step_p50_us=ctrl_p50
            )
            summary["hardware_budgets_5us_ctrl"] = evaluate_trace_hardware_budgets(
                trace_out, ctrl_step_p50_us=5.0
            )
        return summary


def benchmark_circuit(
    qasm_path: Path,
    *,
    name: Optional[str] = None,
    mode: str = "reorder",
    min_area: bool = False,
    complete_readouts: str = "off",
    group_rank_cap: Optional[int] = None,
    rus_cap: Optional[int] = None,
    dummy_shots: int = 20,
    profile_shots: int = 50,
    verify_exact: bool = False,
    exact_shots: int = 50,
    seed: int = 7,
    timeout_s: int = 300,
    native_2q_gates: Optional[int] = None,
    native_2q_depth: Optional[int] = None,
    native_note: str = "",
) -> Dict[str, Any]:
    """Run full fixed vs. lightcone vs. dynamic-PBC comparison on one QASM circuit."""
    qasm_text = qasm_path.read_text()
    parsed = parse_qasm(qasm_text)
    fixed_full = compute_fixed_metrics(
        parsed,
        native_2q_gates=native_2q_gates,
        native_2q_depth=native_2q_depth,
        native_note=native_note,
    )
    _, pruned_parsed = prune_backward_lightcone(parsed)
    fixed_lc = compute_fixed_metrics(pruned_parsed)

    common_flags: List[str] = []
    if mode == "reorder":
        common_flags.append("--reorder")
    elif mode == "two-sided":
        common_flags.append("--two-sided")
    elif mode == "free-groups":
        common_flags.append("--free-groups")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    if min_area and mode == "reorder":
        common_flags.append("--min-area")
    if complete_readouts != "off":
        common_flags.extend(["--complete-readouts", complete_readouts])
    if group_rank_cap is not None:
        common_flags.extend(["--group-rank-cap", str(group_rank_cap)])
    if rus_cap is not None:
        common_flags.extend(["--rus-cap", str(rus_cap)])

    # Pass 1: --dummy (always works regardless of W_peak)
    dummy_res = _run_pbc(
        qasm_path,
        [*common_flags, "--dummy", "--shots", str(dummy_shots), "--seed", str(seed)],
        timeout_s=timeout_s,
    )
    w_peak = int(dummy_res["live_probe"])

    result: Dict[str, Any] = {
        "name": name or qasm_path.stem,
        "qasm_path": str(qasm_path),
        "pbc_flags": common_flags,
        "fixed_full": fixed_full.to_dict(),
        "fixed_lightcone": fixed_lc.to_dict(),
        "pbc_dummy": dummy_res,
        "pbc_null_newest": None,
        "pbc_null_oldest": None,
        "pbc_exact_oldest": None,
    }

    # Pass 2: --null-backend --profile-latency when W_peak <= 31
    if w_peak <= 31 and profile_shots > 0:
        for pol, key, do_trace in [
            ("newest", "pbc_null_newest", False),
            ("oldest", "pbc_null_oldest", True),
        ]:
            result[key] = _run_pbc(
                qasm_path,
                [
                    *common_flags,
                    "--null-backend",
                    "--profile-latency",
                    "--pivot-policy",
                    pol,
                    "--shots",
                    str(profile_shots),
                    "--threads",
                    "1",
                    "--seed",
                    str(seed),
                ],
                timeout_s=timeout_s,
                trace_shot=do_trace,
            )

    # Pass 3: optional Born-rule --reference-backend check when W_peak <= 20
    if verify_exact and w_peak <= 20 and exact_shots > 0:
        result["pbc_exact_oldest"] = _run_pbc(
            qasm_path,
            [
                *common_flags,
                "--reference-backend",
                "--profile-latency",
                "--pivot-policy",
                "oldest",
                "--shots",
                str(exact_shots),
                "--threads",
                "1",
                "--seed",
                str(seed),
            ],
            timeout_s=timeout_s,
        )

    return result


def summarize_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a compact one-row comparison dict for table rendering."""
    ff = rec["fixed_full"]
    fl = rec["fixed_lightcone"]
    dm = rec["pbc_dummy"]
    old = rec.get("pbc_null_oldest")
    new = rec.get("pbc_null_newest")

    row: Dict[str, Any] = {
        "name": rec["name"],
        "orig_n": ff["n_qubits"],
        "lc_n": fl["n_active_qubits"],
        "orig_2q": ff["native_2q_gates"] if ff["native_2q_gates"] is not None else ff["n_2q"],
        "lc_2q": fl["n_2q"],
        "orig_depth": ff["total_depth"],
        "orig_2q_depth": ff["native_2q_depth"] if ff["native_2q_depth"] is not None else ff["two_qubit_depth"],
        "magic_in": dm.get("group_pass", {}).get("magic_in", dm["t_count"]),
        "magic_out": dm["t_count"],
        "w_peak": dm["live_probe"],
        "scheme1_cx": round(dm["compiled_cx"], 1),
        "compile_ms": round(dm["offline_compile_ms"], 1),
    }
    if old and "latency_profile" in old:
        lp_o = old["latency_profile"]
        sessions = max(1, int(lp_o.get("sessions", 1)))
        row["pbc_cx_old"] = round(lp_o["parity_cx"] / sessions, 1)
        row["pbc_1q_old"] = round((lp_o["basis_h"] + lp_o["basis_s"]) / sessions, 1)
        row["pbc_reads"] = round(lp_o["read_release"] / sessions, 1)
        row["pbc_fb_reads"] = round(lp_o["feedback_reads"] / sessions, 1)
        row["pbc_frm_reads"] = round(lp_o["frame_only_reads"] / sessions, 1)
        ql_o = lp_o.get("qubit_lifetime_steps", {})
        row["age_mean"] = round(ql_o.get("mean", 0.0), 2)
        row["age_p95_old"] = ql_o.get("p95")
        row["age_max_old"] = ql_o.get("max")
        row["ctrl_p50_us"] = lp_o.get("inter_step_ctrl_us", {}).get("p50")
    if new and "latency_profile" in new:
        lp_n = new["latency_profile"]
        sessions_n = max(1, int(lp_n.get("sessions", 1)))
        row["pbc_cx_new"] = round(lp_n["parity_cx"] / sessions_n, 1)
        ql_n = lp_n.get("qubit_lifetime_steps", {})
        row["age_max_new"] = ql_n.get("max")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("qasm", type=Path, help="Input OpenQASM 2 circuit")
    ap.add_argument("--name", default=None)
    ap.add_argument("--mode", choices=["reorder", "two-sided", "free-groups"], default="reorder")
    ap.add_argument("--min-area", action="store_true")
    ap.add_argument("--complete-readouts", choices=["off", "z", "xyz"], default="off")
    ap.add_argument("--group-rank-cap", type=int, default=None)
    ap.add_argument("--dummy-shots", type=int, default=20)
    ap.add_argument("--profile-shots", type=int, default=50)
    ap.add_argument("--verify-exact", action="store_true")
    ap.add_argument("--exact-shots", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--native-2q", type=int, default=None)
    ap.add_argument("--native-2q-depth", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rec = benchmark_circuit(
        args.qasm,
        name=args.name,
        mode=args.mode,
        min_area=args.min_area,
        complete_readouts=args.complete_readouts,
        group_rank_cap=args.group_rank_cap,
        dummy_shots=args.dummy_shots,
        profile_shots=args.profile_shots,
        verify_exact=args.verify_exact,
        exact_shots=args.exact_shots,
        seed=args.seed,
        timeout_s=args.timeout,
        native_2q_gates=args.native_2q,
        native_2q_depth=args.native_2q_depth,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(summarize_row(rec), indent=2))


if __name__ == "__main__":
    main()
