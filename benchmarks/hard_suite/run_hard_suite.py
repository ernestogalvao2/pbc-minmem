#!/usr/bin/env python3
"""Run Task 1 and Task 2 (--cap) benchmarks across the 13-circuit hard_suite.

Default output goes to build/hard_suite_results.json so tracked artifacts are never
overwritten unintentionally. Pass --out benchmarks/hard_suite/hard_suite_results.json
to refresh the recorded results.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent.parent
PBC_BIN = REPO_ROOT / "build" / "pbc"

CIRCUITS: List[Tuple[str, str, str]] = [
    ("tvt_parity_lock_n16", "causal_minimal_depth", "T-depth 2 parity-lock V sandwich (n=16, t=32)"),
    ("tvt_parity_lock_n32", "causal_minimal_depth", "T-depth 2 parity-lock V sandwich (n=32, t=64)"),
    ("butterfly_sandwich_n16_L4", "causal_log_depth", "4-layer T^16 butterfly sandwich (n=16, t=64)"),
    ("randcode_tiqp_n16_t48", "commuting_matroid", "Random dense code T-IQP (n=16, t=48)"),
    ("cs_iqp_G18_rand_native", "commuting_graph_block", "Random G(18, 1/2) native CS-IQP (n=18, 75 CS)"),
    ("ccz_iqp_n15_K45_native", "commuting_hypergraph_block", "3-uniform hypergraph native CCZ-IQP (n=15, 45 CCZ)"),
    ("sqrt_iswap_4x4_d4", "noncliff_2q_grid", "4x4 2D grid sqrt(iSWAP) d=4 (n=16, 192 T)"),
    ("fsim_rus_4x4_d3", "noncliff_2q_rus", "4x4 2D grid continuous fSim(0.41,0.37) RUS d=3 (n=16)"),
    ("fermi_hubbard_jw_n16_r2", "algorithmic_jw", "2x4 spinful Fermi-Hubbard JW r=2 (pi/4, n=16)"),
    ("syk_w4_n16_t48", "algorithmic_nonlocal", "Weight-4 SYK Pauli Trotter (n=16, t=48)"),
    ("qaoa_sk_rus_K16_p1", "algorithmic_rus_dense", "SK continuous-angle QAOA K_16 p=1 (n=16)"),
    ("s4_hardest_ro_exact_n10_t42", "m1_ro_exact_barrier", "Random Pauli axes m=1 (n=10, t=42, EXACT C_mix2>1)"),
    ("randpauli_n12_t48_m1", "m1_ro_cap_barrier", "Random Pauli axes m=1 (n=12, t=48, Fourier CAPPED)"),
]

def run_json(cmd: List[str], timeout: float = 45.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "status": "timeout", "error": "timeout", "wall_s": round(time.perf_counter() - t0, 3)}
    wall_s = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        low = err.lower()
        status = (
            "infeasible_max_v"
            if ("no virtual set" in low or "max-v" in low or "max_v" in low or "search limits" in low)
            else "error"
        )
        return {"ok": False, "status": status, "error": err[-220:], "wall_s": wall_s}
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            d = json.loads(s)
            d["ok"] = True
            d["status"] = "ok"
            d["wall_s"] = wall_s
            return d
    return {"ok": False, "status": "no_json", "error": proc.stdout[-300:], "wall_s": wall_s}

def compute_ceil(n: int, m: int, d: Dict[str, Any]) -> Tuple[int, int]:
    n_cs = d.get("n_cs", 0)
    n_ccz = d.get("n_ccz", 0)
    n_rot = d.get("n_rot", 0)
    gp = d.get("group_pass", {})
    magic_out = gp.get("magic_out", d.get("t_count", 0))
    b_max = 3 if n_ccz > 0 else (2 if n_cs > 0 else 1)
    g_eff = magic_out if n_rot == 0 else (magic_out + n_rot)
    if g_eff <= 0:
        return b_max, 0
    return b_max, min(n + b_max, g_eff // 2 + b_max, (g_eff + m) // 3 + b_max)

def make_single_obs_qasm(qasm_path: Path, obs: str) -> Tuple[str, int]:
    """Rewrite a full-readout QASM file to measure either Z_0 or global parity Z_0..Z_{n-1}."""
    raw = qasm_path.read_text().splitlines()
    n = 0
    out: List[str] = []
    for line in raw:
        s = line.strip()
        if s.startswith("qreg "):
            m = re.search(r"\[(\d+)\]", s)
            if m:
                n = int(m.group(1))
            out.append(line)
        elif s.startswith("creg "):
            out.append("creg c[1];")
        elif s.startswith("measure "):
            continue
        else:
            out.append(line)
    if obs == "z0":
        out.append("measure q[0] -> c[0];")
    elif obs == "parity_all":
        for i in range(1, n):
            out.append(f"cx q[{i}],q[0];")
        out.append("measure q[0] -> c[0];")
    else:
        raise ValueError(obs)
    return "\n".join(out) + "\n", n

def parse_data_n(qasm_path: Path) -> int:
    for line in qasm_path.read_text().splitlines():
        s = line.strip()
        if s.startswith("qreg "):
            m = re.search(r"\[(\d+)\]", s)
            if m:
                return int(m.group(1))
    raise ValueError(f"no qreg in {qasm_path}")

def run_task1_suite() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    print(f"=== Task 1: hard_suite ({len(CIRCUITS)} circuits) ===", flush=True)
    for name, barrier, desc in CIRCUITS:
        qpath = str(SUITE_DIR / f"{name}.qasm")
        base = [str(PBC_BIN), "--task1", qpath, "--mbqc", "--shots", "1", "--seed", "7", "--json", "-"]
        r_none = run_json(base + ["--dummy"])
        r_ts = run_json(base + ["--two-sided", "--complete-readouts", "joint", "--dummy"])
        r_re = run_json(base + ["--reorder", "--complete-readouts", "joint", "--dummy"])
        assert r_none["ok"] and r_ts["ok"] and r_re["ok"], f"Task 1 failed for {name}: {r_none} {r_ts} {r_re}"
        n = parse_data_n(Path(qpath))
        m = len(next(iter(r_re["histogram"].keys())))
        b_max, ceil = compute_ceil(n, m, r_re)
        gp = r_re.get("group_pass", {})
        row: Dict[str, Any] = {
            "name": name,
            "barrier": barrier,
            "description": desc,
            "n": n,
            "m": m,
            "b_max": b_max,
            "n_rot": r_re.get("n_rot", 0),
            "magic_in": gp.get("magic_in", r_re.get("t_count", 0)),
            "magic_out": gp.get("magic_out", r_re.get("t_count", 0)),
            "w_none": r_none["live_probe"],
            "w_two_sided": r_ts["live_probe"],
            "w_reorder": r_re["live_probe"],
            "W_ceil_exact": ceil,
            "sat_ratio": round(r_re["live_probe"] / ceil, 3) if ceil > 0 else 0.0,
            "compile_ms_re": round(r_re.get("offline_compile_ms", 0.0), 2),
        }
        if m == 1:
            r_ro = run_json(base + ["--reorder", "--complete-readouts", "joint", "--readout-only-m1", "--ro-max-states", "200000"], timeout=30.0)
            if r_ro["ok"] and "readout_only_m1" in r_ro:
                ro = r_ro["readout_only_m1"]
                row.update({
                    "ro_method": ro.get("method"),
                    "ro_w_sim": ro.get("w_sim"),
                    "ro_c_mix2": ro.get("c_mix2"),
                    "ro_c_block": ro.get("c_block"),
                    "ro_fourier_status": ro.get("fourier_status"),
                    "ro_fourier_support": ro.get("fourier_support"),
                    "ro_exact_exp_o": ro.get("exact_exp_o"),
                })
        rows.append(row)
        extra = f" | RO={row['ro_method']}/W={row['ro_w_sim']}/{row['ro_fourier_status']}" if "ro_method" in row else ""
        print(f"  {name:30s} n={n:2d} m={m:2d} M={row['magic_in']}->{row['magic_out']}"
              + (f"({row['n_rot']}r)" if row["n_rot"] > 0 else "")
              + f" W={row['w_none']}/{row['w_two_sided']}/{row['w_reorder']} (ceil={ceil}, sat={row['sat_ratio']:.2f}){extra}", flush=True)
    return rows

def run_task2_suite(task2_timeout: float = 20.0) -> List[Dict[str, Any]]:
    targets = [
        ("s4_hardest_ro_exact_n10_t42", "native_m1", None),
        ("randpauli_n12_t48_m1", "native_m1", None),
        ("tvt_parity_lock_n16", "parity_all", [1, 2, 4]),
        ("syk_w4_n16_t48", "z0", [1, 2]),
        ("fermi_hubbard_jw_n16_r2", "z0", [1, 2, 3]),
        ("sqrt_iswap_4x4_d4", "z0", [1, 2]),
        ("cs_iqp_G18_rand_native", "parity_all", [1, 2]),
    ]
    rows: List[Dict[str, Any]] = []
    print("\n=== Task 2 (--cap, adaptive, opt-sampling, eps=0.05, 99%, max-v=16) ===", flush=True)
    for name, obs_mode, explicit_deltas in targets:
        qpath = SUITE_DIR / f"{name}.qasm"
        tmp_path: Optional[str] = None
        if obs_mode == "native_m1":
            eval_path = str(qpath)
        else:
            qasm_str, _ = make_single_obs_qasm(qpath, obs_mode)
            fd, tmp_path = tempfile.mkstemp(suffix=".qasm")
            with os.fdopen(fd, "w") as f:
                f.write(qasm_str)
            eval_path = tmp_path
        try:
            r_nat = run_json([
                str(PBC_BIN), "--task1", eval_path, "--mbqc", "--reorder",
                "--complete-readouts", "joint", "--dummy", "--shots", "1", "--seed", "7", "--json", "-",
            ])
            w_nat = r_nat["live_probe"] if r_nat["ok"] else -1
            b_max, _ = compute_ceil(r_nat["q_count"], 1, r_nat) if r_nat["ok"] else (1, 0)
            deltas = explicit_deltas if explicit_deltas is not None else [1, 2, 3]
            caps = [w_nat - d for d in deltas if (w_nat - d) >= b_max]
            if not caps and w_nat > b_max:
                caps = [w_nat - 1]
            print(f"  Target {name} [{obs_mode}] W_nat={w_nat} b_max={b_max} -> caps={caps}", flush=True)
            if not caps:
                rows.append({
                    "name": name, "obs_mode": obs_mode, "W_nat": w_nat, "cap": None,
                    "status": "skipped_low_width", "wall_s": 0.0,
                })
                continue
            for cap in caps:
                cmd = [
                    str(PBC_BIN), "--task2", eval_path, "--cap", str(cap),
                    "--adaptive", "--opt-sampling",
                    "--precision", "0.05", "--confidence", "0.99",
                    "--max-v", "16", "--seed", "7", "--null-backend", "--json", "-",
                ]
                r = run_json(cmd, timeout=task2_timeout)
                rec: Dict[str, Any] = {
                    "name": name,
                    "obs_mode": obs_mode,
                    "W_nat": w_nat,
                    "cap": cap,
                    "status": r["status"],
                    "wall_s": r["wall_s"],
                }
                if r["ok"]:
                    rec.update({
                        "l1_norm": r.get("l1_norm"),
                        "samples": r.get("samples"),
                        "static_samples_ref": r.get("static_samples_ref"),
                        "n_compiled": r.get("n_compiled"),
                        "used_adaptive": r.get("used_adaptive"),
                        "live_max": r.get("live_max"),
                        "t_red": r.get("t_red"),
                    })
                else:
                    err_lines = [ln.strip() for ln in r.get("error", "").splitlines() if ln.strip()]
                    rec["error"] = err_lines[-1] if err_lines else r.get("status", "error")
                rows.append(rec)
                if r["ok"]:
                    print(f"    cap={cap:2d}: ok  l1={rec.get('l1_norm')}  samples={rec.get('samples')} "
                          f"(static={rec.get('static_samples_ref')})  compiled={rec.get('n_compiled')}  "
                          f"live_max={rec.get('live_max')}  wall={rec['wall_s']}s", flush=True)
                else:
                    print(f"    cap={cap:2d}: {rec['status']}  ({rec.get('error', '')[-90:]})  wall={rec['wall_s']}s", flush=True)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
    return rows

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "build" / "hard_suite_results.json"))
    ap.add_argument("--skip-task2", action="store_true")
    ap.add_argument("--timeout", type=float, default=20.0, help="Per-run Task 2 wall timeout in seconds")
    args = ap.parse_args()
    if not PBC_BIN.exists():
        raise FileNotFoundError(f"pbc binary not found at {PBC_BIN}")
    t0 = time.perf_counter()
    t1 = run_task1_suite()
    t2 = [] if args.skip_task2 else run_task2_suite(args.timeout)
    out = {
        "binary": str(PBC_BIN.relative_to(REPO_ROOT)),
        "task2_timeout_s": args.timeout,
        "wall_s": round(time.perf_counter() - t0, 3),
        "task1": t1,
        "task2": t2,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path} in {out['wall_s']}s.", flush=True)

if __name__ == "__main__":
    main()
