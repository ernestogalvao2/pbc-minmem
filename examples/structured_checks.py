#!/usr/bin/env python3
"""Reproduce and verify the curated structured-circuit benchmarks.

Python 3.9+, standard library only. Invoked by `make structured-check`.
Writes a structured JSON report to stdout and checks strict non-regression
and algorithmic compression invariants across all 14 fixtures in
`examples/structured/`.
"""
from pathlib import Path
import json
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build" / "pbc"
SDIR = ROOT / "examples" / "structured"


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def count_qreg(path):
    text = path.read_text()
    m = re.search(r"qreg\s+\w+\[(\d+)\];", text)
    return int(m.group(1)) if m else 0


def run_pbc(path, prepass, cr="off", shots=0, seed=7):
    cmd = [
        str(EXE), "--task1", str(path),
        "--reorder", "--prepass", prepass,
        "--seed", str(seed), "--threads", "1",
        "--json", "-",
    ]
    if cr != "off":
        cmd += ["--complete-readouts", cr]
    if shots <= 0:
        cmd += ["--null-backend", "--shots", "1"]
    else:
        cmd += ["--shots", str(shots)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


# (filename, family, complete_readouts, physical_shots, max_w_auto, max_mag_auto, expect_winner_in)
FIXTURES = [
    ("aqft_cop_pg_n32_b5.qasm",        "Catalytic PG AQFT (n=32, b=5)",     "joint", 0,   21, 800,  ("ssa", "ssa+resynth")),
    ("aqft_kmb_pg_n24_b2.qasm",        "KMB-2025 PG AQFT (n=24, b=2)",      "joint", 0,   16, 480,  ("ssa", "ssa+resynth")),
    ("bk_hubbard_1d_L16_d2.qasm",      "Bravyi-Kitaev 1D Hubbard (32q)",    "off",   256, 7,  152,  None),
    ("steane7_ising1d_k10.qasm",       "Steane [[7,1,3]] 1D Ising (70q)",   "off",   256, 4,  38,   None),
    ("vollaw_clif_ising1d_n64_m2.qasm","Vol-Law Clif-Dressed Ising (64q)",  "joint", 256, 6,  303,  None),
    ("cs_iqp_k16.qasm",                "Uniform K_16 CS-IQP",               "off",   256, 2,  17,   ("resynth", "ssa+resynth")),
    ("cs_iqp_g16_rand.qasm",           "Random G(16,1/2) CS-IQP (barrier)", "off",   0,   11, 118,  None),
    ("qaoa_k16_p1_cs.qasm",            "All-to-all K_16 CS-QAOA (p=1)",     "off",   0,   17, 35,   ("resynth", "ssa+resynth")),
    ("qrom_smooth_k5.qasm",            "Smooth Unary QROM (k=5)",           "joint", 256, 3,  3,    None),
    ("ea_mm_cubic_n10.qasm",           "EA-Scrambled MM# HSC (n=10)",       "off",   256, 0,  0,    ("resynth", "ssa+resynth")),
    ("dillon_psap_n8.qasm",            "Dillon PS_ap deg-4 HSC (barrier)",  "off",   256, 12, 621,  None),
    ("msd_15to1_phys15q.qasm",         "15-to-1 [[15,1,3]] MSD Factory",    "off",   256, 1,  1,    ("resynth", "ssa+resynth")),
    ("lcu_unif_k4_s6_4step.qasm",      "4-Step Uniform LCU TFIM (k=4)",     "joint", 0,   15, 180,  ("ssa+resynth",)),
    ("qsvt_tfim_k3_d4.qasm",           "QSVT Degree-4 1D TFIM (m=1)",       "joint", 256, 11, 95,   ("resynth", "ssa+resynth")),
]


def main():
    require(EXE.exists(), f"Missing binary {EXE}; run `make pbc` first.")
    rows = []
    for fn, family, cr, shots, max_w, max_mag, exp_win in FIXTURES:
        path = SDIR / fn
        require(path.exists(), f"Missing fixture {path}")
        q_raw = count_qreg(path)

        d_off = run_pbc(path, "off", cr=cr, shots=shots)
        d_aut = run_pbc(path, "auto", cr=cr, shots=shots)

        mag_in = d_off["group_pass"]["magic_in"]
        mag_off = d_off["group_pass"]["magic_out"]
        w_off = d_off["sv_max_live"]
        cx_off = int(round(d_off["compiled_cx"]))

        mag_aut = d_aut["group_pass"]["magic_out"]
        w_aut = d_aut["sv_max_live"]
        cx_aut = int(round(d_aut["compiled_cx"]))
        pp = d_aut.get("prepass", {})
        winner = pp.get("winner", "baseline")

        # Strict non-regression invariants (same backend, shots, and seed)
        require(mag_aut <= mag_off, f"{fn}: magic regressed {mag_off} -> {mag_aut}")
        require(w_aut <= w_off, f"{fn}: peak width regressed {w_off} -> {w_aut}")
        if winner == "baseline":
            require(mag_aut == mag_off and w_aut == w_off and cx_aut == cx_off,
                    f"{fn}: baseline winner differs from off ({mag_off},{w_off},{cx_off}) vs ({mag_aut},{w_aut},{cx_aut})")
        require(w_aut <= max_w, f"{fn}: expected W <= {max_w}, got {w_aut}")
        require(mag_aut <= max_mag, f"{fn}: expected magic <= {max_mag}, got {mag_aut}")
        if exp_win is not None:
            require(winner in exp_win, f"{fn}: expected winner in {exp_win}, got {winner}")

        # Honest barrier checks: random G(16,1/2) CS-IQP and Dillon PS_ap must NOT collapse
        if fn == "cs_iqp_g16_rand.qasm":
            require(w_aut >= 8, f"{fn}: random CS-IQP unexpectedly collapsed to W={w_aut}")
        if fn == "dillon_psap_n8.qasm":
            require(w_aut >= 10 and mag_aut >= 400, f"{fn}: Dillon PS_ap unexpectedly collapsed")

        # Deterministic exact output check on EA-scrambled MM# Hidden Shift
        if fn == "ea_mm_cubic_n10.qasm":
            hist = d_aut.get("histogram", {})
            require(hist == {"0010000010": shots},
                    f"{fn}: expected deterministic secret shift {{'0010000010': {shots}}}, got {hist}")

        rows.append({
            "fixture": fn,
            "family": family,
            "q_raw": q_raw,
            "complete_readouts": cr,
            "physical_shots": shots,
            "magic_in": mag_in,
            "off": {"magic_out": mag_off, "peak_live": w_off, "compiled_cx": cx_off},
            "auto": {
                "magic_out": mag_aut,
                "peak_live": w_aut,
                "compiled_cx": cx_aut,
                "winner": winner,
                "offline_compile_ms": round(d_aut["offline_compile_ms"], 2),
                "shots_wall_ms": round(d_aut["shots_wall_s"] * 1000.0, 2) if shots > 0 else None,
            },
        })

    report = {
        "schema": 1,
        "machine": platform.machine(),
        "system": platform.system(),
        "fixtures": rows,
    }
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
