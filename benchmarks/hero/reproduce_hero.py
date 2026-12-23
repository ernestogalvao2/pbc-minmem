#!/usr/bin/env python3
"""Self-contained reproducibility driver for published hardware benchmarks in PBC-MinMem.

Verifies exact circuit generators (IBM Eagle/Heron kicked Ising, Harvard-QuEra hIQP,
Google Sycamore/Willow OTOCs, Quantinuum Helios RCS), continuous-angle RUS synthesis,
and arbitrary-width destructive profiling against the local `build/pbc` binary.

Usage (from repository root after `make -j4 pbc`):
  python3 benchmarks/hero/reproduce_hero.py --quick
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERO_DIR = Path(__file__).resolve().parent
REPO_ROOT = HERO_DIR.parents[1]
PBC_BIN = REPO_ROOT / "build" / "pbc"

sys.path.insert(0, str(HERO_DIR / "generators"))


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n==> {label}", flush=True)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise SystemExit(f"FAILED ({label}) after {dt:.1f}s with exit code {p.returncode}")
    print(f"    PASS ({dt:.1f}s)", flush=True)


def run_smoke_hero() -> None:
    """Quick end-to-end exact sampling smoke test on three headline hardware circuits."""
    from gen_google_otoc import generate_sycamore_otoc_qasm
    from gen_ibm_ising import generate_ibm_ising_qasm

    cases = [
        (
            "IBM Eagle O17 d=5 (59q Pauli LC, 200T, 100 exact shots)",
            generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O17", theta="pi4", lightcone_prune=True)[0],
            ["--reorder", "--complete-readouts", "joint"],
            10,
            100,
        ),
        (
            "Google Sycamore 53q OTOC (K=20, N_D=24, seed=2028, joint, 100 exact shots)",
            generate_sycamore_otoc_qasm(cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2028)[0],
            ["--reorder", "--complete-readouts", "joint"],
            5,
            100,
        ),
        (
            "Google Sycamore 53q OTOC (K=20, N_D=24, seed=2028, xyz, 100 exact shots)",
            generate_sycamore_otoc_qasm(cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2028)[0],
            ["--reorder", "--complete-readouts", "xyz"],
            10,
            100,
        ),
        (
            "Google Sycamore 53q OTOC (K=18, N_D=50, seed=2021, joint, 100 exact shots)",
            generate_sycamore_otoc_qasm(cycles=18, n_nonclifford_u=50, q_b_coord=(4, 7), lightcone_filter=True, seed=2021)[0],
            ["--reorder", "--complete-readouts", "joint"],
            9,
            100,
        ),
    ]
    print("\n==> Headline published-circuit exact sampling checks", flush=True)
    for label, qasm, flags, expected_w, shots in cases:
        with tempfile.TemporaryDirectory(prefix="pbc-hero-") as td:
            (Path(td) / "circ.qasm").write_text(qasm)
            js = Path(td) / "out.json"
            t0 = time.perf_counter()
            subprocess.run(
                [str(PBC_BIN), "--task1", td + "/", "circ", "--mbqc", *flags,
                 "--shots", str(shots), "--threads", "1", "--seed", "7", "--json", str(js)],
                check=True, capture_output=True, text=True,
            )
            dt = time.perf_counter() - t0
            d = json.loads(js.read_text())
            w = int(d.get("sv_max_live") or d.get("live_probe"))
            if w != expected_w:
                raise AssertionError(f"Expected W={expected_w}, got W={w}")
            print(f"    PASS {label}: W_peak={w}, wall={dt*1000:.1f}ms", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce PBC-MinMem published-hardware benchmark verifications.")
    ap.add_argument("--quick", action="store_true", help="Run exact generator/synthesis verifiers + headline smoke checks (~15s).")
    args = ap.parse_args()

    if not PBC_BIN.exists():
        raise SystemExit(f"Missing binary {PBC_BIN}. Run `make -j4 pbc` from the repository root first.")

    py = sys.executable
    run_step("Verify H1/H2/H3 OpenQASM generators (IBM, Harvard-QuEra, Sycamore)", [py, str(HERO_DIR / "generators" / "verify_generators.py")])
    run_step("Verify exact 2-T sqrt(iSWAP) & continuous-angle RUS synthesis", [py, str(HERO_DIR / "generators" / "verify_synthesis.py")])
    run_step("Validate arbitrary-width destructive profiler against C++ NullBackend", [py, str(HERO_DIR / "tools" / "wide_profiler.py"), "--validate"])
    run_smoke_hero()
    print("\nALL HERO REPRODUCIBILITY CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
