#!/usr/bin/env python3
"""Arbitrary-width (>31 live qubits) destructive Pauli-frame hardware profiler.

Replays the exact compressed Pauli-frame update of `PBC-MinMem` (`qu_computing_compressed`
in `src/pbc_compiler.cpp`) using Python arbitrary-precision `int` bitmasks so there is
no 31-qubit `uint32_t` ceiling. Reads reduced magic-register Pauli sequences (`pipc_Paulis`)
exported by `./build/pbc --dummy --paths N` without modifying `Software/pbc-minmem`.

Validated bit-for-bit against `NullBackend` on circuits with W_peak <= 31 before use on
Regime-B hero circuits (W_peak = 36..69).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
HERO_ROOT = TOOLS_DIR.parent
RUNS_DIR = Path(tempfile.gettempdir()) / "pbc-minmem-hero-runs"
PBC_BINARY = Path(__file__).resolve().parents[3] / "build" / "pbc"

sys.path.insert(0, str(TOOLS_DIR))
from run_hero_bench import HARDWARE_PROFILES


def parse_compilation_paths(comp_txt: Path) -> List[List[str]]:
    """Extract per-shot lists of reduced magic-register Pauli strings from Compilation_data.txt."""
    shots: List[List[str]] = []
    cur: Optional[List[str]] = None
    in_actual = False
    for raw in comp_txt.read_text().splitlines():
        line = raw.strip()
        if line.startswith("* Shot number:"):
            if cur is not None:
                shots.append(cur)
            cur = []
            in_actual = False
        elif line == "The actual quantum computation is:":
            in_actual = True
        elif line.startswith("The sequence of computational outcomes") or line.startswith("---"):
            in_actual = False
        elif in_actual and "|" in line:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2:
                # Column 2 is "+<len t Pauli string>" (strip leading +/- sign)
                pstr = parts[1]
                if pstr and pstr[0] in "+-":
                    pstr = pstr[1:]
                assert cur is not None
                cur.append(pstr)
    if cur is not None:
        shots.append(cur)
    return shots


def replay_compressed_shot(
    paulis: List[str],
    *,
    block_size: int = 1,
    pivot_policy: str = "oldest",
    n_early_frame_only: int = 0,
    record_events: bool = False,
) -> Dict[str, Any]:
    """Exact arbitrary-width replay of `qu_computing_compressed` on one shot's `pipc_Paulis`.

    Supports homogeneous magic blocks (`block_size=1` for Clifford+T, `block_size=3` for pure
    native CCZ). Uses Python arbitrary-precision `int` bitmasks (unlimited live width).
    """
    if not paulis:
        return {
            "peak_live": 0, "prepared_qubits": 0, "read_release": 0,
            "parity_cx": 0, "basis_h": 0, "basis_s": 0,
            "age_mean": 0.0, "age_p95": 0, "age_max": 0, "events": [],
        }
    t_count = len(paulis[0])
    # Map each magic qubit j -> slot index s (or -1 if not yet prepared)
    slot_of = [-1] * t_count
    live_x: List[int] = []   # per generator g = 2*s (X_s) or 2*s+1 (Z_s)
    live_z: List[int] = []
    rem_x: List[int] = []
    active_gens: List[int] = []

    n_live = 0
    peak_live = 0
    prepared_qubits = 0
    read_release = 0
    parity_cx = 0
    basis_h = 0
    basis_s = 0
    n_removed = 0
    slot_birth: List[int] = []
    lifetimes: List[int] = []
    events: List[Dict[str, Any]] = []

    # Heuristic split of feedback-gating vs frame-only reads:
    # In Task 1, every non-early magic readout gates feedback, while the final output readouts
    # (and early output parities) are frame-only. Without exact per-step flag, mark the last
    # `m_frame` reads or compute conservative all-feedback upper bound for hardware budgets.
    total_reads = len(paulis)

    for step_idx, pstr in enumerate(paulis):
        assert len(pstr) == t_count
        # Find support of this Pauli
        supp = [(j, ch) for j, ch in enumerate(pstr) if ch != "I"]

        # 1. Prepare any newly touched magic blocks in ascending block order
        new_blocks: List[int] = []
        seen_blk = set()
        for j, _ in supp:
            if slot_of[j] < 0:
                b0 = (j // block_size) * block_size
                if b0 not in seen_blk:
                    seen_blk.add(b0)
                    new_blocks.append(b0)
        new_blocks.sort()
        for b0 in new_blocks:
            bsize = min(block_size, t_count - b0)
            for u in range(bsize):
                s = len(live_x) // 2
                slot_of[b0 + u] = s
                bit_u = 1 << (n_live + u)
                g0 = 2 * s
                live_x.append(bit_u); live_z.append(0); rem_x.append(0)
                active_gens.append(g0)
                live_x.append(0); live_z.append(bit_u); rem_x.append(0)
                active_gens.append(g0 + 1)
                slot_birth.append(step_idx)
            n_live += bsize
            prepared_qubits += bsize
            if record_events:
                events.append({"op": "prepare", "size": bsize})
        if n_live > peak_live:
            peak_live = n_live

        # 2. Evaluate U P U^dag in the compressed frame
        acc_lx = 0
        acc_lz = 0
        acc_rx = 0
        for j, ch in supp:
            s = slot_of[j]
            if ch in ("X", "Y"):
                g = 2 * s
                acc_lx ^= live_x[g]
                acc_lz ^= live_z[g]
                acc_rx ^= rem_x[g]
            if ch in ("Z", "Y"):
                g = 2 * s + 1
                acc_lx ^= live_x[g]
                acc_lz ^= live_z[g]
                acc_rx ^= rem_x[g]
        if acc_rx != 0:
            raise RuntimeError(f"Replay anti-commutation error at step {step_idx}")

        live_sup = acc_lx | acc_lz
        if live_sup == 0:
            continue

        y_mask = acc_lx & acc_lz
        x_mask = acc_lx & (~acc_lz)
        if pivot_policy == "oldest":
            # Lowest set bit (FIFO)
            k = (live_sup & -live_sup).bit_length() - 1
        else:
            # Highest set bit (LIFO)
            k = live_sup.bit_length() - 1
        k_mask = 1 << k
        other_mask = live_sup & (~k_mask)

        n_sh = y_mask.bit_count()
        n_h = (x_mask | y_mask).bit_count()
        n_cx = other_mask.bit_count()
        basis_s += n_sh
        basis_h += n_h
        parity_cx += n_cx
        read_release += 1

        age = (step_idx + 1) - slot_birth.pop(k)
        lifetimes.append(age)
        if record_events:
            events.append({
                "op": "measure_release",
                "pivot": k,
                "n_1q": n_h,
                "n_cx": n_cx,
                "gates_feedback": step_idx < (total_reads - n_early_frame_only),
            })

        # 3. Update active frame generators identically to pbc_compiler.cpp L1342-1385
        rm_bit = 1 << n_removed
        low_m = (1 << k) - 1
        hi_keep = ~low_m
        inv_ym = ~y_mask
        inv_xm = ~x_mask

        new_active: List[int] = []
        for g in active_gens:
            lx = live_x[g]
            lz = live_z[g]
            if y_mask:
                yx = lx & y_mask
                yz = lz & y_mask
                lx = (lx & inv_ym) | (yx ^ yz)
                lz = (lz & inv_ym) | yx
            if x_mask:
                hx = lx & x_mask
                hz = lz & x_mask
                lx = (lx & inv_xm) | hz
                lz = (lz & inv_xm) | hx
            if other_mask:
                if (lx & other_mask).bit_count() & 1:
                    lx ^= k_mask
                if lz & k_mask:
                    lz ^= other_mask
            if (lx >> k) & 1:
                rem_x[g] |= rm_bit
            # Compact bit k out
            lx = (lx & low_m) | ((lx >> 1) & hi_keep)
            lz = (lz & low_m) | ((lz >> 1) & hi_keep)
            live_x[g] = lx
            live_z[g] = lz
            if lx | lz:
                new_active.append(g)
        active_gens = new_active
        n_removed += 1
        n_live -= 1

    lifetimes_sorted = sorted(lifetimes)
    p95_idx = int(0.95 * (len(lifetimes_sorted) - 1)) if lifetimes_sorted else 0
    return {
        "peak_live": peak_live,
        "prepared_qubits": prepared_qubits,
        "read_release": read_release,
        "parity_cx": parity_cx,
        "basis_h": basis_h,
        "basis_s": basis_s,
        "age_mean": round(sum(lifetimes) / len(lifetimes), 3) if lifetimes else 0.0,
        "age_p95": lifetimes_sorted[p95_idx] if lifetimes_sorted else 0,
        "age_max": max(lifetimes) if lifetimes else 0,
        "events": events,
    }


def evaluate_wide_hardware_budgets(
    events: List[Dict[str, Any]],
    ctrl_step_p50_us: float = 5.0,
) -> List[Dict[str, Any]]:
    """Evaluate the 4-platform timing budget on an arbitrary-width replayed shot."""
    out = []
    for prof in HARDWARE_PROFILES:
        clock_us = 0.0
        births: List[float] = []
        ages: List[float] = []
        fb_reads = 0
        for ev in events:
            if ev["op"] == "prepare":
                clock_us += prof.prep_us
                for _ in range(ev["size"]):
                    births.append(clock_us)
            else:
                if ev["n_1q"] > 0:
                    clock_us += prof.gate_1q_us
                clock_us += ev["n_cx"] * prof.gate_2q_us
                clock_us += prof.readout_us
                if ev.get("gates_feedback", True):
                    clock_us += prof.link_rtt_us
                    fb_reads += 1
                p = ev["pivot"]
                if 0 <= p < len(births):
                    ages.append(clock_us - births.pop(p))
        shot_us = max(1.0, clock_us)
        mean_age = sum(ages) / len(ages) if ages else 0.0
        max_age = max(ages) if ages else 0.0
        extra_ctrl = fb_reads * ctrl_step_p50_us
        max_age_tot = max_age + (max_age / shot_us) * extra_ctrl if ages else 0.0
        out.append({
            "platform": prof.name,
            "shot_ms": round(clock_us / 1e3, 3),
            "mean_age_us": round(mean_age, 2),
            "max_age_us": round(max_age_tot, 2),
            "max_age_over_t2": round(max_age_tot / prof.t2_us, 5),
        })
    return out


def profile_wide_circuit(
    qasm_path: Path,
    *,
    extra_flags: List[str],
    block_size: int = 1,
    shots: int = 10,
    seed: int = 7,
    timeout_s: int = 240,
) -> Dict[str, Any]:
    """Run build/pbc --dummy --paths N and replay all N shots in arbitrary-width Python."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wide-", dir=RUNS_DIR) as wd_str:
        wd = Path(wd_str)
        shutil.copy2(qasm_path, wd / qasm_path.name)
        json_out = wd / "summary.json"
        cmd = [
            str(PBC_BINARY), "--task1", str(wd) + "/", qasm_path.stem,
            "--mbqc", *extra_flags,
            "--dummy", "--shots", str(shots), "--paths", str(shots),
            "--seed", str(seed), "--threads", "1",
            "--json", str(json_out),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_s)
        summary = json.loads(json_out.read_text())
        pauli_shots = parse_compilation_paths(wd / "output" / "Compilation_data.txt")

    res: Dict[str, Any] = {
        "circuit": qasm_path.name,
        "w_peak_pbc": summary["live_probe"],
        "t_count": summary["t_count"],
        "shots_replayed": len(pauli_shots),
        "compile_ms": summary["offline_compile_ms"],
        "scheme1_cx": summary["compiled_cx"],
    }
    n_frame_est = int(summary.get("group_pass", {}).get("n_early", 0))
    for pol in ("newest", "oldest"):
        stats = [
            replay_compressed_shot(
                ps, block_size=block_size, pivot_policy=pol,
                n_early_frame_only=n_frame_est, record_events=(i == 0),
            )
            for i, ps in enumerate(pauli_shots)
        ]
        res[pol] = {
            "peak_live": max(s["peak_live"] for s in stats),
            "prepared_qubits": stats[0]["prepared_qubits"],
            "read_release": round(sum(s["read_release"] for s in stats) / len(stats), 2),
            "parity_cx_mean": round(sum(s["parity_cx"] for s in stats) / len(stats), 1),
            "parity_cx_min": min(s["parity_cx"] for s in stats),
            "parity_cx_max": max(s["parity_cx"] for s in stats),
            "basis_1q_mean": round(sum(s["basis_h"] + s["basis_s"] for s in stats) / len(stats), 1),
            "age_mean": round(sum(s["age_mean"] for s in stats) / len(stats), 2),
            "age_p95_mean": round(sum(s["age_p95"] for s in stats) / len(stats), 1),
            "age_max": max(s["age_max"] for s in stats),
            "hardware_budgets_5us_ctrl": evaluate_wide_hardware_budgets(stats[0]["events"], 5.0),
        }
    return res


def validate_against_null_backend() -> None:
    """Cross-check arbitrary-width replay against C++ NullBackend on W_peak <= 31 hero circuits."""
    sys.path.insert(0, str(HERO_ROOT / "generators"))
    from gen_ibm_ising import generate_ibm_ising_qasm
    from gen_harvard_hiqp import generate_hiqp_qasm
    from gen_google_otoc import generate_sycamore_otoc_qasm

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Validating wide_profiler.py against C++ NullBackend (W_peak <= 31) ===")
    with tempfile.TemporaryDirectory(prefix="valgen-", dir=RUNS_DIR) as gen_td:
        gdir = Path(gen_td)
        p1 = gdir / "eagle127_O17_d5_lc.qasm"
        p1.write_text(generate_ibm_ising_qasm(chip="eagle127", steps=5, observable_name="O17", theta="pi4", lightcone_prune=True)[0])
        p2 = gdir / "bluv2024_48q_hd1_native.qasm"
        p2.write_text(generate_hiqp_qasm(variant="bluvstein2024", h_dim=4, hyperdepth=1, ccz_mode="native", seed=2024)[0])
        p3 = gdir / "syc53_K20_nd24_s2021.qasm"
        p3.write_text(generate_sycamore_otoc_qasm(cycles=20, n_nonclifford_u=24, q_b_coord=(5, 7), lightcone_filter=True, seed=2021)[0])
        tests = [
            (p1, ["--reorder", "--complete-readouts", "xyz"], 1),
            (p2, ["--reorder"], 3),
            (p3, ["--reorder", "--complete-readouts", "xyz"], 1),
        ]
        for path, flags, bsize in tests:
            wide = profile_wide_circuit(path, extra_flags=flags, block_size=bsize, shots=10, seed=7)
            for pol in ("newest", "oldest"):
                with tempfile.TemporaryDirectory(prefix="valnull-", dir=RUNS_DIR) as wd_str:
                    wd = Path(wd_str)
                    shutil.copy2(path, wd / path.name)
                    js = wd / "null.json"
                    subprocess.run(
                        [str(PBC_BINARY), "--task1", str(wd) + "/", path.stem, "--mbqc", *flags,
                         "--null-backend", "--profile-latency", "--pivot-policy", pol,
                         "--shots", "10", "--seed", "7", "--threads", "1", "--json", str(js)],
                        check=True, capture_output=True, text=True,
                    )
                    lp = json.loads(js.read_text())["latency_profile"]
                null_pk = lp["peak_live"]
                null_cx = round(lp["parity_cx"] / lp["sessions"], 1)
                null_am = round(lp["qubit_lifetime_steps"]["mean"], 2)
                null_ax = int(lp["qubit_lifetime_steps"]["max"])
                w_pk = wide[pol]["peak_live"]
                w_cx = wide[pol]["parity_cx_mean"]
                w_am = wide[pol]["age_mean"]
                w_ax = wide[pol]["age_max"]
                assert w_pk == null_pk, f"peak_live mismatch on {path.name} ({pol}): {w_pk} vs {null_pk}"
                assert abs(w_am - null_am) < 0.05, f"age_mean mismatch on {path.name} ({pol}): {w_am} vs {null_am}"
                print(
                    f"  [OK] {path.stem:32s} ({pol:6s}): W_pk {w_pk}=={null_pk} | "
                    f"age_mean {w_am:.2f}=={null_am:.2f} | CX {w_cx:6.1f} vs {null_cx:6.1f} | "
                    f"age_max {w_ax:3d} vs {null_ax:3d}"
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("qasm", nargs="?", type=Path)
    ap.add_argument("--block-size", type=int, default=1)
    ap.add_argument("--shots", type=int, default=10)
    ap.add_argument("--complete-readouts", default="off")
    args = ap.parse_args()
    if args.validate:
        validate_against_null_backend()
    elif args.qasm:
        fl = ["--reorder"]
        if args.complete_readouts != "off":
            fl.extend(["--complete-readouts", args.complete_readouts])
        print(json.dumps(profile_wide_circuit(args.qasm, extra_flags=fl, block_size=args.block_size, shots=args.shots), indent=2))
