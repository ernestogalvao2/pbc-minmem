#!/usr/bin/env python3
"""Exact matrix and statevector verification of H1, H2, and H3 OpenQASM 2 generators."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

GEN_DIR = Path(__file__).resolve().parent
HERO_ROOT = GEN_DIR.parent
sys.path.insert(0, str(GEN_DIR))
sys.path.insert(0, str(HERO_ROOT / "tools"))

from fixed_circuit_metrics import parse_qasm
from gen_ibm_ising import generate_ibm_ising_qasm
from gen_harvard_hiqp import emit_ccz, generate_hiqp_qasm
from gen_google_otoc import ADJOINT_1Q, SINGLE_Q_QASM, emit_iswap, generate_sycamore_otoc_qasm

PBC_BINARY = Path(__file__).resolve().parents[3] / "build" / "pbc"

# Basic 1q/2q/3q matrices
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
S = np.diag([1.0, 1j])
SDG = np.diag([1.0, -1j])
T = np.diag([1.0, np.exp(1j * math.pi / 4)])
TDG = np.diag([1.0, np.exp(-1j * math.pi / 4)])
G1Q = {"h": H, "s": S, "sdg": SDG, "x": X, "z": Z, "t": T, "tdg": TDG}


def same_up_to_phase(A: np.ndarray, B: np.ndarray, tol: float = 1e-12) -> bool:
    idx = np.argmax(np.abs(B))
    if abs(B.flat[idx]) < 1e-12 or abs(A.flat[idx]) < 1e-12:
        return False
    phase = A.flat[idx] / B.flat[idx]
    return float(np.max(np.abs(A - phase * B))) < tol


def simulate_statevector(qasm_text: str) -> np.ndarray:
    """Exact dense numpy statevector simulator for small verification circuits (<= 14q)."""
    c = parse_qasm(qasm_text)
    assert c.n_qubits <= 14, f"Too wide for dense check: {c.n_qubits}"
    sv = np.zeros((2,) * c.n_qubits, dtype=complex)
    sv[(0,) * c.n_qubits] = 1.0

    for op in c.gates:
        g = op.name
        qs = op.qubits
        if g in G1Q:
            sv = np.tensordot(G1Q[g], sv, axes=([1], [qs[0]]))
            sv = np.moveaxis(sv, 0, qs[0])
        elif g == "cx":
            ctrl, tgt = qs
            sl1 = [slice(None)] * c.n_qubits
            sl1[ctrl] = 1
            sv[tuple(sl1)] = np.flip(sv[tuple(sl1)], axis=tgt if tgt < ctrl else tgt - 1)
        elif g == "cz":
            a, b = qs
            sl = [slice(None)] * c.n_qubits
            sl[a] = 1; sl[b] = 1
            sv[tuple(sl)] *= -1.0
        elif g == "ccz":
            a, b, d = qs
            sl = [slice(None)] * c.n_qubits
            sl[a] = 1; sl[b] = 1; sl[d] = 1
            sv[tuple(sl)] *= -1.0
        else:
            raise ValueError(f"Unsupported gate in verifier: {g}")
    return sv.reshape(-1)


def seq_unitary(lines: list[str], n: int) -> np.ndarray:
    """Compute exact 2^n x 2^n unitary of a small OpenQASM snippet."""
    cols = []
    for basis in range(1 << n):
        init = []
        for q in range(n):
            if (basis >> (n - 1 - q)) & 1:
                init.append(f"x q[{q}];")
        qasm = f"OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[{n}];\ncreg c[1];\n" + "\n".join(init + lines) + "\nmeasure q[0] -> c[0];\n"
        cols.append(simulate_statevector(qasm))
    return np.column_stack(cols)


def check_gate_matrices() -> None:
    # 1. R_X(pi/4) and R_ZZ(-pi/2)
    U_rx = seq_unitary(["h q[0];", "t q[0];", "h q[0];"], 1)
    ref_rx = math.cos(math.pi / 8) * I2 - 1j * math.sin(math.pi / 8) * X
    assert same_up_to_phase(U_rx, ref_rx), "R_X(pi/4) mismatch"

    U_rzz = seq_unitary(["cz q[0],q[1];", "sdg q[0];", "sdg q[1];"], 2)
    ref_rzz = np.diag([np.exp(1j * math.pi / 4), np.exp(-1j * math.pi / 4),
                       np.exp(-1j * math.pi / 4), np.exp(1j * math.pi / 4)])
    assert same_up_to_phase(U_rzz, ref_rzz), "R_ZZ(-pi/2) mismatch"

    # 2. CCZ native vs tsynth
    ts_lines: list[str] = []
    emit_ccz(ts_lines, 0, 1, 2, "tsynth")
    U_ccz_ts = seq_unitary(ts_lines, 3)
    ref_ccz = np.diag([1, 1, 1, 1, 1, 1, 1, -1]).astype(complex)
    assert same_up_to_phase(U_ccz_ts, ref_ccz), "CCZ tsynth mismatch"

    # 3. iSWAP = U_FSIM(pi/2, 0) and inverse
    isw_fwd: list[str] = []; emit_iswap(isw_fwd, 0, 1, inverse=False)
    isw_inv: list[str] = []; emit_iswap(isw_inv, 0, 1, inverse=True)
    U_isw = seq_unitary(isw_fwd, 2)
    U_isw_dag = seq_unitary(isw_inv, 2)
    ref_isw = np.array([[1, 0, 0, 0], [0, 0, -1j, 0], [0, -1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert same_up_to_phase(U_isw, ref_isw), f"iSWAP mismatch:\n{U_isw}"
    assert same_up_to_phase(U_isw_dag, ref_isw.conj().T), "iSWAP^dag mismatch"
    assert same_up_to_phase(U_isw @ U_isw_dag, np.eye(4)), "iSWAP * iSWAP^dag != I"

    # 4. All 8 single-qubit OTOC gates sqrt(+-X), sqrt(+-Y), sqrt(+-W), sqrt(+-V)
    W = (X + Y) / math.sqrt(2)
    V = (X - Y) / math.sqrt(2)
    axes = {"X+": (X, +1), "X-": (X, -1), "Y+": (Y, +1), "Y-": (Y, -1),
            "W+": (W, +1), "W-": (W, -1), "V+": (V, +1), "V-": (V, -1)}
    for name, (axis, sgn) in axes.items():
        ref = math.cos(math.pi / 4) * I2 - 1j * sgn * math.sin(math.pi / 4) * axis
        U_g = seq_unitary([f"{op} q[0];" for op in SINGLE_Q_QASM[name]], 1)
        assert same_up_to_phase(U_g, ref), f"1Q gate {name} mismatch:\n{U_g}\nvs\n{ref}"
        U_adj = seq_unitary([f"{op} q[0];" for op in SINGLE_Q_QASM[ADJOINT_1Q[name]]], 1)
        assert same_up_to_phase(U_g @ U_adj, I2), f"{name} * adj != I"
    print("[PASS] All 1q, 2q (R_ZZ, iSWAP), and 3q (CCZ tsynth) gate matrices verified to <1e-12.")


def _clifford_eval_z_expectation(qasm_text: str) -> int:
    """Exact Heisenberg backward Clifford propagation of Z_{meas} through a Clifford QASM circuit.

    Returns +1 if <Z_meas> = +1, -1 if <Z_meas> = -1, or 0 if not Z-diagonal on |0...0>.
    """
    c = parse_qasm(qasm_text)
    assert len(c.measures) == 1
    p = [0] * c.n_qubits  # 0:I, 1:X, 2:Y, 3:Z
    p[c.measures[0][0]] = 3
    sgn = 1
    for op in reversed(c.gates):
        g = op.name
        qs = op.qubits
        # Backward: P -> G^dag P G
        if g == "h":
            q = qs[0]
            if p[q] == 1: p[q] = 3
            elif p[q] == 3: p[q] = 1
            elif p[q] == 2: sgn = -sgn
        elif g == "s":
            # S^dag X S = -Y, S^dag Y S = +X, S^dag Z S = Z
            q = qs[0]
            if p[q] == 1: p[q] = 2; sgn = -sgn
            elif p[q] == 2: p[q] = 1
        elif g == "sdg":
            # S X S^dag = +Y, S Y S^dag = -X
            q = qs[0]
            if p[q] == 1: p[q] = 2
            elif p[q] == 2: p[q] = 1; sgn = -sgn
        elif g == "cx":
            a, b = qs
            pa, pb = p[a], p[b]
            # CX^dag (P_a x P_b) CX: X_a -> X_a X_b, Z_b -> Z_a Z_b
            # Use exact 2-qubit multiplication via X/Z bits
            xa, za = (pa in (1, 2)), (pa in (2, 3))
            xb, zb = (pb in (1, 2)), (pb in (2, 3))
            # Check phase flip: Y_a Y_b -> -Z_a X_b? Better: table lookup on (pa, pb)
            # X_a I_b -> X_a X_b; I_a Z_b -> Z_a Z_b; Z_a I_b -> Z_a I_b; I_a X_b -> I_a X_b
            # Multiply generators using Y = i X Z:
            # Explicit exact 16-entry table for CX^dag (pa, pb) CX = s * (pa', pb'):
            tbl = {
                (0,0):(1,0,0),(0,1):(1,0,1),(0,2):(1,3,2),(0,3):(1,3,3),
                (1,0):(1,1,1),(1,1):(1,1,0),(1,2):(-1,2,3),(1,3):(1,2,2),
                (2,0):(1,2,1),(2,1):(1,2,0),(2,2):(1,1,3),(2,3):(-1,1,2),
                (3,0):(1,3,0),(3,1):(1,3,1),(3,2):(1,0,2),(3,3):(1,0,3),
            }
            ds, p[a], p[b] = tbl[(pa, pb)]
            sgn *= ds
        elif g == "cz":
            a, b = qs
            pa, pb = p[a], p[b]
            tbl = {
                (0,0):(1,0,0),(0,1):(1,3,1),(0,2):(1,3,2),(0,3):(1,0,3),
                (1,0):(1,1,3),(1,1):(1,2,2),(1,2):(-1,2,1),(1,3):(1,1,0),
                (2,0):(1,2,3),(2,1):(-1,1,2),(2,2):(1,1,1),(2,3):(1,2,0),
                (3,0):(1,3,0),(3,1):(1,0,1),(3,2):(1,0,2),(3,3):(1,3,3),
            }
            ds, p[a], p[b] = tbl[(pa, pb)]
            sgn *= ds
        else:
            raise ValueError(f"Non-Clifford gate in Clifford check: {g}")
    if any(x in (1, 2) for x in p):
        return 0
    return sgn


def check_h1_ibm_clifford_stabilizers() -> None:
    """Verify exact 127q ibm_kyiv O10 (+1) and O17 (-1) at theta_h=pi/2 (full & LC)."""
    for obs, expected_val in [("O10", +1), ("O17", -1)]:
        for lc in (False, True):
            qasm, _ = generate_ibm_ising_qasm(
                chip="eagle127", steps=5, observable_name=obs, theta="pi2", lightcone_prune=lc
            )
            val = _clifford_eval_z_expectation(qasm)
            assert val == expected_val, f"IBM {obs} (lc={lc}) got {val}, expected {expected_val}"
    print("[PASS] H1 IBM 127q O10 (+1) and O17 (-1) QASM verified exactly at theta_h=pi/2 (full & LC).")


def check_h2_hiqp_native_vs_tsynth() -> None:
    q_nat, m_nat = generate_hiqp_qasm(h_dim=2, hyperdepth=1, ccz_mode="native", seed=2024)
    q_ts, m_ts = generate_hiqp_qasm(h_dim=2, hyperdepth=1, ccz_mode="tsynth", seed=2024)
    sv_nat = simulate_statevector(q_nat)
    sv_ts = simulate_statevector(q_ts)
    assert same_up_to_phase(sv_nat, sv_ts), "12q hIQP native vs tsynth statevector mismatch"
    assert m_nat["n_qubits"] == 12 and m_nat["n_ccz"] == 8 and m_nat["n_logical_2q"] == 20

    _, m48 = generate_hiqp_qasm(h_dim=4, hyperdepth=1, ccz_mode="native", seed=2024)
    assert m48["n_qubits"] == 48 and m48["n_ccz"] == 48 and m48["n_logical_2q"] == 228, f"48q mismatch: {m48}"
    print("[PASS] H2 Harvard/QuEra 12q native==tsynth statevector verified & 48q counts (48 CCZ, 228 2q) exact.")


def check_h3_google_otoc_lightcone_and_echo() -> None:
    # 8-qubit (2x4) patch: verify LC-filtered == full OTOC expectation to 1e-12
    q_full, mf = generate_sycamore_otoc_qasm(
        cycles=4, n_nonclifford_u=6, q_a_coord=(0, 0), q_1_coord=(0, 1), q_b_coord=(1, 3),
        lightcone_filter=False, seed=42, grid_shape=(2, 4),
    )
    q_lc, ml = generate_sycamore_otoc_qasm(
        cycles=4, n_nonclifford_u=6, q_a_coord=(0, 0), q_1_coord=(0, 1), q_b_coord=(1, 3),
        lightcone_filter=True, seed=42, grid_shape=(2, 4),
    )
    sv_f = simulate_statevector(q_full).reshape((2,) * mf["n_qubits_emitted"])
    sv_l = simulate_statevector(q_lc).reshape((2,) * ml["n_qubits_emitted"])
    # Q_a is always mapped to q[0] since (0,0) is index 0
    p1_f = float(np.sum(np.abs(sv_f[1, ...]) ** 2))
    p1_l = float(np.sum(np.abs(sv_l[1, ...]) ** 2))
    assert abs(p1_f - p1_l) < 1e-12, f"OTOC LC mismatch: full={p1_f} vs lc={p1_l}"

    # Verify N_D=0 Clifford OTOC gives exact {0, 1} probability (OTOC in {-1, +1})
    q_cl, mc = generate_sycamore_otoc_qasm(
        cycles=4, n_nonclifford_u=0, q_a_coord=(0, 0), q_1_coord=(0, 1), q_b_coord=(1, 2),
        lightcone_filter=True, seed=42, grid_shape=(2, 4),
    )
    sv_cl = simulate_statevector(q_cl).reshape((2,) * mc["n_qubits_emitted"])
    p1_cl = float(np.sum(np.abs(sv_cl[1, ...]) ** 2))
    assert min(abs(p1_cl), abs(p1_cl - 1.0)) < 1e-12, f"Clifford OTOC not +-1: p1={p1_cl}"

    # Verify Loschmidt echo (no butterfly X -> p1 == 0, OTOC == +1)
    q_echo = "\n".join(l for l in q_full.splitlines() if not l.startswith("x "))
    sv_e = simulate_statevector(q_echo).reshape((2,) * mf["n_qubits_emitted"])
    p1_e = float(np.sum(np.abs(sv_e[1, ...]) ** 2))
    assert p1_e < 1e-12, f"Loschmidt echo failed: p1={p1_e}"
    print(f"[PASS] H3 Google Sycamore OTOC verified: full==LC (p1={p1_f:.6f}), Clifford +-1, Loschmidt echo p1={p1_e:.2e}.")


if __name__ == "__main__":
    (HERO_ROOT / "runs").mkdir(parents=True, exist_ok=True)
    check_gate_matrices()
    check_h1_ibm_clifford_stabilizers()
    check_h2_hiqp_native_vs_tsynth()
    check_h3_google_otoc_lightcone_and_echo()
    print("\nALL GENERATOR VERIFICATIONS PASSED.")
