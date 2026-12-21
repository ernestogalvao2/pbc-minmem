#!/usr/bin/env python3
"""Exact matrix, statevector, echo, and PBC-MinMem RUS verification of Session 5 synthesis generators."""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import numpy as np

GEN_DIR = Path(__file__).resolve().parent
HERO_ROOT = GEN_DIR.parent
sys.path.insert(0, str(GEN_DIR))
sys.path.insert(0, str(HERO_ROOT / "tools"))

from fixed_circuit_metrics import parse_qasm
from verify_generators import G1Q, I2, X, Y, Z, same_up_to_phase
from gen_synthesis_bench import (
    emit_sqrt_iswap,
    emit_willow_iswap_like,
    generate_helios_rcs_qasm,
    generate_ibm_continuous_qasm,
    generate_sycamore_sqrt_iswap_otoc,
    generate_willow_otoc_qasm,
)

PBC_BINARY = Path(__file__).resolve().parents[3] / "build" / "pbc"


def simulate_statevector_with_rz(qasm_text: str) -> np.ndarray:
    """Exact dense numpy statevector simulator supporting OpenQASM 2 + rz(theta) = diag(1, e^{i theta})."""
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
        elif g.startswith(("rz(", "p(", "u1(")):
            ang = float(g.split("(", 1)[1].rstrip(")"))
            mat = np.diag([1.0, np.exp(1j * ang)])
            sv = np.tensordot(mat, sv, axes=([1], [qs[0]]))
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


def seq_unitary_rz(lines: list[str], n: int) -> np.ndarray:
    cols = []
    for basis in range(1 << n):
        init = [f"x q[{q}];" for q in range(n) if (basis >> (n - 1 - q)) & 1]
        qasm = (
            f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{n}];\ncreg c[1];\n'
            + "\n".join(init + lines)
            + "\nmeasure q[0] -> c[0];\n"
        )
        cols.append(simulate_statevector_with_rz(qasm))
    return np.column_stack(cols)


def check_s1_sqrt_iswap() -> None:
    # Exact ref: exp(-i pi/8 (XX + YY)) = U_FSIM(theta=pi/4, phi=0)
    s = 1.0 / math.sqrt(2.0)
    ref = np.array([
        [1, 0, 0, 0],
        [0, s, -1j * s, 0],
        [0, -1j * s, s, 0],
        [0, 0, 0, 1],
    ], dtype=complex)
    fwd: list[str] = []; emit_sqrt_iswap(fwd, 0, 1, inverse=False)
    inv: list[str] = []; emit_sqrt_iswap(inv, 0, 1, inverse=True)
    U = seq_unitary_rz(fwd, 2)
    Udag = seq_unitary_rz(inv, 2)
    err = float(np.max(np.abs(U - (U[0, 0] / ref[0, 0]) * ref)))
    assert same_up_to_phase(U, ref, tol=1e-13), f"sqrt(iSWAP) mismatch (err={err}):\n{U}\nvs\n{ref}"
    assert same_up_to_phase(Udag, ref.conj().T, tol=1e-13), "sqrt(iSWAP)^dag mismatch"
    assert same_up_to_phase(U @ Udag, np.eye(4), tol=1e-13), "sqrt(iSWAP)*dag != I"

    # Small 2x4 patch: full == LC (with nontrivial fractional OTOC!) and Loschmidt echo
    q_full, mf = generate_sycamore_sqrt_iswap_otoc(
        cycles=6, n_nonclifford_u=4, q_a_coord=(0, 0), q_1_coord=(0, 1), q_b_coord=(1, 2),
        lightcone_filter=False, seed=42, grid_shape=(2, 4),
    )
    q_lc, ml = generate_sycamore_sqrt_iswap_otoc(
        cycles=6, n_nonclifford_u=4, q_a_coord=(0, 0), q_1_coord=(0, 1), q_b_coord=(1, 2),
        lightcone_filter=True, seed=42, grid_shape=(2, 4),
    )
    sv_f = simulate_statevector_with_rz(q_full).reshape((2,) * mf["n_qubits_emitted"])
    sv_l = simulate_statevector_with_rz(q_lc).reshape((2,) * ml["n_qubits_emitted"])
    p1_f = float(np.sum(np.abs(sv_f[1, ...]) ** 2))
    p1_l = float(np.sum(np.abs(sv_l[1, ...]) ** 2))
    assert p1_f > 1e-3 and p1_f < 1.0 - 1e-3, f"Expected nontrivial fractional p1, got {p1_f}"
    assert abs(p1_f - p1_l) < 1e-12, f"sqrt(iSWAP) OTOC LC mismatch: {p1_f} vs {p1_l}"

    q_echo = "\n".join(l for l in q_full.splitlines() if not l.startswith("x "))
    sv_e = simulate_statevector_with_rz(q_echo).reshape((2,) * mf["n_qubits_emitted"])
    p1_e = float(np.sum(np.abs(sv_e[1, ...]) ** 2))
    assert p1_e < 1e-12, f"sqrt(iSWAP) Loschmidt echo failed: p1={p1_e}"
    print(f"[PASS] S1 sqrt(iSWAP) exact 2-T verified (err={err:.2e}), full==LC (p1={p1_f:.6f}), echo p1={p1_e:.2e}.")


def check_s3_willow_iswap_like() -> None:
    phi = 0.35
    ref_isw = np.array([[1, 0, 0, 0], [0, 0, -1j, 0], [0, -1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
    ref_cph = np.diag([1.0, 1.0, 1.0, np.exp(-1j * phi)])
    ref = ref_cph @ ref_isw

    fwd: list[str] = []; emit_willow_iswap_like(fwd, 0, 1, phi=phi, inverse=False, synth_k=None)
    inv: list[str] = []; emit_willow_iswap_like(inv, 0, 1, phi=phi, inverse=True, synth_k=None)
    U = seq_unitary_rz(fwd, 2)
    Udag = seq_unitary_rz(inv, 2)
    err = float(np.max(np.abs(U - (U[0, 0] / ref[0, 0]) * ref)))
    assert same_up_to_phase(U, ref, tol=1e-13), f"Willow iSWAP-like mismatch:\n{U}\nvs\n{ref}"
    assert same_up_to_phase(Udag, ref.conj().T, tol=1e-13), "Willow iSWAP-like^dag mismatch"
    assert same_up_to_phase(U @ Udag, np.eye(4), tol=1e-13), "Willow iSWAP-like * dag != I"

    # Also verify exact unitarity of synth_k=5 adjoint
    fwd_s: list[str] = []; emit_willow_iswap_like(fwd_s, 0, 1, phi=phi, inverse=False, synth_k=5)
    inv_s: list[str] = []; emit_willow_iswap_like(inv_s, 0, 1, phi=phi, inverse=True, synth_k=5)
    Us = seq_unitary_rz(fwd_s, 2)
    Usdag = seq_unitary_rz(inv_s, 2)
    assert same_up_to_phase(Us @ Usdag, np.eye(4), tol=1e-13), "Willow synth_k=5 inverse != I"

    # Verify Loschmidt echo (removing butterfly X -> p1 = 0) for BOTH OTOC(1) and OTOC(2), RUS & synth_k=5!
    for order_k in (1, 2):
        for sk in (None, 5):
            q_otoc, _ = generate_willow_otoc_qasm(grid_shape=(2, 3), cycles=3, order_k=order_k, phi=phi, synth_k=sk, seed=2025)
            sv_o = simulate_statevector_with_rz(q_otoc).reshape((2,) * 6)
            p1_o = float(np.sum(np.abs(sv_o[1, ...]) ** 2))
            q_echo = "\n".join(l for l in q_otoc.splitlines() if not l.startswith("x "))
            sv_e = simulate_statevector_with_rz(q_echo).reshape((2,) * 6)
            p1_e = float(np.sum(np.abs(sv_e[1, ...]) ** 2))
            assert p1_e < 1e-12, f"Willow echo failed (order={order_k}, synth_k={sk}): p1={p1_e}"
            # Also check OTOC(order_k) is genuinely non-trivial (p1_o > 0)
            assert p1_o > 1e-3, f"Willow OTOC unexpectedly trivial (order={order_k}, synth_k={sk}): p1={p1_o}"
    print(f"[PASS] S3 Willow iSWAP-like(phi={phi}) exact (err={err:.2e}), synth_k adjoint exact, OTOC(1)/(2) echoes <1e-12.")


def check_s4_helios_rzz() -> None:
    # Verify R_ZZ(+pi/2) = CZ S S
    U = seq_unitary_rz(["cz q[0],q[1];", "s q[0];", "s q[1];"], 2)
    ref = np.diag([np.exp(-1j * math.pi / 4), np.exp(1j * math.pi / 4),
                   np.exp(1j * math.pi / 4), np.exp(-1j * math.pi / 4)])
    assert same_up_to_phase(U, ref, tol=1e-13), "Helios R_ZZ(+pi/2) mismatch"
    qasm, meta = generate_helios_rcs_qasm(n_qubits=6, layers=2, synth_k=None, seed=1)
    sv = simulate_statevector_with_rz(qasm)
    assert abs(float(np.sum(np.abs(sv) ** 2)) - 1.0) < 1e-12
    print(f"[PASS] S4 Quantinuum Helios R_ZZ(+pi/2) & 6q RCS unitary verified (norm=1, n_cont_rz={meta['n_cont_rz']}).")


def check_pbc_rus_exactness() -> None:
    """Verify PBC-MinMem native RUS rz(theta) agrees with exact dense statevector (< 4 sigma, 0 RUS failures)."""
    # Build a 4-qubit 2-step 1D Kicked Ising circuit at theta_h = 0.5 rad (non-dyadic!)
    lines = [
        "OPENQASM 2.0;", 'include "qelib1.inc";', "qreg q[4];", "creg c[1];",
    ]
    theta = 0.5
    for _ in range(3):
        for q in range(4):
            lines.extend([f"h q[{q}];", f"rz({theta:.8f}) q[{q}];", f"h q[{q}];"])
        for u, v in [(0, 1), (1, 2), (2, 3)]:
            lines.extend([f"cz q[{u}],q[{v}];", f"sdg q[{u}];", f"sdg q[{v}];"])
    lines.append("measure q[1] -> c[0];")
    qasm = "\n".join(lines) + "\n"

    sv = simulate_statevector_with_rz(qasm).reshape((2,) * 4)
    p1_exact = float(np.sum(np.abs(sv[:, 1, :, :]) ** 2))
    ez_exact = 1.0 - 2.0 * p1_exact

    (HERO_ROOT / "runs").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="verify-rus-", dir=HERO_ROOT / "runs") as td:
        p = Path(td) / "rus4.qasm"
        p.write_text(qasm)
        js = Path(td) / "out.json"
        cmd = [
            str(PBC_BINARY), "--task1", td + "/", "rus4",
            "--mbqc", "--reorder", "--complete-readouts", "xyz",
            "--rus-cap", "25", "--shots", "20000", "--threads", "4", "--seed", "7",
            "--json", str(js),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        m_fail = re.search(r"RUS failures:\s*(\d+)", proc.stdout)
        rus_fail = int(m_fail.group(1)) if m_fail else -1
        assert rus_fail == 0, f"Unexpected RUS failures: {rus_fail}\n{proc.stdout}"
        import json
        d = json.loads(js.read_text())
        h = d["histogram"]
        c0, c1 = h.get("0", 0), h.get("1", 0)
        ez_pbc = (c0 - c1) / (c0 + c1)
        se = 2.0 * math.sqrt(p1_exact * (1.0 - p1_exact) / (c0 + c1))
        z_score = abs(ez_pbc - ez_exact) / max(se, 1e-9)
        assert z_score < 4.0, f"PBC RUS mismatch: exact={ez_exact:.5f}, pbc={ez_pbc:.5f}, z={z_score:.2f}"
        print(
            f"[PASS] PBC-MinMem native RUS rz(0.5) exactness verified: "
            f"exact <Z_1>={ez_exact:+.5f}, PBC(20k)={ez_pbc:+.5f} (z={z_score:.2f} sigma, rus_failures=0, W={d['live_probe']})."
        )


if __name__ == "__main__":
    check_s1_sqrt_iswap()
    check_s3_willow_iswap_like()
    check_s4_helios_rzz()
    check_pbc_rus_exactness()
    print("\nALL SESSION 5 SYNTHESIS VERIFICATIONS PASSED.")
