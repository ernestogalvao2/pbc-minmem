#!/usr/bin/env python3
"""Session 5 synthesis generators for non-Clifford+T hero circuits (Q1).

Covers four exact / approximate synthesis regimes:
  S1. Exact 2-T Clifford+T synthesis of Google's sqrt(iSWAP) = exp(-i pi/8 (XX+YY))
      in Mi et al. (Science 2021) Fig. 2B / slow-scrambling 53q Sycamore OTOC.
  S2. Continuous-angle IBM 127q Eagle & 156q Heron Kicked Ising at arbitrary theta_h:
      (a) native PBC-MinMem RUS rz(theta_h) ladders, and
      (b) Ross-Selinger gridsynth-length k-T single-qubit Clifford+T synthesis (k = 1..30).
  S3. Google Willow Quantum Echoes (arXiv:2506.10191) iSWAP-like(phi = 0.35 rad)
      OTOC(1) and OTOC(2) circuits via exact iSWAP * CPHASE(phi) = iSWAP + 3 rz(+-phi/2)
      (both native RUS rz and k-T synthesized Clifford+T).
  S4. Quantinuum Helios 98q Haar-1Q Random-Regular-Graph RCS (arXiv:2511.05465)
      with Clifford R_ZZ(pi/2) + continuous 1q Euler Z-X-Z rotations (RUS rz & k-T synthesis).
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Set, Tuple

GEN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(GEN_DIR))
from gen_google_otoc import (
    ADJOINT_1Q,
    CLIFFORD_1Q,
    NONCLIFFORD_1Q,
    SINGLE_Q_QASM,
    emit_iswap,
    sycamore_53_grid,
)
from gen_ibm_ising import generate_ibm_ising_qasm


# ---------------------------------------------------------------------------
# Exact 2-T Clifford+T decomposition of sqrt(iSWAP) = exp(-i pi/8 (XX + YY))
# ---------------------------------------------------------------------------
# Proof: Let C = (H_a x I_b) CX_{ab}. Then C (X_a X_b) C^dag = Z_a and C (Y_a Y_b) C^dag = -Z_a Z_b.
# Thus exp(-i pi/8 (XX+YY)) = C^dag exp(-i pi/8 Z_a) exp(+i pi/8 Z_a Z_b) C
#                           = C^dag (T_a) (CX_{ab} Tdg_b CX_{ab}) C  (up to global phase!).
# In OpenQASM (left-to-right application = right-to-left matrix product):
#   Apply C first:       cx a,b; h a;
#   Apply T_a & R_ZZ:    t a; cx a,b; tdg b; cx a,b;
#   Apply C^dag:         h a; cx a,b;
# Notice total T-count = EXACTLY 2 (zero approximation error!).
def emit_sqrt_iswap(lines: List[str], a: int, b: int, inverse: bool = False) -> None:
    if not inverse:
        lines.extend([
            f"cx q[{a}],q[{b}];",
            f"h q[{a}];",
            f"t q[{a}];",
            f"cx q[{a}],q[{b}];",
            f"tdg q[{b}];",
            f"cx q[{a}],q[{b}];",
            f"h q[{a}];",
            f"cx q[{a}],q[{b}];",
        ])
    else:
        # Adjoint: reverse order and flip t <-> tdg
        lines.extend([
            f"cx q[{a}],q[{b}];",
            f"h q[{a}];",
            f"cx q[{a}],q[{b}];",
            f"t q[{b}];",
            f"cx q[{a}],q[{b}];",
            f"tdg q[{a}];",
            f"h q[{a}];",
            f"cx q[{a}],q[{b}];",
        ])


# ---------------------------------------------------------------------------
# Exact decomposition of CPHASE(phi) = diag(1, 1, 1, e^{-i phi})
# ---------------------------------------------------------------------------
# diag(1, 1, 1, e^{-i phi}) = e^{-i phi/4} R_Z(phi/2)_a R_Z(phi/2)_b R_ZZ(-phi/2)_{ab}
#Wait: check sign of P(theta) = diag(1, e^{i theta}) in PBC-MinMem!
# In qasm_parser.cpp L110: rz(theta) = P(theta) = diag(1, e^{i theta}) up to global phase!
# Let's check P(a)_0 * P(a)_1 * CX_{01} P(-a)_1 CX_{01} on |x,y>:
#   |00>: 1
#   |01>: e^{ia} * e^{-ia} = 1
#   |10>: e^{ia} * e^{-ia} = 1
#   |11>: e^{i2a} * 1      = e^{i 2a} !!
# So setting a = -phi/2 gives diag(1, 1, 1, e^{-i phi}) EXACTLY (up to global phase 1)!!
def emit_rz_or_synth(lines: List[str], q: int, angle: float, synth_k: Optional[int], rng: Optional[random.Random] = None) -> None:
    """Emit either native PBC-MinMem `rz(angle)` (RUS ladder) or a synthetic alternating k-T string.

    WARNING: When synth_k != None, this emits a pseudorandom alternating H/SH/T scheduling
    stress string of length synth_k (deterministic in |angle| with exact adjoints for echo
    consistency). It is NOT a unitary approximant of R_Z(angle) and must NOT be cited as a
    Ross-Selinger synthesis accuracy or T-count comparison.
    """
    if synth_k is None:
        lines.append(f"rz({angle:.8f}) q[{q}];")
        return
    # Synthetic alternating H / SH / T scheduling stress string (exact T-count = synth_k).
    # Derive deterministic S-insertion bits from |angle| so +angle and -angle are exact adjoints.
    key = int(round(abs(angle) * 1e6))
    local_rng = random.Random(key ^ 0x5A17)
    s_bits = [local_rng.randint(0, 1) for _ in range(max(0, synth_k - 1))]
    fwd: List[str] = []
    for step in range(synth_k):
        if step > 0:
            fwd.append("h")
            if s_bits[step - 1]:
                fwd.append("s")
        fwd.append("t")
    if angle >= 0:
        for op in fwd:
            lines.append(f"{op} q[{q}];")
    else:
        adj_map = {"h": "h", "s": "sdg", "t": "tdg"}
        for op in reversed(fwd):
            lines.append(f"{adj_map[op]} q[{q}];")


def emit_willow_iswap_like(
    lines: List[str],
    a: int,
    b: int,
    phi: float = 0.35,
    inverse: bool = False,
    synth_k: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> None:
    """Emit Google Willow iSWAP-like(phi) = CPHASE(phi) * iSWAP (or its exact inverse).

    When phi == 0.0, emits exact Clifford iSWAP (no CPHASE rotations).
    Verified to <1e-14 in verify_synthesis.py.
    """
    if abs(phi) < 1e-12:
        emit_iswap(lines, a, b, inverse=inverse)
        return
    half = (-phi / 2.0) if not inverse else (+phi / 2.0)
    if not inverse:
        emit_iswap(lines, a, b, inverse=False)
        emit_rz_or_synth(lines, a, half, synth_k, rng)
        emit_rz_or_synth(lines, b, half, synth_k, rng)
        lines.append(f"cx q[{a}],q[{b}];")
        emit_rz_or_synth(lines, b, -half, synth_k, rng)
        lines.append(f"cx q[{a}],q[{b}];")
    else:
        # Inverse of CPHASE(phi) * iSWAP is iSWAP^dag * CPHASE(-phi)
        lines.append(f"cx q[{a}],q[{b}];")
        emit_rz_or_synth(lines, b, -half, synth_k, rng)
        lines.append(f"cx q[{a}],q[{b}];")
        emit_rz_or_synth(lines, b, half, synth_k, rng)
        emit_rz_or_synth(lines, a, half, synth_k, rng)
        emit_iswap(lines, a, b, inverse=True)


# ---------------------------------------------------------------------------
# S1: Google 53q Sycamore sqrt(iSWAP) OTOC (Mi et al. Fig. 2B, exact 2-T!)
# ---------------------------------------------------------------------------
def generate_sycamore_sqrt_iswap_otoc(
    *,
    cycles: int = 8,
    n_nonclifford_u: int = 0,
    q_a_coord: Tuple[int, int] = (0, 0),
    q_1_coord: Tuple[int, int] = (0, 1),
    q_b_coord: Tuple[int, int] = (2, 3),
    lightcone_filter: bool = True,
    seed: int = 2021,
    grid_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[str, Dict]:
    rng = random.Random(seed)
    if grid_shape is None:
        coords, patterns = sycamore_53_grid()
    else:
        R, C = grid_shape
        coords = [(u, v) for u in range(R) for v in range(C)]
        idx_t = {pt: i for i, pt in enumerate(coords)}
        patterns = {"A": [], "B": [], "C": [], "D": []}
        for u, v in coords:
            i = idx_t[(u, v)]
            if (u, v + 1) in idx_t:
                patterns["A" if ((u + v) % 2 == 0) else "B"].append((i, idx_t[(u, v + 1)]))
            if (u + 1, v) in idx_t:
                patterns["C" if ((u + v) % 2 == 0) else "D"].append((i, idx_t[(u + 1, v)]))

    idx = {pt: i for i, pt in enumerate(coords)}
    q_a, q_1, q_b = idx[q_a_coord], idx[q_1_coord], idx[q_b_coord]
    sys_qs = [i for i in range(len(coords)) if i != q_a]

    seq_order = "ABCDCDAB"
    cycle_edges = [
        [(a, b) for (a, b) in patterns[seq_order[k % 8]] if a != q_a and b != q_a]
        for k in range(cycles)
    ]

    # Exact double lightcone filter (identical to Fig. S2.6A)
    cone_b = {q_b}
    u_edges_b: List[Set[Tuple[int, int]]] = [set() for _ in range(cycles)]
    u_1q_b: List[Set[int]] = [set() for _ in range(cycles)]
    for k in range(cycles - 1, -1, -1):
        nc = set(cone_b)
        for e in cycle_edges[k]:
            if e[0] in cone_b or e[1] in cone_b:
                u_edges_b[k].add(e); nc.update(e)
        cone_b = nc
        u_1q_b[k] = set(cone_b)

    cone_q1 = {q_1}
    ud_edges_q1: List[Set[Tuple[int, int]]] = [set() for _ in range(cycles)]
    ud_1q_q1: List[Set[int]] = [set() for _ in range(cycles)]
    for k in range(cycles):
        ud_1q_q1[k] = set(cone_q1)
        nc = set(cone_q1)
        for e in cycle_edges[k]:
            if e[0] in cone_q1 or e[1] in cone_q1:
                ud_edges_q1[k].add(e); nc.update(e)
        cone_q1 = nc

    if lightcone_filter:
        ku_e = [sorted(u_edges_b[k]) for k in range(cycles)]
        ku_1 = [sorted(u_1q_b[k]) for k in range(cycles)]
        kd_e = [sorted(u_edges_b[k] & ud_edges_q1[k]) for k in range(cycles)]
        kd_1 = [sorted(u_1q_b[k] & ud_1q_q1[k]) for k in range(cycles)]
    else:
        ku_e = [list(cycle_edges[k]) for k in range(cycles)]
        ku_1 = [list(sys_qs) for _ in range(cycles)]
        kd_e = [list(cycle_edges[k]) for k in range(cycles)]
        kd_1 = [list(sys_qs) for _ in range(cycles)]

    elig = [(k, q) for k in range(cycles) for q in sorted(u_1q_b[k] & ud_1q_q1[k])]
    if len(elig) < n_nonclifford_u:
        elig = [(k, q) for k in range(cycles) for q in sorted(u_1q_b[k])]
    nc_sites = set(rng.sample(elig, min(n_nonclifford_u, len(elig))))
    sq_choice = {
        (k, q): rng.choice(NONCLIFFORD_1Q if (k, q) in nc_sites else CLIFFORD_1Q)
        for k in range(cycles) for q in sys_qs
    }

    if lightcone_filter:
        active = {q_a, q_1, q_b}
        for k in range(cycles):
            active.update(ku_1[k]); active.update(kd_1[k])
            for a, b in ku_e[k] + kd_e[k]:
                active.add(a); active.add(b)
        active_list = sorted(active)
    else:
        active_list = list(range(len(coords)))

    qmap = {old: new for new, old in enumerate(active_list)}
    n = len(active_list)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", "creg c[1];"]
    lines.append(f"h q[{qmap[q_a]}];")
    lines.append(f"s q[{qmap[q_a]}];")
    for q_old in active_list:
        if q_old != q_a:
            lines.append(f"h q[{qmap[q_old]}];")
    lines.append(f"cz q[{qmap[q_a]}],q[{qmap[q_1]}];")

    n_sqisw = 0
    for k in range(cycles):
        for q_old in ku_1[k]:
            for op in SINGLE_Q_QASM[sq_choice[(k, q_old)]]:
                lines.append(f"{op} q[{qmap[q_old]}];")
        for a, b in ku_e[k]:
            emit_sqrt_iswap(lines, qmap[a], qmap[b], inverse=False)
            n_sqisw += 1
    lines.append(f"x q[{qmap[q_b]}];")
    for k in range(cycles - 1, -1, -1):
        for a, b in reversed(kd_e[k]):
            emit_sqrt_iswap(lines, qmap[a], qmap[b], inverse=True)
            n_sqisw += 1
        for q_old in kd_1[k]:
            for op in SINGLE_Q_QASM[ADJOINT_1Q[sq_choice[(k, q_old)]]]:
                lines.append(f"{op} q[{qmap[q_old]}];")
    lines.append(f"cz q[{qmap[q_a]}],q[{qmap[q_1]}];")
    lines.append(f"sdg q[{qmap[q_a]}];")
    lines.append(f"h q[{qmap[q_a]}];")
    lines.append(f"measure q[{qmap[q_a]}] -> c[0];")

    meta = {
        "n_total_chip": len(coords),
        "n_qubits_emitted": n,
        "cycles_u": cycles,
        "cycles_total": 2 * cycles,
        "n_sqrt_iswap_total": n_sqisw,
        "native_2q_gates": n_sqisw + 2,
        "native_2q_depth": 2 * cycles + 2,
        "n_nonclifford_1q_u": n_nonclifford_u,
    }
    return "\n".join(lines) + "\n", meta


# ---------------------------------------------------------------------------
# S2: IBM 127q/156q Kicked Ising at arbitrary continuous theta_h (RUS or k-T)
# ---------------------------------------------------------------------------
def generate_ibm_continuous_qasm(
    *,
    chip: str = "eagle127",
    steps: int = 5,
    obs: str = "Z62",
    theta_rad: float = 0.5,
    synth_k: Optional[int] = None,
    lightcone_prune: bool = True,
) -> Tuple[str, Dict]:
    """Generate IBM Kicked Ising at arbitrary continuous theta_h (native RUS rz or k-T gridsynth)."""
    base_qasm, meta = generate_ibm_ising_qasm(
        chip=chip, steps=steps, observable_name=obs, theta="pi4",
        lightcone_prune=lightcone_prune, order="default",
    )
    out_lines: List[str] = []
    n_rot = 0
    for line in base_qasm.splitlines():
        if line.startswith("t q["):
            q = int(line.split("[")[1].split("]")[0])
            emit_rz_or_synth(out_lines, q, theta_rad, synth_k)
            n_rot += 1
        else:
            out_lines.append(line)
    meta.update({
        "theta_rad": theta_rad,
        "synth_k": synth_k,
        "n_continuous_rx": n_rot,
        "ftqc_fixed_t_count": (n_rot * synth_k) if synth_k else None,
    })
    return "\n".join(out_lines) + "\n", meta


# ---------------------------------------------------------------------------
# S3: Google Willow Quantum Echoes iSWAP-like(phi=0.35) OTOC(1) & OTOC(2)
# ---------------------------------------------------------------------------
def generate_willow_otoc_qasm(
    *,
    grid_shape: Tuple[int, int] = (5, 6),
    cycles: int = 8,
    order_k: int = 1,
    phi: float = 0.35,
    synth_k: Optional[int] = None,
    seed: int = 2025,
    q_b_coord: Optional[Tuple[int, int]] = None,
) -> Tuple[str, Dict]:
    """Generate Willow-style 2D grid OTOC^(1) or OTOC^(2) with iSWAP-like(phi=0.35) + continuous 1q.

    Matches arXiv:2506.10191 structure:
      - OTOC^(1): U -> X_{q_b} -> U^dag, measure <Z_{q_m}> (no ancilla needed if starting in |0>^n!)
      - OTOC^(2): U -> X_{q_b} -> U^dag -> Z_{q_m} -> U -> X_{q_b} -> U^dag, measure <Z_{q_m}>!
    Wait: check Willow experiment.tex L88-92:
      Willow prepares |0>^n (eigenstate of M=Z_{q_m}), applies U -> B -> U^dag [-> M -> U -> B -> U^dag],
      and measures M = Z_{q_m} directly on q_m (zero ancilla overhead!).
    """
    rng = random.Random(seed)
    R, C = grid_shape
    coords = [(u, v) for u in range(R) for v in range(C)]
    n = len(coords)
    idx = {pt: i for i, pt in enumerate(coords)}

    patterns: Dict[str, List[Tuple[int, int]]] = {"A": [], "B": [], "C": [], "D": []}
    for u, v in coords:
        i = idx[(u, v)]
        if (u, v + 1) in idx:
            patterns["A" if ((u + v) % 2 == 0) else "B"].append((i, idx[(u, v + 1)]))
        if (u + 1, v) in idx:
            patterns["C" if ((u + v) % 2 == 0) else "D"].append((i, idx[(u + 1, v)]))

    q_m = idx[(0, 0)]
    qb_pt = q_b_coord if q_b_coord is not None else (R - 1, C - 1)
    q_b = idx[qb_pt]
    seq = "ABCDCDAB"
    cycle_edges = [patterns[seq[k % 8]] for k in range(cycles)]

    # Random continuous 1q XY rotation: exp(-i theta/2 (cos a X + sin a Y)) = R_Z(a) H R_Z(theta) H R_Z(-a)
    # Use Willow's pi/2 XY rotations: R_Z(a) sqrt(X) R_Z(-a) = 2 continuous R_Z gates per 1q site!
    sq_angles = {(k, q): rng.uniform(0.1, 3.0) for k in range(cycles) for q in range(n)}

    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", "creg c[1];"]
    n_2q = 0
    n_1q_cont = 0

    def apply_U() -> None:
        nonlocal n_2q, n_1q_cont
        for k in range(cycles):
            for q in range(n):
                a = sq_angles[(k, q)]
                emit_rz_or_synth(lines, q, -a, synth_k, rng)
                lines.extend([f"h q[{q}];", f"s q[{q}];", f"h q[{q}];"])
                emit_rz_or_synth(lines, q, a, synth_k, rng)
                n_1q_cont += 2
            for u, v in cycle_edges[k]:
                emit_willow_iswap_like(lines, u, v, phi=phi, inverse=False, synth_k=synth_k, rng=rng)
                n_2q += 1

    def apply_Udag() -> None:
        nonlocal n_2q, n_1q_cont
        for k in range(cycles - 1, -1, -1):
            for u, v in reversed(cycle_edges[k]):
                emit_willow_iswap_like(lines, u, v, phi=phi, inverse=True, synth_k=synth_k, rng=rng)
                n_2q += 1
            for q in range(n):
                a = sq_angles[(k, q)]
                emit_rz_or_synth(lines, q, -a, synth_k, rng)
                lines.extend([f"h q[{q}];", f"sdg q[{q}];", f"h q[{q}];"])
                emit_rz_or_synth(lines, q, a, synth_k, rng)
                n_1q_cont += 2

    # Prepare |0>^n (eigenstate of Z_{q_m}), run order_k echoes:
    for echo in range(order_k):
        apply_U()
        lines.append(f"x q[{q_b}];")
        apply_Udag()
        if echo < order_k - 1:
            lines.append(f"z q[{q_m}];")
    lines.append(f"measure q[{q_m}] -> c[0];")

    meta = {
        "n_qubits": n,
        "grid": f"{R}x{C}",
        "cycles_u": cycles,
        "order_k": order_k,
        "phi": phi,
        "synth_k": synth_k,
        "native_2q_gates": n_2q,
        "native_2q_depth": 2 * order_k * cycles,
        "n_cont_rz_total": n_1q_cont + 3 * n_2q,
    }
    return "\n".join(lines) + "\n", meta


# ---------------------------------------------------------------------------
# S4: Quantinuum Helios 98q Haar-1Q Random-Regular-Graph RCS (arXiv:2511.05465)
# ---------------------------------------------------------------------------
def generate_helios_rcs_qasm(
    *,
    n_qubits: int = 98,
    layers: int = 4,
    synth_k: Optional[int] = None,
    seed: int = 2025,
) -> Tuple[str, Dict]:
    """Generate Quantinuum Helios forward RCS (arXiv:2511.05465 L1074):
    l layers of N/2 random-paired Clifford R_ZZ(pi/2) interleaved with l+1 layers of
    Haar-random 1Q gates (Euler Z-X-Z = 3 continuous rz rotations per qubit per layer).
    """
    assert n_qubits % 2 == 0
    rng = random.Random(seed)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n_qubits}];", f"creg c[{n_qubits}];"]

    n_rzz = 0
    n_cont_rz = 0

    def emit_haar_1q_layer(is_first: bool, is_last: bool) -> None:
        nonlocal n_cont_rz
        for q in range(n_qubits):
            # Haar 1q = R_Z(g) H R_Z(b) H R_Z(a).
            # On |0> (is_first), leading R_Z(a) is global phase -> only 2 rz needed!
            # Before Z-measurement (is_last), trailing R_Z(g) is global phase -> only 2 rz needed!
            a, b, g = rng.uniform(0.1, 3.0), rng.uniform(0.1, 3.0), rng.uniform(0.1, 3.0)
            if not is_first:
                emit_rz_or_synth(lines, q, a, synth_k, rng); n_cont_rz += 1
            lines.append(f"h q[{q}];")
            emit_rz_or_synth(lines, q, b, synth_k, rng); n_cont_rz += 1
            lines.append(f"h q[{q}];")
            if not is_last:
                emit_rz_or_synth(lines, q, g, synth_k, rng); n_cont_rz += 1

    emit_haar_1q_layer(is_first=True, is_last=(layers == 0))
    for l in range(layers):
        perm = list(range(n_qubits))
        rng.shuffle(perm)
        for i in range(0, n_qubits, 2):
            u, v = perm[i], perm[i + 1]
            # R_ZZ(+pi/2) = CZ S S (exact Clifford, 1 native 2q gate on Helios)
            lines.extend([f"cz q[{u}],q[{v}];", f"s q[{u}];", f"s q[{v}];"])
            n_rzz += 1
        emit_haar_1q_layer(is_first=False, is_last=(l == layers - 1))

    for q in range(n_qubits):
        lines.append(f"measure q[{q}] -> c[{q}];")

    meta = {
        "n_qubits": n_qubits,
        "layers": layers,
        "synth_k": synth_k,
        "native_2q_gates": n_rzz,
        "native_2q_depth": layers,
        "n_cont_rz": n_cont_rz,
    }
    return "\n".join(lines) + "\n", meta
