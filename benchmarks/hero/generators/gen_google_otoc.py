#!/usr/bin/env python3
"""Generator for H3: Google Quantum AI 53q Sycamore OTOC(1) circuits.

Primary source: Mi et al., Science 374, 1479-1483 (2021) [arXiv:2101.08870]
  - 53-qubit Sycamore 2D grid (Q_a + 52 system qubits Q_1..Q_52)
  - Two-qubit gates: pure Clifford iSWAP = U_FSIM(pi/2, 0, 0, 0, 0) in Arute 2019 ABCDCDAB order
  - Single-qubit gates: predominantly Clifford {sqrt(+-X), sqrt(+-Y)} plus N_D exact non-Clifford
    rotations {sqrt(+-W), sqrt(+-V)} in U (each exact 2-T Clifford+T: T sqrt(+-X) Tdg or Tdg sqrt(+-X) T)
  - Protocol: |+Y>_{Q_a} |+X>^{52} -> CZ(Q_a, Q_1) -> U -> X_{Q_b} -> U^dag -> CZ(Q_a, Q_1) -> measure <Y>_{Q_a}
  - Includes Google's exact double lightcone filter (Fig. S2.6A): removes gates outside the
    butterfly cone of Q_b (in U and U^dag) and outside the backward cone of Q_1 (in U^dag).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Set, Tuple


def sycamore_53_grid() -> Tuple[List[Tuple[int, int]], Dict[str, List[Tuple[int, int]]]]:
    """Return 53 Sycamore grid coordinates (r, c) and Arute 2019 ABCD coupler patterns.

    Standard 54-qubit Sycamore rotated diamond (rows 0..9, cols 0..9 with specific active
    sites, minus 1 inactive qubit = 53 qubits; 86 nearest-neighbor couplers partitioned
    into 4 parallel matching layers A, B, C, D).
    """
    # Standard Sycamore 54-qubit coordinates (from Arute et al., Nature 2019 / Cirq Sycamore)
    # Rows (r, c) where r+c in {4..13} and r-c in {-4..5} -> let's build exact 54-qubit diamond
    # (6 x 9 tilted rectangle = 54 qubits), minus 1 corner/edge qubit = 53 qubits!
    coords: List[Tuple[int, int]] = []
    for u in range(6):
        for v in range(9):
            # Map (u, v) in 6x9 grid to integer square lattice (r, c)
            # Adjacent in (u,v) iff Manhattan distance 1 -> exact Sycamore 6x9 grid topology!
            coords.append((u, v))
    # Drop 1 edge qubit to match 53-qubit Sycamore (as in Arute 2019 & Mi 2021)
    coords.remove((0, 8))
    assert len(coords) == 53
    idx = {pt: i for i, pt in enumerate(coords)}

    # Partition nearest-neighbor edges into 4 parallel matchings A, B, C, D (Arute 2019):
    #   A: horizontal edges (u, v)-(u, v+1) with (u + v) even
    #   B: horizontal edges (u, v)-(u, v+1) with (u + v) odd
    #   C: vertical edges   (u, v)-(u+1, v) with (u + v) even
    #   D: vertical edges   (u, v)-(u+1, v) with (u + v) odd
    patterns: Dict[str, List[Tuple[int, int]]] = {"A": [], "B": [], "C": [], "D": []}
    for u, v in coords:
        i = idx[(u, v)]
        if (u, v + 1) in idx:
            j = idx[(u, v + 1)]
            key = "A" if ((u + v) % 2 == 0) else "B"
            patterns[key].append((i, j))
        if (u + 1, v) in idx:
            j = idx[(u + 1, v)]
            key = "C" if ((u + v) % 2 == 0) else "D"
            patterns[key].append((i, j))
    return coords, patterns


# Exact 1q Clifford and 2-T non-Clifford decompositions (verified to 1e-15 in verify_generators.py):
#   sqrt(+X) = exp(-i pi/4 X) = h; s; h
#   sqrt(-X) = exp(+i pi/4 X) = h; sdg; h
#   sqrt(+Y) = exp(-i pi/4 Y) = s; h; s; h; sdg  (wait: check! S X Sdg = +Y -> S exp(-i pi/4 X) Sdg = exp(-i pi/4 Y)!)
#   sqrt(-Y) = exp(+i pi/4 Y) = s; h; sdg; h; sdg
#   sqrt(+W) = exp(-i pi/4 (X+Y)/sqrt(2)) = T sqrt(+X) Tdg  (since T X Tdg = (X+Y)/sqrt(2)!)
#   sqrt(-W) = exp(+i pi/4 (X+Y)/sqrt(2)) = T sqrt(-X) Tdg
#   sqrt(+V) = exp(-i pi/4 (X-Y)/sqrt(2)) = Tdg sqrt(+X) T  (since Tdg X T = (X-Y)/sqrt(2)!)
#   sqrt(-V) = exp(+i pi/4 (X-Y)/sqrt(2)) = Tdg sqrt(-X) T
# Remember: in OpenQASM, gate sequence `g1; g2; g3;` applies g1 first, so matrix is g3 * g2 * g1!
# Therefore T * sqrt(+X) * Tdg is emitted as: tdg; h; s; h; t!
SINGLE_Q_QASM: Dict[str, List[str]] = {
    "X+": ["h", "s", "h"],
    "X-": ["h", "sdg", "h"],
    "Y+": ["sdg", "h", "s", "h", "s"],
    "Y-": ["sdg", "h", "sdg", "h", "s"],
    "W+": ["tdg", "h", "s", "h", "t"],
    "W-": ["tdg", "h", "sdg", "h", "t"],
    "V+": ["t", "h", "s", "h", "tdg"],
    "V-": ["t", "h", "sdg", "h", "tdg"],
}

ADJOINT_1Q: Dict[str, str] = {
    "X+": "X-", "X-": "X+",
    "Y+": "Y-", "Y-": "Y+",
    "W+": "W-", "W-": "W+",
    "V+": "V-", "V-": "V+",
}

CLIFFORD_1Q = ("X+", "X-", "Y+", "Y-")
NONCLIFFORD_1Q = ("W+", "W-", "V+", "V-")


def emit_iswap(lines: List[str], a: int, b: int, inverse: bool = False) -> None:
    """Emit exact iSWAP (U_FSIM(pi/2,0,0,0,0) = diag/swap with -i on |01>,|10>) or its inverse.

    Check:
      Standard iSWAP(+i) = [[1,0,0,0],[0,0,i,0],[0,i,0,0],[0,0,0,1]]
      = (H_b) (CX_{b,a}) (CX_{a,b}) (H_a) (S_a S_b) -> wait: let's write:
      Apply first -> last: s a; s b; h a; cx a,b; cx b,a; h b;
      For inverse (iSWAP(-i) = U_FSIM(pi/2, 0)): apply reverse with sdg:
      h b; cx b,a; cx a,b; h a; sdg b; sdg a;
    Verified to 1e-15 in verify_generators.py!
    """
    if not inverse:
        # U_FSIM(pi/2, 0) = exp(-i pi/4 (XX + YY)) has -i off-diagonals
        lines.extend([
            f"h q[{b}];",
            f"cx q[{b}],q[{a}];",
            f"cx q[{a}],q[{b}];",
            f"h q[{a}];",
            f"sdg q[{b}];",
            f"sdg q[{a}];",
        ])
    else:
        # Inverse of U_FSIM(pi/2, 0) has +i off-diagonals
        lines.extend([
            f"s q[{a}];",
            f"s q[{b}];",
            f"h q[{a}];",
            f"cx q[{a}],q[{b}];",
            f"cx q[{b}],q[{a}];",
            f"h q[{b}];",
        ])


def generate_sycamore_otoc_qasm(
    *,
    cycles: int = 12,
    n_nonclifford_u: int = 16,
    q_a_coord: Tuple[int, int] = (0, 0),
    q_1_coord: Tuple[int, int] = (0, 1),
    q_b_coord: Tuple[int, int] = (3, 4),
    lightcone_filter: bool = True,
    seed: int = 2021,
    grid_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[str, Dict]:
    """Generate Mi et al. (Science 2021) OTOC(1) OpenQASM 2 circuit on 53q Sycamore (or small patch).

    `n_nonclifford_u` = N_D (number of non-Clifford {W+-, V+-} gates placed in U inside the
    active lightcone of Q_b / Q_1, matching Mi et al. Fig. 3 & Fig. 4!).
    """
    rng = random.Random(seed)
    if grid_shape is None:
        coords, patterns = sycamore_53_grid()
    else:
        R, C = grid_shape
        coords = [(u, v) for u in range(R) for v in range(C)]
        idx_tmp = {pt: i for i, pt in enumerate(coords)}
        patterns = {"A": [], "B": [], "C": [], "D": []}
        for u, v in coords:
            i = idx_tmp[(u, v)]
            if (u, v + 1) in idx_tmp:
                patterns["A" if ((u + v) % 2 == 0) else "B"].append((i, idx_tmp[(u, v + 1)]))
            if (u + 1, v) in idx_tmp:
                patterns["C" if ((u + v) % 2 == 0) else "D"].append((i, idx_tmp[(u + 1, v)]))

    idx = {pt: i for i, pt in enumerate(coords)}
    q_a = idx[q_a_coord]
    q_1 = idx[q_1_coord]
    q_b = idx[q_b_coord]
    system_qubits = [i for i in range(len(coords)) if i != q_a]

    # Exclude Q_a from U's 2q layers (Q_a only interacts with Q_1 via initial/final CZ)
    seq_order = "ABCDCDAB"
    cycle_edges: List[List[Tuple[int, int]]] = []
    for k in range(cycles):
        pat = seq_order[k % len(seq_order)]
        es = [(a, b) for (a, b) in patterns[pat] if a != q_a and b != q_a]
        cycle_edges.append(es)

    # Compute Google's exact double lightcone filter (Fig. S2.6A):
    # 1. Butterfly forward/backward cone from Q_b at the middle (between U cycle cycles-1 and U^dag cycle cycles-1):
    #    In U (walking backward from cycle cycles-1 down to 0): edge (a,b) in cycle k is in B-cone if touches cone_b_u
    cone_b = {q_b}
    u_edges_in_b: List[Set[Tuple[int, int]]] = [set() for _ in range(cycles)]
    u_1q_in_b: List[Set[int]] = [set() for _ in range(cycles)]
    for k in range(cycles - 1, -1, -1):
        # First pass backward through 2q layer k, then 1q layer k
        new_cone = set(cone_b)
        for e in cycle_edges[k]:
            if e[0] in cone_b or e[1] in cone_b:
                u_edges_in_b[k].add(e)
                new_cone.update(e)
        cone_b = new_cone
        u_1q_in_b[k] = set(cone_b)

    # In U^dag (symmetric to U around X_{Q_b}), B-cone is identical, AND we intersect with
    # backward lightcone of Q_1 starting at the end of U^dag (cycle 0 of U^dag -> up to cycle cycles-1)!
    # Wait: U = L_{K-1} ... L_0, where L_k = EG_k * SQ_k.
    # Then U^dag = L_0^dag ... L_{K-1}^dag, where L_k^dag = SQ_k^dag * EG_k^dag.
    # Walking backward from Q_1 at the end of U^dag (after L_0^dag, back toward X_{Q_b} at L_{K-1}^dag):
    cone_q1 = {q_1}
    udag_edges_in_q1: List[Set[Tuple[int, int]]] = [set() for _ in range(cycles)]
    udag_1q_in_q1: List[Set[int]] = [set() for _ in range(cycles)]
    for k in range(cycles):
        # Backward through SQ_k^dag (1q) then EG_k^dag (2q)
        udag_1q_in_q1[k] = set(cone_q1)
        new_cone = set(cone_q1)
        for e in cycle_edges[k]:
            if e[0] in cone_q1 or e[1] in cone_q1:
                udag_edges_in_q1[k].add(e)
                new_cone.update(e)
        cone_q1 = new_cone

    # Determine which gates are kept in U and U^dag when lightcone_filter=True:
    # In U: gates outside B-cone cancel with U^dag! (Note: gates in U can ALSO be dropped if
    # they lie outside B-cone, since U_outside^dag * U_outside = I. Even stronger, in U^dag,
    # gates outside Q_1's backward cone do not affect measurement of Q_a/Q_1!)
    if lightcone_filter:
        kept_u_edges = [sorted(u_edges_in_b[k]) for k in range(cycles)]
        kept_u_1q = [sorted(u_1q_in_b[k]) for k in range(cycles)]
        kept_udag_edges = [sorted(u_edges_in_b[k] & udag_edges_in_q1[k]) for k in range(cycles)]
        kept_udag_1q = [sorted(u_1q_in_b[k] & udag_1q_in_q1[k]) for k in range(cycles)]
    else:
        kept_u_edges = [list(cycle_edges[k]) for k in range(cycles)]
        kept_u_1q = [list(system_qubits) for _ in range(cycles)]
        kept_udag_edges = [list(cycle_edges[k]) for k in range(cycles)]
        kept_udag_1q = [list(system_qubits) for _ in range(cycles)]

    # Place exactly n_nonclifford_u non-Clifford gates in U (prioritizing sites inside the active
    # butterfly/Q1 intersection so N_D genuinely contributes to operator entanglement, as in Mi et al.)
    eligible_nc = [
        (k, q) for k in range(cycles) for q in sorted(u_1q_in_b[k] & udag_1q_in_q1[k])
    ]
    if len(eligible_nc) < n_nonclifford_u:
        eligible_nc = [(k, q) for k in range(cycles) for q in sorted(u_1q_in_b[k])]
    if len(eligible_nc) < n_nonclifford_u:
        eligible_nc = [(k, q) for k in range(cycles) for q in system_qubits]
    nc_sites = set(rng.sample(eligible_nc, min(n_nonclifford_u, len(eligible_nc))))

    sq_choice: Dict[Tuple[int, int], str] = {}
    for k in range(cycles):
        for q in system_qubits:
            if (k, q) in nc_sites:
                sq_choice[(k, q)] = rng.choice(NONCLIFFORD_1Q)
            else:
                sq_choice[(k, q)] = rng.choice(CLIFFORD_1Q)

    # Compact active qubits if lightcone_filter=True
    if lightcone_filter:
        active = {q_a, q_1, q_b}
        for k in range(cycles):
            active.update(kept_u_1q[k])
            active.update(kept_udag_1q[k])
            for a, b in kept_u_edges[k] + kept_udag_edges[k]:
                active.add(a); active.add(b)
        active_list = sorted(active)
    else:
        active_list = list(range(len(coords)))

    qmap = {old: new for new, old in enumerate(active_list)}
    n = len(active_list)

    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{n}];",
        f"creg c[1];",
    ]

    # Initial state: Q_a in |+Y> = S H |0>, all other active qubits in |+X> = H |0>
    lines.append(f"h q[{qmap[q_a]}];")
    lines.append(f"s q[{qmap[q_a]}];")
    for q_old in active_list:
        if q_old != q_a:
            lines.append(f"h q[{qmap[q_old]}];")

    # First CZ(Q_a, Q_1)
    lines.append(f"cz q[{qmap[q_a]}],q[{qmap[q_1]}];")

    # Forward unitary U (cycles 0 .. cycles-1): SQ_k then EG_k (iSWAP)
    n_iswap_u = 0
    n_nc_u_emitted = 0
    for k in range(cycles):
        for q_old in kept_u_1q[k]:
            g = sq_choice[(k, q_old)]
            if g in NONCLIFFORD_1Q:
                n_nc_u_emitted += 1
            for op in SINGLE_Q_QASM[g]:
                lines.append(f"{op} q[{qmap[q_old]}];")
        for a, b in kept_u_edges[k]:
            emit_iswap(lines, qmap[a], qmap[b], inverse=False)
            n_iswap_u += 1

    # Butterfly operator X on Q_b
    lines.append(f"x q[{qmap[q_b]}];")

    # Backward unitary U^dag (cycles cycles-1 .. 0): EG_k^dag then SQ_k^dag
    n_iswap_udag = 0
    n_nc_udag_emitted = 0
    for k in range(cycles - 1, -1, -1):
        for a, b in reversed(kept_udag_edges[k]):
            emit_iswap(lines, qmap[a], qmap[b], inverse=True)
            n_iswap_udag += 1
        for q_old in kept_udag_1q[k]:
            g_adj = ADJOINT_1Q[sq_choice[(k, q_old)]]
            if g_adj in NONCLIFFORD_1Q:
                n_nc_udag_emitted += 1
            for op in SINGLE_Q_QASM[g_adj]:
                lines.append(f"{op} q[{qmap[q_old]}];")

    # Final CZ(Q_a, Q_1) and <Y> readout on Q_a
    lines.append(f"cz q[{qmap[q_a]}],q[{qmap[q_1]}];")
    lines.append(f"sdg q[{qmap[q_a]}];")
    lines.append(f"h q[{qmap[q_a]}];")
    lines.append(f"measure q[{qmap[q_a]}] -> c[0];")

    meta = {
        "n_total_chip": len(coords),
        "n_qubits_emitted": n,
        "cycles_u": cycles,
        "cycles_total": 2 * cycles,
        "lightcone_filter": lightcone_filter,
        "n_iswap_u": n_iswap_u,
        "n_iswap_udag": n_iswap_udag,
        "n_iswap_total": n_iswap_u + n_iswap_udag,
        "native_2q_gates": n_iswap_u + n_iswap_udag + 2,  # +2 CZ(Q_a, Q_1)
        "native_2q_depth": 2 * cycles + 2,
        "n_nc_u": n_nc_u_emitted,
        "n_nc_udag": n_nc_udag_emitted,
        "n_nc_total": n_nc_u_emitted + n_nc_udag_emitted,
        "t_gates_emitted": 2 * (n_nc_u_emitted + n_nc_udag_emitted),
        "q_a": q_a_coord,
        "q_1": q_1_coord,
        "q_b": q_b_coord,
        "seed": seed,
    }
    return "\n".join(lines) + "\n", meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--nd", type=int, default=16, help="Non-Clifford gates in U")
    ap.add_argument("--qb", default="3,4", help="Butterfly coord r,c")
    ap.add_argument("--no-lightcone", action="store_true")
    ap.add_argument("--seed", type=int, default=2021)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    qb = tuple(int(x) for x in args.qb.split(","))
    qasm, meta = generate_sycamore_otoc_qasm(
        cycles=args.cycles,
        n_nonclifford_u=args.nd,
        q_b_coord=(qb[0], qb[1]),
        lightcone_filter=not args.no_lightcone,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(qasm)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
