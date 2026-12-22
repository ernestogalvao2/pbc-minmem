#!/usr/bin/env python3
"""Generator for H1: IBM 127q Eagle (ibm_kyiv) & 156q Heron Kicked Ising circuits.

Primary source: Kim et al., Nature 618, 500-505 (2023)
  U(theta_h) = (prod_{<i,j>} R_ZZ(-pi/2)) (prod_i R_X(theta_h))
At theta_h = pi/4 (midpoint of IBM's published sweep theta_h in [0, pi/2]):
  - R_X(pi/4) = H T H  (exact 1 T gate; at theta_h = pi/2, R_X(pi/2) = H S H Clifford)
  - R_ZZ(-pi/2) = exp(+i pi/4 Z_i Z_j) = CZ(i,j) Sdg(i) Sdg(j) up to global phase
    (exact 1 two-qubit gate matching IBM hardware native 1 ECR/CNOT per R_ZZ(-pi/2)).

Mathematically self-verified against Kim et al. Fig. 3 stabilizers at theta_h = pi/2:
  - O10 = + X_{13,29,31} Y_{9,30} Z_{8,12,17,28,32}   (from Z_13, 37q graph LC / 30q Pauli LC)
  - O17 = - X_{37,41,52,56,57,58,62,79} Y_{75} Z_{38,40,42,63,72,80,90,91}
          (from Z_58, 68q graph LC matching Kim et al. / 59q Pauli LC)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


def ibm_eagle_127_edges() -> Tuple[int, List[Tuple[int, int]], Dict[int, Tuple[int, int]]]:
    """Return (n_qubits=127, 144 undirected edges, (row, col) coords) for ibm_kyiv."""
    rows = [
        list(range(0, 14)),     # row 0 (len 14, cols 0..13)
        list(range(18, 33)),    # row 2 (len 15, cols 0..14)
        list(range(37, 52)),    # row 4
        list(range(56, 71)),    # row 6
        list(range(75, 90)),    # row 8
        list(range(94, 109)),   # row 10
        list(range(113, 127)),  # row 12 (len 14, cols 1..14)
    ]
    coords: Dict[int, Tuple[int, int]] = {}
    edges: List[Tuple[int, int]] = []
    for r_idx, r in enumerate(rows):
        col_offset = 1 if r_idx == 6 else 0
        for j, q in enumerate(r):
            coords[q] = (2 * r_idx, j + col_offset)
        for a, b in zip(r, r[1:]):
            edges.append((a, b))

    bridges = [
        (14, 0, 18), (15, 4, 22), (16, 8, 26), (17, 12, 30),
        (33, 20, 39), (34, 24, 43), (35, 28, 47), (36, 32, 51),
        (52, 37, 56), (53, 41, 60), (54, 45, 64), (55, 49, 68),
        (71, 58, 77), (72, 62, 81), (73, 66, 85), (74, 70, 89),
        (90, 75, 94), (91, 79, 98), (92, 83, 102), (93, 87, 106),
        (109, 96, 114), (110, 100, 118), (111, 104, 122), (112, 108, 126),
    ]
    for b, top, bot in bridges:
        tr, tc = coords[top]
        coords[b] = (tr + 1, tc)
        edges.append((top, b))
        edges.append((b, bot))

    assert len(coords) == 127 and len(edges) == 144
    return 127, edges, coords


def ibm_heron_156_edges() -> Tuple[int, List[Tuple[int, int]], Dict[int, Tuple[int, int]]]:
    """Return (n_qubits=156, 176 undirected edges, (row, col) coords) for IBM 156q Heron.

    NOTE: The 156-qubit Heron kicked-Ising circuits are a heavy-hex extension of the
    Kim et al. (2023) 127-qubit Eagle protocol (not a literal published Eagle instance).
    """
    # 8 horizontal rows of 16 qubits = 128, interleaved with 7 bridge rows of 4 qubits = 28 -> 156 qubits.
    # Staggered bridges: even gaps at cols 3,7,11,15; odd gaps at cols 1,5,9,13.
    coords: Dict[int, Tuple[int, int]] = {}
    edges: List[Tuple[int, int]] = []
    rows: List[List[int]] = []
    qid = 0
    for r_idx in range(8):
        row = list(range(qid, qid + 16))
        qid += 16
        rows.append(row)
        for c, q in enumerate(row):
            coords[q] = (2 * r_idx, c)
        for a, b in zip(row, row[1:]):
            edges.append((a, b))
        if r_idx < 7:
            b_cols = [3, 7, 11, 15] if (r_idx % 2 == 0) else [1, 5, 9, 13]
            for c in b_cols:
                b = qid
                qid += 1
                coords[b] = (2 * r_idx + 1, c)
                # Connect to row r_idx col c and (later) row r_idx+1 col c
                edges.append((row[c], b))
                # Record top bridge; connect to bottom row after it's created
    # Now connect bridges to rows[r_idx+1]
    qid = 0
    for r_idx in range(7):
        qid += 16  # skip row r_idx
        b_cols = [3, 7, 11, 15] if (r_idx % 2 == 0) else [1, 5, 9, 13]
        for c in b_cols:
            b = qid
            qid += 1
            edges.append((b, rows[r_idx + 1][c]))

    assert qid + 16 == 156 and len(coords) == 156 and len(edges) == 176
    return 156, edges, coords


# Published Kim et al. (Nature 2023) observables on ibm_kyiv
KIM_OBSERVABLES: Dict[str, Dict[int, str]] = {
    "Z62": {62: "Z"},
    "O10": {
        **{q: "X" for q in (13, 29, 31)},
        **{q: "Y" for q in (9, 30)},
        **{q: "Z" for q in (8, 12, 17, 28, 32)},
    },
    "O17": {
        **{q: "X" for q in (37, 41, 52, 56, 57, 58, 62, 79)},
        75: "Y",
        **{q: "Z" for q in (38, 40, 42, 63, 72, 80, 90, 91)},
    },
}


def pauli_lightcone_schedule(
    n_qubits: int,
    edges: List[Tuple[int, int]],
    steps: int,
    observable: Optional[Dict[int, str]],
) -> Tuple[List[Set[int]], List[List[Tuple[int, int]]]]:
    """Compute exact Pauli-commutation backward lightcone per Trotter step.

    Returns (rx_qubits_per_step, rzz_edges_per_step) for steps 0..steps-1.
    If observable is None (full-chip sampling), all qubits and edges are kept.
    """
    if observable is None:
        return [set(range(n_qubits)) for _ in range(steps)], [list(edges) for _ in range(steps)]

    has_xy: Set[int] = {q for q, p in observable.items() if p in ("X", "Y")}
    has_z: Set[int] = {q for q, p in observable.items() if p in ("Z", "Y")}

    rx_per_step: List[Set[int]] = [set() for _ in range(steps)]
    rzz_per_step: List[List[Tuple[int, int]]] = [[] for _ in range(steps)]

    for s in range(steps - 1, -1, -1):
        # Backward through R_ZZ: commutes with I and Z; touches edge iff endpoint in has_xy
        kept_e: List[Tuple[int, int]] = []
        new_z = set(has_z)
        for a, b in edges:
            if a in has_xy or b in has_xy:
                kept_e.append((a, b))
                new_z.add(a)
                new_z.add(b)
        rzz_per_step[s] = kept_e
        has_z = new_z

        # Backward through R_X: commutes with I and X; touches qubit iff q in has_z
        kept_q = set(has_z)
        rx_per_step[s] = kept_q
        has_xy = has_xy | kept_q

    return rx_per_step, rzz_per_step


def generate_ibm_ising_qasm(
    *,
    chip: str = "eagle127",
    steps: int = 5,
    observable_name: str = "full",
    theta: str = "pi4",
    lightcone_prune: bool = False,
    order: str = "default",
) -> Tuple[str, Dict]:
    """Generate OpenQASM 2 circuit and metadata for IBM Kicked Ising."""
    if chip == "eagle127":
        n_full, edges, coords = ibm_eagle_127_edges()
    elif chip == "heron156":
        n_full, edges, coords = ibm_heron_156_edges()
    else:
        raise ValueError(f"Unknown chip: {chip}")

    obs: Optional[Dict[int, str]]
    if observable_name == "full":
        obs = None
    elif observable_name in KIM_OBSERVABLES:
        obs = KIM_OBSERVABLES[observable_name]
    else:
        raise ValueError(f"Unknown observable: {observable_name}")

    if lightcone_prune and obs is not None:
        rx_sched, rzz_sched = pauli_lightcone_schedule(n_full, edges, steps, obs)
    else:
        rx_sched = [set(range(n_full)) for _ in range(steps)]
        rzz_sched = [list(edges) for _ in range(steps)]

    # Compact active qubits if lightcone_prune is enabled
    if lightcone_prune and obs is not None:
        active = sorted(
            set(obs.keys())
            | {q for s in rx_sched for q in s}
            | {q for es in rzz_sched for e in es for q in e}
        )
    else:
        active = list(range(n_full))

    if order == "col_sweep":
        active_sorted = sorted(active, key=lambda q: (coords[q][1], coords[q][0], q))
    else:
        active_sorted = list(active)
    qmap = {old: idx for idx, old in enumerate(active_sorted)}
    n = len(active_sorted)
    m = n if obs is None else 1

    rx_gate = "t" if theta == "pi4" else "s"
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{n}];",
        f"creg c[{m}];",
    ]

    n_rx = 0
    n_rzz = 0
    for s in range(steps):
        qs = sorted(rx_sched[s], key=lambda q: qmap[q])
        for q in qs:
            qi = qmap[q]
            lines.append(f"h q[{qi}];")
            lines.append(f"{rx_gate} q[{qi}];")
            lines.append(f"h q[{qi}];")
            n_rx += 1
        es = sorted(rzz_sched[s], key=lambda e: (min(qmap[e[0]], qmap[e[1]]), max(qmap[e[0]], qmap[e[1]])))
        for a, b in es:
            qa, qb = qmap[a], qmap[b]
            lines.append(f"cz q[{qa}],q[{qb}];")
            lines.append(f"sdg q[{qa}];")
            lines.append(f"sdg q[{qb}];")
            n_rzz += 1

    parity_cx_added = 0
    if obs is None:
        for i in range(n):
            lines.append(f"measure q[{i}] -> c[{i}];")
    else:
        # Rotate measured Pauli string to Z...Z and fan parity onto first qubit in obs
        obs_qubits = sorted(obs.keys(), key=lambda q: qmap[q])
        for q in obs_qubits:
            qi = qmap[q]
            p = obs[q]
            if p == "X":
                lines.append(f"h q[{qi}];")
            elif p == "Y":
                lines.append(f"sdg q[{qi}];")
                lines.append(f"h q[{qi}];")
        tgt = qmap[obs_qubits[0]]
        for q in obs_qubits[1:]:
            lines.append(f"cx q[{qmap[q]}],q[{tgt}];")
            parity_cx_added += 1
        lines.append(f"measure q[{tgt}] -> c[0];")

    meta = {
        "chip": chip,
        "steps": steps,
        "observable": observable_name,
        "theta": theta,
        "lightcone_pruned": lightcone_prune,
        "order": order,
        "n_qubits": n,
        "n_measured": m,
        "n_rx": n_rx,
        "n_rzz_native_2q": n_rzz,
        "native_2q_depth": 3 * steps if not lightcone_prune else None,
        "parity_fanin_cx_excluded_from_fixed": parity_cx_added,
    }
    return "\n".join(lines) + "\n", meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chip", choices=["eagle127", "heron156"], default="eagle127")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--obs", choices=["full", "Z62", "O10", "O17"], default="full")
    ap.add_argument("--theta", choices=["pi4", "pi2"], default="pi4")
    ap.add_argument("--lightcone", action="store_true")
    ap.add_argument("--order", choices=["default", "col_sweep"], default="default")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    qasm, meta = generate_ibm_ising_qasm(
        chip=args.chip,
        steps=args.steps,
        observable_name=args.obs,
        theta=args.theta,
        lightcone_prune=args.lightcone,
        order=args.order,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(qasm)
    import json
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
