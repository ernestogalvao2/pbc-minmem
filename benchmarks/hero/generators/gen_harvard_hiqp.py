#!/usr/bin/env python3
"""Generator for H2: Harvard / QuEra-inspired 12q, 24q, 48q Hypercube IQP (hIQP) ensemble.

Primary sources:
  - Bluvstein et al., Nature 626, 58-65 (2024) [arXiv:2312.03982], Fig. 5 & ED Fig. 6
  - Hangleiter et al., PRX Quantum 6, 020338 (2025) [arXiv:2404.19005], Sec. II.C

NOTE: This is a hardware-inspired ensemble: in-block CZ and permutation-CNOT placements
are randomized subject to the published logical gate-count constraints below (not literal
archived hardware shot sequences).

Logical gate counts matched from Bluvstein et al. Fig. 5 (hyperdepth=1, D=3 [[8,3,2]]):
  - h=2 (4 blocks,  12 logical qubits):  8 logical CCZ,  12 inter-block CNOT,   8 in-block CZ  (20 2q)
  - h=3 (8 blocks,  24 logical qubits): 20 logical CCZ,  36 inter-block CNOT,  36 in-block CZ  (72 2q)
  - h=4 (16 blocks, 48 logical qubits): 48 logical CCZ,  96 inter-block CNOT, 132 in-block CZ (228 2q)

Also supports Hangleiter et al. (2025) hyperdepth=2 with random in-block permutation CNOTs,
and compares native `ccz` (3 magic qubits) vs exact 7-T, 6-CNOT synthesized `ccz`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Dict, List, Tuple


def emit_ccz(lines: List[str], a: int, b: int, c: int, ccz_mode: str) -> None:
    """Emit exact CCZ(a,b,c) either natively or via exact 7-T, 6-CNOT synthesis."""
    if ccz_mode == "native":
        lines.append(f"ccz q[{a}],q[{b}],q[{c}];")
        return
    if ccz_mode == "tsynth":
        # Exact standard diagonal CCZ = diag(1,1,1,1,1,1,1,-1) up to global phase 1:
        #   phase(x,y,z) = (pi/4)(x + y + z - (x^y) - (x^z) - (y^z) + (x^y^z))
        # Using 7 T/Tdg and 6 CNOTs (verified to 1e-15 in verify_generators.py):
        lines.extend([
            f"t q[{a}];",
            f"t q[{b}];",
            f"t q[{c}];",
            f"cx q[{a}],q[{b}];",
            f"tdg q[{b}];",
            f"cx q[{a}],q[{b}];",
            f"cx q[{a}],q[{c}];",
            f"tdg q[{c}];",
            f"cx q[{b}],q[{c}];",
            f"t q[{c}];",
            f"cx q[{a}],q[{c}];",
            f"tdg q[{c}];",
            f"cx q[{b}],q[{c}];",
        ])
        return
    raise ValueError(f"Unknown ccz_mode: {ccz_mode}")


def generate_hiqp_qasm(
    *,
    h_dim: int = 4,
    hyperdepth: int = 1,
    ccz_mode: str = "native",
    variant: str = "bluvstein2024",
    seed: int = 2024,
) -> Tuple[str, Dict]:
    """Generate hypercube IQP OpenQASM 2 circuit on n = 3 * 2^h_dim logical qubits."""
    rng = random.Random(seed)
    n_blocks = 1 << h_dim
    n = 3 * n_blocks

    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{n}];",
        f"creg c[{n}];",
    ]

    # Step 1: Prepare logical |+>^n
    for i in range(n):
        lines.append(f"h q[{i}];")

    n_ccz = 0
    n_inter_cnot = 0
    n_inblock_cz = 0
    n_inblock_cnot = 0

    # Target in-block CZ count matching Bluvstein et al. Fig. 5b (12q: 8 CZ) & 5c (48q: 132 CZ)
    bluv_cz_targets = {2: 8, 3: 36, 4: 132}

    def apply_inblock_iqp(blocks: List[int], cz_budget: List[int], add_z: bool = False) -> None:
        nonlocal n_ccz, n_inblock_cz
        for b in blocks:
            q0, q1, q2 = 3 * b, 3 * b + 1, 3 * b + 2
            emit_ccz(lines, q0, q1, q2, ccz_mode)
            n_ccz += 1
            for pair in ((q0, q1), (q0, q2), (q1, q2)):
                if cz_budget[0] > 0:
                    lines.append(f"cz q[{pair[0]}],q[{pair[1]}];")
                    n_inblock_cz += 1
                    cz_budget[0] -= 1
            if add_z:
                for q in (q0, q1, q2):
                    if rng.random() < 0.5:
                        lines.append(f"z q[{q}];")

    def apply_inblock_cnot(blocks: List[int]) -> None:
        nonlocal n_inblock_cnot
        # Random invertible linear permutation in GL(3, F_2) realized by 2 in-block CNOTs
        for b in blocks:
            qs = [3 * b, 3 * b + 1, 3 * b + 2]
            for _ in range(2):
                c_q, t_q = rng.sample(qs, 2)
                lines.append(f"cx q[{c_q}],q[{t_q}];")
                n_inblock_cnot += 1

    if variant == "bluvstein2024":
        # Exact Bluvstein et al. (Nature 2024) experimental recipe (hIQP, hyperdepth=1):
        # Initial CCZ on all b blocks, then for each hypercube dim k=0..h-1:
        #   transversal CNOTs on dimension k (0->1 bit direction), then CCZ on the b/2 target blocks.
        # Distribute in-block CZs to match exact published logical 2q count (e.g. 96 + 132 = 228 for h=4).
        total_cz = bluv_cz_targets.get(h_dim, 2 * (n_blocks + h_dim * (n_blocks // 2)))
        # Allocate CZs evenly across all (n_blocks + h_dim * n_blocks//2) active block-steps
        total_block_apps = n_blocks + hyperdepth * h_dim * (n_blocks // 2)
        cz_pool = [1] * min(total_cz, 3 * total_block_apps) + [0] * max(0, 3 * total_block_apps - total_cz)
        rng.shuffle(cz_pool)
        cz_iter = iter(cz_pool)

        def apply_bluv_layer(blocks: List[int], is_last: bool) -> None:
            nonlocal n_ccz, n_inblock_cz
            for b in blocks:
                q0, q1, q2 = 3 * b, 3 * b + 1, 3 * b + 2
                emit_ccz(lines, q0, q1, q2, ccz_mode)
                n_ccz += 1
                for pair in ((q0, q1), (q0, q2), (q1, q2)):
                    if next(cz_iter, 0):
                        lines.append(f"cz q[{pair[0]}],q[{pair[1]}];")
                        n_inblock_cz += 1
                if is_last:
                    for q in (q0, q1, q2):
                        if rng.random() < 0.5:
                            lines.append(f"z q[{q}];")

        apply_bluv_layer(list(range(n_blocks)), is_last=False)
        for rep in range(hyperdepth):
            for dim in range(h_dim):
                bit = 1 << dim
                targets: List[int] = []
                for b in range(n_blocks):
                    if (b & bit) == 0:
                        b_other = b | bit
                        # Consistent orientation along dimension (or alternating per ED Fig. 6b)
                        ctrl, tgt = (b, b_other) if ((rep + dim) % 2 == 0) else (b_other, b)
                        for j in range(3):
                            lines.append(f"cx q[{3 * ctrl + j}],q[{3 * tgt + j}];")
                            n_inter_cnot += 1
                        targets.append(tgt)
                apply_bluv_layer(targets, is_last=(rep == hyperdepth - 1 and dim == h_dim - 1))

    elif variant == "hangleiter2025":
        # Full Hangleiter et al. (PRX Quantum 2025) hIQP:
        # In-block degree-3 IQP + in-block permutation CNOTs + random-orientation transversal CNOTs
        for rep in range(hyperdepth):
            for dim in range(h_dim):
                # Random in-block IQP (each CCZ w.p. 1/2, or deterministic CCZ for fixed magic budget)
                for b in range(n_blocks):
                    q0, q1, q2 = 3 * b, 3 * b + 1, 3 * b + 2
                    if rng.random() < 0.5:
                        emit_ccz(lines, q0, q1, q2, ccz_mode)
                        n_ccz += 1
                    for pair in ((q0, q1), (q0, q2), (q1, q2)):
                        if rng.random() < 0.5:
                            lines.append(f"cz q[{pair[0]}],q[{pair[1]}];")
                            n_inblock_cz += 1
                    for q in (q0, q1, q2):
                        if rng.random() < 0.5:
                            lines.append(f"z q[{q}];")
                apply_inblock_cnot(list(range(n_blocks)))
                bit = 1 << dim
                for b in range(n_blocks):
                    if (b & bit) == 0:
                        b_other = b | bit
                        ctrl, tgt = (b, b_other) if rng.random() < 0.5 else (b_other, b)
                        for j in range(3):
                            lines.append(f"cx q[{3 * ctrl + j}],q[{3 * tgt + j}];")
                            n_inter_cnot += 1
        # Final in-block degree-3 IQP layer
        for b in range(n_blocks):
            q0, q1, q2 = 3 * b, 3 * b + 1, 3 * b + 2
            if rng.random() < 0.5:
                emit_ccz(lines, q0, q1, q2, ccz_mode)
                n_ccz += 1
            for pair in ((q0, q1), (q0, q2), (q1, q2)):
                if rng.random() < 0.5:
                    lines.append(f"cz q[{pair[0]}],q[{pair[1]}];")
                    n_inblock_cz += 1
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # Final transversal X-basis readout
    for i in range(n):
        lines.append(f"h q[{i}];")
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")

    meta = {
        "variant": variant,
        "h_dim": h_dim,
        "hyperdepth": hyperdepth,
        "ccz_mode": ccz_mode,
        "seed": seed,
        "n_blocks": n_blocks,
        "n_qubits": n,
        "n_ccz": n_ccz,
        "n_inter_cnot": n_inter_cnot,
        "n_inblock_cz": n_inblock_cz,
        "n_inblock_cnot": n_inblock_cnot,
        "n_logical_2q": n_inter_cnot + n_inblock_cz + n_inblock_cnot,
        "n_2q_if_ccz_synthesized": n_inter_cnot + n_inblock_cz + n_inblock_cnot + 6 * n_ccz,
    }
    return "\n".join(lines) + "\n", meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h-dim", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--hyperdepth", type=int, default=1)
    ap.add_argument("--ccz-mode", choices=["native", "tsynth"], default="native")
    ap.add_argument("--variant", choices=["bluvstein2024", "hangleiter2025"], default="bluvstein2024")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    qasm, meta = generate_hiqp_qasm(
        h_dim=args.h_dim,
        hyperdepth=args.hyperdepth,
        ccz_mode=args.ccz_mode,
        variant=args.variant,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(qasm)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
