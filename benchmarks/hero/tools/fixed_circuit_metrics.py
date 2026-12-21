#!/usr/bin/env python3
"""Fixed-circuit baseline metrics and exact backward causal lightcone pruner
for OpenQASM 2 circuits targeting PBC-MinMem.

Provides apples-to-apples comparisons against dynamic adaptive PBC across:
  1. Peak live qubit count (active qubits in full vs. lightcone-pruned circuit)
  2. Gate counts (1q, 2q, 3q, non-Clifford T/CS/CCZ, plus optional native hardware overrides)
  3. Circuit depth & qubit lifetime (ASAP parallel depth and per-qubit span)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from typing import Dict, List, Optional, Set, Tuple


_QREG_RE = re.compile(r"^qreg\s+([A-Za-z_]\w*)\[(\d+)\]\s*;")
_CREG_RE = re.compile(r"^creg\s+([A-Za-z_]\w*)\[(\d+)\]\s*;")
_MEAS_RE = re.compile(
    r"^measure\s+([A-Za-z_]\w*)\[(\d+)\]\s*->\s*([A-Za-z_]\w*)\[(\d+)\]\s*;"
)
_GATE_RE = re.compile(r"^([A-Za-z_]\w*(?:\([^)]*\))?)\s+([^;]+);")
_QARG_RE = re.compile(r"([A-Za-z_]\w*)\[(\d+)\]")

_NON_CLIFFORD_1Q = {"t", "tdg"}
_NON_CLIFFORD_2Q = {"cs", "csdg"}
_NON_CLIFFORD_3Q = {"ccz", "ccx"}


@dataclass
class GateOp:
    name: str          # lowercase gate op (e.g. 'h', 'cx', 't', 'ccz', 'rz(...)')
    qubits: Tuple[int, ...]
    raw_line: str


@dataclass
class ParsedCircuit:
    n_qubits: int
    n_cbits: int
    qreg_name: str
    creg_name: str
    gates: List[GateOp]
    measures: List[Tuple[int, int]]   # (qubit_idx, cbit_idx)


@dataclass
class FixedCircuitMetrics:
    n_qubits: int
    n_active_qubits: int
    n_measured: int
    n_gates_total: int
    n_1q: int
    n_2q: int
    n_3q: int
    n_t: int
    n_cs: int
    n_ccz: int
    n_rot: int
    total_depth: int
    two_qubit_depth: int
    max_qubit_span_layers: int
    mean_qubit_span_layers: float
    # Optional hardware-native overrides (e.g. 1 ECR per R_ZZ(-pi/2), 1 iSWAP per iSWAP)
    native_2q_gates: Optional[int] = None
    native_2q_depth: Optional[int] = None
    native_note: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


def parse_qasm(qasm_text: str) -> ParsedCircuit:
    """Parse the OpenQASM 2 subset accepted by PBC-MinMem."""
    n_qubits = 0
    n_cbits = 0
    qreg_name = "q"
    creg_name = "c"
    gates: List[GateOp] = []
    measures: List[Tuple[int, int]] = []

    for raw in qasm_text.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith("OPENQASM") or line.startswith("include ") or line.startswith("barrier"):
            continue
        m = _QREG_RE.match(line)
        if m:
            qreg_name, n_qubits = m.group(1), int(m.group(2))
            continue
        m = _CREG_RE.match(line)
        if m:
            creg_name, n_cbits = m.group(1), int(m.group(2))
            continue
        m = _MEAS_RE.match(line)
        if m:
            measures.append((int(m.group(2)), int(m.group(4))))
            continue
        m = _GATE_RE.match(line)
        if m:
            gname = m.group(1).lower()
            qargs = tuple(int(q) for _, q in _QARG_RE.findall(m.group(2)))
            if not qargs:
                raise ValueError(f"Malformed gate line (no qubit args): {line}")
            gates.append(GateOp(name=gname, qubits=qargs, raw_line=line))
            continue
        raise ValueError(f"Unrecognized OpenQASM line: {line}")

    return ParsedCircuit(
        n_qubits=n_qubits,
        n_cbits=n_cbits,
        qreg_name=qreg_name,
        creg_name=creg_name,
        gates=gates,
        measures=measures,
    )


def compute_fixed_metrics(
    circ: ParsedCircuit,
    *,
    native_2q_gates: Optional[int] = None,
    native_2q_depth: Optional[int] = None,
    native_note: str = "",
) -> FixedCircuitMetrics:
    """Compute exact ASAP parallel depth, gate counts, and qubit lifetimes."""
    n_1q = n_2q = n_3q = 0
    n_t = n_cs = n_ccz = n_rot = 0

    # ASAP layer scheduling on all gates, and separately on multi-qubit (>=2q) gates
    all_layer = [0] * circ.n_qubits
    mq_layer = [0] * circ.n_qubits
    first_layer: Dict[int, int] = {}
    last_layer: Dict[int, int] = {}
    active: Set[int] = set()

    for op in circ.gates:
        k = len(op.qubits)
        if k == 1:
            n_1q += 1
            if op.name in _NON_CLIFFORD_1Q:
                n_t += 1
            elif op.name.startswith(("rz(", "p(", "u1(")):
                n_rot += 1
        elif k == 2:
            n_2q += 1
            if op.name in _NON_CLIFFORD_2Q:
                n_cs += 1
        elif k == 3:
            n_3q += 1
            if op.name in _NON_CLIFFORD_3Q:
                n_ccz += 1

        t_all = max(all_layer[q] for q in op.qubits) + 1
        for q in op.qubits:
            all_layer[q] = t_all
            active.add(q)
            if q not in first_layer:
                first_layer[q] = t_all
            last_layer[q] = t_all

        if k >= 2:
            t_mq = max(mq_layer[q] for q in op.qubits) + 1
            for q in op.qubits:
                mq_layer[q] = t_mq

    for q, _ in circ.measures:
        active.add(q)
        if q not in first_layer:
            first_layer[q] = 1
            last_layer[q] = 1

    total_depth = max(all_layer) if circ.n_qubits > 0 else 0
    two_qubit_depth = max(mq_layer) if circ.n_qubits > 0 else 0

    spans = [last_layer[q] - first_layer[q] + 1 for q in active]
    max_span = max(spans) if spans else 0
    mean_span = (sum(spans) / len(spans)) if spans else 0.0

    return FixedCircuitMetrics(
        n_qubits=circ.n_qubits,
        n_active_qubits=len(active),
        n_measured=len(circ.measures),
        n_gates_total=len(circ.gates),
        n_1q=n_1q,
        n_2q=n_2q,
        n_3q=n_3q,
        n_t=n_t,
        n_cs=n_cs,
        n_ccz=n_ccz,
        n_rot=n_rot,
        total_depth=total_depth,
        two_qubit_depth=two_qubit_depth,
        max_qubit_span_layers=max_span,
        mean_qubit_span_layers=round(mean_span, 3),
        native_2q_gates=native_2q_gates,
        native_2q_depth=native_2q_depth,
        native_note=native_note,
    )


def prune_backward_lightcone(
    circ: ParsedCircuit,
    *,
    drop_initial_z_diagonal: bool = True,
) -> Tuple[str, ParsedCircuit]:
    """Exact backward causal lightcone pruning from measured qubits.

    Drops any gate outside the backward causal cone of `circ.measures`.
    Optionally drops leading Z-diagonal gates (z, s, sdg, t, tdg, cz, cs, csdg, ccz)
    acting solely on qubits still in |0> (exact global-phase / identity reduction).
    Compacts surviving active qubits to contiguous indices 0..k-1.
    """
    cone: Set[int] = {q for q, _ in circ.measures}
    kept_rev: List[GateOp] = []
    for op in reversed(circ.gates):
        if any(q in cone for q in op.qubits):
            kept_rev.append(op)
            cone.update(op.qubits)
    kept = list(reversed(kept_rev))

    if drop_initial_z_diagonal:
        z_diag = {"z", "s", "sdg", "t", "tdg", "cz", "cs", "csdg", "ccz", "rz", "p", "u1"}
        non_zero: Set[int] = set()
        filtered: List[GateOp] = []
        for op in kept:
            base = op.name.split("(", 1)[0]
            if base in z_diag and all(q not in non_zero for q in op.qubits):
                continue
            if base == "cx" and op.qubits[0] not in non_zero:
                # CNOT with control in |0> is identity!
                continue
            filtered.append(op)
            if base not in z_diag:
                if base == "cx":
                    non_zero.add(op.qubits[1])
                else:
                    non_zero.update(op.qubits)
        kept = filtered

    used_qubits = sorted({q for op in kept for q in op.qubits} | {q for q, _ in circ.measures})
    qmap = {old: new for new, old in enumerate(used_qubits)}
    new_n = max(1, len(used_qubits))
    new_m = max(1, len(circ.measures))

    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{new_n}];",
        f"creg c[{new_m}];",
    ]
    new_gates: List[GateOp] = []
    for op in kept:
        mapped = tuple(qmap[q] for q in op.qubits)
        args = ",".join(f"q[{q}]" for q in mapped)
        line = f"{op.name} {args};"
        lines.append(line)
        new_gates.append(GateOp(name=op.name, qubits=mapped, raw_line=line))

    new_measures: List[Tuple[int, int]] = []
    for c_idx, (q_old, _) in enumerate(circ.measures):
        q_new = qmap[q_old]
        lines.append(f"measure q[{q_new}] -> c[{c_idx}];")
        new_measures.append((q_new, c_idx))

    qasm_out = "\n".join(lines) + "\n"
    parsed_out = ParsedCircuit(
        n_qubits=new_n,
        n_cbits=new_m,
        qreg_name="q",
        creg_name="c",
        gates=new_gates,
        measures=new_measures,
    )
    return qasm_out, parsed_out


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    if len(sys.argv) < 2:
        print("Usage: fixed_circuit_metrics.py <circuit.qasm> [--prune-out out.qasm]", file=sys.stderr)
        sys.exit(2)
    text = Path(sys.argv[1]).read_text()
    c = parse_qasm(text)
    full_m = compute_fixed_metrics(c)
    pruned_qasm, pc = prune_backward_lightcone(c)
    pruned_m = compute_fixed_metrics(pc)
    if "--prune-out" in sys.argv:
        idx = sys.argv.index("--prune-out")
        Path(sys.argv[idx + 1]).write_text(pruned_qasm)
    print(json.dumps({"full": full_m.to_dict(), "lightcone_pruned": pruned_m.to_dict()}, indent=2))
