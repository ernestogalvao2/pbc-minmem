"""Zero-dependency Python wrapper for PBC-MinMem (ctypes shared library + CLI fallback).

Supports in-memory OpenQASM 2 strings plus lightweight converters from OpenQASM 3,
Stim Clifford+T circuits, and optional Qiskit QuantumCircuit objects.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COMPLETE_MAP = {"off": 0, "z": 1, "xyz": 2, "joint": 3}
_PIVOT_MAP = {
    "newest": 0, "lifo": 0,
    "oldest": 1, "fifo": 1,
    "deadline": 2,
    "weighted": 3,
    "lookahead": 4,
    "hw-aware": 5, "hw_aware": 5,
}
_PIVOT_CLI_NAME = {
    0: "newest", 1: "oldest", 2: "deadline", 3: "weighted", 4: "lookahead", 5: "hw-aware",
}
_GROUP_MAP = {"none": 0, "merge-commuting": 1, "free-groups": 2, "two-sided": 3, "reorder": 4}


class _PbcTask1Options(ctypes.Structure):
    _fields_ = [
        ("shots", ctypes.c_int32),
        ("group_mode", ctypes.c_int32),
        ("complete_readouts", ctypes.c_int32),
        ("min_area", ctypes.c_int32),
        ("pivot_policy", ctypes.c_int32),
        ("seed", ctypes.c_uint32),
        ("threads", ctypes.c_int32),
        ("rus_cap", ctypes.c_int32),
        ("dummy", ctypes.c_int32),
        ("use_mbqc", ctypes.c_int32),
        ("reference_backend", ctypes.c_int32),
        ("null_backend", ctypes.c_int32),
        ("profile_latency", ctypes.c_int32),
        ("hw_report", ctypes.c_int32),
    ]


class _PbcTask2CapOptions(ctypes.Structure):
    _fields_ = [
        ("cap", ctypes.c_int32),
        ("adaptive", ctypes.c_int32),
        ("use_bennett", ctypes.c_int32),
        ("opt_sampling", ctypes.c_int32),
        ("lower_physical_blocks", ctypes.c_int32),
        ("partial_reduce_blocks", ctypes.c_int32),
        ("pivot_policy", ctypes.c_int32),
        ("precision", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("seed", ctypes.c_uint32),
        ("threads", ctypes.c_int32),
        ("rus_cap", ctypes.c_int32),
        ("reference_backend", ctypes.c_int32),
        ("null_backend", ctypes.c_int32),
        ("profile_latency", ctypes.c_int32),
        ("hw_report", ctypes.c_int32),
    ]


def _default_lib_path() -> Path | None:
    for name in ("libpbc_minmem.dylib", "libpbc_minmem.so"):
        cand = _REPO_ROOT / "build" / name
        if cand.exists():
            return cand
    return None


def _default_bin_path() -> Path | None:
    cand = _REPO_ROOT / "build" / "pbc"
    return cand if cand.exists() else None


class PbcMinMem:
    """High-level Python interface to PBC-MinMem (shared library preferred, CLI fallback)."""

    def __init__(self, lib_path: str | os.PathLike[str] | None = None,
                 bin_path: str | os.PathLike[str] | None = None) -> None:
        if lib_path is not None:
            self._lib_path: Path | None = Path(lib_path)
            if not self._lib_path.exists():
                raise FileNotFoundError(f"Explicit shared library not found: {self._lib_path}")
        else:
            self._lib_path = _default_lib_path()
        if bin_path is not None:
            self._bin_path: Path | None = Path(bin_path)
            if not self._bin_path.exists():
                raise FileNotFoundError(f"Explicit CLI binary not found: {self._bin_path}")
        else:
            self._bin_path = _default_bin_path()
        self._lib: ctypes.CDLL | None = None
        if self._lib_path and self._lib_path.exists():
            lib = ctypes.CDLL(str(self._lib_path))
            lib.pbc_version.restype = ctypes.c_char_p
            lib.pbc_default_task1_options.restype = _PbcTask1Options
            lib.pbc_default_task2_cap_options.restype = _PbcTask2CapOptions
            lib.pbc_run_task1_qasm_json.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(_PbcTask1Options),
                ctypes.POINTER(ctypes.c_char_p),
            ]
            lib.pbc_run_task1_qasm_json.restype = ctypes.c_void_p
            lib.pbc_run_task2_cap_qasm_json.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(_PbcTask2CapOptions),
                ctypes.POINTER(ctypes.c_char_p),
            ]
            lib.pbc_run_task2_cap_qasm_json.restype = ctypes.c_void_p
            lib.pbc_free_string.argtypes = [ctypes.c_void_p]
            self._lib = lib
        elif not self._bin_path:
            raise FileNotFoundError(
                "Neither build/libpbc_minmem.{dylib,so} nor build/pbc found; run `make pbc libpbc`."
            )

    @property
    def backend(self) -> str:
        return "ctypes" if self._lib is not None else "cli"

    def _consume_cstr(self, ptr: int | None) -> str | None:
        if not ptr:
            return None
        try:
            return ctypes.string_at(ptr).decode("utf-8")
        finally:
            assert self._lib is not None
            self._lib.pbc_free_string(ptr)

    def _normalize_mode(self, group_mode: str | int) -> int:
        if isinstance(group_mode, int):
            return group_mode
        return _GROUP_MAP[group_mode]

    def _normalize_complete(self, mode: str | int) -> int:
        if isinstance(mode, int):
            return mode
        return _COMPLETE_MAP[mode]

    def _normalize_pivot(self, policy: str | int) -> int:
        if isinstance(policy, int):
            return policy
        return _PIVOT_MAP[policy]

    def sample(
        self,
        qasm: str,
        *,
        shots: int = 1024,
        group_mode: str | int = "reorder",
        complete_readouts: str | int = "off",
        min_area: bool = False,
        pivot_policy: str | int = "newest",
        seed: int = 0,
        threads: int = 1,
        rus_cap: int = 20,
        allow_rus_failure: bool = False,
        dummy: bool = False,
        reference_backend: bool = False,
        null_backend: bool = False,
        profile_latency: bool = False,
        hw_report: bool = False,
    ) -> dict[str, Any]:
        gm = self._normalize_mode(group_mode)
        cm = self._normalize_complete(complete_readouts)
        pp = self._normalize_pivot(pivot_policy)
        if self._lib is not None:
            o = self._lib.pbc_default_task1_options()
            o.shots = shots
            o.group_mode = gm
            o.complete_readouts = cm
            o.min_area = int(min_area)
            o.pivot_policy = pp
            o.seed = seed
            o.threads = threads
            o.rus_cap = rus_cap
            o.dummy = int(dummy)
            o.use_mbqc = 1
            o.reference_backend = int(reference_backend)
            o.null_backend = int(null_backend)
            o.profile_latency = int(profile_latency or hw_report)
            o.hw_report = int(hw_report)
            err = ctypes.c_char_p()
            ptr = self._lib.pbc_run_task1_qasm_json(qasm.encode("utf-8"), ctypes.byref(o), ctypes.byref(err))
            if not ptr:
                msg = err.value.decode("utf-8") if err.value else "unknown error"
                if err.value:
                    self._lib.pbc_free_string(ctypes.cast(err, ctypes.c_void_p))
                raise RuntimeError(msg)
            data = json.loads(self._consume_cstr(ptr) or "{}")
            if (not dummy and not null_backend and not allow_rus_failure
                    and data.get("rus_failures", 0) > 0):
                raise RuntimeError(
                    f"Capped RUS ladder incurred {data['rus_failures']} failure(s) "
                    f"in {data.get('rus_failed_shots', 0)}/{shots} shot(s) "
                    f"(rus_cap={rus_cap}); pass allow_rus_failure=True or raise rus_cap."
                )
            return data

        assert self._bin_path is not None
        with tempfile.TemporaryDirectory(prefix="pbc_py_") as td:
            qpath = Path(td) / "circ.qasm"
            jpath = Path(td) / "out.json"
            qpath.write_text(qasm, encoding="utf-8")
            cmd = [str(self._bin_path), "--task1", str(qpath), "--mbqc", "--shots", str(shots),
                   "--seed", str(seed), "--threads", str(threads), "--rus-cap", str(rus_cap),
                   "--json", str(jpath)]
            gm_flag = {1: "--merge-commuting", 2: "--free-groups", 3: "--two-sided", 4: "--reorder"}.get(gm)
            if gm_flag:
                cmd.append(gm_flag)
            if cm > 0:
                cmd += ["--complete-readouts", {1: "z", 2: "xyz", 3: "joint"}[cm]]
            if min_area:
                cmd.append("--min-area")
            if pp != 0:
                cmd += ["--pivot-policy", _PIVOT_CLI_NAME[pp]]
            if allow_rus_failure:
                cmd.append("--allow-rus-failure")
            if dummy:
                cmd.append("--dummy")
            if reference_backend:
                cmd.append("--reference-backend")
            if null_backend:
                cmd.append("--null-backend")
            if profile_latency:
                cmd.append("--profile-latency")
            if hw_report:
                cmd.append("--hw-report")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            return json.loads(jpath.read_text(encoding="utf-8"))

    def profile(
        self,
        qasm: str,
        *,
        shots: int = 20,
        group_mode: str | int = "reorder",
        complete_readouts: str | int = "off",
        pivot_policy: str | int = "oldest",
        seed: int = 7,
        rus_cap: int = 20,
        hw_report: bool = True,
    ) -> dict[str, Any]:
        return self.sample(
            qasm,
            shots=shots,
            group_mode=group_mode,
            complete_readouts=complete_readouts,
            pivot_policy=pivot_policy,
            seed=seed,
            threads=1,
            rus_cap=rus_cap,
            null_backend=True,
            profile_latency=True,
            hw_report=hw_report,
        )

    def hybrid_cap(
        self,
        qasm: str,
        cap: int,
        *,
        adaptive: bool = True,
        opt_sampling: bool = True,
        use_bennett: bool = False,
        pivot_policy: str | int = "newest",
        precision: float = 0.05,
        confidence: float = 0.99,
        seed: int = 7,
        threads: int = 1,
        rus_cap: int = 20,
        allow_rus_failure: bool = False,
        reference_backend: bool = False,
        null_backend: bool = False,
        profile_latency: bool = False,
        hw_report: bool = False,
    ) -> dict[str, Any]:
        pp = self._normalize_pivot(pivot_policy)
        if self._lib is not None:
            o = self._lib.pbc_default_task2_cap_options()
            o.cap = cap
            o.adaptive = int(adaptive)
            o.use_bennett = int(use_bennett)
            o.opt_sampling = int(opt_sampling)
            o.pivot_policy = pp
            o.precision = precision
            o.confidence = confidence
            o.seed = seed
            o.threads = threads
            o.rus_cap = rus_cap
            o.reference_backend = int(reference_backend)
            o.null_backend = int(null_backend)
            o.profile_latency = int(profile_latency or hw_report)
            o.hw_report = int(hw_report)
            err = ctypes.c_char_p()
            ptr = self._lib.pbc_run_task2_cap_qasm_json(qasm.encode("utf-8"), ctypes.byref(o), ctypes.byref(err))
            if not ptr:
                msg = err.value.decode("utf-8") if err.value else "unknown error"
                if err.value:
                    self._lib.pbc_free_string(ctypes.cast(err, ctypes.c_void_p))
                raise RuntimeError(msg)
            data = json.loads(self._consume_cstr(ptr) or "{}")
            if (not null_backend and not allow_rus_failure
                    and not data.get("rus_guarantee_valid", True)):
                raise RuntimeError(
                    f"Capped RUS systematic error bound ({data.get('rus_sys_error_bound')}) "
                    f"exceeds requested precision {precision} (rus_cap={rus_cap}); "
                    f"pass allow_rus_failure=True or raise rus_cap."
                )
            return data

        assert self._bin_path is not None
        with tempfile.TemporaryDirectory(prefix="pbc_py_") as td:
            qpath = Path(td) / "circ.qasm"
            jpath = Path(td) / "out.json"
            qpath.write_text(qasm, encoding="utf-8")
            cmd = [str(self._bin_path), "--task2", str(qpath), "--cap", str(cap),
                   "--precision", str(precision), "--confidence", str(confidence),
                   "--seed", str(seed), "--threads", str(threads), "--rus-cap", str(rus_cap),
                   "--json", str(jpath)]
            if adaptive:
                cmd.append("--adaptive")
            if opt_sampling:
                cmd.append("--opt-sampling")
            if use_bennett:
                cmd.append("--bennett")
            if pp != 0:
                cmd += ["--pivot-policy", _PIVOT_CLI_NAME[pp]]
            if allow_rus_failure:
                cmd.append("--allow-rus-failure")
            if reference_backend:
                cmd.append("--reference-backend")
            if null_backend:
                cmd.append("--null-backend")
            if profile_latency:
                cmd.append("--profile-latency")
            if hw_report:
                cmd.append("--hw-report")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            return json.loads(jpath.read_text(encoding="utf-8"))


def _split_qasm_statements(text: str) -> list[tuple[int, str]]:
    """Strip // and /* */ comments outside quotes and split on ; outside quotes."""
    cleaned: list[str] = []
    i = 0
    n = len(text)
    in_quote: str | None = None
    while i < n:
        ch = text[i]
        if in_quote is not None:
            cleaned.append(ch)
            if ch == "\\" and i + 1 < n:
                cleaned.append(text[i + 1])
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            cleaned.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            if end == -1:
                raise ValueError("Unterminated block comment in OpenQASM 3 input.")
            for c in text[i : end + 2]:
                if c == "\n":
                    cleaned.append("\n")
            i = end + 2
            continue
        cleaned.append(ch)
        i += 1
    if in_quote is not None:
        raise ValueError("Unterminated quoted string in OpenQASM 3 input.")

    src = "".join(cleaned)
    out: list[tuple[int, str]] = []
    buf: list[str] = []
    in_quote = None
    line_no = 1
    stmt_start_line = 1
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if in_quote is not None:
            buf.append(ch)
            if ch == "\n":
                line_no += 1
            if ch == "\\" and i + 1 < n:
                buf.append(src[i + 1])
                if src[i + 1] == "\n":
                    line_no += 1
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            if not buf:
                stmt_start_line = line_no
            in_quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                out.append((stmt_start_line, stmt + ";"))
            buf.clear()
            i += 1
            continue
        if not buf and ch.isspace():
            if ch == "\n":
                line_no += 1
            i += 1
            continue
        if not buf:
            stmt_start_line = line_no
        if ch == "\n":
            line_no += 1
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        out.append((stmt_start_line, tail))
    return out


def from_qasm3(text: str) -> str:
    """Convert a common subset of OpenQASM 3 into strict OpenQASM 2.

    Preserves statement order so mid-circuit measurements on active wires are
    never silently moved to the end; rejects mid-circuit operations on measured
    qubits, multiple registers, and classical control flow.
    """
    n_q = 0
    n_c = 0
    qname: str | None = None
    cname: str | None = None
    stmts: list[str] = []
    measured_qubits: set[int] = set()
    for ln_no, line in _split_qasm_statements(text):
        if not line:
            continue
        if re.match(r"^OPENQASM\b[^;]*;$", line) or re.match(r'^include\s+(?:"[^"]*"|\'[^\']*\')\s*;$', line):
            continue
        if re.match(r"^(if|for|while|switch|reset|gate|def|cal|defcal)\b", line):
            raise ValueError(f"Line {ln_no}: unsupported OpenQASM 3 construct: {line}")
        m = re.match(r"^qubit\[(\d+)\]\s+(\w+);$", line)
        if m:
            if qname is not None:
                raise ValueError(f"Line {ln_no}: multiple qubit registers are not supported")
            n_q, qname = int(m.group(1)), m.group(2)
            continue
        m = re.match(r"^bit\[(\d+)\]\s+(\w+);$", line)
        if m:
            if cname is not None:
                raise ValueError(f"Line {ln_no}: multiple classical registers are not supported")
            n_c, cname = int(m.group(1)), m.group(2)
            continue
        m = re.match(r"^qreg\s+(\w+)\[(\d+)\];$", line)
        if m:
            if qname is not None:
                raise ValueError(f"Line {ln_no}: multiple qubit registers are not supported")
            qname, n_q = m.group(1), int(m.group(2))
            continue
        m = re.match(r"^creg\s+(\w+)\[(\d+)\];$", line)
        if m:
            if cname is not None:
                raise ValueError(f"Line {ln_no}: multiple classical registers are not supported")
            cname, n_c = m.group(1), int(m.group(2))
            continue
        m = re.match(r"^(\w+)\[(\d+)\]\s*=\s*measure\s+(\w+)\[(\d+)\];$", line)
        if m:
            measured_qubits.add(int(m.group(4)))
            stmts.append(f"measure {m.group(3)}[{m.group(4)}] -> {m.group(1)}[{m.group(2)}];")
            continue
        m = re.match(r"^measure\s+(\w+)\[(\d+)\]\s*->\s*(\w+)\[(\d+)\];?$", line)
        if m:
            measured_qubits.add(int(m.group(2)))
            stmts.append(f"measure {m.group(1)}[{m.group(2)}] -> {m.group(3)}[{m.group(4)}];")
            continue
        if qname is not None:
            for qref in re.findall(rf"\b{re.escape(qname)}\[(\d+)\]", line):
                qi = int(qref)
                if qi in measured_qubits:
                    raise ValueError(
                        f"Line {ln_no}: gate acts on already-measured qubit {qname}[{qi}] "
                        f"(mid-circuit measurement is not supported): {line}"
                    )
        stmts.append(line if line.endswith(";") else line + ";")
    if n_q <= 0 or qname is None:
        raise ValueError("No qubit register found in OpenQASM 3 input.")
    if n_c <= 0:
        n_c = n_q
    if cname is None:
        cname = "c"
    header = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg {qname}[{n_q}];",
        f"creg {cname}[{n_c}];",
    ]
    return "\n".join(header + stmts) + "\n"


def from_stim(text: str) -> str:
    """Convert Stim-like Clifford+T circuit text into strict OpenQASM 2.

    Supports standard Clifford/measurement Stim instructions plus `T` / `T_DAG`
    non-Clifford extensions. Preserves statement order and rejects gates acting
    on previously measured qubits (mid-circuit measurements).
    """
    gate_1q = {
        "H": "h", "S": "s", "S_DAG": "sdg", "X": "x", "Y": "y", "Z": "z",
        "T": "t", "T_DAG": "tdg",
    }
    gate_2q = {"CX": "cx", "CNOT": "cx", "CZ": "cz"}
    stmts: list[str] = []
    measured_qubits: set[int] = set()
    c_idx = 0
    max_q = -1
    for ln_no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("TICK", "QUBIT_COORDS", "SHIFT_COORDS", "BARRIER")):
            continue
        toks = line.split()
        op = toks[0].upper()
        for t in toks[1:]:
            if t.startswith("rec[") or t.startswith("!"):
                raise ValueError(f"Line {ln_no}: unsupported Stim target '{t}' in: {line}")
        args = [int(t) for t in toks[1:]]
        if any(q < 0 for q in args):
            raise ValueError(f"Line {ln_no}: negative qubit index in: {line}")
        if args:
            max_q = max(max_q, max(args))
        if op in gate_1q:
            g = gate_1q[op]
            for q in args:
                if q in measured_qubits:
                    raise ValueError(
                        f"Line {ln_no}: gate {op} acts on already-measured qubit {q} "
                        f"(mid-circuit measurement is not supported)"
                    )
                if g == "y":
                    stmts.append(f"z q[{q}];")
                    stmts.append(f"x q[{q}];")
                else:
                    stmts.append(f"{g} q[{q}];")
        elif op in gate_2q:
            if len(args) % 2 != 0:
                raise ValueError(f"Line {ln_no}: odd number of targets for {op}: {line}")
            g = gate_2q[op]
            for i in range(0, len(args), 2):
                a, b = args[i], args[i + 1]
                if a in measured_qubits or b in measured_qubits:
                    raise ValueError(
                        f"Line {ln_no}: gate {op} acts on already-measured qubit ({a}, {b}) "
                        f"(mid-circuit measurement is not supported)"
                    )
                stmts.append(f"{g} q[{a}],q[{b}];")
        elif op in ("M", "MZ"):
            for q in args:
                measured_qubits.add(q)
                stmts.append(f"measure q[{q}] -> c[{c_idx}];")
                c_idx += 1
        else:
            raise ValueError(f"Line {ln_no}: unsupported Stim instruction: {op}")
    if max_q < 0:
        raise ValueError("No qubits found in Stim input.")
    n_q = max_q + 1
    if c_idx == 0:
        for q in range(n_q):
            stmts.append(f"measure q[{q}] -> c[{c_idx}];")
            c_idx += 1
    header = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{n_q}];",
        f"creg c[{c_idx}];",
    ]
    return "\n".join(header + stmts) + "\n"


def from_qiskit(qc: Any) -> str:
    """Convert a Qiskit QuantumCircuit (duck-typed) into strict OpenQASM 2."""
    from qiskit import qasm2  # imported lazily; optional dependency
    return qasm2.dumps(qc)


if __name__ == "__main__":
    pbc = PbcMinMem()
    demo_q3 = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
t q[0];
h q[0];
cx q[0],q[1];
c[0] = measure q[0];
c[1] = measure q[1];
"""
    q2 = from_qasm3(demo_q3)
    # S1 regression checks: directives and gates sharing a line, quoted semicolons, comments.
    q2_oneline = from_qasm3('OPENQASM 3.0; include "stdgates.inc"; qubit[1] q; bit[1] c; x q[0]; t q[0]; c[0] = measure q[0];')
    assert "x q[0];" in q2_oneline and "t q[0];" in q2_oneline and "measure q[0] -> c[0];" in q2_oneline, q2_oneline
    res_ol = pbc.sample(q2_oneline, shots=16, seed=7)
    assert res_ol["histogram"] == {"1": 16}, res_ol
    q2_cmt = from_qasm3('include "stdgates.inc"; x q[0]; // comment; with; semicolons\nqubit[1] q; bit[1] c; c[0] = measure q[0];\n')
    assert "x q[0];" in q2_cmt, q2_cmt
    q2_qsemi = from_qasm3('include "a;b.inc"; qubit[1] q; bit[1] c; x q[0]; c[0] = measure q[0];')
    assert "x q[0];" in q2_qsemi, q2_qsemi
    _post_err = False
    try:
        from_qasm3('OPENQASM 3.0; qubit[1] q; bit[1] c; c[0] = measure q[0]; x q[0];')
    except ValueError:
        _post_err = True
    assert _post_err, "from_qasm3 did not reject same-line post-measurement gate"
    _quote_err = False
    try:
        from_qasm3('include "stdgates.inc; x q[0];')
    except ValueError:
        _quote_err = True
    assert _quote_err, "from_qasm3 did not reject unterminated quoted string"
    res_base = pbc.sample(q2, shots=256, seed=7, hw_report=False)
    res_s = pbc.sample(q2, shots=256, seed=7, hw_report=True)
    assert len(res_s["hw_report"]) == 5 and res_s["live_probe"] == 1
    assert not res_s["synthetic"] and res_s["histogram"] == res_base["histogram"]
    res_p = pbc.profile(q2, shots=8, seed=7)
    assert res_p["synthetic"] and res_p["result_kind"] == "synthetic_profile" and "histogram" not in res_p
    stim_txt = "H 0 1\nT 0\nCX 0 1\nT_DAG 1\nH 0 1\nM 0 1\n"
    res_st = pbc.sample(from_stim(stim_txt), shots=256, seed=7)
    assert sum(res_st["histogram"].values()) == 256
    cap_q2 = (Path(_REPO_ROOT) / "tests/cap/e2e_ising6x3.qasm").read_text(encoding="utf-8")
    res_c = pbc.hybrid_cap(cap_q2, cap=2, precision=0.05, confidence=0.99, seed=7)
    assert res_c["live_max"] <= 2 and res_c["n_over_cap"] == 0 and not res_c["synthetic"]
    print(f"pbc_minmem.py self-test OK (backend={pbc.backend}, "
          f"sample_hw_rows={len(res_s['hw_report'])}, cap_samples={res_c['samples']})")
