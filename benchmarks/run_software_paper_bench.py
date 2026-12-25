#!/usr/bin/env python3
"""Controlled benchmark suite for the PBC-MinMem software paper (EuroQHPC-I).

Run on AC/mains power with Low Power Mode off for consistent timing:
    python3 benchmarks/run_software_paper_bench.py --out results/software-paper-bench.json

Covers four reproducible experiments (1 thread, fixed seeds, zero AOT):
  A. Task 1 lineage & ablation: CompHybPBC (Python) -> PACTS (Python/Aer) ->
     PBC_cpp (C++ 2023) -> PBC_cpp_opt (C++ 2025 compressed) -> PBC-MinMem
     (--free-groups, --two-sided, --reorder).
  B. Task 2 hybrid estimation: CompHybPBC (Python --vq) vs PBC-MinMem (--vq,
     --cap static Hoeffding/Binomial, --cap --adaptive --opt-sampling), plus
     native CS/CCZ vs T-synthesized mixed parity.
  C. Large-scale sampling (64-100 qubits, 7 circuits) + --dummy structural
     probing (including circuits beyond dense CPU statevector width).
  D. Pure inter-step classical controller latency (--null-backend --profile-latency)
     and qubit dwell-time comparison (--pivot-policy newest vs oldest).
"""
import argparse
import hashlib
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_MINMEM = os.path.join(REPO, "build", "pbc")
# Optional external baseline locations (skipped cleanly when unset or absent).
BIN_PBC23 = os.environ.get("PBC_CPP23_BIN", "")
BIN_PBCOPT = os.environ.get("PBC_CPPOPT_BIN", "")
COMPHYB_DIR = os.environ.get("PBC_COMPHYB_DIR", "")
PACTS_DIR = os.environ.get("PBC_PACTS_DIR", "")
PY_QISKIT = os.environ.get("PBC_QISKIT_PY", sys.executable)


def machine_meta():
    def cmd_out(args):
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return ""

    def first_line(txt, default="unknown"):
        lines = txt.splitlines()
        return lines[0].strip() if lines else default

    def detect_ram_gb():
        if platform.system() == "Darwin":
            raw = cmd_out(["sysctl", "-n", "hw.memsize"])
            try:
                return round(int(raw) / (1024 ** 3), 1)
            except (TypeError, ValueError):
                return 0.0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("MemTotal:"):
                        kb = int(ln.split()[1])
                        return round(kb / (1024 ** 2), 1)
        except Exception:
            pass
        return 0.0

    def detect_cpu():
        if platform.system() == "Darwin":
            return cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "unknown"
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("model name") and ":" in ln:
                        return ln.split(":", 1)[1].strip()
        except Exception:
            pass
        return platform.processor() or "unknown"

    def detect_git_commit():
        return cmd_out(["git", "-C", REPO, "rev-parse", "--short", "HEAD"]) or "exported"

    def detect_git_dirty():
        st = cmd_out(["git", "-C", REPO, "status", "--porcelain"])
        return bool(st)

    def detect_version():
        v = cmd_out([BIN_MINMEM, "--version"])
        return v or "1.0.0"

    def detect_bin_sha():
        try:
            with open(BIN_MINMEM, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
        except Exception:
            return ""

    cxx = os.environ.get("CXX", "g++")
    is_mac = platform.system() == "Darwin"
    ncpu_raw = cmd_out(["sysctl", "-n", "hw.ncpu"]) if is_mac else ""
    ncpu = ncpu_raw if ncpu_raw else str(os.cpu_count() or "unknown")
    power = first_line(cmd_out(["pmset", "-g", "ps"]), "unknown") if is_mac else "n/a"
    return {
        "pbc_minmem_version": detect_version(),
        "git_commit": detect_git_commit(),
        "git_dirty": detect_git_dirty(),
        "binary_sha256": detect_bin_sha(),
        "cpu": detect_cpu(),
        "ncpu": ncpu,
        "ram_gb": detect_ram_gb(),
        "platform": platform.platform(),
        "compiler": first_line(cmd_out([cxx, "--version"]), "unknown"),
        "python": platform.python_version(),
        "power_source": power,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def qasm_sha256(qasm_txt):
    return hashlib.sha256(qasm_txt.encode("utf-8")).hexdigest()[:16]


def pacts_compat(txt):
    out = []
    for ln in txt.splitlines():
        m = re.match(r"^\s*tdg\s+([^;]+);\s*$", ln)
        if m:
            a = m.group(1).strip()
            out.append(f"t {a};")
            out.append(f"sdg {a};")
        else:
            out.append(ln)
    return "\n".join(out) + "\n"


def pbc23_compat(txt):
    out = []
    for ln in txt.splitlines():
        s = ln.strip()
        m = re.match(r"^sdg\s+([^;]+);$", s)
        if m:
            a = m.group(1).strip()
            out.extend([f"s {a};", f"s {a};", f"s {a};"])
            continue
        m = re.match(r"^z\s+([^;]+);$", s)
        if m:
            a = m.group(1).strip()
            out.extend([f"s {a};", f"s {a};"])
            continue
        m = re.match(r"^x\s+([^;]+);$", s)
        if m:
            a = m.group(1).strip()
            out.extend([f"h {a};", f"s {a};", f"s {a};", f"h {a};"])
            continue
        m = re.match(r"^cz\s+([^,]+),\s*([^;]+);$", s)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
            out.extend([f"h {b};", f"cx {a},{b};", f"h {b};"])
            continue
        out.append(ln)
    return "\n".join(out) + "\n"


def gen_tfim1d(n, steps):
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for _ in range(steps):
        for i in range(n - 1):
            lines += [f"cx q[{i}],q[{i+1}];", f"t q[{i+1}];", f"cx q[{i}],q[{i+1}];"]
        for i in range(n):
            lines += [f"h q[{i}];", f"t q[{i}];", f"h q[{i}];"]
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_tfim2d(side, steps):
    n = side * side
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    bonds = []
    for r in range(side):
        for c in range(side):
            u = r * side + c
            if c + 1 < side:
                bonds.append((u, u + 1))
            if r + 1 < side:
                bonds.append((u, u + side))
    for _ in range(steps):
        for u, v in bonds:
            lines += [f"cx q[{u}],q[{v}];", f"t q[{v}];", f"cx q[{u}],q[{v}];"]
        for i in range(n):
            lines += [f"h q[{i}];", f"t q[{i}];", f"h q[{i}];"]
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_heis1d(n, steps):
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i in range(0, n, 2):
        lines.append(f"h q[{i}];")
    for _ in range(steps):
        for i in range(n - 1):
            # ZZ
            lines += [f"cx q[{i}],q[{i+1}];", f"t q[{i+1}];", f"cx q[{i}],q[{i+1}];"]
            # XX
            lines += [f"h q[{i}];", f"h q[{i+1}];",
                      f"cx q[{i}],q[{i+1}];", f"t q[{i+1}];", f"cx q[{i}],q[{i+1}];",
                      f"h q[{i}];", f"h q[{i+1}];"]
            # YY
            lines += [f"sdg q[{i}];", f"h q[{i}];", f"sdg q[{i+1}];", f"h q[{i+1}];",
                      f"cx q[{i}],q[{i+1}];", f"t q[{i+1}];", f"cx q[{i}],q[{i+1}];",
                      f"h q[{i}];", f"s q[{i}];", f"h q[{i+1}];", f"s q[{i+1}];"]
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_rqc_5x5(t_cnt, seed=5):
    """Random 2D 5x5 Clifford+T grid (40 cycles, t_cnt T gates) matching lineage suite."""
    rng = random.Random(seed)
    n = 25
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i in range(n):
        lines.append(f"h q[{i}];")
    edges = []
    for r in range(5):
        for c in range(5):
            u = r * 5 + c
            if c + 1 < 5:
                edges.append((u, u + 1))
            if r + 1 < 5:
                edges.append((u, u + 5))
    t_cycles = sorted(rng.sample(range(40), min(40, t_cnt)))
    rem_t = t_cnt
    for cyc in range(40):
        # Random disjoint CZ/CX bonds + single-qubit Cliffords
        u, v = rng.choice(edges)
        lines.append(f"cx q[{u}],q[{v}];")
        for _ in range(3):
            q = rng.randrange(n)
            lines.append(f"{rng.choice(['h', 's'])} q[{q}];")
        if rem_t > 0 and (cyc in t_cycles or 40 - cyc <= rem_t):
            q = rng.randrange(n)
            lines.append(f"t q[{q}];")
            rem_t -= 1
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_random_chain_64(seed=2026):
    """Exact match to Papers/Paper1/checks/extra_sampling.py ('brickwork')."""
    rng = random.Random(seed)
    n = 64
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i in range(n):
        lines.append(f"h q[{i}];")
    for layer in range(6):
        for i in range(n):
            lines.append(f"{rng.choice(('h', 's', 't'))} q[{i}];")
        for i in range(layer % 2, n - 1, 2):
            a, b = (i, i + 1) if rng.randrange(2) else (i + 1, i)
            lines.append(f"cx q[{a}],q[{b}];")
    for i in range(n):
        lines.append(f"h q[{i}];")
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def gen_cs_ccz_chain_64():
    """Exact match to Papers/Paper1/checks/extra_sampling.py ('phase')."""
    n = 64
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for i in range(n):
        lines.append(f"h q[{i}];")
    for i in range(n):
        if i + 1 < n:
            lines.append(f"cs q[{i}],q[{i+1}];")
        if i + 2 < n:
            lines.append(f"ccz q[{i}],q[{i+1}],q[{i+2}];")
    for i in range(n):
        lines.append(f"h q[{i}];")
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def run_cmd(argv, timeout_s=180.0):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"timeout": True, "wall_ms": timeout_s * 1000.0}
    dt = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        err = (p.stderr.strip() or p.stdout.strip())[-240:]
        return {"error": err, "wall_ms": dt}
    return {"ok": True, "wall_ms": dt, "stdout": p.stdout}


def run_comphyb_t1(qasm_txt, name, shots, timeout_s=120.0):
    if not COMPHYB_DIR or not os.path.exists(COMPHYB_DIR):
        return {"skipped": "CompHybPBC not configured"}
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, name + ".qasm"), "w") as f:
            f.write(pbc23_compat(qasm_txt))
        code = (
            "import sys, types, time\n"
            "m = types.ModuleType('matplotlib'); m.__version__='0.0'; m.use=lambda *a,**k: None; m.rcParams={}\n"
            "p = types.ModuleType('matplotlib.pyplot'); m.pyplot=p\n"
            "t = types.ModuleType('matplotlib.ticker'); m.ticker=t\n"
            "sys.modules['matplotlib']=m; sys.modules['matplotlib.pyplot']=p; sys.modules['matplotlib.ticker']=t\n"
            "import qiskit, qiskit_aer\n"
            "if not hasattr(qiskit, '__qiskit_version__'): qiskit.__qiskit_version__ = qiskit.__version__\n"
            "qiskit.providers.aer = qiskit_aer; sys.modules['qiskit.providers.aer'] = qiskit_aer\n"
            f"sys.path.insert(0, {COMPHYB_DIR!r})\n"
            "import c_and_c as cc\n"
            "t0 = time.perf_counter()\n"
            f"cc.run_pbc({(d + '/')!r}, {name!r}, 'MSI_py', 'Comp_py', 'Res_py', "
            f"shots={shots}, paths_to_file=0, dummy=False, greedy_order=1, plot_hist=False, norm_hist=False)\n"
            "print(f'MS={(time.perf_counter()-t0)*1000.0:.3f}')\n"
        )
        r = run_cmd([PY_QISKIT, "-B", "-c", code], timeout_s=timeout_s)
        if not r.get("ok"):
            return r
        m = re.search(r"MS=([0-9.]+)", r["stdout"])
        return {"ok": True, "run_ms": float(m.group(1)) if m else r["wall_ms"], "wall_ms": round(r["wall_ms"], 2)}


def run_comphyb_t2(qasm_txt, name, vq, precision, confidence, timeout_s=120.0):
    if not COMPHYB_DIR or not os.path.exists(COMPHYB_DIR):
        return {"skipped": "CompHybPBC not configured"}
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, name + ".qasm"), "w") as f:
            f.write(pbc23_compat(qasm_txt))
        code = (
            "import sys, types, time\n"
            "m = types.ModuleType('matplotlib'); m.__version__='0.0'; m.use=lambda *a,**k: None; m.rcParams={}\n"
            "p = types.ModuleType('matplotlib.pyplot'); m.pyplot=p\n"
            "t = types.ModuleType('matplotlib.ticker'); m.ticker=t\n"
            "sys.modules['matplotlib']=m; sys.modules['matplotlib.pyplot']=p; sys.modules['matplotlib.ticker']=t\n"
            "import qiskit, qiskit_aer\n"
            "if not hasattr(qiskit, '__qiskit_version__'): qiskit.__qiskit_version__ = qiskit.__version__\n"
            "qiskit.providers.aer = qiskit_aer; sys.modules['qiskit.providers.aer'] = qiskit_aer\n"
            f"sys.path.insert(0, {COMPHYB_DIR!r})\n"
            "import c_and_c as cc\n"
            "t0 = time.perf_counter()\n"
            f"cc.hybrid_pbc({(d + '/')!r}, {name!r}, 'MSI_py', 'Res_py', "
            f"greedy_order=1, virtual_qubits={vq}, precision={precision}, confidence_level={confidence})\n"
            "print(f'MS={(time.perf_counter()-t0)*1000.0:.3f}')\n"
        )
        r = run_cmd([PY_QISKIT, "-B", "-c", code], timeout_s=timeout_s)
        if not r.get("ok"):
            return r
        m = re.search(r"MS=([0-9.]+)", r["stdout"])
        return {"ok": True, "run_ms": float(m.group(1)) if m else r["wall_ms"], "wall_ms": round(r["wall_ms"], 2)}


def run_pacts_t1(qasm_txt, name, shots, timeout_s=120.0):
    if not PACTS_DIR or not os.path.exists(PACTS_DIR):
        return {"skipped": "PACTS not configured"}
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "output"), exist_ok=True)
        with open(os.path.join(d, name + ".qasm"), "w") as f:
            f.write(pacts_compat(qasm_txt))
        code_tree = (
            f"import sys, time; sys.path.insert(0, {PACTS_DIR!r}); import tree; "
            f"t0=time.perf_counter(); tree.get_pbc_tree({(d + '/')!r}, {name!r}, 'MSI_p', 'PBC_info'); "
            "print(f'TREE_MS={(time.perf_counter()-t0)*1000.0:.3f}')"
        )
        rt = run_cmd([PY_QISKIT, "-B", "-c", code_tree], timeout_s=timeout_s)
        if not rt.get("ok"):
            return rt
        mt = re.search(r"TREE_MS=([0-9.]+)", rt["stdout"])
        tree_ms = float(mt.group(1)) if mt else rt["wall_ms"]
        t_eff = None
        info = os.path.join(d, "output", "PBC_info.txt")
        if os.path.exists(info):
            txt = open(info).read()
            paulis = [ln.strip() for ln in txt.splitlines()
                      if ln.strip() and ln.strip()[0] in "+-" and set(ln.strip()[1:]) <= set("IXYZ")]
            t_eff = (len(paulis[0]) - 1) if paulis else 0
        if t_eff is not None and t_eff >= 24:
            return {"ok": True, "tree_ms": round(tree_ms, 2), "t_eff": t_eff, "sim_skipped_predicted": True}
        code_sim = (
            f"import sys, time; sys.path.insert(0, {PACTS_DIR!r}); import tree; "
            f"t0=time.perf_counter(); tree.naive_pbc_simulator({(d + '/')!r}, {name!r}, 'MSI_p', 'Hist_p', shots={shots}); "
            "print(f'SIM_MS={(time.perf_counter()-t0)*1000.0:.3f}')"
        )
        rs = run_cmd([PY_QISKIT, "-B", "-c", code_sim], timeout_s=timeout_s)
        if not rs.get("ok"):
            return {"tree_ms": round(tree_ms, 2), "t_eff": t_eff, **rs}
        ms = re.search(r"SIM_MS=([0-9.]+)", rs["stdout"])
        sim_ms = float(ms.group(1)) if ms else rs["wall_ms"]
        return {
            "ok": True,
            "t_eff": t_eff,
            "tree_ms": round(tree_ms, 2),
            "sim_ms": round(sim_ms, 2),
            "total_ms": round(tree_ms + sim_ms, 2),
            "wall_ms": round(rt["wall_ms"] + rs["wall_ms"], 2),
        }


def run_cpp_legacy(exe, qasm_txt, name, extra_args, compat_p23=False, timeout_s=120.0):
    if not exe or not os.path.exists(exe):
        return {"skipped": "optional baseline not configured"}
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, name + ".qasm"), "w") as f:
            f.write(pbc23_compat(qasm_txt) if compat_p23 else qasm_txt)
        r = run_cmd([exe, "--task1", d, name] + extra_args, timeout_s=timeout_s)
        if not r.get("ok"):
            return r
        m_t = re.search(r"^Time:\s*([0-9.eE+-]+)\s*s", r["stdout"], re.M)
        m_lv = re.search(r"largest live register\s+(\d+)", r["stdout"])
        return {
            "ok": True,
            "run_ms": round(float(m_t.group(1)) * 1000.0, 3) if m_t else round(r["wall_ms"], 2),
            "wall_ms": round(r["wall_ms"], 2),
            "live_max": int(m_lv.group(1)) if m_lv else None,
        }


def run_minmem_json(qasm_txt, name, task_flag, extra_args, timeout_s=180.0):
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, name + ".qasm"), "w") as f:
            f.write(qasm_txt)
        jpath = os.path.join(d, "out.json")
        r = run_cmd([BIN_MINMEM, task_flag, d, name] + extra_args + ["--json", jpath], timeout_s=timeout_s)
        if not r.get("ok"):
            return r
        with open(jpath) as f:
            data = json.load(f)
        data["process_wall_ms"] = round(r["wall_ms"], 2)
        return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "build", "software-paper-bench.json"))
    ap.add_argument("--quick", action="store_true",
                    help="Run a fast self-contained subset with zero external repository dependencies (suitable for CI).")
    args = ap.parse_args()
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    args.out = out_abs

    out = {"meta": machine_meta(), "quick": args.quick, "exp_a_lineage": [], "exp_b_hybrid": [], "exp_c_large_and_dummy": [], "exp_d_latency_and_lifetime": []}
    print(f"[meta] CPU={out['meta']['cpu']} | commit={out['meta']['git_commit']} | power={out['meta']['power_source']}", flush=True)

    # ------------------------------------------------------------------
    # Experiment A: Controlled Task 1 Lineage & Ablation (1,000 shots)
    # ------------------------------------------------------------------
    print("\n=== Experiment A: Task 1 Lineage & Ablation ===", flush=True)
    grover_pacts = os.path.join(PACTS_DIR, "toy_examples/8._Grover/Grover-input-mall.qasm") if PACTS_DIR else ""
    grover_path = grover_pacts if (grover_pacts and os.path.exists(grover_pacts)) else os.path.join(REPO, "circuits/bench/grover/grover_3_7t.qasm")
    grover_label = "Grover (3q, 7T)" if (grover_pacts and os.path.exists(grover_pacts)) else "Grover (3q, 7T, bundled)"
    lineage_circuits = [
        ("Toy2 (2q, 2T)", open(os.path.join(REPO, "circuits/ToyExample2/Toy2-input.qasm")).read(), False),
        ("Chain4 (4q, 7T)", open(os.path.join(REPO, "examples/paper/chain_layers.qasm")).read(), False),
        ("Toffoli0 (3q, 7T)", open(os.path.join(REPO, "circuits/ToyExample3/Toffoli0.qasm")).read(), False),
        (grover_label, open(grover_path).read(), False),
        ("RQC 5x5 (25q, 10T)", gen_rqc_5x5(10, seed=5), False),
        ("RQC 5x5 (25q, 16T)", gen_rqc_5x5(16, seed=5), False),
        ("Heis-1D (12q, 33T)", gen_heis1d(12, 1), True),
        ("Ising-1D (24q, 94T)", gen_tfim1d(24, 2), True),
    ]
    if args.quick:
        lineage_circuits = lineage_circuits[:4]
    shots_a = 100 if args.quick else 1000
    for label, qasm, eager_oom in lineage_circuits:
        print(f"  [A] {label}...", flush=True)
        row = {
            "circuit": label,
            "input_sha256": qasm_sha256(qasm),
            "shots": shots_a,
            "seed": 7,
            "threads": 1,
            "peak_convention": "sv_max_live (observed max across shots)",
            "elapsed_time_def": "process_wall_ms (subprocess) / shots_wall_s (in-process shots)",
        }
        if eager_oom:
            row["comphyb_py"] = {"oom_2t": True, "status": "predicted_oom_2t"}
            if BIN_PBC23:
                row["pbc_cpp_23"] = {"oom_2t": True, "status": "predicted_oom_2t"}
        elif args.quick:
            row["comphyb_py"] = {"status": "skipped_quick"}
            if BIN_PBC23:
                row["pbc_cpp_23"] = {"status": "skipped_quick"}
        else:
            row["comphyb_py"] = run_comphyb_t1(qasm, "c", shots_a, timeout_s=60.0)
            if BIN_PBC23:
                row["pbc_cpp_23"] = run_cpp_legacy(BIN_PBC23, qasm, "c",
                                                   ["--shots", str(shots_a), "--seed", "7", "--greedy-order", "1"],
                                                   compat_p23=True, timeout_s=60.0)
        if args.quick:
            row["pacts"] = {"status": "skipped_quick"}
            if BIN_PBCOPT:
                row["pbc_cpp_opt"] = {"status": "skipped_quick"}
        else:
            row["pacts"] = run_pacts_t1(qasm, "c", shots_a, timeout_s=60.0)
            if BIN_PBCOPT:
                row["pbc_cpp_opt"] = run_cpp_legacy(BIN_PBCOPT, qasm, "c",
                                                    ["--mbqc", "--sv-mode", "compressed", "--shots", str(shots_a), "--threads", "1", "--seed", "7"],
                                                    compat_p23=True, timeout_s=60.0)
        for tag, flags in [
            ("minmem_fg", ["--mbqc", "--free-groups", "--shots", str(shots_a), "--threads", "1", "--seed", "7"]),
            ("minmem_ts", ["--mbqc", "--two-sided", "--shots", str(shots_a), "--threads", "1", "--seed", "7"]),
            ("minmem_re", ["--mbqc", "--reorder", "--shots", str(shots_a), "--threads", "1", "--seed", "7"]),
        ]:
            r0 = run_minmem_json(qasm, "c", "--task1", flags, timeout_s=60.0)
            if "process_wall_ms" not in r0:
                r0.setdefault("status", "error")
                row[tag] = r0
                continue
            runs = [r0]
            if not args.quick and r0["process_wall_ms"] < 5000.0:
                runs.extend(run_minmem_json(qasm, "c", "--task1", flags, timeout_s=60.0) for _ in range(2))
            med_wall = round(statistics.median([x["process_wall_ms"] for x in runs if "process_wall_ms" in x]), 2)
            med_shots_ms = round(statistics.median([x["shots_wall_s"] * 1000.0 for x in runs if "shots_wall_s" in x]), 2)
            row[tag] = {
                "status": "ok",
                "flags": flags,
                "wall_ms": med_wall,
                "shots_ms": med_shots_ms,
                "compile_ms": r0["offline_compile_ms"],
                "live_max": r0["sv_max_live"],
                "t_out": r0["t_count"],
                "num_measured": r0["num_measured"],
            }
        out["exp_a_lineage"].append(row)
        print(f"      -> py={row['comphyb_py'].get('run_ms', row['comphyb_py'])} | pacts={row['pacts'].get('total_ms', row['pacts'])} | fg={row['minmem_fg'].get('wall_ms', row['minmem_fg'])} | ts={row['minmem_ts'].get('wall_ms', row['minmem_ts'])} | re={row['minmem_re'].get('wall_ms', row['minmem_re'])}", flush=True)
        with open(args.out + ".tmp", "w") as f:
            json.dump(out, f, indent=2)
        os.replace(args.out + ".tmp", args.out)

    # ------------------------------------------------------------------
    # Experiment B: Task 2 Hybrid Estimation Comparison
    # ------------------------------------------------------------------
    print("\n=== Experiment B: Task 2 Hybrid Estimation ===", flush=True)
    # B1: Python CompHybPBC vs PBC-MinMem on Toy2-hybrid and Toffoli0-hybrid
    for label, path, vq in [
        ("Toy2-hybrid (2q, 2T)", os.path.join(REPO, "circuits/ToyExample2/Toy2-input-hybrid.qasm"), 1),
        ("Toffoli0-hybrid (3q, 7T)", os.path.join(REPO, "circuits/ToyExample3/Toffoli0-hybrid.qasm"), 2),
    ]:
        qasm = open(path).read()
        print(f"  [B1] {label} (vq={vq})...", flush=True)
        r_py = run_comphyb_t2(qasm, "h", vq, 0.05, 0.99, timeout_s=120.0)
        r_vq = run_minmem_json(qasm, "h", "--task2", ["--vq", str(vq), "--precision", "0.05", "--confidence", "0.99", "--threads", "1", "--seed", "7"])
        out["exp_b_hybrid"].append({"kind": "vq_compare", "circuit": label, "vq": vq, "comphyb_py": r_py, "minmem_vq": r_vq})

    # B2: Cap-aware Task 2 ablation on e2e_ising6x3, e2e_ising8, e2e_heis8, e2e_tfim2d_3x3, mixed/mixed_synth
    cap_cases = [
        ("Ising 6 spins (e2e_ising6x3)", os.path.join(REPO, "tests/cap/e2e_ising6x3.qasm"), [3, 2, 1]),
        ("Ising 8 spins (e2e_ising8)", os.path.join(REPO, "tests/cap/e2e_ising8.qasm"), [2, 1]),
        ("Heisenberg 8 spins (e2e_heis8)", os.path.join(REPO, "tests/cap/e2e_heis8.qasm"), [5, 4]),
        ("Ising 3x3 (e2e_tfim2d_3x3)", os.path.join(REPO, "tests/cap/e2e_tfim2d_3x3.qasm"), [2, 1]),
        ("Mixed CS+CCZ native", os.path.join(REPO, "examples/paper/mixed.qasm"), [3, 2]),
        ("Mixed CS+CCZ T-synth", os.path.join(REPO, "examples/paper/mixed_synth.qasm"), [3, 2]),
    ]
    if args.quick:
        cap_cases = cap_cases[:1]
        for label, path, caps in cap_cases:
            qasm = open(path).read()
            row = {
                "kind": "cap_ablation",
                "circuit": label,
                "input_sha256": qasm_sha256(qasm),
                "cap": 2,
                "seed": 7,
                "threads": 1,
                "adaptive_opt": run_minmem_json(qasm, "c", "--task2",
                                                ["--cap", "2", "--adaptive", "--opt-sampling",
                                                 "--precision", "0.05", "--confidence", "0.99",
                                                 "--threads", "1", "--seed", "7"],
                                                timeout_s=60.0),
            }
            out["exp_b_hybrid"].append(row)
    else:
        for label, path, caps in cap_cases:
            qasm = open(path).read()
            for c in caps:
                print(f"  [B2] {label} cap={c}...", flush=True)
                row = {"kind": "cap_ablation", "circuit": label, "input_sha256": qasm_sha256(qasm), "cap": c, "seed": 7, "threads": 1}
                for tag, extra in [
                    ("static_hoeff", []),
                    ("static_opt", ["--opt-sampling"]),
                    ("adaptive_opt", ["--adaptive", "--opt-sampling"]),
                ]:
                    if label.startswith("Ising 6") and c == 1 and tag != "adaptive_opt":
                        continue
                    res = run_minmem_json(qasm, "c", "--task2",
                                          ["--cap", str(c), "--precision", "0.05", "--confidence", "0.99",
                                           "--threads", "1", "--seed", "7"] + extra,
                                          timeout_s=180.0)
                    row[tag] = res
                out["exp_b_hybrid"].append(row)

    # ------------------------------------------------------------------
    # Experiment C: Large-Scale Sampling + --dummy Structural Probes
    # ------------------------------------------------------------------
    print("\n=== Experiment C: Large-Scale Sampling & --dummy Probes ===", flush=True)
    large_cases = [
        ("Ising chain 100q, 2 steps", open(os.path.join(REPO, "examples/large/tfim1d_100_2.qasm")).read(), True),
        ("Ising chain 100q, 3 steps", open(os.path.join(REPO, "examples/large/tfim1d_100_3.qasm")).read(), True),
        ("Ising 8x8 grid, 2 steps", open(os.path.join(REPO, "examples/large/tfim2d_8x8_2.qasm")).read(), True),
        ("Heisenberg chain 80q, 1 step", open(os.path.join(REPO, "examples/large/heis1d_80_1.qasm")).read(), True),
        ("QAOA ring 100q, 1 layer", open(os.path.join(REPO, "examples/large/qaoa_ring_100_1.qasm")).read(), True),
        ("Random Clifford+T chain 64q", gen_random_chain_64(2026), True),
        ("Native CS+CCZ chain 64q", gen_cs_ccz_chain_64(), True),
        ("Ising 8x8 grid, 4 steps (wide probe)", gen_tfim2d(8, 4), False),
        ("Ising 10x10 grid, 4 steps (wide probe)", gen_tfim2d(10, 4), False),
    ]
    if args.quick:
        large_cases = large_cases[:1]
    for label, qasm, run_exact in large_cases:
        print(f"  [C] {label}...", flush=True)
        row = {"circuit": label, "input_sha256": qasm_sha256(qasm), "threads": 1}
        row["dummy_100"] = run_minmem_json(qasm, "c", "--task1",
                                           ["--mbqc", "--reorder", "--dummy", "--shots", "100", "--threads", "1", "--seed", "7"])
        if run_exact and not args.quick:
            runs = [run_minmem_json(qasm, "c", "--task1",
                                    ["--mbqc", "--reorder", "--shots", "1000", "--threads", "1", "--seed", str(sd)],
                                    timeout_s=120.0)
                    for sd in (7, 17, 37)]
            ok_runs = [x for x in runs if "process_wall_ms" in x]
            row["exact_1000"] = {
                "median_wall_ms": round(statistics.median([x["process_wall_ms"] for x in ok_runs]), 2),
                "median_shots_ms": round(statistics.median([x["shots_wall_s"] * 1000.0 for x in ok_runs]), 2),
                "compile_ms": ok_runs[0]["offline_compile_ms"],
                "t_count": ok_runs[0]["t_count"],
                "sv_max_live": ok_runs[0]["sv_max_live"],
                "num_measured": ok_runs[0]["num_measured"],
                "group_pass": ok_runs[0].get("group_pass"),
            } if ok_runs else runs[0]
        out["exp_c_large_and_dummy"].append(row)
        with open(args.out + ".tmp", "w") as f:
            json.dump(out, f, indent=2)
        os.replace(args.out + ".tmp", args.out)

    # ------------------------------------------------------------------
    # Experiment D: Inter-Step Classical Latency & Qubit Lifetimes
    # ------------------------------------------------------------------
    print("\n=== Experiment D: Controller Latency & Qubit Lifetime (newest vs oldest) ===", flush=True)
    lat_cases = [
        ("Chain 4q (sweep)", open(os.path.join(REPO, "examples/paper/chain_sweep.qasm")).read(), ["--mbqc", "--two-sided"], 200),
        ("Ising 24q, 2 steps", gen_tfim1d(24, 2), ["--mbqc", "--reorder"], 100),
        ("Heisenberg 80q, 1 step", open(os.path.join(REPO, "examples/large/heis1d_80_1.qasm")).read(), ["--mbqc", "--reorder"], 50),
        ("QAOA ring 100q, 1 layer", open(os.path.join(REPO, "examples/large/qaoa_ring_100_1.qasm")).read(), ["--mbqc", "--reorder"], 50),
        ("Ising 100q, 2 steps", open(os.path.join(REPO, "examples/large/tfim1d_100_2.qasm")).read(), ["--mbqc", "--reorder"], 50),
        ("Ising 100q, 3 steps", open(os.path.join(REPO, "examples/large/tfim1d_100_3.qasm")).read(), ["--mbqc", "--reorder"], 50),
        ("Ising 8x8 grid, 2 steps", open(os.path.join(REPO, "examples/large/tfim2d_8x8_2.qasm")).read(), ["--mbqc", "--reorder"], 50),
        ("Random Clifford+T 64q", gen_random_chain_64(2026), ["--mbqc", "--reorder"], 50),
        ("Native CS+CCZ chain 64q", gen_cs_ccz_chain_64(), ["--mbqc", "--reorder"], 50),
        ("Ising 8x8 grid, 4 steps (NullBackend)", gen_tfim2d(8, 4), ["--mbqc", "--reorder"], 20),
    ]
    if args.quick:
        lat_cases = lat_cases[:2]
    for label, qasm, flags, nshots in lat_cases:
        print(f"  [D] {label} ({nshots} shots, newest vs oldest)...", flush=True)
        row = {"circuit": label, "input_sha256": qasm_sha256(qasm), "shots": nshots, "seed": 7, "threads": 1, "synthetic": True}
        for pol in ("newest", "oldest"):
            res = run_minmem_json(qasm, "c", "--task1",
                                  flags + ["--shots", str(nshots), "--threads", "1", "--seed", "7",
                                           "--null-backend", "--profile-latency", "--pivot-policy", pol])
            row[pol] = res.get("latency_profile", res)
        out["exp_d_latency_and_lifetime"].append(row)

    # Also Task 2 e2e_ising6x3 cap=2 latency & lifetime under ReferenceBackend
    print("  [D-T2] Task 2 e2e_ising6x3 cap=2 (newest vs oldest)...", flush=True)
    q_t2 = open(os.path.join(REPO, "tests/cap/e2e_ising6x3.qasm")).read()
    t2_row = {"circuit": "Task 2: Ising 6 spins (cap=2, adaptive)", "task": "task2_cap"}
    for pol in ("newest", "oldest"):
        res = run_minmem_json(q_t2, "c", "--task2",
                              ["--cap", "2", "--adaptive", "--opt-sampling",
                               "--precision", "0.05", "--confidence", "0.99",
                               "--threads", "1", "--seed", "7",
                               "--reference-backend", "--profile-latency", "--pivot-policy", pol])
        t2_row[pol] = res.get("latency_profile", res)
    out["exp_d_latency_and_lifetime"].append(t2_row)

    # Sanity assertions so CI (--quick) and full runs catch failures loudly.
    for row in out["exp_a_lineage"]:
        if row["minmem_re"].get("status") != "ok":
            raise SystemExit(f"Exp A failed on {row['circuit']} [minmem_re]: {row['minmem_re']}")
        for tag in ("minmem_fg", "minmem_ts"):
            st = row[tag].get("status")
            if st != "ok" and not (not args.quick and row[tag].get("timeout")):
                raise SystemExit(f"Exp A failed on {row['circuit']} [{tag}]: {row[tag]}")
    for row in out["exp_b_hybrid"]:
        if row["kind"] == "vq_compare":
            if "probability" not in row["minmem_vq"]:
                raise SystemExit(f"Exp B1 failed on {row['circuit']}: {row['minmem_vq']}")
        elif row["kind"] == "cap_ablation":
            c = row["cap"]
            for tag in ("static_hoeff", "static_opt", "adaptive_opt"):
                if tag in row:
                    r = row[tag]
                    if "probability" not in r or int(r.get("live_max", c + 1)) > c:
                        raise SystemExit(f"Exp B2 cap check failed on {row['circuit']} cap={c} [{tag}]: {r}")
    for row in out["exp_c_large_and_dummy"]:
        if "live_probe" not in row["dummy_100"]:
            raise SystemExit(f"Exp C dummy probe failed on {row['circuit']}: {row['dummy_100']}")
    for row in out["exp_d_latency_and_lifetime"]:
        for pol in ("newest", "oldest"):
            if "peak_live" not in row[pol]:
                raise SystemExit(f"Exp D latency failed on {row['circuit']} [{pol}]: {row[pol]}")

    def _sanitize_temp_paths(obj):
        if isinstance(obj, dict):
            return {k: (os.path.basename(v) if k == "circuit" and isinstance(v, str) and (v.startswith("/var/folders/") or v.startswith("/tmp/")) else _sanitize_temp_paths(v)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_temp_paths(x) for x in obj]
        return obj

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(_sanitize_temp_paths(out), f, indent=2)
    print(f"\nSaved complete benchmark results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
