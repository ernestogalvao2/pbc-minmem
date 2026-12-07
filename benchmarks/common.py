#!/usr/bin/env python3
"""Shared utilities for the 2026-12-06 overnight Phase-2 PBC benchmark suite.

Never modifies any repository under core/ or benchmarks/CompHybPBC/.
All scratch circuits live in benchmarks/overnight_2026-12-06/_work/.
"""
import json
import os
import platform
import re
import subprocess
import sys
import time
import types

ROOT = "/Users/ernesto/Documents/Antigravity/Projects/PBC"
CORE = os.path.join(ROOT, "core")
PACTS_DIR = os.path.join(CORE, "PACTS")
COMPHYB_DIR = os.path.join(ROOT, "benchmarks", "CompHybPBC")
BIN_PBC23 = os.path.join(CORE, "pbc", "build", "pbc")
BIN_PBCOPT = os.path.join(CORE, "PBC_cpp_opt", "build", "pbc")
BIN_2B = os.path.join(CORE, "PBC_cpp_magic_2b", "build", "pbc")
BIN_2C = os.path.join(CORE, "PBC_cpp_magic_2c", "build", "pbc")
BENCH_CIRCS = os.path.join(CORE, "PBC_cpp_magic_2b", "circuits", "bench")
CAP_CIRCS = os.path.join(CORE, "PBC_cpp_magic_2b", "tests", "cap")
TOY_CIRCS = os.path.join(CORE, "PBC_python", "PBComp")
OUT_DIR = os.path.join(ROOT, "benchmarks", "overnight_2026-12-06")
WORK_DIR = os.path.join(OUT_DIR, "_work")
LOG_PATH = os.path.join(OUT_DIR, "progress.log")

sys.path.insert(0, PACTS_DIR)
sys.path.insert(0, os.path.join(CORE, "brainstorm_2026-12-04"))
sys.path.insert(0, os.path.join(CORE, "pacts_review_2026-12-03"))
sys.modules.setdefault("pacts_analyze", types.SimpleNamespace(analyze=None))


def log(msg):
    os.makedirs(OUT_DIR, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def save_json(filename, obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_json(filename, default=None):
    path = os.path.join(OUT_DIR, filename)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def git_rev(repo_dir):
    try:
        return subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "n/a"


def machine_meta():
    cpu = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    ram_gb = round(
        int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        / (1024 ** 3),
        1,
    )
    return {
        "cpu": cpu,
        "ncpu": ncpu,
        "ram_gb": ram_gb,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "rev_2b": git_rev(os.path.join(CORE, "PBC_cpp_magic_2b")),
        "rev_2c": git_rev(os.path.join(CORE, "PBC_cpp_magic_2c")),
        "rev_comphyb": git_rev(COMPHYB_DIR),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def pacts_compat_qasm(txt):
    """Exact unitary rewrite for PACTS's parser: tdg q[a]; -> t q[a]; sdg q[a];."""
    out = []
    for ln in txt.splitlines():
        s = ln.strip()
        m = re.match(r"^tdg\s+([^;]+);$", s)
        if m:
            arg = m.group(1).strip()
            out.append(f"t {arg};")
            out.append(f"sdg {arg};")
        else:
            out.append(ln)
    return "\n".join(out) + "\n"


def pbc23_compat_qasm(txt):
    """Exact unitary rewrite for CompHybPBC Python / PBC_cpp 2023 (h, s, t, tdg, cx)."""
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


def write_circ(subdir, name, qasm_text):
    d = os.path.join(WORK_DIR, subdir)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".qasm"), "w") as f:
        f.write(qasm_text)
    with open(os.path.join(d, name + "_pacts.qasm"), "w") as f:
        f.write(pacts_compat_qasm(qasm_text))
    with open(os.path.join(d, name + "_p23.qasm"), "w") as f:
        f.write(pbc23_compat_qasm(qasm_text))
    return d, name


def copy_circ(subdir, name, src_path):
    with open(src_path) as f:
        txt = f.read()
    return write_circ(subdir, name, txt)


def make_single_z_readout(qasm_text, q_idx):
    """Replace all measurements with a single computational-basis Z readout on q[q_idx]."""
    body = []
    for ln in qasm_text.splitlines():
        s = ln.strip()
        if s.startswith("creg "):
            body.append("creg c[1];")
        elif s.startswith("measure "):
            continue
        else:
            body.append(ln)
    body.append(f"measure q[{q_idx}] -> c[0];")
    return "\n".join(body) + "\n"


def make_parity_readout(qasm_text):
    """Convert multi-qubit measure lines into a single Z-parity readout on the last measured qubit."""
    meas_q = []
    body = []
    for ln in qasm_text.splitlines():
        s = ln.strip()
        m = re.match(r"^measure\s+q\[(\d+)\]\s*->\s*\w+\[\d+\];$", s)
        if m:
            meas_q.append(int(m.group(1)))
        elif s.startswith("creg "):
            body.append("creg c[1];")
        else:
            body.append(ln)
    if not meas_q:
        return qasm_text
    targ = meas_q[-1]
    for q in meas_q[:-1]:
        body.append(f"cx q[{q}],q[{targ}];")
    body.append(f"measure q[{targ}] -> c[0];")
    return "\n".join(body) + "\n"


def replace_t_with_rz(qasm_text, theta):
    """Replace every t / tdg gate with rz(theta) / rz(-theta)."""
    out = []
    for ln in qasm_text.splitlines():
        s = ln.strip()
        m1 = re.match(r"^t\s+([^;]+);$", s)
        m2 = re.match(r"^tdg\s+([^;]+);$", s)
        if m1:
            out.append(f"rz({theta}) {m1.group(1).strip()};")
        elif m2:
            out.append(f"rz(-{theta}) {m2.group(1).strip()};")
        else:
            out.append(ln)
    return "\n".join(out) + "\n"


def count_qasm_stats(qasm_text):
    n = 0
    m = re.search(r"qreg\s+\w+\[(\d+)\]", qasm_text)
    if m:
        n = int(m.group(1))
    t_cnt = 0
    ccz_cnt = 0
    rz_cnt = 0
    for ln in qasm_text.splitlines():
        s = ln.strip()
        if re.match(r"^(t|tdg)\s+", s):
            t_cnt += 1
        elif re.match(r"^(ccz|ccx)\s+", s):
            ccz_cnt += 1
        elif re.match(r"^(rz|p|u1)\(", s):
            rz_cnt += 1
    return {"n": n, "t_raw": t_cnt, "ccz_raw": ccz_cnt, "rz_raw": rz_cnt}


def run_cpp(exe, args, timeout_s=120.0):
    t0 = time.perf_counter()
    try:
        p = subprocess.run([exe] + args, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return timeout_s * 1000.0, "TIMEOUT"
    dt = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        err = (p.stderr.strip() or p.stdout.strip())[-300:]
        if p.returncode < 0:
            return dt, f"SIGNAL({-p.returncode}): {err}"
        return dt, f"ERROR({p.returncode}): {err}"
    return dt, p.stdout


def parse_cpp_task1(out):
    if out == "TIMEOUT":
        return {"timeout": True}
    if out.startswith(("ERROR", "SIGNAL")):
        return {"error": out}
    res = {}
    m_live = re.search(r"largest live register\s+(\d+)\s+qubits", out)
    if not m_live:
        m_live = re.search(r"Live magic register.*?:\s*(\d+)\s+qubits", out)
    if m_live:
        res["live_max"] = int(m_live.group(1))
    m_mp = re.search(r"Measured Paulis:\s*([0-9.]+)", out)
    m_cx = re.search(r"Compiled Circuit.*?CNOTs:\s*([0-9.]+)", out, re.S)
    if m_mp and m_cx:
        mp = float(m_mp.group(1))
        cx = float(m_cx.group(1))
        res["r"] = mp
        res["compiled_cx"] = cx
        res["avg_w"] = (1.0 + cx / (2.0 * mp)) if mp > 0 else 0.0
    m_t = re.search(r"^Time:\s*([0-9.eE+-]+)\s*s", out, re.M)
    if m_t:
        res["run_ms"] = float(m_t.group(1)) * 1000.0
    m_mq = re.search(r"magic qubits\s+(\d+)\s*->\s*(\d+)", out)
    if m_mq:
        res["t_in"] = int(m_mq.group(1))
        res["t_out"] = int(m_mq.group(2))
    else:
        m_orig = re.search(r"T-gates:\s*(\d+)", out)
        if m_orig:
            res["t_out"] = int(m_orig.group(1))
    return res


def parse_cpp_aot(out):
    if out == "TIMEOUT":
        return {"timeout": True}
    if out.startswith(("ERROR", "SIGNAL")):
        return {"error": out}
    res = {}
    m = re.search(
        r"Physical Q3:\s*n_phys=(\d+),\s*n_qm=(\d+),\s*n_cx=(\d+),\s*n_sdg=(\d+),\s*cx_depth=(\d+),\s*asap_depth=(\d+),\s*serial_depth=(\d+)",
        out,
    )
    if m:
        res["n_phys"] = int(m.group(1))
        res["n_qm"] = int(m.group(2))
        res["n_cx"] = int(m.group(3))
        res["n_sdg"] = int(m.group(4))
        res["cx_depth"] = int(m.group(5))
        res["asap_depth"] = int(m.group(6))
        res["serial_depth"] = int(m.group(7))
    md = re.search(
        r"Adapt & Dist:\s*d_A=(\d+),\s*depth_dag=(\d+),\s*dist_2qpu\(raw=(\d+),\s*causal=(\d+),\s*lb=(\d+),\s*n00=(\d+)\)",
        out,
    )
    if md:
        res["d_A"] = int(md.group(1))
        res["depth_dag"] = int(md.group(2))
        res["dist_raw"] = int(md.group(3))
        res["dist_causal"] = int(md.group(4))
        res["dist_lb"] = int(md.group(5))
        res["dist_n00"] = int(md.group(6))
    mb = re.search(r"Blind server:\s*n_phys=(\d+)", out)
    if mb:
        res["blind_n_phys"] = int(mb.group(1))
    mc = re.search(r"Compile:\s*([0-9.]+)\s*ms", out)
    if mc:
        res["compile_ms"] = float(mc.group(1))
    mt = re.search(r"n=(\d+),\s*m=(\d+).*?t=(\d+)\s*->\s*(\d+)", out)
    if mt:
        res["n_data"] = int(mt.group(1))
        res["m_out"] = int(mt.group(2))
        res["t_in"] = int(mt.group(3))
        res["t_eff"] = int(mt.group(4))
    return res


def parse_cpp_cap(out):
    if out == "TIMEOUT":
        return {"timeout": True}
    if out.startswith(("ERROR", "SIGNAL")):
        return {"error": out}
    res = {}
    m_base = re.search(r"Model register.*?:\s*(\d+)", out)
    if not m_base:
        m_base = re.search(r"base=(\d+)", out)
    if m_base:
        res["base"] = int(m_base.group(1))
    m_rem = re.search(r"Remaining magic gates:\s*(\d+)", out)
    if not m_rem:
        m_rem = re.search(r"gadgets\s+(\d+)\s*->\s*(\d+)", out)
        if m_rem:
            res["gadgets_in"] = int(m_rem.group(1))
            res["gadgets_rem"] = int(m_rem.group(2))
    else:
        res["gadgets_rem"] = int(m_rem.group(1))
    m_ew2 = re.search(r"RMS weight \(sqrt E\[W\^2\]\):\s*([0-9.eE+-]+)", out)
    if m_ew2:
        rms = float(m_ew2.group(1))
        res["ew2"] = rms * rms
    else:
        m_l1 = re.search(r"L1 norm:\s*([0-9.eE+-]+)", out, re.I)
        if m_l1:
            l1 = float(m_l1.group(1))
            res["ew2"] = l1 * l1
    m_n = re.search(r"Samples(?:\s*\([^)]*\))?:\s*(\d+)", out)
    if m_n:
        res["samples"] = int(m_n.group(1))
    m_est = re.search(r"Estimated probability:\s*([0-9.eE+-]+)", out)
    if m_est:
        res["est"] = float(m_est.group(1))
    m_live = re.search(r"largest live register \(all shots\):?\s*(\d+)", out)
    if m_live:
        res["max_live"] = int(m_live.group(1))
    m_t = re.search(r"^Time:\s*([0-9.eE+-]+)\s*s", out, re.M)
    if m_t:
        res["run_ms"] = float(m_t.group(1)) * 1000.0
    m_leaves = re.search(r"Decision tree:.*?(\d+)\s+leaves", out)
    if m_leaves:
        res["leaves"] = int(m_leaves.group(1))
    return res


def run_comphyb_py(d, name, shots=1000, dummy=False, timeout_s=300.0):
    """Run unmodified Python CompHybPBC (fcrperes/CompHybPBC) with Qiskit-2 & matplotlib shims."""
    pname = name + "_p23"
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
        f"cc.run_pbc({(d + '/')!r}, {pname!r}, 'MSI_py', 'Comp_py', 'Res_py', "
        f"shots={shots}, paths_to_file=0, dummy={dummy!r}, greedy_order=1, plot_hist=False, norm_hist=False)\n"
        "print(f'COMPHYB_MS={(time.perf_counter()-t0)*1000.0:.3f}')\n"
    )
    t0 = time.perf_counter()
    try:
        pr = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"timeout": True, "ms": timeout_s * 1000.0}
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if pr.returncode != 0:
        err = (pr.stderr.strip() or pr.stdout.strip()).splitlines()
        msg = err[-1][:200] if err else f"rc={pr.returncode}"
        return {"error": msg, "ms": wall_ms}
    m = re.search(r"COMPHYB_MS=([0-9.]+)", pr.stdout)
    return {"ms": float(m.group(1)) if m else wall_ms, "wall_ms": wall_ms}


def run_pacts_tree(d, name, timeout_s=180.0):
    out_dir = os.path.join(d, "output")
    os.makedirs(out_dir, exist_ok=True)
    pname = name + "_pacts"
    code = (
        f"import sys, time; sys.path.insert(0, {PACTS_DIR!r}); import tree; "
        f"t0 = time.perf_counter(); "
        f"tree.get_pbc_tree({(d + '/')!r}, {pname!r}, 'MSI_pacts', 'PBC_info'); "
        f"print(f'PACTS_MS={{(time.perf_counter()-t0)*1000.0:.3f}}')"
    )
    t0 = time.perf_counter()
    try:
        pr = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"timeout": True, "ms": timeout_s * 1000.0}
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if pr.returncode != 0:
        err = pr.stderr.strip().splitlines()
        return {"error": err[-1][:200] if err else f"rc={pr.returncode}", "ms": wall_ms}
    m = re.search(r"PACTS_MS=([0-9.]+)", pr.stdout)
    ms = float(m.group(1)) if m else wall_ms
    info_path = os.path.join(out_dir, "PBC_info.txt")
    t_eff, r_qm, avg_w = None, None, None
    if os.path.exists(info_path):
        txt = open(info_path).read()
        paulis = [
            ln.strip()
            for ln in txt.splitlines()
            if ln.strip() and ln.strip()[0] in "+-" and set(ln.strip()[1:]) <= set("IXYZ")
        ]
        if paulis:
            t_eff = len(paulis[0]) - 1
            r_qm = len(paulis)
            avg_w = sum(sum(1 for ch in s[1:] if ch != "I") for s in paulis) / len(paulis)
        else:
            m_ty = re.search(r"Type of each of the measurements:\s*(\[.*?\])", txt)
            if m_ty:
                r_qm = m_ty.group(1).count("'q'")
                t_eff = 0
                avg_w = 0.0
    return {"ms": ms, "wall_ms": wall_ms, "t_eff": t_eff, "r": r_qm, "avg_w": avg_w}


def run_pacts_sim(d, name, shots=1000, timeout_s=300.0):
    pname = name + "_pacts"
    code = (
        f"import sys, time; sys.path.insert(0, {PACTS_DIR!r}); import tree; "
        f"t0 = time.perf_counter(); "
        f"tree.naive_pbc_simulator({(d + '/')!r}, {pname!r}, 'MSI_pacts', 'Hist_pacts', shots={shots}); "
        f"print(f'PACTS_SIM_MS={{(time.perf_counter()-t0)*1000.0:.3f}}')"
    )
    t0 = time.perf_counter()
    try:
        pr = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"timeout": True, "ms": timeout_s * 1000.0}
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if pr.returncode != 0:
        err = pr.stderr.strip().splitlines()
        return {"error": err[-1][:200] if err else f"rc={pr.returncode}", "ms": wall_ms}
    m = re.search(r"PACTS_SIM_MS=([0-9.]+)", pr.stdout)
    return {"ms": float(m.group(1)) if m else wall_ms, "wall_ms": wall_ms}
