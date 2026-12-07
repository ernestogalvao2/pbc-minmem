#!/usr/bin/env python3
"""Item 3 verification on PBC_cpp_magic_2b @ 816d8a5:
  (A) 20-shot vs 1-shot stability of peak live register on rqcA_22 (30x 5x5 t=22)
      and rqcB_49 (10x 7x7 t=49) across no-flag, --free-groups, --two-sided, --reorder.
  (B) Live single-commit (816d8a5) verification of all 17 rows of Table 7 (tab:partial-cap).
"""
import json, os, re, subprocess, time, tempfile, shutil
from concurrent.futures import ThreadPoolExecutor

PBC = "/Users/ernesto/Documents/Antigravity/Projects/PBC/core/PBC_cpp_magic_2b/build/pbc"
B3_DIR = "/Users/ernesto/Documents/Antigravity/Projects/PBC/benchmarks/overnight_2026-12-06/_work/b3_sets"
BENCH_ROOT = "/Users/ernesto/Documents/Antigravity/Projects/PBC/core/PBC_cpp_magic_2b/circuits/bench"
OUT_JSON = "/Users/ernesto/Documents/Antigravity/Projects/PBC/benchmarks/overnight_2026-12-06/item3_stability_and_partial.json"

def run_probe_20(cdir, mode_flags):
    lives = []
    merged_cnt = None
    for seed in range(1, 21):
        cmd = [PBC, "--task1", cdir, "c", "--mbqc", "--dummy", "--sv-mode", "compressed",
               "--shots", "1", "--seed", str(seed)] + mode_flags
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        m = re.search(r"Live magic register \(compressed statevector, probe shot\):\s*(\d+)", proc.stdout)
        assert m, f"Could not parse live_probe in {cdir}:\n{proc.stdout}"
        lives.append(int(m.group(1)))
        if merged_cnt is None:
            mm = re.search(r"(\d+)\s+T gate\(s\) merged", proc.stdout)
            merged_cnt = int(mm.group(1)) if mm else 0
    return {
        "seed1": lives[0],
        "min": min(lives),
        "max": max(lives),
        "mean": sum(lives) / len(lives),
        "spread": max(lives) - min(lives),
        "merged": merged_cnt,
        "lives": lives,
    }

def part_a():
    print("=== PART A: 20-shot stability check (816d8a5) ===", flush=True)
    results = {}
    modes = [
        ("no_flag", []),
        ("free_groups", ["--free-groups"]),
        ("two_sided", ["--two-sided"]),
        ("reorder", ["--reorder"]),
    ]
    for suite_name, subdir in [("rqc_5x5_t22", "rqcA_22"), ("rqc_7x7_t49", "rqcB_49")]:
        sroot = os.path.join(B3_DIR, subdir)
        cnames = sorted(d for d in os.listdir(sroot) if os.path.isdir(os.path.join(sroot, d)))
        results[suite_name] = {"n_circuits": len(cnames), "modes": {}}
        for mname, mflags in modes:
            def worker(cn):
                # Use a private temp copy per circuit so output/ doesn't collide
                td = tempfile.mkdtemp(prefix=f"p3a_{cn}_")
                try:
                    shutil.copy(os.path.join(sroot, cn, "c.qasm"), os.path.join(td, "c.qasm"))
                    return cn, run_probe_20(td, mflags)
                finally:
                    shutil.rmtree(td, ignore_errors=True)
            with ThreadPoolExecutor(max_workers=6) as ex:
                items = list(ex.map(worker, cnames))
            per_c = dict(items)
            n_vary = sum(1 for v in per_c.values() if v["spread"] > 0)
            max_spread = max(v["spread"] for v in per_c.values())
            mean_seed1 = sum(v["seed1"] for v in per_c.values()) / len(per_c)
            mean_20 = sum(v["mean"] for v in per_c.values()) / len(per_c)
            mean_max20 = sum(v["max"] for v in per_c.values()) / len(per_c)
            max_seed1 = max(v["seed1"] for v in per_c.values())
            max_20 = max(v["max"] for v in per_c.values())
            summary = {
                "n_varying": n_vary,
                "max_spread": max_spread,
                "mean_seed1": round(mean_seed1, 4),
                "mean_20shot": round(mean_20, 4),
                "mean_delta": round(mean_20 - mean_seed1, 4),
                "mean_max20": round(mean_max20, 4),
                "max_seed1": max_seed1,
                "max_20shot": max_20,
            }
            results[suite_name]["modes"][mname] = summary
            print(f"  {suite_name:12s} {mname:12s}: vary={n_vary:2d}/{len(cnames)} "
                  f"max_spread={max_spread}  mean(1sh)={mean_seed1:.3f} vs mean(20sh)={mean_20:.3f} "
                  f"(diff={mean_20-mean_seed1:+.4f})  max(1sh)={max_seed1} max(20sh)={max_20}", flush=True)
    return results

def make_parity_qasm(src_path, dst_path):
    txt = open(src_path).read().splitlines()
    out, mqs = [], []
    for l in txt:
        s = l.strip()
        if s.startswith("creg "):
            out.append("creg c[1];")
        elif s.startswith("measure "):
            mqs.append(int(re.search(r"\[(\d+)\]", s).group(1)))
        else:
            out.append(l)
    tgt = mqs[-1]
    for q in mqs[:-1]:
        out.append(f"cx q[{q}],q[{tgt}];")
    out.append(f"measure q[{tgt}] -> c[0];")
    open(dst_path, "w").write("\n".join(out) + "\n")

def run_cap_one(qasm_path, cap, extra_flags, timeout_s=12.0):
    td = tempfile.mkdtemp(prefix="p3b_")
    try:
        make_parity_qasm(qasm_path, os.path.join(td, "circ.qasm"))
        cmd = [PBC, "--task2", td, "circ", "--cap", str(cap), "--adaptive",
               "--precision", "0.05", "--confidence", "0.99",
               "--threads", "4", "--seed", "7"] + extra_flags
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            dt = time.perf_counter() - t0
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "time_s": round(timeout_s, 3)}
        if proc.returncode != 0:
            err = (proc.stderr + "\n" + proc.stdout).strip()
            if "more than the" in err or "overflow" in err.lower() or "infeas" in err.lower():
                m_l1 = re.search(r"l1\^2\s*=\s*([0-9.eE+-]+)", err)
                return {"status": "infeas", "ew2": float(m_l1.group(1)) if m_l1 else None, "msg": err[:160]}
            return {"status": "error", "rc": proc.returncode, "msg": err[:200]}
        out = proc.stdout
        m_n = re.search(r"Samples:\s*(\d+)", out)
        m_l1 = re.search(r"L1 norm:\s*([0-9.eE+-]+)", out)
        m_ew2 = re.search(r"E\[W\^2\]\s*[=:]\s*([0-9.eE+-]+)", out)
        m_live = re.search(r"largest live register \(all shots\)\s*(\d+)", out)
        m_red = re.search(r"(\d+)\s+partially reduced", out)
        m_p = re.search(r"Estimated probability:\s*([0-9.eE+-]+)", out)
        m_t = re.search(r"Time:\s*([0-9.eE+-]+)\s*s", out)
        l1 = float(m_l1.group(1)) if m_l1 else None
        ew2 = float(m_ew2.group(1)) if m_ew2 else (l1 * l1 if l1 is not None else None)
        return {
            "status": "ok",
            "ew2": round(ew2, 4) if ew2 is not None else None,
            "samples": int(m_n.group(1)) if m_n else None,
            "live": int(m_live.group(1)) if m_live else None,
            "part_red": int(m_red.group(1)) if m_red else 0,
            "p_est": float(m_p.group(1)) if m_p else None,
            "time_s": round(float(m_t.group(1)) if m_t else dt, 4),
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)

def part_b():
    print("\n=== PART B: Live Table 7 (tab:partial-cap) rerun on 816d8a5 ===", flush=True)
    rows = [
        ("cuccaro", "cuccaro_2", 0, True),
        ("cuccaro", "cuccaro_2", 3, True),
        ("cuccaro", "cuccaro_3", 0, True),
        ("cuccaro", "cuccaro_3", 4, True),
        ("cuccaro", "cuccaro_3", 5, True),
        ("grover", "grover_3", 0, False),
        ("grover", "grover_3", 2, False),
        ("grover", "grover_3", 3, False),
        ("mcx_clean", "mcx_clean_3", 0, True),
        ("mcx_clean", "mcx_clean_3", 3, True),
        ("mcx_clean", "mcx_clean_4", 0, True),
        ("mcx_clean", "mcx_clean_4", 3, True),
        ("mcx_dirty", "mcx_dirty_3", 0, True),
        ("mcx_dirty", "mcx_dirty_3", 3, True),
        ("mcx_dirty", "mcx_dirty_4", 0, True),
        ("mcx_dirty", "mcx_dirty_4", 3, True),
        ("cascade", "cascade_4", 0, False),
    ]
    out_rows = []
    for fam, base, cap, has_rel in rows:
        ccz_p = os.path.join(BENCH_ROOT, fam, f"{base}_ccz.qasm")
        t7_p = os.path.join(BENCH_ROOT, fam, f"{base}_7t.qasm")
        rel_p = os.path.join(BENCH_ROOT, fam, f"{base}_rel.qasm")
        r_part = run_cap_one(ccz_p, cap, [])
        r_hyb = run_cap_one(ccz_p, cap, ["--no-partial-reduce"])
        r_rel = run_cap_one(rel_p, cap, []) if has_rel else {"status": "na"}
        r_7t = run_cap_one(t7_p, cap, [])
        rec = {"circuit": base, "cap": cap, "ccz_partial": r_part, "ccz_hyb": r_hyb, "rel_4t": r_rel, "t7": r_7t}
        out_rows.append(rec)
        def fmt(r):
            if r["status"] == "ok":
                return f"{r['ew2']:.2f} (N={r['samples']},L={r['live']},{r['time_s']:.3f}s)"
            return r["status"] + (f"({r['ew2']:.2e})" if r.get("ew2") else "")
        print(f"  {base:12s} C={cap}: part={fmt(r_part):28s} | hyb={fmt(r_hyb):26s} | rel={fmt(r_rel):22s} | 7T={fmt(r_7t)}", flush=True)
    return out_rows

if __name__ == "__main__":
    t_start = time.perf_counter()
    res = {
        "commit": "816d8a5",
        "part_a_20shot_stability": part_a(),
        "part_b_table7_816d8a5": part_b(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved to {OUT_JSON} in {res['elapsed_s']}s")
