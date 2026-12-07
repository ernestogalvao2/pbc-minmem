#!/usr/bin/env python3
"""Single-commit (main @ 816d8a5) probe-shot unification for Paper 1 Tables 3 & 4:
  - 800 post-selected RQCs (rqcA: 5x5 t=4..22 x 100; rqcB: 7x7 t=49 x 100; seed 5)
    across no-flag, --free-gadgets, --free-groups, --two-sided, --reorder
    + exact verification that --free-gadgets matches archived PACTS t_eff on 800/800.
  - 60 large-t grids (rqcL: 5x5 t=50,100 x 30; seed 8) under --reorder.
  - 120 shallow grids (C4, C8, E8 x 40; seed 7) under --reorder.
  - 52 Toffoli benchmarks (7t, rel, ccz) across all 6 modes (--mbqc).
  - 21 structured T circuits (structT) under --two-sided and --reorder (--mbqc).
"""
import collections
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = "/Users/ernesto/Documents/Antigravity/Projects/PBC"
CORE = os.path.join(ROOT, "core")
PBC = os.path.join(CORE, "PBC_cpp_magic_2b", "build", "pbc")
GEN_SETS = os.path.join(CORE, "review_fixes_2026-12-05", "gen_circuit_sets.py")
NUM_DATA = os.path.join(CORE, "consolidation_2026-12", "checks", "numerics", "data")
SCRATCH = "/Users/ernesto/.gemini/antigravity/brain/55fd1abc-8dbb-4175-84de-c85c592a02f1/scratch/probe_816d8a5"
OUT_JSON = os.path.join(ROOT, "benchmarks", "overnight_2026-12-06", "probe_816d8a5_unification.json")


def run_pbc_one(qasm_path, flags, mbqc=False):
    td = tempfile.mkdtemp(prefix="p816_")
    try:
        shutil.copy(qasm_path, os.path.join(td, "c.qasm"))
        cmd = [PBC, "--task1", td + "/", "c", "--dummy", "--shots", "1", "--seed", "1",
               "--sv-mode", "compressed"] + (["--mbqc"] if mbqc else []) + list(flags)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"{qasm_path} {flags}: rc={p.returncode}\n{p.stderr[-300:]}\n{p.stdout[-300:]}")
        o = p.stdout
        m_q = re.search(r"=== Compiled Circuit.*?\nQubits: (\d+)", o, re.S)
        magic = int(m_q.group(1)) - 1
        m_live = re.search(r"Live magic register.*?: (\d+) qubits", o)
        live = int(m_live.group(1)) if m_live else 0
        m_pr = re.search(r"(\d+) magic gate\(s\) moved, predicted register (\d+) -> (\d+)", o)
        cut0 = int(m_pr.group(2)) if m_pr else None
        cut1 = int(m_pr.group(3)) if m_pr else None
        return {"magic": magic, "live": live, "cut0": cut0, "cut1": cut1}
    finally:
        shutil.rmtree(td, ignore_errors=True)


def worker_rqc_full(args):
    name, qpath = args
    modes = [
        ("none", []),
        ("fg", ["--free-gadgets"]),
        ("fgrp", ["--free-groups"]),
        ("two", ["--two-sided"]),
        ("re", ["--reorder"]),
    ]
    res = {"circ": name}
    for key, fl in modes:
        r = run_pbc_one(qpath, fl, mbqc=False)
        res[f"{key}_magic"] = r["magic"]
        res[f"{key}_live"] = r["live"]
        if key == "re":
            res["re_cut0"] = r["cut0"]
            res["re_cut1"] = r["cut1"]
    return res


def worker_reorder_only(args):
    name, qpath, mbqc = args
    r_two = run_pbc_one(qpath, ["--two-sided"], mbqc=mbqc)
    r_re = run_pbc_one(qpath, ["--reorder"], mbqc=mbqc)
    return {
        "circ": name,
        "two_magic": r_two["magic"],
        "two_live": r_two["live"],
        "re_magic": r_re["magic"],
        "re_live": r_re["live"],
        "re_cut0": r_re["cut0"],
        "re_cut1": r_re["cut1"],
    }


def worker_bench_all(args):
    name, qpath = args
    modes = [
        ("none", []),
        ("fg", ["--free-gadgets"]),
        ("merge", ["--merge-commuting"]),
        ("fgrp", ["--free-groups"]),
        ("two", ["--two-sided"]),
        ("re", ["--reorder"]),
    ]
    res = {"circ": name, "form": name.rsplit("_", 1)[1]}
    for key, fl in modes:
        r = run_pbc_one(qpath, fl, mbqc=True)
        res[f"{key}_magic"] = r["magic"]
        res[f"{key}_live"] = r["live"]
    return res


def ensure_sets():
    sets_dir = os.path.join(SCRATCH, "sets")
    os.makedirs(sets_dir, exist_ok=True)
    needed = ["rqcA", "rqcB", "rqcC4", "rqcC8", "rqcE8", "rqcL", "structT", "bench"]
    missing = [s for s in needed if not os.path.isdir(os.path.join(sets_dir, s))]
    if missing:
        print(f"Generating sets {missing} via gen_circuit_sets.py using 816d8a5...", flush=True)
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-I", "-B", GEN_SETS, sets_dir, PBC] + missing, check=True)
        print(f"Generated sets in {time.perf_counter() - t0:.1f}s", flush=True)
    return sets_dir


def list_set(sets_dir, tag):
    d = os.path.join(sets_dir, tag)
    out = []
    for name in sorted(os.listdir(d)):
        qp = os.path.join(d, name, "c.qasm")
        if os.path.isfile(qp):
            out.append((name, qp))
    return out


def main():
    t_all = time.perf_counter()
    sets_dir = ensure_sets()

    # Load archived PACTS t_eff + archived 1a663fb reA/reB for direct comparison
    pacts_teff = {}
    for fn in ("pactsA.csv", "pactsB.csv"):
        with open(os.path.join(NUM_DATA, fn)) as f:
            for row in csv.DictReader(f):
                pacts_teff[row["circ"]] = int(row["t_eff"])

    arch_re = {}
    for fn in ("reA.csv", "reB.csv"):
        with open(os.path.join(NUM_DATA, fn)) as f:
            for row in csv.DictReader(f):
                arch_re[row["circ"]] = {
                    "two_magic": int(row["two_magic"]),
                    "two_live": int(row["two_live"]),
                    "re_magic": int(row["re_magic"]),
                    "re_live": int(row["re_live"]),
                }

    # Load archived reuse baselines (mode == 'comm') per suite to avoid E8/rqcA key overlap
    def load_reuse(fn):
        m = {}
        fp = os.path.join(NUM_DATA, fn)
        if os.path.isfile(fp):
            with open(fp) as f:
                for row in csv.DictReader(f):
                    if row.get("mode") == "comm":
                        m[row["circ"]] = row
        return m
    reuse_rqc = {**load_reuse("reuseA.csv"), **load_reuse("reuseB.csv")}
    reuse_l = load_reuse("reuseL.csv")
    reuse_bench = load_reuse("reuse_bench.csv")

    workers = 6
    print(f"\n=== Running 800 post-selected RQCs on 816d8a5 ({workers} workers) ===", flush=True)
    t0 = time.perf_counter()
    rqc_jobs = list_set(sets_dir, "rqcA") + list_set(sets_dir, "rqcB")
    assert len(rqc_jobs) == 800, f"Expected 800 RQCs, got {len(rqc_jobs)}"
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rqc_rows = list(ex.map(worker_rqc_full, rqc_jobs, chunksize=8))
    print(f"800 RQCs done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Check exact PACTS match & compare against 1a663fb
    pacts_matches = sum(1 for r in rqc_rows if pacts_teff.get(r["circ"]) == r["fg_magic"])
    two_live_diffs = sum(1 for r in rqc_rows if arch_re[r["circ"]]["two_live"] != r["two_live"])
    re_live_diffs = sum(1 for r in rqc_rows if arch_re[r["circ"]]["re_live"] != r["re_live"])
    fgrp_magic_diffs = sum(1 for r in rqc_rows if arch_re[r["circ"]]["re_magic"] != r["fgrp_magic"])
    re_live_diff_list = [
        (r["circ"], arch_re[r["circ"]]["re_live"], r["re_live"])
        for r in rqc_rows if arch_re[r["circ"]]["re_live"] != r["re_live"]
    ]
    print(f"  PACTS t_eff == 816d8a5 --fg: {pacts_matches}/800")
    print(f"  Diffs vs 1a663fb: fgrp_magic={fgrp_magic_diffs}/800, two_live={two_live_diffs}/800, re_live={re_live_diffs}/800 {re_live_diff_list}")

    by_nt = collections.defaultdict(list)
    for r in rqc_rows:
        _, n_s, t_s, _ = r["circ"].split("_")
        by_nt[(int(n_s), int(t_s))].append(r)

    rqc_summary = {}
    print("  n  t  N |  fg_m  fgrp_m (  %  ) | none_l(mx) fgrp_l(mx)  two_l(mx)   re_l(mx) | min(lb-re) fgrp<fg fgrp>fg")
    for (n, t), rs in sorted(by_nt.items()):
        N = len(rs)
        fg_m = sum(x["fg_magic"] for x in rs) / N
        fgrp_m = sum(x["fgrp_magic"] for x in rs) / N
        pct = 100.0 * (fgrp_m - fg_m) / fg_m
        none_l = sum(x["none_live"] for x in rs) / N
        fgrp_l = sum(x["fgrp_live"] for x in rs) / N
        two_l = sum(x["two_live"] for x in rs) / N
        re_l = sum(x["re_live"] for x in rs) / N
        mx_none = max(x["none_live"] for x in rs)
        mx_fgrp = max(x["fgrp_live"] for x in rs)
        mx_two = max(x["two_live"] for x in rs)
        mx_re = max(x["re_live"] for x in rs)
        strict_less = sum(1 for x in rs if x["fgrp_magic"] < x["fg_magic"])
        strict_more = sum(1 for x in rs if x["fgrp_magic"] > x["fg_magic"])
        min_margin = min(int(reuse_rqc[x["circ"]]["lb"]) - x["re_live"] for x in rs)
        rqc_summary[f"n{n}_t{t}"] = {
            "n": n, "t": t, "N": N,
            "fg_magic": round(fg_m, 4), "fgrp_magic": round(fgrp_m, 4), "fgrp_pct": round(pct, 2),
            "none_live_mean": round(none_l, 4), "none_live_max": mx_none,
            "fgrp_live_mean": round(fgrp_l, 4), "fgrp_live_max": mx_fgrp,
            "two_live_mean": round(two_l, 4), "two_live_max": mx_two,
            "re_live_mean": round(re_l, 4), "re_live_max": mx_re,
            "strict_less_than_fg": strict_less, "strict_more_than_fg": strict_more,
            "min_comm_lb_minus_re": min_margin,
        }
        print(f" {n:2d} {t:2d} {N:3d} | {fg_m:5.2f} {fgrp_m:6.2f} ({pct:+5.1f}%) | "
              f"{none_l:5.2f}({mx_none:2d})  {fgrp_l:5.2f}({mx_fgrp:2d})  "
              f"{two_l:5.2f}({mx_two:2d})  {re_l:5.2f}({mx_re:2d}) | "
              f"min={min_margin:2d}  {strict_less:2d}/{N}  {strict_more:2d}")

    # Large-t (rqcL)
    print("\n=== Running 60 large-t grids (rqcL) on 816d8a5 ===", flush=True)
    l_jobs = [(nm, qp, False) for nm, qp in list_set(sets_dir, "rqcL")]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        l_rows = list(ex.map(worker_reorder_only, l_jobs, chunksize=4))
    l_by_t = collections.defaultdict(list)
    for r in l_rows:
        _, n_s, t_s, _ = r["circ"].split("_")
        l_by_t[int(t_s)].append(r)
    l_summary = {}
    for t, rs in sorted(l_by_t.items()):
        N = len(rs)
        mm = sum(x["re_magic"] for x in rs) / N
        rl = sum(x["re_live"] for x in rs) / N
        rmx = max(x["re_live"] for x in rs)
        min_m = min(int(reuse_l[x["circ"]]["lb"]) - x["re_live"] for x in rs)
        l_summary[f"t{t}"] = {"N": N, "re_magic_mean": round(mm, 4), "re_live_mean": round(rl, 4),
                              "re_live_max": rmx, "min_comm_lb_minus_re": min_m}
        print(f"  rqcL t={t:3d} (N={N}): magic={mm:.2f}  re_live={rl:.2f} (max {rmx})  min(lb-re)={min_m}")

    # Shallow grids (C4, C8, E8)
    print("\n=== Running 120 shallow grids (C4, C8, E8) on 816d8a5 ===", flush=True)
    sh_summary = {}
    for tag in ("rqcC4", "rqcC8", "rqcE8"):
        jobs = [(nm, qp, False) for nm, qp in list_set(sets_dir, tag)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(worker_reorder_only, jobs, chunksize=4))
        N = len(rows)
        rl = sum(x["re_live"] for x in rows) / N
        rmx = max(x["re_live"] for x in rows)
        sh_summary[tag] = {"N": N, "re_live_mean": round(rl, 4), "re_live_max": rmx}
        print(f"  {tag:5s} (N={N}): re_live={rl:.2f} (max {rmx})")

    # 52 Toffoli benchmarks
    print("\n=== Running 52 Toffoli benchmarks on 816d8a5 ===", flush=True)
    b_jobs = list_set(sets_dir, "bench")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        b_rows = list(ex.map(worker_bench_all, b_jobs, chunksize=4))
    by_form = collections.defaultdict(list)
    for r in b_rows:
        by_form[r["form"]].append(r)
    bench_summary = {}
    for form in ("7t", "rel", "ccz"):
        rs = by_form[form]
        rec = {"N": len(rs)}
        for k in ("none", "fg", "merge", "fgrp", "two", "re"):
            rec[f"{k}_magic_sum"] = sum(x[f"{k}_magic"] for x in rs)
            rec[f"{k}_live_sum"] = sum(x[f"{k}_live"] for x in rs)
        # Count circuits where commuting reuse < PBC re live
        comm_wins = sum(1 for x in rs if int(reuse_bench[x["circ"]]["beam"]) < x["re_live"])
        rec["comm_reuse_lt_re"] = comm_wins
        bench_summary[form] = rec
        print(f"  {form:3s} (N={len(rs):2d}): magic none={rec['none_magic_sum']} fg={rec['fg_magic_sum']} "
              f"merge={rec['merge_magic_sum']} fgrp={rec['fgrp_magic_sum']} | "
              f"live none={rec['none_live_sum']} fgrp={rec['fgrp_live_sum']} "
              f"two={rec['two_live_sum']} re={rec['re_live_sum']} | comm<re: {comm_wins}")

    # 21 structured T circuits
    print("\n=== Running 21 structured T circuits on 816d8a5 ===", flush=True)
    s_jobs = [(nm, qp, True) for nm, qp in list_set(sets_dir, "structT")]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        s_rows = list(ex.map(worker_reorder_only, s_jobs, chunksize=2))
    struct_summary = {}
    for r in sorted(s_rows, key=lambda x: x["circ"]):
        struct_summary[r["circ"]] = r
        print(f"  {r['circ']:18s}: magic={r['re_magic']:3d}  two_live={r['two_live']:2d}  re_live={r['re_live']:2d}")

    out = {
        "commit": "816d8a5",
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "pacts_exact_matches": pacts_matches,
        "diffs_vs_1a663fb": {
            "fgrp_magic": fgrp_magic_diffs,
            "two_live": two_live_diffs,
            "re_live": re_live_diffs,
        },
        "rqc_800": rqc_summary,
        "rqc_larget": l_summary,
        "rqc_shallow": sh_summary,
        "toffoli_52": bench_summary,
        "struct_21": struct_summary,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL DONE in {out['elapsed_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
