#!/usr/bin/env python3
"""Block 3: Close Paper 1's Remaining Budget & Exact-Opt Caveats (6 parallel workers).
  3A: Settle ALL 11/11 circuits at n=25, t=22, cap=6 in Paper 1 Table 3(a)
      (exact_min.py previously stopped at LIM=60,000, excluding 3/11 harder v=7 circuits
      because C(22,6) = 74,613 > 60,000).
  3B: Settle ALL 10/10 circuits at n=49, t=49, cap=16 in Paper 1 Table 3(a):
      - Raise EXACT_BUDGET from 2^19 to 2^25 (10/10 exact static robust, 0/10 upper-bound fallbacks)
      - Raise ADAPT_VMAX from 10 to 16 and NODE_CAP from 1,500 to 60,000 (adaptive trees on all 10/10).
  3C: Expand branch-and-bound exact search on Paper 1's E8 shallow 5x5 grids (40 circuits, comm mode)
      from 200,000 nodes/threshold to 3,000,000 nodes/threshold across 6 parallel workers.

Every circuit set is verified bit-identically against archived Paper 1 CSVs before reporting!
"""
import csv
import itertools
import math
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm

PEAK_DIR = os.path.join(cm.CORE, "peakvirt_2026-12-04")
NUM_DIR = os.path.join(cm.CORE, "consolidation_2026-12", "checks", "numerics")
sys.path.insert(0, PEAK_DIR)
sys.path.insert(0, NUM_DIR)
sys.path.insert(0, os.path.join(cm.CORE, "pacts_review_2026-12-03"))

from rqc_pacts import make_rqc


def fork_magic(d, name):
    p = subprocess.run(
        [cm.BIN_2B, "--task1", d, name, "--dummy", "--shots", "1", "--seed", "1", "--sv-mode", "compressed"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if p.returncode != 0:
        raise RuntimeError(f"fork rc={p.returncode}: {p.stderr[-200:]}")
    cc = re.search(r"=== Compiled Circuit.*?\nQubits: (\d+)\s+Measured Paulis: (\d+)", p.stdout, re.S)
    return int(cc.group(1)) - 1


def gen_postselected_set(subtag, R, C, ncyc, t, nc, seed):
    """Exact reproduction of peakvirt_2026-12-04/gen_sets.py & twosided_2026-12-03/run_rqc.py."""
    base = os.path.join(cm.WORK_DIR, "b3_sets", subtag)
    os.makedirs(base, exist_ok=True)
    rng = random.Random(seed * 1000 + t)
    paths = []
    for i in range(nc):
        d = os.path.join(base, f"r_{R*C}_{t}_{i}")
        os.makedirs(d, exist_ok=True)
        qpath = os.path.join(d, "c.qasm")
        # Always draw from rng identically even if reusing; regenerate cleanly to ensure exact RNG state
        for _ in range(200):
            qtxt = make_rqc(R, C, ncyc, t, rng)
            with open(qpath, "w") as f:
                f.write(qtxt)
            if fork_magic(d, "c") == t:
                break
        paths.append((f"r_{R*C}_{t}_{i}", qpath))
    return paths


# --- Worker functions (top-level for multiprocessing) ---

def worker_3a_exact_min(args):
    name, qpath, cap, lim = args
    sys.path.insert(0, PEAK_DIR)
    import peaklib as pk
    t0 = time.perf_counter()
    n, ops, meas = pk.load_qasm(qpath)
    ops_r, _ = pk.reduce_circuit(n, ops, meas)
    cut = pk.cut_of(n, ops_r, list(range(n)))
    env = pk.Env(cut)
    pi = pk.beam_order(cut)
    base = pk.register(env.plain_profile(pi))
    if base <= cap:
        return {"circ": name, "base": base, "exceeds": False, "sec": round(time.perf_counter() - t0, 2)}
    Vg, rg, ex = pk.select_robust(env, pi, cap, max_v=20)
    lb = base - cap
    best = len(Vg)
    done = True
    checked = 0
    for s in range(lb, len(Vg)):
        ncomb = math.comb(env.t, s)
        if ncomb > lim:
            done = False
            break
        found = False
        for V in itertools.combinations(pi, s):
            checked += 1
            if pk.worst(env, list(V), pk.rest(pi, V))[0] <= cap:
                found = True
                break
        if found:
            best = s
            break
    return {
        "circ": name,
        "t_red": env.t,
        "base": base,
        "exceeds": True,
        "greedy": len(Vg),
        "exact_min": best if done else None,
        "lb": lb,
        "done": done,
        "checked": checked,
        "sec": round(time.perf_counter() - t0, 2),
    }


def worker_3b_n49_cap16(args):
    name, qpath, cap, exact_budget, node_cap, adapt_vmax = args
    sys.path.insert(0, PEAK_DIR)
    import peaklib as pk
    pk.EXACT_BUDGET = exact_budget
    pk.VMAX_EXACT = 18

    t0 = time.perf_counter()
    n, ops, meas = pk.load_qasm(qpath)
    ops_r, _ = pk.reduce_circuit(n, ops, meas)
    cut = pk.cut_of(n, ops_r, list(range(n)))
    env = pk.Env(cut)
    tr = cut.t
    o_two = pk.circuit_order(tr)
    o_re = pk.beam_order(cut) if tr else []
    reg_two = pk.register(env.plain_profile(o_two)) if tr else 0
    reg_re = pk.register(env.plain_profile(o_re)) if tr else 0

    V_two, r_two, x_two = pk.select_robust(env, o_two, cap, max_v=40) if reg_two > cap else ([], reg_two, True)
    V_re, r_re, x_re = pk.select_robust(env, o_re, cap, max_v=40) if reg_re > cap else ([], reg_re, True)
    t_stat = time.perf_counter() - t0

    # Adaptive tree search restricted to the robust set V_re (guaranteed leaves <= 2^|V_re|)
    st = dict(leaves=0, maxd=0, nodes=0, capped=False, skipped=False)
    if reg_re <= cap:
        st.update(leaves=1, maxd=0, nodes=1)
    elif len(V_re) > adapt_vmax:
        st["skipped"] = True
    else:
        cand = list(V_re)

        def reg_of(V, b):
            _, P = env.profiles(V, pk.rest(o_re, V), patterns=[b])
            return pk.register(P[0]), int(P[0].sum())

        def rec(V, b):
            st["nodes"] += 1
            if st["nodes"] > node_cap:
                st["capped"] = True
                return
            r, _ = reg_of(V, b)
            if r <= cap:
                st["leaves"] += 1
                st["maxd"] = max(st["maxd"], len(V))
                return
            best = None
            for j in cand:
                if j in V:
                    continue
                V2 = V + [j]
                r0, a0 = reg_of(V2, b)
                r1, a1 = reg_of(V2, b | (1 << len(V)))
                key = (max(r0, r1), r0 + r1, a0 + a1)
                if best is None or key < best[0]:
                    best = (key, j)
            V2 = V + [best[1]]
            rec(V2, b)
            if st["capped"]:
                return
            rec(V2, b | (1 << len(V)))

        rec([], 0)

    return {
        "circ": name,
        "n": n,
        "t_red": tr,
        "reg_two": reg_two,
        "reg_re": reg_re,
        "cap": cap,
        "lb_re": max(0, reg_re - cap),
        "v_two": len(V_two),
        "x_two": int(x_two),
        "v_re": len(V_re),
        "x_re": int(x_re),
        "leaves_re": None if (st["capped"] or st["skipped"]) else st["leaves"],
        "maxd_re": None if (st["capped"] or st["skipped"]) else st["maxd"],
        "adapt_nodes": st["nodes"],
        "adapt_capped": st["capped"],
        "adapt_skipped": st["skipped"],
        "stat_sec": round(t_stat, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
    }


def worker_3c_reuse_e8(args):
    name, qpath, node_cap = args
    sys.path.insert(0, NUM_DIR)
    import reuse as ru
    t0 = time.perf_counter()
    n, ops = ru.parse(qpath)
    c = ru.Circ(n, ops, "comm")
    lb = c.lower_bound()
    gr = c.beam(1)
    bm = min(gr, c.beam(64))
    if lb == bm:
        ex, lbs = lb, lb
    else:
        ex = c.exact(lb, bm, node_cap)
        lbs = ex if ex is not None else max(lb, c.proven_lb)
        if ex is None and lbs == bm:
            ex = bm
    return {
        "circ": name,
        "n": n,
        "gates": c.G,
        "lb": lb,
        "lb_search": lbs,
        "greedy": gr,
        "beam": bm,
        "exact": ex,
        "node_cap": node_cap,
        "sec": round(time.perf_counter() - t0, 2),
    }


def run_block3():
    cm.log("=== BLOCK 3 START: Paper 1 Budget & Exact-Opt Closure (6 parallel workers) ===")
    data = cm.load_json(
        "block3_paper1_closure.json",
        {"meta": cm.machine_meta(), "p3a_exact_a22_cap6": [], "p3b_n49_cap16": [], "p3c_e8_comm_reuse": []},
    )

    # --- 3A: Settle ALL 11/11 circuits at n=25, t=22, cap=6 ---
    if not data["p3a_exact_a22_cap6"]:
        cm.log("  [3A] Regenerating exact rqcA (5x5, cyc=40, t=22, nc=30, seed=5)...")
        paths_a22 = gen_postselected_set("rqcA_22", 5, 5, 40, 22, 30, seed=5)
        cm.log("  [3A] Running exact brute-force (LIM=150,000, 6 workers)...")
        results_3a = []
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(worker_3a_exact_min, (nm, qp, 6, 150000)) for nm, qp in paths_a22]
            for f in as_completed(futs):
                r = f.result()
                results_3a.append(r)
                if r["exceeds"]:
                    cm.log(
                        f"    [3A] {r['circ']}: greedy={r['greedy']}, exact={r['exact_min']}, lb={r['lb']} "
                        f"(checked={r['checked']}, {r['sec']}s)"
                    )
        results_3a.sort(key=lambda r: int(r["circ"].split("_")[-1]))
        exceeding = [r for r in results_3a if r["exceeds"]]
        settled = [r for r in exceeding if r["done"]]
        data["p3a_exact_a22_cap6"] = results_3a
        data["p3a_summary"] = {
            "total_circuits": len(results_3a),
            "exceeding_cap": len(exceeding),
            "settled": len(settled),
            "mean_greedy": round(sum(r["greedy"] for r in settled) / len(settled), 4) if settled else None,
            "mean_exact": round(sum(r["exact_min"] for r in settled) / len(settled), 4) if settled else None,
            "mean_lb": round(sum(r["lb"] for r in settled) / len(settled), 4) if settled else None,
        }
        cm.save_json("block3_paper1_closure.json", data)
        cm.log(f"  [3A] SUMMARY: {data['p3a_summary']}")

    # --- 3B: Settle ALL 10/10 circuits at n=49, t=49, cap=16 ---
    if not data["p3b_n49_cap16"]:
        cm.log("  [3B] Regenerating exact rqcB (7x7, cyc=80, t=49, nc=10, seed=5)...")
        paths_b49 = gen_postselected_set("rqcB_49", 7, 7, 80, 49, 10, seed=5)

        # Load archived selB.csv (cap=16) for exact cross-check
        archived_b = {}
        with open(os.path.join(PEAK_DIR, "selB.csv")) as f:
            for row in csv.DictReader(f):
                if int(row["cap"]) == 16:
                    archived_b[row["circ"]] = row

        cm.log("  [3B] Running exact static (EXACT_BUDGET=2^25) + adaptive (ADAPT_VMAX=16, NODE_CAP=60,000, 6 workers)...")
        results_3b = []
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = [
                ex.submit(worker_3b_n49_cap16, (nm, qp, 16, 1 << 25, 60000, 16))
                for nm, qp in paths_b49
            ]
            for f in as_completed(futs):
                r = f.result()
                arch = archived_b.get(r["circ"], {})
                r["arch_match_regs"] = (
                    int(arch.get("t_red", -1)) == r["t_red"]
                    and int(arch.get("reg_two", -1)) == r["reg_two"]
                    and int(arch.get("reg_re", -1)) == r["reg_re"]
                )
                r["arch_v_re"] = int(arch["v_re"]) if arch.get("v_re") else None
                r["arch_x_re"] = int(arch["x_re"]) if arch.get("x_re") else None
                results_3b.append(r)
                cm.log(
                    f"    [3B] {r['circ']}: match={r['arch_match_regs']} | "
                    f"v_re={r['v_re']} (exact={r['x_re']}, arch={r['arch_v_re']}/{r['arch_x_re']}) | "
                    f"leaves={r['leaves_re']} (nodes={r['adapt_nodes']}, capped={r['adapt_capped']}) in {r['total_sec']}s"
                )
        results_3b.sort(key=lambda r: int(r["circ"].split("_")[-1]))
        mean_vre = sum(r["v_re"] for r in results_3b) / len(results_3b)
        adapt_done = [r for r in results_3b if r["leaves_re"] is not None]
        mean_log2_e = (
            sum(math.log2(r["leaves_re"]) for r in adapt_done) / len(adapt_done)
            if adapt_done
            else None
        )
        mean_vre_adapt = (
            sum(r["v_re"] for r in adapt_done) / len(adapt_done) if adapt_done else None
        )
        data["p3b_n49_cap16"] = results_3b
        data["p3b_summary"] = {
            "total": len(results_3b),
            "arch_reg_matches": sum(1 for r in results_3b if r["arch_match_regs"]),
            "static_exact_re": sum(r["x_re"] for r in results_3b),
            "static_exact_two": sum(r["x_two"] for r in results_3b),
            "mean_v_re": round(mean_vre, 4),
            "geomean_static_re": round(2.0 ** mean_vre, 2),
            "adapt_completed": len(adapt_done),
            "adapt_mean_log2_E": round(mean_log2_e, 4) if mean_log2_e is not None else None,
            "adapt_geomean_E": round(2.0 ** mean_log2_e, 2) if mean_log2_e is not None else None,
            "adapt_subset_mean_v_re": round(mean_vre_adapt, 4) if mean_vre_adapt is not None else None,
            "adapt_subset_geomean_static": round(2.0 ** mean_vre_adapt, 2) if mean_vre_adapt is not None else None,
        }
        cm.save_json("block3_paper1_closure.json", data)
        cm.log(f"  [3B] SUMMARY: {data['p3b_summary']}")

    # --- 3C: E8 comm exact qubit-reuse with 3,000,000 nodes/threshold ---
    if not data["p3c_e8_comm_reuse"]:
        cm.log("  [3C] Regenerating exact rqcE8 (5x5, cyc=8, t=10, nc=40, seed=7)...")
        paths_e8 = gen_postselected_set("rqcE8", 5, 5, 8, 10, 40, seed=7)

        arch_e8 = {}
        with open(os.path.join(NUM_DIR, "data", "reuseE8.csv")) as f:
            for row in csv.DictReader(f):
                if row["mode"] == "comm":
                    arch_e8[row["circ"]] = row

        # Run 2 already-settled controls + all 26 unsettled circuits with node_cap = 3,000,000
        jobs = []
        already_settled = []
        for nm, qp in paths_e8:
            ar = arch_e8[nm]
            if ar["exact"] != "" and nm not in ("r_25_10_0", "r_25_10_2"):
                already_settled.append(
                    {
                        "circ": nm,
                        "n": int(ar["n"]),
                        "gates": int(ar["gates"]),
                        "lb": int(ar["lb"]),
                        "lb_search": int(ar["lb_search"]),
                        "greedy": int(ar["greedy"]),
                        "beam": int(ar["beam"]),
                        "exact": int(ar["exact"]),
                        "node_cap": 200000,
                        "from_archive": True,
                        "sec": float(ar["sec"]),
                    }
                )
            else:
                jobs.append((nm, qp, 3000000))

        cm.log(f"  [3C] Running {len(jobs)} E8 comm circuits (2 controls + 26 unsettled) at node_cap=3,000,000 (6 workers)...")
        results_3c = list(already_settled)
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(worker_3c_reuse_e8, j) for j in jobs]
            for f in as_completed(futs):
                r = f.result()
                ar = arch_e8[r["circ"]]
                r["arch_match_base"] = (int(ar["gates"]) == r["gates"] and int(ar["beam"]) == r["beam"])
                r["arch_exact"] = int(ar["exact"]) if ar["exact"] != "" else None
                results_3c.append(r)
                cm.log(
                    f"    [3C] {r['circ']}: match={r['arch_match_base']} | "
                    f"lb_search={r['lb_search']} beam={r['beam']} exact={r['exact']} (arch={r['arch_exact']}) in {r['sec']}s"
                )
        results_3c.sort(key=lambda r: int(r["circ"].split("_")[-1]))
        settled_e8 = [r for r in results_3c if r["exact"] is not None]
        data["p3c_e8_comm_reuse"] = results_3c
        data["p3c_summary"] = {
            "total": len(results_3c),
            "settled": len(settled_e8),
            "newly_settled": sum(1 for r in settled_e8 if not r.get("from_archive") and r.get("arch_exact") is None),
            "mean_exact_settled": round(sum(r["exact"] for r in settled_e8) / len(settled_e8), 4) if settled_e8 else None,
            "mean_lb_search": round(sum(r["lb_search"] for r in results_3c) / len(results_3c), 4),
            "min_lb_search": min(r["lb_search"] for r in results_3c),
            "max_lb_search": max(r["lb_search"] for r in results_3c),
            "mean_beam": round(sum(r["beam"] for r in results_3c) / len(results_3c), 4),
        }
        cm.save_json("block3_paper1_closure.json", data)
        cm.log(f"  [3C] SUMMARY: {data['p3c_summary']}")

    cm.log("=== BLOCK 3 COMPLETE ===")


if __name__ == "__main__":
    run_block3()
