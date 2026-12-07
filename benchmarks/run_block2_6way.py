#!/usr/bin/env python3
"""Block 2: Full 6-Way Repo Lineage with Generous Timeouts (1 thread).
Codebases compared:
  1. CompHybPBC (Python, 2023/2024): benchmarks/CompHybPBC/c_and_c.py
  2. PBC_cpp (C++, 2023 faithful port): core/pbc/build/pbc
  3. PBC_cpp_opt (C++, 2025 PRA PG24 + compressed SV + MBQC): core/PBC_cpp_opt/build/pbc
  4. PACTS (Python, 2026 PILNB26): core/PACTS/tree.py + Qiskit Aer
  5. PBC_cpp_magic_2b (main @ 816d8a5): --free-gadgets & --reorder --mbqc
  6. PBC_cpp_magic_2c (plan-2c @ 34e5198): --aot & --reorder --mbqc

  2A: End-to-end real statevector sampling (1,024 / 1,000 shots, 300 s timeout per engine!)
  2B: 1-shot compilation / active-magic benchmark adding PBC_cpp_opt across 15 circuits.
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
import structured as sg
from rqc_pacts import make_rqc


def gen_rqc_one(side, cyc, t_cnt, seed=5):
    """Matches unified_4way_bench.py gen_rqc_list(side, cyc, t_cnt, 1, seed=5)[0]."""
    rng = random.Random(seed)
    idx = 0
    while True:
        qasm = make_rqc(side, side, cyc, t_cnt, rng)
        idx += 1
        d, cname = cm.write_circ(f"b2_rqc_{side}x{side}_{t_cnt}", f"c{idx}", qasm)
        _, ao = cm.run_cpp(cm.BIN_2C, ["--aot", d, cname, "--aot-forward", "--aot-out", os.path.join(d, "tmp.q3")])
        ar = cm.parse_cpp_aot(ao)
        if ar.get("t_eff", 0) > 0:
            return d, cname, qasm


def run_block2():
    cm.log("=== BLOCK 2 START: 6-Way Repo Lineage (300 s generous timeouts, 1 thread) ===")
    data = cm.load_json("block2_6way_lineage.json", {"meta": cm.machine_meta(), "sampling_6way": [], "compile_6way": []})
    done_samp = {r["circuit"] for r in data["sampling_6way"]}
    done_comp = {r["circuit"] for r in data["compile_6way"]}

    fam_map = {n: fn for n, fn in sg.FAMILIES}
    rqc5_10 = gen_rqc_one(5, 40, 10, seed=5)
    rqc5_16 = gen_rqc_one(5, 40, 16, seed=5)
    rqc5_22 = gen_rqc_one(5, 40, 22, seed=5)

    # --- 2A: End-to-end 6-way sampling (300 s timeout!) ---
    # Note: for circuits with t >= 21, naive 2^t engines (CompHybPBC Python, PBC_cpp 2023, PACTS Aer when t_eff>=21)
    # require >= 2^22 complex128 amplitudes (64 MB to petabytes). We still test up to t_raw<=21 / t_eff<=21 live
    # and skip only provably astronomical 2^t allocations (t_raw >= 28 for eager 2^t engines) to protect 32 GB RAM.
    sampling_suite = [
        ("Toy1 (1q, 1T)", 1024, *cm.copy_circ("b2_s", "toy1", os.path.join(cm.TOY_CIRCS, "ToyExample1/Toy1-input.qasm")), False),
        ("Toy2 (2q, 2T)", 1024, *cm.copy_circ("b2_s", "toy2", os.path.join(cm.TOY_CIRCS, "ToyExample2/Toy2-input.qasm")), False),
        ("Toffoli0 (3q, 7T)", 1024, *cm.copy_circ("b2_s", "toffoli0", os.path.join(cm.TOY_CIRCS, "ToyExample3/Toffoli0.qasm")), False),
        ("Grover-mall (PACTS)", 1000, *cm.copy_circ("b2_s", "grover_mall", os.path.join(cm.PACTS_DIR, "toy_examples/8._Grover/Grover-input-mall.qasm")), False),
        ("rqc_5x5_t10", 1000, rqc5_10[0], rqc5_10[1], False),
        ("rqc_5x5_t16", 1000, rqc5_16[0], rqc5_16[1], False),
        ("mcx_clean_3_7t", 1000, *cm.copy_circ("b2_s", "mcx_clean_3_7t", os.path.join(cm.BENCH_CIRCS, "mcx_clean/mcx_clean_3_7t.qasm")), False),
        ("cuccaro_2_7t", 1000, *cm.copy_circ("b2_s", "cuccaro_2_7t", os.path.join(cm.BENCH_CIRCS, "cuccaro/cuccaro_2_7t.qasm")), True),
        ("heis1d_12_1", 1000, *cm.write_circ("b2_s", "heis1d_12_1", sg.to_qasm(*fam_map["heis1d_12_1"]())), True),
        ("qaoa_3reg_20_1", 1000, *cm.write_circ("b2_s", "qaoa_3reg_20_1", sg.to_qasm(*fam_map["qaoa_3reg_20_1"]())), True),
        ("heis1d_24_1", 1000, *cm.write_circ("b2_s", "heis1d_24_1", sg.to_qasm(*fam_map["heis1d_24_1"]())), True),
        ("tfim1d_24_2", 1000, *cm.write_circ("b2_s", "tfim1d_24_2", sg.to_qasm(*fam_map["tfim1d_24_2"]())), True),
    ]

    for label, shots, d, cname, eager_oom in sampling_suite:
        if label in done_samp:
            continue
        qasm_txt = open(os.path.join(d, cname + ".qasm")).read()
        st = cm.count_qasm_stats(qasm_txt)
        cm.log(f"  [2A] Running {label} (n={st['n']}, t_raw={st['t_raw']}, shots={shots})...")

        # 1. CompHybPBC Python (2023)
        if eager_oom:
            r_py = {"oom_2t": True, "t_raw": st["t_raw"]}
        else:
            r_py = cm.run_comphyb_py(d, cname, shots=shots, dummy=False, timeout_s=300.0)

        # 2. PBC_cpp (2023 faithful port)
        if eager_oom:
            r_p23 = {"oom_2t": True, "t_raw": st["t_raw"]}
        else:
            w, o = cm.run_cpp(cm.BIN_PBC23, ["--task1", d, cname + "_p23", "--shots", str(shots), "--seed", "42", "--greedy-order", "1"], timeout_s=300.0)
            r_p23 = cm.parse_cpp_task1(o)
            r_p23["wall_ms"] = round(w, 2)

        # 3. PBC_cpp_opt (2025 PRA PG24, compressed SV + MBQC)
        # Note: compressed SV holds min(t, n+1) qubits -> safe up to n<=25 (2^26*16B = 1 GB; n=24 -> 512 MB)
        w, o = cm.run_cpp(cm.BIN_PBCOPT, ["--task1", d, cname, "--mbqc", "--sv-mode", "compressed", "--shots", str(shots), "--threads", "1", "--seed", "42"], timeout_s=300.0)
        r_opt = cm.parse_cpp_task1(o)
        r_opt["wall_ms"] = round(w, 2)

        # 4. PACTS (2026 PILNB26) — tree + Aer sim (skip Aer sim only if t_eff >= 26 -> >1 GB per shot * 1000)
        p_tree = cm.run_pacts_tree(d, cname, timeout_s=180.0)
        t_eff_p = p_tree.get("t_eff")
        if t_eff_p is not None and t_eff_p >= 26:
            r_pacts = {"oom_2teff": True, "t_eff": t_eff_p, "tree_ms": p_tree.get("ms")}
        elif p_tree.get("timeout") or p_tree.get("error"):
            r_pacts = p_tree
        else:
            r_pacts = cm.run_pacts_sim(d, cname, shots=shots, timeout_s=300.0)
            r_pacts["t_eff"] = t_eff_p
            r_pacts["tree_ms"] = p_tree.get("ms")

        # 5a. 2b --free-gadgets (compressed SV, 300 s timeout)
        w, o = cm.run_cpp(cm.BIN_2B, ["--task1", d, cname, "--free-gadgets", "--mbqc", "--sv-mode", "compressed", "--shots", str(shots), "--threads", "1", "--seed", "42"], timeout_s=300.0)
        r_2b_fg = cm.parse_cpp_task1(o)
        r_2b_fg["wall_ms"] = round(w, 2)

        # 5b. 2b --reorder --mbqc
        w, o = cm.run_cpp(cm.BIN_2B, ["--task1", d, cname, "--reorder", "--mbqc", "--sv-mode", "compressed", "--shots", str(shots), "--threads", "1", "--seed", "42"], timeout_s=300.0)
        r_2b_re = cm.parse_cpp_task1(o)
        r_2b_re["wall_ms"] = round(w, 2)

        # 6. 2c --reorder --mbqc + --aot compile
        w, o = cm.run_cpp(cm.BIN_2C, ["--task1", d, cname, "--reorder", "--mbqc", "--sv-mode", "compressed", "--shots", str(shots), "--threads", "1", "--seed", "42"], timeout_s=300.0)
        r_2c_re = cm.parse_cpp_task1(o)
        r_2c_re["wall_ms"] = round(w, 2)
        waot, oaot = cm.run_cpp(cm.BIN_2C, ["--aot", d, cname, "--aot-out", os.path.join(d, cname + ".q3")], timeout_s=120.0)
        r_2c_aot = cm.parse_cpp_aot(oaot)
        r_2c_aot["wall_ms"] = round(waot, 2)

        rec = {
            "circuit": label,
            "shots": shots,
            **st,
            "comphyb_py": r_py,
            "pbc_cpp_23": r_p23,
            "pbc_cpp_opt": r_opt,
            "pacts": r_pacts,
            "b2_fg": r_2b_fg,
            "b2_reord": r_2b_re,
            "c2_reord": r_2c_re,
            "c2_aot": r_2c_aot,
        }
        data["sampling_6way"].append(rec)
        cm.save_json("block2_6way_lineage.json", data)

        def fmt(r, k="wall_ms"):
            if r.get("oom_2t"):
                return f"OOM(2^{r['t_raw']})"
            if r.get("oom_2teff"):
                return f"OOM(2^{r['t_eff']})"
            if r.get("timeout"):
                return "T.O.(>300s)"
            if r.get("error"):
                return "ERR"
            val = r.get(k, r.get("ms", -1))
            lv = f",q={r['live_max']}" if "live_max" in r else ""
            return f"{val:.1f}ms{lv}"

        cm.log(
            f"  [2A] {label:<18} | Py={fmt(r_py,'ms')} | P23={fmt(r_p23)} | Opt25={fmt(r_opt)} | "
            f"PACTS={fmt(r_pacts,'ms')} | 2b-fg={fmt(r_2b_fg)} | 2b-re={fmt(r_2b_re)} | 2c-re={fmt(r_2c_re)}"
        )

    # --- 2B: 6-way compilation speed (1-shot --dummy) adding PBC_cpp_opt ---
    compile_suite = [
        ("Grover-mall (PACTS)", *cm.copy_circ("b2_c", "grover_mall", os.path.join(cm.PACTS_DIR, "toy_examples/8._Grover/Grover-input-mall.qasm"))),
        ("cuccaro_2_7t", *cm.copy_circ("b2_c", "cuccaro_2_7t", os.path.join(cm.BENCH_CIRCS, "cuccaro/cuccaro_2_7t.qasm"))),
        ("cuccaro_4_7t", *cm.copy_circ("b2_c", "cuccaro_4_7t", os.path.join(cm.BENCH_CIRCS, "cuccaro/cuccaro_4_7t.qasm"))),
        ("cuccaro_6_7t", *cm.copy_circ("b2_c", "cuccaro_6_7t", os.path.join(cm.BENCH_CIRCS, "cuccaro/cuccaro_6_7t.qasm"))),
        ("grover_3_7t", *cm.copy_circ("b2_c", "grover_3_7t", os.path.join(cm.BENCH_CIRCS, "grover/grover_3_7t.qasm"))),
        ("grover_4_7t", *cm.copy_circ("b2_c", "grover_4_7t", os.path.join(cm.BENCH_CIRCS, "grover/grover_4_7t.qasm"))),
        ("grover_5_7t", *cm.copy_circ("b2_c", "grover_5_7t", os.path.join(cm.BENCH_CIRCS, "grover/grover_5_7t.qasm"))),
        ("heis1d_12_1", *cm.write_circ("b2_c", "heis1d_12_1", sg.to_qasm(*fam_map["heis1d_12_1"]()))),
        ("heis1d_24_1", *cm.write_circ("b2_c", "heis1d_24_1", sg.to_qasm(*fam_map["heis1d_24_1"]()))),
        ("qaoa_3reg_20_1", *cm.write_circ("b2_c", "qaoa_3reg_20_1", sg.to_qasm(*fam_map["qaoa_3reg_20_1"]()))),
        ("tfim1d_12_2", *cm.write_circ("b2_c", "tfim1d_12_2", sg.to_qasm(*fam_map["tfim1d_12_2"]()))),
        ("tfim1d_24_2", *cm.write_circ("b2_c", "tfim1d_24_2", sg.to_qasm(*fam_map["tfim1d_24_2"]()))),
        ("tfim1d_40_2", *cm.write_circ("b2_c", "tfim1d_40_2", sg.to_qasm(*fam_map["tfim1d_40_2"]()))),
        ("rqc_5x5_t16", rqc5_16[0], rqc5_16[1]),
        ("rqc_5x5_t22", rqc5_22[0], rqc5_22[1]),
    ]
    for label, d, cname in compile_suite:
        if label in done_comp:
            continue
        qasm_txt = open(os.path.join(d, cname + ".qasm")).read()
        st = cm.count_qasm_stats(qasm_txt)
        r_py = cm.run_comphyb_py(d, cname, shots=1, dummy=True, timeout_s=120.0)
        w23, o23 = cm.run_cpp(cm.BIN_PBC23, ["--task1", d, cname + "_p23", "--dummy", "--shots", "1", "--seed", "1"], timeout_s=60.0)
        p23 = cm.parse_cpp_task1(o23); p23["wall_ms"] = round(w23, 2)
        wopt, oopt = cm.run_cpp(cm.BIN_PBCOPT, ["--task1", d, cname, "--mbqc", "--dummy", "--shots", "1", "--seed", "1"], timeout_s=60.0)
        popt = cm.parse_cpp_task1(oopt); popt["wall_ms"] = round(wopt, 2)
        wopt_o1, oopt_o1 = cm.run_cpp(cm.BIN_PBCOPT, ["--task1", d, cname, "--o1", "--dummy", "--shots", "1", "--seed", "1"], timeout_s=60.0)
        popt_o1 = cm.parse_cpp_task1(oopt_o1); popt_o1["wall_ms"] = round(wopt_o1, 2)
        pacts = cm.run_pacts_tree(d, cname, timeout_s=120.0)
        w2b_fg, o2b_fg = cm.run_cpp(cm.BIN_2B, ["--task1", d, cname, "--free-gadgets", "--dummy", "--shots", "1", "--seed", "1"], timeout_s=60.0)
        p2b_fg = cm.parse_cpp_task1(o2b_fg); p2b_fg["wall_ms"] = round(w2b_fg, 2)
        w2b_gr, o2b_gr = cm.run_cpp(cm.BIN_2B, ["--task1", d, cname, "--free-groups", "--dummy", "--shots", "1", "--seed", "1"], timeout_s=60.0)
        p2b_gr = cm.parse_cpp_task1(o2b_gr); p2b_gr["wall_ms"] = round(w2b_gr, 2)
        w2c, o2c = cm.run_cpp(cm.BIN_2C, ["--aot", d, cname, "--aot-out", os.path.join(d, cname + ".q3")], timeout_s=60.0)
        p2c = cm.parse_cpp_aot(o2c); p2c["wall_ms"] = round(w2c, 2)

        rec = {
            "circuit": label,
            **st,
            "comphyb_py": r_py,
            "pbc_cpp_23": p23,
            "pbc_cpp_opt_mbqc": popt,
            "pbc_cpp_opt_o1": popt_o1,
            "pacts": pacts,
            "b2_fg": p2b_fg,
            "b2_fgrp": p2b_gr,
            "c2_aot": p2c,
        }
        data["compile_6way"].append(rec)
        cm.save_json("block2_6way_lineage.json", data)
        cm.log(
            f"  [2B] {label:<18} | Py={r_py.get('ms',-1):6.1f}ms | P23={p23['wall_ms']:5.1f}ms | "
            f"Opt25={popt['wall_ms']:5.1f}ms (w={popt.get('avg_w',0):.2f}, O1 w={popt_o1.get('avg_w',0):.2f}) | "
            f"PACTS={pacts.get('ms',-1):6.1f}ms | 2b-fgrp={p2b_gr['wall_ms']:5.1f}ms | 2c-aot={p2c.get('compile_ms',-1):5.1f}ms"
        )

    cm.log("=== BLOCK 2 COMPLETE ===")


if __name__ == "__main__":
    run_block2()
