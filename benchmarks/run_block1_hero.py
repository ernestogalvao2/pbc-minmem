#!/usr/bin/env python3
"""Block 1: Hero Scaling ("Instances No Prior Repo Can Touch").
  1A: Large-scale 1,000-shot exact statevector sampling (2b --reorder --mbqc) +
      2c AOT (Two-Sided vs Forward S3, 2-QPU Bell pairs, Blind server qubits) +
      PACTS tree compilation probe on structured circuits up to n=100, t=597
      and large arithmetic/oracle circuits.
  1B: Hero Register-Capped Hybrid PBC (2b & 2c --cap --adaptive vs static --cap)
      on larger structured, 2D small-angle, and CCZ benchmarks where 2^(t-C) is 10^10-10^30.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
import structured as sg


def build_hero_1a_circuits():
    circs = [
        # 1D TFIM up to n=100, d=2..4
        ("tfim1d_60_2", sg.to_qasm(*sg.tfim1d(60, 2)), "1D-TFIM"),
        ("tfim1d_80_2", sg.to_qasm(*sg.tfim1d(80, 2)), "1D-TFIM"),
        ("tfim1d_100_2", sg.to_qasm(*sg.tfim1d(100, 2)), "1D-TFIM"),
        ("tfim1d_60_3", sg.to_qasm(*sg.tfim1d(60, 3)), "1D-TFIM"),
        ("tfim1d_100_3", sg.to_qasm(*sg.tfim1d(100, 3)), "1D-TFIM"),
        ("tfim1d_60_4", sg.to_qasm(*sg.tfim1d(60, 4)), "1D-TFIM"),
        # 1D Heisenberg up to n=80
        ("heis1d_48_1", sg.to_qasm(*sg.heis1d(48, 1)), "1D-Heis"),
        ("heis1d_64_1", sg.to_qasm(*sg.heis1d(64, 1)), "1D-Heis"),
        ("heis1d_80_1", sg.to_qasm(*sg.heis1d(80, 1)), "1D-Heis"),
        ("heis1d_24_2", sg.to_qasm(*sg.heis1d(24, 2)), "1D-Heis"),
        ("heis1d_40_2", sg.to_qasm(*sg.heis1d(40, 2)), "1D-Heis"),
        # 2D TFIM grids up to 8x8 (n=64)
        ("tfim2d_6x6_1", sg.to_qasm(*sg.tfim2d(6, 6, 1)), "2D-TFIM"),
        ("tfim2d_8x8_1", sg.to_qasm(*sg.tfim2d(8, 8, 1)), "2D-TFIM"),
        ("tfim2d_6x6_2", sg.to_qasm(*sg.tfim2d(6, 6, 2)), "2D-TFIM"),
        ("tfim2d_7x7_2", sg.to_qasm(*sg.tfim2d(7, 7, 2)), "2D-TFIM"),
        ("tfim2d_8x8_2", sg.to_qasm(*sg.tfim2d(8, 8, 2)), "2D-TFIM"),
        # QAOA rings & 3-regular up to n=100 / n=50
        ("qaoa_ring_60_1", sg.to_qasm(*sg.qaoa_ring(60, 1)), "QAOA-Ring"),
        ("qaoa_ring_100_1", sg.to_qasm(*sg.qaoa_ring(100, 1)), "QAOA-Ring"),
        ("qaoa_ring_40_2", sg.to_qasm(*sg.qaoa_ring(40, 2)), "QAOA-Ring"),
        ("qaoa_3reg_40_1", sg.to_qasm(*sg.qaoa(40, 1, 4)), "QAOA-3reg"),
        ("qaoa_3reg_50_1", sg.to_qasm(*sg.qaoa(50, 1, 5)), "QAOA-3reg"),
    ]
    # Large arithmetic / oracle circuits from 2b bench suite
    bench_files = [
        ("cascade_10_7t", "cascade/cascade_10_7t.qasm", "Arith-7T"),
        ("cascade_10_ccz", "cascade/cascade_10_ccz.qasm", "Arith-CCZ"),
        ("cuccaro_6_7t", "cuccaro/cuccaro_6_7t.qasm", "Arith-7T"),
        ("cuccaro_6_ccz", "cuccaro/cuccaro_6_ccz.qasm", "Arith-CCZ"),
        ("grover_5_7t", "grover/grover_5_7t.qasm", "Arith-7T"),
        ("grover_5_ccz", "grover/grover_5_ccz.qasm", "Arith-CCZ"),
        ("mcx_clean_8_7t", "mcx_clean/mcx_clean_8_7t.qasm", "Arith-7T"),
        ("mcx_clean_8_ccz", "mcx_clean/mcx_clean_8_ccz.qasm", "Arith-CCZ"),
        ("mcx_dirty_6_7t", "mcx_dirty/mcx_dirty_6_7t.qasm", "Arith-7T"),
        ("mcx_dirty_6_ccz", "mcx_dirty/mcx_dirty_6_ccz.qasm", "Arith-CCZ"),
    ]
    for name, rel, fam in bench_files:
        p = os.path.join(cm.BENCH_CIRCS, rel)
        if os.path.exists(p):
            circs.append((name, open(p).read(), fam))
    return circs


def run_block1():
    cm.log("=== BLOCK 1 START: Hero Scaling (1A: n<=100 SV+AOT; 1B: Large Hybrid --cap) ===")
    data = cm.load_json("block1_hero_scaling.json", {"meta": cm.machine_meta(), "hero_1a": [], "hero_1b_cap": []})
    done_1a = {r["circuit"] for r in data["hero_1a"]}
    done_1b = {(r["circuit"], r["cap"]) for r in data["hero_1b_cap"]}

    # --- 1A: Large-scale SV + AOT + PACTS compile probe ---
    for name, qasm, fam in build_hero_1a_circuits():
        if name in done_1a:
            continue
        st = cm.count_qasm_stats(qasm)
        d, cname = cm.write_circ("b1_hero", name, qasm)
        is_ccz = st["ccz_raw"] > 0

        # 1) 2b exact 1,000-shot real statevector sampling (1 thread)
        w2b, o2b = cm.run_cpp(
            cm.BIN_2B,
            ["--task1", d, cname, "--reorder", "--mbqc", "--shots", "1000", "--threads", "1", "--seed", "7", "--sv-mode", "compressed"],
            timeout_s=180.0,
        )
        p2b = cm.parse_cpp_task1(o2b)
        p2b["wall_ms"] = round(w2b, 2)

        # 2) 2c Two-Sided AOT + Forward AOT (Clifford+T circuits only)
        a2c_2s, a2c_fwd, pacts = None, None, None
        if not is_ccz:
            w2s, o2s = cm.run_cpp(
                cm.BIN_2C,
                ["--aot", d, cname, "--aot-out", os.path.join(d, cname + "_2s.q3")],
                timeout_s=180.0,
            )
            a2c_2s = cm.parse_cpp_aot(o2s)
            a2c_2s["wall_ms"] = round(w2s, 2)

            wfwd, ofwd = cm.run_cpp(
                cm.BIN_2C,
                ["--aot", d, cname, "--aot-forward", "--aot-tree", "min_btree", "--aot-out", os.path.join(d, cname + "_fwd.q3")],
                timeout_s=180.0,
            )
            a2c_fwd = cm.parse_cpp_aot(ofwd)
            a2c_fwd["wall_ms"] = round(wfwd, 2)

            # PACTS compile-only probe (60 s timeout) — note PACTS Aer sim is OOM (2^t_eff)
            pacts = cm.run_pacts_tree(d, cname, timeout_s=60.0)

        rec = {
            "circuit": name,
            "family": fam,
            **st,
            "b2_sv1000": p2b,
            "c2_2s": a2c_2s,
            "c2_fwd": a2c_fwd,
            "pacts_tree": pacts,
        }
        data["hero_1a"].append(rec)
        cm.save_json("block1_hero_scaling.json", data)

        live_str = p2b.get("live_max", "T.O." if p2b.get("timeout") else "ERR")
        t2b_str = f"{p2b.get('wall_ms', 0):.1f}ms" if not p2b.get("timeout") else ">180s"
        aot_str = (
            f"n_phys={a2c_2s.get('n_phys')} (fwd={a2c_fwd.get('n_phys')}), "
            f"2QPU={a2c_2s.get('dist_causal')} (fwd={a2c_fwd.get('dist_causal')}), "
            f"aot={a2c_2s.get('compile_ms', -1):.1f}ms"
            if a2c_2s and "n_phys" in a2c_2s
            else ("CCZ-only" if is_ccz else "AOT-err")
        )
        p_str = (
            f"PACTS={pacts['ms']:.0f}ms" if pacts and not pacts.get("timeout") and "ms" in pacts and "error" not in pacts
            else ("PACTS=T.O.(>60s)" if pacts and pacts.get("timeout") else "-")
        )
        cm.log(f"  [1A] {name:<16} n={st['n']:3d} t_raw={st['t_raw']:3d} | 2b-SV1k: live={live_str} {t2b_str} | {aot_str} | {p_str}")

    # --- 1B: Hero Register-Capped Hybrid PBC (--cap --adaptive vs static --cap) ---
    cap_specs = [
        # (label, qasm_text, caps_list, note)
        ("qaoa_3reg_20_1_z0", cm.make_single_z_readout(sg.to_qasm(*sg.qaoa(20, 1, 2)), 0), [5, 4], "20q, 50T, single-Z"),
        ("heis1d_12_2_z5", cm.make_single_z_readout(sg.to_qasm(*sg.heis1d(12, 2)), 5), [5, 4], "12q, 66T, single-Z"),
        ("tfim2d_4x4_2_z5", cm.make_single_z_readout(sg.to_qasm(*sg.tfim2d(4, 4, 2)), 5), [5, 4], "16q, 80T, single-Z"),
        ("tfim2d_4x4_2_sm010", cm.replace_t_with_rz(cm.make_single_z_readout(sg.to_qasm(*sg.tfim2d(4, 4, 2)), 5), 0.10), [1, 0], "16q, Rz(0.10), single-Z"),
        ("tfim2d_5x5_2_sm008", cm.replace_t_with_rz(cm.make_single_z_readout(sg.to_qasm(*sg.tfim2d(5, 5, 2)), 12), 0.08), [1, 0], "25q, Rz(0.08), single-Z"),
        ("cuccaro_4_ccz_par", cm.make_parity_readout(open(os.path.join(cm.BENCH_CIRCS, "cuccaro/cuccaro_4_ccz.qasm")).read()), [4, 2, 0], "10q, 8 CCZ / 56T parity"),
        ("grover_4_ccz_par", cm.make_parity_readout(open(os.path.join(cm.BENCH_CIRCS, "grover/grover_4_ccz.qasm")).read()), [4, 2, 0], "5q, 18 CCZ / 126T parity"),
        ("mcx_dirty_5_ccz_par", cm.make_parity_readout(open(os.path.join(cm.BENCH_CIRCS, "mcx_dirty/mcx_dirty_5_ccz.qasm")).read()), [4, 2, 0], "9q, 12 CCZ / 84T parity"),
        ("mcx_dirty_6_ccz_par", cm.make_parity_readout(open(os.path.join(cm.BENCH_CIRCS, "mcx_dirty/mcx_dirty_6_ccz.qasm")).read()), [4, 2, 0], "11q, 16 CCZ / 112T parity"),
    ]
    for label, qasm, caps, note in cap_specs:
        d, cname = cm.write_circ("b1_cap", label, qasm)
        st = cm.count_qasm_stats(qasm)
        for cap in caps:
            if (label, cap) in done_1b:
                continue
            # Run both 2b adaptive and 2b static (and 2c adaptive) with eps=0.05, conf=0.99, seed=7, 1 thread
            wa, oa = cm.run_cpp(
                cm.BIN_2B,
                ["--task2", d, cname, "--cap", str(cap), "--adaptive", "--precision", "0.05", "--confidence", "0.99", "--seed", "7", "--threads", "1"],
                timeout_s=120.0,
            )
            pa = cm.parse_cpp_cap(oa)
            pa["wall_ms"] = round(wa, 2)

            ws, os_ = cm.run_cpp(
                cm.BIN_2B,
                ["--task2", d, cname, "--cap", str(cap), "--precision", "0.05", "--confidence", "0.99", "--seed", "7", "--threads", "1"],
                timeout_s=120.0,
            )
            ps = cm.parse_cpp_cap(os_)
            ps["wall_ms"] = round(ws, 2)

            w2c, o2c = cm.run_cpp(
                cm.BIN_2C,
                ["--task2", d, cname, "--cap", str(cap), "--adaptive", "--precision", "0.05", "--confidence", "0.99", "--seed", "7", "--threads", "1"],
                timeout_s=120.0,
            )
            p2c = cm.parse_cpp_cap(o2c)
            p2c["wall_ms"] = round(w2c, 2)

            rec = {
                "circuit": label,
                "note": note,
                "cap": cap,
                **st,
                "b2_adaptive": pa,
                "b2_static": ps,
                "c2_adaptive": p2c,
            }
            data["hero_1b_cap"].append(rec)
            cm.save_json("block1_hero_scaling.json", data)
            cm.log(
                f"  [1B] {label:<20} cap={cap} | "
                f"2b-adapt: E[W2]={pa.get('ew2','ERR')} N={pa.get('samples','-')} live={pa.get('max_live','-')} {pa.get('wall_ms',0):.1f}ms | "
                f"2b-stat: E[W2]={ps.get('ew2','ERR')} {ps.get('wall_ms',0):.1f}ms"
            )

    cm.log("=== BLOCK 1 COMPLETE ===")


if __name__ == "__main__":
    run_block1()
