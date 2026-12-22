// tests/test_session2.cpp — Session 2 verification suite:
//   1. All 5 pivot policies (Newest, Oldest, Deadline, Weighted, Lookahead):
//      fused vs ReferenceBackend bit-identity, identical peak_live, exact
//      output-distribution equivalence, Little's Law, Deadline boundary limits.
//   2. 6x6 Ising Pareto sweep (Deadline & Weighted) via NullBackend + ProfilingBackend.
//   3. Slack-aware reorder scheduler (--target-width, --opt width|area|max-age|cx|feedback-depth)
//      and output-law invariance.
//   4. Causal feedback-depth & parallel readout layer profiler unit + E2E tests
//      (8 parallel -> depth 1, layers 1, batch 8; 5 serial -> depth 5, layers 5; frame-only -> depth 0).

#include "../src/pbc_compiler.h"
#include "../src/profiling_backend.h"
#include "../src/reference_backend.h"
#include "../src/rot_reduce.h"
#include "test_dirs.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FAIL: " + msg);
}

static double tv_distance(const std::map<std::string, int>& a, int na,
                          const std::map<std::string, int>& b, int nb) {
    double sum = 0.0;
    std::map<std::string, int> keys = a;
    for (const auto& kv : b) keys[kv.first] += 0;
    for (const auto& kv : keys) {
        const auto ia = a.find(kv.first);
        const auto ib = b.find(kv.first);
        const double pa = (ia == a.end()) ? 0.0 : static_cast<double>(ia->second) / na;
        const double pb = (ib == b.end()) ? 0.0 : static_cast<double>(ib->second) / nb;
        sum += std::abs(pa - pb);
    }
    return 0.5 * sum;
}

static void write_qasm(const std::string& path, const std::string& body) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << body;
}

static std::string make_ising_2d_qasm(int rows, int cols, int steps) {
    const int n = rows * cols;
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
       << "qreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (int q = 0; q < n; ++q) os << "h q[" << q << "];\n";
    for (int s = 0; s < steps; ++s) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const int u = r * cols + c;
                if (c + 1 < cols) {
                    const int v = r * cols + (c + 1);
                    os << "cx q[" << u << "],q[" << v << "];\n"
                       << "t q[" << v << "];\n"
                       << "cx q[" << u << "],q[" << v << "];\n";
                }
                if (r + 1 < rows) {
                    const int v = (r + 1) * cols + c;
                    os << "cx q[" << u << "],q[" << v << "];\n"
                       << "t q[" << v << "];\n"
                       << "cx q[" << u << "],q[" << v << "];\n";
                }
            }
        }
        for (int q = 0; q < n; ++q) {
            os << "h q[" << q << "];\n"
               << "t q[" << q << "];\n"
               << "h q[" << q << "];\n";
        }
    }
    for (int q = 0; q < n; ++q) os << "measure q[" << q << "] -> c[" << q << "];\n";
    return os.str();
}

static void reset_session2_globals() {
    pivot_policy_default() = PivotPolicy::Newest;
    pivot_max_age_default() = 0;
    pivot_age_weight_default() = 1.0;
    pivot_horizon_default() = 2;
    QuCirc::group_mode_default() = 0;
    complete_readouts_mode() = 0;
    min_area_mode() = false;
    target_width_budget() = -1;
    reorder_opt_mode() = ReorderOpt::Width;
}

int main() {
    struct PolicyCfg {
        std::string label;
        PivotPolicy policy;
        int max_age;
        double age_weight;
        int horizon;
    };

    // ------------------------------------------------------------------
    // 1. All 5 pivot policies: exactness, peak_live, Little's Law
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/paper/", "test_s2_pivots");
        QuCirc::group_mode_default() = 3; // --two-sided

        const std::vector<PolicyCfg> configs = {
            {"newest",        PivotPolicy::Newest,    0,    1.0, 2},
            {"oldest",        PivotPolicy::Oldest,    0,    1.0, 2},
            {"deadline_0",    PivotPolicy::Deadline,  0,    1.0, 2},
            {"deadline_1",    PivotPolicy::Deadline,  1,    1.0, 2},
            {"deadline_4",    PivotPolicy::Deadline,  4,    1.0, 2},
            {"weighted_0.5",  PivotPolicy::Weighted,  0,    0.5, 2},
            {"weighted_100",  PivotPolicy::Weighted,  0,  100.0, 2},
            {"lookahead_h1",  PivotPolicy::Lookahead, 0,    1.0, 1},
            {"lookahead_h2",  PivotPolicy::Lookahead, 0,    1.0, 2},
            {"lookahead_h3",  PivotPolicy::Lookahead, 0,    1.0, 3},
        };

        for (const char* name : {"chain_layers", "chain_sweep", "cs_native", "ccz_native", "mixed"}) {
            pivot_policy_default() = PivotPolicy::Newest;
            const auto r_new = run_pbc_mbqc_prebuilt(
                dir, name, "msi_n", "out_n", "res_n",
                4096, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, nullptr);

            pivot_policy_default() = PivotPolicy::Oldest;
            const auto r_old = run_pbc_mbqc_prebuilt(
                dir, name, "msi_o", "out_o", "res_o",
                4096, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, nullptr);

            for (const auto& cfg : configs) {
                pivot_policy_default() = cfg.policy;
                pivot_max_age_default() = cfg.max_age;
                pivot_age_weight_default() = cfg.age_weight;
                pivot_horizon_default() = cfg.horizon;

                const auto r_fused = run_pbc_mbqc_prebuilt(
                    dir, name, "msi_f", "out_f", "res_f",
                    4096, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, nullptr);

                ReferenceBackend ref;
                ProfilingBackend prof(ref, "cpu-reference");
                const auto r_ref = run_pbc_mbqc_prebuilt(
                    dir, name, "msi_r", "out_r", "res_r",
                    4096, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, &prof);

                require(r_fused.histogram == r_ref.histogram,
                        cfg.label + " fused vs ReferenceBackend mismatch on " + name);
                require(r_fused.sv_max_live == r_new.sv_max_live,
                        cfg.label + " changed peak_live on " + name);
                const double tv = tv_distance(r_new.histogram, 4096, r_fused.histogram, 4096);
                require(tv < 0.045,
                        cfg.label + " vs Newest TV too high on " + name + ": " + std::to_string(tv));

                const uint64_t expected_area =
                    static_cast<uint64_t>(std::llround(prof.mean_qubit_lifetime_steps() *
                                                       static_cast<double>(prof.read_release())));
                require(prof.qubit_step_area() == expected_area,
                        cfg.label + " Little's Law area mismatch on " + name);
                require(prof.retained_step_area() + prof.read_release() == prof.qubit_step_area(),
                        cfg.label + " retained area mismatch on " + name);

                if (cfg.label == "deadline_0") {
                    require(r_fused.histogram == r_new.histogram,
                            std::string("Deadline(0) must equal Newest on ") + name);
                } else if (cfg.label == "deadline_1") {
                    require(r_fused.histogram == r_old.histogram,
                            std::string("Deadline(1) must equal Oldest on ") + name);
                }
            }
        }
        reset_session2_globals();
        std::cout << "[PASS] 1. All 5 pivot policies exact, peak_live invariant, Little's Law exact\n";
    }

    // ------------------------------------------------------------------
    // 2. 6x6 Ising Pareto sweep (Deadline & Weighted) via NullBackend
    // ------------------------------------------------------------------
    {
        const auto dir = std::filesystem::temp_directory_path() / "pbc_s2_ising6x6/";
        std::filesystem::create_directories(dir);
        write_qasm((dir / "ising6x6.qasm").string(), make_ising_2d_qasm(6, 6, 2));

        QuCirc::group_mode_default() = 4; // --reorder
        QuCirc qc(dir.string(), "ising6x6");
        MsiResult msi = qc.msi_circuit(dir.string(), "msi_s2", false);

        auto run_profile = [&](PivotPolicy pol, int max_age, double lam, int hor) {
            pivot_policy_default() = pol;
            pivot_max_age_default() = max_age;
            pivot_age_weight_default() = lam;
            pivot_horizon_default() = hor;
            NullBackend nb;
            ProfilingBackend prof(nb, "null-controller");
            run_pbc_mbqc_prebuilt(dir.string(), "ising6x6", "msi_s2", "out", "res",
                                  4, 0, false, -1, 42, 1, false, 20, SvMode::Compressed,
                                  &msi, &prof);
            return std::make_tuple(prof.peak_live(), prof.max_qubit_lifetime_steps(),
                                   prof.mean_qubit_lifetime_steps(), prof.parity_cx());
        };

        auto [pk_n, ma_n, mean_n, cx_n] = run_profile(PivotPolicy::Newest, 0, 1.0, 2);
        auto [pk_o, ma_o, mean_o, cx_o] = run_profile(PivotPolicy::Oldest, 0, 1.0, 2);
        auto [pk_d8, ma_d8, mean_d8, cx_d8] = run_profile(PivotPolicy::Deadline, 8, 1.0, 2);
        auto [pk_w1, ma_w1, mean_w1, cx_w1] = run_profile(PivotPolicy::Weighted, 0, 1.0, 2);
        auto [pk_lh, ma_lh, mean_lh, cx_lh] = run_profile(PivotPolicy::Lookahead, 0, 1.0, 2);
        (void)mean_d8; (void)mean_w1; (void)mean_lh;

        require(pk_o == pk_n && pk_d8 == pk_n && pk_w1 == pk_n && pk_lh == pk_n,
                "6x6 Ising peak_live changed across pivot policies");
        require(ma_o <= ma_n, "6x6 Ising Oldest max lifetime > Newest");
        require(cx_n > 0 && cx_o > 0 && cx_d8 > 0 && cx_w1 > 0 && cx_lh > 0,
                "6x6 Ising parity_cx unexpectedly zero");

        std::cout << "[PASS] 2. 6x6 Ising Pareto sweep (W=" << pk_n << "): "
                  << "Newest(max=" << ma_n << ",mean=" << mean_n << ",cx=" << cx_n << ") "
                  << "D8(max=" << ma_d8 << ",cx=" << cx_d8 << ") "
                  << "W1(max=" << ma_w1 << ",cx=" << cx_w1 << ") "
                  << "LH2(max=" << ma_lh << ",cx=" << cx_lh << ") "
                  << "Oldest(max=" << ma_o << ",mean=" << mean_o << ",cx=" << cx_o << ")\n";
        reset_session2_globals();
        std::filesystem::remove_all(dir);
    }

    // ------------------------------------------------------------------
    // 3. Slack-aware --target-width / --opt & output-law invariance
    // ------------------------------------------------------------------
    {
        const auto dir = std::filesystem::temp_directory_path() / "pbc_s2_reorder/";
        std::filesystem::create_directories(dir);
        std::ostringstream qs;
        qs << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
           << "qreg q[6];\ncreg c[6];\n";
        // Commuting CX-T-CX gadgets + parallel T layer that allows reordering
        for (int q = 0; q < 6; ++q) qs << "h q[" << q << "];\n";
        qs << "t q[0];\n"
           << "t q[1];\n"
           << "t q[2];\n"
           << "cx q[0],q[3];\n"
           << "t q[3];\n"
           << "cx q[0],q[3];\n"
           << "cx q[1],q[4];\n"
           << "t q[4];\n"
           << "cx q[1],q[4];\n"
           << "cx q[2],q[5];\n"
           << "t q[5];\n"
           << "cx q[2],q[5];\n";
        for (int q = 0; q < 6; ++q) {
            qs << "h q[" << q << "];\n"
               << "t q[" << q << "];\n"
               << "h q[" << q << "];\n"
               << "measure q[" << q << "] -> c[" << q << "];\n";
        }
        write_qasm((dir / "slack6.qasm").string(), qs.str());

        QuCirc::group_mode_default() = 0;
        const int nshots = 16384;
        const auto r_ref = run_pbc_mbqc_prebuilt(
            dir.string(), "slack6", "msi_ref", "out_ref", "res_ref",
            nshots, 0, false, -1, 23, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
        const auto r_ctrl = run_pbc_mbqc_prebuilt(
            dir.string(), "slack6", "msi_ctrl", "out_ctrl", "res_ctrl",
            nshots, 0, false, -1, 99, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
        const double tv_ctrl = tv_distance(r_ref.histogram, nshots, r_ctrl.histogram, nshots);

        QuCirc::group_mode_default() = 4;
        target_width_budget() = -1;
        reorder_opt_mode() = ReorderOpt::Width;
        QuCirc qc0(dir.string(), "slack6");
        const auto msi_w = qc0.msi_circuit(dir.string(), "msi_w", false);
        const int budget = (msi_w.group.cut_after + 1) + 2;

        for (ReorderOpt opt : {ReorderOpt::Width, ReorderOpt::Area, ReorderOpt::MaxAge,
                               ReorderOpt::Cx, ReorderOpt::FeedbackDepth}) {
            target_width_budget() = budget;
            reorder_opt_mode() = opt;
            QuCirc qc(dir.string(), "slack6");
            MsiResult msi = qc.msi_circuit(dir.string(), "msi_opt", false);
            require(msi.group.cut_after + 1 <= budget,
                    std::string("reorder exceeded target_width under ") + reorder_opt_name(opt));
            if (opt == ReorderOpt::FeedbackDepth) {
                require(msi.group.fb_rounds_after <= msi.group.fb_rounds_before,
                        "FeedbackDepth reorder increased fb_rounds");
            }
            const auto r_opt = run_pbc_mbqc_prebuilt(
                dir.string(), "slack6", "msi_opt", "out_opt", "res_opt",
                nshots, 0, false, -1, 23, 1, false, 20, SvMode::Compressed, &msi, nullptr);
            const double tv = tv_distance(r_ref.histogram, nshots, r_opt.histogram, nshots);
            std::cout << "  opt=" << reorder_opt_name(opt) << " cut=" << msi.group.cut_after
                      << " area=" << msi.group.area_after << " fb=" << msi.group.fb_rounds_after
                      << " tv=" << tv << " (ctrl=" << tv_ctrl << ")\n";
            require(tv < 0.045,
                    std::string("reorder changed output law under ") + reorder_opt_name(opt) +
                    ": TV=" + std::to_string(tv));
        }
        reset_session2_globals();
        std::filesystem::remove_all(dir);
        std::cout << "[PASS] 3. Slack-aware --target-width/--opt obeys budget and preserves output law\n";
    }

    // ------------------------------------------------------------------
    // 4. Causal feedback-depth & parallel readout layer profiler
    // ------------------------------------------------------------------
    {
        // 4a. Unit test: 8 parallel -> depth 1, layers 1, batch 8
        {
            NullBackend nb;
            ProfilingBackend prof(nb, "null-controller");
            prof.begin_shot();
            for (int i = 0; i < 8; ++i)
                prof.prepare({GadgetKind::T, i, 1, 0.0});
            for (int i = 0; i < 8; ++i) {
                const int w = 8 - i;
                LiveRead r{w, 0, 1ULL, 0ULL, 0ULL, 0.1, false, true, 1};
                prof.measure_release(r);
            }
            prof.end_shot();
            require(prof.causal_feedback_depth_max() == 1, "8 parallel depth != 1");
            require(std::abs(prof.parallel_readout_layers() - 1.0) < 1e-9, "8 parallel layers != 1");
            require(prof.max_parallel_batch() == 8, "8 parallel batch != 8");
        }
        // 4b. Unit test: 5 serial -> depth 5, layers 5
        {
            NullBackend nb;
            ProfilingBackend prof(nb, "null-controller");
            prof.begin_shot();
            for (int i = 0; i < 5; ++i) {
                prof.prepare({GadgetKind::T, 0, 1, 0.0});
                LiveRead r{1, 0, 1ULL, 0ULL, 0ULL, 0.1, false, true, i + 1};
                prof.measure_release(r);
            }
            prof.end_shot();
            require(prof.causal_feedback_depth_max() == 5, "5 serial depth != 5");
            require(std::abs(prof.parallel_readout_layers() - 5.0) < 1e-9, "5 serial layers != 5");
            require(prof.max_parallel_batch() == 1, "5 serial batch != 1");
        }
        // 4c. Unit test: frame-only -> depth 0
        {
            NullBackend nb;
            ProfilingBackend prof(nb, "null-controller");
            prof.begin_shot();
            for (int i = 0; i < 4; ++i) {
                prof.prepare({GadgetKind::T, 0, 1, 0.0});
                LiveRead r{1, 0, 1ULL, 0ULL, 0ULL, 0.1, false, false, 0};
                prof.measure_release(r);
            }
            prof.end_shot();
            require(prof.causal_feedback_depth_max() == 0, "frame-only depth != 0");
            require(std::abs(prof.mean_causal_feedback_depth() - 0.0) < 1e-9, "frame-only mean != 0");
        }
        // 4d. E2E structural check + JSON/JSONL fields
        {
            const auto dir = std::filesystem::temp_directory_path() / "pbc_s2_fb/";
            std::filesystem::create_directories(dir);
            {
                std::ostringstream par;
                par << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[8];\ncreg c[8];\n";
                for (int q = 0; q < 8; ++q) {
                    par << "h q[" << q << "];\nt q[" << q << "];\nh q[" << q << "];\n"
                        << "t q[" << q << "];\nh q[" << q << "];\n"
                        << "measure q[" << q << "] -> c[" << q << "];\n";
                }
                write_qasm((dir / "par8.qasm").string(), par.str());
                NullBackend nb;
                ProfilingBackend prof(nb, "null-controller");
                const std::string trace_path = (dir / "par8_trace.jsonl").string();
                prof.set_trace_file(trace_path);
                run_pbc_mbqc_prebuilt(dir.string(), "par8", "msi_p8", "out", "res",
                                      1, 0, false, -1, 5, 1, false, 20, SvMode::Compressed,
                                      nullptr, &prof);
                require(prof.causal_feedback_depth_max() == 1,
                        "E2E par8 causal_feedback_depth_max != 1: " +
                        std::to_string(prof.causal_feedback_depth_max()));
                std::ostringstream j;
                prof.write_json(j);
                const std::string js = j.str();
                require(js.find("\"causal_feedback_depth_max\"") != std::string::npos &&
                        js.find("\"causal_feedback_depth_mean\"") != std::string::npos &&
                        js.find("\"parallel_readout_layers\"") != std::string::npos &&
                        js.find("\"max_parallel_batch\"") != std::string::npos,
                        "missing feedback/layer JSON keys");
                std::ifstream tf(trace_path);
                std::string all((std::istreambuf_iterator<char>(tf)), {});
                require(all.find("\"causal_depth\"") != std::string::npos &&
                        all.find("\"parallel_layer\"") != std::string::npos,
                        "missing causal_depth/parallel_layer in trace JSONL");
            }
            {
                std::ostringstream ser;
                ser << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\n";
                for (int s = 0; s < 6; ++s) {
                    ser << "h q[0];\nt q[0];\n";
                }
                ser << "measure q[0] -> c[0];\n";
                write_qasm((dir / "ser5.qasm").string(), ser.str());
                NullBackend nb;
                ProfilingBackend prof(nb, "null-controller");
                run_pbc_mbqc_prebuilt(dir.string(), "ser5", "msi_s5", "out", "res",
                                      1, 0, false, -1, 5, 1, false, 20, SvMode::Compressed,
                                      nullptr, &prof);
                require(prof.causal_feedback_depth_max() == static_cast<int>(prof.feedback_reads()) &&
                        prof.causal_feedback_depth_max() >= 4,
                        "E2E ser5 causal_feedback_depth_max mismatch: depth=" +
                        std::to_string(prof.causal_feedback_depth_max()) +
                        " fb_reads=" + std::to_string(prof.feedback_reads()));
            }
            std::filesystem::remove_all(dir);
        }
        std::cout << "[PASS] 4. Causal feedback-depth & parallel readout layer profiler\n";
    }

    std::cout << "ALL SESSION 2 TESTS PASSED\n";
    return 0;
}
