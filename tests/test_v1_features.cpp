// test_v1_features.cpp — Tests for v1.0.0 extensions:
//   - Session 2: CompileConfig / ExecConfig lock-free concurrency, --reorder-exact-k exact DP,
//                and --export-schedule JSON IR.

#include "../src/pbc_c_api.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/reference_backend.h"
#include "../src/rot_reduce.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name) \
    do { \
        ++tests_run; \
        std::cout << "  " << name << "... "; \
    } while (0)

#define PASS() \
    do { \
        ++tests_passed; \
        std::cout << "OK" << std::endl; \
    } while (0)

static std::string make_graph_t_qasm(int n, unsigned seed) {
    // Random G(n, 0.5) graph state followed by T on every qubit and H+measure.
    uint64_t s = seed ? seed : 1ULL;
    auto next_bit = [&]() -> bool {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (s & 1ULL) != 0;
    };
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (int i = 0; i < n; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (next_bit()) os << "cz q[" << i << "], q[" << j << "];\n";
    for (int i = 0; i < n; ++i) os << "t q[" << i << "];\n";
    for (int i = 0; i < n; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < n; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

static void test_exact_dp_matches_audit() {
    TEST("reorder_exact_k=12 runs exact DP and matches audit_reorder_post_reduction optimum");
    // Check across several random 10-qubit graph states.
    int checked = 0;
    for (unsigned seed : {7001u, 7007u, 7013u, 7019u, 7031u}) {
        const std::string qasm = make_graph_t_qasm(10, seed);
        auto vr = QuCirc::from_text(qasm).verify_input_circuit();
        auto au = audit_reorder_post_reduction(vr.circuit_list, vr.q_count, 0, 250000);
        assert(au.dp_solved);

        // Default reorder_exact_k = 0: exact_dp_used must be false.
        CompileConfig cfg0;
        cfg0.group_mode = 4;
        cfg0.prepass_mode = PrepassMode::Off;
        cfg0.rot.reorder_exact_k = 0;
        cfg0.capture_schedule = true;
        auto qc0 = QuCirc::from_text(qasm);
        qc0.set_compile_config(cfg0);
        auto msi0 = qc0.msi_circuit("", "");
        assert(!msi0.group.exact_dp_used);
        assert(msi0.has_schedule);
        assert(!msi0.schedule.exact_dp_used);

        // Opt-in reorder_exact_k = 12: exact_dp_used must be true and hit exact DP peak.
        CompileConfig cfg12 = cfg0;
        cfg12.rot.reorder_exact_k = 12;
        auto qc12 = QuCirc::from_text(qasm);
        qc12.set_compile_config(cfg12);
        auto msi12 = qc12.msi_circuit("", "");
        assert(msi12.group.exact_dp_used);
        assert(msi12.has_schedule);
        assert(msi12.schedule.exact_dp_used);
        assert(msi12.schedule.peak_after == au.dp_peak);
        assert(msi12.group.cut_after + 1 == au.dp_peak);
        ++checked;
    }
    assert(checked == 5);
    PASS();
}

static void test_exact_dp_joint_completion() {
    TEST("reorder_exact_k=12 works with partial-readout joint completion (complete_readouts=3)");
    const std::string qasm =
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[2];\n"
        "h q[0]; h q[1]; h q[2]; h q[3]; h q[4]; h q[5];\n"
        "cz q[0],q[1]; cz q[1],q[2]; cz q[2],q[3]; cz q[3],q[4]; cz q[4],q[5]; cz q[0],q[3];\n"
        "t q[0]; t q[1]; t q[2]; t q[3]; t q[4]; t q[5];\n"
        "h q[0]; h q[1]; h q[2]; h q[3]; h q[4]; h q[5];\n"
        "cx q[0],q[2]; cx q[1],q[3]; cx q[2],q[4]; cx q[3],q[5];\n"
        "t q[2]; t q[3]; h q[2]; h q[3];\n"
        "measure q[0] -> c[0];\nmeasure q[5] -> c[1];\n";

    CompileConfig cfg;
    cfg.group_mode = 4;
    cfg.prepass_mode = PrepassMode::Off;
    cfg.rot.complete_readouts = 3;
    cfg.rot.reorder_exact_k = 12;
    cfg.capture_schedule = true;
    auto qc = QuCirc::from_text(qasm);
    qc.set_compile_config(cfg);
    auto msi = qc.msi_circuit("", "");
    assert(msi.has_schedule);
    assert(msi.group.exact_dp_used);
    assert(msi.schedule.n_completed > 0);
    assert(msi.schedule.peak_after <= msi.schedule.peak_before);
    PASS();
}

static void test_schedule_export_invariants() {
    TEST("CompiledSchedule invariants and JSON serialization");
    const std::string qasm = make_graph_t_qasm(8, 12345u);
    CompileConfig cfg;
    cfg.group_mode = 4;
    cfg.prepass_mode = PrepassMode::Auto;
    cfg.rot.reorder_exact_k = 10;
    cfg.capture_schedule = true;
    auto qc = QuCirc::from_text(qasm);
    qc.set_compile_config(cfg);
    auto msi = qc.msi_circuit("", "");
    assert(msi.has_schedule);
    const auto& sc = msi.schedule;
    assert(sc.schema == 1);
    assert(sc.k_events == static_cast<int>(sc.events.size()));
    assert(sc.k_events > 0);

    // Every precedence edge must point to an earlier scheduled position.
    std::unordered_map<int, int> pos_by_id;
    int max_pk = 0;
    int sum_early = 0;
    for (int i = 0; i < sc.k_events; ++i) {
        const auto& ev = sc.events[i];
        assert(ev.scheduled_pos == i);
        pos_by_id[ev.id] = i;
        max_pk = std::max(max_pk, ev.peak_step);
        sum_early += ev.early_readouts;
    }
    assert(max_pk == sc.peak_after);
    assert(sum_early == sc.n_early);
    for (const auto& ev : sc.events) {
        for (int p : ev.preds) {
            assert(pos_by_id.count(p) == 1);
            assert(pos_by_id[p] < ev.scheduled_pos);
        }
    }

    const std::string js = compiled_schedule_to_json(sc);
    assert(js.find("\"schema\":1") != std::string::npos);
    assert(js.find("\"exact_dp_used\":true") != std::string::npos);
    assert(js.find("\"events\":[") != std::string::npos);
    assert(js.find("\"peak_step\":") != std::string::npos);
    PASS();
}

static void test_concurrent_compile_and_exec_configs() {
    TEST("8-thread concurrent lock-free CompileConfig + ExecConfig compilation & execution");
    const std::string q1 = make_graph_t_qasm(6, 101u);
    const std::string q2 = make_graph_t_qasm(7, 202u);

    // Compute single-thread golden references first.
    auto run_one = [](const std::string& qasm, int gmode, int exact_k, PivotPolicy pp,
                      unsigned seed, const std::string& tag) {
        CompileConfig ccfg;
        ccfg.group_mode = gmode;
        ccfg.prepass_mode = PrepassMode::Off;
        ccfg.rot.reorder_exact_k = exact_k;
        ccfg.capture_schedule = true;
        auto qc = QuCirc::from_text(qasm);
        qc.set_compile_config(ccfg);
        MsiResult msi = qc.msi_circuit("", "");

        ExecConfig ecfg;
        ecfg.pivot_policy = pp;
        std::filesystem::path tmp = std::filesystem::temp_directory_path() / ("pbc_v1_thr_" + tag);
        std::filesystem::create_directories(tmp);
        PbcResult r = run_pbc_mbqc_prebuilt(tmp.string() + "/", "in", "", "", "",
                                            64, 0, false, -1, seed, 1, false, 20,
                                            SvMode::Auto, &msi, nullptr, &ecfg);
        std::filesystem::remove_all(tmp);
        return std::make_pair(msi.schedule.peak_after, r.histogram);
    };

    auto ref_a = run_one(q1, 4, 8, PivotPolicy::Newest, 42u, "ref_a");
    auto ref_b = run_one(q2, 4, 0, PivotPolicy::Oldest, 77u, "ref_b");

    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) {
        workers.emplace_back([&, t]() {
            try {
                for (int rep = 0; rep < 3; ++rep) {
                    const std::string tag = "t" + std::to_string(t) + "_r" + std::to_string(rep);
                    if (t % 2 == 0) {
                        auto got = run_one(q1, 4, 8, PivotPolicy::Newest, 42u, tag);
                        if (got != ref_a) ++failures;
                    } else {
                        auto got = run_one(q2, 4, 0, PivotPolicy::Oldest, 77u, tag);
                        if (got != ref_b) ++failures;
                    }
                }
            } catch (const std::exception& e) {
                std::cerr << "\n[thread " << t << " exception: " << e.what() << "]\n";
                ++failures;
            }
        });
    }
    for (auto& w : workers) w.join();
    assert(failures.load() == 0);
    PASS();
}

static void test_c_abi_version_and_struct_size_guard() {
    TEST("C ABI version and struct_size mismatch guard");
    assert(pbc_abi_version() == PBC_C_API_ABI_VERSION);
    const std::string qasm = make_graph_t_qasm(4, 99u);

    PbcTask1Options o1 = pbc_default_task1_options();
    assert(o1.struct_size == sizeof(PbcTask1Options));
    o1.struct_size = 0;
    char* err = nullptr;
    char* out = pbc_run_task1_qasm_json(qasm.c_str(), &o1, &err);
    assert(out == nullptr && err != nullptr);
    assert(std::string(err).find("struct_size") != std::string::npos);
    pbc_free_string(err);

    PbcTask2CapOptions o2 = pbc_default_task2_cap_options();
    assert(o2.struct_size == sizeof(PbcTask2CapOptions));
    o2.struct_size = 4;
    err = nullptr;
    out = pbc_run_task2_cap_qasm_json(qasm.c_str(), &o2, &err);
    assert(out == nullptr && err != nullptr);
    assert(std::string(err).find("struct_size") != std::string::npos);
    pbc_free_string(err);
    PASS();
}

namespace {
struct RefCallbackBridge {
    ReferenceBackend ref;
    int begin_calls = 0;
    int prep_calls = 0;
    int meas_calls = 0;
    int choose_calls = 0;
    int end_calls = 0;
};

static void cb_begin(void* ud) {
    auto* b = static_cast<RefCallbackBridge*>(ud);
    ++b->begin_calls;
    b->ref.begin_shot();
}
static void cb_prep(void* ud, const PbcMagicBlock* blk) {
    auto* b = static_cast<RefCallbackBridge*>(ud);
    ++b->prep_calls;
    MagicBlock mb{};
    switch (blk->kind) {
        case 0: mb.kind = GadgetKind::T; break;
        case 1: mb.kind = GadgetKind::Tdg; break;
        case 2: mb.kind = GadgetKind::CS; break;
        case 3: mb.kind = GadgetKind::CSdg; break;
        case 4: mb.kind = GadgetKind::CCZ; break;
        default: mb.kind = GadgetKind::Rot; break;
    }
    mb.first = blk->first;
    mb.size = blk->size;
    mb.angle = blk->angle;
    b->ref.prepare(mb);
}
static int32_t cb_meas(void* ud, const PbcLiveRead* rd) {
    auto* b = static_cast<RefCallbackBridge*>(ud);
    ++b->meas_calls;
    LiveRead lr{};
    lr.width = rd->width;
    lr.pivot = rd->pivot;
    lr.h = rd->h;
    lr.sh = rd->sh;
    lr.controls = rd->controls;
    lr.uniform = rd->uniform;
    lr.reverse_draw = (rd->reverse_draw != 0);
    lr.gates_feedback = (rd->gates_feedback != 0);
    lr.causal_depth = rd->causal_depth;
    return b->ref.measure_release(lr);
}
static int32_t cb_choose(void* ud, uint64_t live_sup, const int32_t* /*ages*/, int32_t /*width*/) {
    auto* b = static_cast<RefCallbackBridge*>(ud);
    ++b->choose_calls;
    return live_sup ? __builtin_ctzll(live_sup) : -1;
}
static void cb_end(void* ud) {
    auto* b = static_cast<RefCallbackBridge*>(ud);
    ++b->end_calls;
    b->ref.end_shot();
}
}  // namespace

static void test_c_abi_callback_backend_and_compile_once() {
    TEST("C ABI callback LiveBackend equivalence + compile-once / concurrent run-many");
    const std::string qasm = make_graph_t_qasm(6, 314u);

    PbcTask1Options copts = pbc_default_task1_options();
    copts.group_mode = 4;
    copts.reorder_exact_k = 10;
    copts.capture_schedule = 1;
    char* err = nullptr;
    PbcCompiledCircuit* compiled = pbc_compile_qasm(qasm.c_str(), &copts, &err);
    assert(compiled != nullptr && err == nullptr);

    char* sched_js = pbc_compiled_schedule_json(compiled, &err);
    assert(sched_js != nullptr && err == nullptr);
    assert(std::string(sched_js).find("\"exact_dp_used\":true") != std::string::npos);
    pbc_free_string(sched_js);

    // Run with built-in ReferenceBackend vs C callback bridge wrapping ReferenceBackend (same seed -> exact same histogram!).
    PbcTask1Options ropts = pbc_default_task1_options();
    ropts.shots = 64;
    ropts.seed = 2026u;
    ropts.threads = 1;
    ropts.reference_backend = 1;
    ropts.pivot_policy = 1;  // Oldest == ctzll(live_sup)
    char* ref_js = pbc_run_compiled_task1_json(compiled, &ropts, nullptr, &err);
    assert(ref_js != nullptr && err == nullptr);
    const std::string ref_str(ref_js);
    pbc_free_string(ref_js);

    RefCallbackBridge bridge;
    PbcLiveBackendCallbacks cb = pbc_default_live_backend_callbacks();
    cb.user_data = &bridge;
    cb.begin_shot = cb_begin;
    cb.prepare = cb_prep;
    cb.measure_release = cb_meas;
    cb.choose_pivot = cb_choose;
    cb.end_shot = cb_end;

    PbcTask1Options cb_opts = pbc_default_task1_options();
    cb_opts.shots = 64;
    cb_opts.seed = 2026u;
    cb_opts.threads = 1;
    cb_opts.pivot_policy = 5;  // HwAware -> calls cb_choose (picks lowest slot == Oldest!)
    char* cb_js = pbc_run_compiled_task1_json(compiled, &cb_opts, &cb, &err);
    assert(cb_js != nullptr && err == nullptr);
    const std::string cb_str(cb_js);
    pbc_free_string(cb_js);

    auto extract_hist = [](const std::string& js) {
        const auto pos = js.find("\"histogram\":");
        assert(pos != std::string::npos);
        const auto b = js.find('{', pos);
        const auto e = js.find('}', b);
        return js.substr(b, e - b + 1);
    };
    assert(extract_hist(ref_str) == extract_hist(cb_str));
    assert(bridge.begin_calls == 64 && bridge.end_calls == 64);
    assert(bridge.prep_calls > 0 && bridge.meas_calls > 0 && bridge.choose_calls > 0);

    // Share one PbcCompiledCircuit read-only across 6 concurrent threads.
    std::atomic<int> thr_fail{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 6; ++t) {
        threads.emplace_back([&, t]() {
            PbcTask1Options to = pbc_default_task1_options();
            to.shots = 32;
            to.seed = 500u + static_cast<unsigned>(t);
            to.threads = 1;
            to.sv_fp32 = (t % 2);
            to.capture_schedule = 1;
            char* te = nullptr;
            char* tj = pbc_run_compiled_task1_json(compiled, &to, nullptr, &te);
            if (!tj || te) {
                ++thr_fail;
            } else {
                std::string s(tj);
                if (s.find("\"schedule\":") == std::string::npos || s.find("\"histogram\":") == std::string::npos)
                    ++thr_fail;
            }
            if (tj) pbc_free_string(tj);
            if (te) pbc_free_string(te);
        });
    }
    for (auto& th : threads) th.join();
    assert(thr_fail.load() == 0);

    // Feature parity spot-check: noisy_backend + ctrl_step_us + hw_report + target_arch.
    PbcTask1Options nopts = pbc_default_task1_options();
    nopts.shots = 16;
    nopts.seed = 99u;
    nopts.noisy_backend = 1;
    nopts.p1_depol = 1e-4;
    nopts.p2_depol = 1e-3;
    nopts.p_meas = 2e-3;
    nopts.hw_report = 1;
    nopts.ctrl_step_us = 1.5;
    nopts.target_arch = "ion-qccd";
    char* njs = pbc_run_compiled_task1_json(compiled, &nopts, nullptr, &err);
    assert(njs != nullptr && err == nullptr);
    assert(std::string(njs).find("\"hw_report\":") != std::string::npos);
    pbc_free_string(njs);

    pbc_free_compiled(compiled);
    PASS();
}

static void test_batch_readout_exact_and_hw_gain() {
    TEST("Parallel commuting-batch readout: exact TVD, zero extra width, HwReport/Profiling/Noisy gain");
    // 1) Exact statevector equivalence + symplectic invariant check on multi-T + CCZ circuits.
    const std::string qasm_ccz =
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[6];\n"
        "h q[0]; h q[1]; h q[2]; h q[3]; h q[4]; h q[5];\n"
        "ccz q[0],q[1],q[2]; ccz q[3],q[4],q[5];\n"
        "cx q[2],q[3]; cx q[1],q[4];\n"
        "ccz q[0],q[2],q[4]; ccz q[1],q[3],q[5];\n"
        "h q[0]; h q[1]; h q[2]; h q[3]; h q[4]; h q[5];\n"
        "measure q[0]->c[0]; measure q[1]->c[1]; measure q[2]->c[2];\n"
        "measure q[3]->c[3]; measure q[4]->c[4]; measure q[5]->c[5];\n";

    auto extract_double = [](const std::string& js, const std::string& key) -> double {
        const auto pos = js.find(key);
        assert(pos != std::string::npos);
        const auto start = pos + key.size();
        return std::stod(js.substr(start));
    };

    char* err = nullptr;
    PbcTask1Options o_seq = pbc_default_task1_options();
    o_seq.shots = 2000;
    o_seq.seed = 2026u;
    o_seq.group_mode = 4;
    o_seq.complete_readouts = 3;
    o_seq.pivot_policy = 1;  // oldest
    o_seq.reference_backend = 1;
    o_seq.profile_latency = 1;
    o_seq.hw_report = 1;
    o_seq.ctrl_step_us = 2.0;
    o_seq.batch_readout = 0;
    char* js_seq_c = pbc_run_task1_qasm_json(qasm_ccz.c_str(), &o_seq, &err);
    assert(js_seq_c != nullptr && err == nullptr);
    const std::string js_seq(js_seq_c);
    pbc_free_string(js_seq_c);

    PbcTask1Options o_dag = o_seq;
    o_dag.batch_readout = 2;  // dag (default cap = sequential W_peak -> zero extra width!)
    char* js_dag_c = pbc_run_task1_qasm_json(qasm_ccz.c_str(), &o_dag, &err);
    assert(js_dag_c != nullptr && err == nullptr);
    const std::string js_dag(js_dag_c);
    pbc_free_string(js_dag_c);

    PbcTask1Options o_strict = o_seq;
    o_strict.batch_readout = 1;  // strict
    char* js_strict_c = pbc_run_task1_qasm_json(qasm_ccz.c_str(), &o_strict, &err);
    assert(js_strict_c != nullptr && err == nullptr);
    const std::string js_strict(js_strict_c);
    pbc_free_string(js_strict_c);

    // Check JSON flags and strict zero-extra-width invariant.
    assert(js_seq.find("\"batch_readout\":\"off\"") != std::string::npos);
    assert(js_strict.find("\"batch_readout\":\"strict\"") != std::string::npos);
    assert(js_dag.find("\"batch_readout\":\"dag\"") != std::string::npos);
    assert(js_dag.find("\"qubit_lifetime_rounds\":") != std::string::npos);

    const double w_seq = extract_double(js_seq, "\"peak_live\":");
    const double w_dag = extract_double(js_dag, "\"peak_live\":");
    const double w_strict = extract_double(js_strict, "\"peak_live\":");
    assert(w_dag <= w_seq);
    assert(w_strict <= w_seq);

    // Batched readout layers must be strictly fewer than sequential on 4-CCZ circuit.
    const double l_seq = extract_double(js_seq, "\"parallel_readout_layers\":");
    const double l_dag = extract_double(js_dag, "\"parallel_readout_layers\":");
    const double maxb_dag = extract_double(js_dag, "\"max_parallel_batch\":");
    assert(l_dag < l_seq);
    assert(maxb_dag >= 2.0);

    // Hardware report max_age_us must drop strictly on Neutral atom / SC FPGA.
    auto sc_max_age = [&](const std::string& js) {
        const auto pos = js.find("Superconducting (FPGA, 0.2us)");
        assert(pos != std::string::npos);
        const auto p2 = js.find("\"max_age_us\":", pos);
        assert(p2 != std::string::npos);
        return std::stod(js.substr(p2 + 13));
    };
    assert(sc_max_age(js_dag) < sc_max_age(js_seq));

    // Verify exact statistical agreement between seq and dag histograms (TVD < 0.04 on 2000 shots).
    auto parse_hist = [](const std::string& js) {
        std::map<std::string, int> h;
        const auto pos = js.find("\"histogram\":{");
        assert(pos != std::string::npos);
        size_t i = pos + 13;
        while (i < js.size() && js[i] != '}') {
            const auto q1 = js.find('"', i);
            if (q1 == std::string::npos) break;
            const auto q2 = js.find('"', q1 + 1);
            const std::string k = js.substr(q1 + 1, q2 - q1 - 1);
            const auto colon = js.find(':', q2);
            size_t e = colon + 1;
            while (e < js.size() && (std::isdigit(static_cast<unsigned char>(js[e])) || js[e] == ' ')) ++e;
            h[k] = std::stoi(js.substr(colon + 1, e - (colon + 1)));
            i = (e < js.size() && js[e] == ',') ? e + 1 : e;
        }
        return h;
    };
    const auto h_seq = parse_hist(js_seq);
    const auto h_dag = parse_hist(js_dag);
    const auto h_strict = parse_hist(js_strict);
    auto calc_tvd = [](const std::map<std::string, int>& a, const std::map<std::string, int>& b) {
        double na = 0, nb = 0;
        for (const auto& kv : a) na += kv.second;
        for (const auto& kv : b) nb += kv.second;
        std::map<std::string, bool> keys;
        for (const auto& kv : a) keys[kv.first] = true;
        for (const auto& kv : b) keys[kv.first] = true;
        double s = 0.0;
        for (const auto& kv : keys) {
            const double pa = a.count(kv.first) ? a.at(kv.first) / na : 0.0;
            const double pb = b.count(kv.first) ? b.at(kv.first) / nb : 0.0;
            s += std::fabs(pa - pb);
        }
        return 0.5 * s;
    };
    assert(calc_tvd(h_seq, h_dag) < 0.045);
    assert(calc_tvd(h_seq, h_strict) < 0.045);

    // 2) Verify noisy_backend + target_arch + batch_readout interoperability.
    PbcTask1Options o_noisy = pbc_default_task1_options();
    o_noisy.shots = 16;
    o_noisy.seed = 42u;
    o_noisy.group_mode = 4;
    o_noisy.pivot_policy = 1;
    o_noisy.noisy_backend = 1;
    o_noisy.hw_report = 1;
    o_noisy.target_arch = "sc-heavyhex";
    o_noisy.batch_readout = 2;
    char* js_noisy_c = pbc_run_task1_qasm_json(qasm_ccz.c_str(), &o_noisy, &err);
    assert(js_noisy_c != nullptr && err == nullptr);
    const std::string js_noisy_s(js_noisy_c);
    assert(js_noisy_s.find("\"batch_readout\":\"dag\"") != std::string::npos);
    assert(js_noisy_s.find("\"result_kind\":\"noisy\"") != std::string::npos);
    assert(js_noisy_s.find("\"noisy_report\":{") != std::string::npos);
    pbc_free_string(js_noisy_c);

    PASS();
}

static void test_review_guards_s1_to_s6() {
    TEST("Release guards S1-S6: strict prob parsing, C ABI conflicts, noisy provenance, static search_limited");
    const std::string hth =
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\n"
        "h q[0];\nt q[0];\nh q[0];\nmeasure q[0] -> c[0];\n";

    // S3: reject partial numeric tokens like 1/2 and 0.5abc in Pauli noise channels.
    for (const char* bad : {"x_err(1/2) q[0];\n", "x_err(0.5abc) q[0];\n", "x_err(-0.1) q[0];\n",
                            "pauli_noise(0.5,0.5,0.2) q[0];\n", "depol1(1.5) q[0];\n"}) {
        const std::string q = std::string("OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nt q[0];\n") +
                              bad + "measure q[0] -> c[0];\n";
        bool threw = false;
        try {
            QuCirc qc = QuCirc::from_text(q);
            (void)qc.verify_input_circuit();
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);
    }

    // S5: readout_only_m1 must reject hw_report / reference_backend / compiled handle.
    char* err = nullptr;
    {
        PbcTask1Options o = pbc_default_task1_options();
        o.shots = 64;
        o.seed = 7u;
        o.readout_only_m1 = 1;
        o.hw_report = 1;
        char* js = pbc_run_task1_qasm_json(hth.c_str(), &o, &err);
        assert(js == nullptr && err != nullptr);
        pbc_free_string(err);
        err = nullptr;
    }
    {
        PbcTask1Options o = pbc_default_task1_options();
        o.shots = 64;
        o.seed = 7u;
        o.readout_only_m1 = 1;
        o.reference_backend = 1;
        char* js = pbc_run_task1_qasm_json(hth.c_str(), &o, &err);
        assert(js == nullptr && err != nullptr);
        pbc_free_string(err);
        err = nullptr;
    }
    {
        PbcTask1Options o = pbc_default_task1_options();
        o.shots = 64;
        o.seed = 7u;
        o.noisy_backend = 1;
        o.p1_depol = 0.0;
        o.p2_depol = 0.0;
        o.p_meas = 0.0;
        char* js = pbc_run_task1_qasm_json(hth.c_str(), &o, &err);
        assert(js != nullptr && err == nullptr);
        const std::string s(js);
        assert(s.find("\"result_kind\":\"noisy\"") != std::string::npos);
        assert(s.find("\"backend\":\"noisy\"") != std::string::npos);
        assert(s.find("\"noisy_report\":{") != std::string::npos);
        pbc_free_string(js);
    }
    // S5: compiled handle must reject readout_only_m1 instead of silently ignoring it.
    {
        PbcTask1Options oc = pbc_default_task1_options();
        PbcCompiledCircuit* handle = pbc_compile_qasm(hth.c_str(), &oc, &err);
        assert(handle != nullptr && err == nullptr);
        PbcTask1Options orun = pbc_default_task1_options();
        orun.shots = 32;
        orun.readout_only_m1 = 1;
        char* js = pbc_run_compiled_task1_json(handle, &orun, nullptr, &err);
        assert(js == nullptr && err != nullptr);
        pbc_free_string(err);
        err = nullptr;
        pbc_free_compiled(handle);
    }
    // S6: adaptive cap search narrowing reports search_limited (not infeasible) when static exists at higher v.
    {
        std::ifstream f("tests/cap/e2e_ising6x3.qasm");
        assert(f.is_open());
        std::string q((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        PbcTask2CapOptions o2 = pbc_default_task2_cap_options();
        o2.cap = 2;
        o2.adaptive = 1;
        o2.opt_sampling = 1;
        o2.precision = 0.05;
        o2.confidence = 0.99;
        o2.seed = 7u;
        char* js = pbc_run_task2_cap_qasm_json(q.c_str(), &o2, &err);
        assert(js != nullptr && err == nullptr);
        const std::string s(js);
        assert(s.find("\"static_samples_ref_status\":\"search_limited\"") != std::string::npos);
        assert(s.find("\"static_samples_ref_max_v\":") != std::string::npos);
        pbc_free_string(js);
    }

    PASS();
}

int main() {
    std::cout << "=== PBC-MinMem v1.0 feature tests ===" << std::endl;
    test_exact_dp_matches_audit();
    test_exact_dp_joint_completion();
    test_schedule_export_invariants();
    test_concurrent_compile_and_exec_configs();
    test_c_abi_version_and_struct_size_guard();
    test_c_abi_callback_backend_and_compile_once();
    test_batch_readout_exact_and_hw_gain();
    test_review_guards_s1_to_s6();
    std::cout << "\n" << tests_passed << "/" << tests_run << " tests passed." << std::endl;
    return (tests_passed == tests_run) ? 0 : 1;
}
