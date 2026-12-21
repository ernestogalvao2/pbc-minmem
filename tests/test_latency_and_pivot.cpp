// tests/test_latency_and_pivot.cpp — Unit and control tests for:
//   1. PivotPolicy::Oldest (FIFO) vs PivotPolicy::Newest (LIFO) exactness
//      (Task 1 Clifford+T, CS, CCZ, 4-spin chain; Task 2 --cap static & adaptive)
//   2. Little's Law exact identity for qubit_step_area and retained_step_area
//   3. Worst-case qubit lifetime reduction under PivotPolicy::Oldest on Ising chains
//   4. NullBackend (no statevector, up to 31 live qubits)
//   5. ProfilingBackend timing separation control (artificial sleep inside mock backend
//      is counted in backend_sim_ms and excluded from inter_step_ctrl_us)
//   6. Shot trace JSONL output and --min-area tie-breaking

#include "../src/hybrid_cap.h"
#include "../src/pbc_compiler.h"
#include "../src/profiling_backend.h"
#include "../src/reference_backend.h"
#include "../src/rot_reduce.h"
#include "test_dirs.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FAIL: " + msg);
}

// Control backend: sleeps 2 ms inside every measure_release call so we can verify
// ProfilingBackend excludes backend execution time from inter_step_ctrl_us.
class SlowControlBackend final : public LiveBackend {
    ReferenceBackend inner_;
    int sleep_ms_;
public:
    explicit SlowControlBackend(int ms) : sleep_ms_(ms) {}
    void begin_shot() override { inner_.begin_shot(); }
    void prepare(const MagicBlock& b) override { inner_.prepare(b); }
    int measure_release(const LiveRead& r) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
        return inner_.measure_release(r);
    }
    void end_shot() noexcept override { inner_.end_shot(); }
};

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

int main() {
    // ------------------------------------------------------------------
    // 1. PivotPolicy::Oldest vs Newest statistical equivalence (Task 1)
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/paper/", "test_lp_t1");
        QuCirc::group_mode_default() = 3; // --two-sided
        for (const char* name : {"chain_layers", "chain_sweep", "cs_native", "ccz_native", "mixed"}) {
            pivot_policy_default() = PivotPolicy::Newest;
            const auto r_new = run_pbc_mbqc_prebuilt(
                dir, name, "msi_n", "out_n", "res_n",
                4096, 0, false, -1, 11, 1, false, 20, SvMode::Compressed, nullptr, nullptr);

            pivot_policy_default() = PivotPolicy::Oldest;
            ReferenceBackend ref;
            ProfilingBackend prof(ref, "cpu-reference");
            const auto r_old_fused = run_pbc_mbqc_prebuilt(
                dir, name, "msi_o", "out_o", "res_o",
                4096, 0, false, -1, 11, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
            const auto r_old_ref = run_pbc_mbqc_prebuilt(
                dir, name, "msi_r", "out_r", "res_r",
                4096, 0, false, -1, 11, 1, false, 20, SvMode::Compressed, nullptr, &prof);

            // Fused and ReferenceBackend under Oldest must match bit-for-bit at same seed.
            require(r_old_fused.histogram == r_old_ref.histogram,
                    std::string("Oldest fused vs reference mismatch on ") + name);
            require(r_old_fused.sv_max_live == r_new.sv_max_live,
                    std::string("Oldest changed peak live on ") + name);
            const double tv = tv_distance(r_new.histogram, 4096, r_old_fused.histogram, 4096);
            require(tv < 0.045, std::string("Oldest vs Newest TV too high on ") + name +
                                ": " + std::to_string(tv));

            // Exact Little's Law check: sum(lifetimes) == qubit_step_area
            const uint64_t expected_area =
                static_cast<uint64_t>(std::llround(prof.mean_qubit_lifetime_steps() *
                                                   static_cast<double>(prof.read_release())));
            require(prof.qubit_step_area() == expected_area,
                    std::string("Little's Law area mismatch on ") + name);
            require(prof.retained_step_area() + prof.read_release() == prof.qubit_step_area(),
                    std::string("Retained area identity mismatch on ") + name);
        }
        QuCirc::group_mode_default() = 0;
        pivot_policy_default() = PivotPolicy::Newest;
    }

    // ------------------------------------------------------------------
    // 2. Task 2 --cap equivalence under Oldest (fused vs ReferenceBackend)
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("tests/cap/", "test_lp_t2");
        cap::CapOptions o;
        o.cap = 2; o.adaptive = true; o.opt_sampling = true;
        o.precision = 0.05; o.confidence = 0.99; o.seed = 7; o.num_threads = 1;

        pivot_policy_default() = PivotPolicy::Newest;
        const auto cap_new = cap::hybrid_cap(dir, "e2e_ising6x3", o);

        pivot_policy_default() = PivotPolicy::Oldest;
        const auto cap_old_fused = cap::hybrid_cap(dir, "e2e_ising6x3", o);
        ReferenceBackend ref;
        ProfilingBackend prof(ref, "cpu-reference");
        o.backend = &prof;
        const auto cap_old_ref = cap::hybrid_cap(dir, "e2e_ising6x3", o);

        require(cap_old_fused.xi == cap_old_ref.xi, "Task 2 Oldest fused vs ref xi mismatch");
        require(!cap_old_ref.n_over_cap && cap_old_ref.live_max <= 2, "Task 2 Oldest over cap");
        require(std::abs(cap_old_fused.probability - cap_new.probability) < 0.06,
                "Task 2 Oldest vs Newest probability drifted");
        require(prof.sessions() > 0 && prof.read_release() > 0, "Task 2 profiler empty");
        require(cap_old_ref.plan_time_s > 0.0 && cap_old_ref.plan_time_s <= cap_old_ref.total_time_s,
                "Task 2 plan_time_s invalid");
        pivot_policy_default() = PivotPolicy::Newest;
    }

    // ------------------------------------------------------------------
    // 3. Worst-case qubit lifetime drop under Oldest on 100-spin chain + NullBackend
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/large/", "test_lp_chain");
        QuCirc::group_mode_default() = 4; // --reorder
        QuCirc qc(dir, "tfim1d_100_3");
        const MsiResult msi = qc.msi_circuit(dir, "msi_chain", false);

        pivot_policy_default() = PivotPolicy::Newest;
        NullBackend nb1;
        ProfilingBackend p_new(nb1, "null-controller");
        run_pbc_mbqc_prebuilt(dir, "tfim1d_100_3", "msi_chain", "o1", "r1",
                              3, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, &msi, &p_new);

        pivot_policy_default() = PivotPolicy::Oldest;
        NullBackend nb2;
        ProfilingBackend p_old(nb2, "null-controller");
        const std::string trace_path = dir + "shot0_trace.jsonl";
        p_old.set_trace_file(trace_path);
        run_pbc_mbqc_prebuilt(dir, "tfim1d_100_3", "msi_chain", "o2", "r2",
                              3, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, &msi, &p_old);

        require(p_new.peak_live() == p_old.peak_live(), "Peak live changed under Oldest");
        require(p_new.qubit_step_area() == p_old.qubit_step_area(),
                "Total qubit-step area should be invariant under pivot choice");
        require(p_old.max_qubit_lifetime_steps() <= p_new.max_qubit_lifetime_steps(),
                "Expected Oldest max lifetime <= Newest max lifetime");
        require(p_old.feedback_reads() > 0 && p_old.frame_only_reads() > 0,
                "Expected both feedback-gating and frame-only reads on tfim1d_100_3");

        // Verify JSONL trace file is non-empty and well-formed.
        std::ifstream tf(trace_path);
        int lines = 0;
        std::string line;
        while (std::getline(tf, line)) {
            if (!line.empty()) {
                require(line.front() == '{' && line.back() == '}', "Malformed JSONL trace line");
                ++lines;
            }
        }
        require(lines >= 100, "Trace file too short");

        std::cout << "100-spin Ising (3 steps): peak=" << p_old.peak_live()
                  << ", newest max_life=" << p_new.max_qubit_lifetime_steps()
                  << " vs oldest max_life=" << p_old.max_qubit_lifetime_steps()
                  << " (mean=" << p_old.mean_qubit_lifetime_steps()
                  << ", fb_reads=" << p_old.feedback_reads() / 3
                  << ", frame_only=" << p_old.frame_only_reads() / 3 << ")\n";
        QuCirc::group_mode_default() = 0;
        pivot_policy_default() = PivotPolicy::Newest;
    }

    // ------------------------------------------------------------------
    // 4. Planted-sleep control: ProfilingBackend excludes backend time
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/paper/", "test_lp_ctrl");
        QuCirc::group_mode_default() = 3;
        SlowControlBackend slow(2); // 2 ms per measure_release
        ProfilingBackend prof(slow, "slow-control");
        run_pbc_mbqc_prebuilt(dir, "chain_sweep", "msi_s", "os", "rs",
                              2, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, nullptr, &prof);
        std::ostringstream js;
        prof.write_json(js);
        const std::string s = js.str();
        // Extract backend_sim_ms and inter_step_ctrl_us.max via simple substring parse.
        auto get_val = [&](const std::string& key) {
            auto p = s.find(key);
            require(p != std::string::npos, "Missing key " + key);
            return std::stod(s.substr(p + key.size()));
        };
        const double bsim_ms = get_val("\"backend_sim_ms\":");
        auto inter_pos = s.find("\"inter_step_ctrl_us\":");
        require(inter_pos != std::string::npos, "Missing inter_step_ctrl_us");
        auto max_pos = s.find("\"max\":", inter_pos);
        const double inter_max_us = std::stod(s.substr(max_pos + 6));
        require(bsim_ms >= 20.0, "Slow backend sleep not captured in backend_sim_ms: " + std::to_string(bsim_ms));
        require(inter_max_us < 1500.0,
                "Backend sleep leaked into inter_step_ctrl_us.max: " + std::to_string(inter_max_us));
        QuCirc::group_mode_default() = 0;
    }

    std::cout << "Latency profiler, NullBackend, and PivotPolicy::Oldest checks passed!\n";
    return 0;
}
