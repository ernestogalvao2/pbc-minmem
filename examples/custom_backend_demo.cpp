// examples/custom_backend_demo.cpp — Minimal LiveBackend integration example.
//
// Demonstrates how an HPC / QPU developer subclasses LiveBackend (4 callbacks)
// to couple PBC-MinMem's adaptive controller with a hardware timing model
// (trapped-ion, neutral-atom, superconducting, or fault-tolerant logical QPU).
//
// Build and run from the repository root:
//   make demo-adapter
//   ./build/demo_adapter examples/large/ tfim1d_100_3 --pivot-policy oldest

#include "../src/pbc_compiler.h"
#include "../src/profiling_backend.h"
#include "../src/rot_reduce.h"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct HardwareProfile {
    const char* name;
    double prep_us;       // magic-state preparation time per block
    double gate_1q_us;    // single-qubit basis rotation (H / SH)
    double gate_2q_us;    // two-qubit parity CX
    double readout_us;    // mid-circuit Z measurement + reset
    double link_rtt_us;   // round-trip communication controller <-> QPU
    double t2_us;         // representative coherence / logical lifetime (us)
};

// Minimal custom LiveBackend implementing a hardware timing budget model
// without allocating a 2^L statevector (analogous to connecting to a QPU).
class HardwareBudgetBackend final : public LiveBackend {
    int width_ = 0;
    int peak_ = 0;
    uint64_t shots_ = 0;
    double prep_blocks_ = 0;
    double reads_ = 0;
    double feedback_reads_ = 0;
    double total_cx_ = 0;
    double total_1q_layers_ = 0;

    // Track per-slot physical elapsed time (us) for a specific hardware profile
    // during one shot to estimate worst-case qubit dwell time in microseconds.
    HardwareProfile prof_;
    double shot_clock_us_ = 0.0;
    std::vector<double> slot_birth_us_;
    double max_qubit_age_us_ = 0.0;
    double sum_qubit_age_us_ = 0.0;
    uint64_t retired_qubits_ = 0;
    double sum_shot_time_us_ = 0.0;

public:
    explicit HardwareBudgetBackend(HardwareProfile p) : prof_(p) {}

    int max_live_qubits() const override { return 63; }

    void begin_shot() override {
        width_ = 0;
        shot_clock_us_ = 0.0;
        slot_birth_us_.clear();
        ++shots_;
    }

    void prepare(const MagicBlock& block) override {
        shot_clock_us_ += prof_.prep_us;
        for (int u = 0; u < block.size; ++u) slot_birth_us_.push_back(shot_clock_us_);
        width_ += block.size;
        peak_ = std::max(peak_, width_);
        prep_blocks_ += 1.0;
    }

    int measure_release(const LiveRead& r) override {
        const int n_1q = __builtin_popcountll(r.h | r.sh);
        const int n_cx = __builtin_popcountll(r.controls);
        // Basis rotations run in parallel (1 layer if any), parity CX fan-in runs
        // serially into the pivot, followed by readout/reset and link round-trip
        // if this measurement gates adaptive feed-forward.
        if (n_1q > 0) {
            shot_clock_us_ += prof_.gate_1q_us;
            total_1q_layers_ += 1.0;
        }
        shot_clock_us_ += static_cast<double>(n_cx) * prof_.gate_2q_us;
        shot_clock_us_ += prof_.readout_us;
        if (r.gates_feedback) {
            shot_clock_us_ += prof_.link_rtt_us;
            feedback_reads_ += 1.0;
        }
        total_cx_ += static_cast<double>(n_cx);
        reads_ += 1.0;

        if (r.pivot >= 0 && r.pivot < static_cast<int>(slot_birth_us_.size())) {
            const double age_us = shot_clock_us_ - slot_birth_us_[static_cast<size_t>(r.pivot)];
            max_qubit_age_us_ = std::max(max_qubit_age_us_, age_us);
            sum_qubit_age_us_ += age_us;
            ++retired_qubits_;
            slot_birth_us_.erase(slot_birth_us_.begin() + r.pivot);
        }
        --width_;
        return r.uniform >= 0.5 ? 1 : 0;
    }

    void end_shot() noexcept override {
        sum_shot_time_us_ += shot_clock_us_;
        width_ = 0;
        slot_birth_us_.clear();
    }

    void print_row(double ctrl_step_p50_us) const {
        const double mean_shot_ms = (shots_ ? sum_shot_time_us_ / shots_ : 0.0) / 1e3;
        const double mean_age_us = retired_qubits_ ? (sum_qubit_age_us_ / retired_qubits_) : 0.0;
        const double extra_ctrl_us = (shots_ ? (feedback_reads_ / shots_) : 0.0) * ctrl_step_p50_us;
        const double max_age_with_ctrl_us = max_qubit_age_us_ +
            (retired_qubits_ ? (max_qubit_age_us_ / std::max(1.0, sum_shot_time_us_ / std::max<uint64_t>(1, shots_))) * extra_ctrl_us : 0.0);
        const double t2_ratio = (prof_.t2_us > 0.0) ? (max_age_with_ctrl_us / prof_.t2_us) : 0.0;
        std::cout << std::left << std::setw(26) << prof_.name
                  << std::right << std::fixed
                  << std::setw(10) << std::setprecision(2) << mean_shot_ms
                  << std::setw(12) << std::setprecision(1) << mean_age_us
                  << std::setw(12) << std::setprecision(1) << max_age_with_ctrl_us
                  << std::setw(12) << std::setprecision(4) << t2_ratio << "\n";
    }
};

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <dir> <circuit> [--shots N] [--pivot-policy newest|oldest] [--reorder]\n";
        return 1;
    }
    std::string dir = argv[1];
    if (!dir.empty() && dir.back() != '/') dir += '/';
    std::string circuit = argv[2];
    int shots = 10;
    int group_mode = 4; // default --reorder
    PivotPolicy pol = PivotPolicy::Oldest;

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shots") == 0 && i + 1 < argc) {
            shots = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--pivot-policy") == 0 && i + 1 < argc) {
            std::string p = argv[++i];
            pol = (p == "oldest") ? PivotPolicy::Oldest : PivotPolicy::Newest;
        } else if (std::strcmp(argv[i], "--two-sided") == 0) {
            group_mode = 3;
        } else if (std::strcmp(argv[i], "--reorder") == 0) {
            group_mode = 4;
        }
    }

    QuCirc::group_mode_default() = group_mode;
    pivot_policy_default() = pol;

    // 1. Compile circuit once offline (no qubits allocated yet).
    QuCirc qc(dir, circuit);
    const MsiResult msi = qc.msi_circuit(dir, "MSI_demo", false);

    // 2. Measure pure classical controller latency using NullBackend + ProfilingBackend.
    NullBackend null_dev;
    ProfilingBackend prof(null_dev, "null-controller");
    run_pbc_mbqc_prebuilt(dir, circuit, "MSI_demo", "Demo_out", "Demo_res",
                          shots, 0, false, -1, 7, 1, false, 20,
                          SvMode::Compressed, &msi, &prof);

    std::cout << "Circuit: " << dir << circuit << ".qasm"
              << "  (pivot=" << (pol == PivotPolicy::Oldest ? "oldest" : "newest")
              << ", shots=" << shots << ")\n"
              << "Peak live magic qubits: " << prof.peak_live()
              << "  |  Prepared/shot: " << (prof.prepared_qubits() / std::max<uint64_t>(1, prof.sessions()))
              << "  |  Reads/shot: " << (prof.read_release() / std::max<uint64_t>(1, prof.sessions()))
              << " (feedback-gating: " << (prof.feedback_reads() / std::max<uint64_t>(1, prof.sessions())) << ")\n"
              << "Qubit lifetime (steps): mean=" << std::fixed << std::setprecision(2)
              << prof.mean_qubit_lifetime_steps()
              << ", max=" << prof.max_qubit_lifetime_steps() << "\n";
    prof.report_line(std::cout);
    std::cout << "\n";

    // Representative illustrative hardware timescales (order-of-magnitude budgets).
    const std::vector<HardwareProfile> profiles = {
        {"Trapped ion (NISQ)",      50.0,   10.0,  200.0,  300.0,  10.0,  1.0e6}, // T2 ~ 1 s
        {"Neutral atom (NISQ)",    100.0,    2.0,    1.0, 1000.0,  10.0,  1.0e5}, // T2 ~ 100 ms
        {"Superconducting (NISQ)",   0.1,   0.03,   0.10,    1.0,   5.0,  1.5e2}, // T2 ~ 150 us
        {"Logical FTQC (d=17)",     17.0,   17.0,   34.0,   17.0,   5.0,  1.0e7}, // logical T_L >> 10 s
    };

    std::cout << std::left << std::setw(26) << "Platform profile"
              << std::right
              << std::setw(10) << "Shot(ms)"
              << std::setw(12) << "MeanAge(us)"
              << std::setw(12) << "MaxAge(us)"
              << std::setw(12) << "MaxAge/T2" << "\n"
              << std::string(72, '-') << "\n";

    // Estimate illustrative median controller step overhead ~ 5 us for the summary row.
    for (const auto& hp : profiles) {
        HardwareBudgetBackend hdev(hp);
        run_pbc_mbqc_prebuilt(dir, circuit, "MSI_demo", "Demo_out", "Demo_res",
                              shots, 0, false, -1, 7, 1, false, 20,
                              SvMode::Compressed, &msi, &hdev);
        hdev.print_row(5.0);
    }
    return 0;
}
