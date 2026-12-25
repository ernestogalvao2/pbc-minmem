// hw_report.h — Single-pass multi-platform hardware feasibility scorecard.
//
// Decorates any LiveBackend (typically ProfilingBackend over NullBackend or
// ReferenceBackend) and tracks elapsed physical shot time and per-qubit dwell
// time simultaneously across five representative hardware timing profiles.
#pragma once

#include "live_backend.h"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <ostream>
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

inline std::vector<HardwareProfile> default_hardware_profiles() {
    return {
        {"Trapped ion (NISQ)",             50.0, 10.0, 200.0,  300.0, 10.0, 1.0e6},
        {"Neutral atom (NISQ)",           100.0,  2.0,   1.0, 1000.0, 10.0, 1.0e5},
        {"Superconducting (NISQ, 5us)",     0.1,  0.03,  0.10,   1.0,  5.0, 1.5e2},
        {"Superconducting (FPGA, 0.2us)",   0.1,  0.03,  0.10,   1.0,  0.2, 1.5e2},
        {"Logical FTQC (d=17)",            17.0, 17.0,  34.0,   17.0,  5.0, 1.0e7},
    };
}

class HwReportBackend final : public LiveBackend {
    struct SlotBirth {
        double base_us = 0.0;
        int ctrl_steps = 0;
    };
    struct AgePair {
        double base_us = 0.0;
        int ctrl_steps = 0;
    };
    struct PlatformTracker {
        HardwareProfile prof;
        double shot_base_us = 0.0;
        int shot_ctrl_steps = 0;
        std::vector<SlotBirth> slot_birth;
        // Pareto-optimal frontier of retired-qubit (age_base_us, age_ctrl_steps) pairs so
        // max_i (age_base_us_i + ctrl_step_us * age_ctrl_steps_i) is exact for any ctrl_step_us.
        std::vector<AgePair> max_age_frontier;
        double sum_age_base_us = 0.0;
        uint64_t sum_age_ctrl_steps = 0;
        uint64_t retired_qubits = 0;
        double sum_shot_base_us = 0.0;
        uint64_t sum_shot_ctrl_steps = 0;

        void record_age(double base_us, int ctrl_steps) {
            sum_age_base_us += base_us;
            sum_age_ctrl_steps += static_cast<uint64_t>(ctrl_steps);
            ++retired_qubits;
            // Maintain Pareto frontier of non-dominated (base_us, ctrl_steps) pairs.
            for (const auto& p : max_age_frontier) {
                if (p.base_us >= base_us && p.ctrl_steps >= ctrl_steps) return;
            }
            max_age_frontier.erase(
                std::remove_if(max_age_frontier.begin(), max_age_frontier.end(),
                               [&](const AgePair& p) {
                                   return p.base_us <= base_us && p.ctrl_steps <= ctrl_steps;
                               }),
                max_age_frontier.end());
            max_age_frontier.push_back({base_us, ctrl_steps});
        }
    };

    LiveBackend& inner_;
    std::vector<PlatformTracker> trackers_;
    uint64_t shots_ = 0;
    bool in_shot_ = false;

public:
    explicit HwReportBackend(LiveBackend& inner,
                             std::vector<HardwareProfile> profiles = default_hardware_profiles())
        : inner_(inner) {
        trackers_.reserve(profiles.size());
        for (const auto& p : profiles) {
            PlatformTracker t;
            t.prof = p;
            trackers_.push_back(std::move(t));
        }
    }

    int max_live_qubits() const override { return inner_.max_live_qubits(); }
    int choose_pivot(uint64_t live_sup, const int* slot_ages, int width) override {
        return inner_.choose_pivot(live_sup, slot_ages, width);
    }

    void begin_shot() override {
        inner_.begin_shot();
        in_shot_ = true;
        ++shots_;
        for (auto& t : trackers_) {
            t.shot_base_us = 0.0;
            t.shot_ctrl_steps = 0;
            t.slot_birth.clear();
        }
    }

    void prepare(const MagicBlock& block) override {
        inner_.prepare(block);
        for (auto& t : trackers_) {
            t.shot_base_us += t.prof.prep_us;
            for (int u = 0; u < block.size; ++u)
                t.slot_birth.push_back({t.shot_base_us, t.shot_ctrl_steps});
        }
    }

    int measure_release(const LiveRead& r) override {
        const int bit = inner_.measure_release(r);
        const int n_1q = __builtin_popcountll(r.h | r.sh);
        const int n_cx = __builtin_popcountll(r.controls);
        for (auto& t : trackers_) {
            if (n_1q > 0) t.shot_base_us += t.prof.gate_1q_us;
            t.shot_base_us += static_cast<double>(n_cx) * t.prof.gate_2q_us;
            t.shot_base_us += t.prof.readout_us;
            // Every adaptive PBC read is consumed by the classical controller and can steer
            // downstream Pauli measurement bases, so link RTT and controller step apply to all reads.
            t.shot_base_us += t.prof.link_rtt_us;
            ++t.shot_ctrl_steps;
            if (r.pivot >= 0 && r.pivot < static_cast<int>(t.slot_birth.size())) {
                const auto b = t.slot_birth[static_cast<size_t>(r.pivot)];
                t.record_age(t.shot_base_us - b.base_us, t.shot_ctrl_steps - b.ctrl_steps);
                t.slot_birth.erase(t.slot_birth.begin() + r.pivot);
            }
        }
        return bit;
    }

    void end_shot() noexcept override {
        if (in_shot_) {
            for (auto& t : trackers_) {
                for (const auto& b : t.slot_birth) {
                    t.record_age(t.shot_base_us - b.base_us, t.shot_ctrl_steps - b.ctrl_steps);
                }
                t.sum_shot_base_us += t.shot_base_us;
                t.sum_shot_ctrl_steps += static_cast<uint64_t>(t.shot_ctrl_steps);
                t.slot_birth.clear();
            }
            in_shot_ = false;
        }
        inner_.end_shot();
    }

    struct Row {
        const char* name;
        double shot_ms;
        double mean_age_us;
        double max_age_us;
        double max_age_over_t2;
        double hw_only_shot_ms;
        double hw_only_max_age_us;
        double hw_only_max_age_over_t2;
        double t2_us;
        double link_rtt_us;
    };

    std::vector<Row> rows(double ctrl_step_p50_us) const {
        const double step_us = std::max(0.0, ctrl_step_p50_us);
        std::vector<Row> out;
        out.reserve(trackers_.size());
        const double denom_shots = static_cast<double>(std::max<uint64_t>(1, shots_));
        for (const auto& t : trackers_) {
            const double hw_only_shot_us = t.sum_shot_base_us / denom_shots;
            const double mean_shot_us =
                (t.sum_shot_base_us + step_us * static_cast<double>(t.sum_shot_ctrl_steps)) / denom_shots;
            const double mean_age_us = t.retired_qubits
                ? ((t.sum_age_base_us + step_us * static_cast<double>(t.sum_age_ctrl_steps)) /
                   static_cast<double>(t.retired_qubits))
                : 0.0;
            double max_age_us = 0.0;
            double hw_only_max_age_us = 0.0;
            for (const auto& p : t.max_age_frontier) {
                hw_only_max_age_us = std::max(hw_only_max_age_us, p.base_us);
                max_age_us = std::max(max_age_us, p.base_us + step_us * static_cast<double>(p.ctrl_steps));
            }
            const double t2_ratio =
                (t.prof.t2_us > 0.0) ? (max_age_us / t.prof.t2_us) : 0.0;
            const double hw_only_t2_ratio =
                (t.prof.t2_us > 0.0) ? (hw_only_max_age_us / t.prof.t2_us) : 0.0;
            out.push_back({t.prof.name, mean_shot_us / 1e3, mean_age_us,
                           max_age_us, t2_ratio,
                           hw_only_shot_us / 1e3, hw_only_max_age_us, hw_only_t2_ratio,
                           t.prof.t2_us, t.prof.link_rtt_us});
        }
        return out;
    }

    void print_table(std::ostream& out, double ctrl_step_p50_us,
                     const char* ctrl_step_source = "measured_p50") const {
        const double step_us = std::max(0.0, ctrl_step_p50_us);
        out << "\n=== Hardware Feasibility Scorecard (ctrl = "
            << std::fixed << std::setprecision(2) << step_us << " us ["
            << (ctrl_step_source ? ctrl_step_source : "measured_p50") << "]) ===\n"
            << std::left << std::setw(31) << "Platform profile"
            << std::right
            << std::setw(10) << "Shot(ms)"
            << std::setw(10) << "HWOnly"
            << std::setw(12) << "MeanAge(us)"
            << std::setw(12) << "MaxAge(us)"
            << std::setw(12) << "MaxAge/T2" << "\n"
            << std::string(87, '-') << "\n";
        for (const auto& r : rows(step_us)) {
            out << std::left << std::setw(31) << r.name
                << std::right << std::fixed
                << std::setw(10) << std::setprecision(2) << r.shot_ms
                << std::setw(10) << std::setprecision(2) << r.hw_only_shot_ms
                << std::setw(12) << std::setprecision(1) << r.mean_age_us
                << std::setw(12) << std::setprecision(1) << r.max_age_us
                << std::setw(12) << std::setprecision(4) << r.max_age_over_t2 << "\n";
        }
    }

    void write_json(std::ostream& out, double ctrl_step_p50_us,
                    const char* ctrl_step_source = "measured_p50") const {
        const double step_us = std::max(0.0, ctrl_step_p50_us);
        const char* src = ctrl_step_source ? ctrl_step_source : "measured_p50";
        out << "[";
        bool first = true;
        for (const auto& r : rows(step_us)) {
            if (!first) out << ",";
            first = false;
            out << std::fixed
                << "{\"platform\":\"" << r.name << "\""
                << ",\"ctrl_step_us\":" << std::setprecision(4) << step_us
                << ",\"ctrl_step_source\":\"" << src << "\""
                << ",\"shot_ms\":" << std::setprecision(4) << r.shot_ms
                << ",\"hw_only_shot_ms\":" << std::setprecision(4) << r.hw_only_shot_ms
                << ",\"mean_age_us\":" << std::setprecision(3) << r.mean_age_us
                << ",\"max_age_us\":" << std::setprecision(3) << r.max_age_us
                << ",\"hw_only_max_age_us\":" << std::setprecision(3) << r.hw_only_max_age_us
                << ",\"max_age_over_t2\":" << std::setprecision(6) << r.max_age_over_t2
                << ",\"hw_only_max_age_over_t2\":" << std::setprecision(6) << r.hw_only_max_age_over_t2
                << ",\"t2_us\":" << std::setprecision(1) << r.t2_us
                << ",\"link_rtt_us\":" << std::setprecision(3) << r.link_rtt_us
                << "}";
        }
        out << "]";
    }
};
