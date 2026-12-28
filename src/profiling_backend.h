#pragma once
#include "live_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

// Zero-statevector LiveBackend for measuring pure classical controller latency
// and structural hardware workload without O(2^L) dense amplitude overhead.
// Supports up to 63 simultaneous live magic qubits (compressed uint64_t mask limit).
class NullBackend final : public LiveBackend {
    int width_ = 0, peak_ = 0;
    uint64_t sessions_ = 0, prep_ = 0, reads_ = 0, cx_ = 0, h_ = 0, s_ = 0;
public:
    int max_live_qubits() const override { return 63; }
    void begin_shot() override {
        width_ = 0;
        ++sessions_;
    }
    void prepare(const MagicBlock& b) override {
        if (b.first != width_ || b.size != gadget_size(b.kind) || width_ + b.size > 63)
            throw std::logic_error("null-backend: invalid block");
        width_ += b.size;
        prep_ += b.size;
        peak_ = std::max(peak_, width_);
    }
    int measure_release(const LiveRead& r) override {
        if (width_ != r.width || r.pivot < 0 || r.pivot >= width_ ||
            (r.h & r.sh) || (width_ < 64 && ((r.h | r.sh | r.controls) >> width_)) ||
            ((r.controls >> r.pivot) & 1ULL))
            throw std::logic_error("null-backend: invalid read");
        s_ += static_cast<uint64_t>(__builtin_popcountll(r.sh));
        h_ += static_cast<uint64_t>(__builtin_popcountll(r.h | r.sh));
        cx_ += static_cast<uint64_t>(__builtin_popcountll(r.controls));
        ++reads_;
        --width_;
        // Deterministic coin flip from the compiler's per-step uniform draw.
        return r.uniform >= 0.5 ? 1 : 0;
    }
    void end_shot() noexcept override { width_ = 0; }
    void report(std::ostream& out) const {
        out << "Null backend: {\"schema\":1,\"backend\":\"null-controller\""
            << ",\"sessions\":" << sessions_ << ",\"peak_live\":" << peak_
            << ",\"prepared_qubits\":" << prep_ << ",\"read_release\":" << reads_
            << ",\"basis_h\":" << h_ << ",\"basis_s\":" << s_
            << ",\"parity_cx\":" << cx_ << "}\n";
    }
};

struct DistStats {
    uint64_t count = 0;
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
    double total = 0.0;
};

namespace detail {

inline const char* gadget_kind_name(GadgetKind k) {
    switch (k) {
        case GadgetKind::T:    return "T";
        case GadgetKind::Tdg:  return "Tdg";
        case GadgetKind::CS:   return "CS";
        case GadgetKind::CSdg: return "CSdg";
        case GadgetKind::CCZ:  return "CCZ";
        case GadgetKind::Rot:  return "Rot";
    }
    return "Unknown";
}

inline DistStats summarize_ns_as_us(std::vector<int64_t> samples,
                                    uint64_t total_count,
                                    double sum_ns,
                                    int64_t max_ns) {
    DistStats s;
    s.count = total_count;
    if (total_count == 0) return s;
    s.mean = (sum_ns / static_cast<double>(total_count)) / 1e3;
    s.max = static_cast<double>(max_ns) / 1e3;
    s.total = sum_ns / 1e6; // milliseconds
    if (!samples.empty()) {
        std::sort(samples.begin(), samples.end());
        auto pct = [&](double q) {
            const size_t n = samples.size();
            const size_t rank = static_cast<size_t>(std::ceil(q * static_cast<double>(n)));
            const size_t i = (rank > 0) ? (rank - 1) : 0;
            return static_cast<double>(samples[std::min(i, n - 1)]) / 1e3;
        };
        s.p50 = pct(0.50);
        s.p95 = pct(0.95);
        s.p99 = pct(0.99);
    }
    return s;
}

inline DistStats summarize_ints(std::vector<int> samples,
                                uint64_t total_count,
                                double sum_val,
                                int max_val) {
    DistStats s;
    s.count = total_count;
    if (total_count == 0) return s;
    s.mean = sum_val / static_cast<double>(total_count);
    s.max = static_cast<double>(max_val);
    s.total = sum_val;
    if (!samples.empty()) {
        std::sort(samples.begin(), samples.end());
        auto pct = [&](double q) {
            const size_t n = samples.size();
            const size_t rank = static_cast<size_t>(std::ceil(q * static_cast<double>(n)));
            const size_t i = (rank > 0) ? (rank - 1) : 0;
            return static_cast<double>(samples[std::min(i, n - 1)]);
        };
        s.p50 = pct(0.50);
        s.p95 = pct(0.95);
        s.p99 = pct(0.99);
    }
    return s;
}

inline void write_dist_json(std::ostream& out, const DistStats& d, bool include_total_ms) {
    out << std::fixed << std::setprecision(3)
        << "{\"count\":" << d.count
        << ",\"mean\":" << d.mean
        << ",\"p50\":" << d.p50
        << ",\"p95\":" << d.p95
        << ",\"p99\":" << d.p99
        << ",\"max\":" << d.max;
    if (include_total_ms) out << ",\"total_ms\":" << d.total;
    out << "}";
}

}  // namespace detail

// Composable LiveBackend decorator that measures:
//   1. Classical controller latency strictly OUTSIDE inner backend calls
//      (inter-step windows with live qubits held, feedback-gated windows,
//       all measurement steps, and post-shot classical reconstruction).
//   2. Per-qubit live dwell time (in measurement steps), qubit-step area,
//      retained-qubit area, and feedback-gating vs. frame-only readouts.
//   3. Optional JSONL instruction trace of the first non-empty quantum shot.
class ProfilingBackend final : public LiveBackend {
    using Clock = std::chrono::steady_clock;
    static constexpr size_t MAX_STORED_SAMPLES = 250000;

    LiveBackend& inner_;
    std::string backend_name_;

    // Per-shot tracking state
    bool in_shot_ = false;
    Clock::time_point ctrl_start_{};
    int64_t step_ctrl_acc_ns_ = 0;
    int step_idx_ = 0;
    int width_after_prev_read_ = 0;
    bool prev_read_gated_feedback_ = false;
    bool saw_read_in_shot_ = false;
    std::vector<int> slot_birth_;

    // Causal feedback-depth & parallel readout layer tracking (per shot)
    uint64_t cur_layer_used_slots_ = 0;
    int cur_layer_causal_depth_ = -1;
    int cur_layer_batch_ = 0;
    int shot_parallel_layers_ = 0;
    int shot_max_batch_ = 0;
    int shot_max_causal_fb_depth_ = 0;

    // Explicit parallel commuting-batch round tracking
    bool in_batch_ = false;
    int batch_round_reads_ = 0;
    std::vector<int> slot_birth_round_;
    uint64_t batch_rounds_total_ = 0;
    uint64_t round_life_count_ = 0;
    double round_life_sum_ = 0.0;
    int round_life_max_ = 0;
    std::vector<int> round_life_samples_;

    // Optional trace of shot 0 (first session with >=1 prepare or read)
    std::ofstream trace_out_;
    bool trace_enabled_ = false;
    bool trace_active_ = false;
    bool trace_done_ = false;

    // Aggregated counters
    uint64_t sessions_ = 0;
    int peak_live_ = 0;
    uint64_t prepared_qubits_ = 0;
    uint64_t read_release_ = 0;
    uint64_t feedback_reads_ = 0;
    uint64_t frame_only_reads_ = 0;
    uint64_t basis_h_ = 0;
    uint64_t basis_s_ = 0;
    uint64_t parity_cx_ = 0;
    uint64_t qubit_step_area_ = 0;      // sum_s W_s == sum_q tau_q
    uint64_t retained_step_area_ = 0;   // sum_s (W_s - 1) == sum_q (tau_q - 1)
    uint64_t leaked_qubits_ = 0;        // qubits left unmeasured at end_shot (expected 0)

    uint64_t parallel_layers_total_ = 0;
    uint64_t parallel_layer_shots_ = 0;
    int max_parallel_batch_ = 0;
    int causal_fb_depth_max_ = 0;
    double causal_fb_depth_shot_sum_ = 0.0;
    uint64_t causal_fb_depth_shot_count_ = 0;

    // Timings
    double backend_sim_ns_ = 0.0;
    double offline_compile_ms_ = -1.0;

    uint64_t all_step_count_ = 0;
    double all_step_sum_ns_ = 0.0;
    int64_t all_step_max_ns_ = 0;
    std::vector<int64_t> all_step_samples_;

    uint64_t inter_step_count_ = 0;
    double inter_step_sum_ns_ = 0.0;
    int64_t inter_step_max_ns_ = 0;
    std::vector<int64_t> inter_step_samples_;

    uint64_t fb_step_count_ = 0;
    double fb_step_sum_ns_ = 0.0;
    int64_t fb_step_max_ns_ = 0;
    std::vector<int64_t> fb_step_samples_;

    uint64_t post_shot_count_ = 0;
    double post_shot_sum_ns_ = 0.0;
    int64_t post_shot_max_ns_ = 0;
    std::vector<int64_t> post_shot_samples_;

    uint64_t lifetime_count_ = 0;
    double lifetime_sum_ = 0.0;
    int lifetime_max_ = 0;
    std::vector<int> lifetime_samples_;

    static void push_sample_ns(std::vector<int64_t>& vec, uint64_t& cnt,
                               double& sum, int64_t& mx, int64_t val) {
        ++cnt;
        sum += static_cast<double>(val);
        if (val > mx) mx = val;
        if (vec.size() < MAX_STORED_SAMPLES) vec.push_back(val);
    }

    static void push_sample_int(std::vector<int>& vec, uint64_t& cnt,
                                double& sum, int& mx, int val) {
        ++cnt;
        sum += static_cast<double>(val);
        if (val > mx) mx = val;
        if (vec.size() < MAX_STORED_SAMPLES) vec.push_back(val);
    }

public:
    ProfilingBackend(LiveBackend& inner, std::string backend_name)
        : inner_(inner), backend_name_(std::move(backend_name)) {}

    void set_offline_compile_ms(double ms) { offline_compile_ms_ = ms; }

    void set_trace_file(const std::string& path) {
        trace_out_.open(path);
        if (!trace_out_)
            throw std::runtime_error("cannot open trace output file: " + path);
        trace_enabled_ = true;
        trace_active_ = false;
        trace_done_ = false;
    }

    int max_live_qubits() const override { return inner_.max_live_qubits(); }
    int choose_pivot(uint64_t live_sup, const int* slot_ages, int width) override {
        return inner_.choose_pivot(live_sup, slot_ages, width);
    }

    void begin_shot() override {
        const auto t0 = Clock::now();
        inner_.begin_shot();
        const auto t1 = Clock::now();
        backend_sim_ns_ += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

        in_shot_ = true;
        ++sessions_;
        step_ctrl_acc_ns_ = 0;
        step_idx_ = 0;
        width_after_prev_read_ = 0;
        prev_read_gated_feedback_ = false;
        saw_read_in_shot_ = false;
        slot_birth_.clear();
        slot_birth_round_.clear();
        in_batch_ = false;
        batch_round_reads_ = 0;
        cur_layer_used_slots_ = 0;
        cur_layer_causal_depth_ = -1;
        cur_layer_batch_ = 0;
        shot_parallel_layers_ = 0;
        shot_max_batch_ = 0;
        shot_max_causal_fb_depth_ = 0;
        if (trace_enabled_ && !trace_done_) trace_active_ = true;
        ctrl_start_ = Clock::now();
    }

    void begin_batch_round() override {
        inner_.begin_batch_round();
        in_batch_ = true;
        batch_round_reads_ = 0;
    }

    void end_batch_round() override {
        if (in_batch_) {
            in_batch_ = false;
            if (batch_round_reads_ > 0) {
                ++batch_rounds_total_;
                if (batch_round_reads_ > shot_max_batch_) shot_max_batch_ = batch_round_reads_;
            }
            batch_round_reads_ = 0;
        }
        inner_.end_batch_round();
    }

    void prepare(const MagicBlock& block) override {
        const auto t_enter = Clock::now();
        if (in_shot_) {
            step_ctrl_acc_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_enter - ctrl_start_).count();
        }
        inner_.prepare(block);
        const auto t_exit = Clock::now();
        backend_sim_ns_ += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_exit - t_enter).count());

        for (int u = 0; u < block.size; ++u) {
            slot_birth_.push_back(step_idx_);
            slot_birth_round_.push_back(shot_parallel_layers_);
        }
        prepared_qubits_ += static_cast<uint64_t>(block.size);
        peak_live_ = std::max(peak_live_, static_cast<int>(slot_birth_.size()));

        if (trace_active_) {
            trace_out_ << "{\"shot\":" << (sessions_ > 0 ? sessions_ - 1 : 0)
                       << ",\"step\":" << step_idx_
                       << ",\"op\":\"prepare\""
                       << ",\"kind\":\"" << detail::gadget_kind_name(block.kind) << "\""
                       << ",\"first\":" << block.first
                       << ",\"size\":" << block.size;
            if (block.kind == GadgetKind::Rot) {
                trace_out_ << ",\"angle\":" << std::setprecision(15) << block.angle;
            }
            trace_out_ << ",\"live_after\":" << slot_birth_.size() << "}\n";
        }
        ctrl_start_ = Clock::now();
    }

    int measure_release(const LiveRead& read) override {
        const auto t_enter = Clock::now();
        int64_t step_ns = 0;
        if (in_shot_) {
            step_ctrl_acc_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_enter - ctrl_start_).count();
            step_ns = step_ctrl_acc_ns_;
        }

        const int bit = inner_.measure_release(read);
        const auto t_exit = Clock::now();
        backend_sim_ns_ += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_exit - t_enter).count());

        push_sample_ns(all_step_samples_, all_step_count_, all_step_sum_ns_,
                       all_step_max_ns_, step_ns);
        if (saw_read_in_shot_ && width_after_prev_read_ > 0) {
            push_sample_ns(inter_step_samples_, inter_step_count_, inter_step_sum_ns_,
                           inter_step_max_ns_, step_ns);
            if (prev_read_gated_feedback_) {
                push_sample_ns(fb_step_samples_, fb_step_count_, fb_step_sum_ns_,
                               fb_step_max_ns_, step_ns);
            }
        }

        const int w = static_cast<int>(slot_birth_.size());
        qubit_step_area_ += static_cast<uint64_t>(w);
        if (w > 0) retained_step_area_ += static_cast<uint64_t>(w - 1);

        int pivot_age = 1;
        if (read.pivot >= 0 && read.pivot < w) {
            pivot_age = (step_idx_ + 1) - slot_birth_[static_cast<size_t>(read.pivot)];
            slot_birth_.erase(slot_birth_.begin() + read.pivot);
        }
        push_sample_int(lifetime_samples_, lifetime_count_, lifetime_sum_,
                        lifetime_max_, pivot_age);

        ++read_release_;
        if (read.gates_feedback) ++feedback_reads_;
        else ++frame_only_reads_;
        basis_s_ += static_cast<uint64_t>(__builtin_popcountll(read.sh));
        basis_h_ += static_cast<uint64_t>(__builtin_popcountll(read.h | read.sh));
        parity_cx_ += static_cast<uint64_t>(__builtin_popcountll(read.controls));

        const int cdepth = read.causal_depth;
        if (cdepth > shot_max_causal_fb_depth_) shot_max_causal_fb_depth_ = cdepth;
        if (cdepth > causal_fb_depth_max_) causal_fb_depth_max_ = cdepth;
        if (in_batch_) {
            if (batch_round_reads_ == 0) ++shot_parallel_layers_;
            ++batch_round_reads_;
            if (batch_round_reads_ > shot_max_batch_) shot_max_batch_ = batch_round_reads_;
            if (read.pivot >= 0 && read.pivot < static_cast<int>(slot_birth_round_.size())) {
                const int age_r = std::max(1, shot_parallel_layers_ -
                                              slot_birth_round_[static_cast<size_t>(read.pivot)]);
                push_sample_int(round_life_samples_, round_life_count_, round_life_sum_,
                                round_life_max_, age_r);
                slot_birth_round_.erase(slot_birth_round_.begin() + read.pivot);
            }
        } else {
            if (read.pivot >= 0 && read.pivot < static_cast<int>(slot_birth_round_.size())) {
                slot_birth_round_.erase(slot_birth_round_.begin() + read.pivot);
            }
            const uint64_t touch = read.h | read.sh | read.controls |
                                   ((read.pivot >= 0 && read.pivot < 63) ? (uint64_t(1) << read.pivot) : 0ULL);
            if (cur_layer_batch_ == 0 || cdepth != cur_layer_causal_depth_ ||
                (touch & cur_layer_used_slots_) != 0) {
                ++shot_parallel_layers_;
                cur_layer_causal_depth_ = cdepth;
                cur_layer_used_slots_ = 0;
                cur_layer_batch_ = 0;
            }
            ++cur_layer_batch_;
            cur_layer_used_slots_ |= touch;
            if (cur_layer_batch_ > shot_max_batch_) shot_max_batch_ = cur_layer_batch_;
            if (read.pivot >= 0 && read.pivot < 63) {
                const uint64_t low_m = (uint64_t(1) << read.pivot) - 1ULL;
                cur_layer_used_slots_ =
                    (cur_layer_used_slots_ & low_m) | ((cur_layer_used_slots_ >> 1) & ~low_m);
            }
        }

        if (trace_active_) {
            trace_out_ << "{\"step\":" << step_idx_
                       << ",\"op\":\"measure_release\""
                       << ",\"width\":" << read.width
                       << ",\"pivot\":" << read.pivot
                       << ",\"h_mask\":" << read.h
                       << ",\"sh_mask\":" << read.sh
                       << ",\"controls_mask\":" << read.controls
                       << ",\"gates_feedback\":" << (read.gates_feedback ? "true" : "false")
                       << ",\"causal_depth\":" << cdepth
                       << ",\"parallel_layer\":" << shot_parallel_layers_
                       << ",\"pivot_lifetime_steps\":" << pivot_age
                       << ",\"returned_bit\":" << bit
                       << ",\"live_after\":" << slot_birth_.size()
                       << ",\"ctrl_us\":" << std::fixed << std::setprecision(3)
                       << (static_cast<double>(step_ns) / 1e3) << "}\n";
        }

        width_after_prev_read_ = static_cast<int>(slot_birth_.size());
        prev_read_gated_feedback_ = read.gates_feedback;
        saw_read_in_shot_ = true;
        step_ctrl_acc_ns_ = 0;
        ++step_idx_;
        ctrl_start_ = Clock::now();
        return bit;
    }

    void end_shot() noexcept override {
        try {
            const auto t_enter = Clock::now();
            if (in_shot_) {
                const int64_t post_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    t_enter - ctrl_start_).count();
                push_sample_ns(post_shot_samples_, post_shot_count_, post_shot_sum_ns_,
                               post_shot_max_ns_, post_ns);
                // Include residual slots still live when the shot ends (incomplete readout)
                // so sum_q tau_q == sum_s W_s holds identically with count == prepared_qubits.
                for (int birth : slot_birth_) {
                    const int res_age = step_idx_ - birth;
                    push_sample_int(lifetime_samples_, lifetime_count_, lifetime_sum_,
                                    lifetime_max_, res_age);
                }
                leaked_qubits_ += static_cast<uint64_t>(slot_birth_.size());
                if (saw_read_in_shot_) {
                    parallel_layers_total_ += static_cast<uint64_t>(shot_parallel_layers_);
                    ++parallel_layer_shots_;
                    max_parallel_batch_ = std::max(max_parallel_batch_, shot_max_batch_);
                    causal_fb_depth_shot_sum_ += static_cast<double>(shot_max_causal_fb_depth_);
                    ++causal_fb_depth_shot_count_;
                }
                if (trace_active_ && saw_read_in_shot_) {
                    trace_out_.flush();
                    trace_active_ = false;
                    trace_done_ = true;
                }
            }
            const auto t0 = Clock::now();
            inner_.end_shot();
            const auto t1 = Clock::now();
            backend_sim_ns_ += static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            in_shot_ = false;
            slot_birth_.clear();
            cur_layer_used_slots_ = 0;
            cur_layer_batch_ = 0;
        } catch (...) {
            in_shot_ = false;
            inner_.end_shot();
        }
    }

    uint64_t sessions() const { return sessions_; }
    int peak_live() const { return peak_live_; }
    uint64_t prepared_qubits() const { return prepared_qubits_; }
    uint64_t read_release() const { return read_release_; }
    uint64_t feedback_reads() const { return feedback_reads_; }
    uint64_t frame_only_reads() const { return frame_only_reads_; }
    uint64_t qubit_step_area() const { return qubit_step_area_; }
    uint64_t retained_step_area() const { return retained_step_area_; }
    uint64_t leaked_qubits() const { return leaked_qubits_; }
    uint64_t lifetime_count() const { return lifetime_count_; }
    double lifetime_sum() const { return lifetime_sum_; }
    uint64_t parity_cx() const { return parity_cx_; }
    double parallel_readout_layers() const {
        return parallel_layer_shots_
            ? (static_cast<double>(parallel_layers_total_) / static_cast<double>(parallel_layer_shots_))
            : 0.0;
    }
    int max_parallel_batch() const { return max_parallel_batch_; }
    int causal_feedback_depth_max() const { return causal_fb_depth_max_; }
    double mean_causal_feedback_depth() const {
        return causal_fb_depth_shot_count_
            ? (causal_fb_depth_shot_sum_ / static_cast<double>(causal_fb_depth_shot_count_))
            : 0.0;
    }
    int max_qubit_lifetime_steps() const { return lifetime_max_; }
    double mean_qubit_lifetime_steps() const {
        return lifetime_count_ ? (lifetime_sum_ / static_cast<double>(lifetime_count_)) : 0.0;
    }
    double inter_step_p50_us() const {
        return detail::summarize_ns_as_us(
            inter_step_samples_, inter_step_count_, inter_step_sum_ns_, inter_step_max_ns_).p50;
    }
    double inter_step_p99_us() const {
        return detail::summarize_ns_as_us(
            inter_step_samples_, inter_step_count_, inter_step_sum_ns_, inter_step_max_ns_).p99;
    }
    double post_shot_p50_us() const {
        return detail::summarize_ns_as_us(
            post_shot_samples_, post_shot_count_, post_shot_sum_ns_, post_shot_max_ns_).p50;
    }
    uint64_t inter_step_count() const { return inter_step_count_; }

    void write_json(std::ostream& out) const {
        const auto all_us = detail::summarize_ns_as_us(
            all_step_samples_, all_step_count_, all_step_sum_ns_, all_step_max_ns_);
        const auto inter_us = detail::summarize_ns_as_us(
            inter_step_samples_, inter_step_count_, inter_step_sum_ns_, inter_step_max_ns_);
        const auto fb_us = detail::summarize_ns_as_us(
            fb_step_samples_, fb_step_count_, fb_step_sum_ns_, fb_step_max_ns_);
        const auto post_us = detail::summarize_ns_as_us(
            post_shot_samples_, post_shot_count_, post_shot_sum_ns_, post_shot_max_ns_);
        const auto life = detail::summarize_ints(
            lifetime_samples_, lifetime_count_, lifetime_sum_, lifetime_max_);

        out << "{\"schema\":1,\"backend\":\"" << backend_name_ << "\""
            << ",\"sessions\":" << sessions_
            << ",\"peak_live\":" << peak_live_
            << ",\"prepared_qubits\":" << prepared_qubits_
            << ",\"read_release\":" << read_release_
            << ",\"feedback_reads\":" << feedback_reads_
            << ",\"frame_only_reads\":" << frame_only_reads_
            << ",\"basis_h\":" << basis_h_
            << ",\"basis_s\":" << basis_s_
            << ",\"parity_cx\":" << parity_cx_
            << ",\"qubit_step_area\":" << qubit_step_area_
            << ",\"retained_step_area\":" << retained_step_area_
            << ",\"leaked_qubits\":" << leaked_qubits_
            << ",\"causal_feedback_depth_max\":" << causal_fb_depth_max_
            << ",\"causal_feedback_depth_mean\":" << std::fixed << std::setprecision(3) << mean_causal_feedback_depth()
            << ",\"parallel_readout_layers\":" << parallel_readout_layers()
            << ",\"max_parallel_batch\":" << max_parallel_batch_
            << ",\"qubit_lifetime_steps\":";
        detail::write_dist_json(out, life, false);
        if (batch_rounds_total_ > 0 && round_life_count_ > 0) {
            const auto rlife = detail::summarize_ints(
                round_life_samples_, round_life_count_, round_life_sum_, round_life_max_);
            out << ",\"qubit_lifetime_rounds\":";
            detail::write_dist_json(out, rlife, false);
        }
        out << ",\"offline_compile_ms\":" << std::fixed << std::setprecision(3)
            << offline_compile_ms_
            << ",\"backend_sim_ms\":" << (backend_sim_ns_ / 1e6)
            << ",\"in_shot_all_step_ctrl_us\":";
        detail::write_dist_json(out, all_us, true);
        out << ",\"inter_step_ctrl_us\":";
        detail::write_dist_json(out, inter_us, true);
        out << ",\"feedback_step_ctrl_us\":";
        detail::write_dist_json(out, fb_us, true);
        out << ",\"post_shot_ctrl_us\":";
        detail::write_dist_json(out, post_us, true);
        out << "}";
    }

    void report_line(std::ostream& out) const {
        out << "Latency profile: ";
        write_json(out);
        out << "\n";
    }
};
