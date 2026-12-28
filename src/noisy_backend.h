// noisy_backend.h — Modular Monte Carlo Pauli/Kraus noisy LiveBackend,
// feedback blast-radius profiler, and staged PBC-native mitigation (Session 5).
//
// Strictly behind LiveBackend: leaves the zero-noise compiler and SIMD CPU
// statevector completely untouched.
#pragma once

#include "hw_profile.h"
#include "live_backend.h"
#include "pbc_compiler.h"
#include "statevector.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct NoiseConfig {
    double eps_1q = 0.0;
    double eps_2q = 0.0;
    double eps_ro = 0.0;
    double t1_us = 0.0;          // 0 = infinite
    double t2_us = 0.0;          // 0 = infinite
    double t_prep_us = 0.0;
    double t_1q_us = 0.0;
    double t_2q_us = 0.0;
    double t_ro_us = 0.0;
    double t_link_us = 0.0;
    double noise_scale = 1.0;
    double idle_scale = 1.0;
    bool enable_1q = true;
    bool enable_2q = true;
    bool enable_ro = true;
    bool enable_idle = true;
    uint64_t seed = 12345;

    // Single-step fault injection (for blast-radius profiling)
    int force_flip_step = -1;
    bool pure_fault_injection = false;

    // Stage B: selective repeat verification on high-sensitivity feedback steps
    // (majority-vote of 3 reads: e -> 3*e^2 - 2*e^3, idle time += 2*t_ro_us).
    std::vector<int> protect_steps;

    // Stage C: exact local depolarizing PEC inverse on 1q/2q gates.
    bool pec_enabled = false;

    static NoiseConfig noiseless(uint64_t seed = 12345) {
        NoiseConfig c;
        c.seed = seed;
        return c;
    }

    static NoiseConfig helios(uint64_t seed = 12345) {
        NoiseConfig c;
        c.eps_2q = 0.002;
        c.eps_1q = 5.0e-5;
        c.eps_ro = 0.0018;
        c.t1_us = 0.0;
        c.t2_us = 2.0e6;
        c.t_prep_us = 0.0;
        c.t_1q_us = 10.0;
        c.t_2q_us = 200.0;
        c.t_ro_us = 300.0;
        c.t_link_us = 10.0;
        c.seed = seed;
        return c;
    }

    static NoiseConfig from_device_profile(const hw::DeviceProfile& p, uint64_t seed = 12345) {
        NoiseConfig c;
        c.eps_1q = p.default_err_1q;
        c.eps_2q = p.default_err_2q;
        c.eps_ro = p.default_err_ro;
        c.t1_us = p.default_t1_us;
        c.t2_us = p.default_t2_us;
        c.t_prep_us = p.t_prep_us;
        c.t_1q_us = p.t_1q_us;
        c.t_2q_us = p.default_t_2q_us;
        c.t_ro_us = p.default_t_ro_us;
        c.t_link_us = p.t_link_us;
        c.seed = seed;
        return c;
    }

    bool is_protected(int step_idx) const {
        for (int s : protect_steps) if (s == step_idx) return true;
        return false;
    }
};

struct ReadStepSig {
    int width = 0;
    int pivot = 0;
    uint64_t h = 0;
    uint64_t sh = 0;
    uint64_t controls = 0;
    bool gates_feedback = false;
};

class NoisyLiveBackend final : public LiveBackend {
    NoiseConfig cfg_;
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> u01_{0.0, 1.0};

    std::vector<Statevector::Complex> amps_;
    std::vector<Statevector::Complex> scratch_;
    int width_ = 0;
    int step_idx_ = 0;
    double shot_pec_weight_ = 1.0;
    bool in_shot_ = false;

    bool record_trace_ = false;
    bool trace_done_ = false;
    bool in_batch_ = false;
    int batch_reads_in_round_ = 0;
    double batch_gate_us_ = 0.0;
    double batch_extra_ro_us_ = 0.0;
    std::vector<ReadStepSig> first_shot_trace_;

    // Aggregated counters
    uint64_t sessions_ = 0;
    int peak_live_ = 0;
    uint64_t g1q_ = 0;
    uint64_t cx_ = 0;
    uint64_t reads_ = 0;
    uint64_t fb_reads_ = 0;
    uint64_t frame_reads_ = 0;
    uint64_t depol_1q_hits_ = 0;
    uint64_t depol_2q_hits_ = 0;
    uint64_t t1_hits_ = 0;
    uint64_t t2_hits_ = 0;
    uint64_t noisy_flips_ = 0;
    uint64_t proj_faults_ = 0;
    uint64_t protected_reads_ = 0;
    double sum_abs_pec_w_ = 0.0;
    std::vector<double> shot_pec_weights_;

    inline void apply_pauli_1q(int q, int p) {
        // p: 1=X, 2=Y, 3=Z
        const size_t dim = amps_.size();
        const size_t m = size_t(1) << q;
        if (p == 1) {
            for (size_t i = 0; i < dim; ++i) {
                if ((i & m) == 0) std::swap(amps_[i], amps_[i | m]);
            }
        } else if (p == 2) {
            for (size_t i = 0; i < dim; ++i) {
                if ((i & m) == 0) {
                    const auto a = amps_[i];
                    const auto b = amps_[i | m];
                    amps_[i] = {b.imag(), -b.real()};     // -i b
                    amps_[i | m] = {-a.imag(), a.real()}; // +i a
                }
            }
        } else if (p == 3) {
            for (size_t i = 0; i < dim; ++i) {
                if (i & m) amps_[i] = -amps_[i];
            }
        }
    }

    inline void apply_s(int q) {
        const size_t dim = amps_.size();
        const size_t m = size_t(1) << q;
        for (size_t i = 0; i < dim; ++i) {
            if (i & m) {
                const auto a = amps_[i];
                amps_[i] = {-a.imag(), a.real()};
            }
        }
    }

    inline void apply_h(int q) {
        constexpr double INV_S2 = 0.7071067811865475244;
        const size_t dim = amps_.size();
        const size_t m = size_t(1) << q;
        for (size_t i = 0; i < dim; ++i) {
            if ((i & m) == 0) {
                const auto a = amps_[i];
                const auto b = amps_[i | m];
                amps_[i] = (a + b) * INV_S2;
                amps_[i | m] = (a - b) * INV_S2;
            }
        }
    }

    inline void apply_cx(int c, int t) {
        const size_t dim = amps_.size();
        const size_t cm = size_t(1) << c;
        const size_t tm = size_t(1) << t;
        for (size_t i = 0; i < dim; ++i) {
            if ((i & cm) && !(i & tm)) std::swap(amps_[i], amps_[i | tm]);
        }
    }

    inline void apply_depol_1q(int q, double p) {
        if (!(p > 0.0)) return;
        const double pc = std::min(p, 0.74);
        if (u01_(rng_) < pc) {
            const int pauli = 1 + static_cast<int>(rng_() % 3ULL);
            apply_pauli_1q(q, pauli);
            ++depol_1q_hits_;
        }
        if (cfg_.pec_enabled) {
            const double gamma = (1.0 + (2.0 / 3.0) * pc) / (1.0 - (4.0 / 3.0) * pc);
            const double prob_i = (1.0 - pc / 3.0) / (1.0 + (2.0 / 3.0) * pc);
            if (u01_(rng_) >= prob_i) {
                const int pauli = 1 + static_cast<int>(rng_() % 3ULL);
                apply_pauli_1q(q, pauli);
                shot_pec_weight_ *= -gamma;
            } else {
                shot_pec_weight_ *= gamma;
            }
        }
    }

    inline void apply_depol_2q(int c, int t, double p) {
        if (!(p > 0.0)) return;
        const double pc = std::min(p, 0.90);
        if (u01_(rng_) < pc) {
            const int code = 1 + static_cast<int>(rng_() % 15ULL);
            if (code & 3) apply_pauli_1q(c, code & 3);
            if (code >> 2) apply_pauli_1q(t, code >> 2);
            ++depol_2q_hits_;
        }
        if (cfg_.pec_enabled) {
            const double gamma = (1.0 + (14.0 / 15.0) * pc) / (1.0 - (16.0 / 15.0) * pc);
            const double prob_ii = (1.0 - pc / 15.0) / (1.0 + (14.0 / 15.0) * pc);
            if (u01_(rng_) >= prob_ii) {
                const int code = 1 + static_cast<int>(rng_() % 15ULL);
                if (code & 3) apply_pauli_1q(c, code & 3);
                if (code >> 2) apply_pauli_1q(t, code >> 2);
                shot_pec_weight_ *= -gamma;
            } else {
                shot_pec_weight_ *= gamma;
            }
        }
    }

    inline void apply_t1_damping(int q, double gamma) {
        if (!(gamma > 0.0)) return;
        const size_t dim = amps_.size();
        const size_t m = size_t(1) << q;
        double p1 = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            if (i & m) p1 += std::norm(amps_[i]);
        }
        const double p_jump = gamma * p1;
        if (u01_(rng_) < p_jump && p1 > 1e-18) {
            const double inv = 1.0 / std::sqrt(p1);
            for (size_t i = 0; i < dim; ++i) {
                if ((i & m) == 0) {
                    amps_[i] = amps_[i | m] * inv;
                    amps_[i | m] = {0.0, 0.0};
                }
            }
            ++t1_hits_;
        } else {
            const double k1 = std::sqrt(std::max(0.0, 1.0 - gamma));
            const double norm_sq = std::max(1e-18, 1.0 - p_jump);
            const double inv = 1.0 / std::sqrt(norm_sq);
            for (size_t i = 0; i < dim; ++i) {
                amps_[i] *= ((i & m) ? (k1 * inv) : inv);
            }
        }
    }

    double prob0(int q) const {
        const size_t dim = amps_.size();
        const size_t m = size_t(1) << q;
        double p0 = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            if ((i & m) == 0) p0 += std::norm(amps_[i]);
        }
        return std::clamp(p0, 0.0, 1.0);
    }

public:
    explicit NoisyLiveBackend(NoiseConfig cfg) : cfg_(std::move(cfg)), rng_(cfg_.seed) {}

    void set_config(NoiseConfig cfg) {
        cfg_ = std::move(cfg);
        rng_.seed(cfg_.seed);
    }
    const NoiseConfig& config() const { return cfg_; }
    void set_record_trace(bool en) {
        record_trace_ = en;
        trace_done_ = false;
        first_shot_trace_.clear();
    }
    const std::vector<ReadStepSig>& first_shot_trace() const { return first_shot_trace_; }
    const std::vector<double>& shot_pec_weights() const { return shot_pec_weights_; }

    int max_live_qubits() const override { return 26; }

    void begin_shot() override {
        amps_.assign(1, {1.0, 0.0});
        width_ = 0;
        step_idx_ = 0;
        shot_pec_weight_ = 1.0;
        in_shot_ = true;
        in_batch_ = false;
        batch_reads_in_round_ = 0;
        batch_gate_us_ = 0.0;
        batch_extra_ro_us_ = 0.0;
        ++sessions_;
    }

    void begin_batch_round() override {
        in_batch_ = true;
        batch_reads_in_round_ = 0;
        batch_gate_us_ = 0.0;
        batch_extra_ro_us_ = 0.0;
    }

    void end_batch_round() override {
        if (!in_batch_) return;
        in_batch_ = false;
        const bool apply_phys_noise = !cfg_.pure_fault_injection;
        if (batch_reads_in_round_ > 0 && apply_phys_noise && cfg_.enable_idle && width_ > 0 &&
            (cfg_.t1_us > 0.0 || cfg_.t2_us > 0.0)) {
            const double dt = cfg_.idle_scale *
                (batch_gate_us_ + cfg_.t_ro_us + cfg_.t_link_us + batch_extra_ro_us_);
            if (dt > 0.0) {
                const double inv_t1 = (cfg_.t1_us > 0.0) ? (1.0 / cfg_.t1_us) : 0.0;
                const double inv_t2 = (cfg_.t2_us > 0.0) ? (1.0 / cfg_.t2_us) : 0.0;
                const double inv_tphi = std::max(0.0, inv_t2 - 0.5 * inv_t1);
                const double gamma1 = (inv_t1 > 0.0) ? (1.0 - std::exp(-dt * inv_t1)) : 0.0;
                const double pz = (inv_tphi > 0.0) ? (0.5 * (1.0 - std::exp(-dt * inv_tphi))) : 0.0;
                for (int q = 0; q < width_; ++q) {
                    if (gamma1 > 0.0) apply_t1_damping(q, gamma1);
                    if (pz > 0.0 && u01_(rng_) < pz) {
                        apply_pauli_1q(q, 3);
                        ++t2_hits_;
                    }
                }
            }
        }
        batch_reads_in_round_ = 0;
        batch_gate_us_ = 0.0;
        batch_extra_ro_us_ = 0.0;
    }

    void prepare(const MagicBlock& b) override {
        if (b.first != width_ || b.size != gadget_size(b.kind) || width_ + b.size > 26)
            throw std::logic_error("noisy-backend: invalid magic block");
        Statevector res(b.size);
        prepare_magic_block(res, {b.kind, 0, b.size, b.angle});
        const size_t old_dim = amps_.size();
        const size_t bdim = res.amps.size();
        scratch_.resize(old_dim * bdim);
        sv_tensor_magic_block(amps_.data(), old_dim, res.amps.data(), bdim, scratch_.data(), 1);
        amps_.swap(scratch_);
        width_ += b.size;
        peak_live_ = std::max(peak_live_, width_);
    }

    int measure_release(const LiveRead& r) override {
        if (width_ != r.width || r.pivot < 0 || r.pivot >= width_ ||
            (r.h & r.sh) || (width_ < 64 && ((r.h | r.sh | r.controls) >> width_)) ||
            ((r.controls >> r.pivot) & 1ULL))
            throw std::logic_error("noisy-backend: invalid read");

        if (record_trace_ && !trace_done_) {
            first_shot_trace_.push_back({r.width, r.pivot, r.h, r.sh, r.controls, r.gates_feedback});
        }

        const bool apply_phys_noise = !cfg_.pure_fault_injection;
        const double p1 = (apply_phys_noise && cfg_.enable_1q) ? (cfg_.eps_1q * cfg_.noise_scale) : 0.0;
        const double p2 = (apply_phys_noise && cfg_.enable_2q) ? (cfg_.eps_2q * cfg_.noise_scale) : 0.0;

        int n_1q = 0;
        for (int q = 0; q < width_; ++q) {
            if ((r.sh >> q) & 1ULL) {
                apply_s(q);
                apply_depol_1q(q, p1);
                apply_h(q);
                apply_depol_1q(q, p1);
                n_1q += 2;
            } else if ((r.h >> q) & 1ULL) {
                apply_h(q);
                apply_depol_1q(q, p1);
                ++n_1q;
            }
        }
        g1q_ += static_cast<uint64_t>(n_1q);

        int n_cx = 0;
        for (int q = 0; q < width_; ++q) {
            if ((r.controls >> q) & 1ULL) {
                apply_cx(q, r.pivot);
                apply_depol_2q(q, r.pivot, p2);
                ++n_cx;
            }
        }
        cx_ += static_cast<uint64_t>(n_cx);

        const double p0 = prob0(r.pivot);
        int bit = r.reverse_draw ? (r.uniform < 1.0 - p0) : (r.uniform >= p0);
        double weight = bit ? (1.0 - p0) : p0;
        if (!(weight > 1e-15)) {
            bit ^= 1;
            weight = bit ? (1.0 - p0) : p0;
            ++proj_faults_;
        }
        const size_t mask = size_t(1) << r.pivot;
        scratch_.resize(amps_.size() / 2);
        const double inv = 1.0 / std::sqrt(std::max(1e-30, weight));
        for (size_t i = 0; i < scratch_.size(); ++i) {
            const size_t lo = i & (mask - 1);
            scratch_[i] = amps_[2 * (i - lo) + lo + static_cast<size_t>(bit) * mask] * inv;
        }
        amps_.swap(scratch_);
        --width_;

        const bool is_prot = cfg_.is_protected(step_idx_);
        if (is_prot) ++protected_reads_;

        // Idle T1 amplitude damping & pure Tphi dephasing on surviving live qubits
        if (in_batch_) {
            ++batch_reads_in_round_;
            batch_gate_us_ += (n_1q > 0 ? cfg_.t_1q_us : 0.0) +
                              static_cast<double>(n_cx) * cfg_.t_2q_us;
            if (is_prot) batch_extra_ro_us_ = std::max(batch_extra_ro_us_, 2.0 * cfg_.t_ro_us);
        } else if (apply_phys_noise && cfg_.enable_idle && width_ > 0 &&
            (cfg_.t1_us > 0.0 || cfg_.t2_us > 0.0)) {
            const double dt = cfg_.idle_scale *
                ((n_1q > 0 ? cfg_.t_1q_us : 0.0) +
                 static_cast<double>(n_cx) * cfg_.t_2q_us +
                 cfg_.t_ro_us +
                 cfg_.t_link_us +
                 (is_prot ? 2.0 * cfg_.t_ro_us : 0.0));
            if (dt > 0.0) {
                const double inv_t1 = (cfg_.t1_us > 0.0) ? (1.0 / cfg_.t1_us) : 0.0;
                const double inv_t2 = (cfg_.t2_us > 0.0) ? (1.0 / cfg_.t2_us) : 0.0;
                const double inv_tphi = std::max(0.0, inv_t2 - 0.5 * inv_t1);
                const double gamma1 = (inv_t1 > 0.0) ? (1.0 - std::exp(-dt * inv_t1)) : 0.0;
                const double pz = (inv_tphi > 0.0) ? (0.5 * (1.0 - std::exp(-dt * inv_tphi))) : 0.0;
                for (int q = 0; q < width_; ++q) {
                    if (gamma1 > 0.0) apply_t1_damping(q, gamma1);
                    if (pz > 0.0 && u01_(rng_) < pz) {
                        apply_pauli_1q(q, 3);
                        ++t2_hits_;
                    }
                }
            }
        }

        // Physical MCMR bit-flip fed back directly into the live classical controller
        int reported = bit;
        if (cfg_.force_flip_step == step_idx_) {
            reported ^= 1;
            ++noisy_flips_;
        } else if (apply_phys_noise && cfg_.enable_ro) {
            double er = std::clamp(cfg_.eps_ro * cfg_.noise_scale, 0.0, 0.49);
            if (is_prot) er = 3.0 * er * er - 2.0 * er * er * er;
            if (er > 0.0 && u01_(rng_) < er) {
                reported ^= 1;
                ++noisy_flips_;
            }
        }

        ++reads_;
        if (r.gates_feedback) ++fb_reads_;
        else ++frame_reads_;
        ++step_idx_;
        return reported;
    }

    void end_shot() noexcept override {
        if (in_shot_) {
            shot_pec_weights_.push_back(shot_pec_weight_);
            sum_abs_pec_w_ += std::fabs(shot_pec_weight_);
            in_shot_ = false;
            if (record_trace_ && !trace_done_) trace_done_ = true;
        }
        amps_.clear();
        width_ = 0;
    }

    uint64_t sessions() const { return sessions_; }
    int peak_live() const { return peak_live_; }
    uint64_t reads() const { return reads_; }
    uint64_t fb_reads() const { return fb_reads_; }
    uint64_t frame_reads() const { return frame_reads_; }
    uint64_t depol_1q_hits() const { return depol_1q_hits_; }
    uint64_t depol_2q_hits() const { return depol_2q_hits_; }
    uint64_t t1_hits() const { return t1_hits_; }
    uint64_t t2_hits() const { return t2_hits_; }
    uint64_t noisy_flips() const { return noisy_flips_; }
    uint64_t proj_faults() const { return proj_faults_; }
    double mean_abs_pec_weight() const {
        return sessions_ ? (sum_abs_pec_w_ / static_cast<double>(sessions_)) : 1.0;
    }

    void print_summary(std::ostream& out) const {
        out << "\n=== Noisy Trajectory Backend ===\n"
            << "Sessions: " << sessions_ << "  Peak live: " << peak_live_
            << "  Reads: " << reads_ << " (fb=" << fb_reads_ << ", frame=" << frame_reads_
            << ", protected=" << protected_reads_ << ")\n"
            << "Faults: 1q=" << depol_1q_hits_ << "  2q=" << depol_2q_hits_
            << "  T1=" << t1_hits_ << "  T2=" << t2_hits_
            << "  MCMR_flips=" << noisy_flips_
            << "  proj_faults=" << proj_faults_ << "\n";
        if (cfg_.pec_enabled) {
            out << "PEC mean |weight|: " << std::fixed << std::setprecision(4)
                << mean_abs_pec_weight() << "\n";
        }
    }

    void write_json(std::ostream& out) const {
        out << std::fixed
            << "{\"sessions\":" << sessions_
            << ",\"peak_live\":" << peak_live_
            << ",\"g1q\":" << g1q_
            << ",\"cx\":" << cx_
            << ",\"reads\":" << reads_
            << ",\"fb_reads\":" << fb_reads_
            << ",\"frame_reads\":" << frame_reads_
            << ",\"protected_reads\":" << protected_reads_
            << ",\"depol_1q_hits\":" << depol_1q_hits_
            << ",\"depol_2q_hits\":" << depol_2q_hits_
            << ",\"t1_hits\":" << t1_hits_
            << ",\"t2_hits\":" << t2_hits_
            << ",\"noisy_flips\":" << noisy_flips_
            << ",\"proj_faults\":" << proj_faults_
            << ",\"eps_1q\":" << std::setprecision(6) << cfg_.eps_1q
            << ",\"eps_2q\":" << cfg_.eps_2q
            << ",\"eps_ro\":" << cfg_.eps_ro
            << ",\"t1_us\":" << std::setprecision(2) << cfg_.t1_us
            << ",\"t2_us\":" << cfg_.t2_us
            << ",\"pec_enabled\":" << (cfg_.pec_enabled ? "true" : "false")
            << ",\"mean_abs_pec_weight\":" << std::setprecision(5) << mean_abs_pec_weight()
            << "}";
    }
};

// ---------------------------------------------------------------------------
// Stage A: Zero-overhead frame-only readout error mitigation (REM)
// ---------------------------------------------------------------------------
struct RemResult {
    double noisy_exp_z = 0.0;
    double mitigated_exp_z = 0.0;
    int active_frame_reads = 0;
    double scale_factor = 1.0;
    double variance_inflation = 1.0;
};

inline RemResult stage_a_rem_exp_z(double noisy_exp_z, double eps_ro, int active_frame_reads) {
    RemResult r;
    r.noisy_exp_z = noisy_exp_z;
    r.active_frame_reads = std::max(0, active_frame_reads);
    const double er = std::clamp(eps_ro, 0.0, 0.49);
    const double denom = std::pow(1.0 - 2.0 * er, r.active_frame_reads);
    r.scale_factor = (denom > 1e-12) ? (1.0 / denom) : 1.0;
    r.mitigated_exp_z = noisy_exp_z * r.scale_factor;
    r.variance_inflation = r.scale_factor * r.scale_factor;
    return r;
}

inline double mean_exp_z_from_bits(const std::vector<int>& bits, double* stderr_out = nullptr) {
    if (bits.empty()) {
        if (stderr_out) *stderr_out = 0.0;
        return 0.0;
    }
    const double n = static_cast<double>(bits.size());
    double s = 0.0;
    for (int b : bits) s += (b ? -1.0 : 1.0);
    const double mean = s / n;
    if (stderr_out) {
        const double var = std::max(0.0, 1.0 - mean * mean);
        *stderr_out = std::sqrt(var / n);
    }
    return mean;
}

struct PecResult {
    double exp_z = 0.0;
    double stderr_est = 0.0;
    double mean_abs_weight = 1.0;
};

inline PecResult compute_pec_exp_z(const std::vector<int>& bits,
                                   const std::vector<double>& weights) {
    PecResult r;
    const size_t n = std::min(bits.size(), weights.size());
    if (n == 0) return r;
    double s = 0.0, s2 = 0.0, sw = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double val = weights[i] * (bits[i] ? -1.0 : 1.0);
        s += val;
        s2 += val * val;
        sw += std::fabs(weights[i]);
    }
    const double dn = static_cast<double>(n);
    r.exp_z = s / dn;
    const double var = (n > 1) ? std::max(0.0, (s2 - dn * r.exp_z * r.exp_z) / (dn - 1.0)) : 0.0;
    r.stderr_est = std::sqrt(var / dn);
    r.mean_abs_weight = sw / dn;
    return r;
}

// ---------------------------------------------------------------------------
// Feedback Blast-Radius Profiler
// ---------------------------------------------------------------------------
struct BlastStepEntry {
    int step = 0;
    bool is_feedback = false;
    double obs_bias = 0.0;
    int frame_div = 0;
    bool flips_output = false;
};

struct BlastRadiusReport {
    double ideal_exp_z = 0.0;
    int n_steps = 0;
    int n_feedback = 0;
    int n_frame_only = 0;
    int active_frame_reads = 0;
    double fb_mean_bias = 0.0;
    double fb_max_bias = 0.0;
    double frame_mean_bias = 0.0;
    double frame_max_bias = 0.0;
    double fb_mean_div = 0.0;
    int fb_max_div = 0;
    int frame_max_div = 0;
    std::vector<BlastStepEntry> entries;
    std::vector<int> top_k_feedback;

    void print_table(std::ostream& out, int show_top = 8) const {
        out << "\n=== Feedback Blast-Radius Profile (" << n_steps << " steps: "
            << n_feedback << " feedback, " << n_frame_only << " frame-only, "
            << active_frame_reads << " active frame-only) ===\n"
            << std::fixed
            << "Feedback reads:   mean|dZ|=" << std::setprecision(4) << fb_mean_bias
            << "  max|dZ|=" << fb_max_bias
            << "  mean_div=" << std::setprecision(2) << fb_mean_div
            << "  max_div=" << fb_max_div << "\n"
            << "Frame-only reads: mean|dZ|=" << std::setprecision(4) << frame_mean_bias
            << "  max|dZ|=" << frame_max_bias
            << "  max_div=" << frame_max_div << "\n";
        if (!top_k_feedback.empty()) {
            out << "Top-" << std::min<int>(show_top, static_cast<int>(top_k_feedback.size()))
                << " feedback steps:";
            for (int i = 0; i < std::min<int>(show_top, static_cast<int>(top_k_feedback.size())); ++i)
                out << " " << top_k_feedback[static_cast<size_t>(i)];
            out << "\n";
        }
    }

    void write_json(std::ostream& out) const {
        out << std::fixed
            << "{\"ideal_exp_z\":" << std::setprecision(6) << ideal_exp_z
            << ",\"n_steps\":" << n_steps
            << ",\"n_feedback\":" << n_feedback
            << ",\"n_frame_only\":" << n_frame_only
            << ",\"active_frame_reads\":" << active_frame_reads
            << ",\"fb_mean_bias\":" << fb_mean_bias
            << ",\"fb_max_bias\":" << fb_max_bias
            << ",\"frame_mean_bias\":" << frame_mean_bias
            << ",\"frame_max_bias\":" << frame_max_bias
            << ",\"fb_mean_div\":" << std::setprecision(3) << fb_mean_div
            << ",\"fb_max_div\":" << fb_max_div
            << ",\"frame_max_div\":" << frame_max_div
            << ",\"top_k_feedback\":[";
        for (size_t i = 0; i < top_k_feedback.size(); ++i) {
            if (i) out << ",";
            out << top_k_feedback[i];
        }
        out << "],\"steps\":[";
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (i) out << ",";
            out << "{\"step\":" << e.step
                << ",\"is_feedback\":" << (e.is_feedback ? "true" : "false")
                << ",\"obs_bias\":" << std::setprecision(6) << e.obs_bias
                << ",\"frame_div\":" << e.frame_div
                << ",\"flips_output\":" << (e.flips_output ? "true" : "false") << "}";
        }
        out << "]}";
    }
};

inline BlastRadiusReport run_blast_radius_profile(const std::string& dir,
                                                  const std::string& circuit,
                                                  const MsiResult* prebuilt,
                                                  int shots,
                                                  unsigned seed,
                                                  int rus_cap = 20,
                                                  int top_k = 3) {
    BlastRadiusReport rep;
    const int nsh = std::max(1, shots);
    NoiseConfig base_cfg = NoiseConfig::noiseless(seed ? seed : 1);
    base_cfg.pure_fault_injection = true;
    NoisyLiveBackend base_be(base_cfg);
    base_be.set_record_trace(true);
    const PbcResult r0 = run_pbc_mbqc_prebuilt(
        dir, circuit, "msi_br", "out_br", "res_br",
        nsh, 0, false, -1, seed, 1, false, rus_cap, SvMode::Compressed, prebuilt, &base_be);
    rep.ideal_exp_z = mean_exp_z_from_bits(r0.shot_first_bit);
    const auto& tr0 = base_be.first_shot_trace();
    rep.n_steps = static_cast<int>(tr0.size());
    const int bit0_ref = r0.shot_first_bit.empty() ? 0 : r0.shot_first_bit[0];

    std::vector<int> fb_candidates;
    for (int k = 0; k < rep.n_steps; ++k) {
        NoiseConfig fcfg = base_cfg;
        fcfg.force_flip_step = k;
        NoisyLiveBackend fbe(fcfg);
        fbe.set_record_trace(true);
        const PbcResult rk = run_pbc_mbqc_prebuilt(
            dir, circuit, "msi_br", "out_br", "res_br",
            nsh, 0, false, -1, seed, 1, false, rus_cap, SvMode::Compressed, prebuilt, &fbe);
        const double ez = mean_exp_z_from_bits(rk.shot_first_bit);
        const auto& trk = fbe.first_shot_trace();
        int div = 0;
        const int lim = std::min(static_cast<int>(tr0.size()), static_cast<int>(trk.size()));
        for (int j = k + 1; j < lim; ++j) {
            if (tr0[static_cast<size_t>(j)].h != trk[static_cast<size_t>(j)].h ||
                tr0[static_cast<size_t>(j)].sh != trk[static_cast<size_t>(j)].sh ||
                tr0[static_cast<size_t>(j)].controls != trk[static_cast<size_t>(j)].controls) {
                ++div;
            }
        }
        const int bit0_k = rk.shot_first_bit.empty() ? 0 : rk.shot_first_bit[0];
        const bool flips_out = (bit0_k != bit0_ref);
        const bool is_fb = tr0[static_cast<size_t>(k)].gates_feedback;
        const double bias = std::fabs(ez - rep.ideal_exp_z);
        rep.entries.push_back({k, is_fb, bias, div, flips_out});
        if (is_fb) {
            ++rep.n_feedback;
            rep.fb_mean_bias += bias;
            rep.fb_max_bias = std::max(rep.fb_max_bias, bias);
            rep.fb_mean_div += static_cast<double>(div);
            rep.fb_max_div = std::max(rep.fb_max_div, div);
            fb_candidates.push_back(k);
        } else {
            ++rep.n_frame_only;
            rep.frame_mean_bias += bias;
            rep.frame_max_bias = std::max(rep.frame_max_bias, bias);
            rep.frame_max_div = std::max(rep.frame_max_div, div);
            if (flips_out) ++rep.active_frame_reads;
        }
    }
    if (rep.n_feedback > 0) {
        rep.fb_mean_bias /= static_cast<double>(rep.n_feedback);
        rep.fb_mean_div /= static_cast<double>(rep.n_feedback);
    }
    if (rep.n_frame_only > 0) {
        rep.frame_mean_bias /= static_cast<double>(rep.n_frame_only);
    }
    std::sort(fb_candidates.begin(), fb_candidates.end(), [&](int a, int b) {
        const auto& ea = rep.entries[static_cast<size_t>(a)];
        const auto& eb = rep.entries[static_cast<size_t>(b)];
        if (std::fabs(ea.obs_bias - eb.obs_bias) > 1e-12) return ea.obs_bias > eb.obs_bias;
        return ea.frame_div > eb.frame_div;
    });
    const int tk = std::min<int>(std::max(0, top_k), static_cast<int>(fb_candidates.size()));
    for (int i = 0; i < tk; ++i) rep.top_k_feedback.push_back(fb_candidates[static_cast<size_t>(i)]);
    return rep;
}

// ---------------------------------------------------------------------------
// Stage C: Idle ZNE (Richardson linear & quadratic extrapolation)
// ---------------------------------------------------------------------------
struct IdleZneResult {
    double e1 = 0.0, e2 = 0.0, e3 = 0.0;
    double se1 = 0.0, se2 = 0.0, se3 = 0.0;
    double linear = 0.0, linear_se = 0.0;
    double quadratic = 0.0, quadratic_se = 0.0;
};

inline IdleZneResult run_idle_zne(const std::string& dir,
                                  const std::string& circuit,
                                  const MsiResult* prebuilt,
                                  const NoiseConfig& base_cfg,
                                  int shots,
                                  unsigned seed,
                                  int rus_cap = 20) {
    IdleZneResult z;
    double es[3] = {}, ses[3] = {};
    for (int i = 0; i < 3; ++i) {
        NoiseConfig cfg = base_cfg;
        cfg.idle_scale = static_cast<double>(i + 1);
        cfg.seed = base_cfg.seed + static_cast<uint64_t>(i) * 10007ULL;
        NoisyLiveBackend be(cfg);
        const PbcResult r = run_pbc_mbqc_prebuilt(
            dir, circuit, "msi_zne", "out_zne", "res_zne",
            shots, 0, false, -1, seed + static_cast<unsigned>(i * 97), 1, false,
            rus_cap, SvMode::Compressed, prebuilt, &be);
        es[i] = mean_exp_z_from_bits(r.shot_first_bit, &ses[i]);
    }
    z.e1 = es[0]; z.e2 = es[1]; z.e3 = es[2];
    z.se1 = ses[0]; z.se2 = ses[1]; z.se3 = ses[2];
    z.linear = 2.0 * z.e1 - z.e2;
    z.linear_se = std::sqrt(4.0 * z.se1 * z.se1 + z.se2 * z.se2);
    z.quadratic = 3.0 * z.e1 - 3.0 * z.e2 + z.e3;
    z.quadratic_se = std::sqrt(9.0 * z.se1 * z.se1 + 9.0 * z.se2 * z.se2 + z.se3 * z.se3);
    return z;
}
