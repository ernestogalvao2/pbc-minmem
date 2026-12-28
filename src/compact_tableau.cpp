// compact_tableau.cpp — O((q_count + b_max)^2) factorized online inverse Clifford tableau.

#include "compact_tableau.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace pbc_compact {

namespace {

constexpr int COMPACT_SV_MAX_LIVE = 26;
constexpr int COMPACT_SV_F32_MAX_LIVE = 30;

inline void set_bit(uint64_t* arr, int bit) {
    arr[bit >> 6] |= (uint64_t(1) << (bit & 63));
}
inline void clear_bit(uint64_t* arr, int bit) {
    arr[bit >> 6] &= ~(uint64_t(1) << (bit & 63));
}
inline uint64_t get_bit(const uint64_t* arr, int bit) {
    return (arr[bit >> 6] >> (bit & 63)) & uint64_t(1);
}

inline int first_set_bit(const uint64_t* a, const uint64_t* b, int nw) {
    for (int w = 0; w < nw; ++w) {
        const uint64_t m = a[w] & b[w];
        if (m) return (w << 6) + __builtin_ctzll(m);
    }
    return -1;
}

inline void fill_full_free_mask(std::vector<uint64_t>& mask, int cap, int nw) {
    mask.assign(nw, ~uint64_t(0));
    const int rem = cap & 63;
    if (rem > 0 && nw > 0) {
        mask[nw - 1] = (uint64_t(1) << rem) - 1ULL;
    }
}

inline void fill_magic_block_amps(const MagicBlock& blk,
                                  std::array<Statevector::Complex, 8>& out,
                                  size_t& bdim) {
    constexpr double INV_S2 = 0.70710678118654752440;
    constexpr double HALF_INV_S2 = 0.35355339059327376220;
    switch (blk.kind) {
        case GadgetKind::T:
            bdim = 2;
            out[0] = {INV_S2, 0.0};
            out[1] = {0.5, 0.5};
            return;
        case GadgetKind::Tdg:
            bdim = 2;
            out[0] = {INV_S2, 0.0};
            out[1] = {0.5, -0.5};
            return;
        case GadgetKind::Rot:
            bdim = 2;
            out[0] = {INV_S2, 0.0};
            out[1] = {INV_S2 * std::cos(blk.angle), INV_S2 * std::sin(blk.angle)};
            return;
        case GadgetKind::CS:
            bdim = 4;
            out[0] = out[1] = out[2] = {0.5, 0.0};
            out[3] = {0.0, 0.5};
            return;
        case GadgetKind::CSdg:
            bdim = 4;
            out[0] = out[1] = out[2] = {0.5, 0.0};
            out[3] = {0.0, -0.5};
            return;
        case GadgetKind::CCZ:
            bdim = 8;
            for (int i = 0; i < 7; ++i) out[i] = {HALF_INV_S2, 0.0};
            out[7] = {-HALF_INV_S2, 0.0};
            return;
    }
    throw std::logic_error("fill_magic_block_amps: unknown GadgetKind");
}

// Identical heuristic scoring to pbc_compiler.cpp::eval_pivot_frame_weight.
inline double eval_pivot_frame_weight(int k,
                                      const std::vector<uint64_t>& post_lx,
                                      const std::vector<uint64_t>& post_lz,
                                      uint64_t live_sup,
                                      int horizon) {
    const uint64_t k_mask = uint64_t(1) << k;
    const uint64_t other_mask = live_sup & ~k_mask;
    const uint64_t inv_k = ~k_mask;
    double total_wt = 0.0;
    double active_cnt = 0.0;
    int deg[64] = {};
    const size_t ag = post_lx.size();
    for (size_t i = 0; i < ag; ++i) {
        uint64_t lx = post_lx[i];
        uint64_t lz = post_lz[i];
        if (other_mask && (lz & k_mask)) lz ^= other_mask;
        lx &= inv_k;
        lz &= inv_k;
        const uint64_t sup = lx | lz;
        if (sup) {
            total_wt += static_cast<double>(__builtin_popcountll(sup));
            active_cnt += 1.0;
            if (horizon >= 2) {
                uint64_t tmp = sup;
                while (tmp) {
                    const int b = __builtin_ctzll(tmp);
                    tmp &= tmp - 1;
                    ++deg[b];
                }
            }
        }
    }
    if (horizon <= 1) return total_wt;
    double pair_load = 0.0;
    for (int b = 0; b < 64; ++b) {
        if (deg[b] > 1) {
            const double d = static_cast<double>(deg[b]);
            pair_load += (horizon >= 3) ? (d * (d - 1.0) * 0.5) : d;
        }
    }
    return total_wt + 0.5 * active_cnt + (horizon >= 3 ? 0.05 : 0.15) * pair_load;
}

}  // namespace

// ── CompactPatternMeta::build ───────────────────────────────────────────────

CompactPatternMeta CompactPatternMeta::build(const MbqcPattern& pat, bool enable_prefix) {
    CompactPatternMeta meta;
    meta.pattern = &pat;
    meta.q_count = pat.q_count;
    meta.full_t = pat.t_count;
    meta.has_last_use = (static_cast<int>(pat.last_use.size()) == pat.q_count + pat.t_count);

    if (pat.magic_blocks.empty()) {
        meta.use_default_tdg = true;
        meta.blocks = blocks_from_tdg(pat.t_count, pat.tdg_indices);
    } else {
        meta.blocks = pat.magic_blocks;
    }

    meta.orig_magic_to_block.assign(std::max(0, pat.t_count), -1);
    int max_bs = 1;
    for (int bi = 0; bi < static_cast<int>(meta.blocks.size()); ++bi) {
        const auto& b = meta.blocks[bi];
        if (b.size > max_bs) max_bs = b.size;
        for (int u = 0; u < b.size; ++u) {
            const int j = b.first + u;
            if (j >= 0 && j < static_cast<int>(meta.orig_magic_to_block.size())) {
                meta.orig_magic_to_block[j] = bi;
            }
        }
    }
    meta.max_block_size = max_bs;

    if (enable_prefix && pat.q_count > 0) {
        const int cap = pat.q_count + std::max(4, max_bs);
        const int nw = (cap + 63) / 64;
        meta.prefix_cap = cap;
        meta.prefix_words = nw;
        meta.prefix_active_nw = 0;
        meta.prefix_active_wires.clear();
        meta.prefix_stab_mask.assign(nw, 0);
        fill_full_free_mask(meta.prefix_free_col_mask, cap, nw);
        meta.prefix_rx.assign(static_cast<size_t>(2) * cap * nw, 0);
        meta.prefix_rz.assign(static_cast<size_t>(2) * cap * nw, 0);
        meta.prefix_sign.assign(static_cast<size_t>(2) * cap, 0);

        std::vector<uint8_t> touched(pat.q_count, 0);
        auto ensure_prefix_wire = [&](int q) {
            if (touched[q]) return;
            touched[q] = 1;
            int col = -1;
            for (int w = 0; w < nw; ++w) {
                const uint64_t m = meta.prefix_free_col_mask[w];
                if (m) {
                    col = (w << 6) + __builtin_ctzll(m);
                    meta.prefix_free_col_mask[w] &= (m - 1);
                    if (w + 1 > meta.prefix_active_nw) meta.prefix_active_nw = w + 1;
                    break;
                }
            }
            set_bit(&meta.prefix_rx[static_cast<size_t>(2 * q) * nw], col);
            set_bit(&meta.prefix_rz[static_cast<size_t>(2 * q + 1) * nw], col);
            set_bit(meta.prefix_stab_mask.data(), col);
            meta.prefix_active_wires.push_back(q);
        };

        const int first_meas_pos = pat.measurements.empty()
                                       ? std::numeric_limits<int>::max()
                                       : pat.measurements[0].circuit_pos;
        const int n_gates = static_cast<int>(pat.gates.size());
        int gk = 0;
        while (gk < n_gates && pat.gates[gk].circuit_pos < first_meas_pos) {
            const auto& g = pat.gates[gk];
            if (g.op != 'h' && g.op != 's' && g.op != 'd' && g.op != 'c') break;
            if (g.a >= pat.q_count || (g.op == 'c' && g.b >= pat.q_count)) break;
            ++gk;
            ensure_prefix_wire(g.a);
            if (g.op == 'c') ensure_prefix_wire(g.b);
            const int anw = meta.prefix_active_nw;
            const size_t xa = static_cast<size_t>(2 * g.a) * nw;
            const size_t za = static_cast<size_t>(2 * g.a + 1) * nw;
            switch (g.op) {
                case 'h':
                    for (int w = 0; w < anw; ++w) {
                        std::swap(meta.prefix_rx[xa + w], meta.prefix_rx[za + w]);
                        std::swap(meta.prefix_rz[xa + w], meta.prefix_rz[za + w]);
                    }
                    std::swap(meta.prefix_sign[2 * g.a], meta.prefix_sign[2 * g.a + 1]);
                    break;
                case 's':
                    row_mul_into(&meta.prefix_rx[xa], &meta.prefix_rz[xa], meta.prefix_sign[2 * g.a],
                                 &meta.prefix_rx[za], &meta.prefix_rz[za], meta.prefix_sign[2 * g.a + 1],
                                 anw, 3);
                    break;
                case 'd':
                    row_mul_into(&meta.prefix_rx[xa], &meta.prefix_rz[xa], meta.prefix_sign[2 * g.a],
                                 &meta.prefix_rx[za], &meta.prefix_rz[za], meta.prefix_sign[2 * g.a + 1],
                                 anw, 1);
                    break;
                case 'c': {
                    const size_t xt = static_cast<size_t>(2 * g.b) * nw;
                    const size_t zt = static_cast<size_t>(2 * g.b + 1) * nw;
                    row_mul_into(&meta.prefix_rx[xa], &meta.prefix_rz[xa], meta.prefix_sign[2 * g.a],
                                 &meta.prefix_rx[xt], &meta.prefix_rz[xt], meta.prefix_sign[2 * g.b],
                                 anw, 0);
                    row_mul_into(&meta.prefix_rx[zt], &meta.prefix_rz[zt], meta.prefix_sign[2 * g.b + 1],
                                 &meta.prefix_rx[za], &meta.prefix_rz[za], meta.prefix_sign[2 * g.a + 1],
                                 anw, 0);
                    break;
                }
            }
        }
        meta.prefix_gate_end = gk;
        meta.prefix_valid = true;
    }

    // Precompute backward-conjugated terminal data-measurement Paulis for trailing Clifford tails.
    const int n_gates = static_cast<int>(pat.gates.size());
    const int n_meas = static_cast<int>(pat.measurements.size());
    meta.tail_gate_start = n_gates;
    meta.tail_meas_start = n_meas;
    meta.tail_valid = false;
    if (pat.q_count > 0 && pat.t_count > 0 && n_meas > 1) {
        const int last_gate_pos = n_gates > 0 ? pat.gates.back().circuit_pos : -1;
        std::vector<uint8_t> seen_q(static_cast<size_t>(pat.q_count), 0);
        int m_idx = n_meas - 1;
        while (m_idx >= 0) {
            const auto& m = pat.measurements[m_idx];
            if (m.circuit_pos <= last_gate_pos) break;
            if (m.qubit_idx < 0 || m.qubit_idx >= pat.q_count) break;
            if (!m.cond.empty() || !m.corrections.empty() || m.retire_on_measure) break;
            if (seen_q[static_cast<size_t>(m.qubit_idx)]) break;
            seen_q[static_cast<size_t>(m.qubit_idx)] = 1;
            --m_idx;
        }
        const int t_meas_start = m_idx + 1;
        if (t_meas_start > 0 && t_meas_start < n_meas) {
            const int prev_meas_pos = pat.measurements[t_meas_start - 1].circuit_pos;
            int g_idx = n_gates - 1;
            while (g_idx >= 0 && pat.gates[g_idx].circuit_pos > prev_meas_pos) {
                const auto& g = pat.gates[g_idx];
                if (g.op != 'h' && g.op != 's' && g.op != 'd' && g.op != 'c') break;
                if (g.a < 0 || g.a >= pat.q_count) break;
                if (g.op == 'c' && (g.b < 0 || g.b >= pat.q_count)) break;
                --g_idx;
            }
            const int t_gate_start = g_idx + 1;
            const int K = n_meas - t_meas_start;
            if (t_gate_start < n_gates || K >= 2) {
                const int nw_k = (K + 63) / 64;
                const size_t qn = static_cast<size_t>(pat.q_count);
                std::vector<uint64_t> wx(qn * static_cast<size_t>(nw_k), 0);
                std::vector<uint64_t> wz(qn * static_cast<size_t>(nw_k), 0);
                std::vector<uint64_t> ws(static_cast<size_t>(nw_k), 0);
                for (int k = 0; k < K; ++k) {
                    const int q = pat.measurements[t_meas_start + k].qubit_idx;
                    wz[static_cast<size_t>(q) * nw_k + (k >> 6)] |= (uint64_t(1) << (k & 63));
                }
                for (int gi = n_gates - 1; gi >= t_gate_start; --gi) {
                    const auto& g = pat.gates[gi];
                    const size_t oa = static_cast<size_t>(g.a) * nw_k;
                    if (g.op == 'h') {
                        for (int b = 0; b < nw_k; ++b) {
                            const uint64_t x = wx[oa + b], z = wz[oa + b];
                            ws[b] ^= (x & z);
                            wx[oa + b] = z;
                            wz[oa + b] = x;
                        }
                    } else if (g.op == 's') {
                        for (int b = 0; b < nw_k; ++b) {
                            const uint64_t x = wx[oa + b], z = wz[oa + b];
                            ws[b] ^= (x & ~z);
                            wz[oa + b] = z ^ x;
                        }
                    } else if (g.op == 'd') {
                        for (int b = 0; b < nw_k; ++b) {
                            const uint64_t x = wx[oa + b], z = wz[oa + b];
                            ws[b] ^= (x & z);
                            wz[oa + b] = z ^ x;
                        }
                    } else if (g.op == 'c') {
                        const size_t ob = static_cast<size_t>(g.b) * nw_k;
                        for (int b = 0; b < nw_k; ++b) {
                            const uint64_t xc = wx[oa + b], zc = wz[oa + b];
                            const uint64_t xt = wx[ob + b], zt = wz[ob + b];
                            ws[b] ^= (xc & zt & ~(xt ^ zc));
                            wx[ob + b] = xt ^ xc;
                            wz[oa + b] = zc ^ zt;
                        }
                    }
                }
                size_t total_terms = 0;
                for (int q = 0; q < pat.q_count; ++q) {
                    const size_t oq = static_cast<size_t>(q) * nw_k;
                    for (int b = 0; b < nw_k; ++b) {
                        total_terms += static_cast<size_t>(__builtin_popcountll(wx[oq + b] | wz[oq + b]));
                    }
                }
                if (total_terms <= 2000000) {
                    meta.tail_paulis.resize(static_cast<size_t>(K));
                    meta.tail_wire_to_idx.assign(qn, {});
                    for (int k = 0; k < K; ++k) {
                        meta.tail_paulis[static_cast<size_t>(k)].sign =
                            static_cast<uint8_t>((ws[k >> 6] >> (k & 63)) & 1ULL);
                    }
                    for (int q = 0; q < pat.q_count; ++q) {
                        const size_t oq = static_cast<size_t>(q) * nw_k;
                        for (int b = 0; b < nw_k; ++b) {
                            uint64_t sup = wx[oq + b] | wz[oq + b];
                            while (sup) {
                                const int bit = __builtin_ctzll(sup);
                                sup &= sup - 1ULL;
                                const int k = (b << 6) + bit;
                                if (k >= K) break;
                                const uint8_t p =
                                    static_cast<uint8_t>(((wx[oq + b] >> bit) & 1ULL) |
                                                         (((wz[oq + b] >> bit) & 1ULL) << 1));
                                meta.tail_paulis[static_cast<size_t>(k)].terms.emplace_back(q, p);
                                meta.tail_wire_to_idx[static_cast<size_t>(q)].push_back(k);
                            }
                        }
                    }
                    meta.tail_gate_start = t_gate_start;
                    meta.tail_meas_start = t_meas_start;
                    meta.tail_valid = true;
                }
            }
        }
    }

    return meta;
}

// ── CompactTableau initialization & growth ──────────────────────────────────

void CompactTableau::init_from_meta(const CompactPatternMeta& meta,
                                    const CompactShotConfig& cfg,
                                    unsigned shot_seed) {
    meta_ = &meta;
    cfg_ = &cfg;
    q_count_ = meta.q_count;
    rng_.seed(shot_seed);

    const int needed_cap = q_count_ + std::max(4, meta.max_block_size);
    const int new_cap = std::max(cap_, needed_cap);
    const int new_nw = (new_cap + 63) / 64;

    if (new_cap != cap_ || new_nw != nw_) {
        cap_ = new_cap;
        nw_ = new_nw;
        rx_.assign(static_cast<size_t>(2) * cap_ * nw_, 0);
        rz_.assign(static_cast<size_t>(2) * cap_ * nw_, 0);
        sign_.assign(static_cast<size_t>(2) * cap_, 0);
        stab_mask_.assign(nw_, 0);
        unprep_mask_.assign(nw_, 0);
        prep_mask_.assign(nw_, 0);
        free_col_mask_.assign(nw_, 0);
        wire_pos_.assign(cap_, -1);
        wire_state_.assign(cap_, 0);
        col_orig_magic_.assign(cap_, -1);
        col_block_.assign(cap_, -1);
        col_to_be_slot_.assign(cap_, -1);
        wire_fb_depth_.assign(cap_, 0);
        col_fb_depth_.assign(cap_, 0);
        px_.assign(nw_, 0);
        pz_.assign(nw_, 0);
        hx_.assign(nw_, 0);
        hz_.assign(nw_, 0);
        sh_mask_.assign(nw_, 0);
        bh_mask_.assign(nw_, 0);
        fan_mask_.assign(nw_, 0);
        stab_clean_mask_.assign(nw_, 0);
        sp_sh_w_.assign(nw_, 0);
        sp_bh_w_.assign(nw_, 0);
        sp_fan_w_.assign(nw_, 0);
        sp_sh_v_.assign(nw_, 0);
        sp_bh_v_.assign(nw_, 0);
        sp_fan_v_.assign(nw_, 0);
    } else {
        std::fill(stab_mask_.begin(), stab_mask_.end(), 0);
        std::fill(unprep_mask_.begin(), unprep_mask_.end(), 0);
        std::fill(prep_mask_.begin(), prep_mask_.end(), 0);
        std::fill(wire_pos_.begin(), wire_pos_.end(), -1);
        std::fill(wire_state_.begin(), wire_state_.end(), 0);
        std::fill(col_orig_magic_.begin(), col_orig_magic_.end(), -1);
        std::fill(col_block_.begin(), col_block_.end(), -1);
        std::fill(col_to_be_slot_.begin(), col_to_be_slot_.end(), -1);
        std::fill(wire_fb_depth_.begin(), wire_fb_depth_.end(), 0);
        std::fill(col_fb_depth_.begin(), col_fb_depth_.end(), 0);
    }

    active_wires_.clear();
    active_wires_.reserve(cap_);
    free_wires_.clear();
    free_wires_.reserve(cap_);
    active_magic_wires_.clear();
    live_unprep_blocks_.clear();
    to_activate_blocks_.clear();
    outcome_str_.clear();

    fill_full_free_mask(free_col_mask_, cap_, nw_);
    active_nw_ = 0;

    if (meta.prefix_valid && meta.prefix_cap <= cap_ && meta.prefix_words <= nw_) {
        const int pnw = meta.prefix_words;
        std::copy_n(meta.prefix_stab_mask.data(), pnw, stab_mask_.data());
        for (int w = 0; w < pnw; ++w) {
            free_col_mask_[w] &= ~meta.prefix_stab_mask[w];
        }
        active_nw_ = meta.prefix_active_nw;
        for (int q : meta.prefix_active_wires) {
            for (int row_off = 0; row_off < 2; ++row_off) {
                const int r = 2 * q + row_off;
                const size_t dst = static_cast<size_t>(r) * nw_;
                const size_t src = static_cast<size_t>(r) * pnw;
                std::copy_n(&meta.prefix_rx[src], pnw, &rx_[dst]);
                std::copy_n(&meta.prefix_rz[src], pnw, &rz_[dst]);
                if (nw_ > pnw) {
                    std::fill_n(&rx_[dst + pnw], nw_ - pnw, 0);
                    std::fill_n(&rz_[dst + pnw], nw_ - pnw, 0);
                }
                sign_[r] = meta.prefix_sign[r];
            }
            wire_pos_[q] = static_cast<int>(active_wires_.size());
            active_wires_.push_back(q);
            wire_state_[q] = 1;
        }
    }

    for (int i = cap_ - 1; i >= q_count_; --i) {
        free_wires_.push_back(i);
    }

    if (be_slot_to_col_.size() < 64) {
        be_slot_to_col_.resize(64, -1);
        slot_birth_.resize(64, 0);
    }
    n_live_be_ = 0;
    peak_live_ = 0;
    if (cfg.backend) {
        backend_limit_ = std::min(MAX_BE_SLOTS,
                                  std::min(cfg.backend_limit, cfg.backend->max_live_qubits()));
    } else if (!cfg.dummy) {
        backend_limit_ = cfg.sv_fp32 ? COMPACT_SV_F32_MAX_LIVE : COMPACT_SV_MAX_LIVE;
    } else {
        backend_limit_ = std::numeric_limits<int>::max() / 2;
    }
    has_deferred_ = false;
    deferred_live_ = -1;
    amps_.clear();
    amps_f32_.clear();
    eager_rng_ = meta.pattern ? (!meta.pattern->rus_mode && !meta.pattern->direct_sim_ops) : false;
    first_qm_ = false;

    const int n_cbits = meta.pattern ? meta.pattern->num_cbits : 0;
    cbits_.assign(n_cbits, -1);
    cbit_fb_depth_.assign(n_cbits, 0);

    compiled_depth_ = 0.0;
    compiled_hs_ = 0.0;
    compiled_cx_ = 0.0;
    sum_magic_weight_ = 0.0;
    max_magic_weight_ = 0;
    n_ac_steps_ = 0;
    n_dd_steps_ = 0;
    n_qm_ = 0;
    n_gadget_meas_ = 0;
    rus_failures_ = 0;
    max_active_nw_ = active_nw_;
    max_active_wires_ = static_cast<int>(active_wires_.size());
}

void CompactTableau::grow_capacity(int new_cap) {
    const int new_nw = (new_cap + 63) / 64;
    std::vector<uint64_t> nrx(static_cast<size_t>(2) * new_cap * new_nw, 0);
    std::vector<uint64_t> nrz(static_cast<size_t>(2) * new_cap * new_nw, 0);
    std::vector<uint8_t>  nsg(static_cast<size_t>(2) * new_cap, 0);
    for (int r = 0; r < 2 * cap_; ++r) {
        std::copy_n(&rx_[static_cast<size_t>(r) * nw_], nw_, &nrx[static_cast<size_t>(r) * new_nw]);
        std::copy_n(&rz_[static_cast<size_t>(r) * nw_], nw_, &nrz[static_cast<size_t>(r) * new_nw]);
        nsg[r] = sign_[r];
    }
    rx_.swap(nrx);
    rz_.swap(nrz);
    sign_.swap(nsg);

    stab_mask_.resize(new_nw, 0);
    unprep_mask_.resize(new_nw, 0);
    prep_mask_.resize(new_nw, 0);
    free_col_mask_.resize(new_nw, 0);
    wire_pos_.resize(new_cap, -1);
    wire_state_.resize(new_cap, 0);
    col_orig_magic_.resize(new_cap, -1);
    col_block_.resize(new_cap, -1);
    col_to_be_slot_.resize(new_cap, -1);
    wire_fb_depth_.resize(new_cap, 0);
    col_fb_depth_.resize(new_cap, 0);
    px_.resize(new_nw, 0);
    pz_.resize(new_nw, 0);
    hx_.resize(new_nw, 0);
    hz_.resize(new_nw, 0);
    sh_mask_.resize(new_nw, 0);
    bh_mask_.resize(new_nw, 0);
    fan_mask_.resize(new_nw, 0);
    stab_clean_mask_.resize(new_nw, 0);
    sp_sh_w_.resize(new_nw, 0);
    sp_bh_w_.resize(new_nw, 0);
    sp_fan_w_.resize(new_nw, 0);
    sp_sh_v_.resize(new_nw, 0);
    sp_bh_v_.resize(new_nw, 0);
    sp_fan_v_.resize(new_nw, 0);

    for (int i = new_cap - 1; i >= cap_; --i) {
        free_wires_.push_back(i);
        set_bit(free_col_mask_.data(), i);
    }
    cap_ = new_cap;
    nw_ = new_nw;
}

int CompactTableau::alloc_col() {
    for (int w = 0; w < nw_; ++w) {
        const uint64_t m = free_col_mask_[w];
        if (m) {
            const int v = (w << 6) + __builtin_ctzll(m);
            free_col_mask_[w] &= (m - 1);
            if (w + 1 > active_nw_) {
                active_nw_ = w + 1;
                if (active_nw_ > max_active_nw_) max_active_nw_ = active_nw_;
            }
            return v;
        }
    }
    throw std::logic_error("CompactTableau::alloc_col: no free columns");
}

void CompactTableau::free_col(int v) {
    set_bit(free_col_mask_.data(), v);
    while (active_nw_ > 0) {
        const int w = active_nw_ - 1;
        if (stab_mask_[w] | unprep_mask_[w] | prep_mask_[w]) break;
        --active_nw_;
    }
}

void CompactTableau::set_identity_wire_col(int p, int v) {
    const size_t xr = static_cast<size_t>(2 * p) * nw_;
    const size_t zr = static_cast<size_t>(2 * p + 1) * nw_;
    std::fill_n(&rx_[xr], nw_, 0);
    std::fill_n(&rz_[xr], nw_, 0);
    std::fill_n(&rx_[zr], nw_, 0);
    std::fill_n(&rz_[zr], nw_, 0);
    set_bit(&rx_[xr], v);
    set_bit(&rz_[zr], v);
    sign_[2 * p] = 0;
    sign_[2 * p + 1] = 0;
}

// ── Physical Clifford gates ─────────────────────────────────────────────────

void CompactTableau::apply_h(int p) {
    const size_t xr = static_cast<size_t>(2 * p) * nw_;
    const size_t zr = static_cast<size_t>(2 * p + 1) * nw_;
    const int anw = active_nw_;
    for (int w = 0; w < anw; ++w) {
        std::swap(rx_[xr + w], rx_[zr + w]);
        std::swap(rz_[xr + w], rz_[zr + w]);
    }
    std::swap(sign_[2 * p], sign_[2 * p + 1]);
}

void CompactTableau::apply_s(int p) {
    const size_t xr = static_cast<size_t>(2 * p) * nw_;
    const size_t zr = static_cast<size_t>(2 * p + 1) * nw_;
    row_mul_into(&rx_[xr], &rz_[xr], sign_[2 * p],
                 &rx_[zr], &rz_[zr], sign_[2 * p + 1], active_nw_, 3);
}

void CompactTableau::apply_sdg(int p) {
    const size_t xr = static_cast<size_t>(2 * p) * nw_;
    const size_t zr = static_cast<size_t>(2 * p + 1) * nw_;
    row_mul_into(&rx_[xr], &rz_[xr], sign_[2 * p],
                 &rx_[zr], &rz_[zr], sign_[2 * p + 1], active_nw_, 1);
}

void CompactTableau::apply_cx(int c, int t) {
    const size_t xc = static_cast<size_t>(2 * c) * nw_;
    const size_t zc = static_cast<size_t>(2 * c + 1) * nw_;
    const size_t xt = static_cast<size_t>(2 * t) * nw_;
    const size_t zt = static_cast<size_t>(2 * t + 1) * nw_;
    const int anw = active_nw_;
    row_mul_into(&rx_[xc], &rz_[xc], sign_[2 * c],
                 &rx_[xt], &rz_[xt], sign_[2 * t], anw, 0);
    row_mul_into(&rx_[zt], &rz_[zt], sign_[2 * t + 1],
                 &rx_[zc], &rz_[zc], sign_[2 * c + 1], anw, 0);
}

// ── Wire / block lifecycle ──────────────────────────────────────────────────

int CompactTableau::find_wire(int orig_q) const {
    if (orig_q < q_count_) return (wire_state_[orig_q] == 1) ? orig_q : -1;
    for (const auto& kv : active_magic_wires_) {
        if (kv.first == orig_q) return kv.second;
    }
    return -1;
}

int CompactTableau::ensure_wire(int orig_q) {
    if (orig_q < q_count_) {
        if (wire_state_[orig_q] == 1) return orig_q;
        if (wire_state_[orig_q] == 2) {
            throw std::logic_error("CompactTableau::ensure_wire: data wire already retired");
        }
        bool has_free = false;
        for (int w = 0; w < nw_; ++w) {
            if (free_col_mask_[w]) { has_free = true; break; }
        }
        if (!has_free) grow_capacity(cap_ + 64);
        const int v = alloc_col();
        set_identity_wire_col(orig_q, v);
        wire_pos_[orig_q] = static_cast<int>(active_wires_.size());
        active_wires_.push_back(orig_q);
        if (static_cast<int>(active_wires_.size()) > max_active_wires_) {
            max_active_wires_ = static_cast<int>(active_wires_.size());
        }
        wire_state_[orig_q] = 1;
        set_bit(stab_mask_.data(), v);
        wire_fb_depth_[orig_q] = 0;
        col_fb_depth_[v] = 0;
        return orig_q;
    }
    for (const auto& kv : active_magic_wires_) {
        if (kv.first == orig_q) return kv.second;
    }
    const int orig_j = orig_q - q_count_;
    int bi = -1;
    MagicBlock blk{GadgetKind::T, orig_j, 1, 0.0};
    if (meta_ && orig_j >= 0 && orig_j < static_cast<int>(meta_->orig_magic_to_block.size())) {
        bi = meta_->orig_magic_to_block[orig_j];
        if (bi >= 0) blk = meta_->blocks[bi];
    }
    const int bsz = blk.size;
    auto count_free_cols = [&]() {
        int c = 0;
        for (int w = 0; w < nw_; ++w) c += __builtin_popcountll(free_col_mask_[w]);
        return c;
    };
    while (static_cast<int>(free_wires_.size()) < bsz || count_free_cols() < bsz) {
        grow_capacity(cap_ + 64);
    }

    UnprepBlock ub;
    ub.block_idx = bi;
    ub.first = blk.first;
    ub.size = bsz;
    int ret_wire = -1;
    for (int u = 0; u < bsz; ++u) {
        const int p = free_wires_.back(); free_wires_.pop_back();
        const int v = alloc_col();
        set_identity_wire_col(p, v);
        wire_pos_[p] = static_cast<int>(active_wires_.size());
        active_wires_.push_back(p);
        if (static_cast<int>(active_wires_.size()) > max_active_wires_) {
            max_active_wires_ = static_cast<int>(active_wires_.size());
        }
        wire_state_[p] = 1;
        set_bit(unprep_mask_.data(), v);
        col_orig_magic_[v] = blk.first + u;
        col_block_[v] = bi;
        col_to_be_slot_[v] = -1;
        wire_fb_depth_[p] = 0;
        col_fb_depth_[v] = 0;
        const int oq = q_count_ + blk.first + u;
        active_magic_wires_.emplace_back(oq, p);
        if (u < 3) ub.cols[u] = v;
        if (oq == orig_q) ret_wire = p;
    }
    live_unprep_blocks_.push_back(ub);
    return ret_wire;
}

void CompactTableau::erase_magic_wire(int orig_q) {
    if (orig_q < q_count_) return;
    for (size_t i = 0; i < active_magic_wires_.size(); ++i) {
        if (active_magic_wires_[i].first == orig_q) {
            active_magic_wires_[i] = active_magic_wires_.back();
            active_magic_wires_.pop_back();
            return;
        }
    }
}

void CompactTableau::reclaim_wire(int orig_q, int p) {
    const int pos = wire_pos_[p];
    if (pos >= 0) {
        const int last_p = active_wires_.back();
        active_wires_[pos] = last_p;
        wire_pos_[last_p] = pos;
        active_wires_.pop_back();
        wire_pos_[p] = -1;
    }
    wire_state_[p] = 2;
    if (orig_q >= q_count_) {
        free_wires_.push_back(p);
        erase_magic_wire(orig_q);
    }
}

// ── Statevector / block preparation helpers ─────────────────────────────────

void CompactTableau::materialize_deferred() {
    if (!has_deferred_) return;
    const int sv_thr = cfg_ ? cfg_->sv_threads : 1;
    if (cfg_ && cfg_->sv_fp32) {
        const size_t d_old = amps_f32_.size();
        if (d_old == 0) {
            amps_f32_.assign(def_amps_f32_.begin(), def_amps_f32_.end());
        } else {
            scratch_amps_f32_.resize(d_old * 2);
            sv_f32_tensor_magic_block(amps_f32_.data(), d_old, def_amps_f32_.data(), 2,
                                      scratch_amps_f32_.data(), sv_thr);
            amps_f32_.swap(scratch_amps_f32_);
        }
    } else {
        const size_t d_old = amps_.size();
        if (d_old == 0) {
            amps_.assign(def_amps_.begin(), def_amps_.end());
        } else {
            scratch_amps_.resize(d_old * 2);
            sv_tensor_magic_block(amps_.data(), d_old, def_amps_.data(), 2,
                                  scratch_amps_.data(), sv_thr);
            amps_.swap(scratch_amps_);
        }
    }
    has_deferred_ = false;
    deferred_live_ = -1;
}

void CompactTableau::activate_block(int bi, bool allow_defer) {
    size_t idx = 0;
    while (idx < live_unprep_blocks_.size() && live_unprep_blocks_[idx].block_idx != bi) ++idx;
    if (idx >= live_unprep_blocks_.size()) return;
    const UnprepBlock ub = live_unprep_blocks_[idx];
    live_unprep_blocks_[idx] = live_unprep_blocks_.back();
    live_unprep_blocks_.pop_back();

    MagicBlock blk{GadgetKind::T, ub.first, ub.size, 0.0};
    if (bi >= 0 && meta_ && bi < static_cast<int>(meta_->blocks.size())) {
        blk = meta_->blocks[bi];
    }

    const int first_be = n_live_be_;
    const int needed_be = first_be + ub.size;
    if (needed_be > static_cast<int>(be_slot_to_col_.size())) {
        const size_t new_sz = std::max<size_t>(static_cast<size_t>(needed_be),
                                               be_slot_to_col_.size() * 2 + 64);
        be_slot_to_col_.resize(new_sz, -1);
        slot_birth_.resize(new_sz, 0);
    }
    for (int u = 0; u < ub.size; ++u) {
        const int v = ub.cols[u];
        clear_bit(unprep_mask_.data(), v);
        set_bit(prep_mask_.data(), v);
        const int s = first_be + u;
        col_to_be_slot_[v] = s;
        be_slot_to_col_[s] = v;
        slot_birth_[s] = n_qm_;
    }
    n_live_be_ += ub.size;
    if (n_live_be_ > peak_live_) peak_live_ = n_live_be_;

    if (cfg_->dummy) return;
    if (cfg_->backend) {
        MagicBlock b_be{blk.kind, first_be, blk.size, blk.angle};
        cfg_->backend->prepare(b_be);
        return;
    }

    // Built-in compressed dense statevector with zero-allocation stack block prep.
    std::array<Statevector::Complex, 8> blk_amps{};
    size_t bdim = 0;
    fill_magic_block_amps(blk, blk_amps, bdim);
    if (cfg_->sv_fp32) {
        std::array<ComplexF32, 8> blk_f32{};
        for (size_t i = 0; i < bdim; ++i)
            blk_f32[i] = {static_cast<float>(blk_amps[i].real()), static_cast<float>(blk_amps[i].imag())};
        if (allow_defer && blk.size == 1 && !has_deferred_) {
            def_amps_f32_[0] = blk_f32[0];
            def_amps_f32_[1] = blk_f32[1];
            deferred_live_ = first_be;
            has_deferred_ = true;
        } else {
            materialize_deferred();
            if (amps_f32_.empty()) {
                amps_f32_.assign(blk_f32.data(), blk_f32.data() + bdim);
            } else {
                const size_t d_old = amps_f32_.size();
                scratch_amps_f32_.resize(d_old * bdim);
                sv_f32_tensor_magic_block(amps_f32_.data(), d_old, blk_f32.data(), bdim,
                                          scratch_amps_f32_.data(), cfg_->sv_threads);
                amps_f32_.swap(scratch_amps_f32_);
            }
        }
        return;
    }
    if (allow_defer && blk.size == 1 && !has_deferred_) {
        def_amps_[0] = blk_amps[0];
        def_amps_[1] = blk_amps[1];
        deferred_live_ = first_be;
        has_deferred_ = true;
    } else {
        materialize_deferred();
        if (amps_.empty()) {
            amps_.assign(blk_amps.data(), blk_amps.data() + bdim);
        } else {
            const size_t d_old = amps_.size();
            scratch_amps_.resize(d_old * bdim);
            sv_tensor_magic_block(amps_.data(), d_old, blk_amps.data(), bdim,
                                  scratch_amps_.data(), cfg_->sv_threads);
            amps_.swap(scratch_amps_);
        }
    }
}

int CompactTableau::select_pivot_slot(int skip_wire, uint64_t live_sup,
                                      uint64_t x_mask, uint64_t y_mask) {
    const PivotPolicy pol = cfg_->pivot_policy;
    if (pol == PivotPolicy::Newest) {
        return 63 - __builtin_clzll(live_sup);
    }
    if (pol == PivotPolicy::Oldest) {
        return __builtin_ctzll(live_sup);
    }
    if ((live_sup & (live_sup - 1ULL)) == 0) {
        return __builtin_ctzll(live_sup);
    }

    // Match pbc_compiler.cpp (which increments n_meas before select_pivot_slot).
    auto age_of = [&](int s) -> int {
        return (n_qm_ + 1) - slot_birth_[static_cast<size_t>(s)];
    };

    if (pol == PivotPolicy::Deadline) {
        const int max_age = cfg_->pivot_max_age;
        if (max_age > 0) {
            int best_k = -1;
            int best_age = -1;
            uint64_t m = live_sup;
            while (m) {
                const int k = __builtin_ctzll(m);
                m &= m - 1ULL;
                const int a = age_of(k);
                if (a >= max_age && a > best_age) {
                    best_age = a;
                    best_k = k;
                }
            }
            if (best_k >= 0) return best_k;
        }
        return 63 - __builtin_clzll(live_sup);
    }

    if (pol == PivotPolicy::HwAware && cfg_->backend != nullptr) {
        int ages[64] = {};
        const int lim = std::min(n_live_be_, 64);
        for (int s = 0; s < lim; ++s) ages[s] = age_of(s);
        const int pk = cfg_->backend->choose_pivot(live_sup, ages, n_live_be_);
        if (pk >= 0 && pk < 64 && ((live_sup >> pk) & 1ULL)) return pk;
    }

    // Exact Weighted / Lookahead / HwAware fallback using post-(H/HS) live magic projections.
    post_lx_.clear();
    post_lz_.clear();
    const uint64_t inv_ym = ~y_mask;
    const uint64_t inv_xm = ~x_mask;
    const int stride = nw_;
    const int anw = active_nw_;
    const int n_aw = static_cast<int>(active_wires_.size());

    for (int ai = 0; ai < n_aw; ++ai) {
        const int q = active_wires_[ai];
        if (q == skip_wire) continue;
        for (int r = 2 * q; r < 2 * q + 2; ++r) {
            const uint64_t* rx = &rx_[static_cast<size_t>(r) * stride];
            const uint64_t* rz = &rz_[static_cast<size_t>(r) * stride];
            uint64_t lx = 0, lz = 0;
            for (int w = 0; w < anw; ++w) {
                uint64_t m = (rx[w] | rz[w]) & prep_mask_[w];
                while (m) {
                    const int bit = __builtin_ctzll(m);
                    m &= m - 1ULL;
                    const int col = (w << 6) + bit;
                    const int s = col_to_be_slot_[col];
                    const uint64_t sb = uint64_t(1) << s;
                    if ((rx[w] >> bit) & 1ULL) lx |= sb;
                    if ((rz[w] >> bit) & 1ULL) lz |= sb;
                }
            }
            if ((lx | lz) == 0) continue;
            if (y_mask) {
                const uint64_t yx = lx & y_mask;
                const uint64_t yz = lz & y_mask;
                lx = (lx & inv_ym) | (yx ^ yz);
                lz = (lz & inv_ym) | yx;
            }
            if (x_mask) {
                const uint64_t hx = lx & x_mask;
                const uint64_t hz = lz & x_mask;
                lx = (lx & inv_xm) | hz;
                lz = (lz & inv_xm) | hx;
            }
            post_lx_.push_back(lx);
            post_lz_.push_back(lz);
        }
    }

    const int horizon = (pol == PivotPolicy::Lookahead)
        ? std::max(1, std::min(3, cfg_->pivot_horizon))
        : 1;
    const double lambda = (pol == PivotPolicy::Weighted || pol == PivotPolicy::HwAware)
        ? cfg_->pivot_age_weight
        : 0.0;

    int best_k = __builtin_ctzll(live_sup);
    double best_score = 1e300;
    uint64_t m = live_sup;
    while (m) {
        const int k = __builtin_ctzll(m);
        m &= m - 1ULL;
        const double w = eval_pivot_frame_weight(k, post_lx_, post_lz_, live_sup, horizon);
        const double score = w - lambda * static_cast<double>(age_of(k));
        if (score < best_score - 1e-12) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

int CompactTableau::select_pivot_slot_wide(const std::vector<int>& active_slots) const {
    const PivotPolicy pol = cfg_->pivot_policy;
    if (pol == PivotPolicy::Oldest) {
        return *std::min_element(active_slots.begin(), active_slots.end());
    }
    if (pol == PivotPolicy::Deadline && cfg_->pivot_max_age > 0) {
        int best_k = -1;
        int best_age = -1;
        for (int s : active_slots) {
            const int age = (n_qm_ + 1) - slot_birth_[static_cast<size_t>(s)];
            if (age >= cfg_->pivot_max_age &&
                (age > best_age || (age == best_age && (best_k < 0 || s < best_k)))) {
                best_age = age;
                best_k = s;
            }
        }
        if (best_k >= 0) return best_k;
    }
    return *std::max_element(active_slots.begin(), active_slots.end());
}

int CompactTableau::measure_sv_builtin(int k, uint64_t x_mask, uint64_t y_mask,
                                       uint64_t other_mask, int sp_phase,
                                       std::uniform_real_distribution<double>& dist) {
    const int sv_thr = cfg_->sv_threads;
    int raw = 0;
    uint64_t bit = 0;
    const uint64_t k_mask = uint64_t(1) << k;

    if (cfg_->sv_fp32) {
        materialize_deferred();
        const size_t d = amps_f32_.size();
        const size_t half = d >> 1;
        sv_f32_apply_h_hs_masks(amps_f32_.data(), d, x_mask, y_mask, sv_thr);
        const double pk0 = sv_f32_fused_prob0(amps_f32_.data(), d, k, other_mask, sv_thr);
        const double p0 = std::clamp((sp_phase == 0) ? pk0 : 1.0 - pk0, 0.0, 1.0);
        raw = (dist(rng_) < p0) ? 0 : 1;
        bit = static_cast<uint64_t>(raw ^ (sp_phase == 2 ? 1 : 0));
        const double prob = std::max(1e-30, (raw == 0) ? p0 : 1.0 - p0);
        const float inv = static_cast<float>(1.0 / std::sqrt(prob));
        if (half == 1) {
            amps_f32_.clear();
        } else {
            scratch_amps_f32_.resize(half);
            sv_f32_fused_shrink(amps_f32_.data(), d, k, other_mask, bit, inv,
                                scratch_amps_f32_.data(), sv_thr);
            amps_f32_.swap(scratch_amps_f32_);
        }
        return static_cast<int>(bit);
    }

    if (has_deferred_ && k == deferred_live_) {
        constexpr double INV_S2 = 0.7071067811865475;
        Statevector::Complex ta0 = def_amps_[0];
        Statevector::Complex ta1 = def_amps_[1];
        if ((y_mask >> k) & 1ULL) {
            const Statevector::Complex b(-ta1.imag(), ta1.real());
            const Statevector::Complex n0 = (ta0 + b) * INV_S2;
            const Statevector::Complex n1 = (ta0 - b) * INV_S2;
            ta0 = n0; ta1 = n1;
        } else if ((x_mask >> k) & 1ULL) {
            const Statevector::Complex n0 = (ta0 + ta1) * INV_S2;
            const Statevector::Complex n1 = (ta0 - ta1) * INV_S2;
            ta0 = n0; ta1 = n1;
        }
        const uint64_t x_lo = x_mask & ~k_mask;
        const uint64_t y_lo = y_mask & ~k_mask;
        const size_t d_old = amps_.size();
        const double na0 = std::norm(ta0);
        const double na1 = std::norm(ta1);

        double pk0;
        if (d_old == 0) {
            pk0 = na0;
        } else if (std::abs(na0 - na1) < 1e-15) {
            sv_apply_h_hs_masks(amps_.data(), d_old, x_lo, y_lo, sv_thr);
            pk0 = 0.5;
        } else if (other_mask == 0) {
            sv_apply_h_hs_masks(amps_.data(), d_old, x_lo, y_lo, sv_thr);
            pk0 = na0;
        } else if (((x_lo | y_lo) & ~uint64_t(1023)) == 0) {
            const double e0 = sv_apply_low_h_hs_and_parity0(
                amps_.data(), d_old, x_lo, y_lo, other_mask, sv_thr);
            pk0 = na0 * e0 + na1 * (1.0 - e0);
        } else {
            sv_apply_h_hs_masks(amps_.data(), d_old, x_lo, y_lo, sv_thr);
            const double e0 = sv_parity0_prob(amps_.data(), d_old, other_mask, sv_thr);
            pk0 = na0 * e0 + na1 * (1.0 - e0);
        }

        const double p0 = (sp_phase == 0) ? pk0 : 1.0 - pk0;
        raw = (dist(rng_) < p0) ? 0 : 1;
        bit = static_cast<uint64_t>(raw ^ (sp_phase == 2 ? 1 : 0));
        if (d_old > 0) {
            const double prob = (raw == 0) ? p0 : 1.0 - p0;
            const double inv = 1.0 / std::sqrt(prob);
            const Statevector::Complex c0 = (bit == 0 ? ta0 : ta1) * inv;
            const Statevector::Complex c1 = (bit == 0 ? ta1 : ta0) * inv;
            sv_apply_parity_diag_inplace(amps_.data(), d_old, other_mask, c0, c1, sv_thr);
        }
        has_deferred_ = false;
        deferred_live_ = -1;
    } else {
        materialize_deferred();
        const size_t d = amps_.size();
        const size_t half = d >> 1;
        sv_apply_h_hs_masks(amps_.data(), d, x_mask, y_mask, sv_thr);
        const double pk0 = sv_fused_prob0(amps_.data(), d, k, other_mask, sv_thr);

        const double p0 = (sp_phase == 0) ? pk0 : 1.0 - pk0;
        raw = (dist(rng_) < p0) ? 0 : 1;
        bit = static_cast<uint64_t>(raw ^ (sp_phase == 2 ? 1 : 0));
        const double prob = (raw == 0) ? p0 : 1.0 - p0;
        const double inv = 1.0 / std::sqrt(prob);

        if (half == 1) {
            amps_.clear();
        } else {
            scratch_amps_.resize(half);
            sv_fused_shrink(amps_.data(), d, k, other_mask, bit, inv,
                            scratch_amps_.data(), sv_thr);
            amps_.swap(scratch_amps_);
        }
    }
    return static_cast<int>(bit);
}

// ── Templated single-pass virtual column updates ────────────────────────────

template <int W_ACTIVE>
void CompactTableau::apply_col_update_and_project(int skip_wire, int k_col, int o_be,
                                                  bool project_flip,
                                                  const uint64_t* __restrict__ sh_m,
                                                  const uint64_t* __restrict__ bh_m,
                                                  const uint64_t* __restrict__ fan_m) {
    const int stride = nw_;
    const int kw = k_col >> 6;
    const uint64_t kb = uint64_t(1) << (k_col & 63);
    const uint64_t nkb = ~kb;
    const int n_aw = static_cast<int>(active_wires_.size());
    const int* __restrict__ aw = active_wires_.data();
    uint64_t* __restrict__ rx_base = rx_.data();
    uint64_t* __restrict__ rz_base = rz_.data();
    uint8_t* __restrict__ sg_base = sign_.data();
    const uint8_t flip_bit = project_flip ? static_cast<uint8_t>(o_be & 1) : uint8_t(0);

    for (int ai = 0; ai < n_aw; ++ai) {
        const int q = aw[ai];
        if (q == skip_wire) continue;
        for (int r = 2 * q; r < 2 * q + 2; ++r) {
            uint64_t* __restrict__ rx = rx_base + static_cast<size_t>(r) * stride;
            uint64_t* __restrict__ rz = rz_base + static_cast<size_t>(r) * stride;

            if constexpr (W_ACTIVE == 1) {
                uint64_t x0 = rx[0], z0 = rz[0];
                const uint64_t sm = sh_m[0], bm = bh_m[0], fm = fan_m[0];
                int fl = 0;
                if (sm) {
                    const uint64_t xs = x0 & sm;
                    fl ^= __builtin_popcountll(xs & z0);
                    z0 ^= xs;
                }
                if (bm) {
                    const uint64_t xb = x0 & bm;
                    const uint64_t zb = z0 & bm;
                    fl ^= __builtin_popcountll(xb & zb);
                    x0 = (x0 & ~bm) | zb;
                    z0 = (z0 & ~bm) | xb;
                }
                const int zk = (z0 & kb) ? 1 : 0;
                if (zk) {
                    const int xk_old = (x0 & kb) ? 1 : 0;
                    const uint64_t xf = x0 & fm;
                    const int a = __builtin_popcountll(xf & z0);
                    const int b = __builtin_popcountll(xf & ~z0);
                    fl ^= fan_in_cx_flip_parity(a, b, xk_old);
                    z0 ^= fm;
                    sg_base[r] ^= flip_bit;
                }
                x0 &= nkb;
                z0 &= nkb;
                rx[0] = x0;
                rz[0] = z0;
                sg_base[r] ^= static_cast<uint8_t>(fl & 1);
            } else {
                uint64_t x0 = rx[0], z0 = rz[0];
                uint64_t x1 = rx[1], z1 = rz[1];
                const uint64_t sm0 = sh_m[0], sm1 = sh_m[1];
                const uint64_t bm0 = bh_m[0], bm1 = bh_m[1];
                const uint64_t fm0 = fan_m[0], fm1 = fan_m[1];
                int fl = 0;
                if (sm0 | sm1) {
                    const uint64_t xs0 = x0 & sm0, xs1 = x1 & sm1;
                    fl ^= __builtin_popcountll(xs0 & z0) + __builtin_popcountll(xs1 & z1);
                    z0 ^= xs0;
                    z1 ^= xs1;
                }
                if (bm0 | bm1) {
                    const uint64_t xb0 = x0 & bm0, zb0 = z0 & bm0;
                    const uint64_t xb1 = x1 & bm1, zb1 = z1 & bm1;
                    fl ^= __builtin_popcountll(xb0 & zb0) + __builtin_popcountll(xb1 & zb1);
                    x0 = (x0 & ~bm0) | zb0; z0 = (z0 & ~bm0) | xb0;
                    x1 = (x1 & ~bm1) | zb1; z1 = (z1 & ~bm1) | xb1;
                }
                const int zk = (kw == 0 ? (z0 & kb) : (z1 & kb)) ? 1 : 0;
                if (zk) {
                    const int xk_old = (kw == 0 ? (x0 & kb) : (x1 & kb)) ? 1 : 0;
                    const uint64_t xf0 = x0 & fm0, xf1 = x1 & fm1;
                    const int a = __builtin_popcountll(xf0 & z0) + __builtin_popcountll(xf1 & z1);
                    const int b = __builtin_popcountll(xf0 & ~z0) + __builtin_popcountll(xf1 & ~z1);
                    fl ^= fan_in_cx_flip_parity(a, b, xk_old);
                    z0 ^= fm0;
                    z1 ^= fm1;
                    sg_base[r] ^= flip_bit;
                }
                if (kw == 0) { x0 &= nkb; z0 &= nkb; } else { x1 &= nkb; z1 &= nkb; }
                rx[0] = x0; rz[0] = z0;
                rx[1] = x1; rz[1] = z1;
                sg_base[r] ^= static_cast<uint8_t>(fl & 1);
            }
        }
    }
}

void CompactTableau::apply_col_update_sparse(int skip_wire, int k_col, int o_be,
                                             bool project_flip,
                                             const uint64_t* __restrict__ sh_m,
                                             const uint64_t* __restrict__ bh_m,
                                             const uint64_t* __restrict__ fan_m) {
    const int stride = nw_;
    const int anw = active_nw_;
    int n_sh = 0, n_bh = 0, n_fan = 0;
    int* __restrict__ sh_w = sp_sh_w_.data();
    int* __restrict__ bh_w = sp_bh_w_.data();
    int* __restrict__ fan_w = sp_fan_w_.data();
    uint64_t* __restrict__ sh_v = sp_sh_v_.data();
    uint64_t* __restrict__ bh_v = sp_bh_v_.data();
    uint64_t* __restrict__ fan_v = sp_fan_v_.data();
    for (int w = 0; w < anw; ++w) {
        if (sh_m[w]) { sh_w[n_sh] = w; sh_v[n_sh] = sh_m[w]; ++n_sh; }
        if (bh_m[w]) { bh_w[n_bh] = w; bh_v[n_bh] = bh_m[w]; ++n_bh; }
        if (fan_m[w]) { fan_w[n_fan] = w; fan_v[n_fan] = fan_m[w]; ++n_fan; }
    }

    const int kw = k_col >> 6;
    const uint64_t kb = uint64_t(1) << (k_col & 63);
    const uint64_t nkb = ~kb;
    const int n_aw = static_cast<int>(active_wires_.size());
    const int* __restrict__ aw = active_wires_.data();
    uint64_t* __restrict__ rx_base = rx_.data();
    uint64_t* __restrict__ rz_base = rz_.data();
    uint8_t* __restrict__ sg_base = sign_.data();
    const uint8_t flip_bit = project_flip ? static_cast<uint8_t>(o_be & 1) : uint8_t(0);

    for (int ai = 0; ai < n_aw; ++ai) {
        const int q = aw[ai];
        if (q == skip_wire) continue;
        for (int r = 2 * q; r < 2 * q + 2; ++r) {
            uint64_t* __restrict__ rx = rx_base + static_cast<size_t>(r) * stride;
            uint64_t* __restrict__ rz = rz_base + static_cast<size_t>(r) * stride;
            int fl = 0;
            for (int i = 0; i < n_sh; ++i) {
                const int w = sh_w[i];
                const uint64_t xs = rx[w] & sh_v[i];
                if (xs) {
                    fl ^= __builtin_popcountll(xs & rz[w]);
                    rz[w] ^= xs;
                }
            }
            for (int i = 0; i < n_bh; ++i) {
                const int w = bh_w[i];
                const uint64_t bm = bh_v[i];
                const uint64_t xb = rx[w] & bm;
                const uint64_t zb = rz[w] & bm;
                fl ^= __builtin_popcountll(xb & zb);
                rx[w] = (rx[w] & ~bm) | zb;
                rz[w] = (rz[w] & ~bm) | xb;
            }
            if (rz[kw] & kb) {
                const int xk_old = (rx[kw] & kb) ? 1 : 0;
                int a = 0, b = 0;
                for (int i = 0; i < n_fan; ++i) {
                    const int w = fan_w[i];
                    const uint64_t fm = fan_v[i];
                    const uint64_t xf = rx[w] & fm;
                    if (xf) {
                        a += __builtin_popcountll(xf & rz[w]);
                        b += __builtin_popcountll(xf & ~rz[w]);
                    }
                    rz[w] ^= fm;
                }
                fl ^= fan_in_cx_flip_parity(a, b, xk_old);
                sg_base[r] ^= flip_bit;
            }
            rx[kw] &= nkb;
            rz[kw] &= nkb;
            sg_base[r] ^= static_cast<uint8_t>(fl & 1);
        }
    }
}

void CompactTableau::apply_col_update_unitary(int k_col, int o_be,
                                              const uint64_t* __restrict__ sh_m,
                                              const uint64_t* __restrict__ bh_m,
                                              const uint64_t* __restrict__ fan_m) {
    const int stride = nw_;
    const int anw = active_nw_;
    int n_sh = 0, n_bh = 0, n_fan = 0;
    int* __restrict__ sh_w = sp_sh_w_.data();
    int* __restrict__ bh_w = sp_bh_w_.data();
    int* __restrict__ fan_w = sp_fan_w_.data();
    uint64_t* __restrict__ sh_v = sp_sh_v_.data();
    uint64_t* __restrict__ bh_v = sp_bh_v_.data();
    uint64_t* __restrict__ fan_v = sp_fan_v_.data();
    for (int w = 0; w < anw; ++w) {
        if (sh_m[w]) { sh_w[n_sh] = w; sh_v[n_sh] = sh_m[w]; ++n_sh; }
        if (bh_m[w]) { bh_w[n_bh] = w; bh_v[n_bh] = bh_m[w]; ++n_bh; }
        if (fan_m[w]) { fan_w[n_fan] = w; fan_v[n_fan] = fan_m[w]; ++n_fan; }
    }

    const int kw = k_col >> 6;
    const uint64_t kb = uint64_t(1) << (k_col & 63);
    const int n_aw = static_cast<int>(active_wires_.size());
    const int* __restrict__ aw = active_wires_.data();
    uint64_t* __restrict__ rx_base = rx_.data();
    uint64_t* __restrict__ rz_base = rz_.data();
    uint8_t* __restrict__ sg_base = sign_.data();
    const int x_flip = o_be & 1;

    for (int ai = 0; ai < n_aw; ++ai) {
        const int q = aw[ai];
        for (int r = 2 * q; r < 2 * q + 2; ++r) {
            uint64_t* __restrict__ rx = rx_base + static_cast<size_t>(r) * stride;
            uint64_t* __restrict__ rz = rz_base + static_cast<size_t>(r) * stride;
            int fl = 0;
            for (int i = 0; i < n_sh; ++i) {
                const int w = sh_w[i];
                const uint64_t xs = rx[w] & sh_v[i];
                if (xs) {
                    fl ^= __builtin_popcountll(xs & rz[w]);
                    rz[w] ^= xs;
                }
            }
            for (int i = 0; i < n_bh; ++i) {
                const int w = bh_w[i];
                const uint64_t bm = bh_v[i];
                const uint64_t xb = rx[w] & bm;
                const uint64_t zb = rz[w] & bm;
                fl ^= __builtin_popcountll(xb & zb);
                rx[w] = (rx[w] & ~bm) | zb;
                rz[w] = (rz[w] & ~bm) | xb;
            }
            const int zk = (rz[kw] & kb) ? 1 : 0;
            const int xk_old = (rx[kw] & kb) ? 1 : 0;
            int a = 0, b = 0;
            for (int i = 0; i < n_fan; ++i) {
                const int w = fan_w[i];
                const uint64_t fm = fan_v[i];
                const uint64_t xf = rx[w] & fm;
                if (xf) {
                    a += __builtin_popcountll(xf & rz[w]);
                    b += __builtin_popcountll(xf & ~rz[w]);
                }
            }
            if (zk) {
                for (int i = 0; i < n_fan; ++i) rz[fan_w[i]] ^= fan_v[i];
                fl ^= fan_in_cx_flip_parity(a, b, xk_old);
                fl ^= x_flip;
            }
            if ((a + b) & 1) rx[kw] ^= kb;
            sg_base[r] ^= static_cast<uint8_t>(fl & 1);
        }
    }
}

template <int W_ACTIVE>
void CompactTableau::apply_fan_cx_and_clear_z(int skip_wire, int j0,
                                              const uint64_t* __restrict__ fan_m) {
    const int stride = nw_;
    const int kw = j0 >> 6;
    const uint64_t kb = uint64_t(1) << (j0 & 63);
    const uint64_t nkb = ~kb;
    const int n_aw = static_cast<int>(active_wires_.size());
    const int* __restrict__ aw = active_wires_.data();
    uint64_t* __restrict__ rx_base = rx_.data();
    uint64_t* __restrict__ rz_base = rz_.data();
    uint8_t* __restrict__ sg_base = sign_.data();

    for (int ai = 0; ai < n_aw; ++ai) {
        const int q = aw[ai];
        if (q == skip_wire) continue;
        for (int r = 2 * q; r < 2 * q + 2; ++r) {
            uint64_t* __restrict__ rx = rx_base + static_cast<size_t>(r) * stride;
            uint64_t* __restrict__ rz = rz_base + static_cast<size_t>(r) * stride;

            if constexpr (W_ACTIVE == 1) {
                if (rz[0] & kb) {
                    const int xk_old = (rx[0] & kb) ? 1 : 0;
                    const uint64_t xf = rx[0] & fan_m[0];
                    const int a = __builtin_popcountll(xf & rz[0]);
                    const int b = __builtin_popcountll(xf & ~rz[0]);
                    sg_base[r] ^= static_cast<uint8_t>(fan_in_cx_flip_parity(a, b, xk_old));
                    rz[0] ^= fan_m[0];
                }
                rx[0] &= nkb;
                rz[0] &= nkb;
            } else {
                const int zk = (kw == 0 ? (rz[0] & kb) : (rz[1] & kb)) ? 1 : 0;
                if (zk) {
                    const int xk_old = (kw == 0 ? (rx[0] & kb) : (rx[1] & kb)) ? 1 : 0;
                    const uint64_t xf0 = rx[0] & fan_m[0];
                    const uint64_t xf1 = rx[1] & fan_m[1];
                    const int a = __builtin_popcountll(xf0 & rz[0]) + __builtin_popcountll(xf1 & rz[1]);
                    const int b = __builtin_popcountll(xf0 & ~rz[0]) + __builtin_popcountll(xf1 & ~rz[1]);
                    sg_base[r] ^= static_cast<uint8_t>(fan_in_cx_flip_parity(a, b, xk_old));
                    rz[0] ^= fan_m[0];
                    rz[1] ^= fan_m[1];
                }
                if (kw == 0) { rx[0] &= nkb; rz[0] &= nkb; } else { rx[1] &= nkb; rz[1] &= nkb; }
            }
        }
    }
}

void CompactTableau::apply_fan_cx_sparse(int skip_wire, int j0,
                                         const uint64_t* __restrict__ fan_m) {
    const int stride = nw_;
    const int anw = active_nw_;
    int n_fan = 0;
    int* __restrict__ fan_w = sp_fan_w_.data();
    uint64_t* __restrict__ fan_v = sp_fan_v_.data();
    for (int w = 0; w < anw; ++w) {
        if (fan_m[w]) { fan_w[n_fan] = w; fan_v[n_fan] = fan_m[w]; ++n_fan; }
    }

    const int kw = j0 >> 6;
    const uint64_t kb = uint64_t(1) << (j0 & 63);
    const uint64_t nkb = ~kb;
    const int n_aw = static_cast<int>(active_wires_.size());
    const int* __restrict__ aw = active_wires_.data();
    uint64_t* __restrict__ rx_base = rx_.data();
    uint64_t* __restrict__ rz_base = rz_.data();
    uint8_t* __restrict__ sg_base = sign_.data();

    for (int ai = 0; ai < n_aw; ++ai) {
        const int q = aw[ai];
        if (q == skip_wire) continue;
        for (int r = 2 * q; r < 2 * q + 2; ++r) {
            uint64_t* __restrict__ rx = rx_base + static_cast<size_t>(r) * stride;
            uint64_t* __restrict__ rz = rz_base + static_cast<size_t>(r) * stride;
            if (rz[kw] & kb) {
                const int xk_old = (rx[kw] & kb) ? 1 : 0;
                int a = 0, b = 0;
                for (int i = 0; i < n_fan; ++i) {
                    const int w = fan_w[i];
                    const uint64_t fm = fan_v[i];
                    const uint64_t xf = rx[w] & fm;
                    if (xf) {
                        a += __builtin_popcountll(xf & rz[w]);
                        b += __builtin_popcountll(xf & ~rz[w]);
                    }
                    rz[w] ^= fm;
                }
                sg_base[r] ^= static_cast<uint8_t>(fan_in_cx_flip_parity(a, b, xk_old));
            }
            rx[kw] &= nkb;
            rz[kw] &= nkb;
        }
    }
}

// ── Measurement ─────────────────────────────────────────────────────────────

int CompactTableau::measure_wire(int orig_q, bool retire, bool gates_feedback,
                                 int d_in, int& out_m_depth) {
    // Fast path: untouched data wire is still in |0> (deterministic outcome 0).
    if (orig_q < q_count_ && wire_state_[orig_q] == 0) {
        if (retire) wire_state_[orig_q] = 2;
        out_m_depth = gates_feedback ? d_in : 0;
        ++n_dd_steps_;
        return 0;
    }

    const int p = find_wire(orig_q);
    if (p < 0) throw std::logic_error("CompactTableau::measure_wire: wire not active");

    const int stride = nw_;
    const int anw = active_nw_;
    const size_t pr = static_cast<size_t>(2 * p + 1) * stride;
    std::copy_n(&rx_[pr], anw, px_.data());
    std::copy_n(&rz_[pr], anw, pz_.data());
    const uint8_t psign = sign_[2 * p + 1];

    // ── Case 1: Anticommuting with stabilizer Z_i (i in S) ──────────────────
    const int ac_col = first_set_bit(px_.data(), stab_mask_.data(), anw);
    if (ac_col >= 0) {
        int outcome = 0;
        if (orig_q >= q_count_) {
            outcome = 0;  // Gadget injection measurement: force 0 (matches PBC-MinMem).
        } else {
            std::uniform_int_distribution<int> coin(0, 1);
            outcome = coin(rng_);
        }

        if (outcome != 0) {
            const int d_ac = col_fb_depth_[ac_col];
            d_in = std::max(d_in, d_ac);
            wire_fb_depth_[p] = std::max(wire_fb_depth_[p], d_ac);
        }
        out_m_depth = gates_feedback ? d_in : 0;

        // Build Hermitian H_P = -i Z_i P (over active words 0..anw-1).
        std::copy_n(px_.data(), anw, hx_.data());
        std::copy_n(pz_.data(), anw, hz_.data());
        uint8_t hsign = psign;
        if (get_bit(hz_.data(), ac_col)) hsign ^= 1;
        hz_[ac_col >> 6] ^= (uint64_t(1) << (ac_col & 63));

        const int ac_w = ac_col >> 6;
        const uint64_t ac_bit = uint64_t(1) << (ac_col & 63);
        const uint64_t ac_nbit = ~ac_bit;
        const uint8_t o_u8 = static_cast<uint8_t>(outcome);
        const int n_aw = static_cast<int>(active_wires_.size());

        for (int ai = 0; ai < n_aw; ++ai) {
            const int q = active_wires_[ai];
            if (q == p) continue;
            for (int r = 2 * q; r < 2 * q + 2; ++r) {
                uint64_t* rrx = &rx_[static_cast<size_t>(r) * stride];
                uint64_t* rrz = &rz_[static_cast<size_t>(r) * stride];
                if (rrx[ac_w] & ac_bit) {
                    row_mul_into(rrx, rrz, sign_[r], hx_.data(), hz_.data(), hsign, anw, 3);
                    sign_[r] ^= o_u8;
                }
                rrz[ac_w] &= ac_nbit;
            }
        }

        if (retire) {
            clear_bit(stab_mask_.data(), ac_col);
            col_fb_depth_[ac_col] = 0;
            free_col(ac_col);
            reclaim_wire(orig_q, p);
        } else {
            set_identity_wire_col(p, ac_col);
            sign_[2 * p + 1] = o_u8;
            col_fb_depth_[ac_col] = out_m_depth;
        }
        ++n_ac_steps_;
        return outcome;
    }

    // ── Check magic-register support ────────────────────────────────────────
    bool has_magic = false;
    for (int w = 0; w < anw; ++w) {
        if ((px_[w] | pz_[w]) & (unprep_mask_[w] | prep_mask_[w])) {
            has_magic = true;
            break;
        }
    }

    // ── Case 2: Quantum measurement on magic register ───────────────────────
    if (has_magic) {
        // 1. Collect all unprepared magic blocks touched by P and verify capacity first.
        to_activate_blocks_.clear();
        int n_new = 0;
        for (int w = 0; w < anw; ++w) {
            uint64_t m = (px_[w] | pz_[w]) & unprep_mask_[w];
            while (m) {
                const int col = (w << 6) + __builtin_ctzll(m);
                m &= m - 1;
                const int bi = col_block_[col];
                if (std::find(to_activate_blocks_.begin(), to_activate_blocks_.end(), bi) ==
                    to_activate_blocks_.end()) {
                    to_activate_blocks_.push_back(bi);
                    const int bsz = (bi >= 0 && bi < static_cast<int>(meta_->blocks.size()))
                                        ? meta_->blocks[bi].size : 1;
                    n_new += bsz;
                }
            }
        }
        if (cfg_->backend) {
            if (n_live_be_ + n_new > backend_limit_) {
                throw std::runtime_error(
                    "live backend: requested register exceeds configured capacity");
            }
        } else if (!cfg_->dummy && n_live_be_ + n_new > backend_limit_) {
            throw std::runtime_error(
                "statevector mode (compressed): live magic register exceeds configured capacity");
        }

        if (to_activate_blocks_.size() > 1) {
            std::sort(to_activate_blocks_.begin(), to_activate_blocks_.end(),
                      [&](int a, int b) {
                          const int fa = (a >= 0 && a < static_cast<int>(meta_->blocks.size()))
                                             ? meta_->blocks[a].first : a;
                          const int fb = (b >= 0 && b < static_cast<int>(meta_->blocks.size()))
                                             ? meta_->blocks[b].first : b;
                          return fa < fb;
                      });
        }
        for (size_t i = 0; i < to_activate_blocks_.size(); ++i) {
            activate_block(to_activate_blocks_[i], i + 1 == to_activate_blocks_.size());
        }

        // 2. Build compact backend masks and column-space basis-change masks.
        std::fill_n(sh_mask_.data(), anw, 0);
        std::fill_n(bh_mask_.data(), anw, 0);
        std::fill_n(fan_mask_.data(), anw, 0);
        int k_be = -1;
        int k_col = -1;
        int s_P = 0;
        int o_be = 0;
        int o_p = 0;
        if (n_live_be_ <= 64) {
            uint64_t x_mask = 0, y_mask = 0, live_sup = 0;
            for (int w = 0; w < anw; ++w) {
                const uint64_t sup = (px_[w] | pz_[w]) & prep_mask_[w];
                const uint64_t xm = px_[w] & ~pz_[w] & prep_mask_[w];
                const uint64_t ym = px_[w] & pz_[w] & prep_mask_[w];
                sh_mask_[w] = ym;
                bh_mask_[w] = xm | ym;
                stab_clean_mask_[w] = pz_[w] & stab_mask_[w];

                uint64_t m = sup;
                while (m) {
                    const int col = (w << 6) + __builtin_ctzll(m);
                    m &= m - 1;
                    const int s = col_to_be_slot_[col];
                    const uint64_t sb = uint64_t(1) << s;
                    live_sup |= sb;
                    if ((xm >> (col & 63)) & 1ULL) x_mask |= sb;
                    if ((ym >> (col & 63)) & 1ULL) y_mask |= sb;
                }
            }

            // Record Scheme-1 compiled circuit resource stats (live register support).
            if (cfg_->compute_stats) {
                const int nX = __builtin_popcountll(x_mask);
                const int nY = __builtin_popcountll(y_mask);
                const int nZ = __builtin_popcountll(live_sup & ~(x_mask | y_mask));
                const int w_tot = nX + nZ + nY;
                compiled_cx_ += static_cast<double>(w_tot);
                compiled_hs_ += static_cast<double>(2 + 2 * nZ + 4 * nY);
                compiled_depth_ += static_cast<double>(3 + nX + 3 * nZ + 4 * nY);
                sum_magic_weight_ += static_cast<double>(w_tot);
                if (w_tot > max_magic_weight_) max_magic_weight_ = w_tot;
            }

            // 3. Choose pivot in backend compact coordinates.
            k_be = select_pivot_slot(p, live_sup, x_mask, y_mask);
            k_col = be_slot_to_col_[k_be];
            const uint64_t other_mask = live_sup & ~(uint64_t(1) << k_be);

            for (int w = 0; w < anw; ++w) fan_mask_[w] = stab_clean_mask_[w];
            {
                uint64_t m = other_mask;
                while (m) {
                    const int s = __builtin_ctzll(m);
                    m &= m - 1;
                    set_bit(fan_mask_.data(), be_slot_to_col_[s]);
                }
            }

            // 4. Sign after Y -> -Z (each Y contributes a factor of -1).
            s_P = static_cast<int>(psign) ^ (__builtin_popcountll(y_mask) & 1);
            out_m_depth = gates_feedback ? (d_in + 1) : 0;

            // 5. Execute quantum measurement.
            if (cfg_->dummy) {
                // Exact RNG parity with run_pbc / compiling_mbqc dummy mode.
                std::uniform_int_distribution<int> coin(0, 1);
                o_p = coin(rng_);
                o_be = o_p ^ s_P;
            } else {
                std::uniform_real_distribution<double> dist(0.0, 1.0);
                if (eager_rng_ && first_qm_ && meta_->full_t > 1) (void)dist(rng_);
                if (cfg_->backend) {
                    const int b = cfg_->backend->measure_release(
                        {n_live_be_, k_be, x_mask, y_mask, other_mask, dist(rng_), s_P == 1,
                         gates_feedback, out_m_depth});
                    if (b != 0 && b != 1)
                        throw std::runtime_error("live backend: expected a binary measurement");
                    o_be = b;
                } else {
                    o_be = measure_sv_builtin(k_be, x_mask, y_mask, other_mask, s_P ? 2 : 0, dist);
                }
                o_p = o_be ^ s_P;
            }
        } else {
            if (!cfg_->dummy)
                throw std::logic_error("CompactTableau: n_live_be_ > 64 requires dummy mode");
            wide_sup_slots_.clear();
            int nX = 0, nY = 0, nZ = 0;
            for (int w = 0; w < anw; ++w) {
                const uint64_t sup = (px_[w] | pz_[w]) & prep_mask_[w];
                const uint64_t xm = px_[w] & ~pz_[w] & prep_mask_[w];
                const uint64_t ym = px_[w] & pz_[w] & prep_mask_[w];
                const uint64_t zm = ~px_[w] & pz_[w] & prep_mask_[w];
                sh_mask_[w] = ym;
                bh_mask_[w] = xm | ym;
                stab_clean_mask_[w] = pz_[w] & stab_mask_[w];
                fan_mask_[w] = stab_clean_mask_[w] | sup;
                nX += __builtin_popcountll(xm);
                nY += __builtin_popcountll(ym);
                nZ += __builtin_popcountll(zm);

                uint64_t m = sup;
                while (m) {
                    const int col = (w << 6) + __builtin_ctzll(m);
                    m &= m - 1;
                    wide_sup_slots_.push_back(col_to_be_slot_[col]);
                }
            }

            if (cfg_->compute_stats) {
                const int w_tot = nX + nZ + nY;
                compiled_cx_ += static_cast<double>(w_tot);
                compiled_hs_ += static_cast<double>(2 + 2 * nZ + 4 * nY);
                compiled_depth_ += static_cast<double>(3 + nX + 3 * nZ + 4 * nY);
                sum_magic_weight_ += static_cast<double>(w_tot);
                if (w_tot > max_magic_weight_) max_magic_weight_ = w_tot;
            }

            k_be = select_pivot_slot_wide(wide_sup_slots_);
            k_col = be_slot_to_col_[k_be];
            clear_bit(fan_mask_.data(), k_col);

            s_P = static_cast<int>(psign) ^ (nY & 1);
            out_m_depth = gates_feedback ? (d_in + 1) : 0;

            std::uniform_int_distribution<int> coin(0, 1);
            o_p = coin(rng_);
            o_be = o_p ^ s_P;
        }
        first_qm_ = true;

        // 6. Single-pass virtual column conjugation + projection of k_col onto |o_be>.
        if (anw == 1) {
            apply_col_update_and_project<1>(p, k_col, o_be, true,
                                            sh_mask_.data(), bh_mask_.data(), fan_mask_.data());
        } else if (anw == 2) {
            apply_col_update_and_project<2>(p, k_col, o_be, true,
                                            sh_mask_.data(), bh_mask_.data(), fan_mask_.data());
        } else {
            apply_col_update_sparse(p, k_col, o_be, true,
                                    sh_mask_.data(), bh_mask_.data(), fan_mask_.data());
        }

        // 7. Compact backend slot indices (> k_be shift down by 1).
        --n_live_be_;
        for (int s = k_be; s < n_live_be_; ++s) {
            const int c = be_slot_to_col_[s + 1];
            be_slot_to_col_[s] = c;
            slot_birth_[s] = slot_birth_[s + 1];
            col_to_be_slot_[c] = s;
        }
        clear_bit(prep_mask_.data(), k_col);
        col_orig_magic_[k_col] = -1;
        col_block_[k_col] = -1;
        col_to_be_slot_[k_col] = -1;

        if (retire) {
            col_fb_depth_[k_col] = 0;
            free_col(k_col);
            reclaim_wire(orig_q, p);
        } else {
            set_bit(stab_mask_.data(), k_col);
            set_identity_wire_col(p, k_col);
            sign_[2 * p + 1] = static_cast<uint8_t>(o_p);
            col_fb_depth_[k_col] = out_m_depth;
        }
        ++n_qm_;
        return o_p;
    }

    // ── Case 3: Deterministic (pure Z on stabilizer columns S) ──────────────
    const int o_p = static_cast<int>(psign);
    out_m_depth = gates_feedback ? d_in : 0;
    if (retire) {
        const int j0 = first_set_bit(pz_.data(), stab_mask_.data(), anw);
        if (j0 >= 0) {
            for (int w = 0; w < anw; ++w) fan_mask_[w] = pz_[w] & stab_mask_[w];
            clear_bit(fan_mask_.data(), j0);
            if (anw == 1) {
                apply_fan_cx_and_clear_z<1>(p, j0, fan_mask_.data());
            } else if (anw == 2) {
                apply_fan_cx_and_clear_z<2>(p, j0, fan_mask_.data());
            } else {
                apply_fan_cx_sparse(p, j0, fan_mask_.data());
            }
            clear_bit(stab_mask_.data(), j0);
            col_fb_depth_[j0] = 0;
            free_col(j0);
        }
        reclaim_wire(orig_q, p);
    }
    ++n_dd_steps_;
    return o_p;
}

// ── Extensions E2, E1, E5: Direct RZ, In-place Reset, Stochastic Pauli Noise ─

void CompactTableau::apply_direct_rz(int orig_q, double theta) {
    if (std::abs(theta) < 1e-15) return;
    if (orig_q < q_count_ && wire_state_[orig_q] == 0) return;  // Z|0> = +|0> (global phase)
    if (cfg_->backend) {
        throw std::logic_error("--sim-direct-rz requires built-in statevector (no external LiveBackend)");
    }
    const int p = find_wire(orig_q);
    if (p < 0) throw std::logic_error("CompactTableau::apply_direct_rz: wire not active");

    const int stride = nw_;
    const int anw = active_nw_;
    const size_t pr = static_cast<size_t>(2 * p + 1) * stride;
    std::copy_n(&rx_[pr], anw, px_.data());
    std::copy_n(&rz_[pr], anw, pz_.data());
    uint8_t psign = sign_[2 * p + 1];

    // Activate any unprepared magic blocks touched by P (for mixed CS/CCZ + direct-rz).
    to_activate_blocks_.clear();
    int n_new_blk = 0;
    for (int w = 0; w < anw; ++w) {
        uint64_t m = (px_[w] | pz_[w]) & unprep_mask_[w];
        while (m) {
            const int col = (w << 6) + __builtin_ctzll(m);
            m &= m - 1;
            const int bi = col_block_[col];
            if (std::find(to_activate_blocks_.begin(), to_activate_blocks_.end(), bi) ==
                to_activate_blocks_.end()) {
                to_activate_blocks_.push_back(bi);
                const int bsz = (bi >= 0 && bi < static_cast<int>(meta_->blocks.size()))
                                    ? meta_->blocks[bi].size : 1;
                n_new_blk += bsz;
            }
        }
    }
    if (n_new_blk > 0) {
        if (!cfg_->dummy && n_live_be_ + n_new_blk > backend_limit_) {
            throw std::runtime_error("direct-rz: live register exceeds configured capacity");
        }
        for (int bi : to_activate_blocks_) activate_block(bi, false);
    }

    // Collect live magic support (xm_be, zm_be) in compact backend coordinates.
    uint64_t xm_be = 0, zm_be = 0;
    for (int w = 0; w < anw; ++w) {
        uint64_t m = (px_[w] | pz_[w]) & prep_mask_[w];
        while (m) {
            const int bit = __builtin_ctzll(m);
            m &= m - 1;
            const int col = (w << 6) + bit;
            const int s = col_to_be_slot_[col];
            const uint64_t sb = uint64_t(1) << s;
            if ((px_[w] >> bit) & 1ULL) xm_be |= sb;
            if ((pz_[w] >> bit) & 1ULL) zm_be |= sb;
        }
    }

    const int j0 = first_set_bit(px_.data(), stab_mask_.data(), anw);
    const double half_theta = 0.5 * theta;

    // Subcase A: Zero X/Y support on S -> P_S acts as +1 on |0>_S.
    // Apply exp(-i * half_theta * (-1)^psign * P_M) in-place with ZERO new live qubits!
    if (j0 < 0) {
        if ((xm_be | zm_be) == 0) return;  // Pure global phase
        if (cfg_->dummy) return;
        materialize_deferred();
        if (cfg_->sv_fp32) {
            sv_f32_apply_pauli_rot_inplace(amps_f32_.data(), amps_f32_.size(),
                                           xm_be, zm_be, half_theta, static_cast<int>(psign),
                                           cfg_->sv_threads);
        } else {
            sv_apply_pauli_rot_inplace(amps_.data(), amps_.size(),
                                       xm_be, zm_be, half_theta, static_cast<int>(psign),
                                       cfg_->sv_threads);
        }
        return;
    }

    // Subcase B: X/Y support on S -> reduce S-support to single X_{j0} via |0>_S-preserving
    // right-Clifford U_S = (prod S_k^dag) * (prod CX_{j0 -> k}), then promote j0 into M_prep!
    if (!cfg_->dummy && n_live_be_ + 1 > backend_limit_) {
        throw std::runtime_error(
            "direct-rz: live register needs " + std::to_string(n_live_be_ + 1) +
            " qubits, exceeding configured limit " + std::to_string(backend_limit_));
    }

    // Step B1: S_k^dag on all k in S with Y_k (turns Y_k -> -X_k while preserving |0>_S).
    int ny_s = 0;
    int n_sh = 0;
    for (int w = 0; w < anw; ++w) {
        const uint64_t ym = px_[w] & pz_[w] & stab_mask_[w];
        if (ym) {
            sp_sh_w_[n_sh] = w;
            sp_sh_v_[n_sh] = ym;
            ++n_sh;
            ny_s += __builtin_popcountll(ym);
        }
    }
    const int n_aw = static_cast<int>(active_wires_.size());
    const int* __restrict__ aw = active_wires_.data();
    if (n_sh > 0) {
        for (int ai = 0; ai < n_aw; ++ai) {
            const int q = aw[ai];
            for (int r = 2 * q; r < 2 * q + 2; ++r) {
                uint64_t* __restrict__ rx = &rx_[static_cast<size_t>(r) * stride];
                uint64_t* __restrict__ rz = &rz_[static_cast<size_t>(r) * stride];
                int fl = 0;
                for (int i = 0; i < n_sh; ++i) {
                    const int w = sp_sh_w_[i];
                    const uint64_t xs = rx[w] & sp_sh_v_[i];
                    if (xs) {
                        fl ^= __builtin_popcountll(xs & rz[w]);
                        rz[w] ^= xs;
                    }
                }
                sign_[r] ^= static_cast<uint8_t>(fl & 1);
            }
        }
        psign ^= static_cast<uint8_t>(ny_s & 1);
    }

    // Step B2: CX_{j0 -> k} for all other k in S with X_k (clears X_k while preserving |0>_S).
    wide_sup_slots_.clear();
    for (int w = 0; w < anw; ++w) {
        uint64_t xm = px_[w] & stab_mask_[w];
        if (w == (j0 >> 6)) xm &= ~(uint64_t(1) << (j0 & 63));
        while (xm) {
            const int bit = __builtin_ctzll(xm);
            xm &= xm - 1;
            wide_sup_slots_.push_back((w << 6) + bit);
        }
    }
    if (!wide_sup_slots_.empty()) {
        const int j0_w = j0 >> 6;
        const int j0_b = j0 & 63;
        const uint64_t j0_bit = uint64_t(1) << j0_b;
        for (int ai = 0; ai < n_aw; ++ai) {
            const int q = aw[ai];
            for (int r = 2 * q; r < 2 * q + 2; ++r) {
                uint64_t* __restrict__ rx = &rx_[static_cast<size_t>(r) * stride];
                uint64_t* __restrict__ rz = &rz_[static_cast<size_t>(r) * stride];
                const int xc = (rx[j0_w] & j0_bit) ? 1 : 0;
                int zc = (rz[j0_w] & j0_bit) ? 1 : 0;
                uint8_t fl = 0;
                for (int kc : wide_sup_slots_) {
                    const int kw = kc >> 6;
                    const uint64_t kbit = uint64_t(1) << (kc & 63);
                    const int xt = (rx[kw] & kbit) ? 1 : 0;
                    const int zt = (rz[kw] & kbit) ? 1 : 0;
                    if (xc & zt & (~(zc ^ xt) & 1)) fl ^= 1;
                    if (xc) rx[kw] ^= kbit;
                    if (zt) { rz[j0_w] ^= j0_bit; zc ^= 1; }
                }
                sign_[r] ^= fl;
            }
        }
    }

    // Step B3: Promote column j0 from S (|0>) into M_prep as compact slot s_new = n_live_be_.
    clear_bit(stab_mask_.data(), j0);
    set_bit(prep_mask_.data(), j0);
    if (n_live_be_ >= static_cast<int>(be_slot_to_col_.size())) {
        const size_t nsz = be_slot_to_col_.size() * 2 + 64;
        be_slot_to_col_.resize(nsz, -1);
        slot_birth_.resize(nsz, 0);
    }
    col_to_be_slot_[j0] = n_live_be_;
    be_slot_to_col_[n_live_be_] = j0;
    slot_birth_[n_live_be_] = n_qm_;
    ++n_live_be_;
    if (n_live_be_ > peak_live_) peak_live_ = n_live_be_;

    if (cfg_->dummy) return;
    materialize_deferred();

    if (cfg_->sv_fp32) {
        if (amps_f32_.empty()) {
            const float c = static_cast<float>(std::cos(half_theta));
            const float s = static_cast<float>(psign ? std::sin(half_theta) : -std::sin(half_theta));
            amps_f32_.resize(2);
            amps_f32_[0] = {c, 0.0f};
            amps_f32_[1] = {0.0f, s};
        } else {
            const size_t d_old = amps_f32_.size();
            scratch_amps_f32_.resize(d_old << 1);
            sv_f32_promote_pauli_rot(amps_f32_.data(), d_old, xm_be, zm_be,
                                     half_theta, static_cast<int>(psign),
                                     scratch_amps_f32_.data(), cfg_->sv_threads);
            amps_f32_.swap(scratch_amps_f32_);
        }
    } else {
        if (amps_.empty()) {
            const double c = std::cos(half_theta);
            const double s = psign ? std::sin(half_theta) : -std::sin(half_theta);
            amps_.resize(2);
            amps_[0] = {c, 0.0};
            amps_[1] = {0.0, s};
        } else {
            const size_t d_old = amps_.size();
            scratch_amps_.resize(d_old << 1);
            sv_promote_pauli_rot(amps_.data(), d_old, xm_be, zm_be,
                                 half_theta, static_cast<int>(psign),
                                 scratch_amps_.data(), cfg_->sv_threads);
            amps_.swap(scratch_amps_);
        }
    }
}

void CompactTableau::apply_reset(int orig_q) {
    if (orig_q < 0 || orig_q >= q_count_) {
        throw std::logic_error("CompactTableau::apply_reset: invalid data wire");
    }
    if (wire_state_[orig_q] == 1) {
        int dummy_depth = 0;
        (void)measure_wire(orig_q, /*retire=*/true, false, 0, dummy_depth);
    }
    wire_state_[orig_q] = 0;  // Back to untouched |0>
    wire_fb_depth_[orig_q] = 0;
}

void CompactTableau::apply_pauli_noise(int orig_q, double px, double py, double pz) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double u = dist(rng_);
    if (u < px) {
        const int p = ensure_wire(orig_q);
        sign_[2 * p + 1] ^= 1;  // X flips Z_p
    } else if (u < px + py) {
        const int p = ensure_wire(orig_q);
        sign_[2 * p] ^= 1;      // Y flips X_p and Z_p
        sign_[2 * p + 1] ^= 1;
    } else if (u < px + py + pz) {
        if (orig_q < q_count_ && wire_state_[orig_q] == 0) return;  // Z|0> = +|0>
        const int p = find_wire(orig_q);
        if (p >= 0) sign_[2 * p] ^= 1;  // Z flips X_p
    }
}

// ── Full shot runner ────────────────────────────────────────────────────────

CompactShotResult CompactTableau::run_shot(const CompactPatternMeta& meta,
                                           const CompactShotConfig& cfg,
                                           unsigned shot_seed) {
    if (!meta.pattern) throw std::logic_error("CompactTableau::run_shot: null pattern");
    const MbqcPattern& pat = *meta.pattern;

    struct ShotGuard {
        LiveBackend* dev;
        ~ShotGuard() { if (dev) dev->end_shot(); }
    } guard{cfg.backend};

    if (cfg.backend) {
        if (cfg.dummy) throw std::invalid_argument("live backend requires compressed execution");
        cfg.backend->begin_shot();
    }

    init_from_meta(meta, cfg, shot_seed);

    const int n_gates = static_cast<int>(pat.gates.size());
    const int n_meas = static_cast<int>(pat.measurements.size());
    int gk = meta.prefix_valid ? meta.prefix_gate_end : 0;
    int mk = 0;

    if (cfg.batch_readout != BatchReadoutMode::Off) {
        // ── Exact Causal-DAG Parallel Commuting-Batch Execution ──────────────
        enum class NodeKind : uint8_t { Gate, Read, Corr };
        struct DagNode {
            NodeKind kind;
            int idx;
        };
        std::vector<DagNode> nodes;
        nodes.reserve(static_cast<size_t>((n_gates - gk) + 2 * n_meas));
        std::vector<int> meas_out_pos(static_cast<size_t>(n_meas), -1);
        int total_outputs = 0;
        for (int i = 0; i < n_meas; ++i) {
            if (pat.measurements[static_cast<size_t>(i)].output) {
                meas_out_pos[static_cast<size_t>(i)] = total_outputs++;
            }
        }
        outcome_str_.assign(static_cast<size_t>(total_outputs), '0');

        const int total_wires = pat.q_count + pat.t_count;
        std::vector<int> last_on_wire(static_cast<size_t>(std::max(1, total_wires)), -1);
        std::vector<int> writer_cbit(static_cast<size_t>(std::max(1, pat.num_cbits)), -1);
        std::vector<std::vector<int>> readers_cbit(static_cast<size_t>(std::max(1, pat.num_cbits)));
        std::vector<int> meas_read_node(static_cast<size_t>(n_meas), -1);
        std::vector<std::vector<int>> adj;
        std::vector<int> indeg;

        auto add_edge = [&](int u, int v) {
            if (u < 0 || u == v) return;
            auto& lst = adj[static_cast<size_t>(u)];
            if (std::find(lst.begin(), lst.end(), v) == lst.end()) {
                lst.push_back(v);
                ++indeg[static_cast<size_t>(v)];
            }
        };
        auto touch_wire = [&](int w, int nid) {
            if (w < 0 || w >= total_wires) return;
            add_edge(last_on_wire[static_cast<size_t>(w)], nid);
            last_on_wire[static_cast<size_t>(w)] = nid;
        };
        auto read_cbit_dep = [&](int b, int nid) {
            if (b < 0 || b >= static_cast<int>(writer_cbit.size())) return;
            add_edge(writer_cbit[static_cast<size_t>(b)], nid);
            readers_cbit[static_cast<size_t>(b)].push_back(nid);
        };
        auto write_cbit_dep = [&](int b, int nid) {
            if (b < 0 || b >= static_cast<int>(writer_cbit.size())) return;
            // Serialize against prior writer (WAW) and all prior readers (WAR).
            add_edge(writer_cbit[static_cast<size_t>(b)], nid);
            for (int r : readers_cbit[static_cast<size_t>(b)]) add_edge(r, nid);
            readers_cbit[static_cast<size_t>(b)].clear();
            writer_cbit[static_cast<size_t>(b)] = nid;
        };

        int g_it = gk, m_it = 0;
        while (g_it < n_gates || m_it < n_meas) {
            if (g_it < n_gates &&
                (m_it >= n_meas ||
                 pat.gates[static_cast<size_t>(g_it)].circuit_pos <
                     pat.measurements[static_cast<size_t>(m_it)].circuit_pos)) {
                const int nid = static_cast<int>(nodes.size());
                const auto& g = pat.gates[static_cast<size_t>(g_it)];
                nodes.push_back({NodeKind::Gate, g_it});
                adj.emplace_back();
                indeg.push_back(0);
                touch_wire(g.a, nid);
                if (g.op == 'c') touch_wire(g.b, nid);
                ++g_it;
            } else {
                const auto& m = pat.measurements[static_cast<size_t>(m_it)];
                const int read_id = static_cast<int>(nodes.size());
                nodes.push_back({NodeKind::Read, m_it});
                meas_read_node[static_cast<size_t>(m_it)] = read_id;
                adj.emplace_back();
                indeg.push_back(0);
                touch_wire(m.qubit_idx, read_id);
                for (int b : m.cond) read_cbit_dep(b, read_id);
                if (m.cbit >= 0) write_cbit_dep(m.cbit, read_id);

                if (!m.corrections.empty()) {
                    const int corr_id = static_cast<int>(nodes.size());
                    nodes.push_back({NodeKind::Corr, m_it});
                    adj.emplace_back();
                    indeg.push_back(0);
                    add_edge(read_id, corr_id);
                    for (const auto& c : m.corrections) {
                        for (int b : c.cond) read_cbit_dep(b, corr_id);
                        if (c.op != 'f') {
                            touch_wire(c.a, corr_id);
                            if (c.op == 'c') touch_wire(c.b, corr_id);
                        }
                    }
                }
                ++m_it;
            }
        }

        const int N = static_cast<int>(nodes.size());
        std::vector<uint8_t> done(static_cast<size_t>(N), 0);
        std::priority_queue<int, std::vector<int>, std::greater<int>> ready;
        for (int i = 0; i < N; ++i) {
            if (indeg[static_cast<size_t>(i)] == 0) ready.push(i);
        }

        auto complete_node = [&](int u) {
            done[static_cast<size_t>(u)] = 1;
            for (int v : adj[static_cast<size_t>(u)]) {
                if (--indeg[static_cast<size_t>(v)] == 0) ready.push(v);
            }
        };

        auto is_read_classical = [&](int mi) -> bool {
            const auto& m = pat.measurements[static_cast<size_t>(mi)];
            for (int b : m.cond) {
                if (cbits_[static_cast<size_t>(b)] != 1) return true;
            }
            if (m.qubit_idx < q_count_ && wire_state_[static_cast<size_t>(m.qubit_idx)] == 0)
                return true;
            const int p = find_wire(m.qubit_idx);
            if (p < 0) return true;
            const size_t pr = static_cast<size_t>(2 * p + 1) * nw_;
            const int anw = active_nw_;
            if (first_set_bit(&rx_[pr], stab_mask_.data(), anw) >= 0) return true;
            for (int w = 0; w < anw; ++w) {
                if ((rx_[pr + w] | rz_[pr + w]) & (unprep_mask_[w] | prep_mask_[w]))
                    return false;
            }
            return true;
        };

        auto has_unprep_block = [&](int mi) -> bool {
            const auto& m = pat.measurements[static_cast<size_t>(mi)];
            const int p = find_wire(m.qubit_idx);
            if (p < 0) return false;
            const size_t pr = static_cast<size_t>(2 * p + 1) * nw_;
            const int anw = active_nw_;
            for (int w = 0; w < anw; ++w) {
                if ((rx_[pr + w] | rz_[pr + w]) & unprep_mask_[w]) return true;
            }
            return false;
        };

        auto collect_unprep_blocks = [&](int mi, std::vector<int>& out_blocks) {
            const auto& m = pat.measurements[static_cast<size_t>(mi)];
            const int p = find_wire(m.qubit_idx);
            if (p < 0) return;
            const size_t pr = static_cast<size_t>(2 * p + 1) * nw_;
            const int anw = active_nw_;
            for (int w = 0; w < anw; ++w) {
                uint64_t mask = (rx_[pr + w] | rz_[pr + w]) & unprep_mask_[w];
                while (mask) {
                    const int col = (w << 6) + __builtin_ctzll(mask);
                    mask &= mask - 1ULL;
                    const int bi = col_block_[static_cast<size_t>(col)];
                    if (std::find(out_blocks.begin(), out_blocks.end(), bi) == out_blocks.end())
                        out_blocks.push_back(bi);
                }
            }
        };

        auto exec_gate = [&](int gi) {
            const auto& g = pat.gates[static_cast<size_t>(gi)];
            switch (g.op) {
                case 'h': apply_h(ensure_wire(g.a)); break;
                case 's': apply_s(ensure_wire(g.a)); break;
                case 'd': apply_sdg(ensure_wire(g.a)); break;
                case 'c': {
                    const int wa = ensure_wire(g.a);
                    const int wb = ensure_wire(g.b);
                    apply_cx(wa, wb);
                    const int d = std::max(wire_fb_depth_[wa], wire_fb_depth_[wb]);
                    wire_fb_depth_[wa] = d;
                    wire_fb_depth_[wb] = d;
                    break;
                }
                case 'r':
                    apply_direct_rz(g.a, g.angle);
                    if (cfg.verify_symplectic && !verify_symplectic())
                        throw std::logic_error("CompactTableau: symplectic invariant violated after direct_rz!");
                    break;
                case '0': apply_reset(g.a); break;
                case 'n': apply_pauli_noise(g.a, g.px, g.py, g.pz); break;
            }
        };

        auto exec_corr = [&](int mi) {
            const auto& m = pat.measurements[static_cast<size_t>(mi)];
            const int m_depth = (m.cbit >= 0 && m.cbit < static_cast<int>(cbit_fb_depth_.size()))
                                    ? cbit_fb_depth_[static_cast<size_t>(m.cbit)] : 0;
            for (const auto& c : m.corrections) {
                if (c.op != 'f') {
                    int cd = m_depth;
                    for (int b : c.cond) {
                        if (b >= 0 && b < static_cast<int>(cbit_fb_depth_.size()))
                            cd = std::max(cd, cbit_fb_depth_[static_cast<size_t>(b)]);
                    }
                    const int wa = find_wire(c.a);
                    if (wa >= 0) wire_fb_depth_[wa] = std::max(wire_fb_depth_[wa], cd);
                    if (c.op == 'c') {
                        const int wb = find_wire(c.b);
                        if (wa >= 0 && wb >= 0) {
                            const int mx = std::max(wire_fb_depth_[wa], wire_fb_depth_[wb]);
                            wire_fb_depth_[wa] = wire_fb_depth_[wb] = std::max(mx, cd);
                        }
                    }
                }
                bool apply = true;
                for (int b : c.cond) {
                    if (b >= static_cast<int>(cbits_.size()) || cbits_[static_cast<size_t>(b)] < 0)
                        throw std::logic_error("compiling_mbqc: correction depends on an unmeasured bit");
                    if (cbits_[static_cast<size_t>(b)] != 1) { apply = false; break; }
                }
                if (!apply) continue;
                switch (c.op) {
                    case 'h': apply_h(ensure_wire(c.a)); break;
                    case 's': apply_s(ensure_wire(c.a)); break;
                    case 'c': {
                        const int wa = ensure_wire(c.a);
                        const int wb = ensure_wire(c.b);
                        apply_cx(wa, wb);
                        break;
                    }
                    case 'f': ++rus_failures_; break;
                    default: throw std::logic_error("compiling_mbqc: bad correction op");
                }
            }
        };

        auto exec_read_now = [&](int mi) {
            const auto& m = pat.measurements[static_cast<size_t>(mi)];
            bool run = true;
            for (int b : m.cond) {
                if (cbits_[static_cast<size_t>(b)] < 0)
                    throw std::logic_error("run_one_shot_mbqc: condition on an unmeasured bit");
                if (cbits_[static_cast<size_t>(b)] != 1) { run = false; break; }
            }
            if (!run) {
                if (m.cbit >= 0) cbits_[static_cast<size_t>(m.cbit)] = 0;
                return;
            }
            const int mw = find_wire(m.qubit_idx);
            int d_in = (mw >= 0) ? wire_fb_depth_[mw] : 0;
            for (int b : m.cond) {
                if (b >= 0 && b < static_cast<int>(cbit_fb_depth_.size()))
                    d_in = std::max(d_in, cbit_fb_depth_[static_cast<size_t>(b)]);
            }
            const bool retire = m.retire_on_measure ||
                                (meta.has_last_use &&
                                 m.circuit_pos >= pat.last_use[static_cast<size_t>(m.qubit_idx)]);
            int m_depth = 0;
            const int outcome = measure_wire(m.qubit_idx, retire, m.gates_feedback, d_in, m_depth);
            if (cfg.verify_symplectic && !verify_symplectic())
                throw std::logic_error("CompactTableau: symplectic invariant violated!");
            if (m.qubit_idx >= q_count_) ++n_gadget_meas_;
            if (m.output) {
                outcome_str_[static_cast<size_t>(meas_out_pos[static_cast<size_t>(mi)])] =
                    static_cast<char>('0' + outcome);
            }
            if (m.cbit >= 0) {
                cbits_[static_cast<size_t>(m.cbit)] = static_cast<int8_t>(outcome);
                cbit_fb_depth_[static_cast<size_t>(m.cbit)] = m_depth;
            }
        };

        const int w_cap_eff = cfg.dummy
            ? (cfg.batch_width_cap > 0 ? cfg.batch_width_cap : 1000000)
            : ((cfg.batch_width_cap > 0) ? std::min(cfg.batch_width_cap, backend_limit_) : backend_limit_);
        const int win_sz = std::max(32, 6 * std::min(w_cap_eff, 256));
        const bool strict_mode = (cfg.batch_readout == BatchReadoutMode::Strict);

        std::vector<int> ready_qreads;
        std::vector<int> cand_nodes;
        std::vector<int> batch_nodes;
        std::vector<int> batch_blocks;
        std::vector<int> req_blocks;
        std::vector<uint8_t> is_rq(static_cast<size_t>(N), 0);
        std::vector<uint8_t> in_cand(static_cast<size_t>(N), 0);
        int strict_cursor = 0;

        auto block_size_of = [&](int bi) -> int {
            return (bi >= 0 && bi < static_cast<int>(meta_->blocks.size()))
                       ? meta_->blocks[static_cast<size_t>(bi)].size : 1;
        };

        while (true) {
            // Phase 1: Drain all ready classical nodes (Gate, Corr, skipped/Case1/Case3 Read).
            ready_qreads.clear();
            while (!ready.empty()) {
                const int u = ready.top();
                ready.pop();
                if (done[static_cast<size_t>(u)]) continue;
                const auto& nd = nodes[static_cast<size_t>(u)];
                if (nd.kind == NodeKind::Gate) {
                    exec_gate(nd.idx);
                    complete_node(u);
                } else if (nd.kind == NodeKind::Corr) {
                    exec_corr(nd.idx);
                    complete_node(u);
                } else {
                    if (is_read_classical(nd.idx)) {
                        exec_read_now(nd.idx);
                        complete_node(u);
                    } else {
                        ready_qreads.push_back(u);
                    }
                }
            }
            if (ready_qreads.empty()) break;

            while (strict_cursor < N && done[static_cast<size_t>(strict_cursor)]) ++strict_cursor;
            std::sort(ready_qreads.begin(), ready_qreads.end());
            cand_nodes.clear();

            if (strict_mode) {
                for (int u : ready_qreads) is_rq[static_cast<size_t>(u)] = 1;
                for (int u = strict_cursor; u < N; ++u) {
                    if (done[static_cast<size_t>(u)]) continue;
                    const auto& nd = nodes[static_cast<size_t>(u)];
                    if (nd.kind == NodeKind::Read && is_rq[static_cast<size_t>(u)]) {
                        cand_nodes.push_back(u);
                        in_cand[static_cast<size_t>(u)] = 1;
                    } else if (nd.kind == NodeKind::Corr) {
                        const int rn = meas_read_node[static_cast<size_t>(nd.idx)];
                        if (rn >= 0 && in_cand[static_cast<size_t>(rn)]) continue;
                        break;
                    } else {
                        break;
                    }
                }
                for (int u : ready_qreads) is_rq[static_cast<size_t>(u)] = 0;
                for (int u : cand_nodes) in_cand[static_cast<size_t>(u)] = 0;
                if (cand_nodes.empty()) cand_nodes.push_back(ready_qreads.front());
            } else {
                const int win_end = std::min(N, strict_cursor + win_sz);
                for (int u : ready_qreads) {
                    if (u < win_end) cand_nodes.push_back(u);
                }
                if (cand_nodes.empty()) cand_nodes.push_back(ready_qreads.front());
                if (cand_nodes.size() > 1) {
                    // Prioritize ready reads requiring 0 newly prepared magic qubits first (zero-alloc partition).
                    std::stable_partition(cand_nodes.begin(), cand_nodes.end(), [&](int u) {
                        return !has_unprep_block(nodes[static_cast<size_t>(u)].idx);
                    });
                }
            }

            // Phase 2: Greedily assemble commuting batch respecting w_cap_eff.
            batch_nodes.clear();
            batch_blocks.clear();
            int batch_new_q = 0;
            for (int u : cand_nodes) {
                const int mi = nodes[static_cast<size_t>(u)].idx;
                req_blocks.clear();
                collect_unprep_blocks(mi, req_blocks);
                int add_q = 0;
                for (int bi : req_blocks) {
                    if (std::find(batch_blocks.begin(), batch_blocks.end(), bi) == batch_blocks.end())
                        add_q += block_size_of(bi);
                }
                const int proj_w = n_live_be_ + batch_new_q + add_q;
                if (!batch_nodes.empty() && proj_w > w_cap_eff) {
                    if (strict_mode) break;
                    continue;
                }
                batch_nodes.push_back(u);
                for (int bi : req_blocks) {
                    if (std::find(batch_blocks.begin(), batch_blocks.end(), bi) == batch_blocks.end()) {
                        batch_blocks.push_back(bi);
                        batch_new_q += block_size_of(bi);
                    }
                }
            }
            for (int u : ready_qreads) {
                if (std::find(batch_nodes.begin(), batch_nodes.end(), u) == batch_nodes.end())
                    ready.push(u);
            }

            // Phase 3: Execute the parallel batch round (one parallel prep + joint Clifford + one readout).
            std::sort(batch_blocks.begin(), batch_blocks.end(), [&](int a, int b) {
                const int fa = (a >= 0 && a < static_cast<int>(meta_->blocks.size()))
                                   ? meta_->blocks[static_cast<size_t>(a)].first : a;
                const int fb = (b >= 0 && b < static_cast<int>(meta_->blocks.size()))
                                   ? meta_->blocks[static_cast<size_t>(b)].first : b;
                return fa < fb;
            });

            if (cfg.backend) {
                if (n_live_be_ + batch_new_q > backend_limit_) {
                    throw std::runtime_error(
                        "live backend: requested register exceeds configured capacity");
                }
            } else if (!cfg.dummy && n_live_be_ + batch_new_q > backend_limit_) {
                throw std::runtime_error(
                    "statevector mode (compressed): live magic register exceeds configured capacity");
            }

            struct BatchGuard {
                LiveBackend* dev;
                ~BatchGuard() { if (dev) dev->end_batch_round(); }
            };
            if (cfg.backend) cfg.backend->begin_batch_round();
            BatchGuard bguard{cfg.backend};

            const bool allow_defer_last = (batch_nodes.size() == 1);
            for (size_t bi_idx = 0; bi_idx < batch_blocks.size(); ++bi_idx) {
                activate_block(batch_blocks[bi_idx],
                               allow_defer_last && (bi_idx + 1 == batch_blocks.size()));
            }
            for (int u : batch_nodes) {
                exec_read_now(nodes[static_cast<size_t>(u)].idx);
                complete_node(u);
            }
        }

        CompactShotResult res;
        res.outcome_str = std::move(outcome_str_);
        res.compiled_depth = compiled_depth_;
        res.compiled_hs = compiled_hs_;
        res.compiled_cx = compiled_cx_;
        res.sum_magic_weight = sum_magic_weight_;
        res.max_magic_weight = max_magic_weight_;
        res.n_proc = n_ac_steps_ + n_dd_steps_ + n_qm_;
        res.n_ac_steps = n_ac_steps_;
        res.n_dd_steps = n_dd_steps_;
        res.n_qm = n_qm_;
        res.n_gadget_meas = n_gadget_meas_;
        res.rus_failures = rus_failures_;
        res.peak_live = peak_live_;
        res.sv_max_live = cfg.dummy ? 0 : peak_live_;
        res.max_active_nw = max_active_nw_;
        res.max_active_wires = max_active_wires_;
        return res;
    }

    const bool use_tail = meta.tail_valid && !cfg.dummy &&
                          (cfg.backend != nullptr || !pat.rus_mode) &&
                          (gk <= meta.tail_gate_start);
    const int main_gate_end = use_tail ? meta.tail_gate_start : n_gates;
    const int main_meas_end = use_tail ? meta.tail_meas_start : n_meas;

    while (gk < main_gate_end || mk < main_meas_end) {
        if (gk < main_gate_end &&
            (mk >= main_meas_end || pat.gates[gk].circuit_pos < pat.measurements[mk].circuit_pos)) {
            const auto& g = pat.gates[gk++];
            switch (g.op) {
                case 'h': apply_h(ensure_wire(g.a)); break;
                case 's': apply_s(ensure_wire(g.a)); break;
                case 'd': apply_sdg(ensure_wire(g.a)); break;
                case 'c': {
                    const int wa = ensure_wire(g.a);
                    const int wb = ensure_wire(g.b);
                    apply_cx(wa, wb);
                    const int d = std::max(wire_fb_depth_[wa], wire_fb_depth_[wb]);
                    wire_fb_depth_[wa] = d;
                    wire_fb_depth_[wb] = d;
                    break;
                }
                case 'r':
                    apply_direct_rz(g.a, g.angle);
                    if (cfg.verify_symplectic && !verify_symplectic()) {
                        throw std::logic_error("CompactTableau: symplectic invariant violated after direct_rz!");
                    }
                    break;
                case '0':
                    apply_reset(g.a);
                    break;
                case 'n':
                    apply_pauli_noise(g.a, g.px, g.py, g.pz);
                    break;
            }
        } else {
            const auto& m = pat.measurements[mk++];
            bool run = true;
            for (int b : m.cond) {
                if (cbits_[b] < 0)
                    throw std::logic_error("run_one_shot_mbqc: condition on an unmeasured bit");
                if (cbits_[b] != 1) { run = false; break; }
            }
            if (!run) {
                if (m.cbit >= 0) cbits_[m.cbit] = 0;
                continue;
            }

            const int mw = find_wire(m.qubit_idx);
            int d_in = (mw >= 0) ? wire_fb_depth_[mw] : 0;
            for (int b : m.cond) {
                if (b >= 0 && b < static_cast<int>(cbit_fb_depth_.size()))
                    d_in = std::max(d_in, cbit_fb_depth_[b]);
            }
            const bool retire = m.retire_on_measure ||
                                (meta.has_last_use &&
                                 m.circuit_pos >= pat.last_use[m.qubit_idx]);
            int m_depth = 0;
            const int outcome = measure_wire(m.qubit_idx, retire, m.gates_feedback, d_in, m_depth);

            if (cfg.verify_symplectic && !verify_symplectic()) {
                throw std::logic_error("CompactTableau: symplectic invariant violated!");
            }

            if (m.qubit_idx >= q_count_) ++n_gadget_meas_;
            if (m.output) outcome_str_.push_back(static_cast<char>('0' + outcome));
            if (m.cbit >= 0) {
                cbits_[m.cbit] = static_cast<int8_t>(outcome);
                cbit_fb_depth_[m.cbit] = m_depth;
            }

            for (const auto& c : m.corrections) {
                if (c.op != 'f') {
                    int cd = m_depth;
                    for (int b : c.cond) {
                        if (b >= 0 && b < static_cast<int>(cbit_fb_depth_.size()))
                            cd = std::max(cd, cbit_fb_depth_[b]);
                    }
                    const int wa = find_wire(c.a);
                    if (wa >= 0) wire_fb_depth_[wa] = std::max(wire_fb_depth_[wa], cd);
                    if (c.op == 'c') {
                        const int wb = find_wire(c.b);
                        if (wa >= 0 && wb >= 0) {
                            const int mx = std::max(wire_fb_depth_[wa], wire_fb_depth_[wb]);
                            wire_fb_depth_[wa] = wire_fb_depth_[wb] = std::max(mx, cd);
                        }
                    }
                }
                bool apply = true;
                for (int b : c.cond) {
                    if (b >= static_cast<int>(cbits_.size()) || cbits_[b] < 0)
                        throw std::logic_error("compiling_mbqc: correction depends on an unmeasured bit");
                    if (cbits_[b] != 1) { apply = false; break; }
                }
                if (!apply) continue;
                switch (c.op) {
                    case 'h': apply_h(ensure_wire(c.a)); break;
                    case 's': apply_s(ensure_wire(c.a)); break;
                    case 'c': {
                        const int wa = ensure_wire(c.a);
                        const int wb = ensure_wire(c.b);
                        apply_cx(wa, wb);
                        break;
                    }
                    case 'f': ++rus_failures_; break;
                    default: throw std::logic_error("compiling_mbqc: bad correction op");
                }
            }
        }
    }

    if (use_tail) {
        const int K = n_meas - meta.tail_meas_start;
        std::vector<uint8_t> tail_done(static_cast<size_t>(K), 0);
        std::vector<int> tail_out(static_cast<size_t>(K), 0);
        std::vector<int> tail_depth(static_cast<size_t>(K), 0);
        std::vector<uint8_t> cand_seen(static_cast<size_t>(K), 0);
        std::vector<int> cand_list;
        cand_list.reserve(static_cast<size_t>(K));

        auto has_any_magic_cols = [&]() -> bool {
            for (int w = 0; w < active_nw_; ++w) {
                if (prep_mask_[w] | unprep_mask_[w]) return true;
            }
            return false;
        };

        auto eval_tail_pauli = [&](int k, uint8_t& out_psign, int& out_ac_col,
                                   int& out_untouched_ac, bool& out_has_magic, int& out_d_in) {
            const auto& tp = meta.tail_paulis[static_cast<size_t>(k)];
            const int stride = nw_;
            const int anw = active_nw_;
            std::fill_n(px_.data(), anw, 0);
            std::fill_n(pz_.data(), anw, 0);
            out_psign = tp.sign;
            out_untouched_ac = -1;
            out_d_in = 0;
            for (const auto& [orig_q, ptype] : tp.terms) {
                if (wire_state_[orig_q] == 0) {
                    if ((ptype & 1) && out_untouched_ac < 0) out_untouched_ac = orig_q;
                    continue;
                }
                const int phys = find_wire(orig_q);
                if (phys < 0) throw std::logic_error("CompactTableau::run_shot(tail): wire not active");
                out_d_in = std::max(out_d_in, wire_fb_depth_[phys]);
                const size_t rx_o = static_cast<size_t>(2 * phys) * stride;
                const size_t rz_o = static_cast<size_t>(2 * phys + 1) * stride;
                if (ptype == 1) {
                    row_mul_into(px_.data(), pz_.data(), out_psign,
                                 &rx_[rx_o], &rz_[rx_o], sign_[2 * phys], anw, 0);
                } else if (ptype == 2) {
                    row_mul_into(px_.data(), pz_.data(), out_psign,
                                 &rx_[rz_o], &rz_[rz_o], sign_[2 * phys + 1], anw, 0);
                } else {
                    row_mul_into(px_.data(), pz_.data(), out_psign,
                                 &rx_[rx_o], &rz_[rx_o], sign_[2 * phys], anw, 0);
                    row_mul_into(px_.data(), pz_.data(), out_psign,
                                 &rx_[rz_o], &rz_[rz_o], sign_[2 * phys + 1], anw, 1);
                }
            }
            out_ac_col = first_set_bit(px_.data(), stab_mask_.data(), anw);
            out_has_magic = false;
            for (int w = 0; w < anw; ++w) {
                if ((px_[w] | pz_[w]) & (prep_mask_[w] | unprep_mask_[w])) {
                    out_has_magic = true;
                    break;
                }
            }
        };

        // Phase A: release all remaining live magic qubits BEFORE applying U_tail.
        while (has_any_magic_cols()) {
            cand_list.clear();
            const int stride = nw_;
            const int anw = active_nw_;
            for (int p : active_wires_) {
                if (p < 0 || p >= q_count_) continue;
                const uint64_t* x0 = &rx_[static_cast<size_t>(2 * p) * stride];
                const uint64_t* z0 = &rz_[static_cast<size_t>(2 * p) * stride];
                const uint64_t* x1 = &rx_[static_cast<size_t>(2 * p + 1) * stride];
                const uint64_t* z1 = &rz_[static_cast<size_t>(2 * p + 1) * stride];
                bool touches = false;
                for (int w = 0; w < anw; ++w) {
                    const uint64_t mm = prep_mask_[w] | unprep_mask_[w];
                    if ((x0[w] | z0[w] | x1[w] | z1[w]) & mm) {
                        touches = true;
                        break;
                    }
                }
                if (!touches) continue;
                for (int k : meta.tail_wire_to_idx[static_cast<size_t>(p)]) {
                    if (!tail_done[static_cast<size_t>(k)] && !cand_seen[static_cast<size_t>(k)]) {
                        cand_seen[static_cast<size_t>(k)] = 1;
                        cand_list.push_back(k);
                    }
                }
            }
            for (int k : cand_list) cand_seen[static_cast<size_t>(k)] = 0;
            if (cand_list.empty()) break;

            int best_c2 = -1;
            int best_c1 = -1;
            uint8_t c2_psign = 0;
            int c2_d_in = 0;
            for (int k : cand_list) {
                uint8_t ps = 0;
                int ac_col = -1, unt_ac = -1, d_in = 0;
                bool has_m = false;
                eval_tail_pauli(k, ps, ac_col, unt_ac, has_m, d_in);
                if (!has_m) continue;
                if (ac_col < 0 && unt_ac < 0) {
                    best_c2 = k;
                    c2_psign = ps;
                    c2_d_in = d_in;
                    break;
                }
                if (best_c1 < 0) best_c1 = k;
            }

            if (best_c2 >= 0) {
                const auto& m = pat.measurements[meta.tail_meas_start + best_c2];
                const int anw_now = active_nw_;
                to_activate_blocks_.clear();
                int n_new = 0;
                for (int w = 0; w < anw_now; ++w) {
                    uint64_t mm = (px_[w] | pz_[w]) & unprep_mask_[w];
                    while (mm) {
                        const int col = (w << 6) + __builtin_ctzll(mm);
                        mm &= mm - 1;
                        const int bi = col_block_[col];
                        if (std::find(to_activate_blocks_.begin(), to_activate_blocks_.end(), bi) ==
                            to_activate_blocks_.end()) {
                            to_activate_blocks_.push_back(bi);
                            const int bsz = (bi >= 0 && bi < static_cast<int>(meta.blocks.size()))
                                                ? meta.blocks[bi].size : 1;
                            n_new += bsz;
                        }
                    }
                }
                if (n_live_be_ + n_new > backend_limit_) {
                    throw std::runtime_error(
                        "live backend: requested register exceeds configured capacity");
                }
                if (to_activate_blocks_.size() > 1) {
                    std::sort(to_activate_blocks_.begin(), to_activate_blocks_.end(),
                              [&](int a, int b) {
                                  const int fa = (a >= 0 && a < static_cast<int>(meta.blocks.size()))
                                                     ? meta.blocks[a].first : a;
                                  const int fb = (b >= 0 && b < static_cast<int>(meta.blocks.size()))
                                                     ? meta.blocks[b].first : b;
                                  return fa < fb;
                              });
                }
                for (size_t i = 0; i < to_activate_blocks_.size(); ++i) {
                    activate_block(to_activate_blocks_[i], i + 1 == to_activate_blocks_.size());
                }

                const int anw2 = active_nw_;
                std::fill_n(sh_mask_.data(), anw2, 0);
                std::fill_n(bh_mask_.data(), anw2, 0);
                std::fill_n(fan_mask_.data(), anw2, 0);
                uint64_t x_mask = 0, y_mask = 0, live_sup = 0;
                for (int w = 0; w < anw2; ++w) {
                    const uint64_t sup = (px_[w] | pz_[w]) & prep_mask_[w];
                    const uint64_t xm = px_[w] & ~pz_[w] & prep_mask_[w];
                    const uint64_t ym = px_[w] & pz_[w] & prep_mask_[w];
                    sh_mask_[w] = ym;
                    bh_mask_[w] = xm | ym;
                    stab_clean_mask_[w] = pz_[w] & stab_mask_[w];
                    uint64_t mm = sup;
                    while (mm) {
                        const int col = (w << 6) + __builtin_ctzll(mm);
                        mm &= mm - 1;
                        const int s = col_to_be_slot_[col];
                        const uint64_t sb = uint64_t(1) << s;
                        live_sup |= sb;
                        if ((xm >> (col & 63)) & 1ULL) x_mask |= sb;
                        if ((ym >> (col & 63)) & 1ULL) y_mask |= sb;
                    }
                }
                if (cfg.compute_stats) {
                    const int nX = __builtin_popcountll(x_mask);
                    const int nY = __builtin_popcountll(y_mask);
                    const int nZ = __builtin_popcountll(live_sup & ~(x_mask | y_mask));
                    const int w_tot = nX + nZ + nY;
                    compiled_cx_ += static_cast<double>(w_tot);
                    compiled_hs_ += static_cast<double>(2 + 2 * nZ + 4 * nY);
                    compiled_depth_ += static_cast<double>(3 + nX + 3 * nZ + 4 * nY);
                    sum_magic_weight_ += static_cast<double>(w_tot);
                    if (w_tot > max_magic_weight_) max_magic_weight_ = w_tot;
                }
                const int k_be = select_pivot_slot(-1, live_sup, x_mask, y_mask);
                const int k_col = be_slot_to_col_[k_be];
                const uint64_t other_mask = live_sup & ~(uint64_t(1) << k_be);
                for (int w = 0; w < anw2; ++w) fan_mask_[w] = stab_clean_mask_[w];
                {
                    uint64_t mm = other_mask;
                    while (mm) {
                        const int s = __builtin_ctzll(mm);
                        mm &= mm - 1;
                        set_bit(fan_mask_.data(), be_slot_to_col_[s]);
                    }
                }
                const int s_P = static_cast<int>(c2_psign) ^ (__builtin_popcountll(y_mask) & 1);
                const int out_m_depth = m.gates_feedback ? (c2_d_in + 1) : 0;

                std::uniform_real_distribution<double> dist(0.0, 1.0);
                if (eager_rng_ && first_qm_ && meta.full_t > 1) (void)dist(rng_);
                int o_be = 0;
                if (cfg.backend) {
                    const int b = cfg.backend->measure_release(
                        {n_live_be_, k_be, x_mask, y_mask, other_mask, dist(rng_), s_P == 1,
                         m.gates_feedback, out_m_depth});
                    if (b != 0 && b != 1)
                        throw std::runtime_error("live backend: expected a binary measurement");
                    o_be = b;
                } else {
                    o_be = measure_sv_builtin(k_be, x_mask, y_mask, other_mask, s_P ? 2 : 0, dist);
                }
                const int o_p = o_be ^ s_P;
                first_qm_ = true;

                apply_col_update_unitary(k_col, o_be, sh_mask_.data(), bh_mask_.data(), fan_mask_.data());

                --n_live_be_;
                for (int s = k_be; s < n_live_be_; ++s) {
                    const int c = be_slot_to_col_[s + 1];
                    be_slot_to_col_[s] = c;
                    slot_birth_[s] = slot_birth_[s + 1];
                    col_to_be_slot_[c] = s;
                }
                clear_bit(prep_mask_.data(), k_col);
                set_bit(stab_mask_.data(), k_col);
                col_orig_magic_[k_col] = -1;
                col_block_[k_col] = -1;
                col_to_be_slot_[k_col] = -1;
                col_fb_depth_[k_col] = out_m_depth;
                ++n_qm_;

                tail_done[static_cast<size_t>(best_c2)] = 1;
                tail_out[static_cast<size_t>(best_c2)] = o_p;
                tail_depth[static_cast<size_t>(best_c2)] = out_m_depth;
                if (cfg.verify_symplectic && !verify_symplectic()) {
                    throw std::logic_error("CompactTableau: symplectic invariant violated in tail Case 2!");
                }
            } else if (best_c1 >= 0) {
                const auto& tp = meta.tail_paulis[static_cast<size_t>(best_c1)];
                for (const auto& [orig_q, ptype] : tp.terms) {
                    if (wire_state_[orig_q] == 0 && (ptype & 1)) ensure_wire(orig_q);
                }
                uint8_t psign = 0;
                int ac_col = -1, unt_ac = -1, d_in = 0;
                bool has_m = false;
                eval_tail_pauli(best_c1, psign, ac_col, unt_ac, has_m, d_in);
                if (ac_col < 0) throw std::logic_error("CompactTableau::run_shot(tail): expected ac_col");

                const auto& m = pat.measurements[meta.tail_meas_start + best_c1];
                std::uniform_int_distribution<int> coin(0, 1);
                const int outcome = coin(rng_);
                if (outcome != 0) d_in = std::max(d_in, col_fb_depth_[ac_col]);
                const int out_m_depth = m.gates_feedback ? d_in : 0;

                const int anw2 = active_nw_;
                std::copy_n(px_.data(), anw2, hx_.data());
                std::copy_n(pz_.data(), anw2, hz_.data());
                uint8_t hsign = psign;
                if (get_bit(hz_.data(), ac_col)) hsign ^= 1;
                hz_[ac_col >> 6] ^= (uint64_t(1) << (ac_col & 63));

                const int ac_w = ac_col >> 6;
                const uint64_t ac_bit = uint64_t(1) << (ac_col & 63);
                const uint8_t o_u8 = static_cast<uint8_t>(outcome);
                const int n_aw = static_cast<int>(active_wires_.size());
                const int stride2 = nw_;
                for (int ai = 0; ai < n_aw; ++ai) {
                    const int q = active_wires_[ai];
                    for (int r = 2 * q; r < 2 * q + 2; ++r) {
                        uint64_t* rrx = &rx_[static_cast<size_t>(r) * stride2];
                        uint64_t* rrz = &rz_[static_cast<size_t>(r) * stride2];
                        const int alpha = (rrx[ac_w] & ac_bit) ? 1 : 0;
                        uint64_t acc = 0;
                        for (int w = 0; w < anw2; ++w) {
                            acc ^= (rrx[w] & pz_[w]) ^ (rrz[w] & px_[w]);
                        }
                        const int beta = __builtin_popcountll(acc) & 1;
                        if (alpha && beta) {
                            sign_[r] ^= 1;
                        } else if (alpha) {
                            row_mul_into(rrx, rrz, sign_[r], hx_.data(), hz_.data(), hsign, anw2, 3);
                            sign_[r] ^= o_u8;
                        } else if (beta) {
                            row_mul_into(rrx, rrz, sign_[r], hx_.data(), hz_.data(), hsign, anw2, 1);
                            sign_[r] ^= o_u8;
                        }
                    }
                }
                col_fb_depth_[ac_col] = out_m_depth;
                ++n_ac_steps_;

                tail_done[static_cast<size_t>(best_c1)] = 1;
                tail_out[static_cast<size_t>(best_c1)] = outcome;
                tail_depth[static_cast<size_t>(best_c1)] = out_m_depth;
                if (cfg.verify_symplectic && !verify_symplectic()) {
                    throw std::logic_error("CompactTableau: symplectic invariant violated in tail Case 1!");
                }
            } else {
                break;
            }
        }

        // Phase B: apply trailing U_tail and remaining classical Clifford measurements
        // strictly after the final live magic-qubit release (post_shot_ctrl_us).
        for (int gi = meta.tail_gate_start; gi < n_gates; ++gi) {
            const auto& g = pat.gates[gi];
            switch (g.op) {
                case 'h': apply_h(ensure_wire(g.a)); break;
                case 's': apply_s(ensure_wire(g.a)); break;
                case 'd': apply_sdg(ensure_wire(g.a)); break;
                case 'c': {
                    const int wa = ensure_wire(g.a);
                    const int wb = ensure_wire(g.b);
                    apply_cx(wa, wb);
                    const int d = std::max(wire_fb_depth_[wa], wire_fb_depth_[wb]);
                    wire_fb_depth_[wa] = d;
                    wire_fb_depth_[wb] = d;
                    break;
                }
                default:
                    throw std::logic_error("CompactTableau::run_shot(tail): unexpected non-Clifford gate");
            }
        }
        for (int k = 0; k < K; ++k) {
            const auto& m = pat.measurements[meta.tail_meas_start + k];
            if (!tail_done[static_cast<size_t>(k)]) {
                const int mw = find_wire(m.qubit_idx);
                const int d_in = (mw >= 0) ? wire_fb_depth_[mw] : 0;
                const bool retire = m.retire_on_measure ||
                                    (meta.has_last_use &&
                                     m.circuit_pos >= pat.last_use[m.qubit_idx]);
                int m_depth = 0;
                const int outcome = measure_wire(m.qubit_idx, retire, m.gates_feedback, d_in, m_depth);
                if (cfg.verify_symplectic && !verify_symplectic()) {
                    throw std::logic_error("CompactTableau: symplectic invariant violated in tail Phase B!");
                }
                tail_out[static_cast<size_t>(k)] = outcome;
                tail_depth[static_cast<size_t>(k)] = m_depth;
            }
            if (m.output) outcome_str_.push_back(static_cast<char>('0' + tail_out[static_cast<size_t>(k)]));
            if (m.cbit >= 0) {
                cbits_[m.cbit] = static_cast<int8_t>(tail_out[static_cast<size_t>(k)]);
                cbit_fb_depth_[m.cbit] = tail_depth[static_cast<size_t>(k)];
            }
        }
    }

    CompactShotResult res;
    res.outcome_str = std::move(outcome_str_);
    res.compiled_depth = compiled_depth_;
    res.compiled_hs = compiled_hs_;
    res.compiled_cx = compiled_cx_;
    res.sum_magic_weight = sum_magic_weight_;
    res.max_magic_weight = max_magic_weight_;
    res.n_proc = n_ac_steps_ + n_dd_steps_ + n_qm_;
    res.n_ac_steps = n_ac_steps_;
    res.n_dd_steps = n_dd_steps_;
    res.n_qm = n_qm_;
    res.n_gadget_meas = n_gadget_meas_;
    res.rus_failures = rus_failures_;
    res.peak_live = peak_live_;
    res.sv_max_live = cfg.dummy ? 0 : peak_live_;
    res.max_active_nw = max_active_nw_;
    res.max_active_wires = max_active_wires_;
    return res;
}

// ── Debug helpers ───────────────────────────────────────────────────────────

bool CompactTableau::verify_symplectic() const {
    const int n_aw = static_cast<int>(active_wires_.size());
    auto anticomm = [&](int r1, int r2) -> int {
        const size_t o1 = static_cast<size_t>(r1) * nw_;
        const size_t o2 = static_cast<size_t>(r2) * nw_;
        uint64_t acc = 0;
        for (int w = 0; w < nw_; ++w) {
            acc ^= (rx_[o1 + w] & rz_[o2 + w]) ^ (rz_[o1 + w] & rx_[o2 + w]);
        }
        return __builtin_popcountll(acc) & 1;
    };
    for (int i = 0; i < n_aw; ++i) {
        const int p = active_wires_[i];
        if (anticomm(2 * p, 2 * p + 1) != 1) return false;
        for (int j = i + 1; j < n_aw; ++j) {
            const int q = active_wires_[j];
            if (anticomm(2 * p, 2 * q) != 0) return false;
            if (anticomm(2 * p, 2 * q + 1) != 0) return false;
            if (anticomm(2 * p + 1, 2 * q) != 0) return false;
            if (anticomm(2 * p + 1, 2 * q + 1) != 0) return false;
        }
    }
    return true;
}

void CompactTableau::debug_get_row(int row, std::vector<uint64_t>& out_x,
                                   std::vector<uint64_t>& out_z, uint8_t& out_sign) const {
    const size_t o = static_cast<size_t>(row) * nw_;
    out_x.assign(&rx_[o], &rx_[o + nw_]);
    out_z.assign(&rz_[o], &rz_[o + nw_]);
    out_sign = sign_[row];
}

}  // namespace pbc_compact
