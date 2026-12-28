// compact_tableau.h — O((q_count + b_max)^2) factorized online inverse Clifford tableau.
//
// Maintains the exact factorized state:
//   |Psi_phys> = C ( |0>_S  (x)  |psi_live>_{M_prep}  (x)  bigotimes_{b in M_unprep} D_b |+>^{|b|} )
// on N_active <= q_count + b_max physical wires and columns, strictly independent of t.
//
// Eliminates BitMatrix, nullspace_into, packed_pipc_x/z, and rem_x/rem_z history arrays
// on Task-1 MBQC runs (greedy_order < 0, paths_to_file <= 0, dummy or Compressed SV).

#pragma once

#include "gadgets.h"
#include "live_backend.h"
#include "mbqc_pattern.h"
#include "pbc_compiler.h"
#include "statevector.h"

#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace pbc_compact {

// Exact Hermitian Pauli row multiplication:
//   dst <- i^{extra_i_mod4} * dst * src
// Convention: (x,z) = (0,0)->I, (1,0)->X, (0,1)->Z, (1,1)->Y = iXZ; sign=1 means (-1).
inline void row_mul_into(uint64_t* __restrict__ dx, uint64_t* __restrict__ dz, uint8_t& ds,
                         const uint64_t* __restrict__ sx, const uint64_t* __restrict__ sz, uint8_t ss,
                         int n_words, int extra_i_mod4 = 0) {
    if (n_words == 1) {
        const uint64_t ax = dx[0], az = dz[0];
        const uint64_t bx = sx[0], bz = sz[0];
        const uint64_t pos = (ax & ~az & bx & bz) |
                             (ax & az & ~bx & bz) |
                             (~ax & az & bx & ~bz);
        const uint64_t neg = (ax & ~az & ~bx & bz) |
                             (ax & az & bx & ~bz) |
                             (~ax & az & bx & bz);
        const int phase = (extra_i_mod4 + __builtin_popcountll(pos) - __builtin_popcountll(neg)) & 3;
        dx[0] = ax ^ bx;
        dz[0] = az ^ bz;
        ds = static_cast<uint8_t>((ds ^ ss ^ (phase == 2 ? 1 : 0)) & 1);
        return;
    }
    if (n_words == 2) {
        const uint64_t ax0 = dx[0], az0 = dz[0], bx0 = sx[0], bz0 = sz[0];
        const uint64_t ax1 = dx[1], az1 = dz[1], bx1 = sx[1], bz1 = sz[1];
        const uint64_t pos0 = (ax0 & ~az0 & bx0 & bz0) | (ax0 & az0 & ~bx0 & bz0) | (~ax0 & az0 & bx0 & ~bz0);
        const uint64_t neg0 = (ax0 & ~az0 & ~bx0 & bz0) | (ax0 & az0 & bx0 & ~bz0) | (~ax0 & az0 & bx0 & bz0);
        const uint64_t pos1 = (ax1 & ~az1 & bx1 & bz1) | (ax1 & az1 & ~bx1 & bz1) | (~ax1 & az1 & bx1 & ~bz1);
        const uint64_t neg1 = (ax1 & ~az1 & ~bx1 & bz1) | (ax1 & az1 & bx1 & ~bz1) | (~ax1 & az1 & bx1 & bz1);
        const int phase = (extra_i_mod4 +
                           __builtin_popcountll(pos0) + __builtin_popcountll(pos1) -
                           __builtin_popcountll(neg0) - __builtin_popcountll(neg1)) & 3;
        dx[0] = ax0 ^ bx0; dz[0] = az0 ^ bz0;
        dx[1] = ax1 ^ bx1; dz[1] = az1 ^ bz1;
        ds = static_cast<uint8_t>((ds ^ ss ^ (phase == 2 ? 1 : 0)) & 1);
        return;
    }
    int phase = extra_i_mod4;
    for (int w = 0; w < n_words; ++w) {
        const uint64_t ax = dx[w], az = dz[w];
        const uint64_t bx = sx[w], bz = sz[w];
        const uint64_t pos = (ax & ~az & bx & bz) |
                             (ax & az & ~bx & bz) |
                             (~ax & az & bx & ~bz);
        const uint64_t neg = (ax & ~az & ~bx & bz) |
                             (ax & az & bx & ~bz) |
                             (~ax & az & bx & bz);
        phase += __builtin_popcountll(pos) - __builtin_popcountll(neg);
        dx[w] = ax ^ bx;
        dz[w] = az ^ bz;
    }
    phase &= 3;
    ds = static_cast<uint8_t>((ds ^ ss ^ (phase == 2 ? 1 : 0)) & 1);
}

// Closed-form sign flip parity for applying fan-in CNOT(c -> k) for all c in `fan`
// where `a` = popcount(x & z & fan), `b` = popcount(x & ~z & fan), and `xk_old` in {0, 1}.
// Assumes zk == 1 (when zk == 0, CNOTs never flip the sign).
inline int fan_in_cx_flip_parity(int a, int b, int xk_old) {
    const int flips_b = (b + (1 - xk_old)) >> 1;
    const int x1 = xk_old ^ (b & 1);
    const int flips_a = (a + x1) >> 1;
    return (flips_b + flips_a) & 1;
}

// Precomputed read-only metadata for running an MbqcPattern with CompactTableau.
struct CompactPatternMeta {
    const MbqcPattern* pattern = nullptr;
    int q_count = 0;
    int full_t = 0;
    int max_block_size = 1;
    bool has_last_use = false;
    bool use_default_tdg = false;
    std::vector<MagicBlock> blocks;           // pattern.magic_blocks or blocks_from_tdg
    std::vector<int> orig_magic_to_block;     // orig_j -> index into blocks

    // Cached static Clifford prefix before the first measurement (touched data wires only).
    int prefix_cap = 0;
    int prefix_words = 0;
    int prefix_active_nw = 0;
    int prefix_gate_end = 0;
    bool prefix_valid = false;
    std::vector<int>      prefix_active_wires;
    std::vector<uint64_t> prefix_stab_mask;
    std::vector<uint64_t> prefix_free_col_mask;
    std::vector<uint64_t> prefix_rx;
    std::vector<uint64_t> prefix_rz;
    std::vector<uint8_t>  prefix_sign;

    // Precomputed trailing terminal data-measurement Paulis conjugated backwards through
    // the purely data-wire Clifford tail U_tail (enables releasing all remaining live magic
    // qubits BEFORE applying U_tail, eliminating the deterministic trailing-Clifford gap).
    struct TailPauli {
        std::vector<std::pair<int, uint8_t>> terms;  // (orig_q, pauli: 1=X, 2=Z, 3=Y)
        uint8_t sign = 0;
    };
    int tail_gate_start = 0;
    int tail_meas_start = 0;
    bool tail_valid = false;
    std::vector<TailPauli> tail_paulis;               // length = n_meas - tail_meas_start
    std::vector<std::vector<int>> tail_wire_to_idx;   // orig_q -> tail indices touching orig_q

    static CompactPatternMeta build(const MbqcPattern& pat, bool enable_prefix = true);
};

struct CompactShotConfig {
    bool dummy = false;
    bool sv_fp32 = false;
    LiveBackend* backend = nullptr;
    int backend_limit = 63;
    int sv_threads = 1;
    PivotPolicy pivot_policy = PivotPolicy::Newest;
    int pivot_max_age = 0;
    double pivot_age_weight = 1.0;
    int pivot_horizon = 2;
    BatchReadoutMode batch_readout = BatchReadoutMode::Off;
    int batch_width_cap = 0;   // <= 0: backend_limit
    bool compute_stats = true;
    bool verify_symplectic = false;
};

struct CompactShotResult {
    std::string outcome_str;
    double compiled_depth = 0.0;
    double compiled_hs = 0.0;
    double compiled_cx = 0.0;
    double sum_magic_weight = 0.0;
    int max_magic_weight = 0;
    int n_proc = 0;
    int n_ac_steps = 0;
    int n_dd_steps = 0;
    int n_qm = 0;
    int n_gadget_meas = 0;
    int rus_failures = 0;
    int peak_live = 0;
    int sv_max_live = 0;
    int max_active_nw = 0;
    int max_active_wires = 0;
};

// Reusable per-thread workspace (strictly O((q_count + b_max)^2) bits).
class CompactTableau {
public:
    CompactTableau() = default;

    void init_from_meta(const CompactPatternMeta& meta, const CompactShotConfig& cfg,
                        unsigned shot_seed);

    // Physical Clifford gates (left-multiply C <- G C).
    // Callers using the raw API directly must call ensure_wire(q) first.
    void apply_h(int p);
    void apply_s(int p);
    void apply_sdg(int p);
    void apply_cx(int c, int t);
    // [E2] Direct deterministic rotation exp(-i * theta/2 * Z_orig_q) on live SV.
    void apply_direct_rz(int orig_q, double theta);
    // [E1] In-place reset of data wire orig_q back to |0>.
    void apply_reset(int orig_q);
    // [E5] Per-shot stochastic single-qubit Pauli noise directly on inverse tableau signs.
    void apply_pauli_noise(int orig_q, double px, double py, double pz);

    // Ensure orig_q is mapped to an active physical wire (lazily allocates data wire or MagicBlock).
    int ensure_wire(int orig_q);

    // Lookup active physical wire for orig_q without allocating (-1 if absent).
    int find_wire(int orig_q) const;

    // Measure physical wire corresponding to orig_q in Z basis.
    // Returns measurement outcome (0 or 1) and writes causal feedback depth into out_m_depth.
    int measure_wire(int orig_q, bool retire, bool gates_feedback, int d_in, int& out_m_depth);

    // Run one full shot on meta.pattern (with RAII begin_shot/end_shot guard for LiveBackend).
    CompactShotResult run_shot(const CompactPatternMeta& meta, const CompactShotConfig& cfg,
                               unsigned shot_seed);

    // Debug check: verify symplectic inner products across all active wires.
    bool verify_symplectic() const;

    int capacity() const { return cap_; }
    int n_words() const { return nw_; }
    int active_nw() const { return active_nw_; }
    int n_active_wires() const { return static_cast<int>(active_wires_.size()); }
    int n_live_be() const { return n_live_be_; }
    int peak_live() const { return peak_live_; }

    void debug_get_row(int row, std::vector<uint64_t>& out_x,
                       std::vector<uint64_t>& out_z, uint8_t& out_sign) const;

private:
    struct UnprepBlock {
        int block_idx = -1;
        int first = 0;
        int size = 0;
        std::array<int, 3> cols{{-1, -1, -1}};
    };

    static constexpr int MAX_BE_SLOTS = 63;

    // Capacity & dimensions
    int cap_ = 0;
    int nw_ = 0;         // storage stride in uint64_t words per half-row
    int active_nw_ = 0;  // highest active word index + 1 (0..nw_)
    int q_count_ = 0;
    const CompactPatternMeta* meta_ = nullptr;
    const CompactShotConfig* cfg_ = nullptr;

    // Inverse tableau: 2*cap_ rows of nw_ words.
    // Row 2*p = C^dagger X_p C, row 2*p+1 = C^dagger Z_p C.
    std::vector<uint64_t> rx_;
    std::vector<uint64_t> rz_;
    std::vector<uint8_t>  sign_;

    // Column partition bitmasks (each nw_ words)
    std::vector<uint64_t> stab_mask_;
    std::vector<uint64_t> unprep_mask_;
    std::vector<uint64_t> prep_mask_;
    std::vector<uint64_t> free_col_mask_;  // bit v = 1 iff column v < cap_ is free

    // Wire & column pools
    std::vector<int> active_wires_;
    std::vector<int> wire_pos_;
    std::vector<uint8_t> wire_state_;      // 0=untouched identity, 1=active, 2=retired
    std::vector<int> free_wires_;

    // Sparse active magic wire mapping: (orig_q, phys_wire)
    std::vector<std::pair<int, int>> active_magic_wires_;
    std::vector<UnprepBlock> live_unprep_blocks_;

    // Per-column metadata
    std::vector<int> col_orig_magic_;
    std::vector<int> col_block_;
    std::vector<int> col_to_be_slot_;

    // Backend compact slot mapping (0..n_live_be_-1)
    int n_live_be_ = 0;
    int peak_live_ = 0;
    int backend_limit_ = 63;
    std::vector<int> be_slot_to_col_;
    std::vector<int> slot_birth_;

    // Built-in compressed statevector (when !dummy && !backend)
    bool has_deferred_ = false;
    int deferred_live_ = -1;
    std::array<Statevector::Complex, 2> def_amps_{};
    std::vector<Statevector::Complex> amps_;
    std::vector<Statevector::Complex> scratch_amps_;
    std::array<ComplexF32, 2> def_amps_f32_{};
    std::vector<ComplexF32> amps_f32_;
    std::vector<ComplexF32> scratch_amps_f32_;
    bool eager_rng_ = false;
    bool first_qm_ = false;

    // Per-shot classical & feedback state
    std::vector<int8_t> cbits_;
    std::vector<int> wire_fb_depth_;
    std::vector<int> cbit_fb_depth_;
    std::vector<int> col_fb_depth_;
    std::string outcome_str_;

    // Counters & compiled resource stats
    double compiled_depth_ = 0.0;
    double compiled_hs_ = 0.0;
    double compiled_cx_ = 0.0;
    double sum_magic_weight_ = 0.0;
    int max_magic_weight_ = 0;
    int n_ac_steps_ = 0;
    int n_dd_steps_ = 0;
    int n_qm_ = 0;
    int n_gadget_meas_ = 0;
    int rus_failures_ = 0;
    int max_active_nw_ = 0;
    int max_active_wires_ = 0;

    // RNG
    std::mt19937 rng_;

    // Scratch buffers (reused across measurements, zero heap allocs in steady state)
    std::vector<uint64_t> px_, pz_, hx_, hz_;
    std::vector<uint64_t> sh_mask_, bh_mask_, fan_mask_, stab_clean_mask_;
    std::vector<int> to_activate_blocks_;
    std::vector<int> sp_sh_w_, sp_bh_w_, sp_fan_w_;
    std::vector<uint64_t> sp_sh_v_, sp_bh_v_, sp_fan_v_;
    std::vector<uint64_t> post_lx_, post_lz_;
    std::vector<int> wide_sup_slots_;

    // Internal helpers
    void grow_capacity(int new_cap);
    int alloc_col();
    void free_col(int v);
    void set_identity_wire_col(int p, int v);
    void reclaim_wire(int orig_q, int p);
    void erase_magic_wire(int orig_q);
    void activate_block(int bi, bool allow_defer);
    void materialize_deferred();
    int select_pivot_slot(int skip_wire, uint64_t live_sup, uint64_t x_mask, uint64_t y_mask);
    int select_pivot_slot_wide(const std::vector<int>& active_slots) const;
    int measure_sv_builtin(int k, uint64_t x_mask, uint64_t y_mask, uint64_t other_mask,
                           int sp_phase, std::uniform_real_distribution<double>& dist);

    // Templated single-pass column conjugation + projection onto |o_be>
    // (strictly separates storage stride nw_ from active word count W_ACTIVE).
    template <int W_ACTIVE>
    void apply_col_update_and_project(int skip_wire, int k_col, int o_be, bool project_flip,
                                      const uint64_t* sh_m, const uint64_t* bh_m,
                                      const uint64_t* fan_m);

    void apply_col_update_sparse(int skip_wire, int k_col, int o_be, bool project_flip,
                                 const uint64_t* sh_m, const uint64_t* bh_m,
                                 const uint64_t* fan_m);

    void apply_col_update_unitary(int k_col, int o_be,
                                  const uint64_t* sh_m, const uint64_t* bh_m,
                                  const uint64_t* fan_m);

    template <int W_ACTIVE>
    void apply_fan_cx_and_clear_z(int skip_wire, int j0, const uint64_t* fan_m);

    void apply_fan_cx_sparse(int skip_wire, int j0, const uint64_t* fan_m);
};

}  // namespace pbc_compact
