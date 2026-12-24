// readout_only_m1.h — Opt-in single-readout (m=1) readout-only compiler and exact sampler.
//
// Implements the 6-stage pipeline verified across Experiments 3a-3d:
//   1. Faithful c_aux-preserving post-`--free-groups` event stream extraction (PostGFProgram)
//   2. Polynomial L1_aux / L1b_aux / L1c_aux (v=1 affine-quadratic refutation)
//   3. Exact k=0 / FAIR_COIN collapse
//   4. Two-pass adjoint L2_fast_aux (canonical (a<=b), L1c_aux pruning, no z_quotient, capped)
//   5. Peeled sparse adjoint Fourier (exact dyadic BigInt, zero LP) -> stoch_k0 (C_mix1<=1)
//      or non-adaptive mix2 (C_mix2<=1)
//   6. Fallback: compress_pair_spans_prog + JIT Bell allocation + adaptive Q_k^perp early readout
//
// Zero changes to default pipelines or C ABI struct layouts.
#pragma once

#include "qasm_parser.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct ReadoutOnlyM1Options {
    int max_states_l2 = 200000;
    int max_states_fourier = 200000;
    int max_d_red = 64;
    int pair_probe_budget = 400;
    int branch_samples = 8;
    int max_compress_passes = 12;
    int max_live_sv_qubits = 26;
    unsigned eval_seed = 7;
    bool use_l1c_prune = true;
    bool use_x_span = true;
    bool allow_mix = true;
    bool compress_spectators = true;
    bool allow_block_mix2 = true;
    bool allow_adapt_block2 = true;
    int block_max_candidates = 3000;
    int block_max_iters = 200;
    int adapt_block_max_depth = 2;
    int adapt_block_top_k = 3;
    bool allow_jit_fallback = true;
    bool stop_on_exact_mean = false; // Stop immediately after exact Fourier triple (Task 2 exact mean).
    bool drop_aux_buggy_test = false; // Negative control only; never set in production.
};

struct ExactDyadicSqrt2 {
    bool valid = false;
    std::string a_hex = "0"; // signed hex integer A (optional leading '-', never "-0")
    std::string b_hex = "0"; // signed hex integer B (optional leading '-', never "-0")
    int exp2 = 0;            // normalized denominator exponent D >= 0; value = (A + B*sqrt(2)) / 2^D
};

struct ReadoutOnlyPauli {
    std::vector<uint64_t> x;
    std::vector<uint64_t> z;
    int r = 0; // i^r X^x Z^z, Hermitian when r % 2 == popcount(x & z) % 2
};

struct ReadoutOnlyEvent {
    enum class Kind { Magic, AuxMeas };
    Kind kind = Kind::Magic;
    ReadoutOnlyPauli p1; // Magic: R_u; AuxMeas: M_signed
    ReadoutOnlyPauli p2; // AuxMeas: target_axis
    int s_pow = 0;       // AuxMeas: conditional S^{s_pow} power mod 4 (0,1,2,3)
};

struct PostGFProgram {
    int n = 0;
    std::vector<ReadoutOnlyEvent> events;
    ReadoutOnlyPauli O; // single readout observable (m=1)
    int magic_in = 0;
    int magic_out = 0;
    int n_aux = 0;
    int n_groups = 0;
    int merged = 0;
    int deleted_t = 0;
    int identity_classes = 0;
    int sweeps = 0;
    bool eligible = false;
    std::string skip_reason;
};

struct ReadoutOnlyMixTerm {
    std::vector<int> ports;                     // ascending magic event indices in S
    std::vector<std::pair<int, int>> pairs;     // disjoint pairs (mix2)
    int single = -1;                            // trailing singleton or -1 (mix2)
    int sign = 0;                               // 0 -> +, 1 -> -
    std::string prob_num_hex;                   // exact arbitrary-precision non-negative numerator (hex)
    int prob_exp2 = 0;                          // exact denominator is 2^{prob_exp2}
    double prob_approx = 0.0;
};

struct ReadoutOnlyBlockItem {
    enum class Kind { Mono, Switch, Tri };
    Kind kind = Kind::Mono;
    std::vector<int> a_ports; // even-size prefix A for Tri
    std::vector<int> b_ports; // B for Switch and Tri
    std::vector<int> s1;      // sorted ports for Mono / Switch branch +1
    std::vector<int> s2;      // sorted ports for Switch branch -1
    int tri_i = -1;
    int tri_j = -1;
    int sgn1 = 1;
    int sgn2 = 1;
    int sgn3 = 1;
    std::string prob_num_hex;
    int prob_exp2 = 0;
    double prob_approx = 0.0;
};

struct ReadoutOnlyAdaptNode;

struct ReadoutOnlyMixPlan {
    enum class Kind { None, Fair, Mix1, Mix2, BlockMix2, AdaptBlock2 };
    Kind kind = Kind::None;
    std::vector<ReadoutOnlyMixTerm> terms;
    std::vector<ReadoutOnlyBlockItem> block_items;
    std::shared_ptr<ReadoutOnlyAdaptNode> adapt_root;
    std::string fair_num_hex = "0";
    int fair_exp2 = 0;
    double fair_prob_approx = 0.0;
};

struct ReadoutOnlyAdaptNode {
    enum class Kind { Fair, Mix1, Mix2, BlockMix2, SplitBellXor, SplitBell, SplitP };
    Kind kind = Kind::Fair;
    int p0 = -1;
    int p1 = -1;
    ReadoutOnlyMixPlan leaf_plan;
    std::shared_ptr<ReadoutOnlyAdaptNode> b0;
    std::shared_ptr<ReadoutOnlyAdaptNode> b1;
};

struct ReadoutOnlyM1Result {
    bool eligible = false;
    std::string skip_reason;
    // One of: "skipped", "triv0", "fair", "stoch_k0", "mix2", "block_mix2", "adapt_block2",
    // "jit_pair_contract", "fallback"
    std::string method = "skipped";

    PostGFProgram prog;

    // Width accounting
    int w_joint = 0;
    int w_pc = -1;
    int w_pc_phys = -1;
    int w_sim = -1;
    int w_ret = -1;
    int w_phys_held = -1;

    // Stage diagnostics
    std::string l1c_status;
    std::string l2_status;
    std::string fourier_status;
    int dim_k = -1;
    int dim_k_red = -1;
    int l2_max_states = 0;
    int fourier_peak_paulis = 0;
    int fourier_peak_entries = 0;
    int fourier_support = 0;
    int fourier_aux_pow2 = 0;
    bool fourier_capped = false;
    bool l2_capped = false;

    int n_discards = 0;
    int n_pairs_cand = 0;
    int n_pairs_chosen = 0;
    int t_res_pc = 0;
    int span_before = 0;
    int span_after = 0;

    std::vector<int> discards;
    std::vector<std::vector<int>> pair_classes;
    std::vector<std::pair<int, int>> chosen_pairs;

    // Exact cost functionals (available when Fourier completes)
    int d_x = -1;
    bool has_c_mix = false;
    double c_mix1 = -1.0;
    double c_mix2 = -1.0;
    double c_block = -1.0;
    bool c_mix1_le_1 = false;
    bool c_mix2_le_1 = false;
    bool c_block_le_1 = false;
    int n_block_switch = 0;
    int n_block_tri = 0;

    // Exact analytic <O> = P(0) - P(1) on |T>^t (available for triv0, fair, or exact Fourier)
    bool has_exact_exp_o = false;
    double exact_exp_o = 0.0;
    double exact_prob1 = 0.5;
    ExactDyadicSqrt2 exact_mu;

    // Compiled plan artifacts
    ReadoutOnlyMixPlan mix_plan;
    PostGFProgram jit_prog;
    std::vector<int> jit_discards;
    std::vector<std::pair<int, int>> jit_pairs;
    std::vector<std::vector<ReadoutOnlyPauli>> jit_q_perp;

    double compile_ms = 0.0;
    bool uses_custom_sampler() const {
        return method == "triv0" || method == "fair" || method == "stoch_k0" ||
               method == "mix2" || method == "block_mix2" || method == "adapt_block2" ||
               method == "jit_pair_contract";
    }
};

struct ReadoutOnlySampleResult {
    int shots = 0;
    int count0 = 0;
    int count1 = 0;
    int live_probe = 0;
    int sv_max_live = 0;
    int w_sim_observed = 0;
    int w_ret_observed = 0;
    int w_phys_held_observed = 0;
    double wall_s = 0.0;
    double exp_o() const {
        return shots > 0 ? static_cast<double>(count0 - count1) / static_cast<double>(shots) : 0.0;
    }
};

// Stage 1: run verify -> optimize_t_count -> free_group_pass(mode=2) and extract faithful PostGFProgram.
PostGFProgram extract_post_gf_program(const QuCirc& qc, bool skip_t_opt = false);

// Exact |0^n>-fixing CNOT/SWAP spectator qubit elimination (n -> d_X).
PostGFProgram compress_spectators_prog(const PostGFProgram& prog);

// Full 6-stage readout-only m=1 compiler from QuCirc or directly from a PostGFProgram.
ReadoutOnlyM1Result compile_readout_only_m1(const PostGFProgram& prog,
                                            const ReadoutOnlyM1Options& opts = {});
inline ReadoutOnlyM1Result compile_readout_only_m1_prog(const PostGFProgram& prog,
                                                        const ReadoutOnlyM1Options& opts = {}) {
    return compile_readout_only_m1(prog, opts);
}
ReadoutOnlyM1Result compile_readout_only_m1_qasm(const QuCirc& qc,
                                                 const ReadoutOnlyM1Options& opts = {});

// Exact PostGFProgram transformations for Task 2 B1+B2 adaptive virtualization.
// Removes magic events whose 0-based magic index lies in `discards`.
PostGFProgram strip_discards_prog(const PostGFProgram& prog, const std::vector<int>& discards);

// Replaces magic event `magic_idx` with the 3 Clifford branches:
//   [0]: I  (w = +0.5)
//   [1]: Z  (w = -(sqrt(2)-1)/2)
//   [2]: S  (w = +sqrt(2)/2)
// pushing each Clifford forward past all subsequent events and O (exact, c_aux-faithful).
std::array<PostGFProgram, 3> virtualize_magic_event(const PostGFProgram& prog, int magic_idx);
PostGFProgram virtualize_magic_event_branch(const PostGFProgram& prog, int magic_idx, int branch_ty);

// Fast joint-completion live register estimate for a PostGFProgram.
int ro_eval_joint_reg(const PostGFProgram& prog, int branch_samples = 4, unsigned seed = 7);

// Canonical binary key for memoizing PostGFProgram states.
std::string ro_prog_canonical_key(const PostGFProgram& prog);

// Thread-safe single-shot sampler for Task 2 leaves (uses SplitMix64 seeding).
struct ReadoutOnlyShotResult {
    int outcome = 0; // 0 or 1
    int w_sim = 0;
    int w_ret = 0;
    int w_phys_held = 0;
};

struct ReadoutOnlyCompiledLeafSampler {
    const ReadoutOnlyM1Result* res = nullptr;
    std::shared_ptr<const void> mix_cache;
};

ReadoutOnlyCompiledLeafSampler prepare_readout_only_m1_sampler(const ReadoutOnlyM1Result& compiled);
ReadoutOnlyShotResult sample_readout_only_m1_shot(const ReadoutOnlyCompiledLeafSampler& sampler,
                                                  uint64_t seed,
                                                  const ReadoutOnlyM1Options& opts = {});
ReadoutOnlyShotResult sample_readout_only_m1_shot(const ReadoutOnlyM1Result& compiled,
                                                  uint64_t seed,
                                                  const ReadoutOnlyM1Options& opts = {});

// Sample shots from a compiled ReadoutOnlyM1Result (must have uses_custom_sampler() == true).
ReadoutOnlySampleResult sample_readout_only_m1(const ReadoutOnlyM1Result& res,
                                               int shots,
                                               unsigned seed,
                                               const ReadoutOnlyM1Options& opts = {});

// Helper APIs exposed for rigorous unit testing against dense statevector / POVM references.
struct ReadoutOnlyDenseTestDiag {
    std::string l1c_status;
    std::string l2_status;
    std::string fourier_status;
    bool l2_is_k0 = false;
    std::vector<int> l1c_discards;
    std::vector<std::vector<int>> l1c_classes;
    std::vector<int> l2_discards;
    std::vector<std::vector<int>> l2_classes;
    int fourier_aux_pow2 = 0;
    // Dense array of length 2^t (only for small t <= 16 in unit tests).
    std::vector<double> hat_mu_dense;
    double c_mix1 = -1.0;
    double c_mix2 = -1.0;
    bool c_mix1_le_1 = false;
    bool c_mix2_le_1 = false;
};

ReadoutOnlyDenseTestDiag run_readout_only_diagnostics_for_test(const PostGFProgram& prog,
                                                               const ReadoutOnlyM1Options& opts = {});

// Exact <O> on resource input a_bits (bit u selects R_u^1 P_{R_u}(pi/4)) for mix1/mix2 plan.
double eval_mix_plan_mu_for_test(const ReadoutOnlyMixPlan& plan, uint64_t a_bits);

// Sample a single shot (outcome, w_sim, w_ret) from mix plan on arbitrary resource input a_bits.
int sample_mix_plan_shot_for_test(const ReadoutOnlyMixPlan& plan, uint64_t a_bits,
                                  uint64_t rng_seed, int* out_w_sim = nullptr, int* out_w_ret = nullptr);

// Exact dense output probability P(o=0 | a_bits) of PostGFHybridFrame JIT contraction (small n/t tests).
double eval_jit_contract_prob0_for_test(const ReadoutOnlyM1Result& res, uint64_t a_bits);

// Conservative control-bit upper bound on a fixed JIT plan's simulated peak width.
int bound_jit_for_test(const PostGFProgram& prog, const std::vector<int>& disc,
                       const std::vector<std::pair<int, int>>& pairs,
                       bool include_fresh = true, int limit = 8);

// Sampled probe width estimator used for ranking JIT candidate plans.
int eval_jit_probe_width_for_test(const PostGFProgram& prog, const std::vector<int>& disc,
                                  const std::vector<std::pair<int, int>>& pairs,
                                  int branch_samples, unsigned seed);

// Observed maximum simulated peak across `shots` structural replays of a fixed JIT plan.
int sample_jit_width_max_for_test(const PostGFProgram& prog, const std::vector<int>& disc,
                                  const std::vector<std::pair<int, int>>& pairs,
                                  int shots, unsigned seed);
