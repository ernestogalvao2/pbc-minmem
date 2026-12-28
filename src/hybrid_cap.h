// hybrid_cap.h — [cap, 2026-12-04] Task 2 (hybrid PBC) with the LIVE magic register as the budget.
//
// Today's Task 2 virtualizes gadgets until the number of physical magic qubits is <= M
// (--max-magic), i.e. against the magic COUNT t.  The qubits held at once are only the live
// register of the compressed statevector (two-sided / reordered schedules).  `--cap C`
// virtualizes only until EVERY sample's live register is <= C.
//
//   * Gate-level sampling: a virtual T is the Clifford-channel mixture
//       T = 1/2 I - (sqrt2-1)/2 Z + (sqrt2/2) S        (T†: S† instead of S), l1 = sqrt2,
//     drawn BEFORE the shot, so each sample is an ordinary Clifford+T circuit, compiled once per
//     distinct kind string and run for ONE shot.  The sample is rewritten with its T gates in the
//     order the selection assumed (pi \ V, pinned rotation blocks) and compiled with --two-sided.
//   * Selection: Gamma = the environment stabilizer state of the circuit (brainstorm Theorem 2).
//     A sample with type pattern b (type 0 = I/Z, type 1 = S) has as environment state Gamma
//     with the virtual qubits measured in X (type 0) or Y (type 1).  This gives the cut profile
//     of every pattern from one echelon basis; the virtual set is chosen greedily so that the
//     WORST pattern's register (inherited order pi \ V) is <= C.
//   * One readout (Task 2): free T/T† gadgets are deleted with the true readout (as
//     --free-gadgets); the samples are then scheduled with EVERY qubit measured (the extra
//     outcomes are discarded; "variant (iii)").
// Model, checks and numbers: ../peakvirt_2026-12-04/RESULTS.md (Python reference: peaklib.py).

#pragma once

#include "hw_profile.h"
#include "pbc_compiler.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cap {

// ---------- GF(2) bit vector ----------
struct Bits {
    std::vector<uint64_t> w;
    Bits() = default;
    explicit Bits(int nbits) : w((nbits + 63) / 64, 0) {}
    bool get(int i) const { return (w[i >> 6] >> (i & 63)) & 1u; }
    void set(int i) { w[i >> 6] |= (uint64_t(1) << (i & 63)); }
    void flip(int i) { w[i >> 6] ^= (uint64_t(1) << (i & 63)); }
    void x(const Bits& o) { for (size_t k = 0; k < w.size(); ++k) w[k] ^= o.w[k]; }
    bool any() const { for (auto v : w) if (v) return true; return false; }
    int top() const;                       // highest set bit, -1 if zero
    int popcount() const;
    bool operator<(const Bits& o) const { return w < o.w; }
    bool operator==(const Bits& o) const { return w == o.w; }
};

// ---------- [Prop. prop:qp / prop:qp-multi] gate-level unitary Clifford QPDs ----------
enum class BlockKind { T, Tdg, Rz, CS, CSdg, CCZ };

struct BlockTerm {
    double w = 0.0;        // exact quasiprobability weight (may be negative)
    int type_idx = 0;      // index into BlockQP::types (shared unsigned env stabilizer group)
    uint8_t a_mask = 0;    // bit u = Pauli Z on local axis u
    uint8_t b_mask = 0;    // bit u = phase S on local axis u
    uint8_t c_mask = 0;    // bit 0 = CZ(0,1), bit 1 = CZ(0,2), bit 2 = CZ(1,2)
};

struct BlockType {
    uint8_t b_mask = 0;    // S bits on local axes 0..k-1
    uint8_t c_mask = 0;    // CZ edge bits on local axes
    double mass = 0.0;     // sum |w| over terms of this type
    double f_factor = 0.0; // adaptive edge factor = l1 * mass
};

struct BlockQP {
    BlockKind kind = BlockKind::T;
    int k = 1;             // magic qubits / axes: 1 (T/Tdg/Rz), 2 (CS/CSdg), 3 (CCZ)
    double theta = 0.0;    // radians (for T/Tdg/Rz)
    double l1 = 1.0;       // exact minimal unitary Clifford l1: |c|+|s|, 5/2, or 11/4
    std::vector<BlockTerm> terms;  // 3 (T/Tdg/Rz), 7 (CS/CSdg), 15 (CCZ)
    std::vector<BlockType> types;  // 2 (T/Tdg/Rz), 4 (CS/CSdg), 8 (CCZ)
};

BlockQP block_qp_of(BlockKind kind, double theta = 0.0);

struct GateQP {
    double theta = 0.0;          // radians: +pi/4 (T), -pi/4 (T†), or arbitrary rz(theta)
    double w[3] = {0, 0, 0};     // weights for kinds 'i' (I), 'z' (Z), 's' (S or S†)
    int s_reps = 1;              // 1 for S (sin >= 0), 3 for S† (sin < 0)
    double l1 = 1.0;             // |cos theta| + |sin theta| = |w[0]| + |w[1]| + |w[2]|
    double f0 = 1.0;             // adaptive type-0 edge factor: l1 * (|w[0]| + |w[1]|) = l1 * |cos|
    double f1 = 1.0;             // adaptive type-1 edge factor: l1 * |w[2]| = l1 * |sin|
};

GateQP gate_qp_of(double theta);

// ---------- the model of a diagonal-block circuit (T/T†, rz(theta), CS/CS†, CCZ) ----------
class CapModel {
public:
    // lines: circuit lines (q_stab names); T/T†, rz(theta), CS/CS†, CCZ lines are the blocks.
    // Readout for the model: EVERY qubit (variant (iii)).
    CapModel(const std::vector<std::string>& lines, int q_count);

    int t() const { return t_; }               // number of magic blocks (== magic qubits if all k=1)
    int n_env() const { return E_; }           // total environment / magic qubits (sum_j k_j)
    int n() const { return n_; }
    bool has_non_t() const { return has_non_t_; }
    bool has_multi_block() const { return has_multi_; }
    const BlockQP& block_qp(int j) const { return bqps_[j]; }
    int block_size(int j) const { return bqps_[j].k; }
    int n_types(int j) const { return static_cast<int>(bqps_[j].types.size()); }
    double type_factor(int j, int ty) const { return bqps_[j].types[ty].f_factor; }
    const GateQP& qp(int j) const { return qps_[j]; }
    double angle(int j) const { return bqps_[j].theta; }
    double l1(int j) const { return bqps_[j].l1; }
    double f0(int j) const { return qps_[j].f0; }
    double f1(int j) const { return qps_[j].f1; }
    int s_reps(int j) const { return qps_[j].s_reps; }
    double weight(int j, int kind_idx) const { return qps_[j].w[kind_idx]; }
    // anticommutation of gate blocks i and j (precedence: an order must keep i before j if i < j)
    bool anti(int i, int j) const { return anti_[i].get(j); }
    bool valid_order(const std::vector<int>& order) const;
    // [Session 4] Structural getters for hardware-aware virtualization cost.
    std::vector<int> block_support_qubits(int j) const;
    int block_weight(int j) const;
    int block_anticomm_degree(int j) const { return anti_[j].popcount(); }

    // Single-axis fast paths: S_b(A_k) for k = 0..|order| (bit i = type of V[i]).
    std::vector<std::vector<int>> profiles(const std::vector<int>& V, const std::vector<int>& order,
                                           const std::vector<uint32_t>& patterns, int ctrl = 0) const;
    std::vector<std::vector<int>> profiles64(const std::vector<int>& V, const std::vector<int>& order,
                                             const std::vector<uint64_t>& patterns, int ctrl = 0) const;
    // General multi-block path (Block-Level Lemma V): each pattern is a vector of type indices
    // pat[i] in [0, n_types(V[i])) for i = 0..|V|-1.
    // If mid_out != nullptr, also fills (*mid_out)[pi][k] = S_mid(A_k, E_{order[k]}) for k=0..|order|-1
    // (the exact mid-block cut entropy for a lowered 3-T CS / 7-T CCZ block, via split Z-then-X echelon).
    std::vector<std::vector<int>> profiles_blocks(const std::vector<int>& V, const std::vector<int>& order,
                                                  const std::vector<std::vector<uint8_t>>& patterns,
                                                  int ctrl = 0,
                                                  std::vector<std::vector<int>>* mid_out = nullptr) const;
    std::vector<int> plain_profile(const std::vector<int>& order,
                                   std::vector<int>* mid_out = nullptr) const;
    // pattern-independent upper bound min(S(A_k), S(A_k u E(V))) (and optionally S_mid upper bound)
    std::vector<int> bound_profile(const std::vector<int>& V, const std::vector<int>& order,
                                   std::vector<int>* mid_out = nullptr) const;
    // a good valid order: the better (width, then area) of a beam search (width B) and a greedy
    std::vector<int> best_order(int beam_width = 30, bool lower_physical = true) const;

    // generators of Gamma: x bits [0,E), z bits [E,2E)
    const std::vector<Bits>& gamma() const { return G_; }

private:
    int n_ = 0, t_ = 0, E_ = 0;
    bool has_non_t_ = false;
    bool has_multi_ = false;
    std::vector<BlockQP> bqps_;        // per-block unitary Clifford QPD
    std::vector<GateQP> qps_;          // legacy 1-qubit view (valid for k=1 blocks)
    std::vector<int> blk_env_;         // starting environment qubit index for each block
    std::vector<Bits> ax_, az_;        // flattened axis bits over n qubits (length E_)
    std::vector<Bits> anti_;           // anti_[i]: blocks anticommuting with block i (over t_)
    std::vector<Bits> pred_;           // pred_[j]: earlier blocks anticommuting with block j (over t_)
    std::vector<Bits> G_;              // Gamma, E_ generators over 2*E_ bits
    std::vector<Bits> basis_env(const std::vector<int>& env_cols) const; // echelon on E_ env qubits
    int set_entropy_kernel(const Bits& D_blocks, std::vector<Bits>* kernel) const;
    int rank_at_block(const std::vector<Bits>& K, int blk) const;
    int rank_x_at_block(const std::vector<Bits>& K, int blk) const;
    std::vector<int> beam(int B, int* width, bool lower_physical = true) const;
    std::vector<int> greedy(int* width, bool lower_physical = true) const;
};

int register_of(const std::vector<int>& prof);   // single-axis helper: max over cuts before each gate, + 1
int register_of(const CapModel& M, const std::vector<int>& order, const std::vector<int>& prof);
int register_of_hybrid(const CapModel& M, const std::vector<int>& order,
                       const std::vector<int>& prof, const std::vector<int>& mid,
                       bool lower_physical = true);

struct Worst { int reg = 0; long area = 0; bool exact = true; };
Worst worst(const CapModel& M, const std::vector<int>& V, const std::vector<int>& order,
            bool lower_physical = true);
std::vector<int> rest(const std::vector<int>& order, const std::vector<int>& V);

// [Session 4] Hardware-aware virtualization cost functional J(V):
//   w_reg * max(0, reg - cap) + w_var * log(l1^2) + w_cx * cx_hat + w_age * age_hat + w_fb * D_fb
struct HwVirtCost {
    const hw::DeviceProfile* profile = nullptr;
    double w_reg = 100.0;
    double w_var = 1.0;
    double w_cx  = 0.0;
    double w_age = 0.0;
    double w_fb  = 0.0;
    double w_sens = 0.0;                  // [Session 5] weight for feedback blast-radius sensitivity
    std::vector<double> gate_sensitivity; // [Session 5] per-block sensitivity score
    bool enabled() const {
        return profile != nullptr || w_cx > 0.0 || w_age > 0.0 || w_fb > 0.0 ||
               (w_sens > 0.0 && !gate_sensitivity.empty());
    }
};

struct Selection { std::vector<int> V; int reg = 0; bool exact = true; };
// greedy: add the gadget minimising (worst register, worst area) over ALL patterns, until the
// worst register <= cap (or max_v gadgets).  When angle_aware = true (heterogeneous rz angles),
// prefers minimum log(l1^2) per unit register/area reduction.
Selection select_robust(const CapModel& M, const std::vector<int>& order, int cap, int max_v,
                        bool angle_aware = false, bool lower_physical = true,
                        const HwVirtCost* hw_cost = nullptr);
// [Session 4] Beam-guided robust selector scaling past max_v = 16 (uses sound bound_profile past EXACT_BUDGET).
Selection select_robust_beam(const CapModel& M, const std::vector<int>& order, int cap, int max_v,
                             int beam_w = 4, bool angle_aware = false, bool lower_physical = true,
                             const HwVirtCost* hw_cost = nullptr);
// control only (tests): greedy on the all-type-0 pattern, NOT robust
Selection select_identity(const CapModel& M, const std::vector<int>& order, int cap,
                          bool lower_physical = true);

// ---------- [Theorem thm:adaptive] adaptive decision tree ----------
struct AdaptiveNode {
    int gate = -1;       // block index in [0, t) to virtualize; -1 = leaf
    int child0 = -1;     // type 0 child node index (legacy alias for children[0])
    int child1 = -1;     // type 1 child node index (legacy alias for children[1])
    std::vector<int> children; // size = n_types(gate): 2 (T/Rz), 4 (CS/CSdg), 8 (CCZ)
    int leaf_reg = 0;    // model register at this leaf
    double sub_l1 = 1.0; // bottom-up subtree l1 norm Z(u) = sum_tau mu_{g,tau} Z(child_tau)
};

struct AdaptiveTree {
    std::vector<AdaptiveNode> nodes;
    int leaves = 0;      // number of leaves (= E[W^2] for T/T† gates)
    int max_depth = 0;   // d_max
    double ew2 = 0.0;    // exact E[W^2] = sum_lambda prod_e (l1_{j(e)} * mu_e) [Theorem thm:adaptive(b)]
    double l1_total = 1.0; // exact tree l1 norm Z = E_p[W] = sum_lambda prod_e mu_e (Z^2 <= E[W^2])
    double l1_local = 0.0; // sum of |c_lambda| over local (leaf_reg == 0) leaves
    double w_max = 1.0;  // exact max_lambda prod_{j in V_lambda} l1_j [Theorem thm:adaptive(c)]
    int worst_reg = 0;   // max leaf_reg over all leaves (<= cap iff complete)
    bool complete = false;
};

// Build a greedy adaptive decision tree (Theorem thm:adaptive / peaklib.select_adaptive).
// excess_key = false: (max(r0,r1), r0+r1, a0+a1) [peaklib.py];
// excess_key = true:  (max(0,r0-cap)+max(0,r1-cap), max(r0,r1), a0+a1) [leaf-targeted];
// angle_aware = true: branch-weighted cost using exact l1, f0, f1 for heterogeneous rz angles.
AdaptiveTree select_adaptive(const CapModel& M, const std::vector<int>& order, int cap,
                             int max_depth, int max_leaves = 4096, bool excess_key = false,
                             bool angle_aware = false, bool lower_physical = true,
                             const HwVirtCost* hw_cost = nullptr);

// Prune a static robust virtual set V into an adaptive decision tree by stopping each branch
// as soon as its pattern register <= cap. Guarantees leaves <= 2^|V| and max_depth <= |V|.
AdaptiveTree prune_static_tree(const CapModel& M, const std::vector<int>& order,
                               const std::vector<int>& V_rob, int cap,
                               bool lower_physical = true);

// Validated Bernstein (use_bennett = false, Theorem thm:adaptive(c)) or Bennett (use_bennett = true)
// sample count for estimating a probability p = (1 - E[xi])/2 within `precision` at `confidence`,
// where E[xi^2] <= ew2 and |xi| <= w_max. Throws std::invalid_argument / std::overflow_error.
int64_t adaptive_samples(double ew2, double w_max, double precision, double confidence,
                         bool use_bennett = false);

// Universal closed-form Binomial sample count via Alfers-Dinges (1984) / Zubkov-Serov (2013)
// + Pinsker's inequality for +/-1-valued observables (readout probability p = (1 - E[xi])/2)
// with constant shot weight l1_norm >= 1 (static virtual set or optimal subtree-l1 IS adaptive tree):
//   N_ZS = ceil( ((z_{delta/2} + sqrt(z_{delta/2}^2 + 16 * eps / Z)) / (4 * eps / Z))^2 ).
int64_t binomial_zs_samples(double l1_norm, double precision, double confidence);

// exact enumeration of patterns while 2^v * t <= this; above it the bound (still valid)
constexpr long EXACT_BUDGET = 1L << 20;

// ---------- the Task-2 driver ----------
struct CapOptions {
    int cap = 0;                 // live magic qubits allowed per sample
    // false (default): every sample is resynthesized in the inherited order pi \ V (pinned rotation
    // blocks) and compiled with --two-sided, for which the model's register is guaranteed in the
    // checks; true: the fork's own --reorder search per sample (a heuristic: it exceeded the model
    // on some samples, ../peakvirt_2026-12-04/xcheck_cap.py)
    bool fork_order = false;
    bool adaptive = false;       // [Theorem thm:adaptive] adaptive decision-tree virtualization
    bool use_bennett = false;    // tighten Bernstein -> Bennett inequality (strictly <= N_Bern)
    bool opt_sampling = false;   // optimal subtree-l1 IS (Z^2 <= E[W^2]) + Zubkov-Serov Binomial bound N_ZS
    // [B6b] true (default): virtualize cut CS/CCZ blocks natively (l1=5/2, 11/4) while lowering
    // unvirtualized physical CS/CCZ blocks to diagonal 3-T/7-T whenever S_mid+1 < S(A)+k.
    bool lower_physical_blocks = true;
    // [C10] true (default): run exact block free-subgroup closure (prop:restrict-cp) before and
    // inside --cap selection, collapsing rank-1/rank-2 free CS/CS†/CCZ blocks to 0-magic-qubit
    // auxiliary measurements + conditional Cliffords and exploiting type-dependent cascade.
    bool partial_reduce_blocks = true;
    double precision = 0.01;
    double confidence = 0.99;
    unsigned seed = 0;
    int num_threads = 1;
    int greedy_order = -1;
    int rus_cap = 20;
    // Unread-qubit completion for --cap: 3 = joint (Paper 1 Thm 3.2, default, achieves
    // floor((t+1)/3)+1 on the base circuit), 1 = legacy Z completion on unread qubits.
    int complete_readouts = 3;
    int max_v = 16;              // max depth / static gadgets (2^v samples x 3^v kinds)
    int max_leaves = 4096;       // safety cap on adaptive tree leaves
    int beam_width = 30;
    int robust_beam_width = 4;   // [Session 4] beam width for select_robust_beam
    HwVirtCost hw_cost;          // [Session 4] hardware-aware virtualization cost functional
    int over_cap_budget = 0;     // [Session 4] max extra virtualized gates when reg_base <= cap
    double over_cap_max_l1 = 2.5;// [Session 4] max L1 norm multiplier for over-cap virtualization
    // [review 2026-12-05, P1.5] true: every shot through the string pipeline, as before that
    // change (default: the tableau pipeline on a pattern built once per sample circuit; same
    // samples).  Kept for the comparison in test_hybrid_cap.
    bool string_shots = false;
    // Opt-in readout-only m=1 B1 (L1c/L2_fast discard + pair-contraction) + B2 (adaptive-tree
    // leaf stopping with FAIR_DROP) inside Task 2 --cap. Clifford+T, m=1 only.
    bool readout_only_m1 = false;
    int ro_max_states = 200000;
    // If true under readout_only_m1, bypass the zero-shot exact Fourier analytic mean return
    // and execute the compiled readout-only quantum/tree sampler for benchmarking.
    bool ro_force_sample = false;
    // test hooks (controls; never set by main)
    bool ctrl_flip_z_sign = false;   // wrong quasi-probability weight
    bool ctrl_identity_select = false;   // non-robust selection
    bool ctrl_reject_leaves = false; // control K1: reject deep/odd leaves -> biased estimate
    LiveBackend* backend = nullptr;  // borrowed for this single-worker call only
    bool use_exec_cfg = false;       // when true, use exec_cfg instead of process-wide pivot globals
    ExecConfig exec_cfg{};
};

struct CapResult {
    double probability = 0;      // estimate of P(readout = 1), as Task 2
    int64_t nr_samples = 0;      // [review 2026-12-05, bug 6: was int]
    double l1_norm = 1;          // static: prod_{j in V} l1_j; adaptive: rms weight sqrt(E[W^2])
    double total_time_s = 0;
    double plan_time_s = 0;      // offline planning + sample-circuit compilation before shots
    int t_in = 0, t_opt = 0, n_deleted = 0, n_blocks_reduced = 0, t_red = 0;   // magic blocks: input, after opt, deleted, partially reduced, left
    int n_rot_in = 0, n_rot_red = 0;                     // continuous-angle rz(theta) gates: input, after reduction
    int n_cs_in = 0, n_cs_red = 0;                       // CS/CS† gates: input, after reduction
    int n_ccz_in = 0, n_ccz_red = 0;                     // CCZ/CCX gates: input, after reduction
    int reg_base = 0;            // model register of the reduced circuit (order pi), no virtual gadget
    std::vector<int> V;          // static virtual gadgets (empty if adaptive tree was used)
    int worst_reg = 0;           // model: worst register over all patterns / leaves
    bool exact = true;           // worst_reg from exact enumeration (else the bound)
    bool used_adaptive = false;  // true if an adaptive decision tree beat static Hoeffding
    int adaptive_leaves = 0;     // number of leaves of the adaptive tree
    int adaptive_max_depth = 0;  // d_max of the adaptive tree
    double adaptive_ew2 = 0.0;   // exact E[W^2] of the adaptive tree (= leaves for T/T†)
    double adaptive_l1_total = 1.0; // exact tree l1 norm Z = E_p[W] (Z^2 <= E[W^2])
    double adaptive_l1_local = 0.0; // sum of |c_lambda| on local (leaf_reg == 0) leaves
    double adaptive_w_max = 1.0; // exact W_max = max_lambda prod_{j in V_lambda} l1_j
    int64_t static_samples_ref = 0; // static Hoeffding/ZS sample count for comparison (0 if not ok)
    std::string static_samples_ref_status = "not_computed"; // "ok", "search_limited", "infeasible", "overflow", "not_computed"
    int static_samples_ref_max_v = 0; // effective max-v budget searched for static_samples_ref
    int n_compiled = 0;          // distinct sample circuits compiled
    int n_blocks_lowered = 0;    // physical CS/CCZ block instances lowered to 3-T/7-T across compiled samples
    int live_max = 0;            // largest live register across all executed shots (and probes)
    int n_over_cap = 0;          // executed shots (or probe shots if N == 0) exceeding the cap
    int magic_min = 0, magic_max = 0;   // magic qubits per compiled sample (after its pass)
    int over_cap_virtualized = 0;// [Session 4] extra gates virtualized while reg_base <= cap
    double hw_cost_before = 0.0; // [Session 4] J(empty) before virtualization
    double hw_cost_after = 0.0;  // [Session 4] J(V) after virtualization
    int rus_cap_used = 20;
    int rus_max_ladders = 0;
    int64_t rus_failures = 0;
    int64_t rus_failed_shots = 0;
    double rus_sys_error_bound = 0.0;
    double rus_stat_precision = 0.0;
    bool rus_guarantee_valid = true;
    // Readout-only m=1 telemetry (populated when CapOptions::readout_only_m1 is true).
    bool ro_used = false;
    bool ro_eligible = false;
    std::string ro_method;
    std::string ro_skip_reason;
    int ro_fair_dropped = 0;
    int ro_w_sim_max = -1;
    int ro_leaves_total = 0;
    bool ro_baseline_fallback = false;
    bool ro_exact_mean = false;
    std::string ro_exact_mu_a_hex;
    std::string ro_exact_mu_b_hex;
    int ro_exact_mu_exp2 = 0;
    int ro_fourier_peak_entries = 0;
    int ro_fourier_support = 0;
    std::vector<double> xi;      // per-sample values (sign * weight * (-1)^bit)
};

CapResult hybrid_cap(const std::string& file_loc, const std::string& circuit, const CapOptions& opt);

// [Session 4] Multi-observable batch Task 2 (QWC grouping + shared sample compilation & shot pool).
struct PauliObservable {
    double coeff = 1.0;
    std::string label;           // original text representation
    std::vector<std::pair<int, char>> terms; // sorted (qubit, 'X'|'Y'|'Z')
};

struct BatchObservableResult {
    std::string label;
    double coeff = 1.0;
    double estimate = 0.0;
    double stderr_est = 0.0;
    int group_idx = 0;
    int64_t shots = 0;
};

struct BatchCapResult {
    std::vector<BatchObservableResult> observables;
    double weighted_sum = 0.0;
    double weighted_stderr = 0.0;
    int n_groups = 0;
    int n_compiled = 0;
    int64_t total_shots = 0;
    int live_max = 0;
    int n_over_cap = 0;
    double max_l1_norm = 1.0;
    int64_t rus_failures = 0;
    int64_t rus_failed_shots = 0;
    double rus_max_sys_error_bound = 0.0;
    bool rus_guarantee_valid = true;
    double total_time_s = 0.0;
};

std::vector<PauliObservable> parse_observables_text(const std::string& text, int n_qubits);
std::vector<PauliObservable> load_observables_file(const std::string& path, int n_qubits);
int eval_clifford_zmask_qasm(int n, const std::vector<std::string>& lines,
                             const std::vector<int>& z_qubits);
BatchCapResult hybrid_cap_batch(const std::string& file_loc, const std::string& circuit,
                                const std::vector<PauliObservable>& observables,
                                const CapOptions& opt);

}  // namespace cap
