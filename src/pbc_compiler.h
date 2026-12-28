// pbc_compiler.h — PBC compilation loop, greedy optimizer, simulation.
// Ported from c_and_c.py (F.C.R. Peres) to C++.
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.
//
// Sessions 3-4: find_new_Pauli, greedy, compiling (single step),
//               qu_computing (dummy + statevector), run_pbc (outer loop).
// MBQC-3: PbcStateMbqc, compiling_mbqc, run_pbc_mbqc.

#pragma once

#include "clifford_tableau.h"
#include "mbqc_pattern.h"
#include "onewqc.h"
#include "pauli_operator.h"
#include "qasm_parser.h"
#include "gadgets.h"
#include "statevector.h"
#include "live_backend.h"

#include <cstdint>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ---------- Quantum computation result ----------

struct QuComputingResult {
    int outcome;
    int depth;
};

// ---------- Compilation state ----------
// Bundles all mutable state that `compiling()` reads and modifies.

// [M5] Statevector over the magic blocks activated so far (repeat-until-success
// mode).  A block joins the state (as a tensor factor in its resource state) the
// first time a measured Pauli acts on one of its qubits, so unused ladder rungs
// never cost memory.  pos[j] = statevector qubit of magic qubit j (-1: inactive).
struct LazyMagicState {
    std::vector<Statevector::Complex> amps;   // 2^n_active amplitudes (empty: none yet)
    std::vector<int> pos;
    int n_active = 0;
};

// [M5] Measure `current_Pauli` (its magic-register part) on the lazily built state.
QuComputingResult qu_computing_lazy(int q_count, int t_count,
                                    const PauliOperator& current_Pauli,
                                    LazyMagicState& st,
                                    const std::vector<MagicBlock>& blocks,
                                    std::mt19937& rng);

// [#2, 2026-12-02] How statevector mode represents the magic register.
//   Eager:      all t magic qubits from the first quantum measurement (inherited;
//               2^t amplitudes).
//   Lazy:       [M5] blocks tensored in when first touched; never shrinks.
//   Compressed: lazy + one qubit removed after every quantum measurement (below).
//   Auto:       Compressed (default for every statevector run since 2026-12-02;
//               before that only in RUS mode).  Its outcomes coincide with Eager's
//               (see below), so outputs without rotations are unchanged.
// Lazy and Compressed draw one uniform number per quantum measurement and compare it
// with P(outcome +1).  Eager (inherited) draws one more before every quantum
// measurement after the first of a shot (sv.reset of its auxiliary qubit) when t > 1;
// Compressed reproduces that extra draw for circuits without rotations.  So for the
// same seed Compressed gives the same outcomes as Eager (no rotations) and as Lazy
// (RUS mode), up to rounding of the outcome probability.
// SplitMix64 hash of (seed, shot_idx) so adjacent seeds produce independent shot streams.
inline unsigned mix_shot_seed(unsigned seed, int shot_idx) {
    uint64_t x = (static_cast<uint64_t>(seed) << 32) ^
                 static_cast<uint64_t>(static_cast<uint32_t>(shot_idx)) ^
                 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    return static_cast<unsigned>(x ? x : 1ULL);
}

enum class SvMode { Auto, Eager, Lazy, Compressed };

// Parse "auto" / "eager" / "lazy" / "compressed"; throws std::invalid_argument.
SvMode parse_sv_mode(const std::string& s);
const char* sv_mode_name(SvMode m);

// [#2, 2026-12-02] Compressed lazy statevector.  Like LazyMagicState, but after a
// quantum measurement of a Pauli P, Clifford gates (h, s, cx on live qubits) map P to
// +-Z_k on one live qubit k; k is projected and removed from the dense vector.
// The gates form a frame W: a later Pauli Q is measured as W Q W^dagger.  PBC
// quantum-measures only Paulis that commute with every earlier one, so W Q W^dagger
// acts on removed qubits as I or Z, whose values are known.  The dense vector holds
// (#activated - #quantum measurements) qubits; by the rank argument of
// REVIEW_rus_2026-12-02.md (C1, C5) that is at most q_count, plus the qubits of a
// block being activated.  Slots number the activated magic qubits in activation order.
// Policy for choosing which live qubit in the support of a Pauli measurement is
// measured and released as the pivot:
//   Newest (default, LIFO): highest compact slot index (preserves legacy seeded outputs)
//   Oldest (FIFO): lowest compact slot index (retires the longest-lived qubit first)
//   Deadline: oldest qubit once its age >= pivot_max_age, else newest (LIFO)
//   Weighted: minimizes post-pivot live frame weight - pivot_age_weight * age
//   Lookahead: minimizes multi-step frame weight over horizon 1..3
//   HwAware: delegates pivot selection to LiveBackend::choose_pivot (falls back to Weighted)
enum class PivotPolicy { Newest, Oldest, Deadline, Weighted, Lookahead, HwAware };
const char* pivot_policy_name(PivotPolicy p);
PivotPolicy parse_pivot_policy(const std::string& s);
PivotPolicy& pivot_policy_default();

// Parallel commuting-batch readout execution mode (Task 1 CompactTableau):
//   Off (default): 1 quantum measurement per readout/RTT round (legacy sequential)
//   Strict: batch contiguous causally-independent reads in exact schedule order
//   Dag: bounded-window causal-DAG wave batching (zero-new-qubit-first, capped at batch_width_cap)
enum class BatchReadoutMode { Off, Strict, Dag };
const char* batch_readout_name(BatchReadoutMode m);
BatchReadoutMode parse_batch_readout(const std::string& s);
BatchReadoutMode& batch_readout_default();
int& batch_width_cap_default();

bool& sv_fp32_default();
std::string& out_b8_path_default();
bool msi_has_direct_sim_ops(const MsiResult& msi);
int& pivot_max_age_default();
double& pivot_age_weight_default();
int& pivot_horizon_default();

// Thread-safe per-call execution configuration (bypasses process-wide pivot/SV globals).
struct ExecConfig {
    PivotPolicy pivot_policy = PivotPolicy::Newest;
    int pivot_max_age = 0;
    double pivot_age_weight = 1.0;
    int pivot_horizon = 2;
    BatchReadoutMode batch_readout = BatchReadoutMode::Off;
    int batch_width_cap = 0;   // <= 0: cap at sequential W_peak (zero extra live qubits)
    bool sv_fp32 = false;
    std::string out_b8_path;

    static ExecConfig from_globals();
};

struct CompressedMagicState {
    // Persistent workspace configuration, retained through per-shot reset().
    LiveBackend* backend = nullptr;
    int backend_limit = 26;
    int sv_threads = 1;
    PivotPolicy pivot_policy = PivotPolicy::Newest;
    int pivot_max_age = 0;                    // Deadline policy threshold (0 = unlimited)
    double pivot_age_weight = 1.0;            // Weighted policy age weight lambda
    int pivot_horizon = 2;                    // Lookahead policy horizon (clamped 1..3)
    bool next_gates_feedback = false;         // per-call tag forwarded to LiveRead
    int next_causal_depth = 0;                // per-call tag forwarded to LiveRead
    std::vector<int> slot_birth;              // live compact slot -> activation step
    std::vector<Statevector::Complex> amps;   // over the live slots (empty: none yet)
    std::vector<int> slot;                    // magic qubit -> slot (-1: inactive)
    std::vector<int> block_of;                // magic qubit -> index in the block list
    std::vector<int> pos;                     // slot activation record (kept for diagnostics/tests)
    int n_slots = 0;                          // activated slots so far
    int n_live = 0;
    int max_live = 0;                         // largest n_live in this shot
    int n_meas = 0;                           // quantum measurements so far
    int n_removed = 0;                        // removed slots so far
    int rem_stride = 0;                       // words per generator in rem_x/rem_z = ceil(t_count/64)
    bool eager_rng = false;                   // reproduce Eager's extra RNG draw
    size_t synced_blocks = 0;                 // incremental block_of sync cursor

    // Incremental bit-packed symplectic frame U (X-before-Z convention):
    // Generator g = 2*s is U X_s U^dagger; g = 2*s + 1 is U Z_s U^dagger.
    // Live bits live in uint64_t (n_live <= 63 for live backends, <= COMPRESSED_MAX_LIVE = 26
    // for the dense CPU statevector); removed bits are frozen permanently in rem_x/rem_z.
    // Eliminates O(M^2) gate-list replay.
    std::vector<uint64_t> live_x;
    std::vector<uint64_t> live_z;
    std::vector<uint8_t>  gen_ph;
    std::vector<int>      gen_rem_words;      // active non-zero words in rem_x/rem_z for gen g
    std::vector<uint64_t> rem_x;              // 2*n_slots * rem_stride
    std::vector<uint64_t> rem_z;              // 2*n_slots * rem_stride
    std::vector<uint64_t> rem_val;            // bit r = Z value of removed slot r
    std::vector<int>      active_gens;        // generators g with (live_x[g] | live_z[g]) != 0

    // Reusable scratch buffers (retain capacity across measurements & shots).
    std::vector<Statevector::Complex> scratch_amps;
    std::vector<uint64_t> acc_rx;
    std::vector<uint64_t> acc_rz;
    std::vector<char> counted;

    void reset() {
        amps.clear();
        slot.clear();
        block_of.clear();
        pos.clear();
        n_slots = 0;
        n_live = 0;
        max_live = 0;
        n_meas = 0;
        n_removed = 0;
        rem_stride = 0;
        eager_rng = false;
        synced_blocks = 0;
        next_gates_feedback = false;
        next_causal_depth = 0;
        slot_birth.clear();
        live_x.clear();
        live_z.clear();
        gen_ph.clear();
        gen_rem_words.clear();
        rem_x.clear();
        rem_z.clear();
        rem_val.clear();
        active_gens.clear();
    }
};

// [#2] Measure `current_Pauli` (its magic-register part) on the compressed state.
QuComputingResult qu_computing_compressed(int q_count, int t_count,
                                          const PauliOperator& current_Pauli,
                                          CompressedMagicState& st,
                                          const std::vector<MagicBlock>& blocks,
                                          std::mt19937& rng);
QuComputingResult qu_computing_compressed_packed(int q_count, int t_count,
                                                 const uint64_t* mx, const uint64_t* mz,
                                                 uint8_t sign,
                                                 CompressedMagicState& st,
                                                 const std::vector<MagicBlock>& blocks,
                                                 std::mt19937& rng);

// [C5, 2026-12-02] Size of the compressed register, counted structurally (no
// amplitudes): at each quantum measurement the blocks the Pauli touches are
// activated, then one qubit is removed.  A quantum (independent) Pauli has a
// magic part independent of the earlier ones, so its live support is never empty
// and the count equals CompressedMagicState::max_live exactly.  By report
// Proposition 4 the activated blocks do not depend on the outcomes (proved without
// rotations and with greedy off; observed otherwise), so one dummy probe shot gives
// the register size before any statevector is allocated.  Updated in every mode.
struct LiveCount {
    std::vector<int> block_of;  // magic qubit -> first qubit of its block
    std::vector<int> block_size;// magic qubit -> size of its block
    std::vector<char> active;   // indexed by a block's first qubit
    int activated = 0;          // activated magic qubits
    int n_meas = 0;             // quantum measurements so far
    int peak = 0;               // largest activated - n_meas after an activation
    size_t synced_blocks = 0;   // incremental sync cursor for dynamic RUS blocks
    void reset() {
        block_of.clear();
        block_size.clear();
        active.clear();
        activated = 0;
        n_meas = 0;
        peak = 0;
        synced_blocks = 0;
    }
    void on_quantum_measurement(int q_count, int t_count, const PauliOperator& P,
                                const std::vector<MagicBlock>& blocks);
    void on_quantum_measurement_packed(int t_count, const uint64_t* mx, const uint64_t* mz,
                                       const std::vector<MagicBlock>& blocks);
};

// [P5, 2026-12-03] Report Proposition 5, computed from the compiled (MSI) circuit before
// any shot.  Dephased skeleton: the unconditional Clifford lines run on |0^q> as an
// unsigned stabilizer group S, every gadget CNOT "cx q_stab[d],q_magic[j]" Z-dephases d
// (if-lines skipped: corrections are diagonal on dephased qubits, later rungs re-dephase),
// and the measured data qubits are dephased at the end.  Then, in EVERY shot,
//   A (anti-commuting steps) = q - rank S,
//   D (dependent or deterministic steps) = rank S - s,
//   r (quantum measurements) = g - (q - m - s),
// where s = rank of S restricted to the unmeasured qubits, m = measured data qubits and
// g = gadget measurements performed in that shot.  valid = false if the circuit holds a
// line the predictor does not model (it then predicts nothing).
struct SkeletonCounts {
    bool valid = false;
    int q = 0, m = 0, rank = 0, s = 0;
    int A = 0, D = 0;
    int offset = 0;     // q - m - s, so r = g - offset
};
SkeletonCounts dephased_skeleton_counts(const std::vector<std::string>& msi_lines, int q_count);

struct PbcState {
    std::vector<std::string> circuit_list;
    int q_count;
    int t_count;
    int first_gate_index;

    std::vector<PauliOperator> pipc_Paulis;
    std::vector<int> pipc_outcomes;
    std::vector<PauliOperator> reduced_pipc_cache;  // cached reductions of pipc_Paulis[q_count..]
    BitMatrix matrix;

    std::vector<PauliOperator> all_Paulis;
    std::vector<int> all_outcomes;

    bool first_qm = false;
    bool dummy = true;
    int greedy_order = -1;

    // Statevector for real simulation (empty when dummy=true or before first qm)
    std::vector<Statevector::Complex> state_vector;

    // Which magic qubits are T† (0-based indices into magic register)
    std::vector<int> tdg_indices;

    // [magic fork] Resource state of each magic block.  When empty, compiling()
    // derives one T/T† block per magic qubit from tdg_indices (legacy callers).
    std::vector<MagicBlock> magic_blocks;

    // [magic fork] Classical bits recorded so far ("c_magic[3]" -> 0/1), used to
    // evaluate multi-bit if-conditions such as "if(c_magic[0]==1&&c_magic[1]==1)".
    std::unordered_map<std::string, int> cbit_values;

    // [M5] Repeat-until-success mode (circuit has rotation ladders).  It now only
    // selects the statevector RNG stream (measure_magic); the measurement rules are
    // chosen by the compiling() overload (labelled = every Task-1 run).
    bool rus_mode = false;
    int n_gadget_meas = 0;     // gadget measurements performed (labelled compiling)
    int n_ac_steps = 0, n_dd_steps = 0;   // [P5] anti-commuting / dependent+deterministic
    // [item 1] Positions in all_outcomes of the output measurements (classical
    // target in c_stab), in processing order (labelled compiling only).
    std::vector<int> output_idx;
    // [item 1] Index of the if-lines by condition bit, built on the first
    // resolution of a shot.  Every V line is inserted at first_gate_index, which
    // precedes every if-line, so an if-line's current position is its position at
    // build time plus (v_inserted - if_v_base).
    std::unordered_map<std::string, std::vector<int>> if_by_bit;  // bit -> if-line ids
    std::vector<int> if_pos;          // if-line id -> position at build time
    std::vector<char> if_done;        // if-line id -> resolved (dropped or applied)
    bool if_index_built = false;
    int v_inserted = 0;               // V lines inserted into circuit_list so far
    int if_v_base = 0;                // v_inserted when the index was built
    int rus_failures = 0;      // capped ladders that ran out of rungs
    LazyMagicState lazy;
    // [#2] statevector representation (Auto = Compressed)
    SvMode sv_mode = SvMode::Auto;
    CompressedMagicState comp;
    LiveCount live;                   // [C5]

    // RNG (seeded per-shot in run_pbc, or once for testing)
    std::mt19937 rng;
};

// [M5] What the consumed measure line measured.
struct MeasureInfo {
    std::string cbit;   // classical target, e.g. "c_magic[3]" (empty if none)
    bool magic = false; // measured register is q_magic (= gadget measurement)
    bool output = false; // [item 1] classical target in c_stab (an output bit)
    int line = -1;       // [item 1] position of the consumed measure line
};

// ---------- Free functions ----------

// Extract the next Pauli operator from the circuit list.
// Modifies circuit_list in place (blanks the consumed measurement line).
PauliOperator find_new_Pauli(std::vector<std::string>& circuit_list,
                             int q_count, int t_count);
// [M5] Same, also reporting the consumed measure line (info may be null).
PauliOperator find_new_Pauli(std::vector<std::string>& circuit_list,
                             int q_count, int t_count, MeasureInfo* info);
// [M5] True if circuit_list still contains an unconditional measure line.
bool has_measure_line(const std::vector<std::string>& circuit_list);

// Extract a Pauli for a specific measurement line (identified by string match).
// Like find_new_Pauli, but targets the line matching `target_measure_line`
// instead of the first "measure" line found.  Used by the 1WQC pre-compilation
// pipeline where measurements are processed in a reordered sequence.
PauliOperator find_targeted_Pauli(std::vector<std::string>& circuit_list,
                                  int q_count, int t_count,
                                  const std::string& target_measure_line);

// Greedy weight-reduction: try combinations of previously measured Paulis
// to reduce the magic weight of current_Pauli.
PauliOperator greedy(int q_count, int t_count,
                     const std::vector<PauliOperator>& pipc_Paulis,
                     const std::vector<int>& pipc_outcomes,
                     const PauliOperator& current_Pauli,
                     int order);

// Randomized greedy weight-reduction: samples random subsets of previously
// measured Paulis to find a lower-weight equivalent. Used in hybrid PBC.
PauliOperator random_greedy(int q_count, int t_count,
                            const std::vector<PauliOperator>& pipc_Paulis,
                            const std::vector<int>& pipc_outcomes,
                            const PauliOperator& current_Pauli,
                            int order,
                            std::mt19937& rng);

// Dummy quantum computation: coin-flip measurement.
// Returns the measurement outcome (0 or 1).
int qu_computing_dummy(const PauliOperator& current_Pauli, std::mt19937& rng);

// Real quantum computation via statevector simulation.
// Builds the controlled-Pauli measurement circuit, runs it on a Statevector,
// updates state.state_vector with the post-measurement state.
// tdg_indices: which magic qubit indices (0-based) should be initialized
// with T† instead of T (i.e., |A†⟩ = T†|+⟩ instead of |A⟩ = T|+⟩).
QuComputingResult qu_computing(int q_count, int t_count,
                               const PauliOperator& current_Pauli,
                               std::vector<Statevector::Complex>& state_vector,
                               const std::vector<int>& tdg_indices,
                               std::mt19937& rng);

// [magic fork] Same as qu_computing, but the magic register is prepared block by
// block from `blocks` (each block's resource state, see gadgets.h).
// qu_computing(..., tdg_indices, ...) == qu_computing_blocks(..., blocks_from_tdg(...), ...).
QuComputingResult qu_computing_blocks(int q_count, int t_count,
                                      const PauliOperator& current_Pauli,
                                      std::vector<Statevector::Complex>& state_vector,
                                      const std::vector<MagicBlock>& blocks,
                                      std::mt19937& rng);

// Single compilation step: process one Pauli in the generalized PBC.
// Modifies state in place; returns outcome via state.all_outcomes.back().
//
// [item 1] Labelled form (every Task-1 driver): `mi` comes from find_new_Pauli
// with MeasureInfo.  An anti-commuting outcome is post-selected to 0 iff the
// measurement is on q_magic; the outcome is stored under its classical bit and
// every if-line whose condition is now decided is resolved (dropped on a 0 bit,
// made unconditional when all its bits are 1); output measurements (target in
// c_stab) are recorded in state.output_idx.  No ordering assumption.
void compiling(PbcState& state, PauliOperator current_Pauli, const MeasureInfo& mi);
// Unlabelled form, the rules inherited from the Python code: the first
// q_count + t_count processed outcomes count as gadget measurements, and the next
// block of if-lines in the list takes this outcome.  Correct only when every
// gadget measurement precedes every output measurement and each gadget's if-lines
// follow it.  Used by Task 2 (hybrid) and by unit tests of single steps.
void compiling(PbcState& state, PauliOperator current_Pauli);

// Targeted compilation step for 1WQC pre-compilation.
// Like compiling(), but processes specific if-lines (from MeasurementOrder)
// instead of scanning for the first consecutive if-block.
// is_gadget: if true and the Pauli anti-commutes, post-select outcome to 0
//            (gadget measurements); if false, coin-flip (computational measurements).
void compiling_targeted(PbcState& state, PauliOperator current_Pauli,
                        const std::vector<std::string>& if_lines,
                        bool is_gadget);

// ---------- run_pbc result ----------

struct PbcResult {
    std::map<std::string, int> histogram;
    std::vector<int> shot_first_bit;  // [Session 5] first output bit per shot (0/1) for PEC/REM/ZNE  // outcome string → count
    int q_count;
    int t_count;
    int cx_count;   // original circuit CNOT count
    int hs_count;   // original circuit H+S count
    int nr_mmts;    // measurements in gadgetized circuit
    double total_time_s;
    double compile_time_s = 0.0;              // offline MSI/pattern/prefix setup before shots

    // [magic fork] gadget breakdown (t_count = total magic qubits);
    // n_cs = n_ccz = 0 for Clifford+T input.
    int n_t = 0;
    int n_cs = 0;
    int n_ccz = 0;

    // Compiled circuit resources (Scheme 1: auxiliary qubit), averaged over shots
    double compiled_depth;      // depth of PBC-compiled circuit
    double compiled_hs;         // single-qubit (H+S) gate count in compiled circuit
    double compiled_cx;         // CNOT count in compiled circuit
    int    compiled_qubits;     // t_count + 1 (magic qubits + auxiliary)
    double num_measured;        // number of actually measured Paulis
    double avg_magic_weight;    // average magic weight of measured Paulis
    int    max_magic_weight = 0; // [magic fork, M4] largest magic weight over all shots
                                 // (run_pbc / run_pbc_mbqc only; not written to files)
    // [M5] rotations: count, reserved ladder qubits, mean gadget measurements per
    // shot, capped-ladder failures (total over shots), histogram of measured Paulis.
    int n_rot = 0;
    int n_rus_qubits = 0;
    int n_rot_input = 0;            // [2026-12-02] rotations in the input (n_rot: compiled)
    std::vector<int> rus_ladder_len; // [2026-12-02] rungs of each compiled ladder
    double avg_gadget_meas = 0;
    int rus_failures = 0;
    int rus_failed_shots = 0;
    int rus_cap_used = 20;
    std::map<int, int> measured_hist;
    int shots_meas_ne_gadget = 0;   // [M5] RUS mode: shots with #quantum measurements != #gadget measurements
    // [#2] statevector mode actually used, and (Compressed only) the largest dense
    // register over all shots, in qubits (set by run_pbc / run_pbc_mbqc only)
    SvMode sv_mode = SvMode::Eager;
    int sv_max_live = 0;
    // [C5] live register from the structural count (LiveCount): probe = one dummy
    // shot before the shots run; min/max over the shots; shots whose count differs
    // from the compressed register's actual size (statevector mode; expected 0).
    // Set by run_pbc / run_pbc_mbqc only.
    int live_probe = 0;
    int live_min = 0, live_max = 0;
    int shots_live_mismatch = 0;

    // [P5] Proposition 5 prediction (skel.valid: Task 1 string/MBQC without --h-gadget)
    // and the number of shots whose A, D, m or r differ from it (expected 0).
    SkeletonCounts skel;
    int shots_skel_mismatch = 0;

    // 1WQC pre-compilation metrics (only set when run_pbc_1wqc is used)
    int precomp_num_layers = 0;         // d_1W (number of measurement layers)
    double precomp_avg_gm_weight = 0;   // average GM magic weight
    double precomp_avg_cm_weight = 0;   // average CM magic weight
    double precomp_avg_weight = 0;      // average magic weight over all measured Paulis
    ProcessingOrder precomp_order = ProcessingOrder::O1;
};

// Analytical per-shot union bound for at most n_ladders capped RUS ladders with rus_cap attempts each.
inline double rus_per_shot_failure_bound(int n_ladders, int rus_cap) {
    if (n_ladders <= 0) return 0.0;
    return std::min(1.0, static_cast<double>(n_ladders) * std::ldexp(1.0, -rus_cap));
}

// [cap, 2026-12-04] One shot of an already gadgetized circuit: run_pbc's shot loop for a single
// shot (outcome string = the c_stab measurements in processing order, and the LiveCount peak).
// Used by the Task-2 --cap driver (hybrid_cap.cpp), which compiles each sample circuit once and
// runs one shot per sample.
struct SingleShot { std::string outcome; int live_peak = 0; int rus_failures = 0; };
SingleShot run_single_shot(const MsiResult& msi, bool dummy, int greedy_order, unsigned seed,
                           SvMode sv_mode);
// [review 2026-12-05, P1.5] The same shot through the tableau (MBQC) pipeline, on a pattern
// built once per circuit with MbqcPattern::from_msi: same outcome string and live peak as
// run_single_shot for the same seed (run_pbc_mbqc's shot loop for a single shot).
SingleShot run_single_shot_mbqc(const MbqcPattern& pattern, bool dummy, int greedy_order,
                                unsigned seed, SvMode sv_mode);

// Run the full PBC compilation + simulation.
// When dummy=true, uses coin-flip; when dummy=false, uses statevector sim.
// Writes output text files to output_dir (created if needed).
PbcResult run_pbc(const std::string& file_loc,
                  const std::string& input_file_name,
                  const std::string& clifford_file_name,
                  const std::string& output_file_name,
                  const std::string& resources_file_name,
                  int shots = 1024,
                  int paths_to_file = 0,
                  bool dummy = true,
                  int greedy_order = -1,
                  unsigned seed = 0,
                  int num_threads = 1,
                  bool use_h_gadget = false,
                  int rus_cap = 20,    // [M5] RUS ladder cap for non-dyadic angles
                  SvMode sv_mode = SvMode::Auto);   // [#2] statevector representation
// [review 2026-12-05, P1.2] run_pbc with a circuit the caller has already gadgetized with the
// same arguments (main.cpp does, to print its summary lines): `prebuilt` is used as is instead
// of being compiled a second time; nullptr = compile here (what run_pbc does).  The same for
// the other drivers below.  (Separate functions, not an extra defaulted argument: code that
// stores run_pbc in a function pointer keeps compiling.)
PbcResult run_pbc_prebuilt(const std::string& file_loc, const std::string& input_file_name,
                           const std::string& clifford_file_name, const std::string& output_file_name,
                           const std::string& resources_file_name, int shots, int paths_to_file,
                           bool dummy, int greedy_order, unsigned seed, int num_threads,
                           bool use_h_gadget, int rus_cap, SvMode sv_mode, const MsiResult* prebuilt);

// Run the full PBC compilation with 1WQC pre-compilation (measurement reordering).
// Same interface as run_pbc, but with an additional ProcessingOrder parameter.
PbcResult run_pbc_1wqc(const std::string& file_loc,
                       const std::string& input_file_name,
                       const std::string& clifford_file_name,
                       const std::string& output_file_name,
                       const std::string& resources_file_name,
                       ProcessingOrder order,
                       int shots = 1024,
                       int paths_to_file = 0,
                       bool dummy = true,
                       int greedy_order = -1,
                       unsigned seed = 0,
                       int num_threads = 1,
                       bool use_h_gadget = false);
PbcResult run_pbc_1wqc_prebuilt(const std::string& file_loc, const std::string& input_file_name,   // [P1.2]
                                const std::string& clifford_file_name, const std::string& output_file_name,
                                const std::string& resources_file_name, ProcessingOrder order, int shots,
                                int paths_to_file, bool dummy, int greedy_order, unsigned seed,
                                int num_threads, bool use_h_gadget, const MsiResult* prebuilt);

// ---------- MBQC compilation state ----------
// Like PbcState, but uses an incremental CliffordTableau instead of
// circuit_list mutation. No circuit_list is stored: Pauli extraction
// is O(n) from the tableau row rather than O(n * depth) from string scans.

// Optional per-shot anti-commuting diagnostics (Idea 7 preliminary
// investigation).  Attach via PbcStateMbqc::ac_stats — nullptr = disabled.
struct AcStats {
    enum class Cls { AntiCommute, Dependent, Deterministic, Independent };

    int n_total         = 0;
    int n_ac            = 0;
    int n_dependent     = 0;
    int n_deterministic = 0;
    int n_independent   = 0;

    // Split by measurement type (gadget vs output).
    int n_ac_gm = 0, n_ac_cm = 0;
    int n_ind_gm = 0, n_ind_cm = 0;
    int n_dep_gm = 0, n_dep_cm = 0;
    int n_det_gm = 0, n_det_cm = 0;

    // Classification of the measurement that immediately FOLLOWS an AC event.
    int n_after_ac_total = 0;
    int n_after_ac_ac    = 0;
    int n_after_ac_dep   = 0;
    int n_after_ac_det   = 0;
    int n_after_ac_ind   = 0;

    // CRITICAL: AC-on-GM events whose next mmt is also a GM turning dep/det.
    // A nonzero value here means Idea 7 mechanism reduces r below t.
    int n_ac_gm_next_gm_dep = 0;
    int n_ac_gm_next_gm_det = 0;

    // Set by compiling_mbqc each call so the next call can check it.
    bool prev_was_ac    = false;
    bool prev_was_ac_gm = false;

    void record(Cls c, bool is_gadget) {
        ++n_total;
        bool prev_ac    = prev_was_ac;
        bool prev_ac_gm = prev_was_ac_gm;
        if (prev_ac) ++n_after_ac_total;
        switch (c) {
            case Cls::AntiCommute:
                ++n_ac;
                if (is_gadget) ++n_ac_gm; else ++n_ac_cm;
                if (prev_ac) ++n_after_ac_ac;
                prev_was_ac    = true;
                prev_was_ac_gm = is_gadget;
                return;
            case Cls::Dependent:
                ++n_dependent;
                if (is_gadget) ++n_dep_gm; else ++n_dep_cm;
                if (prev_ac) ++n_after_ac_dep;
                if (prev_ac_gm && is_gadget) ++n_ac_gm_next_gm_dep;
                break;
            case Cls::Deterministic:
                ++n_deterministic;
                if (is_gadget) ++n_det_gm; else ++n_det_cm;
                if (prev_ac) ++n_after_ac_det;
                if (prev_ac_gm && is_gadget) ++n_ac_gm_next_gm_det;
                break;
            case Cls::Independent:
                ++n_independent;
                if (is_gadget) ++n_ind_gm; else ++n_ind_cm;
                if (prev_ac) ++n_after_ac_ind;
                break;
        }
        prev_was_ac    = false;
        prev_was_ac_gm = false;
    }
};

struct PbcStateMbqc {
    CliffordTableau tab;  // backward tableau, updated gate-by-gate
    int q_count = 0;
    int t_count = 0;

    std::vector<PauliOperator> pipc_Paulis;
    std::vector<int> pipc_outcomes;
    std::vector<PauliOperator> reduced_pipc_cache;
    BitMatrix matrix;

    // [P3.1, 2026-12-05] Packed 64-bit magic-qubit cache for pipc_Paulis[q_count..]
    // (row k occupies [k*packed_wm .. (k+1)*packed_wm)), plus scratch buffers.
    int packed_wm = 0;
    int packed_full_w = 0;           // words per full n-qubit tableau row
    std::vector<uint64_t> packed_pipc_x;
    std::vector<uint64_t> packed_pipc_z;
    std::vector<uint64_t> packed_pipc_full_x;
    std::vector<uint64_t> packed_pipc_full_z;
    std::vector<uint8_t>  packed_pipc_sign;
    std::vector<uint64_t> scratch_mx;
    std::vector<uint64_t> scratch_mz;
    std::vector<int> kernel_scratch;
    std::vector<uint64_t> prod_x;
    std::vector<uint64_t> prod_z;
    bool record_all_paulis = true;   // false in run_one_shot_mbqc when paths_to_file == 0
    bool lazy_pipc = false;          // true: skip byte-vector PauliOperator construction in compiling_mbqc

    std::vector<PauliOperator> all_Paulis;
    std::vector<int> all_outcomes;

    bool first_qm = false;
    bool dummy = true;
    int greedy_order = -1;

    std::vector<Statevector::Complex> state_vector;
    std::vector<int> tdg_indices;
    // [magic fork] see PbcState::magic_blocks
    std::vector<MagicBlock> magic_blocks;
    // [Session 6] Bound immutable pattern pointer to avoid per-shot vector copies.
    const MbqcPattern* bound_pattern = nullptr;
    // [magic fork] classical-bit values by MbqcPattern bit id (-1 = not yet measured)
    std::vector<int8_t> cbits;
    // [Session 2] Structural causal feedback-depth tracking per qubit and classical bit.
    std::vector<int> q_fb_depth;
    std::vector<int> cbit_fb_depth;
    std::vector<int> pipc_fb_depth;

    // [M5] see PbcState
    bool rus_mode = false;
    int n_gadget_meas = 0;
    int rus_failures = 0;
    int n_ac_steps = 0, n_dd_steps = 0;   // [P5] see PbcState
    std::vector<int> output_idx;   // [item 1] see PbcState
    // [item 1] Task 2 (hybrid) only: the inherited count rule (the first
    // q_count + t_count processed outcomes are gadgets) instead of the register
    // label.  In Task 2 a virtual gadget's qubit is in q_stab and writes c_stab,
    // so the label would class it as an output measurement.
    bool count_rule = false;
    LazyMagicState lazy;
    // [#2] see PbcState
    SvMode sv_mode = SvMode::Auto;
    CompressedMagicState comp;
    LiveCount live;                   // [C5]

    std::mt19937 rng;

    // Optional diagnostic counters — nullptr means disabled (zero overhead).
    AcStats* ac_stats = nullptr;

    // Must be initialized with the qubit count n = q_count + t_count.
    explicit PbcStateMbqc(int n) : tab(n) {}
};

// MBQC compilation step: extracts the current Pauli from the tableau,
// runs the same commuting/independence/greedy logic as compiling(),
// then applies V-gate and conditional S corrections to the tableau.
// No circuit_list is touched.
void compiling_mbqc(PbcStateMbqc& state, const MbqcMeasurement& meas);

// Run the full PBC compilation using the MBQC tableau pipeline.
// Builds an MbqcPattern from the MSI circuit, then runs shot loops
// using compiling_mbqc with an incremental CliffordTableau per shot.
// Interface identical to run_pbc.
PbcResult run_pbc_mbqc(const std::string& file_loc,
                       const std::string& input_file_name,
                       const std::string& clifford_file_name,
                       const std::string& output_file_name,
                       const std::string& resources_file_name,
                       int shots = 1024,
                       int paths_to_file = 0,
                       bool dummy = true,
                       int greedy_order = -1,
                       unsigned seed = 0,
                       int num_threads = 1,
                       bool use_h_gadget = false,
                       int rus_cap = 20,    // [M5] RUS ladder cap for non-dyadic angles
                       SvMode sv_mode = SvMode::Auto);   // [#2] statevector representation
PbcResult run_pbc_mbqc_prebuilt(const std::string& file_loc, const std::string& input_file_name,   // [P1.2]
                                const std::string& clifford_file_name, const std::string& output_file_name,
                                const std::string& resources_file_name, int shots, int paths_to_file,
                                bool dummy, int greedy_order, unsigned seed, int num_threads,
                                bool use_h_gadget, int rus_cap, SvMode sv_mode, const MsiResult* prebuilt,
                                LiveBackend* backend = nullptr,
                                const ExecConfig* exec_cfg = nullptr);

// ---------- shared driver helpers [review 2026-12-05] ----------

// [bug 6] Largest sample count the Task-2 drivers accept: their per-sample arrays are indexed
// by int (and 2^31 samples do not fit in memory anyway).
constexpr int64_t HYBRID_MAX_SAMPLES = 2147483647;

// [bug 6] Hoeffding sample count N = ceil( ln(2 / (1 - confidence)) * l1^2 / (2 precision^2) )
// of hybrid_pbc, hybrid_pbc_mbqc and cap::hybrid_cap.  Throws std::invalid_argument unless
// precision > 0 and 0 < confidence < 1 (these used to give inf / NaN cast to int), and
// std::overflow_error if N > HYBRID_MAX_SAMPLES (the count used to be cast to a 32-bit int:
// undefined behaviour, in practice a saturated or wrapped count and a huge allocation).
int64_t hoeffding_samples(double l1_squared, double precision, double confidence_level);

// [bug 7] Calls item(i) for every i in [0, total): inline if num_threads <= 1 (or total <= 1),
// else on min(num_threads, total) std::threads over contiguous blocks (thread k gets
// total / n items, the first total % n threads one more: the partition every driver used).
// An exception thrown by item in a worker thread no longer ends the process in
// std::terminate: the first one is kept, the other workers stop before their next item, and
// it is rethrown in the calling thread after all threads have been joined.
// Pre-applied static Clifford prefix before the first measurement of an MbqcPattern.
struct MbqcPrefix {
    CliffordTableau tab{0};
    int gate_end = 0;
    bool valid = false;
};
MbqcPrefix build_mbqc_prefix(const MbqcPattern& pattern);

// Fast single-shot MBQC entry point reusing a caller-owned workspace and optional prefix.
SingleShot run_single_shot_mbqc_fast(const MbqcPattern& pattern, const MbqcPrefix* prefix,
                                     PbcStateMbqc& ws, bool dummy, int greedy_order,
                                     unsigned seed, SvMode sv_mode);

void run_in_blocks(int total, int num_threads, const std::function<void(int)>& item);
void run_in_blocks_indexed(int total, int num_threads, const std::function<void(int, int)>& item);

// ---------- hybrid_pbc result ----------

struct HybridPbcResult {
    std::vector<double> results;    // ξ values for each sample
    double probability;             // estimated probability p
    int64_t nr_samples;             // total number of samples  [review 2026-12-05: was int]
    double l1_norm;                 // L1 norm = √2^k
    double total_time_s;
};

// Run the hybrid PBC computation (Task 2).
// Estimates P(output bit = 1) within ±precision at the given confidence level,
// using virtual_qubits virtual qubits.
// [magic fork, M3] virtual_qubits = number of virtual GADGETS (first ones in
// circuit order; = virtual qubits for Clifford+T input).  max_magic >= 0 instead
// virtualizes the gadget set that leaves <= max_magic physical magic qubits with
// the smallest sample overhead prod l1^2 (exact since M4).
// CS/CS†/CCZ are virtualized with their exact minimal-l1 stabilizer decompositions
// (hybrid_decomp.h); a virtual T† now uses |A†> (PBC_cpp_opt used |A>: bug).
HybridPbcResult hybrid_pbc(const std::string& file_loc,
                           const std::string& input_file_name,
                           const std::string& clifford_file_name,
                           const std::string& resources_file_name,
                           int greedy_order = -1,
                           int virtual_qubits = 1,
                           double precision = 0.1,
                           double confidence_level = 0.99,
                           unsigned seed = 0,
                           int num_threads = 1,
                           bool use_h_gadget = false,
                           int max_magic = -1);
HybridPbcResult hybrid_pbc_prebuilt(const std::string& file_loc, const std::string& input_file_name,   // [P1.2]
                                    const std::string& clifford_file_name,
                                    const std::string& resources_file_name, int greedy_order,
                                    int virtual_qubits, double precision, double confidence_level,
                                    unsigned seed, int num_threads, bool use_h_gadget, int max_magic,
                                    const MsiResult* prebuilt);

// Run hybrid PBC using the MBQC tableau pipeline (Task 2).
// Same interface as hybrid_pbc, but each sample builds an MbqcPattern and
// uses the incremental CliffordTableau instead of find_new_Pauli string scans.
// Gives the same probability estimate as hybrid_pbc for the same seed;
// expected speedup: 4–8× on T-heavy circuits.
HybridPbcResult hybrid_pbc_mbqc(const std::string& file_loc,
                                const std::string& input_file_name,
                                const std::string& clifford_file_name,
                                const std::string& resources_file_name,
                                int greedy_order = -1,
                                int virtual_qubits = 1,
                                double precision = 0.1,
                                double confidence_level = 0.99,
                                unsigned seed = 0,
                                int num_threads = 1,
                                bool use_h_gadget = false,
                                int max_magic = -1);
HybridPbcResult hybrid_pbc_mbqc_prebuilt(const std::string& file_loc, const std::string& input_file_name,   // [P1.2]
                                         const std::string& clifford_file_name,
                                         const std::string& resources_file_name, int greedy_order,
                                         int virtual_qubits, double precision, double confidence_level,
                                         unsigned seed, int num_threads, bool use_h_gadget, int max_magic,
                                         const MsiResult* prebuilt);
