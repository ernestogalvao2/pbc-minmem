// rot_reduce.h — [2b P2, 2026-12-03] free-group pass in the rotation frame
// (--merge-commuting, --free-groups, --two-sided).  Theory and Python reference:
// ../T5_retest_2026-12-03/RESULTS.md (Lemma A, Thms 2 and 4), emit.py.
//
// Runs on the circuit lines after the T-count optimizer and before gadgetization.
// Rotation frame: every Clifford pushed to the end, so a T/T† on wire w is a pi/8 rotation
// about R = C^dag Z_w C (C = Clifford part before it), a CS/CCZ is a function of the axes of
// its wires, and a readout of qubit q measures O_q = C^dag Z_q C.
//
//   1. T/T† gates are grouped: each moves back past every group it commutes with and joins
//      the earliest T-group it reaches (span of the axes <= group_rank_cap(), default 63).  A
//      group is one diagonal gate.
//      CS/CS†/CCZ blocks stay as their own gates.
//   2. --free-groups only: closure.  An element R of a gate's axis group is free iff
//      R = Z^a h, Z^a commuting with the effective axes of all gates up to it (its own axes
//      included) and h with those of all later gates and every O_q.  Free elements form a
//      subgroup F.  F = all: the gate is deleted.  Otherwise F is measured and the gate is
//      restricted to the outcome.  Effective axes: all axes (kept, or restricted to a
//      non-Pauli Clifford), F only (CCZ with rank F = 2: Pauli correction), none (deleted).
//      Iterated to the fixed point (monotone, order-independent).
//   3. Emission.  T-group: the members of a class modulo F act on one axis; the first one
//      (in time) gets the summed coefficient, the others go; for each, its product with the
//      first is measured (auxiliary q_stab qubit, outcome in c_aux) unless it is +-identity
//      (same axis: plain merge, --merge-commuting), and an S power on the first one's wire is
//      conditioned on the outcome.  Members whose axis lies in F go.  Reduced CS/CCZ block:
//      Z-parities generating F measured, then S powers and CZs on the other wires,
//      conditioned on ANDs of the outcomes.  q_stab grows by the auxiliary qubits, a creg
//      c_aux is added after creg c_stab.
//   4. --two-sided only (mode 3) [2026-12-03]: early readouts.  Before each magic gate that is
//      left, every product of readout operators O_q that commutes with the axes of all magic
//      gates still to come, and was not measured before, is measured (auxiliary q_stab qubit,
//      outcome in c_aux, not used again).  It commutes with every later line, so the output
//      law is unchanged; the readouts are still measured at the end.  In the PBC each such
//      measurement that is a quantum one drops a live magic qubit, so the live register is
//      bounded both by the gates done and by the gates to come (at most floor(g/2) + 1 for g
//      T gates).  At most one early measurement per readout.
//   5. --reorder only (mode 4) [2026-12-04]: before step 4, the magic gates that stay are put
//      in a new order: only gates whose Paulis all commute are exchanged (same output law), and
//      the order minimises the largest register after the early readouts, which depends only
//      on the set of gates done (n - rank <S ∩ C^perp, C>: S = input Z-stabilizers commuting
//      with the gates done, C = readout products commuting with the gates to come; beam
//      search).  Kept only if that maximum drops.  The gates are then written at the front in
//      the rotation frame (Clifford segments between their lines, forward or undone), followed
//      by the Clifford part of the circuit and the readouts.  Python model and checks:
//      ../brainstorm_2026-12-04/ (cutlib.py, reorder.py, RESULTS.md Sections 1-2).
// --merge-commuting = steps 1 and 3 with F trivial (unitary rewrite, no auxiliary qubit).
// [rotations, 2026-12-04] An arbitrary-angle rotation `rz(theta) q;` (what the parser and the
// T-count optimizer leave of rz/p/u1) is a gate with one axis, like a T gate, but it is never
// put in a T-group and never merged: it is its own entry, like a CS/CCZ block.  Closure: if its
// axis is free it is deleted (report Prop. "deletion" (b) and the insertion lemma hold for any
// angle; MASQ's stabilizer-assisted elimination); otherwise it is kept and its effective axis is
// its own axis (a constraint for every other free test).  It cannot be partly reduced (one
// axis).  Modes 3-4: a kept rotation is an event with axes = prec = {its axis}; its line is
// written unchanged, in the frame of its own line, and becomes a RUS ladder after the pass.
// The pass is skipped (lines unchanged) for unknown gates.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct GroupPassStats {
    int ran = 0;                       // 1 if the pass ran
    std::string skip;                  // why it did not ("" if it ran or was not requested)
    int mode = 0;                      // 1 = --merge-commuting, 2 = --free-groups, 3 = --two-sided,
                                       // 4 = --reorder (3 + new order of the magic gates)
    int magic_in = 0, magic_out = 0;   // magic qubits (T 1, CS 2, CCZ 3) before / after
    int groups = 0, max_group = 0;     // T-groups and the largest one
    int max_rank = 0;                  // [review 2026-12-05, P1.1] largest rank of a T-group
                                       //   (<= group_rank_cap(); = the cap: the cap may bind)
    int merged = 0;                    // T gates folded into another one of their class
    int deleted_t = 0;                 // T gates removed: axis free (class inside F)
    int identity_classes = 0;          // [review 2026-12-05, bug 10] merged classes whose members
                                       //   cancel exactly (same axis, phases adding to 0 mod 8):
                                       //   nothing is emitted and no event is recorded
    int blocks_deleted = 0;            // CS/CCZ blocks with every axis free
    int blocks_reduced = 0;            // CS/CCZ blocks restricted to a measured F
    int blocks_pauli = 0;              //   ... of which with a Pauli correction (CCZ, rank 2)
    int n_aux = 0;                     // auxiliary qubits = c_aux bits added
    int n_early = 0;                   //   ... of which early readout measurements (mode 3)
    int n_completed = 0;               //   ... unread qubits completed by stabilizer completion (Avenue 2)
    int sweeps = 0;                    // closure sweeps
    int cut_before = 0, cut_after = 0; // mode 4: largest register predicted, circuit / new order
    long area_before = 0, area_after = 0; // mode 4: sum_k L_k (total qubit-step area) before / after
    int fb_rounds_before = 0, fb_rounds_after = 0; // mode 4: sequential disjoint-support commuting layers
    int moved = 0;                     //   ... magic gates not at their old position
    int frame_lines = 0;               //   ... Clifford lines added by the frame changes
    int rot_in = 0, rot_out = 0;       // [rotations] rz lines before / after (not in magic_in/out:
    int rot_deleted = 0;               //   a rotation costs a random number of rungs); deleted (free)
    bool exact_dp_used = false;        // mode 4: true when exact DP solver ran (K <= reorder_exact_k)
};

// [Session 2] Slack-aware / budget-constrained reorder objective.
enum class ReorderOpt { Width, Area, MaxAge, Cx, FeedbackDepth };
const char* reorder_opt_name(ReorderOpt o);
ReorderOpt parse_reorder_opt(const std::string& s);

// Thread-safe per-call configuration for free_group_pass (eliminates global default mutation).
struct RotReduceConfig {
    int complete_readouts = 0;            // 0=off, 1=z, 2=xyz, 3=joint
    bool min_area = false;                // mode 4: break peak ties by area
    int target_width = -1;                // -1 = unconstrained
    ReorderOpt reorder_opt = ReorderOpt::Width;
    int group_rank_cap = 63;              // 1..63
    int reorder_exact_k = 0;              // 0=off; >0=run exact DP in mode 4 when K <= reorder_exact_k (max 20)
    bool no_t_merge = false;              // keep each T/Tdg gate as its own 1-gate group
    int iter_free_merge = 1;              // 0=legacy, 1=guarded cascade (default), 2=raw cascade

    static RotReduceConfig from_globals();
};

// Machine-readable adaptive PBC schedule IR (--export-schedule, schema v1).
struct ScheduleEventInfo {
    int id = 0;                // post-reduction event index before reordering (0..K-1)
    int scheduled_pos = 0;     // emitted schedule position (0..K-1)
    std::string kind;          // "t_class", "rz", "cs", "ccz", "block"
    int block_size = 0;        // magic qubits activated by this event
    int l_before = 0;          // L(D) immediately before this event
    int l_after = 0;           // L(D U {e}) immediately after this event
    int peak_step = 0;         // predicted live register at this step (l_before + block_size)
    int early_readouts = 0;    // early readout measurements emitted right before this event
    std::vector<int> preds;    // original event IDs that must precede this event
};

struct CompiledSchedule {
    int schema = 1;
    int q_in = 0;
    int q_out = 0;
    int mode = 0;
    int k_events = 0;
    int magic_in = 0;
    int magic_out = 0;
    int rot_in = 0;
    int rot_out = 0;
    int n_aux = 0;
    int n_early = 0;
    int n_completed = 0;
    int cut_before = 0;
    int cut_after = 0;
    int peak_before = 0;
    int peak_after = 0;
    long area_before = 0;
    long area_after = 0;
    int fb_rounds_before = 0;
    int fb_rounds_after = 0;
    int moved = 0;
    bool exact_dp_used = false;
    std::string prepass_winner;
    std::vector<ScheduleEventInfo> events;
};

std::string compiled_schedule_to_json(const CompiledSchedule& sched);

// Thread-safe per-call overload (preferred for library / concurrent callers).
GroupPassStats free_group_pass(std::vector<std::string>& lines, int q_count, int mode,
                               const RotReduceConfig& cfg,
                               CompiledSchedule* schedule_out = nullptr);

// Legacy overload: snapshots process-wide globals and applies complete_mode/no_t_merge overrides.
// lines: gadget-free circuit (registers q_stab / c_stab, gates h s cx t tdg cs csdg ccz and
// rz(theta), final measurements), q_count data qubits.  mode 1, 2, 3 or 4 (see above).
// complete_mode: -1 = use global complete_readouts_mode(), 0/1/2/3 = thread-safe per-call override.
// no_t_merge: when true, keep each T/Tdg gate as its own 1-gate group (no cross-block T merging).
// Rewritten in place.
GroupPassStats free_group_pass(std::vector<std::string>& lines, int q_count, int mode,
                               int complete_mode = -1, bool no_t_merge = false);

// [review 2026-12-05, P1.1] Largest rank of a group of commuting T gates (step 1 above), 1..63.
// Default 63 (the full 64-bit mask width): free subgroup and classes are computed polynomially
// (kernel_masks and coset_min), eliminating the legacy hard-wired 2^12 cap.  Override with
// --group-rank-cap K (1..63).
int& group_rank_cap();

// The two GF(2) routines of that change, exported for the tests (subsets of at most 64
// generators as bit masks):
// kernel_masks: the canonical basis of {s in F_2^width : parity(s & r) = 0 for every row r}:
//   rows reduced to their reduced echelon form (pivot = highest set bit), then one vector per
//   non-pivot column f, in increasing f: bit f and the pivots whose row has bit f.
// coset_min: the smallest element of x + span(gens) as an integer.
std::vector<uint64_t> kernel_masks(const std::vector<uint64_t>& rows, int width);
uint64_t coset_min(uint64_t x, const std::vector<uint64_t>& gens);

// Test hook (control of test_nf_tree Group 10): with shift s > 0 the early readouts of mode 3
// are computed as if the next s magic gates were already done, i.e. measured too early.  The
// output law then changes in general.  0 everywhere else.
int& two_sided_test_shift();

// Test hook (control of test_nf_tree Group 11): when nonzero, mode 4 moves the first gate that
// must follow another one (anticommuting Paulis) to just before it, an invalid order.
int& reorder_test_violate();

// Test hook (controls of test_nf_tree Group 12, rotations): 1 = after the closure, the first
// rotation that is kept is deleted as if it were free; 2 = kept rotations have no effective
// axes (they are no constraint for the other free tests, nor for the early readouts).  Both
// change the output law in general.  0 everywhere else.
int& rot_test_mutation();

// Test hook (control of test_nf_tree Group 13, [review 2026-12-05, bug 10]): when nonzero, a
// merged class that emits nothing still records its event, as before the fix (its axes then
// hold back early readouts and add precedences for --reorder).  The output law is unchanged;
// only the schedule gets worse.  0 everywhere else.
int& identity_event_test_keep();

// [Avenue 2] Partial-readout stabilizer completion for modes 3-4 when m < n:
// 0 = off (default, preserves golden outputs), 1 = z (computational Z completion on unread
// qubits), 2 = xyz (local Pauli coordinate descent over {Z, X, Y} per unread qubit),
// 3 = joint (Paper 1 Theorem 3.2 / Appendix B.1 polynomial-time joint commuting completion).
int& complete_readouts_mode();

// When true, --reorder also accepts a reordered schedule that ties the peak live
// register if it strictly lowers the total qubit-step area sum_k L_k.
bool& min_area_mode();

// Process-wide default reorder globals (legacy CLI / test compatibility; prefer RotReduceConfig).
int& target_width_budget();      // -1 = unconstrained (minimize peak width)
ReorderOpt& reorder_opt_mode();  // default Width
int& reorder_exact_k_default();  // default 0 (opt-in exact DP in --reorder for K <= N)

// Test hook (control of test_review_fixes Group 17): when nonzero, adds a non-commuting X on
// measured[0] during stabilizer completion (destroys the output law).  0 everywhere else.
int& complete_readouts_test_bad();

// Iterated aux-free pre-closure mode in free_group_pass:
//   0 = legacy single pass, 1 = guarded iterated cascade (default), 2 = raw iterated cascade.
int& iter_free_merge_mode();

// Fair post-reduction audit comparing exact DP, beam-only (B=30), greedy-only,
// qubit-reuse-only, and combined --reorder on the identical post-reduction event DAG.
struct ReorderAudit {
    int n_qubits = 0;
    int t_in = 0;
    int k_events = 0;
    int magic_out = 0;
    int input_peak = 0;
    bool dp_solved = false;
    long dp_prefixes = 0;
    double dp_ms = 0.0;
    int dp_peak = -1;
    int beam_width = 0;
    int beam_only_peak = -1;
    int greedy_only_peak = -1;
    int qreuse_only_peak = -1;
    int combined_peak = -1;
    int pass_cut_after = -1;
};

ReorderAudit audit_reorder_post_reduction(const std::vector<std::string>& lines,
                                          int q_count,
                                          int complete_mode = 0,
                                          long dp_prefix_limit = 250000);

// Install/clear a scoped audit target invoked inside free_group_pass(mode=4).
void set_active_reorder_audit(ReorderAudit* audit, long dp_prefix_limit = 250000);
