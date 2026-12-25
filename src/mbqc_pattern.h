// mbqc_pattern.h — MBQC pattern representation for PBC pre-compilation.
// [OPT FORK] Part of PBC_cpp_opt.
//
// MbqcPattern wraps the MSI (magic-state injection) circuit produced by
// QuCirc::msi_circuit() and pre-parses it into a sequence of measurements
// plus metadata needed by the MBQC compilation loop.
//
// The backward Clifford tableau is built INCREMENTALLY during compilation
// (not here), because the MSI circuit interleaves Clifford gates with
// gadget measurements, so no single pre-built tableau serves all steps.
//
// Usage:
//   auto msi     = qc.msi_circuit("", "");
//   auto pattern = MbqcPattern::from_msi(msi);
//
//   // During compilation (Session 3):
//   CliffordTableau tab(pattern.n());
//   for (const auto& meas : pattern.measurements) {
//       // 1. Apply all gates up to this measurement via tab.backward_apply_gate
//       // 2. Extract: PauliOperator P = tab.extract_z_pauli(meas.qubit_idx)
//       // 3. Run compilation step
//       // 4. Apply V correction: tab.backward_v(...)
//       // 5. Apply conditional S: if outcome==1, tab.backward_s(meas.if_qubit_idx)
//   }

#pragma once

#include "qasm_parser.h"

#include <string>
#include <vector>

// [magic fork] One primitive Clifford correction gate, applied after a measurement
// when ALL classical bits in `cond` (MbqcPattern bit ids) are 1.
// Qubit indices are in the total (q_count + t_count) system.
struct MbqcCorrection {
    std::vector<int> cond;
    char op;      // 'h', 's', 'c' (cx) or 'f' ([M5] rusfail: count a capped-ladder failure)
    int a;        // qubit (control for cx)
    int b;        // cx target, else -1
};

// ── MbqcMeasurement ──────────────────────────────────────────────────────────

// Metadata for one measurement in the MSI circuit (in circuit order).
struct MbqcMeasurement {
    // Index of the measured qubit in the total (q_count + t_count) system.
    // q_stab[i] → qubit i;  q_magic[j] → qubit q_count + j.
    int qubit_idx;

    // Index in circuit_list where the "measure" line appears.
    int circuit_pos;

    // Which q_stab qubit receives the conditional S correction (−1 if none).
    // For T-gadget: the q_stab qubit that the CX was applied to.
    // For T†-gadget: same qubit (receives three conditional S gates).
    // For plain output measurements: −1.
    int if_qubit_idx;

    // Number of if-lines immediately following the measure line:
    //   0 → plain output measurement
    //   1 → T-gadget (one conditional S)
    //   3 → T†-gadget (three conditional S, equivalent to S†)
    int num_if_lines;

    // [magic fork] Id of the classical bit this measurement writes (-1 if the
    // measure line has no "-> creg[k]" target) and the parsed if-lines that
    // follow it, in order.  compiling_mbqc applies these generically.
    int cbit = -1;
    std::vector<MbqcCorrection> corrections;
    // [M5] Conditional measurement ("if(c==1) measure ..."): performed only if all
    // bits in `cond` are 1; otherwise skipped and its bit set to 0.
    std::vector<int> cond;
    // [item 1] The classical target is in c_stab (an output bit of the circuit).
    // Last members default-initialized: from_msi uses positional initialization.
    bool output = false;
    // True when this measurement gates an explicit conditional Clifford correction
    // or a later conditional measurement (Pauli-frame sign updates alone are not flagged).
    bool gates_feedback = false;
    // [E1] True when this measurement is immediately followed by an in-place reset on qubit_idx.
    bool retire_on_measure = false;
};

// [P2.1, 2026-12-05] One pre-parsed unconditional Clifford / direct-sim op in circuit_list
// (avoids per-shot string parsing in run_one_shot_mbqc / hybrid_pbc_mbqc).
struct MbqcGate {
    char op;          // 'h', 's', 'd' (sdg), 'c' (cx), 'r' (direct rz), '0' (reset), 'n' (pauli_noise)
    int a;            // qubit (control for cx)
    int b;            // cx target, else -1
    int circuit_pos;  // line index in circuit_list
    double angle = 0.0;  // [E2] angle in radians for op == 'r'
    double px = 0.0;     // [E5] X error prob for op == 'n'
    double py = 0.0;     // [E5] Y error prob for op == 'n'
    double pz = 0.0;     // [E5] Z error prob for op == 'n'
};

// ── MbqcPattern ──────────────────────────────────────────────────────────────

struct MbqcPattern {
    int q_count;   // stabilizer qubit count
    int t_count;   // T/T† count (magic qubit count)
    int nr_mmts;   // total measurements (= msi.nr_mmts)
    int cx_count;  // CX count from MSI
    int hs_count;  // H/S count from MSI

    // The gadgetized circuit lines — kept for compatibility and diagnostics.
    std::vector<std::string> circuit_list;

    // One entry per measurement line in circuit_list (in circuit order).
    std::vector<MbqcMeasurement> measurements;

    // [P2.1] Pre-parsed unconditional Clifford gates in circuit order.
    std::vector<MbqcGate> gates;
    // [P2.1] Last circuit_pos referencing each qubit 0..n()-1 (for retiring
    // measured rows in CliffordTableau::backward_v).
    std::vector<int> last_use;
    // [P2.1] Count of unconditional magic measurements (rung-0 + non-RUS magic).
    int uncond_magic_meas = 0;

    // Which magic qubit indices (0-based) correspond to T† gates.
    std::vector<int> tdg_indices;

    // [magic fork] Resource state of each q_magic block (copied from MsiResult).
    std::vector<MagicBlock> magic_blocks;

    // [magic fork] Number of distinct classical bits (ids 0..num_cbits-1).
    int num_cbits = 0;
    // [M5] True if the circuit has repeat-until-success ladders (MsiResult.n_rus_qubits > 0).
    bool rus_mode = false;
    // [E2/E1/E5] True if the pattern uses direct-rz, in-place reset, or stochastic Pauli noise.
    bool direct_sim_ops = false;

    // Total qubit count.
    int n() const { return q_count + t_count; }

    // Build an MbqcPattern from a completed MsiResult.
    // Walks circuit_list exactly once: O(|circuit_list|).
    static MbqcPattern from_msi(const MsiResult& msi);
};
