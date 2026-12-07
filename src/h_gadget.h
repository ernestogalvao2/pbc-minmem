// h_gadget.h — H-gate gadgetization for enlarged phase polynomial regions.
// [OPT FORK] Replaces internal H gates with ancilla-based gadgets so that
// the phase polynomial optimizer sees fewer/larger {CNOT, T, S} regions.
// Based on Heyfron & Campbell (2018), arXiv:1712.01557.
//
// Pipeline position: after verify_input_circuit(), before optimize_t_count().
// After phase poly optimization, call insert_h_gadget_measurements() to add
// the deferred measurements and conditional Z-corrections.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

// ---------- DeferredH: one gadgetized H gate ----------

struct DeferredH {
    int consumed_qubit;   // original qubit index (will be measured)
    int ancilla_qubit;    // replacement qubit index (carries H|ψ⟩)
};

// ---------- HGadgetResult ----------

struct HGadgetResult {
    std::vector<std::string> circuit_list;  // expanded circuit (internal H gates removed)
    int num_ancillas;                       // number of H-gadget ancillas added
    int original_q_count;                   // qubit count before gadgetization
    int expanded_q_count;                   // original_q_count + num_ancillas

    std::vector<DeferredH> deferred;        // one per gadgetized H gate

    // Z-correction matrix over GF(2).  corr_matrix[q] is a dynamic bitmask:
    // bit j (word j/64, bit j%64) is set if deferred[j]'s measurement outcome
    // contributes a Z correction to physical qubit q.
    // Indexed by physical qubit (0..expanded_q_count-1).
    // Each inner vector has ceil(num_deferred / 64) words.
    std::vector<std::vector<uint64_t>> corr_matrix;
};

// ---------- Public API ----------

// Replace internal H gates with ancilla-based gadgets.
// Operates on the post-verify circuit (q_stab registers).
//
// Steps:
//   1. Clifford simplification pre-pass (H·H cancellation, H·Z·H → X, etc.)
//   2. Identify internal H gates (between first and last T/Tdg)
//   3. For each internal H: allocate ancilla, emit CX, remap subsequent refs
//   4. Propagate Z-corrections through {CX, T, S} gates (GF(2) tracking)
//   5. Update qreg declaration to expanded qubit count
//
// Returns a no-op result (num_ancillas == 0) if no internal H gates remain.
HGadgetResult gadgetize_internal_h(
    const std::vector<std::string>& circuit_list, int q_count);

// Insert deferred H-gadget measurements and conditional Z-corrections.
// Called after phase polynomial optimization, before T-gadgetization (MSI).
//
// For each deferred H-gadget:
//   - Inserts a creg for the H-gadget measurement (c_hgadget)
//   - Inserts "measure q_stab[consumed] -> c_hgadget[k];"
//   - For each qubit with a Z-correction from this gadget:
//     "if(c_hgadget[k]==1) s q_stab[q];"  (twice, since Z = S²)
//
// Measurements and corrections are appended before the first original
// measurement in the circuit (so they precede T-gadgetization).
void insert_h_gadget_measurements(
    std::vector<std::string>& circuit_list,
    const HGadgetResult& hg_result);
