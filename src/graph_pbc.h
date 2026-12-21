// graph_pbc.h — Computation-specific graph-state PBC (Theorem 1 fork).
// [OPT FORK] Part of PBC_cpp_opt.
//
// Implements the t-qubit computation-specific resource state required by
// Theorem 1 (Peres & Galvão, arXiv:2408.04007v2) and the explicit Pauli
// formulas from Appendix C for the single-layer case.
//
// Background:
//   In the single-layer case (all T gates at the same circuit depth),
//   Appendix C gives explicit Pauli operators P_i of magic weight = degree(i)+1.
//   The t-qubit graph G has adjacency:
//     adj[i][j] = 1  iff  T gates i and j act on the SAME stabilizer qubit
//   (i.e. they share a common stab-qubit in the CX pattern of the MSI circuit).
//
//   For the general (multi-layer) case, the adjacency depends on the full
//   Clifford backbone and requires LC-based graph-state reduction.  That is
//   left as future work; is_single_layer=false flags those circuits.
//
// Reference: Peres & Galvão (2023/2025), arXiv:2408.04007v2, Appendix C.

#pragma once

#include "pauli_operator.h"
#include "pbc_compiler.h"
#include "qasm_parser.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

// ── CompGraph ─────────────────────────────────────────────────────────────────

// t-qubit computation-specific graph for Theorem 1.
//
// Vertices 0..t-1 correspond to magic qubits (T gadgets).
// adj[i][j] = 1 iff vertices i and j are adjacent (symmetric, zero diagonal).
// Appendix C magic weight formula: weight(i) = degree(i) + 1.
struct CompGraph {
    int t;                               // number of T gadgets (magic qubits)
    std::vector<std::vector<int>> adj;  // t×t adjacency matrix

    // True when build_computation_graph could confirm the single-layer
    // structural condition (each stab qubit has at most one "run" of T gates
    // with no intervening Clifford gates on that qubit from a different T gate).
    // When false, the adjacency may be approximate.
    bool is_single_layer;

    // Which stabilizer qubit each T gadget k is directly CX-connected to.
    // stab_for[k] = s  means  "cx q_stab[s], q_magic[k]" appears in the MSI.
    std::vector<int> stab_for;

    int degree(int i) const {
        int d = 0;
        for (int j = 0; j < t; ++j) d += adj[i][j];
        return d;
    }
    int max_degree() const {
        int mx = 0;
        for (int i = 0; i < t; ++i) mx = std::max(mx, degree(i));
        return mx;
    }
    double avg_degree() const {
        if (t == 0) return 0.0;
        double s = 0;
        for (int i = 0; i < t; ++i) s += degree(i);
        return s / t;
    }
    int edge_count() const {
        int e = 0;
        for (int i = 0; i < t; ++i)
            for (int j = i+1; j < t; ++j)
                e += adj[i][j];
        return e;
    }
};

// ── Graph stabilizer operator ─────────────────────────────────────────────────

// Gi = Xi · ∏_{j∈N(i)} Zj  on the t magic qubits.
// Returns a PauliOperator on t qubits (no stabilizer qubits, q_count=0).
PauliOperator graph_stabilizer(const CompGraph& g, int i);

// ── Pauli formula (Appendix C) ────────────────────────────────────────────────

// Compute the PBC measurement Pauli P_i for the i-th T gadget (0-indexed)
// in the single-layer case, given the computation-specific graph and the
// measurement outcomes m[0..i-1] of the previous magic qubits.
//
// The formula (Appendix C, Eqs. C3–C4, using 0-indexed i and system:
//   qubits 0..t-1 = magic register,  qubits t..2t-1 = computational register):
//
//   G_i = X_i · ∏_{j∈N(i)} Z_j           (graph stabilizer, on magic register)
//   R_i = (-1)^{∑_{a∈N(i)} m_a}           (sign from prior outcomes)
//         · (∏_{b∈N(i)} G_b)              (product of neighbor stabilizers)
//         · (∏_{c∈N(i)} Z_{t+c})          (Z on corresponding comp qubits)
//
//   If m_i = 0:  P_i = R_i · Y_{t+i}          magic weight = |N(i)| + 1
//   If m_i = 1:  P_i = R_i · G_i · X_{t+i}   magic weight = |N(i)| + 1
//
// m_outcomes[k] is the measurement outcome (0 or 1) of magic qubit k.
// For predicting P_i before measuring, pass m_i = 0 (conservative choice).
//
// Returns a PauliOperator on 2t qubits (magic first, comp second), q_count=t.
PauliOperator pauli_from_graph(const CompGraph& g, int i,
                               const std::vector<int>& m_outcomes,
                               int q_count);

// ── Graph construction ────────────────────────────────────────────────────────

// Build the t-qubit computation-specific graph from an MsiResult.
//
// Algorithm (single-layer case):
//   1. Parse the MSI circuit to find "cx q_stab[s], q_magic[k]" lines.
//   2. adj[k][l] = (∑_s  B[s][k] * B[s][l]) mod 2  for k ≠ l,
//      where B[s][k] = 1 iff magic qubit k has a T-gadget CX on stab qubit s.
//   3. Local Cliffords are identity (single-layer assumption).
//
// For multi-layer circuits (is_single_layer = false), the returned adjacency
// reflects only direct CX-sharing and may miss cross-layer connections.
// A proper LC-based graph-state reduction would be needed for those cases.
CompGraph build_computation_graph(const MsiResult& msi);

// ── run_single_layer ──────────────────────────────────────────────────────────

// Per-shot weight data recorded by run_single_layer.
struct GraphShotWeights {
    std::vector<int> pre_greedy;   // magic weight of pauli_from_graph(i) before greedy
    std::vector<int> post_greedy;  // magic weight of the Pauli actually measured
};

// Result from run_single_layer (PbcResult + per-qubit weight statistics).
struct GraphPbcResult {
    PbcResult pbc;                        // histogram, counts, timing
    std::vector<double> avg_weight_by_qubit; // avg pre-greedy magic weight per T gadget
    double avg_pre_greedy_weight;         // mean over all magic qubits and shots
    bool is_single_layer;                 // from build_computation_graph
};

// ── run_o1_order ──────────────────────────────────────────────────────────────

// Result from run_o1_order (Session T1-D).
//
// run_o1_order uses the CliffordTableau pipeline (same as run_pbc_mbqc) and
// records the magic weight of the extracted Pauli at each magic measurement
// step k (0-indexed).  Theorem 1 (O1 ordering) predicts weight[k] ≤ k+1.
//
// Note on ordering: measurements follow circuit order (all t magic measurements
// before q_count output measurements), which approximates the O1 interleaved
// ordering (GM1 ≺ CM1 ≺ GM2 ≺ CM2 ≺ …) of the paper.  The weight bound is
// expected to hold for small circuits (T1-A finding) and may be violated for
// larger, denser circuits where cross-layer connections create heavier Paulis.
struct O1Result {
    PbcResult pbc;                            // histogram, counts, timing
    std::vector<double> avg_weight_by_step;   // avg magic weight at step k, over shots
    double avg_magic_weight;                  // overall mean magic weight
    double fraction_bounds_satisfied;         // fraction of shots where weight[k]≤k+1 ∀k
    bool is_single_layer;                     // from build_computation_graph
};

// Run the PBC compilation using the CliffordTableau (MBQC-style) and record
// the magic weight of the extracted Pauli at each of the t magic measurements.
//
// Theorem 1 bound: weight at step k (1-indexed) ≤ k, i.e. weight[k] ≤ k+1
// for 0-indexed k.  fraction_bounds_satisfied reports how often this holds.
//
// Correctness is guaranteed (same MBQC tableau pipeline as run_pbc_mbqc).
// dummy=true: coin-flip measurement.  dummy=false: statevector simulation.
O1Result run_o1_order(const MsiResult& msi,
                      int shots = 1024,
                      bool dummy = true,
                      int greedy_order = -1,
                      unsigned seed = 0);

// ── run_pbc_o1 (CLI wrapper) ──────────────────────────────────────────────────

// CLI-compatible wrapper for run_o1_order.  Interface matches run_pbc /
// run_pbc_mbqc: parses QASM → MSI internally, writes the same output files
// (Compilation_data, Resources_data, Histogram_results), and returns a
// PbcResult suitable for the main.cpp output block.
//
// The O1 weight statistics (avg_magic_weight from the O1Result) are written
// to the resources file and returned in pbc_res.avg_magic_weight.
//
// Note: run_o1_order is single-threaded; num_threads is accepted for interface
// compatibility but currently ignored (weight recording makes per-thread merging
// non-trivial; add threading if needed in a future session).
PbcResult run_pbc_o1(const std::string& file_loc,
                     const std::string& input_file_name,
                     const std::string& msi_file_name,
                     const std::string& output_file_name,
                     const std::string& resources_file_name,
                     int shots = 1024,
                     int paths_to_file = 0,
                     bool dummy = true,
                     int greedy_order = -1,
                     unsigned seed = 0,
                     int num_threads = 1,
                     bool use_h_gadget = false);
// [review 2026-12-05, P1.2] with a circuit already gadgetized by the caller (see run_pbc_prebuilt)
PbcResult run_pbc_o1_prebuilt(const std::string& file_loc, const std::string& input_file_name,
                              const std::string& msi_file_name, const std::string& output_file_name,
                              const std::string& resources_file_name, int shots, int paths_to_file,
                              bool dummy, int greedy_order, unsigned seed, int num_threads,
                              bool use_h_gadget, const MsiResult* prebuilt);

// Run the PBC loop using the Appendix C (pauli_from_graph) formula for the
// t magic-qubit measurements, then find_new_Pauli for the q_count computational
// measurements.
//
// For is_single_layer=true circuits the pre-greedy weight of magic qubit i
// should equal g.degree(i)+1 every shot.  For is_single_layer=false circuits
// the adjacency is approximate and correctness is not guaranteed.
//
// dummy=true: coin-flip measurement (no statevector).
// dummy=false: statevector simulation via qu_computing.
GraphPbcResult run_single_layer(const MsiResult& msi,
                                int shots = 1024,
                                bool dummy = true,
                                int greedy_order = -1,
                                unsigned seed = 0);

// ── compute_rho ───────────────────────────────────────────────────────────────

// Compute ρ = GF(2) rank of the matrix of raw back-propagated magic-qubit
// Paulis for the given MSI circuit.
//
// Each magic-qubit measurement (qubit_idx >= q_count) contributes one row: the
// Pauli obtained by walking the CliffordTableau through all preceding gates
// with NO adaptive modifications (no V-gate insertions, no conditional S/S†
// corrections — equivalently, all outcomes assumed to be 0).
//
// ρ is a reference point for the actual average number of independent
// measurements per shot (PbcResult::num_measured from run_pbc_mbqc).
// - ρ ≤ t  always (some Paulis are always linearly dependent)
// - The gap (r̄ − ρ) reflects both greedy compression and anti-commuting events
int compute_rho(const MsiResult& msi);
