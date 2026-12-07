// lc_optimizer.h — LC weight reduction for PBC.
// [OPT FORK] Part of PBC_cpp_opt.
//
// Session LC-2: circuit reconstruction from LC-optimised graph state +
// PBC validation via CliffordTableau.
//
// The LC pre-optimisation pipeline:
//   1. Extract graph state from MSI circuit (Van den Nest decomposition).
//   2. Apply greedy LC search to reduce magic-qubit degree.
//   3. Build a backward CliffordTableau directly from the LC-optimised
//      graph state (H^n, CZ edges, local Clifford corrections).
//   4. Walk the original measurement sequence, using compiling_mbqc for
//      each measurement on the pre-built tableau.
//
// The physical state |psi> = (otimes L_q) |G'> is identical before and
// after LC (graph-state equivalence), but the rebuilt circuit is a DIFFERENT
// UNITARY from the input circuit (it only agrees on |0..0>), so the Paulis
// back-propagated through it are not those the magic states expect:
// [review 2026-12-05] the OUTPUT HISTOGRAM IS NOT A VALID SAMPLE (run_lc_o1
// fails chi-squared against exact simulation on 8/13 test circuits, see
// lc_optimizer.cpp and tests/test_lc.cpp).  Only the weights of the extracted
// Paulis are meaningful (hardware cost estimates): use --dummy.

#pragma once

#include "clifford_tableau.h"
#include "graph_pbc.h"
#include "graph_state.h"
#include "pbc_compiler.h"
#include "qasm_parser.h"

#include <vector>

// Build a backward CliffordTableau from a GraphState.
//
// The graph state |psi> = (otimes L_q) |G> corresponds to the unitary
//   U = (otimes L_q) . CZ^E . H^{otimes n}
// applied to |0>^n.  The tableau is constructed by applying H, CZ, and
// local Clifford gates in forward order using backward update rules.
void build_tableau_from_graph(CliffordTableau& tab, const GraphState& gs);

// Result from run_lc_o1.
struct LcResult {
    O1Result o1;                     // PBC results + weight statistics
    double deg_before;               // avg magic degree before LC
    double deg_after;                // avg magic degree after LC
    int lc_steps;                    // number of LC operations applied
    std::vector<int> lc_sequence;    // vertices complemented
};

// Run the PBC compilation with LC pre-optimisation.
//
// Correctness: weights only.  The output distribution does NOT match exact
// simulation in statevector mode (see the header comment); main.cpp warns when
// --lc is used without --dummy.
//
// Weight: avg_magic_weight may decrease when LC reduces magic-qubit
// degree in the full (q_count + t_count)-qubit graph.
LcResult run_lc_o1(const MsiResult& msi,
                   int shots = 1024,
                   bool dummy = true,
                   int greedy_order = -1,
                   unsigned seed = 0,
                   int max_lc_iter = 1000);

// CLI-compatible wrapper for run_lc_o1.  Matches the run_pbc_o1 interface:
// parses QASM -> MSI internally, writes the same output files
// (Compilation_data, Resources_data, Histogram_results), and returns a
// PbcResult suitable for the main.cpp output block.
//
// The LC weight statistics (degree before/after, LC steps, avg magic weight)
// are written to the resources file and returned in pbc_res.avg_magic_weight.
// Additional LC-specific stats are returned via the optional out_lc pointer.
PbcResult run_pbc_o1_lc(const std::string& file_loc,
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
                        bool use_h_gadget = false,
                        int max_lc_iter = 1000,
                        LcResult* out_lc = nullptr);
// [review 2026-12-05, P1.2] with a circuit already gadgetized by the caller (see run_pbc_prebuilt)
PbcResult run_pbc_o1_lc_prebuilt(const std::string& file_loc, const std::string& input_file_name,
                                 const std::string& msi_file_name, const std::string& output_file_name,
                                 const std::string& resources_file_name, int shots, int paths_to_file,
                                 bool dummy, int greedy_order, unsigned seed, int num_threads,
                                 bool use_h_gadget, int max_lc_iter, LcResult* out_lc,
                                 const MsiResult* prebuilt);
