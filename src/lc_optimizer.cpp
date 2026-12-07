// lc_optimizer.cpp — LC weight reduction for PBC.
// [OPT FORK] Part of PBC_cpp_opt.
//
// Session LC-2: build_tableau_from_graph, run_lc_o1.

#include "lc_optimizer.h"
#include "mbqc_pattern.h"

#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

// ── build_tableau_from_graph ─────────────────────────────────────────────────

void build_tableau_from_graph(CliffordTableau& tab, const GraphState& gs) {
    int n = gs.n;
    assert(tab.n == n);

    // Step 1: H on every qubit (|0>^n -> |+>^n).
    for (int q = 0; q < n; ++q)
        tab.backward_h(q);

    // Step 2: CZ for each edge.
    // CZ(i,j) = H_j . CX(i,j) . H_j  (symmetric, order doesn't matter).
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (gs.adjacency[i][j]) {
                tab.backward_h(j);
                tab.backward_cx(i, j);
                tab.backward_h(j);
            }
        }
    }

    // Step 3: Local Clifford corrections.
    // |psi> = (otimes L_q) |G>, so the forward circuit applies L_q after CZ.
    for (int q = 0; q < n; ++q) {
        auto gates = gs.local_cliffords[q].decompose();
        for (uint8_t g : gates) {
            if (g == 0)      tab.backward_h(q);
            else if (g == 1) tab.backward_s(q);
            else             tab.backward_sdg(q);
        }
    }
}

// ── Per-shot LC pipeline ─────────────────────────────────────────────────────
//
// IMPORTANT: this pipeline is valid in DUMMY MODE ONLY.
//
// The pre-built tableau (all Clifford gates applied before any measurement)
// produces different Paulis than the standard incremental pipeline (gates
// interleaved with measurement corrections).  Empirically, the pre-built
// approach fails chi-squared validation against exact simulation (8/13 test
// circuits fail).  See pbc_ideas.tex Section 3.6 for discussion.
//
// For weight analysis (dummy mode), the pre-built Paulis correctly reflect
// the magic weight of the LC-optimised Clifford decomposition, which
// determines the CX cost of the Hadamard test on hardware.

struct LcShotResult {
    std::string outcome_str;
    std::vector<int> magic_weights;  // weight at each magic step (0-indexed)
    bool bounds_satisfied;           // Theorem 1: weight[k] <= k+1 for all k
};

static LcShotResult run_one_shot_lc(
        const GraphState& gs,
        const MbqcPattern& pattern,
        bool dummy, int greedy_order, unsigned shot_seed) {

    int q_count = pattern.q_count;
    int t_count = pattern.t_count;
    int n       = q_count + t_count;

    PbcStateMbqc state(n);
    state.q_count      = q_count;
    state.t_count      = t_count;
    state.dummy        = dummy;
    state.greedy_order = greedy_order;
    state.tdg_indices  = pattern.tdg_indices;
    state.rng.seed(shot_seed);

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_count);
    state.pipc_Paulis            = init_Paulis;
    state.pipc_outcomes          = init_outcomes;
    state.reduced_pipc_cache.clear();
    state.all_Paulis             = init_Paulis;
    state.all_outcomes           = init_outcomes;

    // Build backward tableau from graph state (replaces incremental gate walk).
    build_tableau_from_graph(state.tab, gs);

    // Walk measurements from the original pattern.
    // No circuit gates remain to apply — the full Clifford unitary is in
    // the tableau.  Only V-gate and conditional S corrections (inside
    // compiling_mbqc) modify the tableau from here on.
    std::vector<int> magic_weights(t_count, 0);
    int magic_step = 0;

    for (const auto& meas : pattern.measurements) {
        // Record magic weight before compilation.
        if (meas.qubit_idx >= q_count && magic_step < t_count) {
            PauliOperator P = state.tab.extract_z_pauli(meas.qubit_idx);
            magic_weights[magic_step++] = P.magic_weight(q_count);
        }
        compiling_mbqc(state, meas);
    }

    // Build outcome string from the output measurements ([item 1] by label).
    std::string outcome_str;
    for (int j : state.output_idx)
        outcome_str += std::to_string(state.all_outcomes[j]);

    // Check Theorem 1 bound: weight[k] <= k+1.
    bool ok = true;
    for (int k = 0; k < t_count; ++k)
        if (magic_weights[k] > k + 1) { ok = false; break; }

    return {outcome_str, magic_weights, ok};
}

// ── run_lc_o1 ────────────────────────────────────────────────────────────────

LcResult run_lc_o1(const MsiResult& msi,
                   int shots, bool dummy,
                   int greedy_order, unsigned seed,
                   int max_lc_iter) {
    require_t_only(msi, "LC optimisation (--lc)");
    int q_count = msi.q_count;
    int t_count = msi.t_count;

    // 1. Extract graph state from original MSI.
    GraphState gs = extract_graph_state(msi.circuit_list, q_count, t_count);
    double deg_before = gs.avg_magic_degree(q_count);

    // 2. Apply greedy LC optimisation.
    auto lc_seq = gs.lc_greedy_search(q_count, max_lc_iter);
    double deg_after = gs.avg_magic_degree(q_count);

    // 3. Parse measurement metadata from original MSI.
    MbqcPattern pattern = MbqcPattern::from_msi(msi);

    // 4. Pre-compute per-shot seeds for reproducibility.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i) shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = seed + static_cast<unsigned>(i);
    }

    auto wall_start = std::chrono::steady_clock::now();

    std::map<std::string, int> histogram;
    std::vector<double> weight_sum(t_count, 0.0);
    double total_weight = 0.0;
    int    bounds_ok    = 0;

    for (int shot = 0; shot < shots; ++shot) {
        auto sr = run_one_shot_lc(gs, pattern, dummy, greedy_order,
                                  shot_seeds[shot]);
        histogram[sr.outcome_str]++;
        for (int k = 0; k < t_count; ++k) {
            weight_sum[k] += sr.magic_weights[k];
            total_weight  += sr.magic_weights[k];
        }
        if (sr.bounds_satisfied) ++bounds_ok;
    }

    auto wall_end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(wall_end - wall_start).count();

    // Build PbcResult.
    PbcResult pbc_res;
    pbc_res.histogram        = histogram;
    pbc_res.q_count          = q_count;
    pbc_res.t_count          = t_count;
    pbc_res.cx_count         = msi.cx_count;
    pbc_res.hs_count         = msi.hs_count;
    pbc_res.nr_mmts          = msi.nr_mmts;
    pbc_res.total_time_s     = elapsed;
    pbc_res.compiled_depth   = 0;
    pbc_res.compiled_hs      = 0;
    pbc_res.compiled_cx      = 0;
    pbc_res.compiled_qubits  = t_count + 1;
    pbc_res.num_measured     = 0;
    pbc_res.avg_magic_weight = (shots > 0 && t_count > 0)
                               ? total_weight / (shots * t_count) : 0.0;

    std::vector<double> avg_wt(t_count, 0.0);
    if (shots > 0)
        for (int k = 0; k < t_count; ++k)
            avg_wt[k] = weight_sum[k] / shots;

    O1Result o1;
    o1.pbc                       = std::move(pbc_res);
    o1.avg_weight_by_step        = std::move(avg_wt);
    o1.avg_magic_weight          = (shots > 0 && t_count > 0)
                                   ? total_weight / (shots * t_count) : 0.0;
    o1.fraction_bounds_satisfied = (shots > 0) ? (double)bounds_ok / shots : 0.0;
    o1.is_single_layer           = build_computation_graph(msi).is_single_layer;

    LcResult result;
    result.o1           = std::move(o1);
    result.deg_before   = deg_before;
    result.deg_after    = deg_after;
    result.lc_steps     = static_cast<int>(lc_seq.size());
    result.lc_sequence  = std::move(lc_seq);
    return result;
}

// ── run_pbc_o1_lc (Session LC-4) ────────────────────────────────────────────

PbcResult run_pbc_o1_lc_prebuilt(const std::string& file_loc,
                        const std::string& input_file_name,
                        const std::string& msi_file_name,
                        const std::string& output_file_name,
                        const std::string& resources_file_name,
                        int shots, int paths_to_file,
                        bool dummy, int greedy_order,
                        unsigned seed, int /*num_threads*/,
                        bool use_h_gadget,
                        int max_lc_iter,
                        LcResult* out_lc,
                        const MsiResult* prebuilt) {
    namespace fs = std::filesystem;

    // Parse QASM and generate MSI circuit.
    // [review 2026-12-05, P1.2] gadgetized by the caller already, or here
    MsiResult msi_here;
    if (!prebuilt) {
        QuCirc qc(file_loc, input_file_name);
        msi_here = qc.msi_circuit(file_loc, msi_file_name, use_h_gadget);
    }
    const MsiResult& msi = prebuilt ? *prebuilt : msi_here;

    int q_count  = msi.q_count;
    int t_count  = msi.t_count;
    int cx_count = msi.cx_count;
    int hs_count = msi.hs_count;
    int nr_mmts  = msi.nr_mmts;

    // Create output directory.
    std::string output_dir = file_loc + "output";
    fs::create_directories(output_dir);

    // Run LC pipeline.
    LcResult lcr = run_lc_o1(msi, shots, dummy, greedy_order, seed, max_lc_iter);

    const auto& results = lcr.o1.pbc.histogram;
    double total_time   = lcr.o1.pbc.total_time_s;

    // Write compilation-data output file.
    {
        std::ofstream comp_file(output_dir + "/" + output_file_name + ".txt");
        comp_file << "PBC O1-order + LC pre-optimisation ("
                  << (dummy ? "dummy" : "statevector")
                  << " simulator, 1 thread)\n";
        comp_file << "Total number of shots: " << shots << "\n";
        comp_file << "Number of shots recorded in this file: "
                  << std::min(paths_to_file, 0) << "\n\n";
    }

    // Write resources file.
    {
        std::ofstream res(output_dir + "/" + resources_file_name + ".txt");
        res << "Resources of the original quantum circuit:\n\n";
        res << "Total number of qubits: "       << q_count  << "\n";
        res << "Total number of T gates: "      << t_count  << "\n";
        res << "Total number of CNOT gates: "   << cx_count << "\n";
        res << "Total number of H+S gates: "    << hs_count << "\n";
        res << "Total number of Clifford gates: " << cx_count + hs_count << "\n\n";
        res << "----- Resources of the compiled computation (Scheme 1, O1+LC): -----\n";
        res << "Total number of qubits: " << t_count + 1 << "\n\n";
        res << "LC pre-optimisation:\n";
        res << "  LC steps applied: " << lcr.lc_steps << "\n";
        res << "  Avg magic degree before LC: " << lcr.deg_before << "\n";
        res << "  Avg magic degree after LC:  " << lcr.deg_after << "\n";
        double d_red = (lcr.deg_before > 1e-9)
            ? 100.0 * (lcr.deg_before - lcr.deg_after) / lcr.deg_before : 0.0;
        res << "  Degree reduction: " << d_red << "%\n\n";
        res << "O1+LC weight statistics:\n";
        res << "  Average magic weight: " << lcr.o1.avg_magic_weight << "\n";
        res << "  Fraction of shots satisfying weight[k] <= k+1 for all k: "
            << lcr.o1.fraction_bounds_satisfied << "\n";
        res << "  Single-layer circuit: "
            << (lcr.o1.is_single_layer ? "yes" : "no") << "\n\n";
        res << "Total runtime: " << total_time << "s (" << shots << " shots, 1 thread)\n";
        res << "Classical runtime per shot: " << total_time / shots << "s\n";
    }

    // Write histogram JSON.
    {
        std::string name = input_file_name;
        if (name.size() >= 5 && name.substr(name.size() - 5) == ".qasm")
            name = name.substr(0, name.size() - 5);
        std::ofstream histo(output_dir + "/Histogram_results-" + name + ".txt");
        histo << "{";
        bool first = true;
        for (const auto& [key, val] : results) {
            if (!first) histo << ", ";
            histo << "\"" << key << "\": " << val;
            first = false;
        }
        histo << "}";
    }

    // Return LcResult to caller if requested.
    if (out_lc) *out_lc = lcr;

    PbcResult result;
    result.histogram        = results;
    result.q_count          = q_count;
    result.t_count          = t_count;
    result.cx_count         = cx_count;
    result.hs_count         = hs_count;
    result.nr_mmts          = nr_mmts;
    result.total_time_s     = total_time;
    result.compiled_depth   = 0;
    result.compiled_hs      = 0;
    result.compiled_cx      = 0;
    result.compiled_qubits  = t_count + 1;
    result.num_measured     = 0;
    result.avg_magic_weight = lcr.o1.avg_magic_weight;
    return result;
}

// [review 2026-12-05, P1.2] original signature: compiles the circuit itself
PbcResult run_pbc_o1_lc(const std::string& file_loc, const std::string& input_file_name,
                        const std::string& msi_file_name, const std::string& output_file_name,
                        const std::string& resources_file_name, int shots, int paths_to_file,
                        bool dummy, int greedy_order, unsigned seed, int num_threads,
                        bool use_h_gadget, int max_lc_iter, LcResult* out_lc) {
    return run_pbc_o1_lc_prebuilt(file_loc, input_file_name, msi_file_name, output_file_name,
                                  resources_file_name, shots, paths_to_file, dummy, greedy_order, seed,
                                  num_threads, use_h_gadget, max_lc_iter, out_lc, nullptr);
}
