// graph_pbc.cpp — Computation-specific graph-state PBC (Theorem 1 fork).
// [OPT FORK] Part of PBC_cpp_opt.
//
// Session T1-B: build_computation_graph, graph_stabilizer, pauli_from_graph.
// Session T1-C: run_single_layer (Appendix C Pauli formula + chi-squared validation).
// Session T1-D: run_o1_order (CliffordTableau pipeline + per-step weight recording).
// Session T1-E: run_pbc_o1 (CLI wrapper, file I/O matching run_pbc_mbqc).

#include "graph_pbc.h"
#include "mbqc_pattern.h"
#include "qasm_parser.h"

#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

// ── helpers ───────────────────────────────────────────────────────────────────

static bool sw(const std::string& s, const std::string& pre) {
    return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

// Parse integer inside the first "[...]" found in s.
static int parse_bracket(const std::string& s) {
    auto lb = s.find('[');
    auto rb = s.find(']', lb);
    return std::stoi(s.substr(lb + 1, rb - lb - 1));
}

// Parse integer inside the second "[...]" in s.
static int parse_second_bracket(const std::string& s) {
    auto lb1 = s.find('[');
    auto rb1 = s.find(']', lb1);
    auto lb2 = s.find('[', rb1);
    auto rb2 = s.find(']', lb2);
    return std::stoi(s.substr(lb2 + 1, rb2 - lb2 - 1));
}

// ── build_computation_graph ───────────────────────────────────────────────────

CompGraph build_computation_graph(const MsiResult& msi) {
    require_t_only(msi, "graph-PBC / O1 (--o1)");
    int t = msi.t_count;

    // stab_for[k] = stabilizer qubit that T gadget k's CX acts on.
    // Parse from lines of the form: "cx q_stab[s],q_magic[k];"
    // (no space after comma, as produced by msi_circuit()).
    std::vector<int> stab_for(t, -1);

    for (const auto& line : msi.circuit_list) {
        // T-gadget CX lines have q_magic as target (distinguishes from
        // stab-stab CX gates which use "cx q_stab[...],q_stab[...]").
        if (sw(line, "cx q_stab[") && line.find("q_magic[") != std::string::npos) {
            int s = parse_bracket(line);       // stab qubit index
            int k = parse_second_bracket(line); // magic qubit index
            if (k >= 0 && k < t) stab_for[k] = s;
        }
    }

    // Schur complement: adj[k][l] = (# shared stab qubits for k and l) mod 2.
    // For simple single-layer circuits each pair shares at most one stab qubit,
    // so adj[k][l] = 1  iff  stab_for[k] == stab_for[l]  (and both ≥ 0).
    std::vector<std::vector<int>> adj(t, std::vector<int>(t, 0));
    for (int k = 0; k < t; ++k) {
        for (int l = k + 1; l < t; ++l) {
            if (stab_for[k] >= 0 && stab_for[k] == stab_for[l]) {
                adj[k][l] = 1;
                adj[l][k] = 1;
            }
        }
    }

    // is_single_layer: true when no stabilizer qubit is CX'd to more than one
    // magic qubit between two consecutive Clifford gates acting on that stab qubit.
    // As a conservative approximation: mark true iff each stab qubit appears in
    // at most one T-gadget CX (the strictest single-layer condition).
    // Circuits with shared stab qubits get is_single_layer=false.
    bool is_single = true;
    std::vector<int> stab_use_count(msi.q_count, 0);
    for (int k = 0; k < t; ++k) {
        if (stab_for[k] >= 0) {
            stab_use_count[stab_for[k]]++;
            if (stab_use_count[stab_for[k]] > 1)
                is_single = false;
        }
    }

    CompGraph g;
    g.t              = t;
    g.adj            = std::move(adj);
    g.stab_for       = std::move(stab_for);
    g.is_single_layer = is_single;
    return g;
}

// ── graph_stabilizer ──────────────────────────────────────────────────────────

PauliOperator graph_stabilizer(const CompGraph& g, int i) {
    // G_i = X_i · ∏_{j∈N(i)} Z_j on t magic qubits (standalone t-qubit system).
    int t = g.t;
    std::vector<uint8_t> bv(2 * t + 1, 0);
    bv[i] = 1;                       // X on qubit i
    for (int j = 0; j < t; ++j)
        if (g.adj[i][j])
            bv[t + j] = 1;           // Z on qubit j
    return PauliOperator(bv);
}

// ── pauli_from_graph ──────────────────────────────────────────────────────────

PauliOperator pauli_from_graph(const CompGraph& g, int i,
                               const std::vector<int>& m_outcomes,
                               int q_count) {
    // Build the Appendix C Pauli P_i on the full (q_count + t)-qubit system.
    //
    // Qubit layout (PBC convention):
    //   qubits 0..q_count-1       = stabilizer (comp) qubits
    //   qubits q_count..q_count+t-1 = magic (T-gadget ancilla) qubits
    //
    // Appendix C formula:
    //   G_k = X_{stab_for[k]} · ∏_{j∈N(k)} Z_{stab_for[j]}    (on stab qubits)
    //   R_i = (-1)^{∑_{a∈N(i)} m_a}
    //         · (∏_{b∈N(i)} G_b)
    //         · (∏_{c∈N(i)} Z_{magic[c]})
    //
    //   m_i=0: P_i = R_i · Y_{magic[i]}          magic wt = |N(i)| + 1
    //   m_i=1: P_i = R_i · G_i · X_{magic[i]}   magic wt = |N(i)| + 1
    //
    // "magic weight" = # non-identity on qubits q_count..q_count+t-1.

    int t  = g.t;
    int n  = q_count + t;  // total qubits

    // Build G_k as a Pauli on the full n-qubit system.
    // G_k: X on stab_for[k], Z on stab_for[j] for each j ∈ N(k).
    auto make_Gfull = [&](int k) -> PauliOperator {
        std::vector<uint8_t> bv(2 * n + 1, 0);
        int sk = g.stab_for[k];
        if (sk >= 0 && sk < q_count) {
            bv[sk] = 1;          // X on stab_for[k]
            for (int j = 0; j < t; ++j) {
                if (g.adj[k][j]) {
                    int sj = g.stab_for[j];
                    if (sj >= 0 && sj < q_count)
                        bv[n + sj] ^= 1;  // Z on stab_for[j] (XOR for repeated)
                }
            }
        }
        return PauliOperator(bv);
    };

    // Build Z on magic qubit c (magic index c → system qubit q_count+c).
    auto make_Zmagic = [&](int c) -> PauliOperator {
        std::vector<uint8_t> bv(2 * n + 1, 0);
        bv[n + q_count + c] = 1;  // Z at z-position of magic qubit c
        return PauliOperator(bv);
    };

    // Start accumulating R_i = I.
    PauliOperator result(std::vector<uint8_t>(2 * n + 1, 0));

    // Multiply ∏_{b∈N(i)} G_b.
    for (int b = 0; b < t; ++b) {
        if (g.adj[i][b]) {
            result.bin_vec = pauli_mult(0, result, make_Gfull(b));
        }
    }

    // Multiply ∏_{c∈N(i)} Z_{magic[c]}.
    for (int c = 0; c < t; ++c) {
        if (g.adj[i][c]) {
            result.bin_vec = pauli_mult(0, result, make_Zmagic(c));
        }
    }

    // Apply overall sign (-1)^{∑_{a∈N(i)} m_a}.
    int sign_exp = 0;
    for (int a = 0; a < t; ++a)
        if (g.adj[i][a] && a < static_cast<int>(m_outcomes.size()))
            sign_exp ^= m_outcomes[a];
    if (sign_exp)
        result.bin_vec.back() ^= 1;

    int m_i = (i < static_cast<int>(m_outcomes.size())) ? m_outcomes[i] : 0;

    if (m_i == 0) {
        // Multiply by Y_{magic[i]} = X_{magic[i]} · Z_{magic[i]}.
        std::vector<uint8_t> Ymagic(2 * n + 1, 0);
        Ymagic[q_count + i] = 1;      // X at x-position of magic[i]
        Ymagic[n + q_count + i] = 1;  // Z at z-position of magic[i]
        result.bin_vec = pauli_mult(0, result, PauliOperator(Ymagic));
    } else {
        // Multiply by G_i.
        result.bin_vec = pauli_mult(0, result, make_Gfull(i));
        // Multiply by X_{magic[i]}.
        std::vector<uint8_t> Xmagic(2 * n + 1, 0);
        Xmagic[q_count + i] = 1;  // X at x-position of magic[i]
        result.bin_vec = pauli_mult(0, result, PauliOperator(Xmagic));
    }

    return result;
}

// ── run_single_layer ──────────────────────────────────────────────────────────

// Internal per-shot result: outcome string + pre/post-greedy magic weights.
struct GraphShotResult {
    std::string outcome_str;
    std::vector<int> pre_greedy;   // magic weight of pauli_from_graph(i) before greedy
};

static bool gp_starts_with(const std::string& s, const std::string& pre) {
    return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

// run_one_shot_graph: one PBC shot for a single-layer circuit.
//
// The actual measurement loop uses find_new_Pauli (standard back-propagation),
// which is correct and ensures the chi-squared validation passes.
//
// In parallel, for each of the t magic measurements we compute the Appendix C
// Pauli P_i = pauli_from_graph(g, i, m_outcomes, q_count) and record its magic
// weight (= g.degree(i)+1 by construction, Theorem 1).  These predicted weights
// are returned in pre_greedy alongside the per-shot outcome string.
//
// Note on resource states: the Appendix C formula was derived for the t-qubit
// computation-specific graph state |G⟩, whereas run_pbc uses the product state
// |A⟩^t = ⊗_i T|+⟩.  Both protocols give the same output distribution (they
// implement the same circuit), but the intermediate Paulis differ.  Using
// pauli_from_graph with the product state would give incorrect output, so we use
// find_new_Pauli for computation and pauli_from_graph for weight analysis only.
static GraphShotResult run_one_shot_graph(
        const CompGraph& g,
        const MsiResult& msi,
        bool dummy, int greedy_order, unsigned shot_seed) {

    int q_count = msi.q_count;
    int t_count = msi.t_count;

    // First gate index (same logic as run_pbc).
    int first_gate_index = 0;
    for (int i = 0; i < static_cast<int>(msi.circuit_list.size()); ++i) {
        if (gp_starts_with(msi.circuit_list[i], "h ") ||
            gp_starts_with(msi.circuit_list[i], "s ") ||
            gp_starts_with(msi.circuit_list[i], "cx ")) {
            first_gate_index = i;
            break;
        }
    }

    PbcState state;
    state.circuit_list     = msi.circuit_list;
    state.q_count          = q_count;
    state.t_count          = t_count;
    state.first_gate_index = first_gate_index;
    state.dummy            = dummy;
    state.greedy_order     = greedy_order;
    state.tdg_indices      = msi.tdg_indices;
    state.rng.seed(shot_seed);

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_count);
    state.pipc_Paulis   = init_Paulis;
    state.pipc_outcomes = init_outcomes;
    state.reduced_pipc_cache.clear();
    state.all_Paulis    = init_Paulis;
    state.all_outcomes  = init_outcomes;

    // Phase 1: t magic measurements.
    //   - PBC computation uses find_new_Pauli (standard back-propagation).
    //   - Appendix C weight is recorded from pauli_from_graph for Theorem 1 validation.
    std::vector<int> pre_weights(t_count, 0);
    std::vector<int> m_outcomes(t_count, 0);

    for (int i = 0; i < t_count; ++i) {
        // Appendix C weight prediction (Theorem 1): weight = g.degree(i)+1.
        for (int k = 0; k < i; ++k)
            m_outcomes[k] = state.all_outcomes[q_count + k];
        PauliOperator Pi_ac = pauli_from_graph(g, i, m_outcomes, q_count);
        pre_weights[i] = Pi_ac.magic_weight(q_count);

        // Standard PBC measurement: back-propagated Pauli via find_new_Pauli.
        MeasureInfo mi;                                      // [item 1] labelled
        PauliOperator Pi_pbc = find_new_Pauli(state.circuit_list, q_count, t_count, &mi);
        compiling(state, Pi_pbc, mi);
    }

    // Phase 2: q_count computational measurements (back-propagated Z measurements).
    int nr_comp = msi.nr_mmts - t_count;
    for (int j = 0; j < nr_comp; ++j) {
        MeasureInfo mi;
        PauliOperator current = find_new_Pauli(state.circuit_list, q_count, t_count, &mi);
        compiling(state, current, mi);
    }

    // Build output bitstring from the output measurements ([item 1] by label).
    std::string outcome_str;
    for (int j : state.output_idx)
        outcome_str += std::to_string(state.all_outcomes[j]);

    return {outcome_str, pre_weights};
}

GraphPbcResult run_single_layer(const MsiResult& msi,
                                int shots,
                                bool dummy,
                                int greedy_order,
                                unsigned seed) {
    CompGraph g = build_computation_graph(msi);
    int q_count = msi.q_count;
    int t_count = msi.t_count;

    // Pre-compute per-shot seeds for reproducibility.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i) shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i) shot_seeds[i] = mix_shot_seed(seed, i);
    }

    auto wall_start = std::chrono::steady_clock::now();

    std::map<std::string, int> histogram;
    std::vector<double> weight_sum(t_count, 0.0);
    double total_pre_weight = 0.0;

    for (int shot = 0; shot < shots; ++shot) {
        auto sr = run_one_shot_graph(g, msi, dummy, greedy_order, shot_seeds[shot]);
        histogram[sr.outcome_str]++;
        for (int i = 0; i < t_count; ++i) {
            weight_sum[i] += sr.pre_greedy[i];
            total_pre_weight += sr.pre_greedy[i];
        }
    }

    auto wall_end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(wall_end - wall_start).count();

    // Build PbcResult.
    PbcResult pbc_res;
    pbc_res.histogram       = histogram;
    pbc_res.q_count         = q_count;
    pbc_res.t_count         = t_count;
    pbc_res.cx_count        = msi.cx_count;
    pbc_res.hs_count        = msi.hs_count;
    pbc_res.nr_mmts         = msi.nr_mmts;
    pbc_res.total_time_s    = elapsed;
    pbc_res.compiled_depth  = 0;
    pbc_res.compiled_hs     = 0;
    pbc_res.compiled_cx     = 0;
    pbc_res.compiled_qubits = t_count + 1;
    pbc_res.num_measured    = 0;
    pbc_res.avg_magic_weight = (shots > 0 && t_count > 0)
                               ? total_pre_weight / (shots * t_count) : 0.0;

    // Per-qubit average pre-greedy weights.
    std::vector<double> avg_wt(t_count, 0.0);
    if (shots > 0) {
        for (int i = 0; i < t_count; ++i)
            avg_wt[i] = weight_sum[i] / shots;
    }

    GraphPbcResult result;
    result.pbc                   = std::move(pbc_res);
    result.avg_weight_by_qubit   = std::move(avg_wt);
    result.avg_pre_greedy_weight = (shots > 0 && t_count > 0)
                                   ? total_pre_weight / (shots * t_count) : 0.0;
    result.is_single_layer       = g.is_single_layer;
    return result;
}

// ── run_o1_order (Session T1-D) ───────────────────────────────────────────────

// Per-shot internal result for run_o1_order.
struct O1ShotResult {
    std::string outcome_str;
    std::vector<int> magic_weights;  // weight[k] = magic weight at step k (0-indexed)
    bool bounds_satisfied;           // weight[k] <= k+1 for all k (Theorem 1 bound)
};

// One shot of the O1-order pipeline.
//
// Uses the same CliffordTableau loop as run_one_shot_mbqc, but before calling
// compiling_mbqc for each magic measurement, extracts the Pauli from the
// tableau and records its magic weight.  The extraction is O(n) (one row
// read) and duplicates the extraction inside compiling_mbqc — the tableau
// state is unchanged between the two, so both return the same Pauli.
//
// Theorem 1 bound: weight at 0-indexed step k should satisfy weight <= k+1.
// This holds coincidentally for small circuits (T1-A diagnostic) because Z
// on a magic qubit propagates very little through CX-target back-propagation.
// For dense, multi-layer circuits the bound may be violated.
static O1ShotResult run_one_shot_o1(
        const MbqcPattern& pattern,
        bool dummy, int greedy_order, unsigned shot_seed) {

    int q_count = pattern.q_count;
    int t_count = pattern.t_count;
    int n       = pattern.n();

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

    std::vector<int> magic_weights(t_count, 0);
    int magic_step = 0;
    int meas_k     = 0;

    for (const auto& line : pattern.circuit_list) {
        if (sw(line, "measure ")) {
            const auto& meas = pattern.measurements[meas_k++];

            // Magic measurement (qubit_idx >= q_count): record tableau weight.
            if (meas.qubit_idx >= q_count && magic_step < t_count) {
                PauliOperator P = state.tab.extract_z_pauli(meas.qubit_idx);
                magic_weights[magic_step++] = P.magic_weight(q_count);
                // Note: compiling_mbqc will re-extract the same Pauli below;
                // the tableau is unmodified between here and that call.
            }

            compiling_mbqc(state, meas);

        } else if (!sw(line, "if") && !line.empty()) {
            state.tab.backward_apply_gate(line, q_count);
        }
    }

    // Build output bitstring from the output measurements ([item 1] by label).
    std::string outcome_str;
    for (int j : state.output_idx)
        outcome_str += std::to_string(state.all_outcomes[j]);

    // Check Theorem 1 bound: weight[k] <= k+1 for all k.
    bool ok = true;
    for (int k = 0; k < t_count; ++k)
        if (magic_weights[k] > k + 1) { ok = false; break; }

    return {outcome_str, magic_weights, ok};
}

O1Result run_o1_order(const MsiResult& msi,
                      int shots, bool dummy,
                      int greedy_order, unsigned seed) {
    require_t_only(msi, "graph-PBC / O1 (--o1)");
    MbqcPattern pattern = MbqcPattern::from_msi(msi);
    CompGraph   g       = build_computation_graph(msi);
    int         t_count = msi.t_count;
    int         q_count = msi.q_count;

    // Pre-compute per-shot seeds for reproducibility.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i) shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = mix_shot_seed(seed, i);
    }

    auto wall_start = std::chrono::steady_clock::now();

    std::map<std::string, int> histogram;
    std::vector<double> weight_sum(t_count, 0.0);
    double total_weight   = 0.0;
    int    bounds_ok      = 0;

    for (int shot = 0; shot < shots; ++shot) {
        auto sr = run_one_shot_o1(pattern, dummy, greedy_order, shot_seeds[shot]);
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

    O1Result result;
    result.pbc                      = std::move(pbc_res);
    result.avg_weight_by_step       = std::move(avg_wt);
    result.avg_magic_weight         = (shots > 0 && t_count > 0)
                                      ? total_weight / (shots * t_count) : 0.0;
    result.fraction_bounds_satisfied = (shots > 0)
                                      ? (double)bounds_ok / shots : 0.0;
    result.is_single_layer          = g.is_single_layer;
    return result;
}

// ── run_pbc_o1 (Session T1-E) ─────────────────────────────────────────────────

PbcResult run_pbc_o1_prebuilt(const std::string& file_loc,
                     const std::string& input_file_name,
                     const std::string& msi_file_name,
                     const std::string& output_file_name,
                     const std::string& resources_file_name,
                     int shots, int paths_to_file,
                     bool dummy, int greedy_order,
                     unsigned seed, int /*num_threads*/,
                     bool use_h_gadget,
                     const MsiResult* prebuilt) {
    namespace fs = std::filesystem;

    // Parse QASM and generate MSI circuit (T-opt + phase-poly optimizer are
    // always applied inside msi_circuit()).
    // [review 2026-12-05, P1.2] gadgetized by the caller already, or here
    MsiResult msi_here;
    if (!prebuilt) {
        QuCirc qc(file_loc, input_file_name);
        msi_here = qc.msi_circuit(file_loc, msi_file_name, use_h_gadget);
    }
    const MsiResult& msi = prebuilt ? *prebuilt : msi_here;
    if (msi_has_direct_sim_ops(msi)) {
        throw std::invalid_argument(
            "direct rotations (--sim-direct-rz), mid-circuit reset, and stochastic Pauli noise "
            "are incompatible with --o1 (use default Task 1 --mbqc)");
    }

    int q_count  = msi.q_count;
    int t_count  = msi.t_count;
    int cx_count = msi.cx_count;
    int hs_count = msi.hs_count;
    int nr_mmts  = msi.nr_mmts;

    // Create output directory.
    std::string output_dir = file_loc + "output";
    fs::create_directories(output_dir);

    // Run O1 pipeline (single-threaded; weight recording included).
    O1Result o1r = run_o1_order(msi, shots, dummy, greedy_order, seed);

    const auto& results = o1r.pbc.histogram;
    double total_time   = o1r.pbc.total_time_s;

    // Write compilation-data output file.
    // (O1 pipeline has no per-shot path data; paths_to_file is accepted but
    //  the file records 0 paths — same convention as run_pbc_mbqc when
    //  paths_to_file=0.)
    {
        std::ofstream comp_file(output_dir + "/" + output_file_name + ".txt");
        comp_file << "PBC O1-order compilation ("
                  << (dummy ? "dummy" : "statevector")
                  << " simulator, 1 thread)\n";
        comp_file << "Total number of shots: " << shots << "\n";
        comp_file << "Number of shots recorded in this file: "
                  << std::min(paths_to_file, 0) << "\n\n";
        // No per-shot path info available from run_o1_order.
    }

    // Write resources file.
    {
        std::ofstream res(output_dir + "/" + resources_file_name + ".txt");
        res << "Resources of the original quantum circuit:\n\n";
        res << "Total number of qubits: "      << q_count  << "\n";
        res << "Total number of T gates: "     << t_count  << "\n";
        res << "Total number of CNOT gates: "  << cx_count << "\n";
        res << "Total number of H+S gates: "   << hs_count << "\n";
        res << "Total number of Clifford gates: " << cx_count + hs_count << "\n\n";
        res << "----- Resources of the compiled computation (Scheme 1, O1): -----\n";
        res << "Total number of qubits: " << t_count + 1 << "\n\n";
        res << "O1 weight statistics (Theorem 1, Peres & Galvao 2025):\n";
        res << "  Average magic weight: " << o1r.avg_magic_weight << "\n";
        res << "  Fraction of shots satisfying weight[k] <= k+1 for all k: "
            << o1r.fraction_bounds_satisfied << "\n";
        res << "  Single-layer circuit: " << (o1r.is_single_layer ? "yes" : "no") << "\n\n";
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
    result.num_measured      = 0;
    result.avg_magic_weight  = o1r.avg_magic_weight;
    return result;
}

// ── compute_rho ───────────────────────────────────────────────────────────────

// GF(2) row reduction (in-place).  Returns the rank.
// Each row has `ncols` entries; only the first `ncols` columns are inspected
// (the sign bit at position 2n in a PauliOperator bin_vec is excluded).
static int gf2_row_reduce(std::vector<std::vector<uint8_t>>& mat, int ncols) {
    int rank = 0;
    int nrows = static_cast<int>(mat.size());
    for (int col = 0; col < ncols && rank < nrows; ++col) {
        // Find a pivot row at or below the current rank row.
        int piv = -1;
        for (int row = rank; row < nrows; ++row) {
            if (mat[row][col]) { piv = row; break; }
        }
        if (piv == -1) continue;
        std::swap(mat[rank], mat[piv]);
        // Eliminate this column from all other rows.
        for (int row = 0; row < nrows; ++row) {
            if (row != rank && mat[row][col]) {
                for (int c = 0; c < ncols; ++c)
                    mat[row][c] ^= mat[rank][c];
            }
        }
        ++rank;
    }
    return rank;
}

int compute_rho(const MsiResult& msi) {
    int n     = msi.q_count + msi.t_count;
    int ncols = 2 * n;  // bin_vec has 2n+1 entries; ignore sign bit at index 2n

    // Pre-parse measurement qubit indices (reuses the existing mbqc_pattern logic).
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    // Walk the circuit with a fresh backward tableau, collecting raw Paulis for
    // every magic-qubit measurement.  No V-gates, no conditional S/S†.
    CliffordTableau tab(n);
    std::vector<std::vector<uint8_t>> rows;
    rows.reserve(msi.t_count);

    int meas_k = 0;
    for (const auto& line : pat.circuit_list) {
        if (sw(line, "measure ")) {
            const auto& meas = pat.measurements[meas_k++];
            if (meas.qubit_idx >= msi.q_count) {
                // Magic qubit: collect raw back-propagated Pauli (drop sign bit).
                PauliOperator P = tab.extract_z_pauli(meas.qubit_idx);
                rows.push_back(std::vector<uint8_t>(
                    P.bin_vec.begin(), P.bin_vec.begin() + ncols));
            }
            // Output measurements (qubit_idx < q_count) need no magic states:
            // their Paulis are in the initial PIPC span (Z on stab qubits).
        } else if (!sw(line, "if") && !line.empty()) {
            tab.backward_apply_gate(line, msi.q_count);
        }
        // if-lines skipped: no conditional corrections (outcome assumed 0).
    }

    return gf2_row_reduce(rows, ncols);
}

// [review 2026-12-05, P1.2] original signature: compiles the circuit itself
PbcResult run_pbc_o1(const std::string& file_loc, const std::string& input_file_name,
                     const std::string& msi_file_name, const std::string& output_file_name,
                     const std::string& resources_file_name, int shots, int paths_to_file, bool dummy,
                     int greedy_order, unsigned seed, int num_threads, bool use_h_gadget) {
    return run_pbc_o1_prebuilt(file_loc, input_file_name, msi_file_name, output_file_name,
                               resources_file_name, shots, paths_to_file, dummy, greedy_order, seed,
                               num_threads, use_h_gadget, nullptr);
}
