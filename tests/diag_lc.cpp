// diag_lc.cpp — LC complementation diagnostic for PBC weight reduction.
// [OPT FORK] Session LC-1.
//
// Sections:
//   A. LC correctness checks (involution, known graphs)
//   B. Single-layer circuits: degree-weight correlation + LC degree reduction
//   C. Multi-layer circuits: degree-weight correlation + LC degree reduction
//   D. Summary statistics
//
// Usage:  make diag_lc && ./build/diag_lc

#include "../src/graph_pbc.h"
#include "../src/graph_state.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static const std::string DIAG_DIR = "/tmp/pbc_lc_diag/";
static const int SHOTS = 1024;

// ── circuit generators ────────────────────────────────────────────────────────

// Single-layer: Clifford prefix, then T on each qubit, then Clifford suffix.
static void generate_single_layer(const std::string& dir,
                                  const std::string& name,
                                  int n_qubits, int n_prefix, int n_suffix,
                                  std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(0, n_qubits - 1);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

    auto emit_clifford = [&](int count) {
        for (int g = 0; g < count; ++g) {
            if (n_qubits >= 2 && unit(rng) < 0.4) {
                int c = qdist(rng), t = qdist(rng);
                while (t == c) t = qdist(rng);
                qasm << "cx q[" << c << "],q[" << t << "];\n";
            } else {
                int q = qdist(rng);
                if (unit(rng) < 0.5) qasm << "h q[" << q << "];\n";
                else                 qasm << "s q[" << q << "];\n";
            }
        }
    };

    emit_clifford(n_prefix);
    for (int q = 0; q < n_qubits; ++q)
        qasm << "t q[" << q << "];\n";
    emit_clifford(n_suffix);

    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream(dir + name + ".qasm") << qasm.str();
}

// Multi-layer: random Clifford+T interleaved.
static int generate_multi_layer(const std::string& dir,
                                const std::string& name,
                                int n_qubits, int n_gates,
                                double t_prob, double cx_prob,
                                std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int> qdist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

    int t_count = 0;
    for (int g = 0; g < n_gates; ++g) {
        if (n_qubits >= 2 && unit(rng) < cx_prob) {
            int c = qdist(rng), t = qdist(rng);
            while (t == c) t = qdist(rng);
            qasm << "cx q[" << c << "],q[" << t << "];\n";
        } else {
            int q = qdist(rng);
            double r = unit(rng);
            if (r < t_prob) {
                if (unit(rng) < 0.5) qasm << "t q[" << q << "];\n";
                else                 qasm << "tdg q[" << q << "];\n";
                ++t_count;
            } else if (r < t_prob + (1.0 - t_prob) / 2.0) {
                qasm << "h q[" << q << "];\n";
            } else {
                qasm << "s q[" << q << "];\n";
            }
        }
    }
    if (t_count == 0) {
        qasm << "t q[0];\n";
        t_count = 1;
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream(dir + name + ".qasm") << qasm.str();
    return t_count;
}

// ── helpers ───────────────────────────────────────────────────────────────────

static double pearson(const std::vector<double>& x,
                      const std::vector<double>& y) {
    int n = static_cast<int>(x.size());
    if (n < 2) return 0.0;
    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    for (int i = 0; i < n; ++i) {
        sx += x[i]; sy += y[i];
        sxx += x[i]*x[i]; syy += y[i]*y[i];
        sxy += x[i]*y[i];
    }
    double denom = std::sqrt((n*sxx - sx*sx) * (n*syy - sy*sy));
    if (denom < 1e-12) return 0.0;
    return (n*sxy - sx*sy) / denom;
}

struct DiagRow {
    std::string label;
    int n;
    int t;
    bool single_layer;
    double avg_deg_before;  // avg magic-qubit degree before LC
    double avg_deg_after;   // avg magic-qubit degree after LC
    double deg_reduction;   // percent
    double avg_magic_weight;  // from run_o1_order (greedy=1)
    double corr;  // Pearson correlation between degree and per-step weight
    int lc_steps;  // number of LC operations in greedy search
};

static DiagRow run_one(const std::string& dir,
                       const std::string& name,
                       const std::string& label,
                       int n_hint) {
    QuCirc qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");

    DiagRow row;
    row.label = label;
    row.n = n_hint;
    row.t = msi.t_count;
    row.single_layer = false;
    row.avg_deg_before = 0;
    row.avg_deg_after = 0;
    row.deg_reduction = 0;
    row.avg_magic_weight = 0;
    row.corr = 0;
    row.lc_steps = 0;

    if (msi.t_count == 0) return row;

    int q = msi.q_count;
    int t = msi.t_count;

    // Extract graph state.
    GraphState gs = extract_graph_state(msi.circuit_list, q, t);
    row.avg_deg_before = gs.avg_magic_degree(q);

    // Build CompGraph for single-layer detection.
    CompGraph cg = build_computation_graph(msi);
    row.single_layer = cg.is_single_layer;

    // Run O1 pipeline for actual per-step magic weights.
    O1Result o1 = run_o1_order(msi, SHOTS, /*dummy=*/true, /*greedy_order=*/1, /*seed=*/42);
    row.avg_magic_weight = o1.avg_magic_weight;

    // Compute correlation between degree and per-step weight.
    // Use full graph degree for each magic qubit.
    std::vector<double> degs, wts;
    for (int k = 0; k < t; ++k) {
        degs.push_back(static_cast<double>(gs.degree(q + k)));
        if (k < static_cast<int>(o1.avg_weight_by_step.size()))
            wts.push_back(o1.avg_weight_by_step[k]);
    }
    if (degs.size() == wts.size() && !degs.empty())
        row.corr = pearson(degs, wts);

    // Apply greedy LC search.
    GraphState gs_opt = gs;  // copy
    auto seq = gs_opt.lc_greedy_search(q);
    row.avg_deg_after = gs_opt.avg_magic_degree(q);
    row.lc_steps = static_cast<int>(seq.size());
    row.deg_reduction = (row.avg_deg_before > 0)
        ? 100.0 * (row.avg_deg_before - row.avg_deg_after) / row.avg_deg_before
        : 0.0;

    return row;
}

static void print_header() {
    std::cout << std::left
              << std::setw(28) << "Circuit"
              << std::right
              << std::setw(3)  << "n"
              << std::setw(4)  << "t"
              << std::setw(3)  << "SL"
              << std::setw(8)  << "deg_b"
              << std::setw(8)  << "deg_a"
              << std::setw(8)  << "red%"
              << std::setw(8)  << "avg_w"
              << std::setw(7)  << "corr"
              << std::setw(5)  << "lc_s"
              << "\n";
    std::cout << std::string(82, '-') << "\n";
}

static void print_row(const DiagRow& r) {
    std::cout << std::left
              << std::setw(28) << r.label
              << std::right
              << std::setw(3)  << r.n
              << std::setw(4)  << r.t
              << std::setw(3)  << (r.single_layer ? "Y" : "N")
              << std::setw(8)  << std::fixed << std::setprecision(2) << r.avg_deg_before
              << std::setw(8)  << std::fixed << std::setprecision(2) << r.avg_deg_after
              << std::setw(8)  << std::fixed << std::setprecision(1) << r.deg_reduction
              << std::setw(8)  << std::fixed << std::setprecision(2) << r.avg_magic_weight
              << std::setw(7)  << std::fixed << std::setprecision(2) << r.corr
              << std::setw(5)  << r.lc_steps
              << "\n";
}

// ── main ──────────────────────────────────────────────────────────────────────

int main() {
    std::filesystem::create_directories(DIAG_DIR);
    std::mt19937 rng(2025);
    int pass = 0, fail = 0;

    // ── Section A: LC correctness checks ─────────────────────────────────────
    std::cout << "\nA. LC correctness checks\n"
              << "========================\n";
    {
        // A1: Involution — lc_complement(v) twice restores original.
        GraphState gs;
        gs.n = 4;
        gs.adjacency = {{0,1,1,0},{1,0,1,1},{1,1,0,0},{0,1,0,0}};
        gs.local_cliffords.assign(4, LocalClifford::identity());
        auto adj_orig = gs.adjacency;
        gs.lc_complement(1);
        gs.lc_complement(1);  // undo
        // Adjacency is restored exactly. Local Cliffords accumulate signs
        // after two applications (√(−iX)² = −iX ≠ I), but the overall
        // state is equivalent up to global phase.
        bool ok = (gs.adjacency == adj_orig);
        std::cout << "  A1: LC involution — adjacency restored (4-vertex, v=1)... " << (ok ? "OK" : "FAIL") << "\n";
        ok ? ++pass : ++fail;
    }
    {
        // A2: Triangle (K3) — LC on vertex 0 toggles edge (1,2).
        // K3: edges {0-1, 0-2, 1-2}. N(0) = {1,2}. Toggle edge (1,2).
        // Result: edges {0-1, 0-2}. A path, not a triangle.
        GraphState gs;
        gs.n = 3;
        gs.adjacency = {{0,1,1},{1,0,1},{1,1,0}};
        gs.local_cliffords.assign(3, LocalClifford::identity());
        gs.lc_complement(0);
        bool ok = (gs.edge_count() == 2 && gs.adjacency[1][2] == 0);
        std::cout << "  A2: K3, LC on v=0 removes edge (1,2)... " << (ok ? "OK" : "FAIL") << "\n";
        ok ? ++pass : ++fail;
    }
    {
        // A3: Path (0-1-2) — LC on vertex 1 toggles edge (0,2).
        // N(1) = {0,2}. Toggle edge (0,2): was absent, now present.
        // Result: triangle K3.
        GraphState gs;
        gs.n = 3;
        gs.adjacency = {{0,1,0},{1,0,1},{0,1,0}};
        gs.local_cliffords.assign(3, LocalClifford::identity());
        gs.lc_complement(1);
        bool ok = (gs.edge_count() == 3 && gs.adjacency[0][2] == 1);
        std::cout << "  A3: Path 0-1-2, LC on v=1 creates K3... " << (ok ? "OK" : "FAIL") << "\n";
        ok ? ++pass : ++fail;
    }
    {
        // A4: Star graph (0 connected to 1,2,3) — LC on center (v=0).
        // N(0) = {1,2,3}. Toggle all C(3,2)=3 pairs: (1,2),(1,3),(2,3).
        // None exist → all created. Result: K4.
        GraphState gs;
        gs.n = 4;
        gs.adjacency = {{0,1,1,1},{1,0,0,0},{1,0,0,0},{1,0,0,0}};
        gs.local_cliffords.assign(4, LocalClifford::identity());
        gs.lc_complement(0);
        bool ok = (gs.edge_count() == 6);  // K4 has 6 edges
        std::cout << "  A4: Star(4), LC on center creates K4... " << (ok ? "OK" : "FAIL") << "\n";
        ok ? ++pass : ++fail;
    }
    {
        // A5: LC local Clifford update.
        // After LC on v=0 of K3, local_cliffords[0] should be √(−iX): {0, 3}.
        GraphState gs;
        gs.n = 3;
        gs.adjacency = {{0,1,1},{1,0,1},{1,1,0}};
        gs.local_cliffords.assign(3, LocalClifford::identity());
        gs.lc_complement(0);
        auto lc0 = gs.local_cliffords[0];
        // identity composed with {0,3} = {0,3}
        bool ok = (lc0.x_to == 0 && lc0.z_to == 3);
        std::cout << "  A5: LC updates local Clifford on v... " << (ok ? "OK" : "FAIL") << "\n";
        ok ? ++pass : ++fail;
    }
    {
        // A6: Greedy search on a graph where magic qubits have high degree.
        // 6 qubits: 0,1 are "stabilizer" (q_count=2), 2,3,4,5 are "magic".
        // Start: star centered on 0, connecting 0 to all magic qubits.
        // Magic qubits have degree 1 each. Stabilizer 0 has degree 4.
        // LC on 0: toggles all C(4,2)=6 edges among magic qubits.
        // New magic degrees: each magic qubit gets 3 new edges (to other magic) = degree 4.
        // So greedy should NOT accept this (increases magic degree).
        // Greedy should return empty sequence (no improvement possible).
        GraphState gs;
        gs.n = 6;
        gs.adjacency.assign(6, std::vector<int>(6, 0));
        for (int k = 2; k < 6; ++k) {
            gs.adjacency[0][k] = gs.adjacency[k][0] = 1;
        }
        gs.local_cliffords.assign(6, LocalClifford::identity());
        int before = gs.total_magic_degree(2);  // 4 (each magic has degree 1)
        auto seq = gs.lc_greedy_search(2);
        int after = gs.total_magic_degree(2);
        bool ok = (after <= before);
        std::cout << "  A6: Greedy search doesn't increase magic degree"
                  << " (" << before << " -> " << after << ", " << seq.size() << " steps)... "
                  << (ok ? "OK" : "FAIL") << "\n";
        ok ? ++pass : ++fail;
    }
    {
        // A7: Greedy search reduces magic degree on a constructed graph.
        // 5 qubits: q_count=2 (stab: 0,1), magic: 2,3,4.
        // Edges: 0-2, 0-3, 0-4, 1-2, 1-3, 1-4, 2-3, 2-4, 3-4.
        // Magic qubits: each connected to stab + other magic = degree 4.
        // Total magic degree = 12.
        // LC on stab[0] (v=0): N(0) = {2,3,4}. Toggle edges (2,3),(2,4),(3,4).
        // These are all present → all removed.
        // After: magic degrees: 2→deg(2)=0+2(stab)=2, 3→2, 4→2. Total = 6.
        // So greedy should find this and reduce 12→6.
        GraphState gs;
        gs.n = 5;
        gs.adjacency.assign(5, std::vector<int>(5, 0));
        // Connect stab to all magic
        for (int s = 0; s < 2; ++s)
            for (int m = 2; m < 5; ++m)
                gs.adjacency[s][m] = gs.adjacency[m][s] = 1;
        // Connect all magic to each other
        for (int a = 2; a < 5; ++a)
            for (int b = a+1; b < 5; ++b)
                gs.adjacency[a][b] = gs.adjacency[b][a] = 1;
        gs.local_cliffords.assign(5, LocalClifford::identity());

        int before = gs.total_magic_degree(2);  // 12
        auto seq = gs.lc_greedy_search(2);
        int after = gs.total_magic_degree(2);
        bool ok = (after < before);
        std::cout << "  A7: Greedy reduces magic degree"
                  << " (" << before << " -> " << after << ", " << seq.size() << " steps)... "
                  << (ok ? "OK" : "FAIL") << "\n";
        ok ? ++pass : ++fail;
    }

    std::cout << "\n  " << pass << "/" << (pass + fail) << " checks passed.\n";

    // ── Section B: Single-layer circuits ──────────────────────────────────────
    {
        std::cout << "\nB. Single-layer circuits\n"
                  << "=======================\n";
        print_header();

        struct SlCfg { int n, prefix, suffix; };
        std::vector<SlCfg> cfgs = {
            {2, 5, 5}, {2, 10, 10}, {3, 10, 10}, {3, 15, 15},
            {4, 15, 15}, {4, 20, 20}, {5, 15, 15}, {5, 25, 25},
            {6, 20, 20},
        };
        for (auto& cfg : cfgs) {
            std::string name = "sl_" + std::to_string(cfg.n) + "_"
                             + std::to_string(cfg.prefix);
            std::string label = "SL n=" + std::to_string(cfg.n)
                              + " pf=" + std::to_string(cfg.prefix);
            generate_single_layer(DIAG_DIR, name, cfg.n, cfg.prefix, cfg.suffix, rng);
            auto row = run_one(DIAG_DIR, name, label, cfg.n);
            print_row(row);
        }
    }

    // ── Section C: Multi-layer circuits ───────────────────────────────────────
    {
        std::cout << "\nC. Multi-layer circuits\n"
                  << "======================\n";
        print_header();

        struct MlCfg { int n, g; double tp, cp; };
        std::vector<MlCfg> cfgs = {
            {2, 20, 0.4, 0.3},
            {3, 30, 0.4, 0.3},
            {3, 30, 0.6, 0.2},
            {4, 40, 0.4, 0.3},
            {4, 40, 0.6, 0.2},
            {5, 50, 0.4, 0.3},
            {5, 60, 0.6, 0.15},
            {6, 60, 0.4, 0.3},
            {6, 60, 0.6, 0.2},
            {8, 80, 0.4, 0.3},
        };
        for (auto& cfg : cfgs) {
            // Average over 3 instances.
            double sum_db = 0, sum_da = 0, sum_w = 0, sum_c = 0;
            int sum_t = 0, sum_s = 0, valid = 0;
            bool any_sl = false;
            for (int inst = 0; inst < 3; ++inst) {
                std::string name = "ml_" + std::to_string(cfg.n) + "_"
                                 + std::to_string(cfg.g) + "_" + std::to_string(inst);
                generate_multi_layer(DIAG_DIR, name, cfg.n, cfg.g,
                                     cfg.tp, cfg.cp, rng);
                auto row = run_one(DIAG_DIR, name, "", cfg.n);
                if (row.t > 0) {
                    sum_db += row.avg_deg_before;
                    sum_da += row.avg_deg_after;
                    sum_w  += row.avg_magic_weight;
                    sum_c  += row.corr;
                    sum_t  += row.t;
                    sum_s  += row.lc_steps;
                    if (row.single_layer) any_sl = true;
                    ++valid;
                }
            }
            if (valid == 0) continue;
            DiagRow agg;
            std::ostringstream lbl;
            lbl << "n=" << cfg.n << " g=" << cfg.g
                << " T=" << std::fixed << std::setprecision(0)
                << cfg.tp*100 << "% (avg 3)";
            agg.label = lbl.str();
            agg.n = cfg.n;
            agg.t = sum_t / valid;
            agg.single_layer = any_sl;
            agg.avg_deg_before = sum_db / valid;
            agg.avg_deg_after  = sum_da / valid;
            agg.deg_reduction  = (agg.avg_deg_before > 0)
                ? 100.0 * (agg.avg_deg_before - agg.avg_deg_after) / agg.avg_deg_before
                : 0.0;
            agg.avg_magic_weight = sum_w / valid;
            agg.corr = sum_c / valid;
            agg.lc_steps = sum_s / valid;
            print_row(agg);
        }
    }

    // ── Section D: Named test circuits ────────────────────────────────────────
    {
        std::cout << "\nD. Named test circuits\n"
                  << "=====================\n";
        print_header();

        struct Named { std::string name, label, qasm; int n; };
        std::vector<Named> named = {
            { "toy1", "Toy1", "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[2];\ncreg c[2];\nh q[0];\nt q[0];\nh q[0];\ncx q[0],q[1];\n"
              "t q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n", 2 },
            { "toy2", "Toy2", "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[2];\ncreg c[2];\nh q[0];\nt q[0];\nh q[0];\ncx q[0],q[1];\n"
              "t q[1];\nh q[1];\nt q[1];\nh q[1];\n"
              "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n", 2 },
            { "toffoli", "Toffoli", "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[3];\ncreg c[3];\nh q[2];\ncx q[1],q[2];\ntdg q[2];\ncx q[0],q[2];\n"
              "t q[2];\ncx q[1],q[2];\ntdg q[2];\ncx q[0],q[2];\nt q[1];\nt q[2];\n"
              "h q[2];\ncx q[0],q[1];\nt q[0];\ntdg q[1];\ncx q[0],q[1];\n"
              "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\n", 3 },
        };
        for (auto& nc : named) {
            std::ofstream(DIAG_DIR + nc.name + ".qasm") << nc.qasm;
            auto row = run_one(DIAG_DIR, nc.name, nc.label, nc.n);
            print_row(row);
        }
    }

    std::cout << "\nColumns:\n"
              << "  deg_b  : avg magic-qubit degree in full (n+t)-qubit graph, before LC\n"
              << "  deg_a  : avg magic-qubit degree after greedy LC search\n"
              << "  red%   : degree reduction percent\n"
              << "  avg_w  : avg magic weight per measured Pauli (greedy order 1, "
              << SHOTS << " shots)\n"
              << "  corr   : Pearson correlation between degree(magic_k) and weight(step_k)\n"
              << "  lc_s   : number of LC operations in greedy search\n";

    std::filesystem::remove_all(DIAG_DIR);
    return (fail > 0) ? 1 : 0;
}
