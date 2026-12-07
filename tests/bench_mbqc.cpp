// bench_mbqc.cpp — MBQC vs standard PBC: timing and graph-state analysis.
// [OPT FORK] Part of PBC_cpp_opt.
//
// Benchmarks:
//   1. Per-shot wall time: run_pbc vs run_pbc_mbqc (dummy mode, greedy order 1)
//      on random circuits of increasing qubit count and T-count.
//   2. Graph state analysis: edge count, avg/max degree vs avg magic weight.
//   3. Weight bound check: empirical avg_magic_weight vs graph max_degree.
//      Theorem 1 (Peres & Galvao 2023) predicts avg_weight ≤ max_degree + 1
//      for O1 measurement ordering.

#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/mbqc_pattern.h"
#include "../src/graph_state.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static const std::string BENCH_DIR = "/tmp/pbc_mbqc_bench/";

// ============================================================
// Random circuit generator (same convention as other bench files)
// ============================================================

static int generate_random_circuit(
        const std::string& dir, const std::string& name,
        int n_qubits, int n_gates,
        double t_prob, double cx_prob,
        std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qdist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\n"
         << "include \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\n"
         << "creg c[" << n_qubits << "];\n";

    int t_count = 0;
    for (int g = 0; g < n_gates; ++g) {
        if (n_qubits >= 2 && unit(rng) < cx_prob) {
            int ctrl = qdist(rng), tgt = qdist(rng);
            while (tgt == ctrl) tgt = qdist(rng);
            qasm << "cx q[" << ctrl << "],q[" << tgt << "];\n";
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
        int q = qdist(rng);
        qasm << "h q[" << q << "];\n"
             << "t q[" << q << "];\n"
             << "h q[" << q << "];\n";
        t_count = 1;
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
    return t_count;
}

static void cleanup_run(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::remove_all(dir + "output");
    for (auto& p : fs::directory_iterator(dir)) {
        std::string fn = p.path().filename().string();
        if (fn.find("MSI_") != std::string::npos) fs::remove(p.path());
    }
}

// ============================================================
// Per-shot timing: run_pbc vs run_pbc_mbqc
// ============================================================

struct TimingRow {
    int    t_count;
    int    edges;
    double avg_deg;
    int    max_deg;
    double avg_weight;      // from PBC compilation
    double pbc_us_shot;     // microseconds per shot (standard pipeline)
    double mbqc_us_shot;    // microseconds per shot (MBQC pipeline)
    double ratio;           // mbqc / pbc
    bool   weight_ok;       // avg_weight <= max_deg + 1
};

static TimingRow bench_one_circuit(
        const std::string& dir, const std::string& name,
        int shots, int greedy_order, unsigned seed) {

    // --- Time standard PBC ---
    auto t0 = std::chrono::steady_clock::now();
    PbcResult rpbc = run_pbc(dir, name, "MSI_pbc", "C_pbc", "R_pbc",
                             shots, 0, /*dummy=*/true, greedy_order, seed, 1);
    auto t1 = std::chrono::steady_clock::now();
    cleanup_run(dir);

    double pbc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // --- Time MBQC pipeline ---
    auto t2 = std::chrono::steady_clock::now();
    PbcResult rmbqc = run_pbc_mbqc(dir, name, "MSI_mbqc", "C_mbqc", "R_mbqc",
                                   shots, 0, /*dummy=*/true, greedy_order, seed, 1);
    auto t3 = std::chrono::steady_clock::now();
    cleanup_run(dir);

    double mbqc_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    // --- Extract graph state ---
    QuCirc qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");  // no file write
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    GraphState gs = extract_graph_state(pat.circuit_list,
                                        pat.q_count, pat.t_count);

    TimingRow row;
    row.t_count      = rpbc.t_count;
    row.edges        = gs.edge_count();
    row.avg_deg      = gs.avg_degree();
    row.max_deg      = gs.max_degree();
    row.avg_weight   = rpbc.avg_magic_weight;
    row.pbc_us_shot  = pbc_ms * 1000.0 / shots;
    row.mbqc_us_shot = mbqc_ms * 1000.0 / shots;
    row.ratio        = row.mbqc_us_shot / row.pbc_us_shot;
    row.weight_ok    = (row.avg_weight <= row.max_deg + 1.0 + 1e-6);
    return row;
}

// ============================================================
// Benchmark configuration
// ============================================================

struct BenchConfig {
    std::string label;
    int n_qubits;
    int n_gates;
    double t_prob;
    double cx_prob;
    int n_circuits;
    int shots;
    int greedy_order;
    unsigned seed;
};

static void run_bench_config(const BenchConfig& cfg) {
    std::cout << "\n=== " << cfg.label << " ==="
              << "  (" << cfg.n_circuits << " circuits, "
              << cfg.shots << " shots each, go=" << cfg.greedy_order << ")\n";

    // Header
    std::cout << std::setw(5)  << "t"
              << std::setw(7)  << "edges"
              << std::setw(8)  << "avgDeg"
              << std::setw(7)  << "maxDeg"
              << std::setw(9)  << "avgW"
              << std::setw(12) << "PBC(µs)"
              << std::setw(12) << "MBQC(µs)"
              << std::setw(8)  << "ratio"
              << std::setw(8)  << "W≤d+1"
              << "\n";
    std::cout << std::string(76, '-') << "\n";

    std::mt19937 rng(cfg.seed);

    double sum_ratio = 0.0, sum_pbc = 0.0, sum_mbqc = 0.0;
    int weight_violations = 0;

    for (int i = 0; i < cfg.n_circuits; ++i) {
        std::string name = "mbqc_bench_" + std::to_string(i);
        int t_count = generate_random_circuit(
            BENCH_DIR, name, cfg.n_qubits, cfg.n_gates,
            cfg.t_prob, cfg.cx_prob, rng);
        (void)t_count;

        unsigned shot_seed = rng();
        TimingRow row = bench_one_circuit(BENCH_DIR, name,
                                          cfg.shots, cfg.greedy_order, shot_seed);

        std::filesystem::remove(BENCH_DIR + name + ".qasm");

        sum_pbc   += row.pbc_us_shot;
        sum_mbqc  += row.mbqc_us_shot;
        sum_ratio += row.ratio;
        if (!row.weight_ok) ++weight_violations;

        std::cout << std::setw(5)  << row.t_count
                  << std::setw(7)  << row.edges
                  << std::setw(8)  << std::fixed << std::setprecision(2) << row.avg_deg
                  << std::setw(7)  << row.max_deg
                  << std::setw(9)  << std::setprecision(2) << row.avg_weight
                  << std::setw(12) << std::setprecision(1) << row.pbc_us_shot
                  << std::setw(12) << std::setprecision(1) << row.mbqc_us_shot
                  << std::setw(8)  << std::setprecision(2) << row.ratio << "x"
                  << std::setw(8)  << (row.weight_ok ? "yes" : "NO!")
                  << "\n";
    }

    int n = cfg.n_circuits;
    std::cout << std::string(76, '-') << "\n";
    std::cout << "  avg: PBC " << std::setprecision(1) << sum_pbc / n
              << " µs/shot,  MBQC " << sum_mbqc / n
              << " µs/shot,  ratio " << std::setprecision(2) << sum_ratio / n << "x\n";
    if (weight_violations > 0)
        std::cout << "  WARNING: " << weight_violations
                  << " weight bound violation(s)!\n";
    else
        std::cout << "  Weight bound W <= max_deg+1: all satisfied.\n";
}

// ============================================================
// Main
// ============================================================

int main() {
    std::cout << "=== MBQC vs standard PBC: timing and graph-state analysis ===\n";
    std::cout << "  Columns: t=T-count, edges, avgDeg, maxDeg, avgW=avg magic weight,\n";
    std::cout << "           PBC(µs)/MBQC(µs) per shot in dummy mode (go=greedy order),\n";
    std::cout << "           ratio=MBQC/PBC, W≤d+1=weight bound satisfied.\n";

    std::vector<BenchConfig> configs = {
        // Small circuits: expect MBQC ~ PBC (overhead from tableau vs simple lists)
        {"2q × 10g", 2, 10, 0.25, 0.3, 5, 500, 1, 1001},
        {"3q × 15g", 3, 15, 0.25, 0.3, 5, 500, 1, 2002},
        {"4q × 20g", 4, 20, 0.25, 0.3, 5, 300, 1, 3003},
        {"5q × 25g", 5, 25, 0.20, 0.3, 5, 200, 1, 4004},
        // Medium circuits: tableau advantage starts to appear
        {"4q × 40g", 4, 40, 0.25, 0.3, 5, 200, 1, 5005},
        {"5q × 50g", 5, 50, 0.20, 0.3, 5, 100, 1, 6006},
        // T-heavy circuits: many magic qubits, large n for tableau
        {"3q × 50g T-heavy", 3, 50, 0.40, 0.2, 5, 200, 1, 7007},
        {"4q × 60g T-heavy", 4, 60, 0.35, 0.25, 5, 100, 1, 8008},
    };

    for (const auto& cfg : configs)
        run_bench_config(cfg);

    // Cleanup temp dir.
    std::filesystem::remove_all(BENCH_DIR);

    std::cout << "\n=== Benchmark complete. ===\n";
    std::cout << "Note: timing includes circuit file I/O and MSI gadgetization.\n";
    std::cout << "      Run bench_per_shot for pure compilation timing on larger circuits.\n";
    return 0;
}
