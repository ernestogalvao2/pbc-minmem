// bench_graph_pbc.cpp — Theorem 1 graph-state PBC: timing and weight analysis.
// [OPT FORK] Part of PBC_cpp_opt.  Session T1-E.
//
// Compares four pipelines (dummy mode, greedy_order=1) on random circuits:
//   PBC     — standard run_pbc (string-scan back-propagation)
//   MBQC    — run_pbc_mbqc   (CliffordTableau, O(n) row read)
//   O1      — run_o1_order   (same tableau + per-step magic-weight recording)
//   SL      — run_single_layer (Appendix C formula; Paulis used for weight only)
//
// For each circuit reports:
//   t        : T-gate count after MSI gadgetization
//   sl       : is_single_layer flag (y/n)
//   avg_w    : average magic weight from O1 pipeline
//   frac_ok  : fraction of shots where weight[k] <= k+1 for all k (Theorem 1)
//   PBC/MBQC/O1/SL in µs per shot
//
// Makefile target: bench_graph_pbc  (not in make test or make bench)

#include "../src/graph_pbc.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/mbqc_pattern.h"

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

static const std::string BD = "/tmp/pbc_graphpbc_bench/";

// ── Random circuit generator (same as bench_mbqc.cpp) ────────────────────────

static int make_circuit(const std::string& dir, const std::string& name,
                         int nq, int ng, double t_prob, double cx_prob,
                         std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qd(0, nq - 1);
    std::ostringstream ss;
    ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
       << "qreg q[" << nq << "];\ncreg c[" << nq << "];\n";
    // Mandatory H prefix so T optimizer cannot remove T|0⟩.
    for (int q = 0; q < nq; ++q) ss << "h q[" << q << "];\n";
    int tc = 0;
    for (int g = 0; g < ng; ++g) {
        if (nq >= 2 && unit(rng) < cx_prob) {
            int c = qd(rng), t = qd(rng);
            while (t == c) t = qd(rng);
            ss << "cx q[" << c << "],q[" << t << "];\n";
        } else {
            int q = qd(rng);
            double r = unit(rng);
            if (r < t_prob) {
                ss << "t q[" << q << "];\n"; ++tc;
            } else if (r < t_prob + (1.0 - t_prob) * 0.5) {
                ss << "h q[" << q << "];\n";
            } else {
                ss << "s q[" << q << "];\n";
            }
        }
    }
    if (tc == 0) { ss << "t q[0];\n"; ++tc; }
    for (int q = 0; q < nq; ++q)
        ss << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream f(dir + name + ".qasm");
    f << ss.str();
    return tc;
}

static void cleanup(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::remove_all(dir + "output");
    for (auto& p : fs::directory_iterator(dir)) {
        std::string fn = p.path().filename().string();
        if (fn.find("MSI_") != std::string::npos) fs::remove(p.path());
    }
}

// ── Row data ─────────────────────────────────────────────────────────────────

struct Row {
    int    t_count;
    bool   is_single_layer;
    double avg_w_o1;          // avg magic weight from O1 pipeline
    double frac_ok;           // fraction of shots satisfying Theorem 1 bound
    double pbc_us;            // µs per shot, standard PBC
    double mbqc_us;           // µs per shot, MBQC
    double o1_us;             // µs per shot, O1
    double sl_us;             // µs per shot, SingleLayer (-1 if not single-layer)
};

static double time_pbc(const std::string& dir, const std::string& name,
                        int shots, int go, unsigned seed) {
    auto t0 = std::chrono::steady_clock::now();
    run_pbc(dir, name, "MSI_pbc", "C_pbc", "R_pbc",
            shots, 0, true, go, seed, 1);
    auto t1 = std::chrono::steady_clock::now();
    cleanup(dir);
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / shots;
}

static double time_mbqc(const std::string& dir, const std::string& name,
                         int shots, int go, unsigned seed) {
    auto t0 = std::chrono::steady_clock::now();
    run_pbc_mbqc(dir, name, "MSI_mbqc", "C_mbqc", "R_mbqc",
                 shots, 0, true, go, seed, 1);
    auto t1 = std::chrono::steady_clock::now();
    cleanup(dir);
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / shots;
}

static Row bench_circuit(const std::string& dir, const std::string& name,
                          int shots, int go, unsigned seed) {
    // Parse once for O1 and SingleLayer runs.
    QuCirc   qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");  // no file write

    // Standard PBC timing.
    double pbc_us = time_pbc(dir, name, shots, go, seed);

    // MBQC timing.
    double mbqc_us = time_mbqc(dir, name, shots, go, seed);

    // O1 timing + weight recording.
    auto t2 = std::chrono::steady_clock::now();
    O1Result o1r = run_o1_order(msi, shots, true, go, seed);
    auto t3 = std::chrono::steady_clock::now();
    double o1_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / shots;

    // SingleLayer timing (only meaningful when is_single_layer=true).
    double sl_us = -1.0;
    if (o1r.is_single_layer) {
        auto t4 = std::chrono::steady_clock::now();
        run_single_layer(msi, shots, true, go, seed);
        auto t5 = std::chrono::steady_clock::now();
        sl_us = std::chrono::duration<double, std::micro>(t5 - t4).count() / shots;
    }

    Row row;
    row.t_count         = o1r.pbc.t_count;
    row.is_single_layer = o1r.is_single_layer;
    row.avg_w_o1        = o1r.avg_magic_weight;
    row.frac_ok         = o1r.fraction_bounds_satisfied;
    row.pbc_us          = pbc_us;
    row.mbqc_us         = mbqc_us;
    row.o1_us           = o1_us;
    row.sl_us           = sl_us;
    return row;
}

// ── Benchmark configuration ───────────────────────────────────────────────────

struct Cfg {
    std::string label;
    int nq, ng, nc;       // qubits, total gates, circuits
    double tp, cp;        // T-prob, CX-prob
    int shots, go;
    unsigned seed;
};

static void run_cfg(const Cfg& c) {
    std::cout << "\n=== " << c.label
              << "  (" << c.nc << " circuits, " << c.shots
              << " shots, go=" << c.go << ") ===\n";

    const int W1 = 4, W2 = 5, W3 = 6, W4 = 7, W5 = 8,
              W6 = 10, W7 = 10, W8 = 10, W9 = 8, WA = 6;
    std::cout << std::setw(W1) << "t"
              << std::setw(W2) << "sl"
              << std::setw(W3) << "avgW"
              << std::setw(W4) << "frac≤"
              << std::setw(W5) << "PBC"
              << std::setw(W6) << "MBQC"
              << std::setw(W7) << "O1"
              << std::setw(W8) << "SL"
              << std::setw(W9) << "O1/PBC"
              << std::setw(WA) << "O1/MBQC"
              << "\n";
    std::cout << "       (µs/shot per pipeline; SL=SingleLayer, '-' if multi-layer)\n";
    std::cout << std::string(74, '-') << "\n";

    std::mt19937 rng(c.seed);
    double sum_pbc=0, sum_mbqc=0, sum_o1=0, sum_sl=0;
    int    n_sl=0, n_ok=0;
    double sum_frac=0;

    for (int i = 0; i < c.nc; ++i) {
        std::string name = "gp_bench_" + std::to_string(i);
        make_circuit(BD, name, c.nq, c.ng, c.tp, c.cp, rng);
        unsigned ss = rng();
        Row row = bench_circuit(BD, name, c.shots, c.go, ss);
        std::filesystem::remove(BD + name + ".qasm");

        sum_pbc  += row.pbc_us;
        sum_mbqc += row.mbqc_us;
        sum_o1   += row.o1_us;
        sum_frac += row.frac_ok;
        if (row.frac_ok >= 1.0 - 1e-6) ++n_ok;
        if (row.is_single_layer) { sum_sl += row.sl_us; ++n_sl; }

        std::cout << std::fixed
                  << std::setw(W1) << row.t_count
                  << std::setw(W2) << (row.is_single_layer ? "y" : "n")
                  << std::setw(W3) << std::setprecision(2) << row.avg_w_o1
                  << std::setw(W4) << std::setprecision(2) << row.frac_ok
                  << std::setw(W5) << std::setprecision(1) << row.pbc_us
                  << std::setw(W6) << std::setprecision(1) << row.mbqc_us
                  << std::setw(W7) << std::setprecision(1) << row.o1_us
                  << std::setw(W8) << (row.sl_us >= 0
                                       ? std::to_string(static_cast<int>(row.sl_us+0.5))
                                       : std::string("    -"))
                  << std::setw(W9) << std::setprecision(2)
                                   << (row.o1_us / row.pbc_us)  << "x"
                  << std::setw(WA) << std::setprecision(2)
                                   << (row.o1_us / row.mbqc_us) << "x"
                  << "\n";
    }

    int n = c.nc;
    std::cout << std::string(74, '-') << "\n";
    std::cout << "  avg PBC=" << std::setprecision(1) << sum_pbc/n
              << " µs  MBQC=" << sum_mbqc/n
              << " µs  O1=" << sum_o1/n << " µs";
    if (n_sl > 0)
        std::cout << "  SL=" << sum_sl/n_sl << " µs (" << n_sl << " sl)";
    std::cout << "\n";
    std::cout << "  avg frac_ok=" << std::setprecision(3) << sum_frac/n
              << "  (" << n_ok << "/" << n << " circuits all-shots OK)\n";
}

// ── Main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== Theorem 1 graph-PBC benchmark: PBC vs MBQC vs O1 vs SingleLayer ===\n";
    std::cout << "  Dummy mode (coin-flip). SL = run_single_layer (single-layer circuits only).\n";
    std::cout << "  frac≤ = fraction of shots where magic weight[k] <= k+1 for all k (Theorem 1).\n";

    std::vector<Cfg> cfgs = {
        // label             nq ng  nc   tp    cp   shots go  seed
        {"2q × 10g (light)",  2, 10,  6, 0.25, 0.3,  800, 1, 1001},
        {"3q × 15g (light)",  3, 15,  6, 0.25, 0.3,  500, 1, 2002},
        {"4q × 20g",          4, 20,  6, 0.25, 0.3,  300, 1, 3003},
        {"5q × 25g",          5, 25,  6, 0.20, 0.3,  200, 1, 4004},
        {"4q × 40g (deep)",   4, 40,  5, 0.25, 0.3,  200, 1, 5005},
        {"5q × 50g (deep)",   5, 50,  5, 0.20, 0.3,  100, 1, 6006},
        {"3q × 50g (T-heavy)",3, 50,  5, 0.45, 0.2,  200, 1, 7007},
        {"4q × 60g (T-heavy)",4, 60,  5, 0.40, 0.25, 100, 1, 8008},
    };

    for (const auto& cfg : cfgs)
        run_cfg(cfg);

    std::filesystem::remove_all(BD);
    std::cout << "\n=== Benchmark complete. ===\n";
    return 0;
}
