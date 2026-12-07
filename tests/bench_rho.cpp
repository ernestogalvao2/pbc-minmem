// bench_rho.cpp — Compute ρ (GF(2) rank of raw magic-qubit Pauli matrix) and
// compare to r̄ (average independent measurements per shot from greedy PBC).
// [OPT FORK]
//
// ρ is the lower bound on average magic-state injections per shot:
//   - ρ = GF(2) rank of the t raw back-propagated magic-qubit Paulis
//           (no V-gates, no adaptive corrections)
//   - r̄ = PbcResult::num_measured from run_pbc_mbqc (dummy, greedy order 1)
//
// The table shows: circuit | n | t | ρ | ρ/t% | r̄ | r̄/t% | (r̄−ρ)/t%
//   ρ/t%       : fraction of T gates that are genuinely independent (lower bound)
//   r̄/t%       : fraction actually measured by the greedy adaptive algorithm
//   (r̄−ρ)/t%  : gap — extra injections due to anti-commuting events & greedy imperfection
//
// Usage:  make bench_rho && ./build/bench_rho

#include "../src/graph_pbc.h"
#include "../src/mbqc_pattern.h"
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

static const std::string BENCH_DIR = "/tmp/pbc_rho_bench/";
static const int SHOTS = 2048;
static const int GREEDY = 1;   // greedy order used for r̄

// ── circuit generators ────────────────────────────────────────────────────────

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
        qasm << "t q[0];\n";
        t_count = 1;
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
    return t_count;
}

// Toffoli cascade: n-qubit, Toffoli on qubits (i, i+1, i+2) for i=0..n-3.
// Each Toffoli ≈ 7 T gates.
static void generate_toffoli_cascade(const std::string& dir,
                                     const std::string& name,
                                     int n) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\n"
         << "include \"qelib1.inc\";\n"
         << "qreg q[" << n << "];\n"
         << "creg c[" << n << "];\n";
    for (int i = 0; i <= n - 3; ++i) {
        // Toffoli decomposition via ccx = h/t/cx sequence
        int a = i, b = i+1, c2 = i+2;
        qasm << "h q[" << c2 << "];\n"
             << "cx q[" << b << "],q[" << c2 << "];\n"
             << "tdg q[" << c2 << "];\n"
             << "cx q[" << a << "],q[" << c2 << "];\n"
             << "t q[" << c2 << "];\n"
             << "cx q[" << b << "],q[" << c2 << "];\n"
             << "tdg q[" << c2 << "];\n"
             << "cx q[" << a << "],q[" << c2 << "];\n"
             << "t q[" << b << "];\n"
             << "t q[" << c2 << "];\n"
             << "h q[" << c2 << "];\n"
             << "cx q[" << a << "],q[" << b << "];\n"
             << "t q[" << a << "];\n"
             << "tdg q[" << b << "];\n"
             << "cx q[" << a << "],q[" << b << "];\n";
    }
    for (int i = 0; i < n; ++i)
        qasm << "measure q[" << i << "] -> c[" << i << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

// T-layer cake: n qubits, k layers of (T on every qubit, CX chain).
static void generate_t_layer_cake(const std::string& dir,
                                  const std::string& name,
                                  int n, int k) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\n"
         << "include \"qelib1.inc\";\n"
         << "qreg q[" << n << "];\n"
         << "creg c[" << n << "];\n";
    for (int layer = 0; layer < k; ++layer) {
        for (int q = 0; q < n; ++q)
            qasm << "t q[" << q << "];\n";
        for (int q = 0; q < n - 1; ++q)
            qasm << "cx q[" << q << "],q[" << q+1 << "];\n";
    }
    for (int q = 0; q < n; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

// ── benchmark one circuit ─────────────────────────────────────────────────────

static void cleanup_run(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::remove_all(dir + "output");
    for (auto& p : fs::directory_iterator(dir)) {
        std::string fn = p.path().filename().string();
        if (fn.find("MSI_") != std::string::npos) fs::remove(p.path());
    }
}

struct RhoRow {
    std::string label;
    int n;       // qubits in original circuit
    int t;       // T-gate count after optimisation
    int rho;     // GF(2) rank of raw magic Paulis
    double rbar; // average independent measurements per shot (greedy order 1)
};

static RhoRow bench_one(const std::string& dir,
                        const std::string& name,
                        const std::string& label,
                        int n_hint = 0) {
    // 1. Parse → MSI (T-count optimiser runs inside msi_circuit).
    QuCirc qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");

    RhoRow row;
    row.label = label;
    row.n     = (n_hint > 0) ? n_hint : msi.q_count;
    row.t     = msi.t_count;
    row.rho   = compute_rho(msi);

    // 2. Get r̄ from a dummy MBQC run.
    if (msi.t_count == 0) {
        row.rbar = 0.0;
    } else {
        PbcResult res = run_pbc_mbqc(dir, name,
                                     "MSI_rho", "C_rho", "R_rho",
                                     SHOTS,
                                     /*paths_to_file=*/0,
                                     /*dummy=*/true,
                                     GREEDY,
                                     /*seed=*/42,
                                     /*num_threads=*/4);
        row.rbar = res.num_measured;
        cleanup_run(dir);
    }
    return row;
}

// ── printing ──────────────────────────────────────────────────────────────────

static void print_header() {
    std::cout << std::left
              << std::setw(32) << "Circuit"
              << std::right
              << std::setw(4)  << "n"
              << std::setw(5)  << "t"
              << std::setw(6)  << "rho"
              << std::setw(8)  << "rho/t%"
              << std::setw(8)  << "r_bar"
              << std::setw(9)  << "r_bar/t%"
              << std::setw(10) << "gap/t%"
              << "\n";
    std::cout << std::string(82, '-') << "\n";
}

static void print_row(const RhoRow& r) {
    double rt   = (r.t > 0) ? 100.0 * r.rho  / r.t : 0.0;
    double rbt  = (r.t > 0) ? 100.0 * r.rbar / r.t : 0.0;
    double gap  = rbt - rt;
    std::cout << std::left
              << std::setw(32) << r.label
              << std::right
              << std::setw(4)  << r.n
              << std::setw(5)  << r.t
              << std::setw(6)  << r.rho
              << std::setw(8)  << std::fixed << std::setprecision(1) << rt
              << std::setw(8)  << std::fixed << std::setprecision(2) << r.rbar
              << std::setw(9)  << std::fixed << std::setprecision(1) << rbt
              << std::setw(10) << std::fixed << std::setprecision(1) << gap
              << "\n";
}

static void print_section(const std::string& title) {
    std::cout << "\n" << title << "\n" << std::string(title.size(), '=') << "\n";
    print_header();
}

// ── main ──────────────────────────────────────────────────────────────────────

int main() {
    std::filesystem::create_directories(BENCH_DIR);

    // ── Section A: named test circuits ───────────────────────────────────────
    {
        // Toy circuits from the test suite (write minimal inline versions).
        struct NamedQasm { std::string name, label, qasm; };
        std::vector<NamedQasm> named = {
            { "toy1", "Toy1 (2q)",
              "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[2];\ncreg c[2];\n"
              "h q[0];\nt q[0];\nh q[0];\ncx q[0],q[1];\n"
              "t q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n" },
            { "toy2", "Toy2 (2q)",
              "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[2];\ncreg c[2];\n"
              "h q[0];\nt q[0];\nh q[0];\ncx q[0],q[1];\n"
              "t q[1];\nh q[1];\nt q[1];\nh q[1];\n"
              "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n" },
            { "toffoli", "Toffoli (3q)",
              "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[3];\ncreg c[3];\n"
              "h q[2];\ncx q[1],q[2];\ntdg q[2];\ncx q[0],q[2];\n"
              "t q[2];\ncx q[1],q[2];\ntdg q[2];\ncx q[0],q[2];\n"
              "t q[1];\nt q[2];\nh q[2];\ncx q[0],q[1];\n"
              "t q[0];\ntdg q[1];\ncx q[0],q[1];\n"
              "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\n" },
        };
        print_section("A. Named test circuits");
        for (auto& nc : named) {
            std::ofstream f(BENCH_DIR + nc.name + ".qasm");
            f << nc.qasm;
            f.close();
            auto row = bench_one(BENCH_DIR, nc.name, nc.label);
            print_row(row);
        }
    }

    // ── Section B: Toffoli cascade ────────────────────────────────────────────
    {
        print_section("B. Toffoli cascade (n qubits, n-2 Toffolis)");
        for (int n : {4, 5, 6, 7, 8, 9}) {
            std::string name  = "toff_cascade_" + std::to_string(n);
            std::string label = "Toffoli cascade n=" + std::to_string(n);
            generate_toffoli_cascade(BENCH_DIR, name, n);
            auto row = bench_one(BENCH_DIR, name, label, n);
            print_row(row);
        }
    }

    // ── Section C: T-layer cake ───────────────────────────────────────────────
    {
        print_section("C. T-layer cake (n qubits, k layers)");
        for (auto [n, k] : std::vector<std::pair<int,int>>{
                {3,3},{4,3},{4,5},{5,4},{6,4},{6,6}}) {
            std::string name  = "cake_" + std::to_string(n) + "_" + std::to_string(k);
            std::string label = "T-cake n=" + std::to_string(n)
                              + " k=" + std::to_string(k);
            generate_t_layer_cake(BENCH_DIR, name, n, k);
            auto row = bench_one(BENCH_DIR, name, label, n);
            print_row(row);
        }
    }

    // ── Section D: random circuits ────────────────────────────────────────────
    {
        print_section("D. Random circuits (avg over 5 instances each config)");
        struct Cfg { int n, g; double tp, cp; };
        std::vector<Cfg> configs = {
            {2, 20,  0.4, 0.3},
            {3, 30,  0.4, 0.3},
            {3, 30,  0.6, 0.2},   // T-heavy
            {4, 40,  0.4, 0.3},
            {4, 40,  0.6, 0.2},   // T-heavy
            {5, 50,  0.4, 0.3},
            {5, 60,  0.6, 0.15},  // T-heavy
            {6, 60,  0.4, 0.3},
            {8, 80,  0.4, 0.3},
        };
        std::mt19937 rng(2025);
        for (auto& cfg : configs) {
            // Accumulate over 5 instances.
            int    sum_t   = 0, sum_rho = 0;
            double sum_rbar = 0.0;
            int    valid    = 0;
            for (int inst = 0; inst < 5; ++inst) {
                std::string name = "rand_" + std::to_string(cfg.n) + "_"
                                 + std::to_string(cfg.g) + "_inst"
                                 + std::to_string(inst);
                int t_gen = generate_random_circuit(BENCH_DIR, name,
                                cfg.n, cfg.g, cfg.tp, cfg.cp, rng);
                (void)t_gen;
                auto row = bench_one(BENCH_DIR, name, "", cfg.n);
                if (row.t > 0) {
                    sum_t    += row.t;
                    sum_rho  += row.rho;
                    sum_rbar += row.rbar;
                    ++valid;
                }
                std::filesystem::remove(BENCH_DIR + name + ".qasm");
            }
            if (valid == 0) continue;
            RhoRow agg;
            std::ostringstream lbl;
            lbl << "n=" << cfg.n << " g=" << cfg.g
                << " Tp=" << std::fixed << std::setprecision(0)
                << cfg.tp*100 << "% (avg 5 insts)";
            agg.label = lbl.str();
            agg.n     = cfg.n;
            agg.t     = sum_t   / valid;
            agg.rho   = sum_rho / valid;
            agg.rbar  = sum_rbar / valid;
            print_row(agg);
        }
    }

    std::cout << "\n";
    std::cout << "Columns:\n"
              << "  rho    : GF(2) rank of raw magic-qubit Paulis (no adaptive corrections)\n"
              << "  r_bar  : avg actually-measured Paulis per shot (greedy order "
              << GREEDY << ", " << SHOTS << " shots)\n"
              << "  gap/t% : r_bar - rho, as % of t\n"
              << "           >0 means greedy+anti-commuting events use more magic than rho predicts\n"
              << "            0 would mean the algorithm is achieving the static lower bound\n";

    std::filesystem::remove_all(BENCH_DIR);
    return 0;
}
