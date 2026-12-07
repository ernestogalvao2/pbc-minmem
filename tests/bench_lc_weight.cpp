// bench_lc_weight.cpp — Systematic weight benchmark for LC pre-optimisation.
// [OPT FORK] Part of PBC_cpp_opt (Session LC-3).
//
// Compares average magic weight with and without LC pre-optimisation
// across circuit families.  All runs use dummy mode (coin-flip measurement).
//
// Sections:
//   A. Named circuits (Toy1/2, Toffoli)
//   B. Single-layer random (averaged over instances)
//   C. Multi-layer random (averaged over instances)
//   D. Structured circuits (Toffoli cascades, T-layer cakes)
//   E. Greedy interaction (no-greedy vs greedy=1, with/without LC)
//   F. Per-step weight profile (selected circuits)
//
// Usage:  make bench_lc_weight && ./build/bench_lc_weight

#include "../src/lc_optimizer.h"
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

static const std::string BENCH_DIR = "/tmp/pbc_lc_weight_bench/";
static const int SHOTS = 512;
static const unsigned SEED = 42;

// ── Circuit generators ──────────────────────────────────────────────────────

static void generate_random_circuit(
        const std::string& dir, const std::string& name,
        int n_qubits, int n_gates,
        double t_prob, double cx_prob,
        std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qdist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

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
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream(dir + name + ".qasm") << qasm.str();
}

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

static void generate_toffoli_cascade(const std::string& dir,
                                     const std::string& name,
                                     int n) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
         << "qreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (int i = 0; i <= n - 3; ++i) {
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
    std::ofstream(dir + name + ".qasm") << qasm.str();
}

static void generate_t_layer_cake(const std::string& dir,
                                  const std::string& name,
                                  int n, int k) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
         << "qreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (int layer = 0; layer < k; ++layer) {
        for (int q = 0; q < n; ++q)
            qasm << "t q[" << q << "];\n";
        for (int q = 0; q < n - 1; ++q)
            qasm << "cx q[" << q << "],q[" << q+1 << "];\n";
    }
    for (int q = 0; q < n; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream(dir + name + ".qasm") << qasm.str();
}

// ── Benchmark row ───────────────────────────────────────────────────────────

struct WeightRow {
    std::string label;
    int n, t;
    bool is_sl;
    double w_orig, w_lc;
    double deg_before, deg_after;
    int lc_steps;
};

static WeightRow bench_one(const std::string& dir,
                           const std::string& name,
                           const std::string& label,
                           int greedy_order = 1) {
    QuCirc qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");

    WeightRow row;
    row.label = label;
    row.n     = msi.q_count;
    row.t     = msi.t_count;
    row.is_sl = build_computation_graph(msi).is_single_layer;

    if (msi.t_count == 0) {
        row.w_orig = row.w_lc = 0.0;
        row.deg_before = row.deg_after = 0.0;
        row.lc_steps = 0;
        return row;
    }

    O1Result o1 = run_o1_order(msi, SHOTS, /*dummy=*/true, greedy_order, SEED);
    LcResult lc = run_lc_o1(msi, SHOTS, /*dummy=*/true, greedy_order, SEED);

    row.w_orig     = o1.avg_magic_weight;
    row.w_lc       = lc.o1.avg_magic_weight;
    row.deg_before = lc.deg_before;
    row.deg_after  = lc.deg_after;
    row.lc_steps   = lc.lc_steps;
    return row;
}

// ── Printing ────────────────────────────────────────────────────────────────

static void print_header() {
    std::cout << std::left
              << std::setw(30) << "Circuit"
              << std::right
              << std::setw(3) << "n"
              << std::setw(5) << "t"
              << std::setw(4) << "SL"
              << std::setw(8) << "w_orig"
              << std::setw(8) << "w_lc"
              << std::setw(8) << "w_red%"
              << std::setw(8) << "deg_b"
              << std::setw(8) << "deg_a"
              << std::setw(8) << "d_red%"
              << std::setw(5) << "lc_s"
              << "\n";
    std::cout << std::string(95, '-') << "\n";
}

static void print_row(const WeightRow& r) {
    double w_red = (r.w_orig > 1e-9)
        ? 100.0 * (r.w_orig - r.w_lc) / r.w_orig : 0.0;
    double d_red = (r.deg_before > 1e-9)
        ? 100.0 * (r.deg_before - r.deg_after) / r.deg_before : 0.0;

    std::cout << std::left
              << std::setw(30) << r.label
              << std::right
              << std::setw(3) << r.n
              << std::setw(5) << r.t
              << std::setw(4) << (r.is_sl ? "Y" : "N")
              << std::setw(8) << std::fixed << std::setprecision(2) << r.w_orig
              << std::setw(8) << std::setprecision(2) << r.w_lc
              << std::setw(8) << std::setprecision(1) << w_red
              << std::setw(8) << std::setprecision(2) << r.deg_before
              << std::setw(8) << std::setprecision(2) << r.deg_after
              << std::setw(8) << std::setprecision(1) << d_red
              << std::setw(5) << r.lc_steps
              << "\n";
}

static void print_section(const std::string& title) {
    std::cout << "\n" << title << "\n"
              << std::string(title.size(), '=') << "\n";
    print_header();
}

// ── Accumulator for averaging over instances ─────────────────────────────────

struct Accumulator {
    std::string label;
    int n = 0, count = 0;
    double sum_t = 0, sum_w_orig = 0, sum_w_lc = 0;
    double sum_deg_b = 0, sum_deg_a = 0;
    int sum_lc_steps = 0;
    bool is_sl = true;

    void add(const WeightRow& r) {
        sum_t        += r.t;
        sum_w_orig   += r.w_orig;
        sum_w_lc     += r.w_lc;
        sum_deg_b    += r.deg_before;
        sum_deg_a    += r.deg_after;
        sum_lc_steps += r.lc_steps;
        if (!r.is_sl) is_sl = false;
        ++count;
    }

    WeightRow avg() const {
        WeightRow r;
        r.label      = label;
        r.n          = n;
        r.t          = static_cast<int>(sum_t / count + 0.5);
        r.is_sl      = is_sl;
        r.w_orig     = sum_w_orig / count;
        r.w_lc       = sum_w_lc / count;
        r.deg_before = sum_deg_b / count;
        r.deg_after  = sum_deg_a / count;
        r.lc_steps   = sum_lc_steps / count;
        return r;
    }
};

// ── Summary tracker ──────────────────────────────────────────────────────────

struct Summary {
    int improved = 0, same = 0, worse = 0, total = 0;
    double sum_w_red = 0.0;

    void add(const WeightRow& r) {
        if (r.t == 0) return;
        double w_red = (r.w_orig > 1e-9)
            ? (r.w_orig - r.w_lc) / r.w_orig : 0.0;
        if (r.w_lc < r.w_orig - 0.01)      ++improved;
        else if (r.w_lc > r.w_orig + 0.01)  ++worse;
        else                                 ++same;
        sum_w_red += w_red;
        ++total;
    }
};

// ── main ────────────────────────────────────────────────────────────────────

int main() {
    namespace fs = std::filesystem;
    fs::create_directories(BENCH_DIR);
    std::mt19937 rng(20250419);
    Summary summary;

    std::cout << "LC Weight Reduction Benchmark\n"
              << "=============================\n"
              << "Shots: " << SHOTS << " | Seed: " << SEED
              << " | Dummy mode | Greedy order: 1\n";

    // ── Section A: Named circuits ────────────────────────────────────────
    {
        struct NamedQasm { std::string name, label, qasm; };
        std::vector<NamedQasm> named = {
            { "toy1", "Toy1 (2q, 2T)",
              "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[2];\ncreg c[2];\n"
              "h q[0];\nt q[0];\nh q[0];\ncx q[0],q[1];\n"
              "t q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n" },
            { "toy2", "Toy2 (2q, 3T)",
              "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[2];\ncreg c[2];\n"
              "h q[0];\nt q[0];\nh q[0];\ncx q[0],q[1];\n"
              "t q[1];\nh q[1];\nt q[1];\nh q[1];\n"
              "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n" },
            { "toffoli", "Toffoli (3q, 7T)",
              "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
              "qreg q[3];\ncreg c[3];\n"
              "h q[2];\ncx q[1],q[2];\ntdg q[2];\ncx q[0],q[2];\n"
              "t q[2];\ncx q[1],q[2];\ntdg q[2];\ncx q[0],q[2];\n"
              "t q[1];\nt q[2];\nh q[2];\ncx q[0],q[1];\n"
              "t q[0];\ntdg q[1];\ncx q[0],q[1];\n"
              "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n"
              "measure q[2] -> c[2];\n" },
        };

        print_section("A. Named circuits");
        for (auto& nc : named) {
            std::ofstream(BENCH_DIR + nc.name + ".qasm") << nc.qasm;
            auto row = bench_one(BENCH_DIR, nc.name, nc.label);
            print_row(row);
            summary.add(row);
        }
    }

    // ── Section B: Single-layer random ───────────────────────────────────
    {
        print_section("B. Single-layer circuits (avg over 5 instances)");
        struct SLCfg { int n, pf; };
        std::vector<SLCfg> sl_cfgs = {
            {2, 10}, {3, 10}, {3, 20}, {4, 15}, {4, 25},
            {5, 15}, {5, 25}, {6, 20}, {6, 30},
        };
        for (auto& cfg : sl_cfgs) {
            Accumulator acc;
            acc.n = cfg.n;
            std::ostringstream lbl;
            lbl << "SL n=" << cfg.n << " pf=" << cfg.pf;
            acc.label = lbl.str();

            for (int inst = 0; inst < 5; ++inst) {
                std::string name = "sl_" + std::to_string(cfg.n) + "_"
                    + std::to_string(cfg.pf) + "_" + std::to_string(inst);
                generate_single_layer(BENCH_DIR, name, cfg.n, cfg.pf, cfg.pf, rng);
                auto row = bench_one(BENCH_DIR, name, "");
                if (row.t > 0) acc.add(row);
            }
            if (acc.count > 0) {
                auto avg = acc.avg();
                print_row(avg);
                summary.add(avg);
            }
        }
    }

    // ── Section C: Multi-layer random ────────────────────────────────────
    {
        print_section("C. Multi-layer circuits (avg over 5 instances)");
        struct MLCfg { int n, g; double tp, cp; };
        std::vector<MLCfg> ml_cfgs = {
            {2, 15, 0.3, 0.3}, {2, 20, 0.5, 0.2},
            {3, 25, 0.3, 0.3}, {3, 35, 0.5, 0.2},
            {4, 35, 0.3, 0.3}, {4, 45, 0.5, 0.2},
            {5, 45, 0.3, 0.3}, {5, 55, 0.5, 0.2},
            {6, 55, 0.3, 0.3}, {6, 65, 0.5, 0.2},
        };
        for (auto& cfg : ml_cfgs) {
            Accumulator acc;
            acc.n = cfg.n;
            std::ostringstream lbl;
            lbl << "ML n=" << cfg.n << " g=" << cfg.g
                << " T" << static_cast<int>(cfg.tp * 100) << "%";
            acc.label = lbl.str();

            for (int inst = 0; inst < 5; ++inst) {
                std::string name = "ml_" + std::to_string(cfg.n) + "_"
                    + std::to_string(cfg.g) + "_" + std::to_string(inst);
                generate_random_circuit(BENCH_DIR, name, cfg.n, cfg.g,
                                        cfg.tp, cfg.cp, rng);
                auto row = bench_one(BENCH_DIR, name, "");
                if (row.t > 0) acc.add(row);
            }
            if (acc.count > 0) {
                auto avg = acc.avg();
                print_row(avg);
                summary.add(avg);
            }
        }
    }

    // ── Section D: Structured circuits ───────────────────────────────────
    {
        print_section("D. Structured circuits");

        // Toffoli cascades.
        for (int n : {4, 5, 6, 7, 8}) {
            std::string name  = "toff_" + std::to_string(n);
            std::string label = "Toff cascade n=" + std::to_string(n);
            generate_toffoli_cascade(BENCH_DIR, name, n);
            auto row = bench_one(BENCH_DIR, name, label);
            print_row(row);
            summary.add(row);
        }

        // T-layer cakes.
        for (auto [n, k] : std::vector<std::pair<int,int>>{
                {3,3},{4,3},{4,5},{5,4},{5,6},{6,4}}) {
            std::string name  = "cake_" + std::to_string(n) + "_" + std::to_string(k);
            std::string label = "T-cake n=" + std::to_string(n)
                              + " k=" + std::to_string(k);
            generate_t_layer_cake(BENCH_DIR, name, n, k);
            auto row = bench_one(BENCH_DIR, name, label);
            print_row(row);
            summary.add(row);
        }
    }

    // ── Section E: Greedy interaction ────────────────────────────────────
    {
        std::cout << "\nE. Greedy interaction (no-greedy vs greedy=1, with/without LC)\n"
                  << "==============================================================\n";
        std::cout << std::left << std::setw(26) << "Circuit"
                  << std::right
                  << std::setw(5) << "t"
                  << std::setw(9) << "w_ng"
                  << std::setw(9) << "w_ng_lc"
                  << std::setw(9) << "red_ng%"
                  << std::setw(9) << "w_g1"
                  << std::setw(9) << "w_g1_lc"
                  << std::setw(9) << "red_g1%"
                  << "\n";
        std::cout << std::string(85, '-') << "\n";

        struct GCfg { int n, pf_or_g; bool is_sl; double tp, cp; std::string label; };
        std::vector<GCfg> gcfgs = {
            {3, 15, true,  0, 0,     "SL 3q pf=15"},
            {4, 20, true,  0, 0,     "SL 4q pf=20"},
            {5, 20, true,  0, 0,     "SL 5q pf=20"},
            {3, 30, false, 0.4, 0.3, "ML 3q/30g"},
            {4, 40, false, 0.4, 0.3, "ML 4q/40g"},
            {5, 50, false, 0.4, 0.3, "ML 5q/50g"},
        };

        for (auto& cfg : gcfgs) {
            std::string name;
            if (cfg.is_sl) {
                name = "gi_sl_" + std::to_string(cfg.n);
                generate_single_layer(BENCH_DIR, name, cfg.n,
                                      cfg.pf_or_g, cfg.pf_or_g, rng);
            } else {
                name = "gi_ml_" + std::to_string(cfg.n);
                generate_random_circuit(BENCH_DIR, name, cfg.n, cfg.pf_or_g,
                                        cfg.tp, cfg.cp, rng);
            }

            QuCirc qc(BENCH_DIR, name);
            MsiResult msi = qc.msi_circuit("", "");
            if (msi.t_count == 0) continue;

            O1Result o1_ng = run_o1_order(msi, SHOTS, true, 0, SEED);
            LcResult lc_ng = run_lc_o1(msi, SHOTS, true, 0, SEED);
            O1Result o1_g1 = run_o1_order(msi, SHOTS, true, 1, SEED);
            LcResult lc_g1 = run_lc_o1(msi, SHOTS, true, 1, SEED);

            double red_ng = (o1_ng.avg_magic_weight > 1e-9)
                ? 100.0 * (o1_ng.avg_magic_weight - lc_ng.o1.avg_magic_weight)
                        / o1_ng.avg_magic_weight : 0.0;
            double red_g1 = (o1_g1.avg_magic_weight > 1e-9)
                ? 100.0 * (o1_g1.avg_magic_weight - lc_g1.o1.avg_magic_weight)
                        / o1_g1.avg_magic_weight : 0.0;

            std::cout << std::left << std::setw(26) << cfg.label
                      << std::right << std::fixed
                      << std::setw(5) << msi.t_count
                      << std::setw(9) << std::setprecision(2) << o1_ng.avg_magic_weight
                      << std::setw(9) << std::setprecision(2) << lc_ng.o1.avg_magic_weight
                      << std::setw(9) << std::setprecision(1) << red_ng
                      << std::setw(9) << std::setprecision(2) << o1_g1.avg_magic_weight
                      << std::setw(9) << std::setprecision(2) << lc_g1.o1.avg_magic_weight
                      << std::setw(9) << std::setprecision(1) << red_g1
                      << "\n";
        }
    }

    // ── Section F: Per-step weight profile ───────────────────────────────
    {
        std::cout << "\nF. Per-step weight profile (selected multi-layer circuits)\n"
                  << "==========================================================\n";

        struct PCfg { int n, g; double tp, cp; std::string label; };
        std::vector<PCfg> pcfgs = {
            {3, 30, 0.4, 0.3, "ML 3q/30g"},
            {4, 40, 0.4, 0.3, "ML 4q/40g"},
            {5, 50, 0.4, 0.3, "ML 5q/50g"},
        };

        for (auto& cfg : pcfgs) {
            std::string name = "ps_" + std::to_string(cfg.n) + "_"
                             + std::to_string(cfg.g);
            generate_random_circuit(BENCH_DIR, name, cfg.n, cfg.g,
                                    cfg.tp, cfg.cp, rng);

            QuCirc qc(BENCH_DIR, name);
            MsiResult msi = qc.msi_circuit("", "");
            if (msi.t_count == 0) continue;

            O1Result o1 = run_o1_order(msi, SHOTS, true, 1, SEED);
            LcResult lc = run_lc_o1(msi, SHOTS, true, 1, SEED);

            std::cout << "\n  " << cfg.label
                      << " (n=" << msi.q_count << ", t=" << msi.t_count
                      << ", lc_steps=" << lc.lc_steps << ")\n";
            std::cout << "  " << std::setw(6) << "step"
                      << std::setw(10) << "w_orig"
                      << std::setw(10) << "w_lc"
                      << std::setw(10) << "diff"
                      << std::setw(10) << "bound"
                      << "\n";
            std::cout << "  " << std::string(46, '-') << "\n";

            int t = msi.t_count;
            for (int k = 0; k < t; ++k) {
                double wo = o1.avg_weight_by_step[k];
                double wl = lc.o1.avg_weight_by_step[k];
                std::cout << "  " << std::setw(6) << k
                          << std::setw(10) << std::fixed << std::setprecision(2) << wo
                          << std::setw(10) << std::setprecision(2) << wl
                          << std::setw(10) << std::setprecision(2) << (wo - wl)
                          << std::setw(10) << (k + 1)
                          << "\n";
            }
        }
    }

    // ── Summary ──────────────────────────────────────────────────────────
    {
        std::cout << "\n\nSummary (Sections A-D, greedy=1)\n"
                  << "================================\n"
                  << "Circuit configs:     " << summary.total << "\n"
                  << "  Improved (LC < orig): " << summary.improved << " ("
                  << std::fixed << std::setprecision(0)
                  << 100.0 * summary.improved / std::max(summary.total, 1)
                  << "%)\n"
                  << "  Same:                 " << summary.same << "\n"
                  << "  Worse (LC > orig):    " << summary.worse << "\n"
                  << "Avg weight reduction:   "
                  << std::setprecision(1)
                  << 100.0 * summary.sum_w_red / std::max(summary.total, 1)
                  << "%\n\n"
                  << "Parameters: " << SHOTS << " shots, seed " << SEED
                  << ", LC greedy (1-vertex, max 1000 iter)\n";
    }

    fs::remove_all(BENCH_DIR);
    return 0;
}
