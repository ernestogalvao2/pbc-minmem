// bench_hybrid_vq.cpp — Benchmark: hybrid PBC on random circuits,
// varying the number of virtual qubits.
//
// For each random circuit, we:
//   1. Compute exact P(qubit 0 = 1) via direct statevector simulation
//   2. Run hybrid_pbc with vq = 1, 2, ..., t-1
//   3. Report: vq, samples, l1_norm, P_est, P_exact, error, time
//
// Build:  make bench_hybrid_vq
// Run:    ./build/bench_hybrid_vq

#include "../src/pbc_compiler.h"
#include "../src/statevector.h"
#include "../src/qasm_parser.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const std::string WORK_DIR = "/tmp/pbc_hybrid_bench/";

// ============================================================
// Random circuit generator (single measurement on qubit 0)
// ============================================================

struct CircuitInfo {
    std::string name;
    int n_qubits;
    int t_count;
};

// Generate a random Clifford+T circuit with exactly target_t T/Tdg gates
// and a single measurement on qubit 0.
static CircuitInfo generate_hybrid_circuit(
        int n_qubits,
        int target_t,
        int n_clifford_gates,
        std::mt19937& rng) {

    std::uniform_int_distribution<int> qubit_dist(0, n_qubits - 1);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    // Build gate list: n_clifford_gates Clifford gates + target_t T/Tdg gates
    // We'll place them in random order.
    struct Gate { std::string op; int q1; int q2; };
    std::vector<Gate> gates;

    // Generate Clifford gates
    for (int i = 0; i < n_clifford_gates; ++i) {
        double r = unit(rng);
        if (n_qubits >= 2 && r < 0.35) {
            // CX
            int ctrl = qubit_dist(rng);
            int tgt = qubit_dist(rng);
            while (tgt == ctrl) tgt = qubit_dist(rng);
            gates.push_back({"cx", ctrl, tgt});
        } else if (r < 0.7) {
            gates.push_back({"h", qubit_dist(rng), -1});
        } else {
            gates.push_back({"s", qubit_dist(rng), -1});
        }
    }

    // Generate T/Tdg gates
    for (int i = 0; i < target_t; ++i) {
        int q = qubit_dist(rng);
        if (unit(rng) < 0.5)
            gates.push_back({"t", q, -1});
        else
            gates.push_back({"tdg", q, -1});
    }

    // Shuffle all gates
    std::shuffle(gates.begin(), gates.end(), rng);

    // Ensure we start and end with H on qubit 0 (to get non-trivial distribution)
    gates.insert(gates.begin(), {"h", 0, -1});
    gates.push_back({"h", 0, -1});

    // Write QASM
    std::string name = "hyb_" + std::to_string(n_qubits) + "q_" +
                        std::to_string(target_t) + "t_" +
                        std::to_string(rng());

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\n";
    qasm << "include \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\n";
    qasm << "creg c[1];\n";  // Single classical bit for single measurement

    for (const auto& g : gates) {
        if (g.op == "cx")
            qasm << "cx q[" << g.q1 << "],q[" << g.q2 << "];\n";
        else
            qasm << g.op << " q[" << g.q1 << "];\n";
    }

    // Single measurement on qubit 0
    qasm << "measure q[0] -> c[0];\n";

    fs::create_directories(WORK_DIR);
    std::ofstream out(WORK_DIR + name + ".qasm");
    out << qasm.str();
    out.close();

    return {name, n_qubits, target_t};
}

// ============================================================
// Exact simulation: P(qubit 0 = 1)
// ============================================================

// Parse and simulate the original QASM to get exact P(q0=1).
static double exact_p1(const std::string& dir, const std::string& name) {
    // Read QASM file
    std::ifstream in(dir + name + ".qasm");
    std::string line;
    std::vector<std::string> lines;
    while (std::getline(in, line)) lines.push_back(line);
    in.close();

    // Find qubit count
    int q_count = 0;
    for (const auto& l : lines) {
        if (l.compare(0, 5, "qreg ") == 0) {
            auto lb = l.find('[');
            auto rb = l.find(']');
            q_count = std::stoi(l.substr(lb + 1, rb - lb - 1));
            break;
        }
    }

    // Helpers
    auto starts_with = [](const std::string& s, const std::string& p) {
        return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
    };
    auto extract_q = [](const std::string& l) {
        auto lb = l.find('[');
        auto rb = l.find(']', lb);
        return std::stoi(l.substr(lb + 1, rb - lb - 1));
    };
    auto extract_cx = [](const std::string& l) -> std::pair<int,int> {
        auto lb1 = l.find('[');
        auto rb1 = l.find(']', lb1);
        int q1 = std::stoi(l.substr(lb1 + 1, rb1 - lb1 - 1));
        auto lb2 = l.find('[', rb1);
        auto rb2 = l.find(']', lb2);
        int q2 = std::stoi(l.substr(lb2 + 1, rb2 - lb2 - 1));
        return {q1, q2};
    };

    Statevector sv(q_count);
    for (const auto& l : lines) {
        if (starts_with(l, "h ")) sv.h(extract_q(l));
        else if (starts_with(l, "t ") && !starts_with(l, "tdg ")) sv.t(extract_q(l));
        else if (starts_with(l, "tdg ")) sv.tdg(extract_q(l));
        else if (starts_with(l, "s ")) sv.s(extract_q(l));
        else if (starts_with(l, "x ")) sv.x(extract_q(l));
        else if (starts_with(l, "cx ")) {
            auto [c, t] = extract_cx(l);
            sv.cx(c, t);
        }
    }

    // P(q0=1) = sum |a_i|^2 for all i with bit 0 set
    double p1 = 0.0;
    int dim = 1 << q_count;
    for (int i = 0; i < dim; ++i) {
        if (i & 1) p1 += std::norm(sv.amps[i]);
    }
    return p1;
}

// ============================================================
// Cleanup
// ============================================================

static void cleanup_output(const std::string& dir) {
    fs::remove_all(dir + "output");
    // Remove MSI/Resources files
    for (auto& entry : fs::directory_iterator(dir)) {
        std::string fn = entry.path().filename().string();
        if (fn.find("MSI_hyb") != std::string::npos)
            fs::remove(entry.path());
    }
}

// ============================================================
// Main benchmark
// ============================================================

int main() {
    std::cout << std::fixed << std::setprecision(4);

    const double PRECISION = 0.1;
    const double CONFIDENCE = 0.99;
    const int GREEDY_ORDER = 1;
    const unsigned MASTER_SEED = 77777;

    // Circuit families: {n_qubits, target_t, n_clifford_gates, n_circuits}
    struct Family {
        int n_qubits;
        int target_t;
        int n_clifford;
        int n_circuits;
        std::string label;
    };

    std::vector<Family> families = {
        {3,  6, 12, 5, "3q/6T"},
        {4,  8, 16, 5, "4q/8T"},
        {5, 10, 20, 5, "5q/10T"},
        {3, 12, 20, 3, "3q/12T"},
        {4, 14, 24, 3, "4q/14T"},
    };

    std::mt19937 master_rng(MASTER_SEED);

    std::cout << "================================================================\n";
    std::cout << " Hybrid PBC Benchmark: varying virtual qubits\n";
    std::cout << "================================================================\n";
    std::cout << " Precision: " << PRECISION
              << "  Confidence: " << CONFIDENCE
              << "  Greedy order: " << GREEDY_ORDER << "\n";
    std::cout << " Hoeffding samples: N = ceil(log(2/delta)/2 * 2^vq / eps^2)\n";
    std::cout << "================================================================\n\n";

    // Accumulate results for LaTeX table
    struct Row {
        std::string family;
        int vq;
        int samples;
        double l1_norm;
        double p_est_avg;
        double p_exact_avg;
        double abs_err_avg;
        double time_ms_avg;
        int n_circuits;
    };
    std::vector<Row> table_rows;

    for (const auto& fam : families) {
        std::cout << "--------------------------------------------------------------\n";
        std::cout << " Family: " << fam.label
                  << " (" << fam.n_circuits << " random circuits)\n";
        std::cout << "--------------------------------------------------------------\n";

        // Generate circuits
        std::vector<CircuitInfo> circuits;
        for (int i = 0; i < fam.n_circuits; ++i) {
            circuits.push_back(generate_hybrid_circuit(
                fam.n_qubits, fam.target_t, fam.n_clifford, master_rng));
        }

        // Compute exact probabilities
        std::vector<double> exact_probs;
        for (const auto& circ : circuits) {
            exact_probs.push_back(exact_p1(WORK_DIR, circ.name));
        }

        std::cout << "  Exact P(q0=1) for each circuit: ";
        for (double p : exact_probs)
            std::cout << p << " ";
        std::cout << "\n\n";

        // Header
        std::cout << "  vq | samples |  l1_norm |  P_est  |  P_exact | |error| |  time(ms)\n";
        std::cout << "  ---|---------|----------|---------|----------|--------|----------\n";

        int max_vq = fam.target_t - 1;

        for (int vq = 1; vq <= max_vq; ++vq) {
            double sum_p_est = 0, sum_p_exact = 0, sum_err = 0, sum_time = 0;
            int n_ok = 0;
            int samples = 0;
            double l1 = 0;

            for (int i = 0; i < (int)circuits.size(); ++i) {
                unsigned seed = master_rng();

                auto t0 = std::chrono::steady_clock::now();
                HybridPbcResult res = hybrid_pbc(
                    WORK_DIR,
                    circuits[i].name,
                    "MSI_hyb",
                    "Res_hyb",
                    GREEDY_ORDER,
                    vq,
                    PRECISION,
                    CONFIDENCE,
                    seed);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                cleanup_output(WORK_DIR);

                samples = res.nr_samples;
                l1 = res.l1_norm;
                sum_p_est += res.probability;
                sum_p_exact += exact_probs[i];
                sum_err += std::abs(res.probability - exact_probs[i]);
                sum_time += ms;
                ++n_ok;
            }

            if (n_ok > 0) {
                Row row;
                row.family = fam.label;
                row.vq = vq;
                row.samples = samples;
                row.l1_norm = l1;
                row.p_est_avg = sum_p_est / n_ok;
                row.p_exact_avg = sum_p_exact / n_ok;
                row.abs_err_avg = sum_err / n_ok;
                row.time_ms_avg = sum_time / n_ok;
                row.n_circuits = n_ok;
                table_rows.push_back(row);

                std::cout << "  " << std::setw(2) << vq
                          << "  | " << std::setw(7) << samples
                          << " | " << std::setw(8) << std::setprecision(3) << l1
                          << " | " << std::setw(7) << std::setprecision(4) << row.p_est_avg
                          << " | " << std::setw(8) << row.p_exact_avg
                          << " | " << std::setw(6) << std::setprecision(4) << row.abs_err_avg
                          << " | " << std::setw(9) << std::setprecision(1) << row.time_ms_avg
                          << "\n";
            }
        }
        std::cout << "\n";
    }

    // Print LaTeX table
    std::cout << "\n================================================================\n";
    std::cout << " LaTeX table data\n";
    std::cout << "================================================================\n\n";

    std::string prev_family;
    for (const auto& r : table_rows) {
        if (r.family != prev_family) {
            if (!prev_family.empty()) std::cout << "\\midrule\n";
            std::cout << "% " << r.family << " (avg over " << r.n_circuits << " circuits)\n";
            prev_family = r.family;
        }
        std::cout << std::setprecision(4)
                  << r.vq << " & "
                  << std::setprecision(3) << r.l1_norm << " & "
                  << r.samples << " & "
                  << std::setprecision(4) << r.p_est_avg << " & "
                  << r.p_exact_avg << " & "
                  << r.abs_err_avg << " & "
                  << std::setprecision(1) << r.time_ms_avg << " \\\\\n";
    }

    // Cleanup
    fs::remove_all(WORK_DIR);

    std::cout << "\n================================================================\n";
    std::cout << " BENCHMARK COMPLETE\n";
    std::cout << "================================================================\n";

    return 0;
}
