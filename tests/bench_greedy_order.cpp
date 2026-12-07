// bench_greedy_order.cpp — Effect of greedy order parameter on compilation quality
// and per-shot cost for random circuits with ~50 T gates.
// [OPT FORK]
//
// For each circuit configuration, sweeps greedy order from 0 (no greedy) through
// increasing orders, reporting:
//   - average Pauli weight of measured operators
//   - number of quantum measurements per shot
//   - per-shot wall time
//   - total wall time

#include "../src/pbc_compiler.h"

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

static const std::string BENCH_DIR = "/tmp/pbc_greedy_order_bench/";

// Generate a random Clifford+T circuit.  Returns actual T-count.
static int generate_random_circuit(
        const std::string& dir, const std::string& name,
        int n_qubits, int n_gates,
        double t_prob, double cx_prob,
        std::mt19937& rng) {

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int> qubit_dist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\n";
    qasm << "include \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\n";
    qasm << "creg c[" << n_qubits << "];\n";

    int t_count = 0;
    for (int g = 0; g < n_gates; ++g) {
        if (n_qubits >= 2 && unit(rng) < cx_prob) {
            int ctrl = qubit_dist(rng);
            int tgt = qubit_dist(rng);
            while (tgt == ctrl) tgt = qubit_dist(rng);
            qasm << "cx q[" << ctrl << "],q[" << tgt << "];\n";
        } else {
            int q = qubit_dist(rng);
            double r = unit(rng);
            if (r < t_prob) {
                if (unit(rng) < 0.5) qasm << "t q[" << q << "];\n";
                else qasm << "tdg q[" << q << "];\n";
                ++t_count;
            } else if (r < t_prob + (1.0 - t_prob) / 2.0) {
                qasm << "h q[" << q << "];\n";
            } else {
                qasm << "s q[" << q << "];\n";
            }
        }
    }

    if (t_count == 0) {
        int q = qubit_dist(rng);
        qasm << "h q[" << q << "];\n";
        qasm << "t q[" << q << "];\n";
        qasm << "h q[" << q << "];\n";
        t_count = 1;
    }

    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
    out.close();
    return t_count;
}

static void cleanup_dir(const std::string& dir) {
    std::filesystem::remove_all(dir + "output");
    for (auto& p : std::filesystem::directory_iterator(dir)) {
        std::string fn = p.path().filename().string();
        if (fn.find("MSI") != std::string::npos ||
            fn.find("Out_") != std::string::npos ||
            fn.find("Res_") != std::string::npos)
            std::filesystem::remove(p.path());
    }
}

struct TimedResult {
    PbcResult result;
    double wall_ms;
};

static TimedResult timed_run_pbc(const std::string& dir, const std::string& circ,
                                  int shots, int go, unsigned seed, int threads = 1) {
    auto t0 = std::chrono::steady_clock::now();
    PbcResult r = run_pbc(dir, circ, "MSI_bench", "Out_bench", "Res_bench",
                          shots, 0, true, go, seed, threads);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {r, ms};
}

int main() {
    std::cout << std::fixed;

    const int SHOTS = 128;
    const unsigned SEED = 99999;
    const int N_CIRCUITS = 5;

    // Greedy orders to test
    std::vector<int> orders = {-1, 1, 2, 3, 4, 5};

    struct Config {
        int n_qubits;
        int n_gates;
        double t_prob;
        double cx_prob;
        std::string label;
    };

    // All target ~50 T gates, various qubit counts
    Config configs[] = {
        { 5, 200, 0.45, 0.25, " 5q"},
        { 8, 200, 0.45, 0.25, " 8q"},
        {10, 200, 0.45, 0.25, "10q"},
        {15, 200, 0.45, 0.25, "15q"},
        {20, 200, 0.45, 0.25, "20q"},
    };

    std::cout << "================================================================\n";
    std::cout << " GREEDY ORDER SWEEP — RANDOM CIRCUITS ~50 T GATES (DUMMY MODE)\n";
    std::cout << "================================================================\n";
    std::cout << "Shots per circuit: " << SHOTS
              << ", averaged over " << N_CIRCUITS << " circuits per config\n";
    std::cout << "Orders tested: ";
    for (int o : orders)
        std::cout << (o < 0 ? "none" : std::to_string(o)) << " ";
    std::cout << "\n\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: Full table — order vs quality and cost
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 1: Greedy order effect on weight, measurements, and time\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    for (auto& cfg : configs) {
        std::cout << "--- " << cfg.label << " (n_gates=" << cfg.n_gates << ") ---\n\n";

        std::cout << std::left << std::setw(8) << "order"
                  << std::right
                  << std::setw(7) << "avg_t"
                  << std::setw(7) << "mmts"
                  << std::setw(10) << "avg_wt"
                  << std::setw(12) << "us/shot"
                  << std::setw(12) << "us/mmt"
                  << std::setw(12) << "total_ms"
                  << "\n";
        std::cout << std::string(68, '-') << "\n";

        // Generate circuits once, reuse across orders
        std::vector<std::string> circ_names;
        std::vector<int> t_counts;
        std::mt19937 gen_rng(SEED);

        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::string name = "circ_" + std::to_string(c);
            circ_names.push_back(name);
            int tc = generate_random_circuit(BENCH_DIR, name,
                cfg.n_qubits, cfg.n_gates, cfg.t_prob, cfg.cx_prob, gen_rng);
            t_counts.push_back(tc);
        }

        for (int go : orders) {
            double sum_t = 0, sum_mmts = 0, sum_wt = 0;
            double sum_us = 0, sum_total = 0;

            for (int c = 0; c < N_CIRCUITS; ++c) {
                cleanup_dir(BENCH_DIR);
                auto [res, ms] = timed_run_pbc(BENCH_DIR, circ_names[c],
                                                SHOTS, go, SEED + c, 1);
                sum_t += res.t_count;
                sum_mmts += res.num_measured;
                sum_wt += res.avg_magic_weight;
                sum_us += (ms * 1000.0) / SHOTS;
                sum_total += ms;
            }

            double avg_t = sum_t / N_CIRCUITS;
            double avg_mmts = sum_mmts / N_CIRCUITS;
            double avg_wt = sum_wt / N_CIRCUITS;
            double avg_us = sum_us / N_CIRCUITS;
            double avg_total = sum_total / N_CIRCUITS;
            double us_mmt = (avg_mmts > 0) ? (avg_us * SHOTS / avg_mmts / SHOTS) : 0;
            // Simpler: us per measurement = total_us / (mmts * shots) * shots = avg_us / avg_mmts
            us_mmt = (avg_mmts > 0) ? avg_us / avg_mmts : 0;

            std::string olabel = (go < 0) ? "none" : std::to_string(go);
            std::cout << std::left << std::setw(8) << olabel
                      << std::right
                      << std::setw(7) << std::setprecision(1) << avg_t
                      << std::setw(7) << std::setprecision(1) << avg_mmts
                      << std::setw(10) << std::setprecision(2) << avg_wt
                      << std::setw(12) << std::setprecision(1) << avg_us
                      << std::setw(12) << std::setprecision(2) << us_mmt
                      << std::setw(12) << std::setprecision(1) << avg_total
                      << "\n";
        }
        std::cout << "\n";

        // Clean up circuit files
        for (auto& name : circ_names) {
            std::filesystem::remove(BENCH_DIR + name + ".qasm");
        }
        cleanup_dir(BENCH_DIR);
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: Greedy compilation overhead (time for greedy only)
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 2: Greedy overhead ratio vs no-greedy baseline\n";
    std::cout << "   Shows how much slower each order is relative to no greedy.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(8) << "Config";
    for (int go : orders) {
        std::string olabel = (go < 0) ? "none" : ("go=" + std::to_string(go));
        std::cout << std::right << std::setw(10) << olabel;
    }
    std::cout << "\n" << std::string(8 + 10 * (int)orders.size(), '-') << "\n";

    for (auto& cfg : configs) {
        std::mt19937 gen_rng(SEED);
        std::vector<std::string> circ_names;

        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::string name = "circ2_" + std::to_string(c);
            circ_names.push_back(name);
            generate_random_circuit(BENCH_DIR, name,
                cfg.n_qubits, cfg.n_gates, cfg.t_prob, cfg.cx_prob, gen_rng);
        }

        std::cout << std::left << std::setw(8) << cfg.label;

        double baseline_us = 0;
        for (int go : orders) {
            double sum_us = 0;
            for (int c = 0; c < N_CIRCUITS; ++c) {
                cleanup_dir(BENCH_DIR);
                auto [res, ms] = timed_run_pbc(BENCH_DIR, circ_names[c],
                                                SHOTS, go, SEED + c, 1);
                sum_us += (ms * 1000.0) / SHOTS;
            }
            double avg_us = sum_us / N_CIRCUITS;

            if (go < 0) {
                baseline_us = avg_us;
                std::cout << std::right << std::setw(10) << "1.00x";
            } else {
                double ratio = (baseline_us > 0) ? avg_us / baseline_us : 0;
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(2) << ratio << "x";
                std::cout << std::right << std::setw(10) << ss.str();
            }
        }
        std::cout << "\n";

        for (auto& name : circ_names) {
            std::filesystem::remove(BENCH_DIR + name + ".qasm");
        }
        cleanup_dir(BENCH_DIR);
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: Weight reduction by order
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 3: Average magic weight by greedy order\n";
    std::cout << "   Shows diminishing returns in weight reduction.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(8) << "Config";
    for (int go : orders) {
        std::string olabel = (go < 0) ? "none" : ("go=" + std::to_string(go));
        std::cout << std::right << std::setw(10) << olabel;
    }
    std::cout << "\n" << std::string(8 + 10 * (int)orders.size(), '-') << "\n";

    for (auto& cfg : configs) {
        std::mt19937 gen_rng(SEED);
        std::vector<std::string> circ_names;

        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::string name = "circ3_" + std::to_string(c);
            circ_names.push_back(name);
            generate_random_circuit(BENCH_DIR, name,
                cfg.n_qubits, cfg.n_gates, cfg.t_prob, cfg.cx_prob, gen_rng);
        }

        std::cout << std::left << std::setw(8) << cfg.label;

        for (int go : orders) {
            double sum_wt = 0;
            for (int c = 0; c < N_CIRCUITS; ++c) {
                cleanup_dir(BENCH_DIR);
                auto [res, ms] = timed_run_pbc(BENCH_DIR, circ_names[c],
                                                SHOTS, go, SEED + c, 1);
                sum_wt += res.avg_magic_weight;
            }
            double avg_wt = sum_wt / N_CIRCUITS;
            std::cout << std::right << std::setw(10) << std::setprecision(2) << avg_wt;
        }
        std::cout << "\n";

        for (auto& name : circ_names) {
            std::filesystem::remove(BENCH_DIR + name + ".qasm");
        }
        cleanup_dir(BENCH_DIR);
    }

    std::cout << "\n================================================================\n";
    std::cout << " GREEDY ORDER BENCHMARK COMPLETE\n";
    std::cout << "================================================================\n";

    std::filesystem::remove_all(BENCH_DIR);
    return 0;
}
