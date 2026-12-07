// bench_t_opt.cpp — T-count reduction effectiveness on large random circuits.
// [OPT FORK]
//
// Generates random Clifford+T circuits on 50 qubits with varying initial
// T-counts (50, 100, 200, 1000) and measures how many T/Tdg gates the
// single-pass phase-accumulator optimizer removes.
// No PBC compilation is performed — only the T-opt pass.

#include "../src/t_opt.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Generate a random Clifford+T circuit as a vector<string> (gate list format
// expected by optimize_t_count: "qreg q_stab[N]", then gate lines).
// Returns the raw T-count.
static int generate_circuit(
        int n_qubits, int target_t,
        double cx_prob,       // probability of CX vs single-qubit gate
        double h_frac,        // fraction of non-T single-qubit gates that are H (rest S)
        std::mt19937& rng,
        std::vector<std::string>& circuit) {

    circuit.clear();
    circuit.push_back("qreg q_stab[" + std::to_string(n_qubits) + "];");
    circuit.push_back("creg c_stab[" + std::to_string(n_qubits) + "];");

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int> qubit(0, n_qubits - 1);

    int t_count = 0;

    // Strategy: emit gates until we hit the target T-count.
    // Between T gates, insert some Clifford gates to create realistic structure.
    // The ratio of Clifford-to-T gates controls circuit density.
    int cliffords_per_t = 5;  // average Clifford gates between T gates

    while (t_count < target_t) {
        // Insert some Clifford gates
        int n_cliff = std::max(1, (int)(cliffords_per_t * (0.5 + unit(rng))));
        for (int i = 0; i < n_cliff; ++i) {
            if (n_qubits >= 2 && unit(rng) < cx_prob) {
                int c = qubit(rng), t = qubit(rng);
                while (t == c) t = qubit(rng);
                circuit.push_back("cx q_stab[" + std::to_string(c) +
                                  "],q_stab[" + std::to_string(t) + "];");
            } else if (unit(rng) < h_frac) {
                int q = qubit(rng);
                circuit.push_back("h q_stab[" + std::to_string(q) + "];");
            } else {
                int q = qubit(rng);
                circuit.push_back("s q_stab[" + std::to_string(q) + "];");
            }
        }

        // Insert a T or Tdg gate
        int q = qubit(rng);
        if (unit(rng) < 0.5)
            circuit.push_back("t q_stab[" + std::to_string(q) + "];");
        else
            circuit.push_back("tdg q_stab[" + std::to_string(q) + "];");
        ++t_count;
    }

    // Measurements
    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("measure q_stab[" + std::to_string(q) +
                          "] -> c_stab[" + std::to_string(q) + "];");

    return t_count;
}

struct TOptResult {
    int t_before;
    int t_after;
    int removed;
    double time_us;
    int total_gates;  // total gate lines (excluding qreg/creg/measure)
};

static TOptResult run_t_opt(std::vector<std::string> circuit, int t_count) {
    int t_before = t_count;
    int total = 0;
    for (const auto& line : circuit) {
        if (line.find("qreg") == std::string::npos &&
            line.find("creg") == std::string::npos &&
            line.find("measure") == std::string::npos)
            ++total;
    }

    auto t0 = std::chrono::steady_clock::now();
    int removed = optimize_t_count(circuit, t_count);
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    return {t_before, t_count, removed, us, total};
}

int main() {
    std::cout << std::fixed;

    const int N_QUBITS = 50;
    const int N_CIRCUITS = 20;
    const unsigned SEED = 12345;

    std::vector<int> target_ts = {50, 100, 200, 1000};

    std::cout << "================================================================\n";
    std::cout << " T-COUNT REDUCTION — LARGE RANDOM CIRCUITS (" << N_QUBITS << " QUBITS)\n";
    std::cout << "================================================================\n";
    std::cout << "Circuits per config: " << N_CIRCUITS << "\n\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: Default structure (CX prob=0.3, H frac=0.5)
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 1: Default circuit structure\n";
    std::cout << "   CX prob=0.30, H/(H+S) frac=0.50, ~5 Cliffords per T gate\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(10) << "target_t"
              << std::right
              << std::setw(10) << "t_before"
              << std::setw(10) << "t_after"
              << std::setw(10) << "removed"
              << std::setw(10) << "% red"
              << std::setw(12) << "gates"
              << std::setw(12) << "time_us"
              << "\n";
    std::cout << std::string(74, '-') << "\n";

    for (int target_t : target_ts) {
        double sum_before = 0, sum_after = 0, sum_removed = 0;
        double sum_gates = 0, sum_us = 0;

        std::mt19937 rng(SEED);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            int tc = generate_circuit(N_QUBITS, target_t, 0.30, 0.50, rng, circuit);
            auto r = run_t_opt(std::move(circuit), tc);
            sum_before += r.t_before;
            sum_after += r.t_after;
            sum_removed += r.removed;
            sum_gates += r.total_gates;
            sum_us += r.time_us;
        }

        double avg_before = sum_before / N_CIRCUITS;
        double avg_after = sum_after / N_CIRCUITS;
        double avg_removed = sum_removed / N_CIRCUITS;
        double pct = 100.0 * avg_removed / avg_before;
        double avg_gates = sum_gates / N_CIRCUITS;
        double avg_us = sum_us / N_CIRCUITS;

        std::cout << std::left << std::setw(10) << target_t
                  << std::right
                  << std::setw(10) << std::setprecision(1) << avg_before
                  << std::setw(10) << std::setprecision(1) << avg_after
                  << std::setw(10) << std::setprecision(1) << avg_removed
                  << std::setw(9) << std::setprecision(1) << pct << "%"
                  << std::setw(12) << std::setprecision(0) << avg_gates
                  << std::setw(12) << std::setprecision(1) << avg_us
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: Vary H density (more H = more flush barriers)
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 2: Effect of H-gate density (200 T gates)\n";
    std::cout << "   H gates block T-commutation; more H = fewer reductions.\n";
    std::cout << "   H frac = fraction of non-CX, non-T gates that are H (rest S).\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<double> h_fracs = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};

    std::cout << std::left << std::setw(10) << "H_frac"
              << std::right
              << std::setw(10) << "t_before"
              << std::setw(10) << "t_after"
              << std::setw(10) << "removed"
              << std::setw(10) << "% red"
              << "\n";
    std::cout << std::string(50, '-') << "\n";

    for (double hf : h_fracs) {
        double sum_before = 0, sum_after = 0, sum_removed = 0;
        std::mt19937 rng(SEED + 1000);

        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            int tc = generate_circuit(N_QUBITS, 200, 0.30, hf, rng, circuit);
            auto r = run_t_opt(std::move(circuit), tc);
            sum_before += r.t_before;
            sum_after += r.t_after;
            sum_removed += r.removed;
        }

        double avg_before = sum_before / N_CIRCUITS;
        double avg_after = sum_after / N_CIRCUITS;
        double avg_removed = sum_removed / N_CIRCUITS;
        double pct = 100.0 * avg_removed / avg_before;

        std::cout << std::left << std::setw(10) << std::setprecision(1) << hf
                  << std::right
                  << std::setw(10) << std::setprecision(1) << avg_before
                  << std::setw(10) << std::setprecision(1) << avg_after
                  << std::setw(10) << std::setprecision(1) << avg_removed
                  << std::setw(9) << std::setprecision(1) << pct << "%"
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: Vary CX density (more CX-targets = more flush barriers)
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 3: Effect of CX density (200 T gates)\n";
    std::cout << "   CX-target flushes T phase; more CX = fewer reductions.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<double> cx_probs = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6};

    std::cout << std::left << std::setw(10) << "CX_prob"
              << std::right
              << std::setw(10) << "t_before"
              << std::setw(10) << "t_after"
              << std::setw(10) << "removed"
              << std::setw(10) << "% red"
              << "\n";
    std::cout << std::string(50, '-') << "\n";

    for (double cx : cx_probs) {
        double sum_before = 0, sum_after = 0, sum_removed = 0;
        std::mt19937 rng(SEED + 2000);

        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            int tc = generate_circuit(N_QUBITS, 200, cx, 0.50, rng, circuit);
            auto r = run_t_opt(std::move(circuit), tc);
            sum_before += r.t_before;
            sum_after += r.t_after;
            sum_removed += r.removed;
        }

        double avg_before = sum_before / N_CIRCUITS;
        double avg_after = sum_after / N_CIRCUITS;
        double avg_removed = sum_removed / N_CIRCUITS;
        double pct = 100.0 * avg_removed / avg_before;

        std::cout << std::left << std::setw(10) << std::setprecision(1) << cx
                  << std::right
                  << std::setw(10) << std::setprecision(1) << avg_before
                  << std::setw(10) << std::setprecision(1) << avg_after
                  << std::setw(10) << std::setprecision(1) << avg_removed
                  << std::setw(9) << std::setprecision(1) << pct << "%"
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 4: Reduction breakdown by mechanism
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 4: Per-circuit detail (200 T gates, 5 samples)\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(10) << "circuit"
              << std::right
              << std::setw(10) << "t_before"
              << std::setw(10) << "t_after"
              << std::setw(10) << "removed"
              << std::setw(10) << "% red"
              << std::setw(12) << "gates"
              << std::setw(12) << "time_us"
              << "\n";
    std::cout << std::string(74, '-') << "\n";

    {
        std::mt19937 rng(SEED + 3000);
        for (int c = 0; c < 5; ++c) {
            std::vector<std::string> circuit;
            int tc = generate_circuit(N_QUBITS, 200, 0.30, 0.50, rng, circuit);
            auto r = run_t_opt(std::move(circuit), tc);
            double pct = 100.0 * r.removed / (double)r.t_before;

            std::cout << std::left << std::setw(10) << (std::string("#") + std::to_string(c+1))
                      << std::right
                      << std::setw(10) << r.t_before
                      << std::setw(10) << r.t_after
                      << std::setw(10) << r.removed
                      << std::setw(9) << std::setprecision(1) << pct << "%"
                      << std::setw(12) << r.total_gates
                      << std::setw(12) << std::setprecision(1) << r.time_us
                      << "\n";
        }
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 5: Scaling with qubit count (fixed 200 T gates)
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 5: Effect of qubit count (200 T gates)\n";
    std::cout << "   More qubits = T gates spread thinner, fewer same-qubit merges.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<int> qubit_counts = {5, 10, 20, 50, 100, 200};

    std::cout << std::left << std::setw(10) << "n_qubits"
              << std::right
              << std::setw(10) << "t_before"
              << std::setw(10) << "t_after"
              << std::setw(10) << "removed"
              << std::setw(10) << "% red"
              << "\n";
    std::cout << std::string(50, '-') << "\n";

    for (int nq : qubit_counts) {
        double sum_before = 0, sum_after = 0, sum_removed = 0;
        std::mt19937 rng(SEED + 4000);

        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            int tc = generate_circuit(nq, 200, 0.30, 0.50, rng, circuit);
            auto r = run_t_opt(std::move(circuit), tc);
            sum_before += r.t_before;
            sum_after += r.t_after;
            sum_removed += r.removed;
        }

        double avg_before = sum_before / N_CIRCUITS;
        double avg_after = sum_after / N_CIRCUITS;
        double avg_removed = sum_removed / N_CIRCUITS;
        double pct = 100.0 * avg_removed / avg_before;

        std::cout << std::left << std::setw(10) << nq
                  << std::right
                  << std::setw(10) << std::setprecision(1) << avg_before
                  << std::setw(10) << std::setprecision(1) << avg_after
                  << std::setw(10) << std::setprecision(1) << avg_removed
                  << std::setw(9) << std::setprecision(1) << pct << "%"
                  << "\n";
    }

    std::cout << "\n================================================================\n";
    std::cout << " T-COUNT REDUCTION BENCHMARK COMPLETE\n";
    std::cout << "================================================================\n";

    return 0;
}
