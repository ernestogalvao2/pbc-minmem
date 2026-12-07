// bench_phase_poly.cpp — Phase polynomial optimizer benchmarks.
// [OPT FORK]
//
// Compares T-count reduction from:
//   (a) phase-poly pass only (cross-qubit merging),
//   (b) full pipeline = phase-poly + per-qubit local pass,
// on random and structured circuits.
// Also measures CX overhead introduced by re-synthesis.

#include "../src/phase_poly.h"
#include "../src/t_opt.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ─── Circuit generators ───

// Count T/Tdg gates in a circuit.
static int count_t(const std::vector<std::string>& circuit) {
    int n = 0;
    for (const auto& line : circuit) {
        if (line.size() >= 2 && line[0] == 't' && line[1] == ' ') ++n;
        else if (line.size() >= 4 && line.compare(0, 4, "tdg ") == 0) ++n;
    }
    return n;
}

// Count CX gates in a circuit.
static int count_cx(const std::vector<std::string>& circuit) {
    int n = 0;
    for (const auto& line : circuit) {
        if (line.size() >= 3 && line.compare(0, 3, "cx ") == 0) ++n;
    }
    return n;
}

// Generate a random Clifford+T circuit (same format as bench_t_opt.cpp).
static int generate_circuit(
        int n_qubits, int target_t,
        double cx_prob, double h_frac,
        std::mt19937& rng,
        std::vector<std::string>& circuit) {

    circuit.clear();
    circuit.push_back("qreg q_stab[" + std::to_string(n_qubits) + "];");
    circuit.push_back("creg c_stab[" + std::to_string(n_qubits) + "];");

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int> qubit(0, n_qubits - 1);

    int t_count = 0;
    int cliffords_per_t = 5;

    while (t_count < target_t) {
        int n_cliff = std::max(1, (int)(cliffords_per_t * (0.5 + unit(rng))));
        for (int i = 0; i < n_cliff; ++i) {
            if (n_qubits >= 2 && unit(rng) < cx_prob) {
                int c = qubit(rng), t = qubit(rng);
                while (t == c) t = qubit(rng);
                circuit.push_back("cx q_stab[" + std::to_string(c) +
                                  "],q_stab[" + std::to_string(t) + "];");
            } else if (unit(rng) < h_frac) {
                circuit.push_back("h q_stab[" + std::to_string(qubit(rng)) + "];");
            } else {
                circuit.push_back("s q_stab[" + std::to_string(qubit(rng)) + "];");
            }
        }
        int q = qubit(rng);
        if (unit(rng) < 0.5)
            circuit.push_back("t q_stab[" + std::to_string(q) + "];");
        else
            circuit.push_back("tdg q_stab[" + std::to_string(q) + "];");
        ++t_count;
    }

    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("measure q_stab[" + std::to_string(q) +
                          "] -> c_stab[" + std::to_string(q) + "];");
    return t_count;
}

// Generate a circuit with known cross-qubit T cancellation opportunities.
// Pattern: T on q0, CX cycle that maps q0's function through other qubits, T on q0 again.
// Repeats n_patterns times with H barriers between groups.
static void generate_cx_cycle_circuit(
        int n_qubits, int n_patterns,
        std::vector<std::string>& circuit) {
    circuit.clear();
    circuit.push_back("qreg q_stab[" + std::to_string(n_qubits) + "];");
    circuit.push_back("creg c_stab[" + std::to_string(n_qubits) + "];");

    // Initial H layer.
    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("h q_stab[" + std::to_string(q) + "];");

    for (int p = 0; p < n_patterns; ++p) {
        int q0 = p % n_qubits;
        int q1 = (p + 1) % n_qubits;
        int q2 = (p + 2) % n_qubits;

        // T q0; CX q1,q0; CX q2,q0; CX q1,q2; CX q2,q0; T q0;
        // Both T gates see function e0, so they merge to S → 0 T gates.
        circuit.push_back("t q_stab[" + std::to_string(q0) + "];");
        circuit.push_back("cx q_stab[" + std::to_string(q1) +
                          "],q_stab[" + std::to_string(q0) + "];");
        circuit.push_back("cx q_stab[" + std::to_string(q2) +
                          "],q_stab[" + std::to_string(q0) + "];");
        circuit.push_back("cx q_stab[" + std::to_string(q1) +
                          "],q_stab[" + std::to_string(q2) + "];");
        circuit.push_back("cx q_stab[" + std::to_string(q2) +
                          "],q_stab[" + std::to_string(q0) + "];");
        circuit.push_back("t q_stab[" + std::to_string(q0) + "];");
    }

    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("measure q_stab[" + std::to_string(q) +
                          "] -> c_stab[" + std::to_string(q) + "];");
}

// Generate a compute-uncompute circuit: T gates applied, then CX computes
// entangle, then T gates cancel with uncompute T-daggers.
static void generate_compute_uncompute(
        int n_qubits, int depth,
        std::mt19937& rng,
        std::vector<std::string>& circuit) {
    circuit.clear();
    circuit.push_back("qreg q_stab[" + std::to_string(n_qubits) + "];");
    circuit.push_back("creg c_stab[" + std::to_string(n_qubits) + "];");

    std::uniform_int_distribution<int> qubit(0, n_qubits - 1);

    // Initial H layer.
    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("h q_stab[" + std::to_string(q) + "];");

    // Compute phase: random CX + T gates.
    std::vector<std::string> compute_gates;
    for (int d = 0; d < depth; ++d) {
        if (n_qubits >= 2) {
            int c = qubit(rng), t = qubit(rng);
            while (t == c) t = qubit(rng);
            std::string gate = "cx q_stab[" + std::to_string(c) +
                               "],q_stab[" + std::to_string(t) + "];";
            circuit.push_back(gate);
            compute_gates.push_back(gate);
        }
        int q = qubit(rng);
        circuit.push_back("t q_stab[" + std::to_string(q) + "];");
    }

    // Uncompute phase: reverse CX + Tdg.
    for (int d = depth - 1; d >= 0; --d) {
        int q = qubit(rng);  // Note: different qubit — doesn't perfectly cancel
        circuit.push_back("tdg q_stab[" + std::to_string(q) + "];");
        if (n_qubits >= 2 && d < static_cast<int>(compute_gates.size()))
            circuit.push_back(compute_gates[d]);
    }

    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("measure q_stab[" + std::to_string(q) +
                          "] -> c_stab[" + std::to_string(q) + "];");
}

// Emit a Toffoli decomposition (7 T/Tdg gates).
static void emit_toffoli(std::vector<std::string>& circuit, int a, int b, int c) {
    auto qs = [](int q) { return "q_stab[" + std::to_string(q) + "];"; };
    auto cx = [](int ctrl, int tgt) {
        return "cx q_stab[" + std::to_string(ctrl) +
               "],q_stab[" + std::to_string(tgt) + "];";
    };
    circuit.push_back("h " + qs(c));
    circuit.push_back(cx(b, c));
    circuit.push_back("tdg " + qs(c));
    circuit.push_back(cx(a, c));
    circuit.push_back("t " + qs(c));
    circuit.push_back(cx(b, c));
    circuit.push_back("tdg " + qs(c));
    circuit.push_back(cx(a, c));
    circuit.push_back("t " + qs(b));
    circuit.push_back("t " + qs(c));
    circuit.push_back("h " + qs(c));
    circuit.push_back(cx(a, b));
    circuit.push_back("t " + qs(a));
    circuit.push_back("tdg " + qs(b));
    circuit.push_back(cx(a, b));
}

// Generate a Toffoli cascade.
static void generate_toffoli_cascade(int n_tof, std::vector<std::string>& circuit) {
    int n_qubits = 2 + n_tof;
    circuit.clear();
    circuit.push_back("qreg q_stab[" + std::to_string(n_qubits) + "];");
    circuit.push_back("creg c_stab[" + std::to_string(n_qubits) + "];");

    for (int i = 0; i < 2; ++i)
        circuit.push_back("h q_stab[" + std::to_string(i) + "];");

    for (int i = 0; i < n_tof; ++i) {
        int ctrl1, ctrl2;
        if (i == 0) { ctrl1 = 0; ctrl2 = 1; }
        else { ctrl1 = 2 + i - 1; ctrl2 = (i % 2 == 1) ? 0 : 1; }
        emit_toffoli(circuit, ctrl1, ctrl2, 2 + i);
    }

    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("measure q_stab[" + std::to_string(q) +
                          "] -> c_stab[" + std::to_string(q) + "];");
}

// Generate T-layer cake.
static void generate_t_layer_cake(int n_qubits, int n_layers,
                                   std::vector<std::string>& circuit) {
    circuit.clear();
    circuit.push_back("qreg q_stab[" + std::to_string(n_qubits) + "];");
    circuit.push_back("creg c_stab[" + std::to_string(n_qubits) + "];");

    for (int i = 0; i < n_qubits; ++i)
        circuit.push_back("h q_stab[" + std::to_string(i) + "];");

    for (int layer = 0; layer < n_layers; ++layer) {
        for (int i = 0; i < n_qubits - 1; ++i)
            circuit.push_back("cx q_stab[" + std::to_string(i) +
                              "],q_stab[" + std::to_string(i + 1) + "];");
        for (int i = 0; i < n_qubits; ++i)
            circuit.push_back("t q_stab[" + std::to_string(i) + "];");
        if (layer < n_layers - 1) {
            for (int i = 0; i < n_qubits; ++i)
                circuit.push_back("h q_stab[" + std::to_string(i) + "];");
        }
    }

    for (int i = 0; i < n_qubits; ++i)
        circuit.push_back("h q_stab[" + std::to_string(i) + "];");

    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("measure q_stab[" + std::to_string(q) +
                          "] -> c_stab[" + std::to_string(q) + "];");
}

// ─── Benchmark results ───

struct PPBenchResult {
    int t_original;      // T-count in original circuit
    int t_pp_only;       // T-count after phase-poly pass only
    int t_combined;      // T-count after phase-poly + local
    int cx_original;     // CX count in original
    int cx_pp_only;      // CX count after phase-poly re-synthesis
    int cx_combined;     // CX count after combined pipeline
    double pp_time_us;   // phase-poly pass time
    double full_time_us; // full pipeline time
};

static PPBenchResult run_benchmark(std::vector<std::string> circuit) {
    PPBenchResult r;
    r.t_original = count_t(circuit);
    r.cx_original = count_cx(circuit);

    // (a) Phase-poly only.
    {
        auto circ_copy = circuit;
        int tc = r.t_original;
        auto t0 = std::chrono::steady_clock::now();
        optimize_phase_poly(circ_copy, tc);
        auto t1 = std::chrono::steady_clock::now();
        r.t_pp_only = tc;
        r.cx_pp_only = count_cx(circ_copy);
        r.pp_time_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    // (b) Full pipeline (phase-poly + local).
    {
        auto circ_copy = circuit;
        int tc = r.t_original;
        auto t0 = std::chrono::steady_clock::now();
        optimize_t_count(circ_copy, tc);
        auto t1 = std::chrono::steady_clock::now();
        r.t_combined = tc;
        r.cx_combined = count_cx(circ_copy);
        r.full_time_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    return r;
}

// ═══════════════════════════════════════════════════════════
int main() {
    std::cout << std::fixed;

    const int N_CIRCUITS = 20;
    const unsigned SEED = 54321;

    std::cout << "================================================================\n";
    std::cout << " PHASE POLYNOMIAL OPTIMIZER BENCHMARK\n";
    std::cout << "================================================================\n";
    std::cout << "Circuits per config: " << N_CIRCUITS << "\n";
    std::cout << "Pipeline: phase-poly (PP) pass → per-qubit local pass\n\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: Random circuits — contribution breakdown
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 1: Random circuits — PP vs local contribution\n";
    std::cout << "   50 qubits, CX prob=0.30, H frac=0.50.\n";
    std::cout << "   PP-only: phase-poly pass alone.\n";
    std::cout << "   Combined: phase-poly + local pass.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<int> target_ts = {50, 100, 200, 500};

    std::cout << std::left << std::setw(8) << "tgt_t"
              << std::right
              << std::setw(6) << "t_in"
              << std::setw(7) << "t_PP"
              << std::setw(7) << "%PP"
              << std::setw(7) << "t_all"
              << std::setw(7) << "%all"
              << std::setw(8) << "cx_in"
              << std::setw(8) << "cx_PP"
              << std::setw(9) << "PP_us"
              << std::setw(9) << "all_us"
              << "\n";
    std::cout << std::string(76, '-') << "\n";

    for (int target_t : target_ts) {
        double s_t_in = 0, s_t_pp = 0, s_t_all = 0;
        double s_cx_in = 0, s_cx_pp = 0;
        double s_pp_us = 0, s_all_us = 0;

        std::mt19937 rng(SEED);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(50, target_t, 0.30, 0.50, rng, circuit);
            auto r = run_benchmark(std::move(circuit));
            s_t_in += r.t_original;
            s_t_pp += r.t_pp_only;
            s_t_all += r.t_combined;
            s_cx_in += r.cx_original;
            s_cx_pp += r.cx_pp_only;
            s_pp_us += r.pp_time_us;
            s_all_us += r.full_time_us;
        }

        double t_in = s_t_in / N_CIRCUITS;
        double t_pp = s_t_pp / N_CIRCUITS;
        double t_all = s_t_all / N_CIRCUITS;
        double pct_pp = 100.0 * (t_in - t_pp) / t_in;
        double pct_all = 100.0 * (t_in - t_all) / t_in;

        std::cout << std::left << std::setw(8) << target_t
                  << std::right
                  << std::setw(6) << std::setprecision(0) << t_in
                  << std::setw(7) << std::setprecision(1) << t_pp
                  << std::setw(6) << std::setprecision(1) << pct_pp << "%"
                  << std::setw(7) << std::setprecision(1) << t_all
                  << std::setw(6) << std::setprecision(1) << pct_all << "%"
                  << std::setw(8) << std::setprecision(0) << s_cx_in / N_CIRCUITS
                  << std::setw(8) << std::setprecision(0) << s_cx_pp / N_CIRCUITS
                  << std::setw(9) << std::setprecision(0) << s_pp_us / N_CIRCUITS
                  << std::setw(9) << std::setprecision(0) << s_all_us / N_CIRCUITS
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: Effect of H density on PP effectiveness
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 2: PP effectiveness vs H-gate density (200 T, 50 qubits)\n";
    std::cout << "   More H gates = smaller regions = less cross-qubit merging.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<double> h_fracs = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};

    std::cout << std::left << std::setw(8) << "H_frac"
              << std::right
              << std::setw(6) << "t_in"
              << std::setw(7) << "t_PP"
              << std::setw(7) << "%PP"
              << std::setw(7) << "t_all"
              << std::setw(7) << "%all"
              << std::setw(8) << "cx_in"
              << std::setw(8) << "cx_PP"
              << "\n";
    std::cout << std::string(58, '-') << "\n";

    for (double hf : h_fracs) {
        double s_t_in = 0, s_t_pp = 0, s_t_all = 0;
        double s_cx_in = 0, s_cx_pp = 0;

        std::mt19937 rng(SEED + 1000);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(50, 200, 0.30, hf, rng, circuit);
            auto r = run_benchmark(std::move(circuit));
            s_t_in += r.t_original;
            s_t_pp += r.t_pp_only;
            s_t_all += r.t_combined;
            s_cx_in += r.cx_original;
            s_cx_pp += r.cx_pp_only;
        }

        double t_in = s_t_in / N_CIRCUITS;
        double t_pp = s_t_pp / N_CIRCUITS;
        double t_all = s_t_all / N_CIRCUITS;
        double pct_pp = 100.0 * (t_in - t_pp) / t_in;
        double pct_all = 100.0 * (t_in - t_all) / t_in;

        std::cout << std::left << std::setw(8) << std::setprecision(1) << hf
                  << std::right
                  << std::setw(6) << std::setprecision(0) << t_in
                  << std::setw(7) << std::setprecision(1) << t_pp
                  << std::setw(6) << std::setprecision(1) << pct_pp << "%"
                  << std::setw(7) << std::setprecision(1) << t_all
                  << std::setw(6) << std::setprecision(1) << pct_all << "%"
                  << std::setw(8) << std::setprecision(0) << s_cx_in / N_CIRCUITS
                  << std::setw(8) << std::setprecision(0) << s_cx_pp / N_CIRCUITS
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: Effect of CX density on PP effectiveness
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 3: PP effectiveness vs CX density (200 T, 50 qubits)\n";
    std::cout << "   More CX = richer linear algebra = more merging opportunities.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<double> cx_probs = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6};

    std::cout << std::left << std::setw(8) << "CX_prob"
              << std::right
              << std::setw(6) << "t_in"
              << std::setw(7) << "t_PP"
              << std::setw(7) << "%PP"
              << std::setw(7) << "t_all"
              << std::setw(7) << "%all"
              << std::setw(8) << "cx_in"
              << std::setw(8) << "cx_PP"
              << "\n";
    std::cout << std::string(58, '-') << "\n";

    for (double cx : cx_probs) {
        double s_t_in = 0, s_t_pp = 0, s_t_all = 0;
        double s_cx_in = 0, s_cx_pp = 0;

        std::mt19937 rng(SEED + 2000);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(50, 200, cx, 0.50, rng, circuit);
            auto r = run_benchmark(std::move(circuit));
            s_t_in += r.t_original;
            s_t_pp += r.t_pp_only;
            s_t_all += r.t_combined;
            s_cx_in += r.cx_original;
            s_cx_pp += r.cx_pp_only;
        }

        double t_in = s_t_in / N_CIRCUITS;
        double t_pp = s_t_pp / N_CIRCUITS;
        double t_all = s_t_all / N_CIRCUITS;
        double pct_pp = 100.0 * (t_in - t_pp) / t_in;
        double pct_all = 100.0 * (t_in - t_all) / t_in;

        std::cout << std::left << std::setw(8) << std::setprecision(1) << cx
                  << std::right
                  << std::setw(6) << std::setprecision(0) << t_in
                  << std::setw(7) << std::setprecision(1) << t_pp
                  << std::setw(6) << std::setprecision(1) << pct_pp << "%"
                  << std::setw(7) << std::setprecision(1) << t_all
                  << std::setw(6) << std::setprecision(1) << pct_all << "%"
                  << std::setw(8) << std::setprecision(0) << s_cx_in / N_CIRCUITS
                  << std::setw(8) << std::setprecision(0) << s_cx_pp / N_CIRCUITS
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 4: Qubit count scaling
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 4: PP effectiveness vs qubit count (200 T gates)\n";
    std::cout << "   Fewer qubits = more T/qubit = more merging opportunities.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<int> qubit_counts = {5, 10, 20, 50, 100};

    std::cout << std::left << std::setw(8) << "n_q"
              << std::right
              << std::setw(6) << "t_in"
              << std::setw(7) << "t_PP"
              << std::setw(7) << "%PP"
              << std::setw(7) << "t_all"
              << std::setw(7) << "%all"
              << std::setw(8) << "cx_in"
              << std::setw(8) << "cx_PP"
              << "\n";
    std::cout << std::string(58, '-') << "\n";

    for (int nq : qubit_counts) {
        double s_t_in = 0, s_t_pp = 0, s_t_all = 0;
        double s_cx_in = 0, s_cx_pp = 0;

        std::mt19937 rng(SEED + 3000);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(nq, 200, 0.30, 0.50, rng, circuit);
            auto r = run_benchmark(std::move(circuit));
            s_t_in += r.t_original;
            s_t_pp += r.t_pp_only;
            s_t_all += r.t_combined;
            s_cx_in += r.cx_original;
            s_cx_pp += r.cx_pp_only;
        }

        double t_in = s_t_in / N_CIRCUITS;
        double t_pp = s_t_pp / N_CIRCUITS;
        double t_all = s_t_all / N_CIRCUITS;
        double pct_pp = 100.0 * (t_in - t_pp) / t_in;
        double pct_all = 100.0 * (t_in - t_all) / t_in;

        std::cout << std::left << std::setw(8) << nq
                  << std::right
                  << std::setw(6) << std::setprecision(0) << t_in
                  << std::setw(7) << std::setprecision(1) << t_pp
                  << std::setw(6) << std::setprecision(1) << pct_pp << "%"
                  << std::setw(7) << std::setprecision(1) << t_all
                  << std::setw(6) << std::setprecision(1) << pct_all << "%"
                  << std::setw(8) << std::setprecision(0) << s_cx_in / N_CIRCUITS
                  << std::setw(8) << std::setprecision(0) << s_cx_pp / N_CIRCUITS
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 5: Structured circuits — designed for cross-qubit merging
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 5: Structured circuits with cross-qubit cancellation\n";
    std::cout << "   These circuits have known algebraic T cancellations that\n";
    std::cout << "   the local pass cannot catch but phase-poly can.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(28) << "Circuit"
              << std::right
              << std::setw(5) << "t_in"
              << std::setw(6) << "t_PP"
              << std::setw(7) << "%PP"
              << std::setw(6) << "t_all"
              << std::setw(7) << "%all"
              << std::setw(7) << "cx_in"
              << std::setw(7) << "cx_PP"
              << "\n";
    std::cout << std::string(73, '-') << "\n";

    // 5a. CX-cycle circuits (designed for complete T cancellation by PP).
    for (int np : {1, 3, 5, 10}) {
        std::vector<std::string> circuit;
        generate_cx_cycle_circuit(std::max(3, np + 2), np, circuit);
        auto r = run_benchmark(std::move(circuit));
        double pct_pp = (r.t_original > 0) ? 100.0 * (r.t_original - r.t_pp_only) / r.t_original : 0;
        double pct_all = (r.t_original > 0) ? 100.0 * (r.t_original - r.t_combined) / r.t_original : 0;

        std::string label = "CX-cycle(" + std::to_string(np) + " patterns)";
        std::cout << std::left << std::setw(28) << label
                  << std::right
                  << std::setw(5) << r.t_original
                  << std::setw(6) << r.t_pp_only
                  << std::setw(6) << std::setprecision(1) << pct_pp << "%"
                  << std::setw(6) << r.t_combined
                  << std::setw(6) << std::setprecision(1) << pct_all << "%"
                  << std::setw(7) << r.cx_original
                  << std::setw(7) << r.cx_pp_only
                  << "\n";
    }

    // 5b. Compute-uncompute circuits.
    for (int depth : {5, 10, 20}) {
        double s_t_in = 0, s_t_pp = 0, s_t_all = 0;
        double s_cx_in = 0, s_cx_pp = 0;
        int n_trials = 10;

        std::mt19937 rng(SEED + 5000);
        for (int c = 0; c < n_trials; ++c) {
            std::vector<std::string> circuit;
            generate_compute_uncompute(5, depth, rng, circuit);
            auto r = run_benchmark(std::move(circuit));
            s_t_in += r.t_original;
            s_t_pp += r.t_pp_only;
            s_t_all += r.t_combined;
            s_cx_in += r.cx_original;
            s_cx_pp += r.cx_pp_only;
        }

        double t_in = s_t_in / n_trials;
        double t_pp = s_t_pp / n_trials;
        double t_all = s_t_all / n_trials;
        double pct_pp = 100.0 * (t_in - t_pp) / t_in;
        double pct_all = 100.0 * (t_in - t_all) / t_in;

        std::string label = "Comp-uncomp(5q,d=" + std::to_string(depth) + ")";
        std::cout << std::left << std::setw(28) << label
                  << std::right
                  << std::setw(5) << std::setprecision(0) << t_in
                  << std::setw(6) << std::setprecision(1) << t_pp
                  << std::setw(6) << std::setprecision(1) << pct_pp << "%"
                  << std::setw(6) << std::setprecision(1) << t_all
                  << std::setw(6) << std::setprecision(1) << pct_all << "%"
                  << std::setw(7) << std::setprecision(0) << s_cx_in / n_trials
                  << std::setw(7) << std::setprecision(0) << s_cx_pp / n_trials
                  << "\n";
    }

    // 5c. Toffoli cascade.
    for (int n_tof : {1, 3, 5, 8}) {
        std::vector<std::string> circuit;
        generate_toffoli_cascade(n_tof, circuit);
        auto r = run_benchmark(std::move(circuit));
        double pct_pp = (r.t_original > 0) ? 100.0 * (r.t_original - r.t_pp_only) / r.t_original : 0;
        double pct_all = (r.t_original > 0) ? 100.0 * (r.t_original - r.t_combined) / r.t_original : 0;

        std::string label = "Toffoli cascade(" + std::to_string(n_tof) + ")";
        std::cout << std::left << std::setw(28) << label
                  << std::right
                  << std::setw(5) << r.t_original
                  << std::setw(6) << r.t_pp_only
                  << std::setw(6) << std::setprecision(1) << pct_pp << "%"
                  << std::setw(6) << r.t_combined
                  << std::setw(6) << std::setprecision(1) << pct_all << "%"
                  << std::setw(7) << r.cx_original
                  << std::setw(7) << r.cx_pp_only
                  << "\n";
    }

    // 5d. T-layer cake.
    for (auto [nq, nl] : std::vector<std::pair<int,int>>{{4,2},{4,3},{6,2},{8,2}}) {
        std::vector<std::string> circuit;
        generate_t_layer_cake(nq, nl, circuit);
        auto r = run_benchmark(std::move(circuit));
        double pct_pp = (r.t_original > 0) ? 100.0 * (r.t_original - r.t_pp_only) / r.t_original : 0;
        double pct_all = (r.t_original > 0) ? 100.0 * (r.t_original - r.t_combined) / r.t_original : 0;

        std::string label = "TLayer(" + std::to_string(nq) + "q," + std::to_string(nl) + "L)";
        std::cout << std::left << std::setw(28) << label
                  << std::right
                  << std::setw(5) << r.t_original
                  << std::setw(6) << r.t_pp_only
                  << std::setw(6) << std::setprecision(1) << pct_pp << "%"
                  << std::setw(6) << r.t_combined
                  << std::setw(6) << std::setprecision(1) << pct_all << "%"
                  << std::setw(7) << r.cx_original
                  << std::setw(7) << r.cx_pp_only
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 6: CX overhead analysis
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 6: CX overhead from re-synthesis (200 T, varying CX)\n";
    std::cout << "   Net CX change = cx_after - cx_before.  Positive = overhead.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(8) << "CX_prob"
              << std::right
              << std::setw(8) << "cx_in"
              << std::setw(8) << "cx_PP"
              << std::setw(9) << "delta"
              << std::setw(8) << "%chg"
              << std::setw(7) << "T_red"
              << "\n";
    std::cout << std::string(48, '-') << "\n";

    for (double cx : cx_probs) {
        double s_cx_in = 0, s_cx_pp = 0, s_t_red = 0;

        std::mt19937 rng(SEED + 6000);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(50, 200, cx, 0.50, rng, circuit);
            auto r = run_benchmark(std::move(circuit));
            s_cx_in += r.cx_original;
            s_cx_pp += r.cx_pp_only;
            s_t_red += (r.t_original - r.t_pp_only);
        }

        double cx_in = s_cx_in / N_CIRCUITS;
        double cx_pp = s_cx_pp / N_CIRCUITS;
        double delta = cx_pp - cx_in;
        double pct = (cx_in > 0) ? 100.0 * delta / cx_in : 0;

        std::cout << std::left << std::setw(8) << std::setprecision(1) << cx
                  << std::right
                  << std::setw(8) << std::setprecision(0) << cx_in
                  << std::setw(8) << std::setprecision(0) << cx_pp
                  << std::setw(9) << std::setprecision(0) << delta
                  << std::setw(7) << std::setprecision(1) << pct << "%"
                  << std::setw(7) << std::setprecision(1) << s_t_red / N_CIRCUITS
                  << "\n";
    }

    std::cout << "\n================================================================\n";
    std::cout << " PHASE POLYNOMIAL BENCHMARK COMPLETE\n";
    std::cout << "================================================================\n";

    return 0;
}
