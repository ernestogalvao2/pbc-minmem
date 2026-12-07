// bench_per_shot.cpp — Per-shot timing for larger random circuits (dummy mode).
// [OPT FORK]
//
// Measures wall-clock time per shot for random Clifford+T circuits with
// controlled T-counts in the 30–60 range.  Reports per-shot time to show
// the classical PBC compilation cost as a function of qubit count and T-count.

#include "../src/pbc_compiler.h"
#include "../src/onewqc.h"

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

static const std::string BENCH_DIR = "/tmp/pbc_pershot_bench/";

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

static TimedResult timed_run_1wqc(const std::string& dir, const std::string& circ,
                                   ProcessingOrder order, int shots, int go,
                                   unsigned seed, int threads = 1) {
    auto t0 = std::chrono::steady_clock::now();
    PbcResult r = run_pbc_1wqc(dir, circ, "MSI_1wqc", "Out_1wqc", "Res_1wqc",
                                order, shots, 0, true, go, seed, threads);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {r, ms};
}

// ═══════════════════════════════════════════════════════════
int main() {
    std::cout << std::fixed;

    const int SHOTS = 256;
    const unsigned SEED = 77777;
    const int N_CIRCUITS = 5;  // average over this many circuits per config

    std::cout << "================================================================\n";
    std::cout << " PER-SHOT TIMING — LARGER RANDOM CIRCUITS (DUMMY MODE)\n";
    std::cout << "================================================================\n";
    std::cout << "Shots per circuit: " << SHOTS
              << ", averaged over " << N_CIRCUITS << " circuits per config\n";
    std::cout << "All times are per-shot averages (microseconds).\n\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: Scaling with T-count (fixed qubit count)
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 1: Per-shot time vs T-count (no greedy)\n";
    std::cout << "   Fixed qubit counts, varying T density to hit target T-counts.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    // We want circuits with ~30-60 T gates after T-opt.
    // T-opt reduces T-count, so we need more raw T gates.
    // Strategy: high t_prob with enough gates.
    struct Config {
        int n_qubits;
        int n_gates;
        double t_prob;
        double cx_prob;
        std::string label;
    };

    Config configs[] = {
        // Target: ~30 T gates
        { 5, 120, 0.45, 0.25, " 5q ~30T"},
        { 8, 120, 0.45, 0.25, " 8q ~30T"},
        {10, 120, 0.45, 0.25, "10q ~30T"},
        {15, 120, 0.45, 0.25, "15q ~30T"},
        {20, 120, 0.45, 0.25, "20q ~30T"},
        // Target: ~45 T gates
        { 5, 180, 0.45, 0.25, " 5q ~45T"},
        { 8, 180, 0.45, 0.25, " 8q ~45T"},
        {10, 180, 0.45, 0.25, "10q ~45T"},
        {15, 180, 0.45, 0.25, "15q ~45T"},
        {20, 180, 0.45, 0.25, "20q ~45T"},
        // Target: ~60 T gates
        { 5, 240, 0.45, 0.25, " 5q ~60T"},
        { 8, 240, 0.45, 0.25, " 8q ~60T"},
        {10, 240, 0.45, 0.25, "10q ~60T"},
        {15, 240, 0.45, 0.25, "15q ~60T"},
        {20, 240, 0.45, 0.25, "20q ~60T"},
    };

    std::cout << std::left << std::setw(12) << "Config"
              << std::right
              << std::setw(7) << "avg_t"
              << std::setw(7) << "mmts"
              << std::setw(12) << "us/shot"
              << std::setw(12) << "us/mmt"
              << std::setw(12) << "total_ms"
              << "\n";
    std::cout << std::string(62, '-') << "\n";

    std::mt19937 gen_rng(42);

    for (auto& cfg : configs) {
        double sum_t = 0, sum_mmts = 0, sum_wall = 0;

        for (int i = 0; i < N_CIRCUITS; ++i) {
            std::string name = "bench_" + std::to_string(i);
            generate_random_circuit(BENCH_DIR, name,
                cfg.n_qubits, cfg.n_gates, cfg.t_prob, cfg.cx_prob, gen_rng);

            auto r = timed_run_pbc(BENCH_DIR, name, SHOTS, -1, SEED);

            sum_t += r.result.t_count;
            sum_mmts += r.result.nr_mmts;
            sum_wall += r.wall_ms;
            cleanup_dir(BENCH_DIR);
        }

        double avg_t = sum_t / N_CIRCUITS;
        double avg_mmts = sum_mmts / N_CIRCUITS;
        double avg_wall_ms = sum_wall / N_CIRCUITS;
        double us_per_shot = (avg_wall_ms * 1000.0) / SHOTS;
        double us_per_mmt = us_per_shot / avg_mmts;

        std::cout << std::left << std::setw(12) << cfg.label
                  << std::right
                  << std::setw(7) << std::setprecision(1) << avg_t
                  << std::setw(7) << std::setprecision(1) << avg_mmts
                  << std::setw(12) << std::setprecision(1) << us_per_shot
                  << std::setw(12) << std::setprecision(2) << us_per_mmt
                  << std::setw(12) << std::setprecision(1) << avg_wall_ms
                  << "\n";
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: Effect of greedy optimizer on per-shot time
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 2: Per-shot time with greedy optimizer (order 1)\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(12) << "Config"
              << std::right
              << std::setw(7) << "avg_t"
              << std::setw(12) << "no-go"
              << std::setw(12) << "go=1"
              << std::setw(10) << "ratio"
              << std::setw(10) << "avg_w"
              << "\n";
    std::cout << std::string(63, '-') << "\n";

    std::mt19937 gen_rng2(42);  // same seed as section 1

    for (auto& cfg : configs) {
        double sum_t = 0;
        double sum_nogo = 0, sum_go1 = 0;
        double sum_weight = 0;

        for (int i = 0; i < N_CIRCUITS; ++i) {
            std::string name = "bench_" + std::to_string(i);
            generate_random_circuit(BENCH_DIR, name,
                cfg.n_qubits, cfg.n_gates, cfg.t_prob, cfg.cx_prob, gen_rng2);

            auto r0 = timed_run_pbc(BENCH_DIR, name, SHOTS, -1, SEED);
            auto r1 = timed_run_pbc(BENCH_DIR, name, SHOTS,  1, SEED);

            sum_t += r0.result.t_count;
            sum_nogo += r0.wall_ms;
            sum_go1 += r1.wall_ms;
            sum_weight += r1.result.avg_magic_weight;
            cleanup_dir(BENCH_DIR);
        }

        double avg_t = sum_t / N_CIRCUITS;
        double nogo_us = (sum_nogo / N_CIRCUITS * 1000.0) / SHOTS;
        double go1_us = (sum_go1 / N_CIRCUITS * 1000.0) / SHOTS;
        double ratio = go1_us / nogo_us;
        double avg_w = sum_weight / N_CIRCUITS;

        std::cout << std::left << std::setw(12) << cfg.label
                  << std::right
                  << std::setw(7) << std::setprecision(1) << avg_t
                  << std::setw(12) << std::setprecision(1) << nogo_us
                  << std::setw(12) << std::setprecision(1) << go1_us
                  << std::setw(10) << std::setprecision(2) << ratio
                  << std::setw(10) << std::setprecision(2) << avg_w
                  << "\n";
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: Effect of 1WQC pre-compilation on per-shot time
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 3: Per-shot time with 1WQC O1 (no greedy)\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(12) << "Config"
              << std::right
              << std::setw(7) << "avg_t"
              << std::setw(12) << "std"
              << std::setw(12) << "O1"
              << std::setw(10) << "ratio"
              << std::setw(10) << "W_std"
              << std::setw(10) << "W_O1"
              << "\n";
    std::cout << std::string(73, '-') << "\n";

    std::mt19937 gen_rng3(42);

    for (auto& cfg : configs) {
        double sum_t = 0;
        double sum_std = 0, sum_o1 = 0;
        double sum_w_std = 0, sum_w_o1 = 0;

        for (int i = 0; i < N_CIRCUITS; ++i) {
            std::string name = "bench_" + std::to_string(i);
            generate_random_circuit(BENCH_DIR, name,
                cfg.n_qubits, cfg.n_gates, cfg.t_prob, cfg.cx_prob, gen_rng3);

            auto rs = timed_run_pbc(BENCH_DIR, name, SHOTS, -1, SEED);
            auto r1 = timed_run_1wqc(BENCH_DIR, name, ProcessingOrder::O1,
                                      SHOTS, -1, SEED);

            sum_t += rs.result.t_count;
            sum_std += rs.wall_ms;
            sum_o1 += r1.wall_ms;
            sum_w_std += rs.result.avg_magic_weight;
            sum_w_o1 += r1.result.precomp_avg_weight;
            cleanup_dir(BENCH_DIR);
        }

        double avg_t = sum_t / N_CIRCUITS;
        double std_us = (sum_std / N_CIRCUITS * 1000.0) / SHOTS;
        double o1_us = (sum_o1 / N_CIRCUITS * 1000.0) / SHOTS;
        double ratio = o1_us / std_us;
        double w_std = sum_w_std / N_CIRCUITS;
        double w_o1 = sum_w_o1 / N_CIRCUITS;

        std::cout << std::left << std::setw(12) << cfg.label
                  << std::right
                  << std::setw(7) << std::setprecision(1) << avg_t
                  << std::setw(12) << std::setprecision(1) << std_us
                  << std::setw(12) << std::setprecision(1) << o1_us
                  << std::setw(10) << std::setprecision(2) << ratio
                  << std::setw(10) << std::setprecision(2) << w_std
                  << std::setw(10) << std::setprecision(2) << w_o1
                  << "\n";
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 4: Multi-threading scaling on per-shot time
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 4: Threading speedup (no greedy, representative circuits)\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(12) << "Config"
              << std::right
              << std::setw(7) << "avg_t"
              << std::setw(12) << "1T us/sh"
              << std::setw(12) << "2T us/sh"
              << std::setw(12) << "4T us/sh"
              << std::setw(12) << "8T us/sh"
              << std::setw(10) << "4T spdup"
              << "\n";
    std::cout << std::string(75, '-') << "\n";

    Config thread_configs[] = {
        {10, 120, 0.45, 0.25, "10q ~30T"},
        {10, 240, 0.45, 0.25, "10q ~60T"},
        {20, 120, 0.45, 0.25, "20q ~30T"},
        {20, 240, 0.45, 0.25, "20q ~60T"},
    };

    std::mt19937 gen_rng4(42);

    for (auto& cfg : thread_configs) {
        double sum_t = 0;
        double sum_1t = 0, sum_2t = 0, sum_4t = 0, sum_8t = 0;

        for (int i = 0; i < N_CIRCUITS; ++i) {
            std::string name = "bench_" + std::to_string(i);
            generate_random_circuit(BENCH_DIR, name,
                cfg.n_qubits, cfg.n_gates, cfg.t_prob, cfg.cx_prob, gen_rng4);

            auto r1 = timed_run_pbc(BENCH_DIR, name, SHOTS, -1, SEED, 1);
            auto r2 = timed_run_pbc(BENCH_DIR, name, SHOTS, -1, SEED, 2);
            auto r4 = timed_run_pbc(BENCH_DIR, name, SHOTS, -1, SEED, 4);
            auto r8 = timed_run_pbc(BENCH_DIR, name, SHOTS, -1, SEED, 8);

            sum_t += r1.result.t_count;
            sum_1t += r1.wall_ms;
            sum_2t += r2.wall_ms;
            sum_4t += r4.wall_ms;
            sum_8t += r8.wall_ms;
            cleanup_dir(BENCH_DIR);
        }

        double avg_t = sum_t / N_CIRCUITS;
        double us1 = (sum_1t / N_CIRCUITS * 1000.0) / SHOTS;
        double us2 = (sum_2t / N_CIRCUITS * 1000.0) / SHOTS;
        double us4 = (sum_4t / N_CIRCUITS * 1000.0) / SHOTS;
        double us8 = (sum_8t / N_CIRCUITS * 1000.0) / SHOTS;
        double speedup4 = us1 / us4;

        std::cout << std::left << std::setw(12) << cfg.label
                  << std::right
                  << std::setw(7) << std::setprecision(1) << avg_t
                  << std::setw(12) << std::setprecision(1) << us1
                  << std::setw(12) << std::setprecision(1) << us2
                  << std::setw(12) << std::setprecision(1) << us4
                  << std::setw(12) << std::setprecision(1) << us8
                  << std::setw(10) << std::setprecision(2) << speedup4
                  << "\n";
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    std::cout << "================================================================\n";
    std::cout << " PER-SHOT BENCHMARK COMPLETE\n";
    std::cout << "================================================================\n";

    std::filesystem::remove_all(BENCH_DIR);
    return 0;
}
