// bench_1wqc.cpp — Session E: 1WQC pre-compilation benchmarks.
// [OPT FORK]
//
// Compares standard PBC vs 1WQC pre-compilation (O1/O2/O3) on:
//   1. Weight reduction (average magic weight of measured Paulis)
//   2. Depth and CNOT metrics
//   3. Pre-compilation overhead (wall time)
//   4. Scaling with T-count and qubit count
//
// Outputs structured text suitable for inclusion in benchmark_opt.tex.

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

// ─── Random circuit generator ───

static const std::string BENCH_DIR = "/tmp/pbc_1wqc_bench/";

static int generate_random_circuit(
        const std::string& dir,
        const std::string& name,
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

    // Ensure at least one T gate.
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
    std::filesystem::remove(dir + "MSI_bench.qasm");
    std::filesystem::remove(dir + "MSI_1wqc.qasm");
}

// ─── Timing helpers ───

struct TimedResult {
    PbcResult result;
    double wall_ms;
};

static TimedResult timed_run_pbc(const std::string& dir, const std::string& circ,
                                  int shots, int go, unsigned seed) {
    auto t0 = std::chrono::steady_clock::now();
    PbcResult r = run_pbc(dir, circ, "MSI_bench", "Out_bench", "Res_bench",
                          shots, 0, true, go, seed);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {r, ms};
}

static TimedResult timed_run_1wqc(const std::string& dir, const std::string& circ,
                                   ProcessingOrder order, int shots, int go, unsigned seed) {
    auto t0 = std::chrono::steady_clock::now();
    PbcResult r = run_pbc_1wqc(dir, circ, "MSI_1wqc", "Out_1wqc", "Res_1wqc",
                                order, shots, 0, true, go, seed);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {r, ms};
}

// ─── Aggregation for random circuit batches ───

struct BatchStats {
    int n_circuits;
    double avg_t_count;
    double avg_weight_std;
    double avg_weight_o1;
    double avg_weight_o2;
    double avg_weight_o3;
    double avg_depth_std;
    double avg_depth_o1;
    double avg_depth_o2;
    double avg_depth_o3;
    double avg_cx_std;
    double avg_cx_o1;
    double avg_cx_o2;
    double avg_cx_o3;
    double avg_time_std_ms;
    double avg_time_o1_ms;
    double avg_time_o2_ms;
    double avg_time_o3_ms;
    double avg_layers;
    double avg_gm_weight_o1;
    double avg_cm_weight_o1;
};

// ═══════════════════════════════════════════════════════════
int main() {
    std::cout << std::fixed << std::setprecision(4);

    const int SHOTS = 1024;
    const int GO = 1;
    const unsigned SEED = 77777;
    std::mt19937 gen_rng(42);

    std::cout << "================================================================\n";
    std::cout << " 1WQC PRE-COMPILATION BENCHMARK (Session E)\n";
    std::cout << "================================================================\n";
    std::cout << "Shots per circuit: " << SHOTS << ", greedy order: " << GO
              << ", seed: " << SEED << "\n\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: Hand-crafted circuits
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 1: Hand-crafted circuits\n";
    std::cout << "────────────────────────────────────────────────────────────────\n\n";

    static const std::string PY_BASE = "../circuits/";

    struct HandCircuit {
        std::string dir;
        std::string name;
        std::string label;
    };

    HandCircuit hand_circuits[] = {
        {PY_BASE + "ToyExample1/", "Toy1-input", "Toy1 (1q)"},
        {PY_BASE + "ToyExample2/", "Toy2-input", "Toy2 (2q)"},
        {PY_BASE + "ToyExample3/", "Toffoli0",   "Toffoli0 (3q)"},
        {PY_BASE + "ToyExample3/", "Toffoli6",   "Toffoli6 (3q)"},
    };

    std::cout << std::left << std::setw(18) << "Circuit"
              << std::right
              << std::setw(4) << "t"
              << std::setw(8) << "W_std"
              << std::setw(8) << "W_O1"
              << std::setw(8) << "W_O2"
              << std::setw(8) << "W_O3"
              << std::setw(8) << "D_std"
              << std::setw(8) << "D_O1"
              << std::setw(8) << "D_O2"
              << std::setw(8) << "D_O3"
              << std::setw(5) << "L"
              << "\n";
    std::cout << std::string(91, '-') << "\n";

    for (auto& hc : hand_circuits) {
        auto std_r = timed_run_pbc(hc.dir, hc.name, SHOTS, GO, SEED);
        auto o1_r = timed_run_1wqc(hc.dir, hc.name, ProcessingOrder::O1, SHOTS, GO, SEED);
        auto o2_r = timed_run_1wqc(hc.dir, hc.name, ProcessingOrder::O2, SHOTS, GO, SEED);
        auto o3_r = timed_run_1wqc(hc.dir, hc.name, ProcessingOrder::O3, SHOTS, GO, SEED);

        std::cout << std::left << std::setw(18) << hc.label
                  << std::right
                  << std::setw(4) << std_r.result.t_count
                  << std::setw(8) << std_r.result.avg_magic_weight
                  << std::setw(8) << o1_r.result.precomp_avg_weight
                  << std::setw(8) << o2_r.result.precomp_avg_weight
                  << std::setw(8) << o3_r.result.precomp_avg_weight
                  << std::setw(8) << std_r.result.compiled_depth
                  << std::setw(8) << o1_r.result.compiled_depth
                  << std::setw(8) << o2_r.result.compiled_depth
                  << std::setw(8) << o3_r.result.compiled_depth
                  << std::setw(5) << o1_r.result.precomp_num_layers
                  << "\n";
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: Random circuit batches — weight reduction
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 2: Random circuit batches — weight reduction\n";
    std::cout << "────────────────────────────────────────────────────────────────\n\n";

    struct BatchConfig {
        int n_qubits;
        int n_gates;
        double t_prob;
        double cx_prob;
        int n_circuits;
        std::string label;
    };

    BatchConfig batches[] = {
        { 3, 15, 0.3, 0.3, 20, " 3q/15g"},
        { 5, 25, 0.3, 0.3, 20, " 5q/25g"},
        { 5, 40, 0.4, 0.3, 15, " 5q/40g T-heavy"},
        { 8, 30, 0.3, 0.3, 15, " 8q/30g"},
        {10, 40, 0.3, 0.3, 10, "10q/40g"},
        {15, 50, 0.3, 0.3,  8, "15q/50g"},
        {20, 60, 0.3, 0.3,  5, "20q/60g"},
    };

    // Header
    std::cout << std::left << std::setw(18) << "Batch"
              << std::right
              << std::setw(6) << "avg_t"
              << std::setw(9) << "W_std"
              << std::setw(9) << "W_O1"
              << std::setw(9) << "W_O2"
              << std::setw(9) << "W_O3"
              << std::setw(8) << "red%O1"
              << std::setw(8) << "red%O2"
              << std::setw(8) << "red%O3"
              << std::setw(6) << "layers"
              << "\n";
    std::cout << std::string(91, '-') << "\n";

    std::vector<BatchStats> all_stats;

    for (auto& bc : batches) {
        double sum_t = 0;
        double sum_w_std = 0, sum_w_o1 = 0, sum_w_o2 = 0, sum_w_o3 = 0;
        double sum_d_std = 0, sum_d_o1 = 0, sum_d_o2 = 0, sum_d_o3 = 0;
        double sum_cx_std = 0, sum_cx_o1 = 0, sum_cx_o2 = 0, sum_cx_o3 = 0;
        double sum_t_std = 0, sum_t_o1 = 0, sum_t_o2 = 0, sum_t_o3 = 0;
        double sum_layers = 0;
        double sum_gm_w = 0, sum_cm_w = 0;

        for (int i = 0; i < bc.n_circuits; ++i) {
            std::string name = "bench_" + std::to_string(bc.n_qubits) + "q_"
                               + std::to_string(i);
            int tc = generate_random_circuit(BENCH_DIR, name,
                bc.n_qubits, bc.n_gates, bc.t_prob, bc.cx_prob, gen_rng);
            sum_t += tc;

            auto rs = timed_run_pbc(BENCH_DIR, name, SHOTS, GO, SEED);
            auto r1 = timed_run_1wqc(BENCH_DIR, name, ProcessingOrder::O1, SHOTS, GO, SEED);
            auto r2 = timed_run_1wqc(BENCH_DIR, name, ProcessingOrder::O2, SHOTS, GO, SEED);
            auto r3 = timed_run_1wqc(BENCH_DIR, name, ProcessingOrder::O3, SHOTS, GO, SEED);

            sum_w_std += rs.result.avg_magic_weight;
            sum_w_o1 += r1.result.precomp_avg_weight;
            sum_w_o2 += r2.result.precomp_avg_weight;
            sum_w_o3 += r3.result.precomp_avg_weight;

            sum_d_std += rs.result.compiled_depth;
            sum_d_o1 += r1.result.compiled_depth;
            sum_d_o2 += r2.result.compiled_depth;
            sum_d_o3 += r3.result.compiled_depth;

            sum_cx_std += rs.result.compiled_cx;
            sum_cx_o1 += r1.result.compiled_cx;
            sum_cx_o2 += r2.result.compiled_cx;
            sum_cx_o3 += r3.result.compiled_cx;

            sum_t_std += rs.wall_ms;
            sum_t_o1 += r1.wall_ms;
            sum_t_o2 += r2.wall_ms;
            sum_t_o3 += r3.wall_ms;

            sum_layers += r1.result.precomp_num_layers;
            sum_gm_w += r1.result.precomp_avg_gm_weight;
            sum_cm_w += r1.result.precomp_avg_cm_weight;

            cleanup_dir(BENCH_DIR);
        }

        int n = bc.n_circuits;
        double avg_w_std = sum_w_std / n;
        double avg_w_o1 = sum_w_o1 / n;
        double avg_w_o2 = sum_w_o2 / n;
        double avg_w_o3 = sum_w_o3 / n;
        double red_o1 = (avg_w_std > 0) ? 100.0 * (1.0 - avg_w_o1 / avg_w_std) : 0;
        double red_o2 = (avg_w_std > 0) ? 100.0 * (1.0 - avg_w_o2 / avg_w_std) : 0;
        double red_o3 = (avg_w_std > 0) ? 100.0 * (1.0 - avg_w_o3 / avg_w_std) : 0;

        std::cout << std::left << std::setw(18) << bc.label
                  << std::right
                  << std::setw(6) << std::setprecision(1) << sum_t / n
                  << std::setw(9) << std::setprecision(2) << avg_w_std
                  << std::setw(9) << avg_w_o1
                  << std::setw(9) << avg_w_o2
                  << std::setw(9) << avg_w_o3
                  << std::setw(7) << std::setprecision(1) << red_o1 << "%"
                  << std::setw(7) << red_o2 << "%"
                  << std::setw(7) << red_o3 << "%"
                  << std::setw(6) << std::setprecision(1) << sum_layers / n
                  << "\n";
        std::cout << std::setprecision(4);

        BatchStats bs;
        bs.n_circuits = n;
        bs.avg_t_count = sum_t / n;
        bs.avg_weight_std = avg_w_std;
        bs.avg_weight_o1 = avg_w_o1;
        bs.avg_weight_o2 = avg_w_o2;
        bs.avg_weight_o3 = avg_w_o3;
        bs.avg_depth_std = sum_d_std / n;
        bs.avg_depth_o1 = sum_d_o1 / n;
        bs.avg_depth_o2 = sum_d_o2 / n;
        bs.avg_depth_o3 = sum_d_o3 / n;
        bs.avg_cx_std = sum_cx_std / n;
        bs.avg_cx_o1 = sum_cx_o1 / n;
        bs.avg_cx_o2 = sum_cx_o2 / n;
        bs.avg_cx_o3 = sum_cx_o3 / n;
        bs.avg_time_std_ms = sum_t_std / n;
        bs.avg_time_o1_ms = sum_t_o1 / n;
        bs.avg_time_o2_ms = sum_t_o2 / n;
        bs.avg_time_o3_ms = sum_t_o3 / n;
        bs.avg_layers = sum_layers / n;
        bs.avg_gm_weight_o1 = sum_gm_w / n;
        bs.avg_cm_weight_o1 = sum_cm_w / n;
        all_stats.push_back(bs);
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: Depth and CNOT comparison
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 3: Depth and CNOT comparison (from same batches)\n";
    std::cout << "────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(18) << "Batch"
              << std::right
              << std::setw(9) << "D_std"
              << std::setw(9) << "D_O1"
              << std::setw(9) << "D_O2"
              << std::setw(9) << "D_O3"
              << std::setw(10) << "CX_std"
              << std::setw(10) << "CX_O1"
              << std::setw(10) << "CX_O2"
              << std::setw(10) << "CX_O3"
              << "\n";
    std::cout << std::string(94, '-') << "\n";

    for (size_t b = 0; b < all_stats.size(); ++b) {
        auto& bs = all_stats[b];
        std::cout << std::left << std::setw(18) << batches[b].label
                  << std::right
                  << std::setw(9) << std::setprecision(1) << bs.avg_depth_std
                  << std::setw(9) << bs.avg_depth_o1
                  << std::setw(9) << bs.avg_depth_o2
                  << std::setw(9) << bs.avg_depth_o3
                  << std::setw(10) << bs.avg_cx_std
                  << std::setw(10) << bs.avg_cx_o1
                  << std::setw(10) << bs.avg_cx_o2
                  << std::setw(10) << bs.avg_cx_o3
                  << "\n";
    }
    std::cout << std::setprecision(4) << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 4: GM vs CM weight breakdown (O1)
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 4: GM vs CM weight breakdown (O1)\n";
    std::cout << "────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(18) << "Batch"
              << std::right
              << std::setw(10) << "avg_GM_w"
              << std::setw(10) << "avg_CM_w"
              << std::setw(10) << "avg_all_w"
              << std::setw(10) << "Cor2_bnd"
              << std::setw(6) << "OK?"
              << "\n";
    std::cout << std::string(64, '-') << "\n";

    for (size_t b = 0; b < all_stats.size(); ++b) {
        auto& bs = all_stats[b];
        // Corollary 2 bound: 3t/4 + 1/2
        double cor2 = 0.75 * bs.avg_t_count + 0.5;
        bool ok = bs.avg_weight_o1 <= cor2 + 0.01;  // small tolerance

        std::cout << std::left << std::setw(18) << batches[b].label
                  << std::right
                  << std::setw(10) << std::setprecision(3) << bs.avg_gm_weight_o1
                  << std::setw(10) << bs.avg_cm_weight_o1
                  << std::setw(10) << bs.avg_weight_o1
                  << std::setw(10) << cor2
                  << std::setw(6) << (ok ? "YES" : "NO")
                  << "\n";
    }
    std::cout << std::setprecision(4) << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 5: Overhead profiling
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 5: Overhead profiling (wall time)\n";
    std::cout << "────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(18) << "Batch"
              << std::right
              << std::setw(10) << "T_std(ms)"
              << std::setw(10) << "T_O1(ms)"
              << std::setw(10) << "T_O2(ms)"
              << std::setw(10) << "T_O3(ms)"
              << std::setw(9) << "OH_O1%"
              << std::setw(9) << "OH_O2%"
              << std::setw(9) << "OH_O3%"
              << "\n";
    std::cout << std::string(85, '-') << "\n";

    for (size_t b = 0; b < all_stats.size(); ++b) {
        auto& bs = all_stats[b];
        double oh_o1 = (bs.avg_time_std_ms > 0) ?
            100.0 * (bs.avg_time_o1_ms / bs.avg_time_std_ms - 1.0) : 0;
        double oh_o2 = (bs.avg_time_std_ms > 0) ?
            100.0 * (bs.avg_time_o2_ms / bs.avg_time_std_ms - 1.0) : 0;
        double oh_o3 = (bs.avg_time_std_ms > 0) ?
            100.0 * (bs.avg_time_o3_ms / bs.avg_time_std_ms - 1.0) : 0;

        std::cout << std::left << std::setw(18) << batches[b].label
                  << std::right
                  << std::setw(10) << std::setprecision(1) << bs.avg_time_std_ms
                  << std::setw(10) << bs.avg_time_o1_ms
                  << std::setw(10) << bs.avg_time_o2_ms
                  << std::setw(10) << bs.avg_time_o3_ms
                  << std::setw(8) << std::setprecision(1) << oh_o1 << "%"
                  << std::setw(8) << oh_o2 << "%"
                  << std::setw(8) << oh_o3 << "%"
                  << "\n";
    }
    std::cout << std::setprecision(4) << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 6: Greedy on top of 1WQC
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 6: Greedy optimizer on top of 1WQC (O1)\n";
    std::cout << "────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(18) << "Circuit"
              << std::right
              << std::setw(10) << "W(go=0)"
              << std::setw(10) << "W(go=1)"
              << std::setw(10) << "W(go=2)"
              << std::setw(10) << "W(go=3)"
              << "\n";
    std::cout << std::string(58, '-') << "\n";

    // Use a few random circuits for this test.
    std::mt19937 greedy_rng(999);
    for (int i = 0; i < 5; ++i) {
        std::string name = "greedy_test_" + std::to_string(i);
        int tc = generate_random_circuit(BENCH_DIR, name, 5, 30, 0.3, 0.3, greedy_rng);
        (void)tc;

        double weights[4];
        for (int go = 0; go <= 3; ++go) {
            auto r = timed_run_1wqc(BENCH_DIR, name, ProcessingOrder::O1, SHOTS, go, SEED);
            weights[go] = r.result.precomp_avg_weight;
        }

        std::cout << std::left << std::setw(18) << name
                  << std::right
                  << std::setw(10) << std::setprecision(3) << weights[0]
                  << std::setw(10) << weights[1]
                  << std::setw(10) << weights[2]
                  << std::setw(10) << weights[3]
                  << "\n";

        cleanup_dir(BENCH_DIR);
    }
    std::cout << std::setprecision(4) << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 7: Scaling with T-count (fixed 10 qubits)
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 7: Weight vs T-count (10 qubits, varying T density)\n";
    std::cout << "────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(8) << "t_prob"
              << std::right
              << std::setw(6) << "avg_t"
              << std::setw(9) << "W_std"
              << std::setw(9) << "W_O1"
              << std::setw(8) << "red%"
              << std::setw(10) << "Cor2_bnd"
              << "\n";
    std::cout << std::string(50, '-') << "\n";

    double t_probs[] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    std::mt19937 scale_rng(12345);

    for (double tp : t_probs) {
        int nc = 10;
        double sum_t = 0, sum_w_std = 0, sum_w_o1 = 0;
        for (int i = 0; i < nc; ++i) {
            std::string name = "scale_" + std::to_string(int(tp * 100)) + "_" + std::to_string(i);
            int tc = generate_random_circuit(BENCH_DIR, name, 10, 40, tp, 0.3, scale_rng);
            sum_t += tc;

            auto rs = timed_run_pbc(BENCH_DIR, name, SHOTS, GO, SEED);
            auto r1 = timed_run_1wqc(BENCH_DIR, name, ProcessingOrder::O1, SHOTS, GO, SEED);

            sum_w_std += rs.result.avg_magic_weight;
            sum_w_o1 += r1.result.precomp_avg_weight;
            cleanup_dir(BENCH_DIR);
        }
        double at = sum_t / nc;
        double ws = sum_w_std / nc;
        double wo1 = sum_w_o1 / nc;
        double red = (ws > 0) ? 100.0 * (1.0 - wo1 / ws) : 0;
        double cor2 = 0.75 * at + 0.5;

        std::cout << std::left << std::setw(8) << std::setprecision(1) << tp
                  << std::right
                  << std::setw(6) << at
                  << std::setw(9) << std::setprecision(2) << ws
                  << std::setw(9) << wo1
                  << std::setw(7) << std::setprecision(1) << red << "%"
                  << std::setw(10) << std::setprecision(2) << cor2
                  << "\n";
    }
    std::cout << std::setprecision(4) << "\n";

    // ═══════════════════════════════════════════════════════════
    std::cout << "================================================================\n";
    std::cout << " 1WQC BENCHMARK COMPLETE\n";
    std::cout << "================================================================\n";

    // Cleanup temp directory.
    std::filesystem::remove_all(BENCH_DIR);

    return 0;
}
