// bench_threading.cpp — benchmark multi-threaded shots on synthetic circuits.
// Generates random Clifford+T circuits of increasing size, runs PBC with
// 1, 2, 4, and 8 threads, and reports wall time + speedup.
// [OPT FORK]

#include "../src/pbc_compiler.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

// Generate a random Clifford+T circuit on n_qubits with n_gates gates.
// Ensures at least one T gate and one measurement per qubit.
static std::string generate_random_circuit(int n_qubits, int n_gates,
                                           unsigned seed) {
    std::mt19937 rng(seed);
    std::string qasm;
    qasm += "OPENQASM 2.0;\ninclude \"qelib1.h\";\n";
    qasm += "qreg q[" + std::to_string(n_qubits) + "];\n";
    qasm += "creg c[" + std::to_string(n_qubits) + "];\n";

    // Gate pool: h, t, s, cx (weighted toward T for heavier circuits)
    std::uniform_int_distribution<int> gate_dist(0, 9);
    std::uniform_int_distribution<int> qubit_dist(0, n_qubits - 1);

    bool has_t = false;
    for (int g = 0; g < n_gates; ++g) {
        int gate = gate_dist(rng);
        int q1 = qubit_dist(rng);

        if (gate <= 2) {  // 30% H
            qasm += "h q[" + std::to_string(q1) + "];\n";
        } else if (gate <= 5) {  // 30% T
            qasm += "t q[" + std::to_string(q1) + "];\n";
            has_t = true;
        } else if (gate <= 7) {  // 20% S
            qasm += "s q[" + std::to_string(q1) + "];\n";
        } else {  // 20% CX
            int q2 = qubit_dist(rng);
            while (q2 == q1) q2 = qubit_dist(rng);
            qasm += "cx q[" + std::to_string(q1) + "],q["
                  + std::to_string(q2) + "];\n";
        }
    }

    // Ensure at least one T gate
    if (!has_t) {
        qasm += "t q[0];\n";
    }

    // Measurements
    for (int q = 0; q < n_qubits; ++q) {
        qasm += "measure q[" + std::to_string(q) + "] -> c["
              + std::to_string(q) + "];\n";
    }

    return qasm;
}

struct BenchConfig {
    std::string label;
    int n_qubits;
    int n_gates;
    int shots;
    bool dummy;
};

int main() {
    namespace fs = std::filesystem;

    int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    std::cout << "\n=== Threading Benchmark ===\n";
    std::cout << "Hardware concurrency: " << hw_threads << " threads\n\n";

    // Create temp directory for benchmark circuits
    std::string bench_dir = "/tmp/pbc_bench_threading/";
    fs::create_directories(bench_dir);

    std::vector<BenchConfig> configs = {
        {"3q/30g  dummy  4096 shots", 3, 30, 4096, true},
        {"4q/40g  dummy  4096 shots", 4, 40, 4096, true},
        {"5q/50g  dummy  4096 shots", 5, 50, 4096, true},
        {"3q/30g  sttvec 4096 shots", 3, 30, 4096, false},
        {"4q/40g  sttvec 2048 shots", 4, 40, 2048, false},
        {"5q/50g  sttvec 1024 shots", 5, 50, 1024, false},
    };

    std::vector<int> thread_counts = {1, 2, 4};
    if (hw_threads >= 8) thread_counts.push_back(8);

    // Print header
    printf("%-32s", "Circuit");
    for (int t : thread_counts)
        printf("  %dt (s)  ", t);
    printf("  speedup(max)\n");
    printf("%s\n", std::string(32 + thread_counts.size() * 11 + 14, '-').c_str());

    for (size_t ci = 0; ci < configs.size(); ++ci) {
        const auto& cfg = configs[ci];

        // Generate and write circuit
        std::string qasm = generate_random_circuit(cfg.n_qubits, cfg.n_gates,
                                                    42 + static_cast<unsigned>(ci));
        std::string circuit_name = "bench_" + std::to_string(ci);
        {
            std::ofstream f(bench_dir + circuit_name + ".qasm");
            f << qasm;
        }

        printf("%-32s", cfg.label.c_str());
        fflush(stdout);

        std::vector<double> times;
        for (int nt : thread_counts) {
            auto t0 = std::chrono::steady_clock::now();
            try {
                run_pbc(bench_dir, circuit_name, "MSI_bench_" + std::to_string(ci),
                        "Comp_bench", "Res_bench",
                        cfg.shots, 0, cfg.dummy, -1, 42, nt);
            } catch (const std::exception& e) {
                printf("  ERROR: %s\n", e.what());
                times.push_back(-1);
                continue;
            }
            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(t1 - t0).count();
            times.push_back(dt);
            printf("  %7.3f  ", dt);
            fflush(stdout);
        }

        if (!times.empty() && times[0] > 0 && times.back() > 0) {
            printf("  %.1fx", times[0] / times.back());
        }
        printf("\n");
    }

    // Cleanup
    fs::remove_all(bench_dir);

    std::cout << "\nDone.\n";
    return 0;
}
