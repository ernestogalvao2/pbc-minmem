// bench_nullspace.cpp — micro-benchmark for BitMatrix nullspace vs old approach.
// Measures the PBC compilation loop (which is dominated by nullspace calls)
// on circuits with increasing T-count.
// [OPT FORK]

#include "../src/pbc_compiler.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

// Generate a random Clifford+T circuit biased heavily toward T gates.
static std::string generate_t_heavy_circuit(int n_qubits, int n_gates,
                                             unsigned seed) {
    std::mt19937 rng(seed);
    std::string qasm;
    qasm += "OPENQASM 2.0;\ninclude \"qelib1.h\";\n";
    qasm += "qreg q[" + std::to_string(n_qubits) + "];\n";
    qasm += "creg c[" + std::to_string(n_qubits) + "];\n";

    std::uniform_int_distribution<int> gate_dist(0, 9);
    std::uniform_int_distribution<int> qubit_dist(0, n_qubits - 1);

    for (int g = 0; g < n_gates; ++g) {
        int gate = gate_dist(rng);
        int q1 = qubit_dist(rng);

        if (gate <= 1) {
            qasm += "h q[" + std::to_string(q1) + "];\n";
        } else if (gate <= 6) {  // 50% T gates
            qasm += "t q[" + std::to_string(q1) + "];\n";
        } else if (gate <= 7) {
            qasm += "s q[" + std::to_string(q1) + "];\n";
        } else {
            int q2 = qubit_dist(rng);
            while (q2 == q1) q2 = qubit_dist(rng);
            qasm += "cx q[" + std::to_string(q1) + "],q["
                  + std::to_string(q2) + "];\n";
        }
    }

    for (int q = 0; q < n_qubits; ++q)
        qasm += "measure q[" + std::to_string(q) + "] -> c["
              + std::to_string(q) + "];\n";

    return qasm;
}

int main() {
    namespace fs = std::filesystem;

    std::cout << "\n=== Nullspace / PBC compilation benchmark ===\n";
    std::cout << "Each row: single-threaded dummy PBC, 4096 shots.\n";
    std::cout << "The compilation loop calls nullspace() once per measurement per shot.\n\n";

    std::string bench_dir = "/tmp/pbc_bench_nullspace/";
    fs::create_directories(bench_dir);

    struct Config {
        int n_qubits;
        int n_gates;
    };

    std::vector<Config> configs = {
        {3, 20},   // ~5-8 T gates after optimization
        {3, 40},   // ~10-15 T gates
        {3, 60},   // ~15-20 T gates
        {4, 30},   // 4 qubits
        {4, 50},   // more T gates
        {4, 80},   // heavy
        {5, 40},   // 5 qubits
        {5, 70},   // heavy
        {5, 100},  // very heavy
    };

    printf("%-30s  %6s  %6s  %10s  %12s\n",
           "Circuit", "T-cnt", "mmts", "time(s)", "us/shot");
    printf("%s\n", std::string(72, '-').c_str());

    int shots = 4096;

    for (size_t ci = 0; ci < configs.size(); ++ci) {
        auto& cfg = configs[ci];
        std::string circuit_name = "bench_ns_" + std::to_string(ci);
        std::string qasm = generate_t_heavy_circuit(cfg.n_qubits, cfg.n_gates,
                                                     100 + static_cast<unsigned>(ci));
        {
            std::ofstream f(bench_dir + circuit_name + ".qasm");
            f << qasm;
        }

        char label[64];
        snprintf(label, sizeof(label), "%dq/%dg T-heavy", cfg.n_qubits, cfg.n_gates);

        try {
            auto t0 = std::chrono::steady_clock::now();
            auto result = run_pbc(bench_dir, circuit_name, "MSI_ns",
                                  "Comp_ns", "Res_ns",
                                  shots, 0, true, -1, 42, 1);
            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(t1 - t0).count();

            printf("%-30s  %6d  %6d  %10.4f  %12.1f\n",
                   label, result.t_count, result.nr_mmts,
                   dt, dt / shots * 1e6);
        } catch (const std::exception& e) {
            printf("%-30s  ERROR: %s\n", label, e.what());
        }
    }

    fs::remove_all(bench_dir);
    std::cout << "\nDone.\n";
    return 0;
}
