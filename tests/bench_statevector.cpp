// bench_statevector.cpp — Benchmark + correctness check for the C++ statevector
// simulator.  Reads a circuit from a simple text file, simulates it, outputs
// the final statevector and timing.
//
// Circuit file format (one gate per line):
//   H <q>
//   T <q>
//   TDG <q>
//   S <q>
//   X <q>
//   CX <ctrl> <tgt>
//
// Usage:
//   bench_statevector <n_qubits> <circuit_file> <output_file> [reps]
//
// Output file: binary, 2^n_qubits complex doubles (real, imag interleaved).
// Stdout: JSON with timing info.

#include "../src/statevector.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct Gate {
    int type;  // 0=H, 1=T, 2=TDG, 3=S, 4=X, 5=CX
    int q0;
    int q1;    // only for CX
};

static std::vector<Gate> read_circuit(const std::string& path) {
    std::vector<Gate> gates;
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "Cannot open circuit file: " << path << std::endl;
        std::exit(1);
    }
    std::string name;
    while (f >> name) {
        Gate g{};
        if (name == "H")        { g.type = 0; f >> g.q0; }
        else if (name == "T")   { g.type = 1; f >> g.q0; }
        else if (name == "TDG") { g.type = 2; f >> g.q0; }
        else if (name == "S")   { g.type = 3; f >> g.q0; }
        else if (name == "X")   { g.type = 4; f >> g.q0; }
        else if (name == "CX")  { g.type = 5; f >> g.q0 >> g.q1; }
        else {
            std::cerr << "Unknown gate: " << name << std::endl;
            std::exit(1);
        }
        gates.push_back(g);
    }
    return gates;
}

static void apply_circuit(Statevector& sv, const std::vector<Gate>& gates) {
    for (auto& g : gates) {
        switch (g.type) {
            case 0: sv.h(g.q0); break;
            case 1: sv.t(g.q0); break;
            case 2: sv.tdg(g.q0); break;
            case 3: sv.s(g.q0); break;
            case 4: sv.x(g.q0); break;
            case 5: sv.cx(g.q0, g.q1); break;
        }
    }
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: bench_statevector <n_qubits> <circuit_file> "
                     "<output_file> [reps]" << std::endl;
        return 1;
    }

    int n_qubits = std::atoi(argv[1]);
    std::string circuit_file = argv[2];
    std::string output_file = argv[3];
    int reps = (argc >= 5) ? std::atoi(argv[4]) : 1;

    auto gates = read_circuit(circuit_file);

    // Warm up
    {
        Statevector sv(n_qubits);
        apply_circuit(sv, gates);
    }

    // Timed runs (last run's state is kept for output)
    Statevector sv(n_qubits);
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < reps; ++r) {
        sv = Statevector(n_qubits);
        apply_circuit(sv, gates);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    // Write statevector to binary file (real, imag interleaved as doubles)
    {
        std::ofstream out(output_file, std::ios::binary);
        for (auto& a : sv.amps) {
            double re = a.real(), im = a.imag();
            out.write(reinterpret_cast<const char*>(&re), sizeof(double));
            out.write(reinterpret_cast<const char*>(&im), sizeof(double));
        }
    }

    // JSON output
    std::cout << std::setprecision(9);
    std::cout << "{\"depth\": " << gates.size()
              << ", \"time_s\": " << elapsed / reps
              << ", \"reps\": " << reps
              << ", \"n_qubits\": " << n_qubits
              << "}" << std::endl;

    return 0;
}
