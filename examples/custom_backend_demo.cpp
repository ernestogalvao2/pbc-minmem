// examples/custom_backend_demo.cpp — Minimal LiveBackend integration example.
//
// Demonstrates how an HPC / QPU developer subclasses LiveBackend (4 callbacks)
// to couple PBC-MinMem's adaptive controller with a hardware timing model
// (trapped-ion, neutral-atom, superconducting, or fault-tolerant logical QPU).
//
// Build and run from the repository root:
//   make demo-adapter
//   ./build/demo_adapter examples/large/ tfim1d_100_3 --pivot-policy oldest

#include "../src/hw_report.h"
#include "../src/pbc_compiler.h"
#include "../src/profiling_backend.h"
#include "../src/rot_reduce.h"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <dir> <circuit> [--shots N] [--pivot-policy newest|oldest|deadline|weighted|lookahead|hw-aware] [--two-sided|--reorder]\n";
        return 1;
    }
    std::string dir = argv[1];
    if (!dir.empty() && dir.back() != '/') dir += '/';
    std::string circuit = argv[2];
    int shots = 10;
    int group_mode = 4; // default --reorder
    PivotPolicy pol = PivotPolicy::Oldest;

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shots") == 0 && i + 1 < argc) {
            shots = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--pivot-policy") == 0 && i + 1 < argc) {
            pol = parse_pivot_policy(argv[++i]);
        } else if (std::strcmp(argv[i], "--two-sided") == 0) {
            group_mode = 3;
        } else if (std::strcmp(argv[i], "--reorder") == 0) {
            group_mode = 4;
        }
    }

    QuCirc::group_mode_default() = group_mode;
    pivot_policy_default() = pol;

    // 1. Compile circuit once offline (no qubits allocated yet).
    QuCirc qc(dir, circuit);
    const MsiResult msi = qc.msi_circuit(dir, "MSI_demo", false);

    // 2. Single-pass controller latency + 5-platform hardware scorecard (unified event clock).
    NullBackend null_dev;
    ProfilingBackend prof(null_dev, "null-controller");
    HwReportBackend hwr(prof);
    run_pbc_mbqc_prebuilt(dir, circuit, "MSI_demo", "Demo_out", "Demo_res",
                          shots, 0, false, -1, 7, 1, false, 20,
                          SvMode::Compressed, &msi, &hwr);

    std::cout << "Circuit: " << dir << circuit << ".qasm"
              << "  (pivot=" << pivot_policy_name(pol)
              << ", shots=" << shots << ")\n"
              << "Peak live magic qubits: " << prof.peak_live()
              << "  |  Prepared/shot: " << (prof.prepared_qubits() / std::max<uint64_t>(1, prof.sessions()))
              << "  |  Reads/shot: " << (prof.read_release() / std::max<uint64_t>(1, prof.sessions()))
              << " (explicit conditional-Clifford reads: " << (prof.feedback_reads() / std::max<uint64_t>(1, prof.sessions())) << ")\n"
              << "Qubit lifetime (steps): mean=" << std::fixed << std::setprecision(2)
              << prof.mean_qubit_lifetime_steps()
              << ", max=" << prof.max_qubit_lifetime_steps() << "\n";
    prof.report_line(std::cout);

    // Unified single-clock scorecard (default_hardware_profiles; logical T_L = 10 s for d=17).
    const double ctrl_p50 = prof.inter_step_count() > 0 ? prof.inter_step_p50_us() : 5.0;
    hwr.print_table(std::cout, ctrl_p50);
    return 0;
}
