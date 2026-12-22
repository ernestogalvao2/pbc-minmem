// bench_dp_fair.cpp — Evaluate exact DP, beam-only (B=30), greedy-only,
// qubit-reuse-only, and combined --reorder on the IDENTICAL post-reduction event DAG.
//
// Usage: ./build/bench_dp_fair <circuit.qasm> [--complete-readouts 0..3] [--dp-limit N]

#include "../src/qasm_parser.h"
#include "../src/rot_reduce.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <circuit.qasm> [--complete-readouts 0..3] [--dp-limit N]\n";
        return 1;
    }
    const std::filesystem::path p(argv[1]);
    int complete_mode = 0;
    long dp_limit = 250000;
    for (int i = 2; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--complete-readouts" && i + 1 < argc) {
            complete_mode = std::atoi(argv[++i]);
        } else if (arg == "--dp-limit" && i + 1 < argc) {
            dp_limit = std::atol(argv[++i]);
        } else {
            std::cerr << "Unknown arg: " << arg << "\n";
            return 1;
        }
    }
    const std::string dir = p.parent_path().empty() ? "./" : (p.parent_path().string() + "/");
    const std::string stem = p.stem().string();
    ReorderAudit au;
    QuCirc qc(dir, stem);
    qc.set_group_mode(4);
    qc.set_free_gadgets(false);
    qc.set_complete_readouts(complete_mode);
    set_active_reorder_audit(&au, dp_limit);
    (void)qc.msi_circuit("", "", false);
    set_active_reorder_audit(nullptr);

    std::cout << "{\"n\":" << au.n_qubits
              << ",\"t_in\":" << au.t_in
              << ",\"k_events\":" << au.k_events
              << ",\"magic_out\":" << au.magic_out
              << ",\"input_peak\":" << au.input_peak
              << ",\"dp_solved\":" << (au.dp_solved ? "true" : "false")
              << ",\"dp_prefixes\":" << au.dp_prefixes
              << ",\"dp_ms\":" << au.dp_ms
              << ",\"dp_peak\":" << au.dp_peak
              << ",\"beam_width\":" << au.beam_width
              << ",\"beam_only_peak\":" << au.beam_only_peak
              << ",\"greedy_only_peak\":" << au.greedy_only_peak
              << ",\"qreuse_only_peak\":" << au.qreuse_only_peak
              << ",\"combined_peak\":" << au.combined_peak
              << ",\"gap_beam\":" << (au.dp_solved ? (au.beam_only_peak - au.dp_peak) : -1)
              << ",\"gap_combined\":" << (au.dp_solved ? (au.combined_peak - au.dp_peak) : -1)
              << "}\n";
    return 0;
}
