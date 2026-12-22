// bench_dp_fair.cpp — Evaluate exact DP, beam-only (B=30), greedy-only,
// qubit-reuse-only, and combined --reorder on the IDENTICAL post-reduction event DAG.
//
// Usage: ./build/bench_dp_fair <circuit.qasm> [--complete-readouts off|z|xyz|joint|0..3] [--dp-limit N]

#include "../src/qasm_parser.h"
#include "../src/rot_reduce.h"

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

static int parse_complete_mode(const std::string& val) {
    if (val == "off" || val == "0") return 0;
    if (val == "z" || val == "1") return 1;
    if (val == "xyz" || val == "2") return 2;
    if (val == "joint" || val == "3") return 3;
    std::cerr << "Invalid --complete-readouts value: " << val << " (expected off|z|xyz|joint or 0..3)\n";
    std::exit(1);
}

static long parse_positive_long(const std::string& val, const char* flag) {
    long out = 0;
    const char* b = val.data();
    const char* e = b + val.size();
    auto res = std::from_chars(b, e, out);
    if (res.ec != std::errc{} || res.ptr != e || out <= 0) {
        std::cerr << "Invalid " << flag << " value: " << val << "\n";
        std::exit(1);
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <circuit.qasm> [--complete-readouts off|z|xyz|joint|0..3] [--dp-limit N]\n";
        return 1;
    }
    const std::string first(argv[1]);
    if (first == "-h" || first == "--help") {
        std::cout << "Usage: " << argv[0] << " <circuit.qasm> [--complete-readouts off|z|xyz|joint|0..3] [--dp-limit N]\n";
        return 0;
    }
    const std::filesystem::path p(first);
    int complete_mode = 0;
    long dp_limit = 250000;
    for (int i = 2; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: " << argv[0] << " <circuit.qasm> [--complete-readouts off|z|xyz|joint|0..3] [--dp-limit N]\n";
            return 0;
        } else if (arg == "--complete-readouts") {
            if (i + 1 >= argc) { std::cerr << "Missing value for --complete-readouts\n"; return 1; }
            complete_mode = parse_complete_mode(argv[++i]);
        } else if (arg == "--dp-limit") {
            if (i + 1 >= argc) { std::cerr << "Missing value for --dp-limit\n"; return 1; }
            dp_limit = parse_positive_long(argv[++i], "--dp-limit");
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
