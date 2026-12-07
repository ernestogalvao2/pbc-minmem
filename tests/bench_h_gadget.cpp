// bench_h_gadget.cpp — H-gadgetization benchmark.
// [OPT FORK]
//
// Measures the effect of H-gadgetization on T-count reduction by comparing
// three pipelines:
//   (a) standard:   optimize_t_count (phase-poly + local)
//   (b) h-gadget:   gadgetize_internal_h + optimize_t_count + insert corrections
//   (c) delta:      additional T reduction from H-gadgetization
//
// Also measures ancilla overhead (extra qubits) and H-simplification effectiveness.

#include "../src/h_gadget.h"
#include "../src/phase_poly.h"
#include "../src/t_opt.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// ─── Helpers ───

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

static int count_t(const std::vector<std::string>& circuit) {
    int n = 0;
    for (const auto& line : circuit) {
        if (sw(line, "t ") || sw(line, "tdg ")) ++n;
    }
    return n;
}

static int count_h(const std::vector<std::string>& circuit) {
    int n = 0;
    for (const auto& line : circuit) {
        if (sw(line, "h ")) ++n;
    }
    return n;
}

static int count_cx(const std::vector<std::string>& circuit) {
    int n = 0;
    for (const auto& line : circuit) {
        if (sw(line, "cx ")) ++n;
    }
    return n;
}

// ─── Circuit generators (matching bench_phase_poly.cpp) ───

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

// Toffoli decomposition (7 T/Tdg, 2 H gates internal).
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

// Compute-uncompute: T gates applied in compute phase, Tdg in reverse.
// Single region between initial and final H layers — but with H between
// compute and uncompute phases.
static void generate_compute_uncompute_with_h(
        int n_qubits, int depth,
        std::mt19937& rng,
        std::vector<std::string>& circuit) {
    circuit.clear();
    circuit.push_back("qreg q_stab[" + std::to_string(n_qubits) + "];");
    circuit.push_back("creg c_stab[" + std::to_string(n_qubits) + "];");

    std::uniform_int_distribution<int> qubit(0, n_qubits - 1);

    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("h q_stab[" + std::to_string(q) + "];");

    // Compute: CX + T gates
    std::vector<std::string> compute_cxs;
    std::vector<int> compute_t_qubits;
    for (int d = 0; d < depth; ++d) {
        if (n_qubits >= 2) {
            int c = qubit(rng), t = qubit(rng);
            while (t == c) t = qubit(rng);
            std::string gate = "cx q_stab[" + std::to_string(c) +
                               "],q_stab[" + std::to_string(t) + "];";
            circuit.push_back(gate);
            compute_cxs.push_back(gate);
        }
        int q = qubit(rng);
        circuit.push_back("t q_stab[" + std::to_string(q) + "];");
        compute_t_qubits.push_back(q);
    }

    // H barrier between compute and uncompute
    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("h q_stab[" + std::to_string(q) + "];");

    // Uncompute: reverse CX + Tdg on same qubits
    for (int d = depth - 1; d >= 0; --d) {
        circuit.push_back("tdg q_stab[" + std::to_string(compute_t_qubits[d]) + "];");
        if (n_qubits >= 2 && d < static_cast<int>(compute_cxs.size()))
            circuit.push_back(compute_cxs[d]);
    }

    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("h q_stab[" + std::to_string(q) + "];");

    for (int q = 0; q < n_qubits; ++q)
        circuit.push_back("measure q_stab[" + std::to_string(q) +
                          "] -> c_stab[" + std::to_string(q) + "];");
}

// ─── Benchmark result ───

struct HGBenchResult {
    int t_original;
    int h_original;
    int cx_original;
    int q_original;
    // Standard pipeline (no H-gadgetization)
    int t_standard;
    int cx_standard;
    // H-gadget pipeline
    int h_after_simplify;
    int h_internal;       // internal H gates gadgetized
    int ancillas_added;
    int t_hgadget;
    int cx_hgadget;
    int q_hgadget;
};

static HGBenchResult run_benchmark(std::vector<std::string> circuit, int q_count) {
    HGBenchResult r;
    r.t_original = count_t(circuit);
    r.h_original = count_h(circuit);
    r.cx_original = count_cx(circuit);
    r.q_original = q_count;

    // (a) Standard pipeline.
    {
        auto circ = circuit;
        int tc = r.t_original;
        optimize_t_count(circ, tc);
        r.t_standard = tc;
        r.cx_standard = count_cx(circ);
    }

    // (b) H-gadget pipeline.
    {
        auto circ = circuit;
        auto hg = gadgetize_internal_h(circ, q_count);
        circ = std::move(hg.circuit_list);

        r.h_after_simplify = count_h(circ);
        r.h_internal = hg.num_ancillas;
        r.ancillas_added = hg.num_ancillas;
        r.q_hgadget = hg.expanded_q_count;

        int tc = count_t(circ);
        optimize_t_count(circ, tc);

        insert_h_gadget_measurements(circ, hg);

        r.t_hgadget = tc;
        r.cx_hgadget = count_cx(circ);
    }

    return r;
}

// ═══════════════════════════════════════════════════════════
int main() {
    std::cout << std::fixed;

    const int N_CIRCUITS = 20;
    const unsigned SEED = 98765;

    std::cout << "================================================================\n";
    std::cout << " H-GADGETIZATION BENCHMARK\n";
    std::cout << "================================================================\n";
    std::cout << "Circuits per config: " << N_CIRCUITS << "\n";
    std::cout << "Compares: standard (PP+local) vs H-gadget (H-gad+PP+local)\n\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: Random circuits — T-count reduction by H density
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 1: H-gadgetization vs H-gate density\n";
    std::cout << "   10 qubits, 50 T gates, CX prob=0.30\n";
    std::cout << "   Varying H fraction to see where H-gadgetization helps.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<double> h_fracs = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};

    std::cout << std::left << std::setw(7) << "H_frc"
              << std::right
              << std::setw(5) << "t_in"
              << std::setw(5) << "H_in"
              << std::setw(6) << "t_std"
              << std::setw(6) << "t_hg"
              << std::setw(7) << "%std"
              << std::setw(7) << "%hg"
              << std::setw(7) << "delta"
              << std::setw(5) << "anc"
              << std::setw(6) << "q_hg"
              << "\n";
    std::cout << std::string(63, '-') << "\n";

    for (double hf : h_fracs) {
        double s_t_in = 0, s_h_in = 0;
        double s_t_std = 0, s_t_hg = 0;
        double s_anc = 0, s_q_hg = 0;

        std::mt19937 rng(SEED);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(10, 50, 0.30, hf, rng, circuit);
            auto r = run_benchmark(std::move(circuit), 10);
            s_t_in += r.t_original;
            s_h_in += r.h_original;
            s_t_std += r.t_standard;
            s_t_hg += r.t_hgadget;
            s_anc += r.ancillas_added;
            s_q_hg += r.q_hgadget;
        }

        double t_in = s_t_in / N_CIRCUITS;
        double h_in = s_h_in / N_CIRCUITS;
        double t_std = s_t_std / N_CIRCUITS;
        double t_hg = s_t_hg / N_CIRCUITS;
        double pct_std = 100.0 * (t_in - t_std) / t_in;
        double pct_hg = 100.0 * (t_in - t_hg) / t_in;
        double delta = pct_hg - pct_std;

        std::cout << std::left << std::setw(7) << std::setprecision(1) << hf
                  << std::right
                  << std::setw(5) << std::setprecision(0) << t_in
                  << std::setw(5) << std::setprecision(0) << h_in
                  << std::setw(6) << std::setprecision(1) << t_std
                  << std::setw(6) << std::setprecision(1) << t_hg
                  << std::setw(6) << std::setprecision(1) << pct_std << "%"
                  << std::setw(6) << std::setprecision(1) << pct_hg << "%"
                  << std::setw(6) << std::setprecision(1) << delta << "%"
                  << std::setw(5) << std::setprecision(1) << s_anc / N_CIRCUITS
                  << std::setw(6) << std::setprecision(1) << s_q_hg / N_CIRCUITS
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: Scaling with T-count
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 2: Scaling with T-count (10 qubits, H_frac=0.5, CX=0.3)\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<int> target_ts = {20, 50, 100, 200};

    std::cout << std::left << std::setw(7) << "tgt_t"
              << std::right
              << std::setw(5) << "t_in"
              << std::setw(5) << "H_in"
              << std::setw(6) << "t_std"
              << std::setw(6) << "t_hg"
              << std::setw(7) << "%std"
              << std::setw(7) << "%hg"
              << std::setw(7) << "delta"
              << std::setw(5) << "anc"
              << "\n";
    std::cout << std::string(55, '-') << "\n";

    for (int target_t : target_ts) {
        double s_t_in = 0, s_h_in = 0;
        double s_t_std = 0, s_t_hg = 0;
        double s_anc = 0;

        std::mt19937 rng(SEED);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(10, target_t, 0.30, 0.50, rng, circuit);
            auto r = run_benchmark(std::move(circuit), 10);
            s_t_in += r.t_original;
            s_h_in += r.h_original;
            s_t_std += r.t_standard;
            s_t_hg += r.t_hgadget;
            s_anc += r.ancillas_added;
        }

        double t_in = s_t_in / N_CIRCUITS;
        double t_std = s_t_std / N_CIRCUITS;
        double t_hg = s_t_hg / N_CIRCUITS;
        double pct_std = 100.0 * (t_in - t_std) / t_in;
        double pct_hg = 100.0 * (t_in - t_hg) / t_in;

        std::cout << std::left << std::setw(7) << target_t
                  << std::right
                  << std::setw(5) << std::setprecision(0) << t_in
                  << std::setw(5) << std::setprecision(0) << s_h_in / N_CIRCUITS
                  << std::setw(6) << std::setprecision(1) << t_std
                  << std::setw(6) << std::setprecision(1) << t_hg
                  << std::setw(6) << std::setprecision(1) << pct_std << "%"
                  << std::setw(6) << std::setprecision(1) << pct_hg << "%"
                  << std::setw(6) << std::setprecision(1) << (pct_hg - pct_std) << "%"
                  << std::setw(5) << std::setprecision(1) << s_anc / N_CIRCUITS
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: Scaling with qubit count
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 3: Scaling with qubit count (100 T, H_frac=0.5, CX=0.3)\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::vector<int> qubit_counts = {4, 10, 20, 50};

    std::cout << std::left << std::setw(7) << "q"
              << std::right
              << std::setw(5) << "t_in"
              << std::setw(5) << "H_in"
              << std::setw(6) << "t_std"
              << std::setw(6) << "t_hg"
              << std::setw(7) << "%std"
              << std::setw(7) << "%hg"
              << std::setw(7) << "delta"
              << std::setw(5) << "anc"
              << std::setw(6) << "q_hg"
              << "\n";
    std::cout << std::string(63, '-') << "\n";

    for (int nq : qubit_counts) {
        double s_t_in = 0, s_h_in = 0;
        double s_t_std = 0, s_t_hg = 0;
        double s_anc = 0, s_q_hg = 0;

        std::mt19937 rng(SEED);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(nq, 100, 0.30, 0.50, rng, circuit);
            auto r = run_benchmark(std::move(circuit), nq);
            s_t_in += r.t_original;
            s_h_in += r.h_original;
            s_t_std += r.t_standard;
            s_t_hg += r.t_hgadget;
            s_anc += r.ancillas_added;
            s_q_hg += r.q_hgadget;
        }

        double t_in = s_t_in / N_CIRCUITS;
        double t_std = s_t_std / N_CIRCUITS;
        double t_hg = s_t_hg / N_CIRCUITS;
        double pct_std = 100.0 * (t_in - t_std) / t_in;
        double pct_hg = 100.0 * (t_in - t_hg) / t_in;

        std::cout << std::left << std::setw(7) << nq
                  << std::right
                  << std::setw(5) << std::setprecision(0) << t_in
                  << std::setw(5) << std::setprecision(0) << s_h_in / N_CIRCUITS
                  << std::setw(6) << std::setprecision(1) << t_std
                  << std::setw(6) << std::setprecision(1) << t_hg
                  << std::setw(6) << std::setprecision(1) << pct_std << "%"
                  << std::setw(6) << std::setprecision(1) << pct_hg << "%"
                  << std::setw(6) << std::setprecision(1) << (pct_hg - pct_std) << "%"
                  << std::setw(5) << std::setprecision(1) << s_anc / N_CIRCUITS
                  << std::setw(6) << std::setprecision(1) << s_q_hg / N_CIRCUITS
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 4: H-simplification effectiveness
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 4: H-simplification pre-pass effectiveness\n";
    std::cout << "   How many H gates does the simplification remove?\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(7) << "H_frc"
              << std::right
              << std::setw(6) << "H_in"
              << std::setw(8) << "H_simp"
              << std::setw(6) << "H_int"
              << std::setw(8) << "%elim"
              << "\n";
    std::cout << std::string(35, '-') << "\n";

    for (double hf : h_fracs) {
        if (hf < 0.01) continue;  // skip h_frac=0

        double s_h_in = 0, s_h_simp = 0, s_h_int = 0;

        std::mt19937 rng(SEED);
        for (int c = 0; c < N_CIRCUITS; ++c) {
            std::vector<std::string> circuit;
            generate_circuit(10, 50, 0.30, hf, rng, circuit);
            int h_in = count_h(circuit);
            auto hg = gadgetize_internal_h(circuit, 10);
            int h_after = count_h(hg.circuit_list);
            s_h_in += h_in;
            s_h_simp += h_after;
            s_h_int += hg.num_ancillas;
        }

        double h_in = s_h_in / N_CIRCUITS;
        double h_simp = s_h_simp / N_CIRCUITS;
        double h_int = s_h_int / N_CIRCUITS;
        double pct_elim = (h_in > 0) ? 100.0 * (h_in - h_simp - h_int) / h_in : 0;

        std::cout << std::left << std::setw(7) << std::setprecision(1) << hf
                  << std::right
                  << std::setw(6) << std::setprecision(1) << h_in
                  << std::setw(8) << std::setprecision(1) << h_simp
                  << std::setw(6) << std::setprecision(1) << h_int
                  << std::setw(7) << std::setprecision(1) << pct_elim << "%"
                  << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 5: Structured circuits
    // ═══════════════════════════════════════════════════════════

    std::cout << "\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 5: Structured circuits\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::cout << std::left << std::setw(24) << "Circuit"
              << std::right
              << std::setw(5) << "q"
              << std::setw(5) << "t_in"
              << std::setw(5) << "H_in"
              << std::setw(6) << "t_std"
              << std::setw(6) << "t_hg"
              << std::setw(7) << "%std"
              << std::setw(7) << "%hg"
              << std::setw(7) << "delta"
              << std::setw(5) << "anc"
              << "\n";
    std::cout << std::string(77, '-') << "\n";

    auto print_structured = [](const char* name, int nq, const HGBenchResult& r) {
        double pct_std = (r.t_original > 0) ?
            100.0 * (r.t_original - r.t_standard) / r.t_original : 0;
        double pct_hg = (r.t_original > 0) ?
            100.0 * (r.t_original - r.t_hgadget) / r.t_original : 0;
        std::cout << std::left << std::setw(24) << name
                  << std::right
                  << std::setw(5) << nq
                  << std::setw(5) << r.t_original
                  << std::setw(5) << r.h_original
                  << std::setw(6) << std::setprecision(0) << r.t_standard
                  << std::setw(6) << std::setprecision(0) << r.t_hgadget
                  << std::setw(6) << std::setprecision(1) << pct_std << "%"
                  << std::setw(6) << std::setprecision(1) << pct_hg << "%"
                  << std::setw(6) << std::setprecision(1) << (pct_hg - pct_std) << "%"
                  << std::setw(5) << r.ancillas_added
                  << "\n";
    };

    // Toffoli cascades
    for (int n : {2, 4, 8}) {
        std::vector<std::string> circ;
        generate_toffoli_cascade(n, circ);
        int nq = 2 + n;
        auto r = run_benchmark(std::move(circ), nq);
        std::string name = "Toffoli cascade (" + std::to_string(n) + ")";
        print_structured(name.c_str(), nq, r);
    }

    // T-layer cakes
    for (int layers : {4, 8}) {
        for (int nq : {4, 8}) {
            std::vector<std::string> circ;
            generate_t_layer_cake(nq, layers, circ);
            auto r = run_benchmark(std::move(circ), nq);
            std::string name = "T-layer " + std::to_string(nq) + "q/" +
                               std::to_string(layers) + "L";
            print_structured(name.c_str(), nq, r);
        }
    }

    // Compute-uncompute with H barrier
    {
        std::mt19937 rng(SEED);
        for (int depth : {10, 20}) {
            for (int nq : {4, 8}) {
                double s_t_in = 0, s_h_in = 0;
                double s_t_std = 0, s_t_hg = 0;
                double s_anc = 0;

                for (int c = 0; c < N_CIRCUITS; ++c) {
                    std::vector<std::string> circ;
                    generate_compute_uncompute_with_h(nq, depth, rng, circ);
                    auto r = run_benchmark(std::move(circ), nq);
                    s_t_in += r.t_original;
                    s_h_in += r.h_original;
                    s_t_std += r.t_standard;
                    s_t_hg += r.t_hgadget;
                    s_anc += r.ancillas_added;
                }

                double t_in = s_t_in / N_CIRCUITS;
                double h_in = s_h_in / N_CIRCUITS;
                double t_std = s_t_std / N_CIRCUITS;
                double t_hg = s_t_hg / N_CIRCUITS;
                double pct_std = (t_in > 0) ? 100.0 * (t_in - t_std) / t_in : 0;
                double pct_hg = (t_in > 0) ? 100.0 * (t_in - t_hg) / t_in : 0;

                std::string name = "Comp-uncomp " + std::to_string(nq) + "q/d" +
                                   std::to_string(depth);
                std::cout << std::left << std::setw(24) << name
                          << std::right
                          << std::setw(5) << nq
                          << std::setw(5) << std::setprecision(0) << t_in
                          << std::setw(5) << std::setprecision(0) << h_in
                          << std::setw(6) << std::setprecision(1) << t_std
                          << std::setw(6) << std::setprecision(1) << t_hg
                          << std::setw(6) << std::setprecision(1) << pct_std << "%"
                          << std::setw(6) << std::setprecision(1) << pct_hg << "%"
                          << std::setw(6) << std::setprecision(1) << (pct_hg - pct_std) << "%"
                          << std::setw(5) << std::setprecision(1) << s_anc / N_CIRCUITS
                          << "\n";
            }
        }
    }

    std::cout << "\n";
    return 0;
}
