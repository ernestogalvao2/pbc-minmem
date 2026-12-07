// diag_theorem1.cpp — Session T1-A: Theorem 1 diagnostic.
// [OPT FORK] Part of PBC_cpp_opt.
//
// Theorem 1 (Peres & Galvão, arXiv:2408.04007v2, p.10) guarantees that for
// a t-qubit *computation-specific* resource state processed in O1 order
// (GM_1 ≺ CM_1 ≺ GM_2 ≺ CM_2 ≺ ...), the magic weights satisfy:
//
//   w_{2k-1} ≤ k   (k-th gadget measurement)
//   w_{2k}   ≤ k   (k-th computational output measurement)
//
// This diagnostic answers Session T1-A's two questions:
//   Q1. Does greedy_order=1 in run_pbc_mbqc produce O1 ordering?
//       ANSWER: No. greedy_order controls the greedy optimizer search depth
//               (size of Pauli combinations tried), not measurement ordering.
//               Measurements are processed in circuit order.
//   Q2. Does the existing (n+t)-qubit MBQC pipeline satisfy Theorem 1 bounds?
//       ANSWER: Likely NO — wrong resource state and wrong measurement ordering.
//
// Output: per-circuit weight sequence, Theorem 1 bound check, summary.

#include "../src/pbc_compiler.h"
#include "../src/mbqc_pattern.h"
#include "../src/qasm_parser.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static const std::string DIAG_DIR = "/tmp/pbc_diag_t1a/";

// ── helpers ──────────────────────────────────────────────────────────────────

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

// ── random circuit generator ─────────────────────────────────────────────────

struct CircInfo { std::string name; int n_qubits; int t_count; };

static CircInfo gen_circuit(int n_qubits, int n_gates,
                             double t_prob, double cx_prob,
                             std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qdist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\n"
         << "include \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\n"
         << "creg c[" << n_qubits << "];\n";

    int t_count = 0;
    for (int g = 0; g < n_gates; ++g) {
        if (n_qubits >= 2 && unit(rng) < cx_prob) {
            int ctrl = qdist(rng), tgt = qdist(rng);
            while (tgt == ctrl) tgt = qdist(rng);
            qasm << "cx q[" << ctrl << "],q[" << tgt << "];\n";
        } else {
            int q = qdist(rng);
            double r = unit(rng);
            if (r < t_prob) {
                if (unit(rng) < 0.5) qasm << "t q[" << q << "];\n";
                else                 qasm << "tdg q[" << q << "];\n";
                ++t_count;
            } else if (r < t_prob + (1.0 - t_prob) / 2.0) {
                qasm << "h q[" << q << "];\n";
            } else {
                qasm << "s q[" << q << "];\n";
            }
        }
    }
    // Guarantee at least one T gate.
    if (t_count == 0) {
        qasm << "h q[0];\nt q[0];\nh q[0];\n";
        t_count = 1;
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::string name = "diag_" + std::to_string(n_qubits) + "q_" +
                       std::to_string(n_gates) + "g_" +
                       std::to_string(rng());
    std::filesystem::create_directories(DIAG_DIR);
    std::ofstream out(DIAG_DIR + name + ".qasm");
    out << qasm.str();
    return {name, n_qubits, t_count};
}

// ── per-measurement weight recording ─────────────────────────────────────────

struct MeasRecord {
    int  weight;      // magic_weight of the Pauli as measured
    bool is_gadget;   // true = T-gadget (GM), false = output measurement (CM)
};

// Run one MBQC shot and return per-measurement magic weights in circuit order.
// Uses the same logic as run_one_shot_mbqc, plus records weights after each step.
static std::vector<MeasRecord> record_weights(const MbqcPattern& pattern,
                                               int greedy_order,
                                               unsigned seed) {
    int q_count = pattern.q_count;
    int t_count = pattern.t_count;
    int n       = pattern.n();

    PbcStateMbqc state(n);
    state.q_count      = q_count;
    state.t_count      = t_count;
    state.dummy        = true;
    state.greedy_order = greedy_order;
    state.tdg_indices  = pattern.tdg_indices;
    state.rng.seed(seed);

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_count);
    state.pipc_Paulis   = init_Paulis;
    state.pipc_outcomes = init_outcomes;
    state.all_Paulis    = init_Paulis;
    state.all_outcomes  = init_outcomes;

    std::vector<MeasRecord> records;

    int meas_k = 0;
    for (const auto& line : pattern.circuit_list) {
        if (sw(line, "measure ")) {
            const auto& meas = pattern.measurements[meas_k++];
            compiling_mbqc(state, meas);
            int w = state.all_Paulis.back().magic_weight(q_count);
            records.push_back({w, meas.num_if_lines > 0});
        } else if (!sw(line, "if") && !line.empty()) {
            state.tab.backward_apply_gate(line, q_count);
        }
    }
    return records;
}

// ── Theorem 1 bound check ────────────────────────────────────────────────────

// Theorem 1 requires O1 ordering: GM_1, CM_1, GM_2, CM_2, ...
// At O1 position k (1-indexed), the bound is ceil(k/2) = (k+1)/2.
//
// The existing pipeline processes measurements in circuit order:
//   T gadgets inline (all GMs scattered throughout), output measurements at end.
// We check: does the circuit-order sequence happen to satisfy the O1 bound?
//
// Returns true if every weight satisfies the bound at its circuit-order position.
static bool check_o1_bound(const std::vector<MeasRecord>& records) {
    for (int i = 0; i < static_cast<int>(records.size()); ++i) {
        int bound = (i / 2) + 1;  // ceil((i+1)/2) for 0-indexed i
        if (records[i].weight > bound)
            return false;
    }
    return true;
}

// ── run one circuit ───────────────────────────────────────────────────────────

struct DiagResult {
    bool    bound_ok;
    int     t_count;
    int     n_qubits;
    int     gm_count;
    int     cm_count;
    int     max_weight;
    double  avg_weight;
    std::vector<MeasRecord> records;
};

static DiagResult run_circuit(const std::string& name, int n_qubits,
                               int greedy_order, std::mt19937& rng) {
    QuCirc qc(DIAG_DIR, name);
    auto msi = qc.msi_circuit("", "");
    MbqcPattern pattern = MbqcPattern::from_msi(msi);

    unsigned seed = rng();
    auto records = record_weights(pattern, greedy_order, seed);

    int gm = 0, cm = 0, max_w = 0;
    double sum_w = 0;
    for (const auto& r : records) {
        if (r.is_gadget) gm++; else cm++;
        if (r.weight > max_w) max_w = r.weight;
        sum_w += r.weight;
    }

    bool ok = check_o1_bound(records);
    double avg = records.empty() ? 0.0 : sum_w / records.size();

    return {ok, pattern.t_count, n_qubits, gm, cm, max_w, avg, records};
}

// ── print one result ──────────────────────────────────────────────────────────

static void print_result(const std::string& name, const DiagResult& d) {
    std::cout << "  Circuit: " << name << "\n";
    std::cout << "    n=" << d.n_qubits << "  t=" << d.t_count
              << "  GMs=" << d.gm_count << "  CMs=" << d.cm_count << "\n";

    // Print weight sequence with labels.
    std::cout << "    Weights (circuit order): [";
    for (int i = 0; i < static_cast<int>(d.records.size()); ++i) {
        if (i) std::cout << ", ";
        int bound = (i / 2) + 1;
        char tag = d.records[i].is_gadget ? 'G' : 'C';
        std::cout << d.records[i].weight << tag;
        if (d.records[i].weight > bound)
            std::cout << "!";  // marks a bound violation
    }
    std::cout << "]\n";
    std::cout << "    O1 bounds at each position: ceil(k/2)\n";
    std::cout << "    Bound check: " << (d.bound_ok ? "PASS" : "FAIL")
              << "  max_weight=" << d.max_weight
              << "  avg_weight=" << std::fixed << std::setprecision(2)
              << d.avg_weight << "\n\n";
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== Session T1-A: Theorem 1 Diagnostic ===\n\n";

    // ── Q1: greedy_order vs measurement ordering ──
    std::cout << "Q1: Does greedy_order=1 produce O1 measurement ordering?\n\n";
    std::cout << "  greedy_order=N controls the greedy optimizer:\n";
    std::cout << "    N=1: try all single previous Paulis as weight-reduction candidates\n";
    std::cout << "    N=2: try all pairs of previous Paulis\n";
    std::cout << "    N=-1: no greedy (use raw extracted Pauli)\n";
    std::cout << "  It does NOT affect the ORDER in which measurements are processed.\n\n";
    std::cout << "  O1 ordering (Theorem 1, Appendix A): GM_1 < CM_1 < GM_2 < CM_2 < ...\n";
    std::cout << "  Existing pipeline: measurements in CIRCUIT ORDER (all GMs inline,\n";
    std::cout << "  then all CMs at the end of the circuit).\n\n";
    std::cout << "  CONCLUSION: greedy_order=1 is NOT O1 ordering.\n";
    std::cout << "===========================================\n\n";

    // ── Q2: Theorem 1 bound check ──
    std::cout << "Q2: Does the existing MBQC pipeline satisfy Theorem 1 bounds?\n\n";
    std::cout << "  Theorem 1 requires:\n";
    std::cout << "    (a) t-qubit computation-specific resource state\n";
    std::cout << "    (b) O1 measurement ordering\n";
    std::cout << "  The existing pipeline has:\n";
    std::cout << "    (a) (n+t)-qubit resource state  [WRONG]\n";
    std::cout << "    (b) circuit-order measurements  [NOT O1]\n\n";
    std::cout << "  Checking if the circuit-order weights happen to satisfy the\n";
    std::cout << "  O1 bound w_k <= ceil(k/2) by accident...\n\n";

    std::mt19937 rng(2024);
    int pass = 0, fail = 0;

    // Batch 1: 2-qubit circuits, 5-15 gates, T-heavy.
    std::cout << "-- Batch 1: 2 qubits, 5-15 gates, T-heavy (t_prob=0.6) --\n";
    for (int g : {5, 8, 10, 12, 15}) {
        auto info = gen_circuit(2, g, 0.6, 0.2, rng);
        auto d = run_circuit(info.name, info.n_qubits, 1, rng);
        print_result(info.name, d);
        if (d.bound_ok) pass++; else fail++;
        // cleanup QASM file
        std::filesystem::remove(DIAG_DIR + info.name + ".qasm");
    }

    // Batch 2: 3-qubit circuits, 8-20 gates.
    std::cout << "-- Batch 2: 3 qubits, 8-20 gates, mixed (t_prob=0.5, cx_prob=0.3) --\n";
    for (int g : {8, 12, 15, 20}) {
        auto info = gen_circuit(3, g, 0.5, 0.3, rng);
        auto d = run_circuit(info.name, info.n_qubits, 1, rng);
        print_result(info.name, d);
        if (d.bound_ok) pass++; else fail++;
        std::filesystem::remove(DIAG_DIR + info.name + ".qasm");
    }

    // Batch 3: 4-qubit circuits, 10-20 gates, T-heavy.
    std::cout << "-- Batch 3: 4 qubits, 10-20 gates, T-heavy (t_prob=0.65) --\n";
    for (int g : {10, 15, 20}) {
        auto info = gen_circuit(4, g, 0.65, 0.3, rng);
        auto d = run_circuit(info.name, info.n_qubits, 1, rng);
        print_result(info.name, d);
        if (d.bound_ok) pass++; else fail++;
        std::filesystem::remove(DIAG_DIR + info.name + ".qasm");
    }

    // ── Summary ──
    int total = pass + fail;
    std::cout << "===========================================\n";
    std::cout << "Summary: " << pass << "/" << total << " circuits satisfy"
              << " Theorem 1 O1 bounds in circuit order\n\n";

    std::cout << "Interpretation:\n";
    if (fail > 0) {
        std::cout << "  FAIL (expected): " << fail << "/" << total
                  << " circuits violate the bound.\n";
        std::cout << "  The existing pipeline does NOT implement Theorem 1.\n";
        std::cout << "  Proceeding with Sessions T1-B/C/D to build the\n";
        std::cout << "  t-qubit computation-specific graph-state pipeline.\n";
    } else {
        std::cout << "  PASS (unexpected): all circuits satisfy the bound.\n";
        std::cout << "  This could be a coincidence for small circuits;\n";
        std::cout << "  the pipeline still lacks the t-qubit resource state.\n";
    }

    // Cleanup temp directory.
    std::filesystem::remove_all(DIAG_DIR);

    return 0;
}
