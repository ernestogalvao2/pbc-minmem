// bench_structured.cpp — Structured circuit benchmarks for 1WQC pre-compilation.
// [OPT FORK]
//
// Compares standard PBC vs 1WQC (O1/O2/O3) on structured circuit families
// where measurement reordering is expected to show larger gains than on
// random circuits (cf. Section 10.3 of benchmark_opt.tex).
//
// Circuit families:
//   1. Toffoli cascade — chain of Toffoli gates, linear dependency
//   2. T-layer cake — alternating CX-entanglement and T-gate layers
//   3. Hidden-shift — H^n, diagonal T layer, H^n (independent T gates)
//   4. Quantum adder — ripple-carry Toffoli decomposition
//   5. MCX ladder — multi-controlled X via ancilla Toffoli chain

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

static const std::string BENCH_DIR = "/tmp/pbc_struct_bench/";

// ─── Timing helpers (same as bench_1wqc.cpp) ───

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

static void cleanup_dir(const std::string& dir) {
    std::filesystem::remove_all(dir + "output");
    std::filesystem::remove(dir + "MSI_bench.qasm");
    std::filesystem::remove(dir + "MSI_1wqc.qasm");
}

// ─── Circuit generators ───

// Emit a Toffoli gate on qubits (a, b, c) where c is the target.
// Standard decomposition: 7 T/Tdg gates.
static void emit_toffoli(std::ostringstream& qasm, int a, int b, int c) {
    qasm << "h q[" << c << "];\n";
    qasm << "cx q[" << b << "],q[" << c << "];\n";
    qasm << "tdg q[" << c << "];\n";
    qasm << "cx q[" << a << "],q[" << c << "];\n";
    qasm << "t q[" << c << "];\n";
    qasm << "cx q[" << b << "],q[" << c << "];\n";
    qasm << "tdg q[" << c << "];\n";
    qasm << "cx q[" << a << "],q[" << c << "];\n";
    qasm << "t q[" << b << "];\n";
    qasm << "t q[" << c << "];\n";
    qasm << "h q[" << c << "];\n";
    qasm << "cx q[" << a << "],q[" << b << "];\n";
    qasm << "t q[" << a << "];\n";
    qasm << "tdg q[" << b << "];\n";
    qasm << "cx q[" << a << "],q[" << b << "];\n";
}

// 1. Toffoli cascade: n_tof Toffoli gates chained.
//    Qubits: q[0], q[1] are inputs to first Toffoli -> q[2].
//    Then q[2], q[3] -> q[4]; q[4], q[5] -> q[6]; etc.
//    Total qubits: 2 + n_tof, T-gates: 7 * n_tof (before T-opt).
static void generate_toffoli_cascade(const std::string& dir, const std::string& name,
                                      int n_tof) {
    int n_qubits = 2 + n_tof;
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

    // Initialize inputs with H gates to create superposition.
    for (int i = 0; i < 2; ++i)
        qasm << "h q[" << i << "];\n";

    // Chain: Toffoli(q[0],q[1]) -> q[2], Toffoli(q[2],q[3]) -> q[4], ...
    // For odd-indexed ancilla qubits (q[3], q[5], ...), put them in superposition too.
    for (int i = 0; i < n_tof; ++i) {
        int ctrl1 = (i == 0) ? 0 : (2 + i - 1);  // previous output or q[0]
        int ctrl2 = (i == 0) ? 1 : (2 + i - 1);   // same for first
        int target = 2 + i;

        if (i == 0) {
            ctrl1 = 0;
            ctrl2 = 1;
        } else {
            // Use the previous Toffoli output and a fresh qubit.
            ctrl1 = 2 + i - 1;  // previous target
            ctrl2 = (i % 2 == 1) ? 0 : 1;  // alternate between q[0] and q[1]
        }
        emit_toffoli(qasm, ctrl1, ctrl2, target);
    }

    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

// 2. T-layer cake: alternating layers of CX entanglement and T gates.
//    n_layers repetitions of: { CX ladder + T on all qubits }.
//    T-gates: n_qubits * n_layers (before T-opt).
static void generate_t_layer_cake(const std::string& dir, const std::string& name,
                                   int n_qubits, int n_layers) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

    // Initial H layer.
    for (int i = 0; i < n_qubits; ++i)
        qasm << "h q[" << i << "];\n";

    for (int layer = 0; layer < n_layers; ++layer) {
        // CX entanglement: nearest-neighbor ladder.
        for (int i = 0; i < n_qubits - 1; ++i)
            qasm << "cx q[" << i << "],q[" << i + 1 << "];\n";

        // T gate on each qubit.
        for (int i = 0; i < n_qubits; ++i)
            qasm << "t q[" << i << "];\n";

        // H barrier between layers (creates non-trivial interaction with T).
        if (layer < n_layers - 1) {
            for (int i = 0; i < n_qubits; ++i)
                qasm << "h q[" << i << "];\n";
        }
    }

    // Final H layer before measurement.
    for (int i = 0; i < n_qubits; ++i)
        qasm << "h q[" << i << "];\n";

    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

// 3. Hidden-shift circuit.
//    Implements: H^n -> diagonal(T on marked qubits, CZ on pairs) -> H^n.
//    The shift string determines which qubits get T gates.
//    CZ(i,j) = H j; CX i,j; H j.
//    T gates in the diagonal are all independent — ideal for 1WQC reordering.
static void generate_hidden_shift(const std::string& dir, const std::string& name,
                                   int n_qubits, uint64_t shift_bits) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

    // First H layer.
    for (int i = 0; i < n_qubits; ++i)
        qasm << "h q[" << i << "];\n";

    // Diagonal layer: T on qubits where shift bit is 1.
    for (int i = 0; i < n_qubits; ++i) {
        if ((shift_bits >> i) & 1)
            qasm << "t q[" << i << "];\n";
    }

    // CZ between consecutive marked pairs (adds entanglement structure).
    for (int i = 0; i < n_qubits - 1; ++i) {
        if (((shift_bits >> i) & 1) && ((shift_bits >> (i + 1)) & 1)) {
            // CZ = H target; CX ctrl,target; H target
            qasm << "h q[" << i + 1 << "];\n";
            qasm << "cx q[" << i << "],q[" << i + 1 << "];\n";
            qasm << "h q[" << i + 1 << "];\n";
        }
    }

    // Second H layer.
    for (int i = 0; i < n_qubits; ++i)
        qasm << "h q[" << i << "];\n";

    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

// 4. Quantum ripple-carry adder.
//    Adds two n-bit numbers using Toffoli + CX.
//    Register layout: a[0..n-1], b[0..n-1], carry[0..n] = 3n+1 qubits.
//    Each full adder uses 1 Toffoli (7 T gates).
//    Total T gates: ~7n (before T-opt).
static void generate_ripple_adder(const std::string& dir, const std::string& name,
                                   int n_bits) {
    int n_qubits = 3 * n_bits + 1;  // a[n], b[n], carry[n+1]
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

    // a = q[0..n-1], b = q[n..2n-1], carry = q[2n..3n]
    auto a = [](int i) { return i; };
    auto b = [&](int i) { return n_bits + i; };
    auto carry = [&](int i) { return 2 * n_bits + i; };

    // Put inputs in superposition.
    for (int i = 0; i < n_bits; ++i) {
        qasm << "h q[" << a(i) << "];\n";
        qasm << "h q[" << b(i) << "];\n";
    }

    // Ripple-carry: for each bit position, compute carry propagation.
    for (int i = 0; i < n_bits; ++i) {
        // carry[i+1] = MAJ(a[i], b[i], carry[i])
        // MAJ = CX a,b; CX a,carry; Toffoli(b, carry, a) — variant
        // Simpler: carry[i+1] = (a[i] AND b[i]) XOR (a[i] AND carry[i]) XOR (b[i] AND carry[i])
        // We use the standard Cuccaro adder pattern:
        //   CX b[i], carry[i]
        //   CX b[i], a[i]
        //   Toffoli(a[i], carry[i], b[i])  — but we use carry as output
        // Actually, let's use a simpler pattern that's correct:
        //   Toffoli(a[i], b[i], carry[i+1])  — AND gate
        //   CX a[i], b[i]                     — sum bit in b[i]
        //   Toffoli(b[i], carry[i], carry[i+1]) — carry propagation
        emit_toffoli(qasm, a(i), b(i), carry(i + 1));
        qasm << "cx q[" << a(i) << "],q[" << b(i) << "];\n";
        emit_toffoli(qasm, b(i), carry(i), carry(i + 1));
    }

    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

// 5. MCX ladder: multi-controlled X via V-chain ancilla decomposition.
//    MCX on n control qubits uses (n-1) Toffoli gates with (n-2) ancillae.
//    Total qubits: n controls + 1 target + (n-2) ancillae = 2n-1.
//    Total T gates: 7(n-1) before T-opt.
static void generate_mcx_ladder(const std::string& dir, const std::string& name,
                                 int n_controls) {
    int n_ancilla = (n_controls >= 3) ? n_controls - 2 : 0;
    int n_qubits = n_controls + 1 + n_ancilla;
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

    // Controls: q[0..n_controls-1], target: q[n_controls], ancillae: q[n_controls+1..]
    int target = n_controls;

    // Put controls in superposition.
    for (int i = 0; i < n_controls; ++i)
        qasm << "h q[" << i << "];\n";

    if (n_controls == 1) {
        // Simple CX — no T gates, not interesting. Add T decorations.
        qasm << "t q[0];\n";
        qasm << "h q[" << target << "];\n";
        qasm << "cx q[0],q[" << target << "];\n";
        qasm << "h q[" << target << "];\n";
    } else if (n_controls == 2) {
        // Single Toffoli.
        emit_toffoli(qasm, 0, 1, target);
    } else {
        // V-chain: Toffoli(ctrl[0], ctrl[1], anc[0])
        //          Toffoli(anc[0], ctrl[2], anc[1])
        //          ...
        //          Toffoli(anc[n-3], ctrl[n-1], target)
        // Then uncompute ancillae in reverse.
        int anc_base = n_controls + 1;

        // Forward pass: compute ancillae.
        emit_toffoli(qasm, 0, 1, anc_base);
        for (int i = 2; i < n_controls - 1; ++i)
            emit_toffoli(qasm, anc_base + i - 2, i, anc_base + i - 1);

        // Final Toffoli to target.
        emit_toffoli(qasm, anc_base + n_controls - 3, n_controls - 1, target);

        // Reverse pass: uncompute ancillae.
        for (int i = n_controls - 2; i >= 2; --i)
            emit_toffoli(qasm, anc_base + i - 2, i, anc_base + i - 1);
        emit_toffoli(qasm, 0, 1, anc_base);
    }

    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

// ─── Reporting helpers ───

struct CircuitResult {
    std::string label;
    int n_qubits;
    int t_count;     // as reported by PBC (after T-opt)
    double w_std;
    double w_o1;
    double w_o2;
    double w_o3;
    double d_std;
    double d_o1;
    double d_o2;
    double d_o3;
    double gm_w;     // O1 GM weight
    double cm_w;     // O1 CM weight
    int layers;
    double t_std_ms;
    double t_o1_ms;
};

static CircuitResult run_all_modes(const std::string& dir, const std::string& name,
                                    const std::string& label, int shots, int go, unsigned seed) {
    auto rs = timed_run_pbc(dir, name, shots, go, seed);
    auto r1 = timed_run_1wqc(dir, name, ProcessingOrder::O1, shots, go, seed);
    auto r2 = timed_run_1wqc(dir, name, ProcessingOrder::O2, shots, go, seed);
    auto r3 = timed_run_1wqc(dir, name, ProcessingOrder::O3, shots, go, seed);
    cleanup_dir(dir);

    return {
        label,
        rs.result.q_count,
        rs.result.t_count,
        rs.result.avg_magic_weight,
        r1.result.precomp_avg_weight,
        r2.result.precomp_avg_weight,
        r3.result.precomp_avg_weight,
        rs.result.compiled_depth,
        r1.result.compiled_depth,
        r2.result.compiled_depth,
        r3.result.compiled_depth,
        r1.result.precomp_avg_gm_weight,
        r1.result.precomp_avg_cm_weight,
        r1.result.precomp_num_layers,
        rs.wall_ms,
        r1.wall_ms
    };
}

static void print_header() {
    std::cout << std::left << std::setw(24) << "Circuit"
              << std::right
              << std::setw(3) << "q"
              << std::setw(4) << "t"
              << std::setw(8) << "W_std"
              << std::setw(8) << "W_O1"
              << std::setw(8) << "W_O2"
              << std::setw(8) << "W_O3"
              << std::setw(8) << "red%"
              << std::setw(8) << "GM_w"
              << std::setw(8) << "CM_w"
              << std::setw(5) << "L"
              << "\n";
    std::cout << std::string(92, '-') << "\n";
}

static void print_row(const CircuitResult& cr) {
    double red = (cr.w_std > 0) ? 100.0 * (1.0 - cr.w_o1 / cr.w_std) : 0;
    std::cout << std::left << std::setw(24) << cr.label
              << std::right
              << std::setw(3) << cr.n_qubits
              << std::setw(4) << cr.t_count
              << std::setw(8) << std::setprecision(3) << cr.w_std
              << std::setw(8) << cr.w_o1
              << std::setw(8) << cr.w_o2
              << std::setw(8) << cr.w_o3
              << std::setw(7) << std::setprecision(1) << red << "%"
              << std::setw(8) << std::setprecision(3) << cr.gm_w
              << std::setw(8) << cr.cm_w
              << std::setw(5) << cr.layers
              << "\n";
    std::cout << std::setprecision(4);
}

// ═══════════════════════════════════════════════════════════
int main() {
    std::cout << std::fixed << std::setprecision(4);

    const int SHOTS = 1024;
    const int GO = 1;
    const unsigned SEED = 77777;

    std::cout << "================================================================\n";
    std::cout << " STRUCTURED CIRCUIT BENCHMARKS FOR 1WQC\n";
    std::cout << "================================================================\n";
    std::cout << "Shots: " << SHOTS << ", greedy order: " << GO
              << ", seed: " << SEED << "\n\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: Toffoli cascade
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 1: Toffoli cascade (chain of n Toffoli gates)\n";
    std::cout << "   Raw T per Toffoli: 7.  Qubits: n+2.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    print_header();
    for (int n_tof : {1, 2, 3, 4, 5, 6}) {
        std::string name = "tof_cascade_" + std::to_string(n_tof);
        std::string label = "Cascade(" + std::to_string(n_tof) + " Tof)";
        generate_toffoli_cascade(BENCH_DIR, name, n_tof);
        auto cr = run_all_modes(BENCH_DIR, name, label, SHOTS, GO, SEED);
        print_row(cr);
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: T-layer cake
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 2: T-layer cake (alternating CX + T layers)\n";
    std::cout << "   Raw T per layer: n_qubits.  Structure: H, [CX-ladder, T-all, H]^L, H.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    print_header();
    for (auto [nq, nl] : std::vector<std::pair<int,int>>{{3,2},{3,3},{4,2},{4,3},{5,2},{5,3},{6,2},{8,2}}) {
        std::string name = "tlayer_" + std::to_string(nq) + "q_" + std::to_string(nl) + "L";
        std::string label = "TLayer(" + std::to_string(nq) + "q," + std::to_string(nl) + "L)";
        generate_t_layer_cake(BENCH_DIR, name, nq, nl);
        auto cr = run_all_modes(BENCH_DIR, name, label, SHOTS, GO, SEED);
        print_row(cr);
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: Hidden-shift circuits
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 3: Hidden-shift (H^n, diagonal T/CZ layer, H^n)\n";
    std::cout << "   T count = popcount(shift).  All T gates independent.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    print_header();
    struct HSConfig { int nq; uint64_t shift; std::string label; };
    HSConfig hs_configs[] = {
        { 3, 0b111,       "HS(3q, s=111)"},
        { 4, 0b1111,      "HS(4q, s=1111)"},
        { 4, 0b1010,      "HS(4q, s=1010)"},
        { 5, 0b11111,     "HS(5q, s=11111)"},
        { 5, 0b10101,     "HS(5q, s=10101)"},
        { 6, 0b111111,    "HS(6q, s=111111)"},
        { 6, 0b110011,    "HS(6q, s=110011)"},
        { 8, 0b11111111,  "HS(8q, s=11111111)"},
        { 8, 0b10101010,  "HS(8q, s=10101010)"},
        {10, 0b1111111111,"HS(10q, s=all-1)"},
    };
    for (auto& hsc : hs_configs) {
        std::string name = "hs_" + std::to_string(hsc.nq) + "q_" + std::to_string(hsc.shift);
        generate_hidden_shift(BENCH_DIR, name, hsc.nq, hsc.shift);
        auto cr = run_all_modes(BENCH_DIR, name, hsc.label, SHOTS, GO, SEED);
        print_row(cr);
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 4: Quantum ripple-carry adder
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 4: Quantum ripple-carry adder (n-bit)\n";
    std::cout << "   2 Toffoli per bit = 14 raw T per bit.  Qubits: 3n+1.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    print_header();
    for (int nb : {1, 2, 3, 4}) {
        std::string name = "adder_" + std::to_string(nb) + "bit";
        std::string label = "Adder(" + std::to_string(nb) + "-bit)";
        generate_ripple_adder(BENCH_DIR, name, nb);
        auto cr = run_all_modes(BENCH_DIR, name, label, SHOTS, GO, SEED);
        print_row(cr);
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 5: MCX ladder
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 5: MCX ladder (multi-controlled X via V-chain)\n";
    std::cout << "   n controls -> 2(n-1)-1 Toffoli = 7(2n-3) raw T.  Qubits: 2n-1.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    print_header();
    for (int nc : {2, 3, 4, 5, 6}) {
        std::string name = "mcx_" + std::to_string(nc) + "ctrl";
        std::string label = "MCX(" + std::to_string(nc) + " ctrl)";
        generate_mcx_ladder(BENCH_DIR, name, nc);
        auto cr = run_all_modes(BENCH_DIR, name, label, SHOTS, GO, SEED);
        print_row(cr);
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 6: Summary comparison — structured vs random
    // ═══════════════════════════════════════════════════════════

    std::cout << "────────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION 6: Structured vs random — matched T-count comparison\n";
    std::cout << "   For each structured circuit, generate random circuits with\n";
    std::cout << "   similar qubit count and T-count, compare O1 weight reduction.\n";
    std::cout << "────────────────────────────────────────────────────────────────────\n\n";

    std::mt19937 rng(54321);

    struct CompConfig {
        std::string label;
        int nq;
        int target_t;  // approximate target T-count for random circuits
        // Generator for the structured circuit:
        std::function<void(const std::string&, const std::string&)> gen;
    };

    CompConfig comps[] = {
        {"Cascade(3 Tof)", 5, 21,
            [](const std::string& d, const std::string& n) {
                generate_toffoli_cascade(d, n, 3); }},
        {"TLayer(5q,3L)", 5, 15,
            [](const std::string& d, const std::string& n) {
                generate_t_layer_cake(d, n, 5, 3); }},
        {"HS(6q, all-1)", 6, 6,
            [](const std::string& d, const std::string& n) {
                generate_hidden_shift(d, n, 6, 0b111111); }},
        {"MCX(5 ctrl)", 9, 49,
            [](const std::string& d, const std::string& n) {
                generate_mcx_ladder(d, n, 5); }},
        {"Adder(3-bit)", 10, 42,
            [](const std::string& d, const std::string& n) {
                generate_ripple_adder(d, n, 3); }},
    };

    std::cout << std::left << std::setw(22) << "Circuit"
              << std::right
              << std::setw(4) << "t"
              << std::setw(9) << "W_std"
              << std::setw(9) << "W_O1"
              << std::setw(8) << "red%"
              << "  |"
              << std::setw(9) << " rand_W"
              << std::setw(9) << "rand_O1"
              << std::setw(8) << "rnd_r%"
              << "\n";
    std::cout << std::string(86, '-') << "\n";

    auto gen_random = [&](const std::string& dir, const std::string& name,
                          int nq, int ng, double tp, double cxp) -> int {
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        std::uniform_int_distribution<int> qubit_dist(0, nq - 1);
        std::ostringstream qasm;
        qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
        qasm << "qreg q[" << nq << "];\ncreg c[" << nq << "];\n";
        int tc = 0;
        for (int g = 0; g < ng; ++g) {
            if (nq >= 2 && unit(rng) < cxp) {
                int ctrl = qubit_dist(rng);
                int tgt = qubit_dist(rng);
                while (tgt == ctrl) tgt = qubit_dist(rng);
                qasm << "cx q[" << ctrl << "],q[" << tgt << "];\n";
            } else {
                int q = qubit_dist(rng);
                double r = unit(rng);
                if (r < tp) {
                    qasm << ((unit(rng) < 0.5) ? "t" : "tdg");
                    qasm << " q[" << q << "];\n";
                    ++tc;
                } else if (r < tp + (1.0 - tp) / 2.0) {
                    qasm << "h q[" << q << "];\n";
                } else {
                    qasm << "s q[" << q << "];\n";
                }
            }
        }
        if (tc == 0) {
            int q = qubit_dist(rng);
            qasm << "h q[" << q << "];\nt q[" << q << "];\nh q[" << q << "];\n";
            tc = 1;
        }
        for (int q = 0; q < nq; ++q)
            qasm << "measure q[" << q << "] -> c[" << q << "];\n";
        std::filesystem::create_directories(dir);
        std::ofstream out(dir + name + ".qasm");
        out << qasm.str();
        return tc;
    };

    for (auto& cc : comps) {
        // Run structured circuit.
        cc.gen(BENCH_DIR, "struct_circ");
        auto sr = run_all_modes(BENCH_DIR, "struct_circ", cc.label, SHOTS, GO, SEED);

        // Run 10 random circuits with matched qubit count, high enough gate count
        // and T-probability to roughly match the T-count.
        int ng = std::max(30, cc.target_t * 3);
        double tp = std::min(0.6, (double)cc.target_t / ng);
        double sum_rw_std = 0, sum_rw_o1 = 0;
        int n_rand = 10;
        for (int i = 0; i < n_rand; ++i) {
            std::string rname = "rand_match_" + std::to_string(i);
            gen_random(BENCH_DIR, rname, cc.nq, ng, tp, 0.3);
            auto rs = timed_run_pbc(BENCH_DIR, rname, SHOTS, GO, SEED);
            auto r1 = timed_run_1wqc(BENCH_DIR, rname, ProcessingOrder::O1, SHOTS, GO, SEED);
            sum_rw_std += rs.result.avg_magic_weight;
            sum_rw_o1 += r1.result.precomp_avg_weight;
            cleanup_dir(BENCH_DIR);
        }
        double rw_std = sum_rw_std / n_rand;
        double rw_o1 = sum_rw_o1 / n_rand;
        double s_red = (sr.w_std > 0) ? 100.0 * (1.0 - sr.w_o1 / sr.w_std) : 0;
        double r_red = (rw_std > 0) ? 100.0 * (1.0 - rw_o1 / rw_std) : 0;

        std::cout << std::left << std::setw(22) << cc.label
                  << std::right
                  << std::setw(4) << sr.t_count
                  << std::setw(9) << std::setprecision(3) << sr.w_std
                  << std::setw(9) << sr.w_o1
                  << std::setw(7) << std::setprecision(1) << s_red << "%"
                  << "  |"
                  << std::setw(9) << std::setprecision(3) << rw_std
                  << std::setw(9) << rw_o1
                  << std::setw(7) << std::setprecision(1) << r_red << "%"
                  << "\n";
        std::cout << std::setprecision(4);
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    std::cout << "================================================================\n";
    std::cout << " STRUCTURED BENCHMARK COMPLETE\n";
    std::cout << "================================================================\n";

    std::filesystem::remove_all(BENCH_DIR);
    return 0;
}
