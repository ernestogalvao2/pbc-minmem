// bench_large_pipeline.cpp — Large-circuit pipeline comparison.
// [OPT FORK] Session LP-1.
//
// Compares four pipelines (dummy mode, greedy_order=1, single thread):
//   PBC   — standard run_pbc  (string-scan back-propagation)
//   MBQC  — run_pbc_mbqc      (CliffordTableau, O(n) row read)
//   O1    — run_o1_order      (same tableau + Theorem 1 weight recording)
//   1WQC  — run_pbc_1wqc(O1) (measurement-reordering pre-pass)
//
// Sections:
//   A  Random circuit scaling  — 15 configs × 5–10 circuits, q=8–20, t≈30–235
//   B  Structured circuits     — 5 families at sizes beyond bench_structured.cpp
//
// Output: stdout tables + CSV files written to /tmp/pbc_large_results/
//   bench_large_A.csv  (random)
//   bench_large_B.csv  (structured)
//
// Makefile target: bench_large_pipeline  (not in make test)

#include "../src/graph_pbc.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/mbqc_pattern.h"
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

static const std::string BD      = "/tmp/pbc_large_bench/";
static const std::string OUT_DIR = "/tmp/pbc_large_results/";
static const int  GO   = 1;     // greedy_order throughout
static const int  NT   = 1;     // num_threads throughout

// ── Cleanup ──────────────────────────────────────────────────────────────────

static void cleanup(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::remove_all(dir + "output");
    for (auto& p : fs::directory_iterator(dir)) {
        std::string fn = p.path().filename().string();
        if (fn.find("MSI_") != std::string::npos ||
            fn.find("Out_") != std::string::npos ||
            fn.find("Res_") != std::string::npos)
            fs::remove(p.path());
    }
}

// ── Random circuit generator ──────────────────────────────────────────────────
// Identical to bench_graph_pbc.cpp / bench_mbqc.cpp.
// t_prob is probability among single-qubit gates; cx_prob is P(gate is CX).
// Returns raw T-count before T-opt.

static int make_circuit(const std::string& dir, const std::string& name,
                         int nq, int ng, double t_prob, double cx_prob,
                         std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qd(0, nq - 1);
    std::ostringstream ss;
    ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
       << "qreg q[" << nq << "];\ncreg c[" << nq << "];\n";
    for (int q = 0; q < nq; ++q) ss << "h q[" << q << "];\n";
    int tc = 0;
    for (int g = 0; g < ng; ++g) {
        if (nq >= 2 && unit(rng) < cx_prob) {
            int c = qd(rng), t = qd(rng);
            while (t == c) t = qd(rng);
            ss << "cx q[" << c << "],q[" << t << "];\n";
        } else {
            int q = qd(rng);
            double r = unit(rng);
            if (r < t_prob) {
                ss << "t q[" << q << "];\n"; ++tc;
            } else if (r < t_prob + (1.0 - t_prob) * 0.5) {
                ss << "h q[" << q << "];\n";
            } else {
                ss << "s q[" << q << "];\n";
            }
        }
    }
    if (tc == 0) { ss << "t q[0];\n"; ++tc; }
    for (int q = 0; q < nq; ++q)
        ss << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream f(dir + name + ".qasm");
    f << ss.str();
    return tc;
}

// ── Structured circuit generators ────────────────────────────────────────────
// Generators copied from bench_structured.cpp; larger parameters used in main().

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

static void generate_toffoli_cascade(const std::string& dir, const std::string& name,
                                      int n_tof) {
    int n_qubits = 2 + n_tof;
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    for (int i = 0; i < 2; ++i) qasm << "h q[" << i << "];\n";
    for (int i = 0; i < n_tof; ++i) {
        int ctrl1, ctrl2, target = 2 + i;
        if (i == 0) { ctrl1 = 0; ctrl2 = 1; }
        else { ctrl1 = 2 + i - 1; ctrl2 = (i % 2 == 1) ? 0 : 1; }
        emit_toffoli(qasm, ctrl1, ctrl2, target);
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm"); out << qasm.str();
}

static void generate_t_layer_cake(const std::string& dir, const std::string& name,
                                   int n_qubits, int n_layers) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int layer = 0; layer < n_layers; ++layer) {
        for (int i = 0; i < n_qubits - 1; ++i)
            qasm << "cx q[" << i << "],q[" << i + 1 << "];\n";
        for (int i = 0; i < n_qubits; ++i) qasm << "t q[" << i << "];\n";
        if (layer < n_layers - 1)
            for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    }
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm"); out << qasm.str();
}

static void generate_hidden_shift(const std::string& dir, const std::string& name,
                                   int n_qubits, uint64_t shift_bits) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int i = 0; i < n_qubits; ++i)
        if ((shift_bits >> i) & 1) qasm << "t q[" << i << "];\n";
    for (int i = 0; i < n_qubits - 1; ++i) {
        if (((shift_bits >> i) & 1) && ((shift_bits >> (i + 1)) & 1)) {
            qasm << "h q[" << i + 1 << "];\n";
            qasm << "cx q[" << i << "],q[" << i + 1 << "];\n";
            qasm << "h q[" << i + 1 << "];\n";
        }
    }
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm"); out << qasm.str();
}

static void generate_ripple_adder(const std::string& dir, const std::string& name,
                                   int n_bits) {
    int n_qubits = 3 * n_bits + 1;
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    auto a     = [](int i)         { return i; };
    auto b     = [&](int i)        { return n_bits + i; };
    auto carry = [&](int i)        { return 2 * n_bits + i; };
    for (int i = 0; i < n_bits; ++i) {
        qasm << "h q[" << a(i) << "];\n";
        qasm << "h q[" << b(i) << "];\n";
    }
    for (int i = 0; i < n_bits; ++i) {
        emit_toffoli(qasm, a(i), b(i), carry(i + 1));
        qasm << "cx q[" << a(i) << "],q[" << b(i) << "];\n";
        emit_toffoli(qasm, b(i), carry(i), carry(i + 1));
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm"); out << qasm.str();
}

static void generate_mcx_ladder(const std::string& dir, const std::string& name,
                                 int n_controls) {
    int n_ancilla = (n_controls >= 3) ? n_controls - 2 : 0;
    int n_qubits  = n_controls + 1 + n_ancilla;
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    int target = n_controls;
    for (int i = 0; i < n_controls; ++i) qasm << "h q[" << i << "];\n";
    if (n_controls == 1) {
        qasm << "t q[0];\nh q[" << target << "];\n";
        qasm << "cx q[0],q[" << target << "];\nh q[" << target << "];\n";
    } else if (n_controls == 2) {
        emit_toffoli(qasm, 0, 1, target);
    } else {
        int anc = n_controls + 1;
        emit_toffoli(qasm, 0, 1, anc);
        for (int i = 2; i < n_controls - 1; ++i)
            emit_toffoli(qasm, anc + i - 2, i, anc + i - 1);
        emit_toffoli(qasm, anc + n_controls - 3, n_controls - 1, target);
        for (int i = n_controls - 2; i >= 2; --i)
            emit_toffoli(qasm, anc + i - 2, i, anc + i - 1);
        emit_toffoli(qasm, 0, 1, anc);
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm"); out << qasm.str();
}

// ── Per-circuit result ────────────────────────────────────────────────────────

struct LargeRow {
    std::string circ_type;  // "random" or "structured"
    std::string label;
    int q, t, gates, shots;
    double pbc_us, mbqc_us, o1_us, wqc_us;  // µs per shot, all four pipelines
    double avg_weight;  // avg magic weight from O1
    double frac_ok;     // fraction of shots satisfying Theorem 1 bound
    double wqc_avg_w;   // precomp_avg_weight from 1WQC
    int    wqc_layers;  // precomp_num_layers from 1WQC
};

// Run all four pipelines on the circuit at BD/name.qasm.
// gates: raw gate count passed through to CSV (0 for structured circuits).
static LargeRow bench_circuit(const std::string& name,
                               const std::string& circ_type,
                               const std::string& label,
                               int gates, int shots, unsigned seed) {
    // Parse once to get MsiResult for O1 (no file output).
    QuCirc    qc(BD, name);
    MsiResult msi = qc.msi_circuit("", "");

    using Clock = std::chrono::steady_clock;
    using us    = std::chrono::duration<double, std::micro>;

    // PBC
    auto t0 = Clock::now();
    PbcResult r_pbc = run_pbc(BD, name, "MSI_pbc", "Out_pbc", "Res_pbc",
                               shots, 0, true, GO, seed, NT);
    double pbc_us = us(Clock::now() - t0).count() / shots;
    cleanup(BD);

    // MBQC
    auto t1 = Clock::now();
    run_pbc_mbqc(BD, name, "MSI_mbqc", "Out_mbqc", "Res_mbqc",
                 shots, 0, true, GO, seed, NT);
    double mbqc_us = us(Clock::now() - t1).count() / shots;
    cleanup(BD);

    // O1 (uses pre-parsed MsiResult, no file I/O for MSI)
    auto t2 = Clock::now();
    O1Result o1r = run_o1_order(msi, shots, true, GO, seed);
    double o1_us = us(Clock::now() - t2).count() / shots;

    // 1WQC with O1 ordering
    auto t3 = Clock::now();
    PbcResult r_wqc = run_pbc_1wqc(BD, name, "MSI_1wqc", "Out_1wqc", "Res_1wqc",
                                    ProcessingOrder::O1, shots, 0, true, GO, seed, NT);
    double wqc_us = us(Clock::now() - t3).count() / shots;
    cleanup(BD);

    LargeRow row;
    row.circ_type  = circ_type;
    row.label      = label;
    row.q          = r_pbc.q_count;
    row.t          = r_pbc.t_count;
    row.gates      = gates;
    row.shots      = shots;
    row.pbc_us     = pbc_us;
    row.mbqc_us    = mbqc_us;
    row.o1_us      = o1_us;
    row.wqc_us     = wqc_us;
    row.avg_weight = o1r.avg_magic_weight;
    row.frac_ok    = o1r.fraction_bounds_satisfied;
    row.wqc_avg_w  = r_wqc.precomp_avg_weight;
    row.wqc_layers = r_wqc.precomp_num_layers;
    return row;
}

// ── I/O helpers ───────────────────────────────────────────────────────────────

static void print_table_header() {
    // Column widths: label(26) q(4) t(5) shots(6) PBC(9) MBQC(9) O1(9) 1WQC(9)
    //                avgW(7) ok%(6) Wqc(7) L(4)
    std::cout
        << std::left  << std::setw(26) << "Circuit"
        << std::right
        << std::setw(4)  << "q"
        << std::setw(5)  << "t"
        << std::setw(6)  << "sh"
        << std::setw(9)  << "PBC"
        << std::setw(9)  << "MBQC"
        << std::setw(9)  << "O1"
        << std::setw(9)  << "1WQC"
        << std::setw(7)  << "avgW"
        << std::setw(6)  << "ok%"
        << std::setw(7)  << "1Ww"
        << std::setw(4)  << "L"
        << "\n"
        << "   (µs/shot per pipeline — PBC/MBQC/O1/1WQC)  avgW=O1 magic weight\n"
        << std::string(101, '-') << "\n";
}

static void print_row(const LargeRow& r) {
    std::cout << std::fixed
              << std::left  << std::setw(26) << r.label
              << std::right
              << std::setw(4)  << r.q
              << std::setw(5)  << r.t
              << std::setw(6)  << r.shots
              << std::setw(9)  << std::setprecision(1) << r.pbc_us
              << std::setw(9)  << r.mbqc_us
              << std::setw(9)  << r.o1_us
              << std::setw(9)  << r.wqc_us
              << std::setw(7)  << std::setprecision(2) << r.avg_weight
              << std::setw(6)  << std::setprecision(1) << (r.frac_ok * 100.0)
              << std::setw(7)  << std::setprecision(2) << r.wqc_avg_w
              << std::setw(4)  << r.wqc_layers
              << "\n";
}

static void print_summary(const std::vector<LargeRow>& rows) {
    if (rows.empty()) return;
    double spbc=0, smbqc=0, so1=0, swqc=0, sw=0, sfrac=0;
    for (const auto& r : rows) {
        spbc += r.pbc_us; smbqc += r.mbqc_us;
        so1  += r.o1_us;  swqc  += r.wqc_us;
        sw   += r.avg_weight; sfrac += r.frac_ok;
    }
    int n = (int)rows.size();
    std::cout << std::string(101, '-') << "\n"
              << std::fixed << std::setprecision(1)
              << "  avg  PBC=" << spbc/n << " MBQC=" << smbqc/n
              << " O1=" << so1/n << " 1WQC=" << swqc/n << " µs/shot"
              << "  avgW=" << std::setprecision(2) << sw/n
              << "  ok%=" << std::setprecision(1) << 100.0*sfrac/n << "\n"
              << "  MBQC/PBC=" << std::setprecision(2) << smbqc/spbc
              << "x  O1/PBC=" << so1/spbc << "x\n\n";
}

static const char* CSV_HDR =
    "circ_type,label,q,t,gates,shots,"
    "pbc_us,mbqc_us,o1_us,wqc_us,"
    "avg_weight,frac_ok,wqc_avg_w,wqc_layers\n";

static void csv_row(std::ofstream& f, const LargeRow& r) {
    // Quote label if it contains a comma (e.g. hidden-shift "HS(12q,sparse)").
    std::string lbl = r.label;
    if (lbl.find(',') != std::string::npos)
        lbl = "\"" + lbl + "\"";
    f << std::fixed << std::setprecision(3)
      << r.circ_type << "," << lbl << ","
      << r.q << "," << r.t << "," << r.gates << "," << r.shots << ","
      << r.pbc_us << "," << r.mbqc_us << "," << r.o1_us << "," << r.wqc_us << ","
      << r.avg_weight << "," << std::setprecision(4) << r.frac_ok << ","
      << std::setprecision(3) << r.wqc_avg_w << "," << r.wqc_layers << "\n";
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
    std::filesystem::create_directories(BD);
    std::filesystem::create_directories(OUT_DIR);

    std::ofstream csv_a(OUT_DIR + "bench_large_A.csv");
    std::ofstream csv_b(OUT_DIR + "bench_large_B.csv");
    csv_a << CSV_HDR;
    csv_b << CSV_HDR;

    std::cout << std::fixed;
    std::cout << "==================================================================\n";
    std::cout << " LARGE-CIRCUIT PIPELINE BENCHMARK\n";
    std::cout << " PBC / MBQC / O1 / 1WQC(O1)   dummy=true  go=1  threads=1\n";
    std::cout << "==================================================================\n\n";

    // ═══════════════════════════════════════════════════════════════════════
    // SECTION A: Random circuit scaling study
    //
    // t_prob=0.25 among single-qubit gates, cx_prob=0.30.
    // Expected T after T-opt ≈ gates × 0.70 × 0.25 × ~0.85 (T-opt factor).
    // Gates chosen so that expected raw T ≈ t_target / (0.70 × 0.25) = t_target × 5.71.
    // ═══════════════════════════════════════════════════════════════════════

    std::cout << "──────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION A: Random circuit scaling  (q=8–20, t_target≈30–235)\n";
    std::cout << "──────────────────────────────────────────────────────────────────\n\n";

    struct RandCfg {
        std::string label;
        int nq, ng, nc, shots;
        unsigned seed;
    };

    // t_prob=0.25, cx_prob=0.30 throughout.
    // ng chosen so expected raw T ≈ target; T-opt reduces further.
    static const double TP = 0.25, CP = 0.30;

    const std::vector<RandCfg> rand_cfgs = {
        // label                  nq   ng    nc  shots  seed
        { "8q  t≈30  (A1)",       8,  172,  10,  1024, 10001 },
        { "8q  t≈60  (A2)",       8,  343,  10,   512, 10002 },
        { "8q  t≈120 (A3)",       8,  686,   8,   256, 10003 },
        { "10q t≈45  (A4)",      10,  257,   8,   512, 10004 },
        { "10q t≈90  (A5)",      10,  514,   8,   256, 10005 },
        { "10q t≈175 (A6)",      10, 1000,   6,   128, 10006 },
        { "12q t≈55  (A7)",      12,  314,   8,   512, 10007 },
        { "12q t≈110 (A8)",      12,  629,   6,   256, 10008 },
        { "12q t≈215 (A9)",      12, 1229,   5,   128, 10009 },
        { "14q t≈75  (A10)",     14,  429,   6,   256, 10010 },
        { "14q t≈145 (A11)",     14,  829,   5,   128, 10011 },
        { "16q t≈95  (A12)",     16,  543,   5,   256, 10012 },
        { "16q t≈185 (A13)",     16, 1057,   5,   128, 10013 },
        { "20q t≈120 (A14)",     20,  686,   5,   128, 10014 },
        { "20q t≈235 (A15)",     20, 1343,   5,    64, 10015 },
    };

    for (const auto& cfg : rand_cfgs) {
        std::cout << "\n--- " << cfg.label << "  ("
                  << cfg.nc << " circuits, " << cfg.shots << " shots) ---\n";
        print_table_header();

        std::mt19937 rng(cfg.seed);
        std::vector<LargeRow> rows;
        rows.reserve(cfg.nc);

        for (int i = 0; i < cfg.nc; ++i) {
            std::string nm = "rand_lp_" + std::to_string(i);
            make_circuit(BD, nm, cfg.nq, cfg.ng, TP, CP, rng);
            unsigned s = rng();
            LargeRow r = bench_circuit(nm, "random", cfg.label, cfg.ng, cfg.shots, s);
            std::filesystem::remove(BD + nm + ".qasm");
            print_row(r);
            csv_a << std::flush;
            csv_row(csv_a, r);
            rows.push_back(r);
        }
        print_summary(rows);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // SECTION B: Structured circuits at larger scale
    //
    // Five families, each extended beyond the parameter ranges in
    // bench_structured.cpp (which reached n_tof≤6, n_bits≤4, n_ctrl≤6,
    // q≤10 for hidden-shift, 8q/2L for T-layer cake).
    // ═══════════════════════════════════════════════════════════════════════

    std::cout << "──────────────────────────────────────────────────────────────────\n";
    std::cout << " SECTION B: Structured circuits (larger instances)\n";
    std::cout << "──────────────────────────────────────────────────────────────────\n\n";

    // ── B1: Toffoli cascade ──────────────────────────────────────────────────
    // Previous: n_tof=1–6 (q=3–8, t≤42 raw).  New: n_tof=7–14.

    std::cout << "-- B1: Toffoli cascade (n_tof=7,9,11,13; q=9,11,13,15) --\n";
    print_table_header();
    {
        std::vector<LargeRow> rows;
        for (int n : {7, 9, 11, 13}) {
            std::string nm  = "tof_cascade_" + std::to_string(n);
            std::string lbl = "Cascade(" + std::to_string(n) + " Tof)";
            generate_toffoli_cascade(BD, nm, n);
            int shots = (n <= 10) ? 512 : 256;
            LargeRow r = bench_circuit(nm, "structured", lbl, 0, shots, 77777);
            std::filesystem::remove(BD + nm + ".qasm");
            print_row(r); csv_row(csv_b, r); rows.push_back(r);
        }
        print_summary(rows);
    }

    // ── B2: Ripple-carry adder ────────────────────────────────────────────
    // Previous: n_bits=1–4 (q=4–13, t≤56 raw).  New: n_bits=5,7,9.

    std::cout << "-- B2: Ripple-carry adder (n_bits=5,7,9; q=16,22,28) --\n";
    print_table_header();
    {
        std::vector<LargeRow> rows;
        for (int nb : {5, 7, 9}) {
            std::string nm  = "adder_" + std::to_string(nb) + "bit";
            std::string lbl = "Adder(" + std::to_string(nb) + "-bit)";
            generate_ripple_adder(BD, nm, nb);
            int shots = (nb <= 6) ? 256 : 128;
            LargeRow r = bench_circuit(nm, "structured", lbl, 0, shots, 77777);
            std::filesystem::remove(BD + nm + ".qasm");
            print_row(r); csv_row(csv_b, r); rows.push_back(r);
        }
        print_summary(rows);
    }

    // ── B3: MCX ladder ────────────────────────────────────────────────────
    // Previous: n_ctrl=2–6 (q=3–11, t≤49 raw).  New: n_ctrl=7,9,11.

    std::cout << "-- B3: MCX ladder (n_ctrl=7,9,11; q=13,17,21) --\n";
    print_table_header();
    {
        std::vector<LargeRow> rows;
        for (int nc : {7, 9, 11}) {
            std::string nm  = "mcx_" + std::to_string(nc) + "ctrl";
            std::string lbl = "MCX(" + std::to_string(nc) + " ctrl)";
            generate_mcx_ladder(BD, nm, nc);
            int shots = (nc <= 8) ? 256 : 128;
            LargeRow r = bench_circuit(nm, "structured", lbl, 0, shots, 77777);
            std::filesystem::remove(BD + nm + ".qasm");
            print_row(r); csv_row(csv_b, r); rows.push_back(r);
        }
        print_summary(rows);
    }

    // ── B4: Hidden-shift ──────────────────────────────────────────────────
    // Previous: q≤10.  New: q=12,14,16 with three shift densities each.
    // T-count = popcount(shift_bits) — small but all T independent (ideal for 1WQC).

    std::cout << "-- B4: Hidden-shift (q=12,14,16; sparse/half/dense shifts) --\n";
    print_table_header();
    {
        std::vector<LargeRow> rows;
        struct HSCfg { int nq; uint64_t shift; std::string tag; };
        const std::vector<HSCfg> hs_cfgs = {
            // sparse: alternating bits
            { 12, 0b101010101010ULL,       "HS(12q,sparse)" },
            { 12, 0b111100001111ULL,       "HS(12q,half)"   },
            { 12, (1ULL<<12)-1,            "HS(12q,dense)"  },
            { 14, 0b10101010101010ULL,     "HS(14q,sparse)" },
            { 14, 0b11110000111100ULL,     "HS(14q,half)"   },
            { 14, (1ULL<<14)-1,            "HS(14q,dense)"  },
            { 16, 0b1010101010101010ULL,   "HS(16q,sparse)" },
            { 16, 0b1111000011110000ULL,   "HS(16q,half)"   },
            { 16, (1ULL<<16)-1,            "HS(16q,dense)"  },
        };
        for (const auto& hc : hs_cfgs) {
            std::string nm = "hs_" + std::to_string(hc.nq) + "q_"
                           + std::to_string(hc.shift);
            generate_hidden_shift(BD, nm, hc.nq, hc.shift);
            LargeRow r = bench_circuit(nm, "structured", hc.tag, 0, 512, 77777);
            std::filesystem::remove(BD + nm + ".qasm");
            print_row(r); csv_row(csv_b, r); rows.push_back(r);
        }
        print_summary(rows);
    }

    // ── B5: T-layer cake ─────────────────────────────────────────────────
    // Previous: max 8q/2L.  New: up to 12q/5L.
    // Raw T = n_qubits × n_layers (before T-opt).

    std::cout << "-- B5: T-layer cake (8–14q, 3–5 layers) --\n";
    print_table_header();
    {
        std::vector<LargeRow> rows;
        struct TLCfg { int nq, nl; };
        const std::vector<TLCfg> tl_cfgs = {
            {  8, 4 },   // 32 raw T
            { 10, 4 },   // 40 raw T
            { 12, 3 },   // 36 raw T
            { 12, 4 },   // 48 raw T
            { 12, 5 },   // 60 raw T
            { 14, 3 },   // 42 raw T
            { 14, 4 },   // 56 raw T
        };
        for (const auto& tl : tl_cfgs) {
            std::string nm  = "tlayer_" + std::to_string(tl.nq)
                            + "q_" + std::to_string(tl.nl) + "L";
            std::string lbl = "TLayer(" + std::to_string(tl.nq)
                            + "q," + std::to_string(tl.nl) + "L)";
            generate_t_layer_cake(BD, nm, tl.nq, tl.nl);
            int shots = (tl.nq * tl.nl <= 48) ? 512 : 256;
            LargeRow r = bench_circuit(nm, "structured", lbl, 0, shots, 77777);
            std::filesystem::remove(BD + nm + ".qasm");
            print_row(r); csv_row(csv_b, r); rows.push_back(r);
        }
        print_summary(rows);
    }

    // ── Done ─────────────────────────────────────────────────────────────────

    std::filesystem::remove_all(BD);
    csv_a.close(); csv_b.close();

    std::cout << "==================================================================\n";
    std::cout << " BENCHMARK COMPLETE\n";
    std::cout << " CSV results written to:\n";
    std::cout << "   " << OUT_DIR << "bench_large_A.csv\n";
    std::cout << "   " << OUT_DIR << "bench_large_B.csv\n";
    std::cout << "==================================================================\n";
    return 0;
}
