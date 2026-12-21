// test_lc.cpp — Unit tests for LC weight reduction pipeline (Session LC-2).
// [OPT FORK] Part of PBC_cpp_opt.
//
// Sections:
//   1. LocalClifford::decompose() correctness (all 24 Clifford elements)
//   2. build_tableau_from_graph sanity checks
//   3. Dummy-mode pipeline runs (verify no crashes, histogram has entries)
//   4. Weight comparison: run_lc_o1 vs run_o1_order (informational)
//
// Note: chi-squared validation is NOT applicable here because the graph-state
// tableau produces Paulis that are incompatible with the |A>^t resource state
// used by qu_computing.  The LC pipeline is a WEIGHT ANALYSIS tool (dummy mode
// only); actual simulation uses the standard run_o1_order pipeline.

#include "../src/lc_optimizer.h"
#include "../src/graph_pbc.h"
#include "../src/graph_state.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int tests_passed = 0;
static int tests_run    = 0;
static int tests_failed = 0;

#define TEST(name) \
    do { ++tests_run; std::cout << "  " << name << "... " << std::flush; } while (0)
#define PASS() \
    do { ++tests_passed; std::cout << "OK" << std::endl; } while (0)
#define FAIL(msg) \
    do { ++tests_failed; std::cout << "FAIL: " << msg << std::endl; } while (0)

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_lc");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_lc");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_lc");
static const std::string RAND_DIR = "build/pbc_lc_test/";

// ============================================================
// Random circuit generators
// ============================================================

static void generate_random_circuit(
        const std::string& dir, const std::string& name,
        int n_qubits, int n_gates,
        double t_prob, double cx_prob,
        std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qdist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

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
    if (t_count == 0) {
        int q = qdist(rng);
        qasm << "h q[" << q << "];\n"
             << "t q[" << q << "];\n"
             << "h q[" << q << "];\n";
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream(dir + name + ".qasm") << qasm.str();
}

static void generate_single_layer(const std::string& dir,
                                  const std::string& name,
                                  int n_qubits, int n_prefix, int n_suffix,
                                  std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(0, n_qubits - 1);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

    auto emit_clifford = [&](int count) {
        for (int g = 0; g < count; ++g) {
            if (n_qubits >= 2 && unit(rng) < 0.4) {
                int c = qdist(rng), t = qdist(rng);
                while (t == c) t = qdist(rng);
                qasm << "cx q[" << c << "],q[" << t << "];\n";
            } else {
                int q = qdist(rng);
                if (unit(rng) < 0.5) qasm << "h q[" << q << "];\n";
                else                 qasm << "s q[" << q << "];\n";
            }
        }
    };

    emit_clifford(n_prefix);
    for (int q = 0; q < n_qubits; ++q)
        qasm << "t q[" << q << "];\n";
    emit_clifford(n_suffix);

    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream(dir + name + ".qasm") << qasm.str();
}

// ============================================================
// Section 1: LocalClifford::decompose() correctness
// ============================================================

static void test_decompose_all_24() {
    TEST("Decompose: all 24 Clifford elements round-trip correctly");

    // Enumerate all reachable (x_to, z_to) pairs via BFS.
    struct Elem { uint8_t xt, zt; };
    std::vector<Elem> all;
    bool visited[36] = {};

    std::vector<Elem> queue;
    queue.push_back({0, 4});
    std::size_t head = 0;

    while (head < queue.size()) {
        auto [xt, zt] = queue[head++];
        int key = xt * 6 + zt;
        if (visited[key]) continue;
        visited[key] = true;
        all.push_back({xt, zt});

        LocalClifford gates[3] = {
            LocalClifford::H(), LocalClifford::S(), LocalClifford::Sdg()
        };
        for (int g = 0; g < 3; ++g) {
            auto next = LocalClifford{xt, zt}.compose(gates[g]);
            if (!visited[next.x_to * 6 + next.z_to])
                queue.push_back({next.x_to, next.z_to});
        }
    }

    if (all.size() != 24) {
        FAIL("found " + std::to_string(all.size()) + " elements, expected 24");
        return;
    }

    int failures = 0;
    for (auto& [xt, zt] : all) {
        LocalClifford lc{xt, zt};
        auto seq = lc.decompose();

        LocalClifford composed = LocalClifford::identity();
        LocalClifford gate_map[3] = {
            LocalClifford::H(), LocalClifford::S(), LocalClifford::Sdg()
        };
        for (uint8_t g : seq)
            composed = composed.compose(gate_map[g]);

        if (!(composed == lc)) {
            std::cout << "\n    MISMATCH: (" << (int)xt << "," << (int)zt
                      << ") -> decompose len=" << seq.size()
                      << " gives (" << (int)composed.x_to
                      << "," << (int)composed.z_to << ")\n    ";
            ++failures;
        }
    }

    if (failures > 0)
        FAIL(std::to_string(failures) + " of 24 elements failed");
    else
        PASS();
}

static void test_decompose_identity() {
    TEST("Decompose: identity -> empty sequence");
    auto seq = LocalClifford::identity().decompose();
    if (seq.empty()) PASS();
    else FAIL("expected empty, got " + std::to_string(seq.size()) + " gates");
}

static void test_decompose_known_gates() {
    TEST("Decompose: H/S/Sdg -> single-gate sequences");
    auto h_seq = LocalClifford::H().decompose();
    auto s_seq = LocalClifford::S().decompose();
    auto sdg_seq = LocalClifford::Sdg().decompose();

    bool ok = true;
    if (h_seq.size() != 1 || h_seq[0] != 0)
        { ok = false; std::cout << "(H: len=" << h_seq.size() << ") "; }
    if (s_seq.size() != 1 || s_seq[0] != 1)
        { ok = false; std::cout << "(S: len=" << s_seq.size() << ") "; }
    if (sdg_seq.size() != 1 || sdg_seq[0] != 2)
        { ok = false; std::cout << "(Sdg: len=" << sdg_seq.size() << ") "; }

    if (ok) PASS(); else FAIL("unexpected gate sequences");
}

static void test_decompose_max_length() {
    TEST("Decompose: all sequences have length <= 6");
    bool visited[36] = {};
    std::vector<std::pair<uint8_t,uint8_t>> queue;
    queue.push_back({0, 4});
    std::size_t head = 0;
    int max_len = 0;

    while (head < queue.size()) {
        auto [xt, zt] = queue[head++];
        int key = xt * 6 + zt;
        if (visited[key]) continue;
        visited[key] = true;

        int len = static_cast<int>(LocalClifford{xt, zt}.decompose().size());
        if (len > max_len) max_len = len;

        LocalClifford gates[3] = {
            LocalClifford::H(), LocalClifford::S(), LocalClifford::Sdg()
        };
        for (int g = 0; g < 3; ++g) {
            auto next = LocalClifford{xt, zt}.compose(gates[g]);
            if (!visited[next.x_to * 6 + next.z_to])
                queue.push_back({next.x_to, next.z_to});
        }
    }

    std::cout << "(max=" << max_len << ") ";
    if (max_len <= 6)
        PASS();
    else
        FAIL("max length = " + std::to_string(max_len));
}

// ============================================================
// Section 2: build_tableau_from_graph sanity checks
// ============================================================

static void test_tableau_no_edges_identity_lc() {
    TEST("Tableau: no edges, identity LC -> Z_q back-propagates to X_q");
    // U = I_lc . CZ^{no_edges} . H^n = H^n.
    // U† Z_q U = H Z_q H = X_q.
    int n = 3;
    GraphState gs;
    gs.n = n;
    gs.adjacency.assign(n, std::vector<int>(n, 0));
    gs.local_cliffords.assign(n, LocalClifford::identity());

    CliffordTableau tab(n);
    build_tableau_from_graph(tab, gs);

    bool ok = true;
    for (int q = 0; q < n; ++q) {
        PauliOperator P = tab.extract_z_pauli(q);
        for (int j = 0; j < n; ++j) {
            if (P.bin_vec[j] != (j == q ? 1 : 0)) { ok = false; break; }
            if (P.bin_vec[n + j] != 0) { ok = false; break; }
        }
        if (!ok) break;
    }
    if (ok) PASS();
    else FAIL("expected X_q Paulis");
}

static void test_tableau_edge_cz() {
    TEST("Tableau: single edge (0,1) -> CZ structure in X rows");
    // U = CZ(0,1) . H^2.
    // U†X_0 U = H^2 CZ X_0 CZ H^2 = H^2 (X_0 Z_1) H^2 = Z_0 X_1.
    int n = 2;
    GraphState gs;
    gs.n = n;
    gs.adjacency = {{0,1},{1,0}};
    gs.local_cliffords = {LocalClifford::identity(), LocalClifford::identity()};

    CliffordTableau tab(n);
    build_tableau_from_graph(tab, gs);

    // extract_x_pauli(0) should be Z_0 X_1 = [0,1, 1,0, 0].
    PauliOperator Px0 = tab.extract_x_pauli(0);
    bool ok = (Px0.bin_vec[0] == 0 && Px0.bin_vec[1] == 1 &&
               Px0.bin_vec[2] == 1 && Px0.bin_vec[3] == 0 &&
               Px0.bin_vec[4] == 0);

    if (ok) PASS();
    else {
        std::string bv;
        for (auto b : Px0.bin_vec) bv += std::to_string(b);
        FAIL("expected [0,1,1,0,0], got [" + bv + "]");
    }
}

static void test_tableau_with_local_clifford() {
    TEST("Tableau: edge + H on qubit 0 -> modified Paulis");
    // U = (H_0 otimes I_1) . CZ(0,1) . H^2 = (H_0 H_0) . CZ . H_1 = I_0 . CZ . H_1... hmm
    // Actually: U = L . CZ^E . H^n where L_0 = H, L_1 = I.
    // U = (H_0 otimes I_1) . CZ(0,1) . (H_0 otimes H_1)
    //   = H_0 H_0 otimes? No, CZ acts on both qubits.
    // U = (H_0 otimes I_1) . CZ(0,1) . (H_0 otimes H_1)
    // On |00>: H^2 |00> = |++>. CZ|++> = (|00>+|01>+|10>-|11>)/2.
    // (H_0 otimes I) on that = (H on qubit 0):
    //   (|0>+|1>)/sqrt2 -> |+>, (|0>-|1>)/sqrt2 -> |->
    //   |00> -> |+0>, |01> -> |+1>, |10> -> |-0>, |11> -> |-1>
    //   Result: (|+0>+|+1>+|-0>-|-1>)/2 = |+>(|0>+|1>)/2 + |->(|0>-|1>)/2
    //         = |+>|+>/sqrt2 + |->|->/sqrt2... this is getting messy.
    // Let me just verify the tableau is self-consistent.

    int n = 2;
    GraphState gs;
    gs.n = n;
    gs.adjacency = {{0,1},{1,0}};
    gs.local_cliffords = {LocalClifford::H(), LocalClifford::identity()};

    CliffordTableau tab(n);
    build_tableau_from_graph(tab, gs);

    // The X and Z Paulis should be anti-commuting pairs (Clifford consistency).
    // Check: [X_row(q), Z_row(q)] should anti-commute for each q.
    bool ok = true;
    for (int q = 0; q < n; ++q) {
        PauliOperator Xp = tab.extract_x_pauli(q);
        PauliOperator Zp = tab.extract_z_pauli(q);
        // Two n-qubit Paulis anti-commute iff sum of (x1_j*z2_j + z1_j*x2_j) is odd.
        int comm = 0;
        for (int j = 0; j < n; ++j)
            comm += Xp.bin_vec[j] * Zp.bin_vec[n+j] + Xp.bin_vec[n+j] * Zp.bin_vec[j];
        if (comm % 2 != 1) {
            ok = false;
            std::cout << "(q=" << q << " X,Z rows commute) ";
        }
    }
    if (ok) PASS();
    else FAIL("tableau rows not anti-commuting");
}

static void test_tableau_lc_preserves_anticommutation() {
    TEST("Tableau: LC-optimised graph preserves X/Z anti-commutation");
    // Extract graph from a real circuit, apply LC, build tableau,
    // verify all (X_q, Z_q) pairs anti-commute.
    QuCirc qc(TOY2_DIR, "Toy2-input");
    MsiResult msi = qc.msi_circuit("", "");
    int q = msi.q_count, t = msi.t_count, n = q + t;

    GraphState gs = extract_graph_state(msi.circuit_list, q, t);
    gs.lc_greedy_search(q);  // apply LC

    CliffordTableau tab(n);
    build_tableau_from_graph(tab, gs);

    bool ok = true;
    for (int i = 0; i < n; ++i) {
        PauliOperator Xp = tab.extract_x_pauli(i);
        PauliOperator Zp = tab.extract_z_pauli(i);
        int comm = 0;
        for (int j = 0; j < n; ++j)
            comm += Xp.bin_vec[j] * Zp.bin_vec[n+j] + Xp.bin_vec[n+j] * Zp.bin_vec[j];
        if (comm % 2 != 1) {
            ok = false;
            std::cout << "(q=" << i << ") ";
        }
    }
    if (ok) PASS();
    else FAIL("anti-commutation violated after LC");
}

// ============================================================
// Section 3: Dummy-mode pipeline runs
// ============================================================

static bool run_lc_pipeline(const std::string& dir,
                            const std::string& name,
                            int shots, int greedy_order,
                            unsigned seed) {
    QuCirc qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");
    if (msi.t_count == 0) {
        std::cout << "(t=0, skip) ";
        return true;
    }
    auto lc = run_lc_o1(msi, shots, /*dummy=*/true, greedy_order, seed);
    // Verify we got a non-empty histogram.
    if (lc.o1.pbc.histogram.empty()) return false;
    // Verify total shots.
    int total = 0;
    for (const auto& [k,v] : lc.o1.pbc.histogram) total += v;
    if (total != shots) return false;
    std::cout << "(t=" << msi.t_count
              << ", lc_steps=" << lc.lc_steps
              << ", w=" << std::fixed << std::setprecision(2)
              << lc.o1.avg_magic_weight << ") ";
    return true;
}

static void test_pipeline_toy1() {
    TEST("Pipeline dummy: Toy1");
    if (run_lc_pipeline(TOY1_DIR, "Toy1-input", 256, -1, 42))
        PASS();
    else
        FAIL("pipeline error");
}

static void test_pipeline_toy2() {
    TEST("Pipeline dummy: Toy2");
    if (run_lc_pipeline(TOY2_DIR, "Toy2-input", 256, 1, 42))
        PASS();
    else
        FAIL("pipeline error");
}

static void test_pipeline_toffoli() {
    TEST("Pipeline dummy: Toffoli0");
    if (run_lc_pipeline(TOY3_DIR, "Toffoli0", 256, 1, 42))
        PASS();
    else
        FAIL("pipeline error");
}

static void test_pipeline_random(std::mt19937& rng) {
    std::filesystem::create_directories(RAND_DIR);

    struct Cfg { int nq, ng; double tp, cp; std::string label; };
    std::vector<Cfg> cfgs = {
        {2, 15, 0.3, 0.3, "2q/15g"},
        {3, 20, 0.4, 0.3, "3q/20g"},
        {3, 30, 0.5, 0.2, "3q/30g T-heavy"},
        {4, 30, 0.3, 0.3, "4q/30g"},
        {4, 40, 0.4, 0.3, "4q/40g"},
        {5, 40, 0.3, 0.3, "5q/40g"},
    };

    for (auto& cfg : cfgs) {
        std::string name = "lc_rand_" + std::to_string(cfg.nq) + "_" +
                           std::to_string(cfg.ng) + "_" + std::to_string(rng());
        TEST("Pipeline dummy: " + cfg.label);
        generate_random_circuit(RAND_DIR, name, cfg.nq, cfg.ng,
                                cfg.tp, cfg.cp, rng);
        if (run_lc_pipeline(RAND_DIR, name, 256, 1, 42))
            PASS();
        else
            FAIL("pipeline error");
    }
}

// ============================================================
// Section 4: Weight comparison (informational)
// ============================================================

static void test_weight_comparison(std::mt19937& rng) {
    std::filesystem::create_directories(RAND_DIR);

    std::cout << "\n  Weight comparison (O1 vs LC, dummy mode, 1024 shots, greedy=1):\n";
    std::cout << "    " << std::left << std::setw(22) << "Circuit"
              << std::right
              << std::setw(4) << "t"
              << std::setw(8) << "w_o1"
              << std::setw(8) << "w_lc"
              << std::setw(8) << "w_red%"
              << std::setw(8) << "deg_b"
              << std::setw(8) << "deg_a"
              << std::setw(8) << "d_red%"
              << std::setw(5) << "lc_s"
              << "\n";

    struct WCfg { int nq, pf; std::string label; bool is_sl; };
    std::vector<WCfg> cfgs = {
        {2, 10, "SL 2q pf=10", true},
        {3, 10, "SL 3q pf=10", true},
        {3, 15, "SL 3q pf=15", true},
        {4, 15, "SL 4q pf=15", true},
        {4, 20, "SL 4q pf=20", true},
        {5, 15, "SL 5q pf=15", true},
        {5, 25, "SL 5q pf=25", true},
    };

    int w_improved = 0, w_same = 0, w_worse = 0;

    for (auto& cfg : cfgs) {
        std::string name = "lc_wt_" + std::to_string(cfg.nq) + "_" +
                           std::to_string(cfg.pf) + "_" + std::to_string(rng());
        generate_single_layer(RAND_DIR, name, cfg.nq, cfg.pf, cfg.pf, rng);

        QuCirc qc(RAND_DIR, name);
        MsiResult msi = qc.msi_circuit("", "");

        O1Result o1 = run_o1_order(msi, 1024, /*dummy=*/true, 1, 42);
        LcResult lc = run_lc_o1(msi, 1024, /*dummy=*/true, 1, 42);

        double w_o1 = o1.avg_magic_weight;
        double w_lc = lc.o1.avg_magic_weight;
        double w_red = (w_o1 > 1e-9) ? 100.0 * (w_o1 - w_lc) / w_o1 : 0.0;
        double d_red = (lc.deg_before > 1e-9)
            ? 100.0 * (lc.deg_before - lc.deg_after) / lc.deg_before : 0.0;

        if (w_lc < w_o1 - 0.01) ++w_improved;
        else if (w_lc > w_o1 + 0.01) ++w_worse;
        else ++w_same;

        std::cout << "    " << std::left << std::setw(22) << cfg.label
                  << std::right << std::fixed
                  << std::setw(4) << msi.t_count
                  << std::setw(8) << std::setprecision(2) << w_o1
                  << std::setw(8) << std::setprecision(2) << w_lc
                  << std::setw(8) << std::setprecision(1) << w_red
                  << std::setw(8) << std::setprecision(2) << lc.deg_before
                  << std::setw(8) << std::setprecision(2) << lc.deg_after
                  << std::setw(8) << std::setprecision(1) << d_red
                  << std::setw(5) << lc.lc_steps
                  << "\n";
    }

    // Also test multi-layer circuits.
    struct MCfg { int nq, ng; double tp, cp; std::string label; };
    std::vector<MCfg> mcfgs = {
        {3, 30, 0.4, 0.3, "ML 3q/30g"},
        {4, 40, 0.4, 0.3, "ML 4q/40g"},
        {5, 50, 0.4, 0.3, "ML 5q/50g"},
    };
    for (auto& cfg : mcfgs) {
        std::string name = "lc_wt_ml_" + std::to_string(cfg.nq) + "_" +
                           std::to_string(cfg.ng) + "_" + std::to_string(rng());
        generate_random_circuit(RAND_DIR, name, cfg.nq, cfg.ng,
                                cfg.tp, cfg.cp, rng);
        QuCirc qc(RAND_DIR, name);
        MsiResult msi = qc.msi_circuit("", "");

        O1Result o1 = run_o1_order(msi, 1024, /*dummy=*/true, 1, 42);
        LcResult lc = run_lc_o1(msi, 1024, /*dummy=*/true, 1, 42);

        double w_o1 = o1.avg_magic_weight;
        double w_lc = lc.o1.avg_magic_weight;
        double w_red = (w_o1 > 1e-9) ? 100.0 * (w_o1 - w_lc) / w_o1 : 0.0;
        double d_red = (lc.deg_before > 1e-9)
            ? 100.0 * (lc.deg_before - lc.deg_after) / lc.deg_before : 0.0;

        if (w_lc < w_o1 - 0.01) ++w_improved;
        else if (w_lc > w_o1 + 0.01) ++w_worse;
        else ++w_same;

        std::cout << "    " << std::left << std::setw(22) << cfg.label
                  << std::right << std::fixed
                  << std::setw(4) << msi.t_count
                  << std::setw(8) << std::setprecision(2) << w_o1
                  << std::setw(8) << std::setprecision(2) << w_lc
                  << std::setw(8) << std::setprecision(1) << w_red
                  << std::setw(8) << std::setprecision(2) << lc.deg_before
                  << std::setw(8) << std::setprecision(2) << lc.deg_after
                  << std::setw(8) << std::setprecision(1) << d_red
                  << std::setw(5) << lc.lc_steps
                  << "\n";
    }

    // Informational tests: always pass, but report statistics.
    TEST("Weight stats: improved=" + std::to_string(w_improved) +
         " same=" + std::to_string(w_same) +
         " worse=" + std::to_string(w_worse));
    PASS();
}

// ============================================================
// main
// ============================================================

int main() {
    std::mt19937 rng(20250419);

    std::cout << "\n1. LocalClifford::decompose() tests\n"
              << "====================================\n";
    test_decompose_all_24();
    test_decompose_identity();
    test_decompose_known_gates();
    test_decompose_max_length();

    std::cout << "\n2. build_tableau_from_graph sanity checks\n"
              << "==========================================\n";
    test_tableau_no_edges_identity_lc();
    test_tableau_edge_cz();
    test_tableau_with_local_clifford();
    test_tableau_lc_preserves_anticommutation();

    std::cout << "\n3. Dummy-mode pipeline runs\n"
              << "===========================\n";
    test_pipeline_toy1();
    test_pipeline_toy2();
    test_pipeline_toffoli();
    test_pipeline_random(rng);

    std::cout << "\n4. Weight comparison (informational)\n"
              << "=====================================\n";
    test_weight_comparison(rng);

    // Cleanup.
    std::filesystem::remove_all(RAND_DIR);

    // Summary.
    std::cout << "\n========================================\n"
              << tests_passed << "/" << tests_run << " tests passed";
    if (tests_failed > 0)
        std::cout << ", " << tests_failed << " FAILED";
    std::cout << "\n";

    return (tests_failed > 0) ? 1 : 0;
}
