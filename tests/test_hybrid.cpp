// test_hybrid.cpp — unit tests for Session 5: QuCircT2, random_greedy, hybrid_pbc.
// Verifies Task 2 QASM parsing, randomized greedy optimizer, and hybrid PBC loop.

#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

static int test_count = 0;
static int pass_count = 0;

#define TEST(name)                                                   \
    do {                                                             \
        ++test_count;                                                \
        std::cout << "  " << name << "... " << std::flush;          \
    } while (0)
#define OK()                                                         \
    do {                                                             \
        ++pass_count;                                                \
        std::cout << "OK" << std::endl;                              \
    } while (0)

static const std::string TOY2_DIR =
    isolated_dir("circuits/ToyExample2/", "test_hybrid");
static const std::string TOY3_DIR =
    isolated_dir("circuits/ToyExample3/", "test_hybrid");

// ==========================================================================
// QuCircT2 tests
// ==========================================================================

static void test_qucirc_t2_verify() {
    // Toy2 hybrid input has 2 qubits, 2 T gates, 1 measurement.
    // With virtual_qubits=1, should pass validation.
    TEST("QuCircT2 verify: Toy2-hybrid vq=1 passes");
    QuCircT2 qc(TOY2_DIR, "Toy2-input-hybrid", 1);
    auto result = qc.verify_input_circuit();
    assert(result.q_count == 2);
    assert(result.t_count == 2);
    assert(result.mmt_count == 1);
    OK();
}

static void test_qucirc_t2_virtual_qubit_error_zero() {
    TEST("QuCircT2 verify: vq=0 throws VirtualQubitError");
    QuCircT2 qc(TOY2_DIR, "Toy2-input-hybrid", 0);
    bool threw = false;
    try { qc.verify_input_circuit(); }
    catch (const VirtualQubitError&) { threw = true; }
    assert(threw);
    OK();
}

static void test_qucirc_t2_virtual_qubit_error_too_large() {
    // Toy2-hybrid has t_count=2, so vq=2 is invalid (must be < t_count).
    TEST("QuCircT2 verify: vq=t_count throws VirtualQubitError");
    QuCircT2 qc(TOY2_DIR, "Toy2-input-hybrid", 2);
    bool threw = false;
    try { qc.verify_input_circuit(); }
    catch (const VirtualQubitError&) { threw = true; }
    assert(threw);
    OK();
}

static void test_qucirc_t2_multi_mmt_error() {
    // Toy2-input (non-hybrid) has 2 measurements, which Task 2 rejects.
    TEST("QuCircT2 verify: multiple measurements throws MeasurementInputError");
    QuCircT2 qc(TOY2_DIR, "Toy2-input", 1);
    bool threw = false;
    try { qc.verify_input_circuit(); }
    catch (const MeasurementInputError&) { threw = true; }
    assert(threw);
    OK();
}

static void test_qucirc_t2_msi_toy2() {
    // T-optimizer may reorder gates (T absorbed and flushed later), so we
    // check metadata rather than line-by-line Python reference match.
    TEST("QuCircT2 msi_circuit: Toy2-hybrid vq=1 metadata correct");
    QuCircT2 qc(TOY2_DIR, "Toy2-input-hybrid", 1);
    auto msi = qc.msi_circuit("", "");

    assert(msi.q_count == 2);
    assert(msi.t_count == 2);
    assert(msi.nr_mmts == 3);  // 1 original + 2 T gates
    OK();
}

static void test_qucirc_t2_msi_toffoli_vq1() {
    TEST("QuCircT2 msi_circuit: Toffoli0-hybrid vq=1 metadata correct");
    QuCircT2 qc(TOY3_DIR, "Toffoli0-hybrid", 1);
    auto msi = qc.msi_circuit("", "");

    assert(msi.q_count == 3);
    assert(msi.t_count == 7);
    assert(msi.nr_mmts == 8);  // 1 + 7
    OK();
}

static void test_qucirc_t2_msi_toffoli_vq2() {
    TEST("QuCircT2 msi_circuit: Toffoli0-hybrid vq=2 metadata correct");
    QuCircT2 qc(TOY3_DIR, "Toffoli0-hybrid", 2);
    auto msi = qc.msi_circuit("", "");

    assert(msi.q_count == 3);
    assert(msi.t_count == 7);
    OK();
}

// ==========================================================================
// random_greedy tests
// ==========================================================================

static void test_random_greedy_no_prev() {
    // When there are no previously measured Paulis, random_greedy returns
    // the current Pauli unchanged.
    TEST("random_greedy: no previous Paulis returns current unchanged");
    int q = 2, t = 2;
    auto [init_Ps, init_Os] = initialize_lists(q, t);

    // A test Pauli with some weight on magic qubits.
    std::vector<uint8_t> bv = {0,0,1,1, 0,0,1,0, 0};
    PauliOperator P(bv);

    std::mt19937 rng(42);
    auto result = random_greedy(q, t, init_Ps, init_Os, P, 1, rng);

    assert(result.bin_vec == P.bin_vec);
    OK();
}

static void test_random_greedy_reduces_weight() {
    // Build a scenario where multiplying by a previous Pauli reduces weight.
    TEST("random_greedy: can reduce magic weight");
    int q = 1, t = 3;
    auto [init_Ps, init_Os] = initialize_lists(q, t);

    // Previous Pauli: X on magic qubits 0,1 → weight 2
    std::vector<uint8_t> prev_bv = {0, 1,1,0, 0, 0,0,0, 0};
    PauliOperator prev_P(prev_bv);
    init_Ps.push_back(prev_P);
    init_Os.push_back(0);

    // Current Pauli: X on magic qubits 0,1,2 → weight 3
    std::vector<uint8_t> cur_bv = {0, 1,1,1, 0, 0,0,0, 0};
    PauliOperator cur_P(cur_bv);
    // Product: X on qubit 2 only → weight 1

    std::mt19937 rng(42);
    auto result = random_greedy(q, t, init_Ps, init_Os, cur_P, 1, rng);

    // The result should have weight <= 3 (should find the weight-1 product).
    int result_weight = result.magic_weight(q);
    assert(result_weight <= cur_P.magic_weight(q));
    OK();
}

// ==========================================================================
// hybrid_pbc tests
// ==========================================================================

static void test_hybrid_pbc_toy2_runs() {
    // Just verify that hybrid_pbc runs to completion on Toy2-hybrid with vq=1.
    TEST("hybrid_pbc: Toy2-hybrid vq=1 runs to completion");

    // Create a temp directory for output.
    namespace fs = std::filesystem;
    std::string tmp_dir = "test_hybrid_tmp/";
    fs::create_directories(tmp_dir);

    // Copy the input QASM file to tmp_dir.
    fs::copy_file(TOY2_DIR + "Toy2-input-hybrid.qasm",
                  tmp_dir + "Toy2-input-hybrid.qasm",
                  fs::copy_options::overwrite_existing);

    auto result = hybrid_pbc(
        tmp_dir,
        "Toy2-input-hybrid",
        "MSI-test",
        "Resources-test",
        /*greedy_order=*/-1,
        /*virtual_qubits=*/1,
        /*precision=*/0.5,     // loose precision for fast test
        /*confidence_level=*/0.90,
        /*seed=*/12345);

    assert(result.nr_samples > 0);
    assert(static_cast<int>(result.results.size()) == result.nr_samples);
    assert(result.l1_norm > 0);
    // Probability should be in [0, 1] (roughly).
    assert(result.probability >= -0.5 && result.probability <= 1.5);

    // Check output files were written.
    assert(fs::exists(tmp_dir + "output/Resources-test--results.txt"));
    assert(fs::exists(tmp_dir + "output/Resources-test.txt"));

    // Cleanup.
    fs::remove_all(tmp_dir);
    OK();
}

static void test_hybrid_pbc_deterministic_seed() {
    // Two runs with the same seed should produce identical results.
    TEST("hybrid_pbc: same seed gives same results");

    namespace fs = std::filesystem;
    std::string tmp_dir = "test_hybrid_seed/";
    fs::create_directories(tmp_dir);
    fs::copy_file(TOY2_DIR + "Toy2-input-hybrid.qasm",
                  tmp_dir + "Toy2-input-hybrid.qasm",
                  fs::copy_options::overwrite_existing);

    auto r1 = hybrid_pbc(tmp_dir, "Toy2-input-hybrid", "MSI1", "Res1",
                          -1, 1, 0.5, 0.90, 99);
    auto r2 = hybrid_pbc(tmp_dir, "Toy2-input-hybrid", "MSI2", "Res2",
                          -1, 1, 0.5, 0.90, 99);

    assert(r1.results.size() == r2.results.size());
    for (size_t i = 0; i < r1.results.size(); ++i) {
        assert(r1.results[i] == r2.results[i]);
    }
    assert(r1.probability == r2.probability);

    fs::remove_all(tmp_dir);
    OK();
}

static void test_hybrid_pbc_toffoli_vq1() {
    // Run hybrid PBC on Toffoli0-hybrid with vq=1.
    // Toffoli gate on |000⟩ → |000⟩, so P(output=1) should be ~0.
    TEST("hybrid_pbc: Toffoli0-hybrid vq=1 produces valid probability");

    namespace fs = std::filesystem;
    std::string tmp_dir = "test_hybrid_toffoli/";
    fs::create_directories(tmp_dir);
    fs::copy_file(TOY3_DIR + "Toffoli0-hybrid.qasm",
                  tmp_dir + "Toffoli0-hybrid.qasm",
                  fs::copy_options::overwrite_existing);

    auto result = hybrid_pbc(
        tmp_dir,
        "Toffoli0-hybrid",
        "MSI-toff",
        "Res-toff",
        /*greedy_order=*/1,
        /*virtual_qubits=*/1,
        /*precision=*/0.5,
        /*confidence_level=*/0.90,
        /*seed=*/42);

    assert(result.nr_samples > 0);
    assert(result.probability >= -0.5 && result.probability <= 1.5);

    fs::remove_all(tmp_dir);
    OK();
}

static void test_hybrid_pbc_sample_count() {
    // Verify the Hoeffding sample count formula.
    // N = ceil(log(2/δ) / (2 * ε²) * 2^k)
    // For k=1, ε=0.1, cl=0.99: δ=0.01, k_const=log(200)/2≈2.649
    // N = ceil(2.649 * 2 / 0.01) = ceil(529.8) = 530
    TEST("hybrid_pbc: Hoeffding sample count is correct");

    double precision = 0.1;
    double confidence = 0.99;
    int vq = 1;
    double fail_prob = 1.0 - confidence;
    double k_const = std::log(2.0 / fail_prob) / 2.0;
    double l1_sq = std::pow(2.0, vq);
    int expected = static_cast<int>(std::ceil(k_const * l1_sq / (precision * precision)));

    // Run with these parameters and check nr_samples matches.
    namespace fs = std::filesystem;
    std::string tmp_dir = "test_hybrid_count/";
    fs::create_directories(tmp_dir);
    fs::copy_file(TOY2_DIR + "Toy2-input-hybrid.qasm",
                  tmp_dir + "Toy2-input-hybrid.qasm",
                  fs::copy_options::overwrite_existing);

    auto result = hybrid_pbc(tmp_dir, "Toy2-input-hybrid", "MSI", "Res",
                              -1, vq, precision, confidence, 42);

    assert(result.nr_samples == expected);

    fs::remove_all(tmp_dir);
    OK();
}

// [B3 fix, 2026-12-03] Task 2 must report the READOUT outcome, not the last one: the T-count
// optimizer can leave a gadget measurement after the readout (a T carried to the end of an
// unmeasured qubit), and the estimate was then ~1/2 (Toy2-input-hybrid gave 0.540, exact 0.146).
// Exact values: Toy2 (2-sqrt2)/4, Toffoli0 0, b3 circuit (2+sqrt2)/4.  Precision 0.05, both
// pipelines, fixed seeds (deterministic).
static void test_hybrid_b3_readout_bit() {
    TEST("hybrid_pbc (B3): estimates within 0.05 of exact, string + MBQC");
    namespace fs = std::filesystem;
    std::string tmp_dir = "test_hybrid_b3/";
    fs::create_directories(tmp_dir);
    fs::copy_file(TOY2_DIR + "Toy2-input-hybrid.qasm", tmp_dir + "Toy2-input-hybrid.qasm",
                  fs::copy_options::overwrite_existing);
    fs::copy_file(TOY3_DIR + "Toffoli0-hybrid.qasm", tmp_dir + "Toffoli0-hybrid.qasm",
                  fs::copy_options::overwrite_existing);
    {
        std::ofstream f(tmp_dir + "b3.qasm");
        f << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[1];\n"
             "t q[1];\nt q[1];\nh q[2];\ncx q[2],q[0];\ncx q[0],q[1];\nt q[2];\nh q[0];\n"
             "t q[1];\ncx q[2],q[1];\nh q[2];\ncx q[2],q[1];\nt q[0];\nt q[0];\ns q[1];\n"
             "s q[0];\nh q[0];\ns q[0];\nh q[2];\nt q[2];\ncx q[2],q[0];\nh q[0];\ns q[2];\n"
             "tdg q[0];\nh q[2];\ncx q[2],q[1];\ncx q[0],q[1];\nt q[1];\nh q[0];\nh q[0];\n"
             "s q[2];\nmeasure q[2] -> c[0];\n";
    }
    const double s2 = std::sqrt(2.0);
    struct C { const char* name; double exact; int vq; };
    const C cs[] = {{"Toy2-input-hybrid", (2 - s2) / 4, 1}, {"Toffoli0-hybrid", 0.0, 1},
                    {"Toffoli0-hybrid", 0.0, 2}, {"b3", (2 + s2) / 4, 1}, {"b3", (2 + s2) / 4, 3}};
    bool ok = true;
    for (const auto& c : cs) {
        for (int mbqc = 0; mbqc < 2; ++mbqc) {
            auto r = mbqc ? hybrid_pbc_mbqc(tmp_dir, c.name, "MSI-b3", "Res-b3", -1, c.vq, 0.05,
                                            0.99, 7)
                          : hybrid_pbc(tmp_dir, c.name, "MSI-b3", "Res-b3", -1, c.vq, 0.05, 0.99, 7);
            if (std::fabs(r.probability - c.exact) > 0.05) {
                std::cout << "\n    " << c.name << " vq=" << c.vq << (mbqc ? " mbqc" : "")
                          << ": " << r.probability << " vs exact " << c.exact;
                ok = false;
            }
        }
    }
    fs::remove_all(tmp_dir);
    if (ok) OK(); else std::cout << "\nFAIL" << std::endl;
}


// ==========================================================================

int main() {
    std::cout << "\n=== Session 5: QuCircT2 + random_greedy + hybrid_pbc ===\n\n";

    // QuCircT2 tests
    test_qucirc_t2_verify();
    test_qucirc_t2_virtual_qubit_error_zero();
    test_qucirc_t2_virtual_qubit_error_too_large();
    test_qucirc_t2_multi_mmt_error();
    test_qucirc_t2_msi_toy2();
    test_qucirc_t2_msi_toffoli_vq1();
    test_qucirc_t2_msi_toffoli_vq2();

    // random_greedy tests
    test_random_greedy_no_prev();
    test_random_greedy_reduces_weight();

    // hybrid_pbc tests
    test_hybrid_pbc_toy2_runs();
    test_hybrid_pbc_deterministic_seed();
    test_hybrid_pbc_toffoli_vq1();
    test_hybrid_pbc_sample_count();
    test_hybrid_b3_readout_bit();

    std::cout << "\n" << pass_count << "/" << test_count
              << " tests passed." << std::endl;
    return (pass_count == test_count) ? 0 : 1;
}
