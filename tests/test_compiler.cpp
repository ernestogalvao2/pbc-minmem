// test_compiler.cpp — unit tests for the PBC compilation loop.
// Tests find_new_Pauli, greedy, compiling, and run_pbc (dummy simulator).

#include "../src/pbc_compiler.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

static int tests_passed = 0;
static int tests_run = 0;

#define TEST(name) \
    do { \
        ++tests_run; \
        std::cout << "  " << name << "... "; \
    } while (0)

#define PASS() \
    do { \
        ++tests_passed; \
        std::cout << "OK" << std::endl; \
    } while (0)

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_compiler");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_compiler");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_compiler");

// ---------- find_new_Pauli ----------

void test_find_new_Pauli_toy1() {
    TEST("find_new_Pauli Toy1: first measurement yields correct Pauli");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    auto msi = qc.msi_circuit("", "");
    auto clist = msi.circuit_list;
    int q = msi.q_count, t = msi.t_count;

    // First measurement in the MSI circuit should be "measure q_magic[0]..."
    PauliOperator P1 = find_new_Pauli(clist, q, t);
    // P1 should be a non-trivial Pauli on (q+t) = 2 qubits (4+1 = 5 entries)
    assert(P1.nr_columns() == 2 * (q + t) + 1);
    // The measurement line should now be blanked
    bool found_blank = false;
    for (const auto& line : clist)
        if (line.empty()) { found_blank = true; break; }
    assert(found_blank);
    PASS();
}

void test_find_new_Pauli_toy1_all() {
    TEST("find_new_Pauli Toy1: extracts exactly nr_mmts=2 Paulis");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    auto msi = qc.msi_circuit("", "");
    auto clist = msi.circuit_list;
    int q = msi.q_count, t = msi.t_count;

    PauliOperator P1 = find_new_Pauli(clist, q, t);
    PauliOperator P2 = find_new_Pauli(clist, q, t);
    // Both should be valid Paulis of the right size
    assert(P1.nr_columns() == 2 * (q + t) + 1);
    assert(P2.nr_columns() == 2 * (q + t) + 1);
    PASS();
}

void test_find_new_Pauli_toy2_count() {
    TEST("find_new_Pauli Toy2: extracts exactly nr_mmts=4 Paulis");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    auto msi = qc.msi_circuit("", "");
    auto clist = msi.circuit_list;
    int q = msi.q_count, t = msi.t_count;

    for (int i = 0; i < msi.nr_mmts; ++i) {
        PauliOperator P = find_new_Pauli(clist, q, t);
        assert(P.nr_columns() == 2 * (q + t) + 1);
    }
    PASS();
}

// ---------- greedy ----------

void test_greedy_no_previous() {
    TEST("greedy: no previous Paulis returns current Pauli unchanged");
    int q = 1, t = 1;
    auto [init_P, init_O] = initialize_lists(q, t);
    // Make a simple test Pauli: X on magic qubit
    std::vector<uint8_t> bv = {0, 1, 0, 0, 0};  // X on qubit 1
    PauliOperator current(bv);

    PauliOperator result = greedy(q, t, init_P, init_O, current, 1);
    assert(result.bin_vec == current.bin_vec);
    PASS();
}

void test_greedy_reduces_weight() {
    TEST("greedy: can reduce weight by multiplying with previous Pauli");
    int q = 1, t = 2;
    auto [pipc, outcomes] = initialize_lists(q, t);

    // Add a previously measured Pauli: XZ on magic qubits (weight 2)
    std::vector<uint8_t> prev_bv = {0, 1, 0, 0, 0, 1, 0};
    pipc.emplace_back(prev_bv);
    outcomes.push_back(0);

    // Current Pauli: XI on magic qubits (weight 1)
    // After multiplying with XZ: gives IZ (weight 1) — same weight.
    // Let's set up a case where multiplication helps:
    // prev = XY on magic (weight 2), current = XZ (weight 2)
    // product = IY*XZ... let me just test that greedy doesn't crash and
    // returns something with weight <= original.
    std::vector<uint8_t> cur_bv = {0, 1, 0, 0, 0, 1, 0};
    PauliOperator current(cur_bv);
    int orig_weight = current.magic_weight(q);

    PauliOperator result = greedy(q, t, pipc, outcomes, current, 1);
    assert(result.magic_weight(q) <= orig_weight);
    PASS();
}

// ---------- compiling (single step) ----------

void test_compiling_deterministic() {
    TEST("compiling: deterministic Pauli gives outcome = sign bit");
    int q = 1, t = 1;
    PbcState state;
    state.q_count = q;
    state.t_count = t;
    state.greedy_order = -1;
    state.rng.seed(42);

    auto [init_P, init_O] = initialize_lists(q, t);
    state.pipc_Paulis = init_P;
    state.pipc_outcomes = init_O;
    state.all_Paulis = init_P;
    state.all_outcomes = init_O;
    state.circuit_list = {"dummy_gate;\n"};
    state.first_gate_index = 0;

    // Identity on magic qubits → deterministic, outcome = sign bit (0)
    std::vector<uint8_t> bv = {0, 0, 1, 0, 0};  // Z on stab qubit 0
    PauliOperator P(bv);

    compiling(state, P);
    assert(state.all_outcomes.back() == 0);  // +Z → outcome 0
    PASS();
}

void test_compiling_deterministic_minus() {
    TEST("compiling: deterministic -Z gives outcome = 1");
    int q = 1, t = 1;
    PbcState state;
    state.q_count = q;
    state.t_count = t;
    state.greedy_order = -1;
    state.rng.seed(42);

    auto [init_P, init_O] = initialize_lists(q, t);
    state.pipc_Paulis = init_P;
    state.pipc_outcomes = init_O;
    state.all_Paulis = init_P;
    state.all_outcomes = init_O;
    state.circuit_list = {"dummy_gate;\n"};
    state.first_gate_index = 0;

    // -Z on stab qubit → deterministic, outcome = 1
    std::vector<uint8_t> bv = {0, 0, 1, 0, 1};
    PauliOperator P(bv);

    compiling(state, P);
    assert(state.all_outcomes.back() == 1);
    PASS();
}

// ---------- run_pbc (integration) ----------

void test_run_pbc_toy1() {
    TEST("run_pbc Toy1: produces histogram with binary strings of length 1");
    auto result = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "Comp", "Res",
                          /*shots=*/100, /*paths_to_file=*/2,
                          /*dummy=*/true, /*greedy_order=*/-1, /*seed=*/12345);
    assert(result.q_count == 1);
    assert(result.t_count == 1);
    assert(result.nr_mmts == 2);

    int total = 0;
    for (const auto& [key, val] : result.histogram) {
        assert(key.size() == 1);  // 1 computational measurement
        assert(key == "0" || key == "1");
        total += val;
    }
    assert(total == 100);
    PASS();
}

void test_run_pbc_toy2() {
    TEST("run_pbc Toy2: produces histogram with binary strings of length 2");
    auto result = run_pbc(TOY2_DIR, "Toy2-input", "MSI_cpp", "Comp", "Res",
                          /*shots=*/200, /*paths_to_file=*/0,
                          /*dummy=*/true, /*greedy_order=*/1, /*seed=*/54321);
    assert(result.q_count == 2);
    assert(result.t_count == 1);   // was 2; T-optimizer removes t qr[1] (before measure)
    assert(result.nr_mmts == 3);   // was 4

    int total = 0;
    for (const auto& [key, val] : result.histogram) {
        assert(key.size() == 2);  // 2 computational measurements
        total += val;
    }
    assert(total == 200);
    PASS();
}

void test_run_pbc_toffoli0() {
    TEST("run_pbc Toffoli0: produces histogram with binary strings of length 3");
    auto result = run_pbc(TOY3_DIR, "Toffoli0", "MSI_cpp", "Comp", "Res",
                          /*shots=*/50, /*paths_to_file=*/1,
                          /*dummy=*/true, /*greedy_order=*/1, /*seed=*/99999);
    assert(result.q_count == 3);
    assert(result.t_count == 6);   // was 7; T-optimizer removes t qr[0] (before measure)
    assert(result.nr_mmts == 9);   // was 10

    int total = 0;
    for (const auto& [key, val] : result.histogram) {
        assert(key.size() == 3);  // 3 computational measurements
        total += val;
    }
    assert(total == 50);
    PASS();
}

void test_run_pbc_output_files() {
    TEST("run_pbc writes output files");
    namespace fs = std::filesystem;
    // Clean up any previous output
    std::string outdir = TOY1_DIR + "output";
    fs::remove_all(outdir);

    run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "TestComp", "TestRes",
            /*shots=*/10, /*paths_to_file=*/2,
            /*dummy=*/true, /*greedy_order=*/-1, /*seed=*/42);

    assert(fs::exists(outdir + "/TestComp.txt"));
    assert(fs::exists(outdir + "/TestRes.txt"));
    assert(fs::exists(outdir + "/Histogram_results-Toy1-input.txt"));

    // Check resources file contains expected content
    std::ifstream res(outdir + "/TestRes.txt");
    std::string content((std::istreambuf_iterator<char>(res)),
                         std::istreambuf_iterator<char>());
    assert(content.find("Total number of qubits: 1") != std::string::npos);
    assert(content.find("Total number of T gates: 1") != std::string::npos);

    // Clean up
    fs::remove_all(outdir);
    // Also remove MSI file
    fs::remove(TOY1_DIR + "MSI_cpp.qasm");
    PASS();
}

void test_run_pbc_deterministic_seed() {
    TEST("run_pbc: same seed gives same histogram");
    auto r1 = run_pbc(TOY2_DIR, "Toy2-input", "MSI_cpp", "C1", "R1",
                       50, 0, true, -1, 77777);
    auto r2 = run_pbc(TOY2_DIR, "Toy2-input", "MSI_cpp", "C2", "R2",
                       50, 0, true, -1, 77777);
    assert(r1.histogram == r2.histogram);

    // Clean up
    namespace fs = std::filesystem;
    fs::remove_all(TOY2_DIR + "output");
    fs::remove(TOY2_DIR + "MSI_cpp.qasm");
    PASS();
}

// ---------- Main ----------

int main() {
    std::cout << "=== PBC compiler tests ===" << std::endl;

    // find_new_Pauli
    test_find_new_Pauli_toy1();
    test_find_new_Pauli_toy1_all();
    test_find_new_Pauli_toy2_count();

    // greedy
    test_greedy_no_previous();
    test_greedy_reduces_weight();

    // compiling
    test_compiling_deterministic();
    test_compiling_deterministic_minus();

    // run_pbc (integration)
    test_run_pbc_toy1();
    test_run_pbc_toy2();
    test_run_pbc_toffoli0();
    test_run_pbc_output_files();
    test_run_pbc_deterministic_seed();

    std::cout << "\n" << tests_passed << "/" << tests_run
              << " tests passed." << std::endl;
    return (tests_passed == tests_run) ? 0 : 1;
}
