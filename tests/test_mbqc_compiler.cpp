// test_mbqc_compiler.cpp — unit tests for compiling_mbqc and run_pbc_mbqc.
//
// Tests:
//   Group 1: Histogram equivalence — run_pbc_mbqc vs run_pbc (dummy, fixed seed)
//   Group 2: Single-shot Pauli sequence equivalence
//   Group 3: Statevector mode equivalence (small shot count)
//   Group 4: Multi-thread determinism
//   Group 5: T† circuit (toffoli0)

#include "../src/clifford_tableau.h"
#include "../src/mbqc_pattern.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST(name)                                      \
    do {                                                \
        ++tests_run;                                    \
        printf("  %-65s ", (name));                     \
    } while (0)

#define PASS()                                          \
    do {                                                \
        ++tests_passed;                                 \
        printf("OK\n");                                 \
    } while (0)

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_mbqc_compiler");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_mbqc_compiler");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_mbqc_compiler");

// ── Helpers ───────────────────────────────────────────────────────────────────

// Run both run_pbc and run_pbc_mbqc with identical parameters and return
// both histograms.
static std::pair<std::map<std::string,int>, std::map<std::string,int>>
run_both(const std::string& dir, const std::string& name,
         int shots, unsigned seed, bool dummy, int greedy_order = -1) {
    auto r1 = run_pbc(dir, name, "", "", "", shots, 0, dummy, greedy_order,
                      seed, 1, false);
    auto r2 = run_pbc_mbqc(dir, name, "", "", "", shots, 0, dummy, greedy_order,
                           seed, 1, false);
    return {r1.histogram, r2.histogram};
}

// ── Group 1: Histogram equivalence (dummy mode) ───────────────────────────────

void test_toy1_dummy_histogram() {
    TEST("toy1 dummy: run_pbc_mbqc histogram == run_pbc");
    auto [h1, h2] = run_both(TOY1_DIR, "Toy1-input", 256, 42, true);
    assert(h1 == h2);
    PASS();
}

void test_toy2_dummy_histogram() {
    TEST("toy2 dummy: run_pbc_mbqc histogram == run_pbc");
    auto [h1, h2] = run_both(TOY2_DIR, "Toy2-input", 256, 42, true);
    assert(h1 == h2);
    PASS();
}

void test_toffoli0_dummy_histogram() {
    TEST("toffoli0 dummy: run_pbc_mbqc histogram == run_pbc");
    auto [h1, h2] = run_both(TOY3_DIR, "Toffoli0", 256, 42, true);
    assert(h1 == h2);
    PASS();
}

void test_toy1_dummy_different_seed() {
    TEST("toy1 dummy: equivalence with seed=99");
    auto [h1, h2] = run_both(TOY1_DIR, "Toy1-input", 128, 99, true);
    assert(h1 == h2);
    PASS();
}

void test_toy2_dummy_greedy1() {
    TEST("toy2 dummy greedy-1: run_pbc_mbqc histogram == run_pbc");
    auto [h1, h2] = run_both(TOY2_DIR, "Toy2-input", 128, 77, true, 1);
    assert(h1 == h2);
    PASS();
}

void test_toffoli0_dummy_greedy2() {
    TEST("toffoli0 dummy greedy-2: run_pbc_mbqc histogram == run_pbc");
    auto [h1, h2] = run_both(TOY3_DIR, "Toffoli0", 64, 55, true, 2);
    assert(h1 == h2);
    PASS();
}

// ── Group 2: Single-shot Pauli sequence equivalence ──────────────────────────
//
// Run a single shot of each mode and compare pipc_Paulis directly.

static std::vector<PauliOperator>
one_shot_pipc_standard(const std::string& dir, const std::string& name,
                       unsigned seed) {
    QuCirc qc(dir, name);
    auto msi = qc.msi_circuit("", "");
    const auto& clifford = msi.circuit_list;
    int q_count = msi.q_count;
    int t_count = msi.t_count;

    // Find first_gate_index
    int first_gate_index = 0;
    for (int i = 0; i < static_cast<int>(clifford.size()); ++i) {
        const auto& l = clifford[i];
        if (l.size() >= 2 && (l[0] == 'h' || l[0] == 's' || l[0] == 'c')) {
            first_gate_index = i;
            break;
        }
    }

    PbcState state;
    state.circuit_list = clifford;
    state.q_count = q_count;
    state.t_count = t_count;
    state.first_gate_index = first_gate_index;
    state.dummy = true;
    state.greedy_order = -1;
    state.tdg_indices = msi.tdg_indices;
    state.rng.seed(seed);

    auto [init_P, init_O] = initialize_lists(q_count, t_count);
    state.pipc_Paulis  = init_P;
    state.pipc_outcomes = init_O;
    state.all_Paulis   = init_P;
    state.all_outcomes = init_O;

    while (has_measure_line(state.circuit_list)) {       // [item 1] as run_one_shot
        MeasureInfo mi;
        PauliOperator cur = find_new_Pauli(state.circuit_list, q_count, t_count, &mi);
        compiling(state, cur, mi);
    }
    return state.pipc_Paulis;
}

static std::vector<PauliOperator>
one_shot_pipc_mbqc(const std::string& dir, const std::string& name,
                   unsigned seed) {
    QuCirc qc(dir, name);
    auto msi = qc.msi_circuit("", "");
    MbqcPattern pattern = MbqcPattern::from_msi(msi);

    int q_count = pattern.q_count;
    int t_count = pattern.t_count;
    int n       = pattern.n();

    PbcStateMbqc state(n);
    state.q_count      = q_count;
    state.t_count      = t_count;
    state.dummy        = true;
    state.greedy_order = -1;
    state.tdg_indices  = pattern.tdg_indices;
    state.rng.seed(seed);

    auto [init_P, init_O] = initialize_lists(q_count, t_count);
    state.pipc_Paulis   = init_P;
    state.pipc_outcomes = init_O;
    state.all_Paulis    = init_P;
    state.all_outcomes  = init_O;

    int meas_k = 0;
    for (const auto& line : pattern.circuit_list) {
        if (line.size() >= 7 && line.compare(0, 7, "measure") == 0) {
            compiling_mbqc(state, pattern.measurements[meas_k++]);
        } else if (line.size() >= 2 && line[0] == 'i') {
            // if-line: skip
        } else if (!line.empty()) {
            state.tab.backward_apply_gate(line, q_count);
        }
    }
    return state.pipc_Paulis;
}

void test_toy1_pipc_sequence() {
    TEST("toy1: pipc_Paulis sequence matches between modes");
    auto p1 = one_shot_pipc_standard(TOY1_DIR, "Toy1-input", 123);
    auto p2 = one_shot_pipc_mbqc(TOY1_DIR, "Toy1-input", 123);
    assert(p1.size() == p2.size());
    for (int i = 0; i < static_cast<int>(p1.size()); ++i)
        assert(p1[i].bin_vec == p2[i].bin_vec);
    PASS();
}

void test_toy2_pipc_sequence() {
    TEST("toy2: pipc_Paulis sequence matches between modes");
    auto p1 = one_shot_pipc_standard(TOY2_DIR, "Toy2-input", 123);
    auto p2 = one_shot_pipc_mbqc(TOY2_DIR, "Toy2-input", 123);
    assert(p1.size() == p2.size());
    for (int i = 0; i < static_cast<int>(p1.size()); ++i)
        assert(p1[i].bin_vec == p2[i].bin_vec);
    PASS();
}

void test_toffoli0_pipc_sequence() {
    TEST("toffoli0: pipc_Paulis sequence matches between modes");
    auto p1 = one_shot_pipc_standard(TOY3_DIR, "Toffoli0", 123);
    auto p2 = one_shot_pipc_mbqc(TOY3_DIR, "Toffoli0", 123);
    assert(p1.size() == p2.size());
    for (int i = 0; i < static_cast<int>(p1.size()); ++i)
        assert(p1[i].bin_vec == p2[i].bin_vec);
    PASS();
}

// ── Group 3: Statevector mode equivalence ────────────────────────────────────

void test_toy1_sv_histogram() {
    TEST("toy1 statevector: run_pbc_mbqc histogram == run_pbc (64 shots)");
    auto [h1, h2] = run_both(TOY1_DIR, "Toy1-input", 64, 42, false);
    assert(h1 == h2);
    PASS();
}

void test_toy2_sv_histogram() {
    TEST("toy2 statevector: run_pbc_mbqc histogram == run_pbc (32 shots)");
    auto [h1, h2] = run_both(TOY2_DIR, "Toy2-input", 32, 42, false);
    assert(h1 == h2);
    PASS();
}

void test_toffoli0_sv_histogram() {
    TEST("toffoli0 statevector: run_pbc_mbqc histogram == run_pbc (16 shots)");
    auto [h1, h2] = run_both(TOY3_DIR, "Toffoli0", 16, 42, false);
    assert(h1 == h2);
    PASS();
}

// ── Group 4: Multi-thread determinism ────────────────────────────────────────

void test_multithread_determinism_toy2() {
    TEST("toy2 dummy: 1-thread == 4-thread (same seed)");
    auto r1 = run_pbc_mbqc(TOY2_DIR, "Toy2-input", "", "", "",
                           128, 0, true, -1, 33, 1, false);
    auto r4 = run_pbc_mbqc(TOY2_DIR, "Toy2-input", "", "", "",
                           128, 0, true, -1, 33, 4, false);
    assert(r1.histogram == r4.histogram);
    PASS();
}

void test_multithread_determinism_toffoli0() {
    TEST("toffoli0 dummy: 1-thread == 4-thread (same seed)");
    auto r1 = run_pbc_mbqc(TOY3_DIR, "Toffoli0", "", "", "",
                           64, 0, true, -1, 77, 1, false);
    auto r4 = run_pbc_mbqc(TOY3_DIR, "Toffoli0", "", "", "",
                           64, 0, true, -1, 77, 4, false);
    assert(r1.histogram == r4.histogram);
    PASS();
}

// ── Group 5: PbcResult metadata consistency ──────────────────────────────────

void test_result_metadata_toy1() {
    TEST("toy1 run_pbc_mbqc: result metadata matches msi counts");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    auto msi = qc.msi_circuit("", "");
    auto r = run_pbc_mbqc(TOY1_DIR, "Toy1-input", "", "", "",
                          32, 0, true, -1, 42, 1, false);
    assert(r.q_count == msi.q_count);
    assert(r.t_count == msi.t_count);
    assert(r.cx_count == msi.cx_count);
    assert(r.hs_count == msi.hs_count);
    assert(r.nr_mmts == msi.nr_mmts);
    PASS();
}

void test_result_metadata_toffoli0() {
    TEST("toffoli0 run_pbc_mbqc: result metadata matches msi counts");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    auto msi = qc.msi_circuit("", "");
    auto r = run_pbc_mbqc(TOY3_DIR, "Toffoli0", "", "", "",
                          16, 0, true, -1, 42, 1, false);
    assert(r.q_count == msi.q_count);
    assert(r.t_count == msi.t_count);
    assert(r.nr_mmts == msi.nr_mmts);
    PASS();
}

void test_histogram_shots_add_up() {
    TEST("toy2: histogram shot counts sum to requested shots");
    int shots = 200;
    auto r = run_pbc_mbqc(TOY2_DIR, "Toy2-input", "", "", "",
                          shots, 0, true, -1, 11, 1, false);
    int total = 0;
    for (const auto& [k, v] : r.histogram) total += v;
    assert(total == shots);
    PASS();
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    printf("=== MBQC compiler tests ===\n");

    printf("\n-- Group 1: Histogram equivalence (dummy) --\n");
    test_toy1_dummy_histogram();
    test_toy2_dummy_histogram();
    test_toffoli0_dummy_histogram();
    test_toy1_dummy_different_seed();
    test_toy2_dummy_greedy1();
    test_toffoli0_dummy_greedy2();

    printf("\n-- Group 2: Single-shot Pauli sequence --\n");
    test_toy1_pipc_sequence();
    test_toy2_pipc_sequence();
    test_toffoli0_pipc_sequence();

    printf("\n-- Group 3: Statevector mode --\n");
    test_toy1_sv_histogram();
    test_toy2_sv_histogram();
    test_toffoli0_sv_histogram();

    printf("\n-- Group 4: Multi-thread determinism --\n");
    test_multithread_determinism_toy2();
    test_multithread_determinism_toffoli0();

    printf("\n-- Group 5: Result metadata --\n");
    test_result_metadata_toy1();
    test_result_metadata_toffoli0();
    test_histogram_shots_add_up();

    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
