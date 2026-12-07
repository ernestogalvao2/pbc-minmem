// test_mbqc_pattern.cpp — unit tests for MbqcPattern and from_msi.
// Tests structural conversion, measurement metadata parsing, and
// equivalence between incremental tableau and find_new_Pauli.

#include "../src/mbqc_pattern.h"
#include "../src/clifford_tableau.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST(name)                                        \
    do {                                                  \
        ++tests_run;                                      \
        printf("  %-60s ", (name));                       \
    } while (0)

#define PASS()                                            \
    do {                                                  \
        ++tests_passed;                                   \
        printf("OK\n");                                   \
    } while (0)

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_mbqc_pattern");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_mbqc_pattern");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_mbqc_pattern");

static bool starts_with_str(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

// ── Helpers ───────────────────────────────────────────────────────────────────

static int parse_meas_qubit(const std::string& line, int q_count) {
    auto lb  = line.find('[');
    auto rb  = line.find(']', lb);
    int  idx = std::stoi(line.substr(lb + 1, rb - lb - 1));
    auto sp  = line.find(' ');
    std::string reg = line.substr(sp + 1, lb - sp - 1);
    return (reg == "q_magic") ? q_count + idx : idx;
}

// ── Group 1: Basic counts ─────────────────────────────────────────────────────

void test_toy1_counts() {
    TEST("toy1 from_msi: q_count t_count n nr_mmts");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    assert(pat.q_count == msi.q_count);
    assert(pat.t_count == msi.t_count);
    assert(pat.n()     == msi.q_count + msi.t_count);
    assert(pat.nr_mmts == msi.nr_mmts);
    assert(static_cast<int>(pat.measurements.size()) == msi.nr_mmts);
    PASS();
}

void test_toy2_counts() {
    TEST("toy2 from_msi: q_count t_count n nr_mmts");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    assert(pat.q_count == msi.q_count);
    assert(pat.t_count == msi.t_count);
    assert(pat.nr_mmts == msi.nr_mmts);
    assert(static_cast<int>(pat.measurements.size()) == msi.nr_mmts);
    PASS();
}

void test_toffoli0_counts() {
    TEST("toffoli0 from_msi: q_count t_count n nr_mmts");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    assert(pat.q_count == msi.q_count);
    assert(pat.t_count == msi.t_count);
    assert(pat.nr_mmts == msi.nr_mmts);
    assert(static_cast<int>(pat.measurements.size()) == msi.nr_mmts);
    PASS();
}

// ── Group 2: circuit_list and metadata preservation ───────────────────────────

void test_circuit_list_preserved() {
    TEST("from_msi: circuit_list identical to msi.circuit_list");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    assert(pat.circuit_list == msi.circuit_list);
    PASS();
}

void test_tdg_indices_preserved() {
    TEST("from_msi: tdg_indices identical to msi.tdg_indices");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    assert(pat.tdg_indices == msi.tdg_indices);
    PASS();
}

void test_cx_hs_counts_preserved() {
    TEST("from_msi: cx_count and hs_count preserved");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    assert(pat.cx_count == msi.cx_count);
    assert(pat.hs_count == msi.hs_count);
    PASS();
}

// ── Group 3: Measurement metadata ────────────────────────────────────────────

// Toy1: 1 T-gadget measurement + 1 plain output measurement.
//   Circuit: h;  cx q_stab[0],q_magic[0];  measure q_magic[0]; if s q_stab[0];
//            h;  measure q_stab[0];
void test_toy1_measurement_qubit_indices() {
    TEST("toy1 measurements: correct qubit_idx sequence");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    // Verify qubit_idx matches direct parsing of circuit_list measure lines.
    int meas_idx = 0;
    for (const auto& line : msi.circuit_list) {
        if (starts_with_str(line, "measure ")) {
            int expected = parse_meas_qubit(line, msi.q_count);
            assert(pat.measurements[meas_idx].qubit_idx == expected);
            ++meas_idx;
        }
    }
    assert(meas_idx == msi.nr_mmts);
    PASS();
}

void test_toy1_gadget_measurement_has_if() {
    TEST("toy1 first measurement (T-gadget): num_if_lines=1");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    // First measurement is the T-gadget (q_magic[0])
    assert(pat.measurements[0].num_if_lines == 1);
    assert(pat.measurements[0].if_qubit_idx >= 0);
    PASS();
}

void test_toy1_output_measurement_no_if() {
    TEST("toy1 last measurement (output): num_if_lines=0, if_qubit_idx=-1");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    // Last measurement is the plain output measurement (q_stab[0])
    const auto& last = pat.measurements.back();
    assert(last.num_if_lines == 0);
    assert(last.if_qubit_idx == -1);
    PASS();
}

void test_toy2_gadget_vs_output_counts() {
    TEST("toy2: correct number of gadget vs output measurements");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    // t_count gadget measurements + mmt_count output measurements
    int gadget_count  = 0;
    int output_count  = 0;
    for (const auto& m : pat.measurements) {
        if (m.num_if_lines > 0) ++gadget_count;
        else ++output_count;
    }
    assert(gadget_count == msi.t_count);
    // output_count = nr_mmts - t_count = original measurements in input circuit
    assert(output_count == msi.nr_mmts - msi.t_count);
    PASS();
}

void test_toffoli0_gadget_vs_output_counts() {
    TEST("toffoli0: correct number of gadget vs output measurements");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    int gadget_count = 0;
    int output_count = 0;
    for (const auto& m : pat.measurements) {
        if (m.num_if_lines > 0) ++gadget_count;
        else ++output_count;
    }
    assert(gadget_count == msi.t_count);
    assert(output_count == msi.nr_mmts - msi.t_count);
    PASS();
}

void test_circuit_positions_valid() {
    TEST("from_msi: circuit_pos indices point to measure lines");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);

    for (const auto& m : pat.measurements) {
        assert(m.circuit_pos >= 0 &&
               m.circuit_pos < static_cast<int>(pat.circuit_list.size()));
        assert(starts_with_str(pat.circuit_list[m.circuit_pos], "measure "));
    }
    PASS();
}

// ── Group 4: Synthetic T† test ────────────────────────────────────────────────
//
// Build a minimal MsiResult by hand with one T† gadget (3 if-lines) and
// verify that from_msi records num_if_lines=3 and if_qubit_idx correctly.

void test_tdg_gadget_has_three_if_lines() {
    TEST("synthetic T† gadget: num_if_lines=3");
    // Minimal circuit: 1 stab qubit, 1 magic qubit, T† gadget
    MsiResult msi;
    msi.q_count = 1;
    msi.t_count = 1;
    msi.cx_count = 1;
    msi.hs_count = 0;
    msi.nr_mmts  = 1;
    msi.tdg_indices = {0};  // magic[0] is T†
    msi.circuit_list = {
        "cx q_stab[0],q_magic[0];\n",
        "measure q_magic[0] -> c_magic[0];\n",
        "if(c_magic[0]==1) s q_stab[0];\n",
        "if(c_magic[0]==1) s q_stab[0];\n",
        "if(c_magic[0]==1) s q_stab[0];\n",
    };

    MbqcPattern pat = MbqcPattern::from_msi(msi);
    assert(pat.measurements.size() == 1);
    assert(pat.measurements[0].num_if_lines == 3);
    assert(pat.measurements[0].if_qubit_idx == 0);  // q_stab[0]
    assert(pat.measurements[0].qubit_idx     == 1);  // q_magic[0] → q_count+0=1
    assert(pat.tdg_indices == std::vector<int>{0});
    PASS();
}

// ── Group 5: Equivalence with find_new_Pauli ─────────────────────────────────
//
// Walk pattern.circuit_list with an incremental CliffordTableau.
// At each measurement: compare extract_z_pauli with find_new_Pauli.
// Also verify that pat.measurements[k].qubit_idx agrees with the line's qubit.

static void run_equiv_test(const std::string& dir,
                           const std::string& name,
                           const char* label) {
    ++tests_run;
    printf("  %-60s ", label);

    QuCirc qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    int q = pat.q_count, t = pat.t_count, n = pat.n();

    CliffordTableau tab(n);
    auto clist = pat.circuit_list;  // copy for find_new_Pauli
    int  meas_k = 0;

    for (const auto& line : pat.circuit_list) {
        if (starts_with_str(line, "measure ")) {
            // Pattern-recorded qubit index
            int qubit_idx = pat.measurements[meas_k].qubit_idx;

            // Tableau extraction
            PauliOperator from_tab = tab.extract_z_pauli(qubit_idx);

            // Reference: find_new_Pauli on the copy
            PauliOperator from_fnp = find_new_Pauli(clist, q, t);

            assert(from_tab.bin_vec == from_fnp.bin_vec);
            ++meas_k;
        } else {
            tab.backward_apply_gate(line, q);
        }
    }
    assert(meas_k == pat.nr_mmts);

    ++tests_passed;
    printf("OK\n");
}

void test_equiv_toy1() {
    run_equiv_test(TOY1_DIR, "Toy1-input",
                   "equiv_toy1: incremental tableau matches find_new_Pauli");
}

void test_equiv_toy2() {
    run_equiv_test(TOY2_DIR, "Toy2-input",
                   "equiv_toy2: incremental tableau matches find_new_Pauli");
}

void test_equiv_toffoli0() {
    run_equiv_test(TOY3_DIR, "Toffoli0",
                   "equiv_toffoli0: incremental tableau matches find_new_Pauli");
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    printf("=== MbqcPattern tests ===\n");

    // Group 1: basic counts
    test_toy1_counts();
    test_toy2_counts();
    test_toffoli0_counts();

    // Group 2: circuit_list / metadata preservation
    test_circuit_list_preserved();
    test_tdg_indices_preserved();
    test_cx_hs_counts_preserved();

    // Group 3: measurement metadata
    test_toy1_measurement_qubit_indices();
    test_toy1_gadget_measurement_has_if();
    test_toy1_output_measurement_no_if();
    test_toy2_gadget_vs_output_counts();
    test_toffoli0_gadget_vs_output_counts();
    test_circuit_positions_valid();

    // Group 4: synthetic T†
    test_tdg_gadget_has_three_if_lines();

    // Group 5: equivalence with find_new_Pauli
    test_equiv_toy1();
    test_equiv_toy2();
    test_equiv_toffoli0();

    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
