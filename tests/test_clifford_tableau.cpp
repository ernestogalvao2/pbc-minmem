// test_clifford_tableau.cpp — unit tests for the CliffordTableau class.
// Tests identity extraction, single-gate updates, compositions, backward_v,
// backward_apply_gate dispatch, and equivalence with find_new_Pauli.

#include "../src/clifford_tableau.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cstdio>
#include <string>
#include <random>
#include <vector>

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST(name)                                        \
    do {                                                  \
        ++tests_run;                                      \
        printf("  %-55s ", #name);                        \
    } while (0)

#define PASS()                                            \
    do {                                                  \
        ++tests_passed;                                   \
        printf("OK\n");                                   \
    } while (0)

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_clifford_tableau");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_clifford_tableau");

// ── Helpers ──────────────────────────────────────────────────────────────────

// Parse "measure q_stab[i]" or "measure q_magic[j]" → qubit index in total system.
static int parse_meas_qubit(const std::string& line, int q_count) {
    auto lb  = line.find('[');
    auto rb  = line.find(']', lb);
    int  idx = std::stoi(line.substr(lb + 1, rb - lb - 1));
    auto sp  = line.find(' ');
    std::string reg = line.substr(sp + 1, lb - sp - 1);
    return (reg == "q_magic") ? q_count + idx : idx;
}

static bool starts_with_str(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

// ── Group 1: Identity tableau ─────────────────────────────────────────────────

void test_identity_1qubit() {
    TEST(identity_1qubit_extract_x_and_z);
    CliffordTableau tab(1);
    // rows[0] = [1,0,0] = +X_0,  rows[1] = [0,1,0] = +Z_0
    PauliOperator Xp = tab.extract_x_pauli(0);
    PauliOperator Zp = tab.extract_z_pauli(0);
    assert(Xp.to_string() == "+X");
    assert(Zp.to_string() == "+Z");
    PASS();
}

void test_identity_2qubit() {
    TEST(identity_2qubit_all_four_rows);
    CliffordTableau tab(2);
    assert(tab.extract_x_pauli(0).to_string() == "+XI");
    assert(tab.extract_x_pauli(1).to_string() == "+IX");
    assert(tab.extract_z_pauli(0).to_string() == "+ZI");
    assert(tab.extract_z_pauli(1).to_string() == "+IZ");
    PASS();
}

void test_identity_3qubit() {
    TEST(identity_3qubit_all_six_rows);
    CliffordTableau tab(3);
    assert(tab.extract_x_pauli(0).to_string() == "+XII");
    assert(tab.extract_x_pauli(1).to_string() == "+IXI");
    assert(tab.extract_x_pauli(2).to_string() == "+IIX");
    assert(tab.extract_z_pauli(0).to_string() == "+ZII");
    assert(tab.extract_z_pauli(1).to_string() == "+IZI");
    assert(tab.extract_z_pauli(2).to_string() == "+IIZ");
    PASS();
}

// ── Group 2: backward_h ───────────────────────────────────────────────────────

void test_h_z_to_x() {
    TEST(backward_h_z0_becomes_x0);
    // After H(0): U=H, U†Z_0U = H†Z_0H = X_0
    CliffordTableau tab(2);
    tab.backward_h(0);
    assert(tab.extract_z_pauli(0).to_string() == "+XI");
    PASS();
}

void test_h_x_to_z() {
    TEST(backward_h_x0_becomes_z0);
    // After H(0): U†X_0U = H†X_0H = Z_0
    CliffordTableau tab(2);
    tab.backward_h(0);
    assert(tab.extract_x_pauli(0).to_string() == "+ZI");
    PASS();
}

void test_h_other_qubit_unchanged() {
    TEST(backward_h_qubit1_unaffected);
    // H on qubit 0 must not change qubit 1's rows
    CliffordTableau tab(2);
    tab.backward_h(0);
    assert(tab.extract_z_pauli(1).to_string() == "+IZ");
    assert(tab.extract_x_pauli(1).to_string() == "+IX");
    PASS();
}

void test_h_involution() {
    TEST(backward_h_twice_is_identity);
    CliffordTableau tab(2);
    tab.backward_h(0);
    tab.backward_h(0);
    assert(tab.extract_z_pauli(0).to_string() == "+ZI");
    assert(tab.extract_x_pauli(0).to_string() == "+XI");
    PASS();
}

// ── Group 3: backward_s ───────────────────────────────────────────────────────

void test_s_z_unchanged() {
    TEST(backward_s_z0_unchanged);
    // S: U†Z_0U = S†Z_0S = Z_0
    CliffordTableau tab(2);
    tab.backward_s(0);
    assert(tab.extract_z_pauli(0).to_string() == "+ZI");
    PASS();
}

void test_s_x_to_neg_y() {
    TEST(backward_s_x0_to_minus_y0);
    // S: U†X_0U = S†X_0S = -Y_0
    CliffordTableau tab(2);
    tab.backward_s(0);
    assert(tab.extract_x_pauli(0).to_string() == "-YI");
    PASS();
}

void test_s_four_times_identity() {
    TEST(backward_s_four_times_is_identity);
    CliffordTableau tab(1);
    for (int i = 0; i < 4; ++i) tab.backward_s(0);
    assert(tab.extract_x_pauli(0).to_string() == "+X");
    assert(tab.extract_z_pauli(0).to_string() == "+Z");
    PASS();
}

// ── Group 4: backward_sdg ─────────────────────────────────────────────────────

void test_sdg_z_unchanged() {
    TEST(backward_sdg_z0_unchanged);
    // S†: U†Z_0U = S Z_0 S† = Z_0
    CliffordTableau tab(2);
    tab.backward_sdg(0);
    assert(tab.extract_z_pauli(0).to_string() == "+ZI");
    PASS();
}

void test_sdg_x_to_plus_y() {
    TEST(backward_sdg_x0_to_plus_y0);
    // S†: U†X_0U = S X_0 S† = +Y_0
    CliffordTableau tab(2);
    tab.backward_sdg(0);
    assert(tab.extract_x_pauli(0).to_string() == "+YI");
    PASS();
}

void test_s_sdg_cancel() {
    TEST(backward_s_then_sdg_cancel);
    CliffordTableau tab(1);
    tab.backward_s(0);
    tab.backward_sdg(0);
    assert(tab.extract_x_pauli(0).to_string() == "+X");
    assert(tab.extract_z_pauli(0).to_string() == "+Z");
    PASS();
}

// ── Group 5: backward_cx ─────────────────────────────────────────────────────

void test_cx_x0_spreads_to_x0x1() {
    TEST(backward_cx_x0_spreads_to_x0x1);
    // CX(0,1): U†X_0U = CX†X_0CX = X_0X_1
    CliffordTableau tab(2);
    tab.backward_cx(0, 1);
    assert(tab.extract_x_pauli(0).to_string() == "+XX");
    PASS();
}

void test_cx_z1_propagates_to_z0z1() {
    TEST(backward_cx_z1_propagates_to_z0z1);
    // CX(0,1): U†Z_1U = CX†Z_1CX = Z_0Z_1
    CliffordTableau tab(2);
    tab.backward_cx(0, 1);
    assert(tab.extract_z_pauli(1).to_string() == "+ZZ");
    PASS();
}

void test_cx_x1_unchanged() {
    TEST(backward_cx_x1_unchanged);
    // CX(0,1): U†X_1U = X_1 (target X unchanged)
    CliffordTableau tab(2);
    tab.backward_cx(0, 1);
    assert(tab.extract_x_pauli(1).to_string() == "+IX");
    PASS();
}

void test_cx_z0_unchanged() {
    TEST(backward_cx_z0_unchanged);
    // CX(0,1): U†Z_0U = Z_0 (control Z unchanged)
    CliffordTableau tab(2);
    tab.backward_cx(0, 1);
    assert(tab.extract_z_pauli(0).to_string() == "+ZI");
    PASS();
}

// ── Group 6: compositions ────────────────────────────────────────────────────

void test_hs_z_pauli() {
    TEST(composition_H_then_S_z_pauli);
    // Circuit H(0), S(0): U = S·H
    // U†Z_0U = H†S†Z_0SH = H†Z_0H = X_0
    CliffordTableau tab(1);
    tab.backward_h(0);
    tab.backward_s(0);
    assert(tab.extract_z_pauli(0).to_string() == "+X");
    PASS();
}

void test_hs_x_pauli() {
    TEST(composition_H_then_S_x_pauli);
    // U = S·H.  U†X_0U = H†(S†X_0S)H = H†(-Y_0)H = +Y_0.
    // (H†Y_0H = -Y_0, so H†(-Y_0)H = +Y_0)
    CliffordTableau tab(1);
    tab.backward_h(0);
    tab.backward_s(0);
    assert(tab.extract_x_pauli(0).to_string() == "+Y");
    PASS();
}

void test_hsh_z_pauli() {
    TEST(composition_HSH_z_pauli_equals_plus_Y);
    // U = H·S·H.  U†Z_0U = H†(S†(H†Z_0H))H = H†(S†X_0)H = H†(-Y_0)H = +Y_0.
    // (H swaps X↔Z; S†X = -Y; H†(-Y)H = +Y since H†YH = -Y)
    CliffordTableau tab(1);
    tab.backward_h(0);
    tab.backward_s(0);
    tab.backward_h(0);
    assert(tab.extract_z_pauli(0).to_string() == "+Y");
    PASS();
}

void test_cx_cx_identity() {
    TEST(composition_CX_twice_is_identity);
    CliffordTableau tab(2);
    tab.backward_cx(0, 1);
    tab.backward_cx(0, 1);
    assert(tab.extract_x_pauli(0).to_string() == "+XI");
    assert(tab.extract_x_pauli(1).to_string() == "+IX");
    assert(tab.extract_z_pauli(0).to_string() == "+ZI");
    assert(tab.extract_z_pauli(1).to_string() == "+IZ");
    PASS();
}

// ── Group 7: backward_v ───────────────────────────────────────────────────────

void test_v_matches_per_row_v_call() {
    TEST(backward_v_matches_per_row_PauliOperator_v);
    // Build a 2-qubit tableau with some gates applied.
    CliffordTableau tab(2);
    tab.backward_h(0);
    tab.backward_s(1);

    // Choose P = +XI, Q = +IX  (they anti-commute on qubit 0⊗1... actually let's use
    // P = +ZI, Q = +XI  (anti-commute: symp = z(P)*x(Q) + x(P)*z(Q) = 1*1 + 0*0 = 1))
    PauliOperator P({0, 0, 1, 0, 0});  // +ZI
    PauliOperator Q({1, 0, 0, 0, 0});  // +XI

    // Snapshot rows before backward_v
    std::vector<std::vector<uint8_t>> snap(4);
    for (int r = 0; r < 4; ++r) snap[r] = tab.row(r);

    tab.backward_v(P, Q, 0, 1);

    // Check each row matches manual per-row v() call
    for (int r = 0; r < 4; ++r) {
        PauliOperator row_op(snap[r]);
        row_op.v(P, Q, 0, 1);
        assert(tab.row(r) == row_op.bin_vec);
    }
    PASS();
}

// [2b, 2026-12-03] Reference: the byte-vector tableau the bit-packed one replaced
// (verbatim update rules of the pre-2b clifford_tableau.cpp).
struct RefTableau {
    int n;
    std::vector<std::vector<uint8_t>> rows;
    explicit RefTableau(int n_) : n(n_) {
        rows.assign(2 * n, std::vector<uint8_t>(2 * n + 1, 0));
        for (int i = 0; i < n; ++i) { rows[i][i] = 1; rows[n + i][n + i] = 1; }
    }
    void h(int q) { std::swap(rows[q], rows[n + q]); }
    void s_like(int q, int add) {
        int nc = 2 * n + 1;
        std::vector<uint8_t> tmp(nc);
        for (int j = 0; j < nc - 1; ++j) tmp[j] = (rows[q][j] + rows[n + q][j]) & 1;
        int gsum = 0;
        for (int j = 0; j < n; ++j) {
            int x1 = rows[q][j], z1 = rows[q][j + n], x2 = rows[n + q][j], z2 = rows[n + q][j + n];
            if (x1 == 1 && z1 == 1) gsum += z2 - x2;
            else if (x1 == 1 && z1 == 0) gsum += z2 * (2 * x2 - 1);
            else if (x1 == 0 && z1 == 1) gsum += x2 * (1 - 2 * z2);
        }
        gsum = ((gsum + 2 * rows[q][nc - 1] + 2 * rows[n + q][nc - 1]) % 4 + 4) % 4;
        gsum = (gsum + add) % 4;
        tmp[nc - 1] = (gsum == 2) ? 1 : 0;
        rows[q] = tmp;
    }
    void cx(int c, int t) {
        int nc = 2 * n + 1;
        std::vector<uint8_t> tmp(nc);
        pauli_mult_into(0, rows[c].data(), rows[t].data(), tmp.data(), nc);
        rows[c] = tmp;
        pauli_mult_into(0, rows[n + c].data(), rows[n + t].data(), tmp.data(), nc);
        rows[n + t] = tmp;
    }
    void v(const PauliOperator& P, const PauliOperator& Q, int sP, int sQ) {
        for (int r = 0; r < 2 * n; ++r) {
            PauliOperator row(rows[r]);
            row.v(P, Q, sP, sQ);
            rows[r] = row.bin_vec;
        }
    }
};

void test_packed_matches_reference() {
    TEST(packed_tableau_matches_byte_reference_random);
    std::mt19937 rng(20261203);
    long n_ops = 0, n_v = 0;
    for (int n : {1, 2, 3, 5, 31, 63, 64, 65, 100, 127, 128, 129, 200}) {
        for (int trial = 0; trial < (n <= 5 ? 40 : 6); ++trial) {
            CliffordTableau tab(n);
            RefTableau ref(n);
            std::uniform_int_distribution<int> qd(0, n - 1), op(0, 9), bit(0, 1);
            const int steps = 6 * n + 40;
            for (int k = 0; k < steps; ++k) {
                int o = op(rng), a = qd(rng);
                if (o <= 1) { tab.backward_h(a); ref.h(a); }
                else if (o == 2) { tab.backward_s(a); ref.s_like(a, 3); }
                else if (o == 3) { tab.backward_sdg(a); ref.s_like(a, 1); }
                else if (o <= 7) {
                    if (n < 2) continue;
                    int b = qd(rng);
                    if (b == a) b = (a + 1) % n;
                    tab.backward_cx(a, b); ref.cx(a, b);
                } else {
                    // V with random anti-commuting P, Q: sometimes rows of the tableau
                    // itself (as in the pipeline), sometimes random Paulis with random signs.
                    std::vector<uint8_t> pb, qb;
                    for (int tries = 0; tries < 100; ++tries) {
                        if (bit(rng)) {
                            pb = ref.rows[qd(rng) + (bit(rng) ? n : 0)];
                            qb = ref.rows[qd(rng) + (bit(rng) ? n : 0)];
                        } else {
                            pb.assign(2 * n + 1, 0); qb.assign(2 * n + 1, 0);
                            for (int j = 0; j <= 2 * n; ++j) { pb[j] = bit(rng); qb[j] = bit(rng); }
                        }
                        if (PauliOperator(pb).symplectic_inner_product(PauliOperator(qb)) == 1) break;
                        pb.clear();
                    }
                    if (pb.empty()) continue;
                    int sP = bit(rng), sQ = bit(rng);
                    tab.backward_v(PauliOperator(pb), PauliOperator(qb), sP, sQ);
                    ref.v(PauliOperator(pb), PauliOperator(qb), sP, sQ);
                    ++n_v;
                }
                ++n_ops;
                if (k % 7 == 0 || k == steps - 1)
                    for (int r = 0; r < 2 * n; ++r) assert(tab.row(r) == ref.rows[r]);
            }
            for (int q = 0; q < n; ++q) {
                assert(tab.extract_z_pauli(q).bin_vec == ref.rows[n + q]);
                assert(tab.extract_x_pauli(q).bin_vec == ref.rows[q]);
            }
        }
    }
    printf("(%ld ops, %ld V) ", n_ops, n_v);
    PASS();
}

// ── Group 8: backward_apply_gate dispatch ────────────────────────────────────

void test_dispatch_h() {
    TEST(backward_apply_gate_h_dispatch);
    CliffordTableau tab(2);
    tab.backward_apply_gate("h q_stab[0];", 0);
    assert(tab.extract_z_pauli(0).to_string() == "+XI");
    PASS();
}

void test_dispatch_s() {
    TEST(backward_apply_gate_s_dispatch);
    CliffordTableau tab(2);
    tab.backward_apply_gate("s q_stab[0];", 0);
    assert(tab.extract_x_pauli(0).to_string() == "-YI");
    PASS();
}

void test_dispatch_sdg() {
    TEST(backward_apply_gate_sdg_dispatch);
    CliffordTableau tab(2);
    tab.backward_apply_gate("sdg q_stab[0];", 0);
    assert(tab.extract_x_pauli(0).to_string() == "+YI");
    PASS();
}

void test_dispatch_cx() {
    TEST(backward_apply_gate_cx_dispatch);
    CliffordTableau tab(2);
    tab.backward_apply_gate("cx q_stab[0],q_stab[1];", 0);
    assert(tab.extract_x_pauli(0).to_string() == "+XX");
    assert(tab.extract_z_pauli(1).to_string() == "+ZZ");
    PASS();
}

void test_dispatch_cx_magic() {
    TEST(backward_apply_gate_cx_magic_qubit);
    // n=2 total: qubit 0 = q_stab[0], qubit 1 = q_magic[0] (q_count=1)
    CliffordTableau tab(2);
    tab.backward_apply_gate("cx q_stab[0],q_magic[0];", 1);
    // Same as CX(0,1): X_0→X_0X_1
    assert(tab.extract_x_pauli(0).to_string() == "+XX");
    PASS();
}

void test_dispatch_ignores_measure() {
    TEST(backward_apply_gate_ignores_measure_line);
    CliffordTableau tab(2);
    tab.backward_apply_gate("measure q_stab[0] -> c_stab[0];", 0);
    // Should be no-op: identity unchanged
    assert(tab.extract_z_pauli(0).to_string() == "+ZI");
    PASS();
}

// ── Group 9: equivalence with find_new_Pauli ─────────────────────────────────
//
// Walk MSI circuit in forward order:
//   - for each gate line: apply backward_apply_gate to the tableau
//   - for each measure line: compare extract_z_pauli(q) with find_new_Pauli()
//
// The two should agree because both compute U†Z_qU where U is the subcircuit
// of unconditional gates that precede the measurement.

static void run_equivalence_test(const std::string& dir,
                                 const std::string& name,
                                 const std::string& label) {
    ++tests_run;
    printf("  %-55s ", label.c_str());

    QuCirc qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");
    int q = msi.q_count, t = msi.t_count;
    int n = q + t;

    CliffordTableau tab(n);

    // Separate copy of circuit_list for find_new_Pauli (which blanks lines)
    auto clist = msi.circuit_list;

    for (const auto& line : msi.circuit_list) {
        if (starts_with_str(line, "measure ")) {
            // Tableau: extract the back-propagated Z Pauli
            int qubit_idx = parse_meas_qubit(line, q);
            PauliOperator from_tab = tab.extract_z_pauli(qubit_idx);

            // find_new_Pauli: consume next measurement from clist
            PauliOperator from_fnp = find_new_Pauli(clist, q, t);

            assert(from_tab.bin_vec == from_fnp.bin_vec);

        } else {
            // Non-measurement line: update tableau (if-lines are ignored by dispatch)
            tab.backward_apply_gate(line, q);
        }
    }
    ++tests_passed;
    printf("OK\n");
}

void test_equivalence_toy1() {
    run_equivalence_test(TOY1_DIR, "Toy1-input", "equiv_toy1_extract_z_matches_find_new_Pauli");
}

void test_equivalence_toy2() {
    run_equivalence_test(TOY2_DIR, "Toy2-input", "equiv_toy2_extract_z_matches_find_new_Pauli");
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    printf("=== CliffordTableau tests ===\n");

    // Group 1: identity
    test_identity_1qubit();
    test_identity_2qubit();
    test_identity_3qubit();

    // Group 2: backward_h
    test_h_z_to_x();
    test_h_x_to_z();
    test_h_other_qubit_unchanged();
    test_h_involution();

    // Group 3: backward_s
    test_s_z_unchanged();
    test_s_x_to_neg_y();
    test_s_four_times_identity();

    // Group 4: backward_sdg
    test_sdg_z_unchanged();
    test_sdg_x_to_plus_y();
    test_s_sdg_cancel();

    // Group 5: backward_cx
    test_cx_x0_spreads_to_x0x1();
    test_cx_z1_propagates_to_z0z1();
    test_cx_x1_unchanged();
    test_cx_z0_unchanged();

    // Group 6: compositions
    test_hs_z_pauli();
    test_hs_x_pauli();
    test_hsh_z_pauli();
    test_cx_cx_identity();

    // Group 7: backward_v
    test_v_matches_per_row_v_call();
    test_packed_matches_reference();   // [2b]

    // Group 8: dispatch
    test_dispatch_h();
    test_dispatch_s();
    test_dispatch_sdg();
    test_dispatch_cx();
    test_dispatch_cx_magic();
    test_dispatch_ignores_measure();

    // Group 9: equivalence with find_new_Pauli
    test_equivalence_toy1();
    test_equivalence_toy2();

    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
