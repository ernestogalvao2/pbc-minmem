// test_pauli.cpp — unit tests for the Pauli operator engine.
// Uses plain asserts; no external test framework required.

#include "../src/pauli_operator.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name)                                          \
    do {                                                    \
        ++tests_run;                                        \
        printf("  %-50s ", #name);                          \
    } while (0)

#define PASS()                                              \
    do {                                                    \
        ++tests_passed;                                     \
        printf("OK\n");                                     \
    } while (0)

// ---------- to_string ----------

void test_to_string_identity() {
    TEST(to_string_identity);
    // 1 qubit: +I = [0, 0, 0]
    PauliOperator p({0, 0, 0});
    assert(p.to_string() == "+I");
    PASS();
}

void test_to_string_paulis() {
    TEST(to_string_paulis);
    // 2-qubit operators
    assert(PauliOperator({1, 0, 0, 0, 0}).to_string() == "+XI");
    assert(PauliOperator({0, 0, 1, 0, 0}).to_string() == "+ZI");
    assert(PauliOperator({1, 0, 1, 0, 0}).to_string() == "+YI");
    assert(PauliOperator({1, 0, 0, 1, 0}).to_string() == "+XZ");
    assert(PauliOperator({1, 1, 1, 1, 1}).to_string() == "-YY");
    PASS();
}

// ---------- Hadamard ----------

void test_h_X_to_Z() {
    TEST(h_X_to_Z);
    // +XI on 2 qubits, H on qubit 0 → +ZI
    PauliOperator p({1, 0, 0, 0, 0});
    p.h(0);
    assert(p.to_string() == "+ZI");
    PASS();
}

void test_h_Z_to_X() {
    TEST(h_Z_to_X);
    PauliOperator p({0, 0, 1, 0, 0});
    p.h(0);
    assert(p.to_string() == "+XI");
    PASS();
}

void test_h_Y_to_minus_Y() {
    TEST(h_Y_to_minus_Y);
    PauliOperator p({1, 0, 1, 0, 0});
    p.h(0);
    assert(p.to_string() == "-YI");
    PASS();
}

void test_h_identity_unchanged() {
    TEST(h_identity_unchanged);
    PauliOperator p({0, 0, 0, 0, 0});
    p.h(0);
    assert(p.to_string() == "+II");
    PASS();
}

void test_h_second_qubit() {
    TEST(h_second_qubit);
    PauliOperator p({0, 1, 0, 0, 0});  // +IX
    p.h(1);
    assert(p.to_string() == "+IZ");
    PASS();
}

// ---------- S gate ----------

void test_s_X_to_Y() {
    TEST(s_X_to_Y);
    PauliOperator p({1, 0, 0, 0, 0});  // +XI
    p.s(0);
    assert(p.to_string() == "+YI");
    PASS();
}

void test_s_Y_to_minus_X() {
    TEST(s_Y_to_minus_X);
    PauliOperator p({1, 0, 1, 0, 0});  // +YI
    p.s(0);
    assert(p.to_string() == "-XI");
    PASS();
}

void test_s_Z_unchanged() {
    TEST(s_Z_unchanged);
    PauliOperator p({0, 0, 1, 0, 0});  // +ZI
    p.s(0);
    assert(p.to_string() == "+ZI");
    PASS();
}

// ---------- S-dagger ----------

void test_sdg_X_to_minus_Y() {
    TEST(sdg_X_to_minus_Y);
    PauliOperator p({1, 0, 0, 0, 0});  // +XI
    p.sdg(0);
    assert(p.to_string() == "-YI");
    PASS();
}

void test_sdg_Y_to_X() {
    TEST(sdg_Y_to_X);
    PauliOperator p({1, 0, 1, 0, 0});  // +YI
    p.sdg(0);
    assert(p.to_string() == "+XI");
    PASS();
}

void test_sdg_Z_unchanged() {
    TEST(sdg_Z_unchanged);
    PauliOperator p({0, 0, 1, 0, 0});  // +ZI
    p.sdg(0);
    assert(p.to_string() == "+ZI");
    PASS();
}

// ---------- CNOT ----------

void test_cx_XI_to_XX() {
    TEST(cx_XI_to_XX);
    PauliOperator p({1, 0, 0, 0, 0});  // +XI
    p.cx(0, 1);
    assert(p.to_string() == "+XX");
    PASS();
}

void test_cx_IX_unchanged() {
    TEST(cx_IX_unchanged);
    PauliOperator p({0, 1, 0, 0, 0});  // +IX
    p.cx(0, 1);
    assert(p.to_string() == "+IX");
    PASS();
}

void test_cx_IZ_to_ZZ() {
    TEST(cx_IZ_to_ZZ);
    PauliOperator p({0, 0, 0, 1, 0});  // +IZ
    p.cx(0, 1);
    assert(p.to_string() == "+ZZ");
    PASS();
}

void test_cx_ZI_unchanged() {
    TEST(cx_ZI_unchanged);
    PauliOperator p({0, 0, 1, 0, 0});  // +ZI
    p.cx(0, 1);
    assert(p.to_string() == "+ZI");
    PASS();
}

void test_cx_XZ_to_minus_YY() {
    TEST(cx_XZ_to_minus_YY);
    // CX maps X⊗Z → -Y⊗Y
    PauliOperator p({1, 0, 0, 1, 0});
    p.cx(0, 1);
    assert(p.to_string() == "-YY");
    PASS();
}

// ---------- symplectic_inner_product ----------

void test_sip_commuting() {
    TEST(sip_commuting);
    // XI and IX commute
    PauliOperator a({1, 0, 0, 0, 0});
    PauliOperator b({0, 1, 0, 0, 0});
    assert(a.symplectic_inner_product(b) == 0);
    PASS();
}

void test_sip_anticommuting() {
    TEST(sip_anticommuting);
    // XI and ZI anti-commute
    PauliOperator a({1, 0, 0, 0, 0});
    PauliOperator b({0, 0, 1, 0, 0});
    assert(a.symplectic_inner_product(b) == 1);
    PASS();
}

void test_sip_XZ_anticommute() {
    TEST(sip_XZ_anticommute);
    // 1 qubit: X and Z anti-commute
    PauliOperator x({1, 0, 0});
    PauliOperator z({0, 1, 0});
    assert(x.symplectic_inner_product(z) == 1);
    PASS();
}

void test_sip_XY_anticommute() {
    TEST(sip_XY_anticommute);
    PauliOperator x({1, 0, 0});
    PauliOperator y({1, 1, 0});
    assert(x.symplectic_inner_product(y) == 1);
    PASS();
}

void test_sip_XX_commute() {
    TEST(sip_XX_commute);
    PauliOperator x({1, 0, 0});
    assert(x.symplectic_inner_product(x) == 0);
    PASS();
}

// ---------- pauli_mult ----------

void test_pauli_mult_XX_is_I() {
    TEST(pauli_mult_XX_is_I);
    // 1 qubit (q_count=0, t_count=1): X*X = +I
    PauliOperator x({1, 0, 0});
    auto res = pauli_mult(0, x, x);
    PauliOperator r(res);
    assert(r.to_string() == "+I");
    PASS();
}

void test_pauli_mult_X_minus_X() {
    TEST(pauli_mult_X_minus_X);
    // (+X)*(-X) = -I: a valid Hermitian product
    PauliOperator x({1, 0, 0});
    PauliOperator mx({1, 0, 1});  // -X
    auto res = pauli_mult(0, x, mx);
    PauliOperator r(res);
    assert(r.to_string() == "-I");
    PASS();
}

void test_pauli_mult_identity_product() {
    TEST(pauli_mult_identity_product);
    // q_count=1, t_count=1: (+IZ)*(+IZ) on magic qubit = +II
    PauliOperator a({0, 0, 0, 1, 0});
    auto res = pauli_mult(1, a, a);
    PauliOperator r(res);
    assert(r.to_string() == "+II");
    PASS();
}

void test_pauli_mult_two_qubit() {
    TEST(pauli_mult_two_qubit);
    // q_count=1, t_count=1, 2 qubits total
    // +IZ * +IZ = +II (on magic qubit only, q_count=1)
    PauliOperator a({0, 0, 0, 1, 0});  // +IZ
    PauliOperator b({0, 0, 0, 1, 0});  // +IZ
    auto res = pauli_mult(1, a, b);
    PauliOperator r(res);
    assert(r.to_string() == "+II");
    PASS();
}

// ---------- RPQproduct ----------

void test_RPQ_basic() {
    TEST(RPQ_basic);
    // 1 qubit: P=X, Q=Z (anti-commute), R=X
    // R commutes with P (symprodP=0) and anti-commutes with Q (symprodQ=1)
    // → R' = PQR. P*Q = XZ = -iY, PQR = -iYX = -i(iZ) = Z. So R' = +Z.
    PauliOperator R({1, 0, 0});
    PauliOperator P({1, 0, 0});
    PauliOperator Q({0, 1, 0});
    auto result = R.RPQproduct(P, Q);
    assert(result.to_string() == "+Z");
    PASS();
}

// ---------- initialize_lists ----------

void test_initialize_lists() {
    TEST(initialize_lists);
    auto [paulis, outcomes] = initialize_lists(2, 1);
    // Should have 2 Paulis: Z_0 and Z_1 on a 3-qubit system
    assert(paulis.size() == 2);
    assert(outcomes.size() == 2);
    assert(outcomes[0] == 0 && outcomes[1] == 0);

    // Z_0 on 3 qubits: [0,0,0, 1,0,0, 0] → +ZII
    assert(paulis[0].to_string() == "+ZII");
    // Z_1: [0,0,0, 0,1,0, 0] → +IZI
    assert(paulis[1].to_string() == "+IZI");
    PASS();
}

// ---------- magic_weight ----------

void test_magic_weight() {
    TEST(magic_weight);
    // q_count=1, t_count=2 → 3 qubits
    // bv = [x0, x1, x2, z0, z1, z2, sign]
    // Magic qubits are indices 1..2 (q_count=1 to n-1)
    // +IXZ: x0=0,x1=1,x2=0 z0=0,z1=0,z2=1 → weight on magic = 2
    PauliOperator p({0, 1, 0, 0, 0, 1, 0});
    assert(p.magic_weight(1) == 2);

    // +III: weight = 0
    PauliOperator q({0, 0, 0, 0, 0, 0, 0});
    assert(q.magic_weight(1) == 0);

    // +XIZ: only qubit 2 is non-trivial in magic part
    PauliOperator r({1, 0, 0, 0, 0, 1, 0});
    assert(r.magic_weight(1) == 1);
    PASS();
}

// ---------- nullspace ----------

void test_nullspace_independent() {
    TEST(nullspace_independent);
    // t_count=2, total cols = 3*2+2 = 8
    // Row 0: [1,0, 0,0, 1, 1,0,0]
    // Row 1: [0,1, 0,0, 0, 0,1,0] (independent from row 0)
    int bits0[] = {1, 0, 0, 0, 1, 1, 0, 0};
    int bits1[] = {0, 1, 0, 0, 0, 0, 1, 0};
    BitMatrix M(8);
    M.push_row();
    for (int c = 0; c < 8; ++c) M.set(0, c, bits0[c]);
    M.push_row();
    for (int c = 0; c < 8; ++c) M.set(1, c, bits1[c]);
    auto kernel = nullspace(M);
    assert(kernel.empty());  // independent
    assert(M.num_rows() == 2);   // both rows kept
    PASS();
}

void test_nullspace_dependent() {
    TEST(nullspace_dependent);
    // t_count=1, total cols = 3*1+2 = 5
    // Row 0: [1, 0, 1, 1, 0]
    // Row 1: [1, 0, 0, 0, 1]  — same x,z part → dependent
    int bits0[] = {1, 0, 1, 1, 0};
    int bits1[] = {1, 0, 0, 0, 1};
    BitMatrix M(5);
    M.push_row();
    for (int c = 0; c < 5; ++c) M.set(0, c, bits0[c]);
    M.push_row();
    for (int c = 0; c < 5; ++c) M.set(1, c, bits1[c]);
    auto kernel = nullspace(M);
    assert(!kernel.empty());
    assert(M.num_rows() == 1);  // dependent row removed
    PASS();
}

// ---------- is_independent ----------

void test_is_independent_trivial() {
    TEST(is_independent_trivial);
    // q_count=1, t_count=1, 2 qubits total
    // A Pauli trivial on magic qubits: +ZI → deterministic outcome = sign
    PauliOperator p({0, 0, 1, 0, 0});  // +ZI
    BitMatrix M;
    auto [paulis, outcomes] = initialize_lists(1, 1);
    auto res = p.is_independent(1, 1, paulis, M);
    assert(res.tag == PauliOperator::IndependenceResult::DETERMINISTIC);
    assert(res.outcome == 0);
    PASS();
}

void test_is_independent_first() {
    TEST(is_independent_first);
    // q_count=1, t_count=1
    // First non-trivial Pauli: +IX (acts on magic qubit)
    PauliOperator p({0, 1, 0, 0, 0});  // +IX
    BitMatrix M;
    auto [paulis, outcomes] = initialize_lists(1, 1);
    auto res = p.is_independent(1, 1, paulis, M);
    assert(res.tag == PauliOperator::IndependenceResult::INDEPENDENT);
    assert(M.num_rows() == 1);
    PASS();
}

// ---------- is_commuting ----------

void test_is_commuting_initial_Z() {
    TEST(is_commuting_initial_Z);
    // q_count=2, t_count=1: a Pauli with x-bit set on qubit 0 anti-commutes
    // with the initial Z_0.
    PauliOperator p({1, 0, 0, 0, 0, 0, 0});  // X on qubit 0
    auto [paulis, outcomes] = initialize_lists(2, 1);
    int res = p.is_commuting(2, 1, paulis);
    assert(res == 0);  // anti-commutes with Z_0
    PASS();
}

void test_is_commuting_commutes() {
    TEST(is_commuting_commutes);
    // +IIZ on 3 qubits (q_count=2, t_count=1) commutes with Z_0, Z_1
    PauliOperator p({0, 0, 0, 0, 0, 1, 0});
    auto [paulis, outcomes] = initialize_lists(2, 1);
    int res = p.is_commuting(2, 1, paulis);
    assert(res == -1);  // commutes with all
    PASS();
}

// ---------- gen_update ----------

void test_gen_update_h_then_cx() {
    TEST(gen_update_h_then_cx);
    // 2-qubit system: apply H(0) then CX(0,1) to +ZI
    // H(0): +ZI → +XI
    // CX(0,1): +XI → +XX
    PauliOperator p({0, 0, 1, 0, 0});  // +ZI
    std::vector<std::string> seq = {
        "h q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n"
    };
    p.gen_update(seq, 2);
    assert(p.to_string() == "+XX");
    PASS();
}

void test_gen_update_s_gate() {
    TEST(gen_update_s_gate);
    // In gen_update, 's' is propagated as sdg (right-to-left convention)
    // sdg on +XI → -YI
    PauliOperator p({1, 0, 0, 0, 0});  // +XI
    std::vector<std::string> seq = {"s q_stab[0];\n"};
    p.gen_update(seq, 2);
    assert(p.to_string() == "-YI");
    PASS();
}

void test_gen_update_cx_with_magic_register() {
    TEST(gen_update_cx_with_magic_register);
    // q_count=1, total 2 qubits. CX from q_stab[0] to q_magic[0] (= qubit 1)
    // +ZZ on qubits 0,1
    PauliOperator p({0, 0, 1, 1, 0});  // +ZZ
    std::vector<std::string> seq = {"cx q_stab[0],q_magic[0];\n"};
    p.gen_update(seq, 1);  // q_count=1, so q_magic[0] maps to qubit 1
    // CX(0,1) on +ZZ: z_1=1 so z_0 flips: → +IZ
    // Wait, let's trace:
    // CX(0,1) on +ZZ = [0,0,1,1,0]:
    //   sign = (0 + 0*1*(0+1+1))%2 = 0
    //   x_0=0 → x_1 unchanged
    //   z_1=1 → z_0 = (1+1)%2 = 0
    //   Result: [0,0,0,1,0] = +IZ
    assert(p.to_string() == "+IZ");
    PASS();
}

// ---------- V gate ----------

void test_v_gate_commute_P_anticommute_Q() {
    TEST(v_gate_commute_P_anticommute_Q);
    // 1 qubit: R=+X, P=+X, Q=+Z. R commutes with P, anti-commutes with Q.
    // → R' = RPQ with phase adjustment.
    // symprodP=0, symprodQ=1: R' = RPQ, sign += sP+sQ
    PauliOperator R({1, 0, 0});
    PauliOperator P({1, 0, 0});
    PauliOperator Q({0, 1, 0});
    R.v(P, Q, 0, 0);
    assert(R.to_string() == "+Z");
    PASS();
}

void test_v_gate_both_anticommute() {
    TEST(v_gate_both_anticommute);
    // 1 qubit: R=+Y, P=+X, Q=+Z. Both anti-commute with Y.
    // → sign flips
    PauliOperator R({1, 1, 0});
    PauliOperator P({1, 0, 0});
    PauliOperator Q({0, 1, 0});
    R.v(P, Q, 0, 0);
    assert(R.to_string() == "-Y");
    PASS();
}

void test_v_gate_both_commute() {
    TEST(v_gate_both_commute);
    // 1 qubit: R=+X, P=+X, Q=+X. Both commute with R.
    // → no change
    PauliOperator R({1, 0, 0});
    PauliOperator P({1, 0, 0});
    PauliOperator Q({1, 0, 0});
    // But P and Q must anti-commute for V to be valid... they don't here.
    // In this case symprodP=0, symprodQ=0 → no change. That's fine.
    R.v(P, Q, 0, 0);
    assert(R.to_string() == "+X");
    PASS();
}

// ---------- S and Sdg are inverses ----------

void test_s_sdg_inverse() {
    TEST(s_sdg_inverse);
    PauliOperator p({1, 0, 0, 0, 0});  // +XI
    PauliOperator original = p;
    p.s(0);   // +XI → +YI
    p.sdg(0); // +YI → +XI
    assert(p.bin_vec == original.bin_vec);
    PASS();
}

void test_sdg_s_inverse() {
    TEST(sdg_s_inverse);
    PauliOperator p({1, 0, 1, 0, 0});  // +YI
    PauliOperator original = p;
    p.sdg(0);
    p.s(0);
    assert(p.bin_vec == original.bin_vec);
    PASS();
}

// ---------- Double Hadamard is identity ----------

void test_h_h_identity() {
    TEST(h_h_identity);
    PauliOperator p({1, 1, 0, 1, 0});  // +YX (2 qubits)
    PauliOperator original = p;
    p.h(0);
    p.h(0);
    assert(p.bin_vec == original.bin_vec);
    PASS();
}

// ---------- main ----------

int main() {
    printf("Running Pauli operator engine tests...\n\n");

    // to_string
    test_to_string_identity();
    test_to_string_paulis();

    // Hadamard
    test_h_X_to_Z();
    test_h_Z_to_X();
    test_h_Y_to_minus_Y();
    test_h_identity_unchanged();
    test_h_second_qubit();

    // S gate
    test_s_X_to_Y();
    test_s_Y_to_minus_X();
    test_s_Z_unchanged();

    // S-dagger
    test_sdg_X_to_minus_Y();
    test_sdg_Y_to_X();
    test_sdg_Z_unchanged();

    // CNOT
    test_cx_XI_to_XX();
    test_cx_IX_unchanged();
    test_cx_IZ_to_ZZ();
    test_cx_ZI_unchanged();
    test_cx_XZ_to_minus_YY();

    // symplectic inner product
    test_sip_commuting();
    test_sip_anticommuting();
    test_sip_XZ_anticommute();
    test_sip_XY_anticommute();
    test_sip_XX_commute();

    // pauli_mult
    test_pauli_mult_XX_is_I();
    test_pauli_mult_X_minus_X();
    test_pauli_mult_identity_product();
    test_pauli_mult_two_qubit();

    // RPQproduct
    test_RPQ_basic();

    // initialize_lists
    test_initialize_lists();

    // magic_weight
    test_magic_weight();

    // nullspace
    test_nullspace_independent();
    test_nullspace_dependent();

    // is_independent
    test_is_independent_trivial();
    test_is_independent_first();

    // is_commuting
    test_is_commuting_initial_Z();
    test_is_commuting_commutes();

    // gen_update
    test_gen_update_h_then_cx();
    test_gen_update_s_gate();
    test_gen_update_cx_with_magic_register();

    // V gate
    test_v_gate_commute_P_anticommute_Q();
    test_v_gate_both_anticommute();
    test_v_gate_both_commute();

    // round-trip invariants
    test_s_sdg_inverse();
    test_sdg_s_inverse();
    test_h_h_identity();

    printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
