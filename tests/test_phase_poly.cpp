// test_phase_poly.cpp — unit tests for phase polynomial data structures
// and region extraction (Session 1 of phase polynomial optimization).

#include "../src/phase_poly.h"

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

static int tests_passed = 0;
static int tests_run = 0;

#define TEST(name) do { ++tests_run; std::cout << "  " << name << "... "; } while(0)
#define PASS() do { ++tests_passed; std::cout << "OK" << std::endl; } while(0)

// Helper: count lines starting with prefix.
static int count_gates(const std::vector<std::string>& circ,
                       const std::string& prefix) {
    int n = 0;
    for (const auto& line : circ)
        if (line.size() >= prefix.size() &&
            line.compare(0, prefix.size(), prefix) == 0)
            ++n;
    return n;
}

// Helper: parse qubit index from "gate q_stab[N]...".
static int tparse_qubit(const std::string& line) {
    auto lb = line.find('[');
    auto rb = line.find(']', lb);
    return std::stoi(line.substr(lb + 1, rb - lb - 1));
}

// Helper: parse (ctrl, tgt) from "cx q_stab[A],q_stab[B];\n".
static std::pair<int,int> tparse_cx(const std::string& line) {
    auto lb1 = line.find('[');
    auto rb1 = line.find(']', lb1);
    int ctrl = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1);
    auto rb2 = line.find(']', lb2);
    int tgt = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {ctrl, tgt};
}

static bool tsw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

// Replay CX gates on identity matrix to extract net linear map.
static GF2Matrix replay_linear_map(const std::vector<std::string>& gates, int n) {
    auto m = GF2Matrix::identity(n);
    for (const auto& line : gates) {
        if (tsw(line, "cx ")) {
            auto [c, t] = tparse_cx(line);
            m.apply_cx(c, t);
        }
    }
    return m;
}

// Extract phase polynomial from a gate sequence by tracking the linear map.
static PhasePolynomial extract_phases(const std::vector<std::string>& gates, int n) {
    auto m = GF2Matrix::identity(n);
    PhasePolynomial pp;
    for (const auto& line : gates) {
        if (tsw(line, "cx ")) {
            auto [c, t] = tparse_cx(line);
            m.apply_cx(c, t);
        } else if (tsw(line, "t ")) {
            int q = tparse_qubit(line);
            BitVec f = m.rows[q]; f.normalize();
            pp.add_term(f, 1);
        } else if (tsw(line, "tdg ")) {
            int q = tparse_qubit(line);
            BitVec f = m.rows[q]; f.normalize();
            pp.add_term(f, 7);
        } else if (tsw(line, "s ")) {
            int q = tparse_qubit(line);
            BitVec f = m.rows[q]; f.normalize();
            pp.add_term(f, 2);
        }
    }
    pp.cleanup();
    return pp;
}

// =====================================================================
// BitVec tests
// =====================================================================

void test_bitvec_basis() {
    TEST("BitVec: basis vectors");
    auto e0 = BitVec::basis(3, 0);
    auto e1 = BitVec::basis(3, 1);
    auto e2 = BitVec::basis(3, 2);
    assert(e0[0] == 1 && e0[1] == 0 && e0[2] == 0);
    assert(e1[0] == 0 && e1[1] == 1 && e1[2] == 0);
    assert(e2[0] == 0 && e2[1] == 0 && e2[2] == 1);
    assert(e0 != e1);
    assert(e0 != e2);
    PASS();
}

void test_bitvec_xor() {
    TEST("BitVec: XOR and normalization");
    auto e0 = BitVec::basis(3, 0);
    auto e1 = BitVec::basis(3, 1);
    auto sum = e0 ^ e1;
    assert(sum[0] == 1 && sum[1] == 1);
    assert(sum.weight() == 2);

    // XOR with self gives zero.
    auto zero = e0 ^ e0;
    assert(zero.is_zero());

    // Normalization: trailing zeros stripped.
    auto e0_long = BitVec::basis(5, 0);  // [1,0,0,0,0]
    auto e0_short = BitVec::basis(1, 0); // [1]
    e0_long.normalize();
    e0_short.normalize();
    assert(e0_long == e0_short);  // both normalize to [1]

    PASS();
}

void test_bitvec_comparison() {
    TEST("BitVec: operator< for map keys");
    auto e0 = BitVec::basis(3, 0);  // [1,0,0]
    auto e1 = BitVec::basis(3, 1);  // [0,1,0]
    auto e01 = e0 ^ e1;             // [1,1]

    // Lexicographic: [0,1] < [1,0] < [1,1]
    assert(e1 < e0);   // [0,1,0] < [1,0,0]
    assert(e0 < e01);  // [1,0,0] < [1,1,0]
    assert(!(e0 < e0));  // not less than self
    PASS();
}

void test_bitvec_hash() {
    TEST("BitVec: hash consistency");
    BitVecHash h;
    auto e0 = BitVec::basis(3, 0);
    auto e0b = BitVec::basis(5, 0);
    e0.normalize();
    e0b.normalize();
    // Equal vectors must have equal hashes.
    assert(e0 == e0b);
    assert(h(e0) == h(e0b));

    // Different vectors should (usually) have different hashes.
    auto e1 = BitVec::basis(3, 1);
    assert(h(e0) != h(e1));  // not guaranteed, but extremely likely
    PASS();
}

// =====================================================================
// GF2Matrix tests
// =====================================================================

void test_gf2matrix_identity() {
    TEST("GF2Matrix: identity matrix");
    auto I = GF2Matrix::identity(3);
    assert(I.dim() == 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            assert(I.rows[i][j] == (i == j ? 1 : 0));
    PASS();
}

void test_gf2matrix_apply_cx() {
    TEST("GF2Matrix: apply_cx");
    auto m = GF2Matrix::identity(3);
    // CX(0,1): row[1] ^= row[0] → row[1] = e0 + e1.
    m.apply_cx(0, 1);
    assert(m.rows[0] == BitVec::basis(3, 0));              // e0 unchanged
    assert(m.rows[1] == (BitVec::basis(3, 0) ^ BitVec::basis(3, 1)));  // e0+e1
    assert(m.rows[2] == BitVec::basis(3, 2));              // e2 unchanged
    PASS();
}

void test_gf2matrix_multi_cx() {
    TEST("GF2Matrix: multi-CX composition");
    auto m = GF2Matrix::identity(3);
    // CX(0,1), CX(1,2), CX(0,2):
    // row[1] = e0+e1, row[2] = e2+(e0+e1) = e0+e1+e2, then row[2] ^= row[0] → e1+e2
    m.apply_cx(0, 1);
    m.apply_cx(1, 2);
    m.apply_cx(0, 2);
    assert(m.rows[0] == BitVec::basis(3, 0));  // e0
    auto e01 = BitVec::basis(3, 0) ^ BitVec::basis(3, 1);
    assert(m.rows[1] == e01);                   // e0+e1
    auto e12 = BitVec::basis(3, 1) ^ BitVec::basis(3, 2);
    assert(m.rows[2] == e12);                   // e1+e2
    PASS();
}

void test_gf2matrix_synthesize_identity() {
    TEST("GF2Matrix: synthesize identity → 0 CX gates");
    auto I = GF2Matrix::identity(3);
    auto ops = I.synthesize_cnots();
    assert(ops.empty());
    PASS();
}

void test_gf2matrix_synthesize_single_cx() {
    TEST("GF2Matrix: synthesize single CX");
    auto m = GF2Matrix::identity(3);
    m.apply_cx(0, 1);  // row[1] = e0+e1

    auto ops = m.synthesize_cnots();

    // Replay on identity and verify.
    auto check = GF2Matrix::identity(3);
    for (auto [c, t] : ops)
        check.apply_cx(c, t);
    for (int i = 0; i < 3; ++i)
        assert(check.rows[i] == m.rows[i]);
    PASS();
}

void test_gf2matrix_synthesize_swap() {
    TEST("GF2Matrix: synthesize SWAP(0,1)");
    // SWAP = CX(0,1); CX(1,0); CX(0,1)
    auto m = GF2Matrix::identity(2);
    m.apply_cx(0, 1);
    m.apply_cx(1, 0);
    m.apply_cx(0, 1);
    // Result: row[0]=e1, row[1]=e0 (swapped).
    assert(m.rows[0] == BitVec::basis(2, 1));
    assert(m.rows[1] == BitVec::basis(2, 0));

    auto ops = m.synthesize_cnots();
    auto check = GF2Matrix::identity(2);
    for (auto [c, t] : ops)
        check.apply_cx(c, t);
    assert(check.rows[0] == m.rows[0]);
    assert(check.rows[1] == m.rows[1]);
    PASS();
}

void test_gf2matrix_synthesize_4x4() {
    TEST("GF2Matrix: synthesize arbitrary 4x4 matrix");
    auto m = GF2Matrix::identity(4);
    // Build an arbitrary invertible matrix.
    m.apply_cx(0, 1);
    m.apply_cx(2, 3);
    m.apply_cx(1, 2);
    m.apply_cx(3, 0);
    m.apply_cx(0, 3);

    auto ops = m.synthesize_cnots();
    auto check = GF2Matrix::identity(4);
    for (auto [c, t] : ops)
        check.apply_cx(c, t);
    for (int i = 0; i < 4; ++i)
        assert(check.rows[i] == m.rows[i]);
    PASS();
}

// =====================================================================
// PhasePolynomial tests
// =====================================================================

void test_phase_poly_add_merge() {
    TEST("PhasePolynomial: add_term merges same function");
    PhasePolynomial pp;
    auto e0 = BitVec::basis(2, 0);
    pp.add_term(e0, 1);  // T
    pp.add_term(e0, 1);  // T again → exponent 2 = S
    pp.cleanup();
    assert(pp.terms.size() == 1);
    assert(pp.terms[e0] == 2);
    assert(pp.t_count() == 0);  // exponent 2 is even → no T gate needed
    PASS();
}

void test_phase_poly_cancel() {
    TEST("PhasePolynomial: T + Tdg cancels");
    PhasePolynomial pp;
    auto e0 = BitVec::basis(2, 0);
    pp.add_term(e0, 1);  // T
    pp.add_term(e0, 7);  // Tdg (= -1 mod 8)
    pp.cleanup();
    assert(pp.empty());
    assert(pp.t_count() == 0);
    PASS();
}

void test_phase_poly_distinct_functions() {
    TEST("PhasePolynomial: distinct functions kept separate");
    PhasePolynomial pp;
    auto e0 = BitVec::basis(2, 0);
    auto e1 = BitVec::basis(2, 1);
    pp.add_term(e0, 1);
    pp.add_term(e1, 3);
    pp.cleanup();
    assert(pp.size() == 2);
    assert(pp.terms[e0] == 1);
    assert(pp.terms[e1] == 3);
    assert(pp.t_count() == 2);  // both have odd exponents
    PASS();
}

void test_phase_poly_s_as_t_squared() {
    TEST("PhasePolynomial: S merges with T (exp 1+2=3)");
    PhasePolynomial pp;
    auto f = BitVec::basis(2, 0);
    pp.add_term(f, 1);  // T
    pp.add_term(f, 2);  // S = T^2
    pp.cleanup();
    assert(pp.terms[f] == 3);   // S T
    assert(pp.t_count() == 1);  // odd → needs a T gate
    PASS();
}

void test_phase_poly_zero_function_ignored() {
    TEST("PhasePolynomial: zero function ignored");
    PhasePolynomial pp;
    BitVec zero;
    pp.add_term(zero, 1);
    pp.cleanup();
    assert(pp.empty());
    PASS();
}

// =====================================================================
// Region extraction tests
// =====================================================================

void test_extract_no_regions() {
    TEST("extract_regions: H-only circuit → no regions");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "h q_stab[0];\n",
        "h q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 2);
    assert(regions.empty());
    PASS();
}

void test_extract_single_region() {
    TEST("extract_regions: single CX+T region between H gates");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "h q_stab[0];\n",          // idx 4: region boundary
        "cx q_stab[0],q_stab[1];\n",  // idx 5: region start
        "t q_stab[0];\n",          // idx 6
        "t q_stab[1];\n",          // idx 7: region end
        "h q_stab[1];\n",          // idx 8: region boundary
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 2);
    assert(regions.size() == 1);
    assert(regions[0].start_idx == 5);
    assert(regions[0].end_idx == 8);
    assert(regions[0].original_t_count == 2);
    PASS();
}

void test_extract_multiple_regions() {
    TEST("extract_regions: two regions separated by H");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "t q_stab[0];\n",          // region 1: idx 4
        "cx q_stab[0],q_stab[1];\n",
        "h q_stab[0];\n",          // boundary: idx 6
        "t q_stab[1];\n",          // region 2: idx 7
        "tdg q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",  // boundary: idx 9
    };
    auto regions = extract_regions(circ, 2);
    assert(regions.size() == 2);
    assert(regions[0].original_t_count == 1);  // just "t q_stab[0]"
    assert(regions[1].original_t_count == 2);  // "t q_stab[1]" + "tdg q_stab[0]"
    PASS();
}

void test_extract_linear_map() {
    TEST("extract_regions: linear map tracks CX correctly");
    // CX(0,1) then CX(1,2): row[1]=e0+e1, row[2]=e0+e1+e2.
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[3];\n",
        "creg c_stab[3];\n",
        "cx q_stab[0],q_stab[1];\n",
        "cx q_stab[1],q_stab[2];\n",
        "t q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 3);
    assert(regions.size() == 1);
    auto& m = regions[0].linear_map;
    assert(m.rows[0] == BitVec::basis(3, 0));  // e0
    auto e01 = BitVec::basis(3, 0) ^ BitVec::basis(3, 1);
    assert(m.rows[1] == e01);                   // e0+e1
    auto e012 = e01 ^ BitVec::basis(3, 2);
    assert(m.rows[2] == e012);                  // e0+e1+e2
    PASS();
}

void test_extract_phase_polynomial() {
    TEST("extract_regions: phase polynomial from motivating example");
    // T q0; CX(1,0); CX(2,0); CX(1,2); CX(2,0); T q0
    // First T: f[0]=e0 → phase(e0, +1)
    // CX(1,0): f[0]=e0+e1
    // CX(2,0): f[0]=e0+e1+e2
    // CX(1,2): f[0] unchanged (q0 not involved)
    // CX(2,0): f[0]=(e0+e1+e2)+(e2+e1)=e0
    // Second T: f[0]=e0 → phase(e0, +1) → merges to (e0, +2) = S
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[3];\n",
        "creg c_stab[3];\n",
        "t q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "cx q_stab[2],q_stab[0];\n",
        "cx q_stab[1],q_stab[2];\n",
        "cx q_stab[2],q_stab[0];\n",
        "t q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 3);
    assert(regions.size() == 1);
    auto& pp = regions[0].phases;
    assert(pp.size() == 1);  // single merged term
    auto e0 = BitVec::basis(3, 0);
    assert(pp.terms.count(e0) == 1);
    assert(pp.terms[e0] == 2);  // T+T = S
    assert(pp.t_count() == 0);  // no T gates needed (exponent is even)
    assert(regions[0].original_t_count == 2);  // was 2 T gates
    PASS();
}

void test_extract_s_in_polynomial() {
    TEST("extract_regions: S gates tracked as exponent +2");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "s q_stab[0];\n",         // S on q0: phase(e0, +2)
        "t q_stab[0];\n",         // T on q0: phase(e0, +1) → total (e0, +3)
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 2);
    assert(regions.size() == 1);
    auto e0 = BitVec::basis(2, 0);
    assert(regions[0].phases.terms[e0] == 3);  // S+T = exponent 3
    assert(regions[0].original_t_count == 1);
    assert(regions[0].original_s_count == 1);
    PASS();
}

void test_extract_cx_cycle_merge() {
    TEST("extract_regions: CX cycle returns function, T gates merge");
    // T q0; CX(1,0); CX(1,0); T q0
    // Two CX(1,0) cancel on q0's function: e0→e0+e1→e0.
    // Both T gates have function e0, merge to (e0, +2).
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "t q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "t q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 2);
    assert(regions.size() == 1);
    auto e0 = BitVec::basis(2, 0);
    assert(regions[0].phases.terms[e0] == 2);
    assert(regions[0].phases.t_count() == 0);
    assert(regions[0].original_t_count == 2);
    PASS();
}

void test_extract_swap_merge() {
    TEST("extract_regions: SWAP-mediated T cancellation");
    // T q0; SWAP(0,1); Tdg q1
    // After SWAP, q1 holds e0. Tdg on q1: phase(e0, +7).
    // Total: (e0, 1+7=8≡0). Both cancel!
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "t q_stab[0];\n",            // phase(e0, +1)
        "cx q_stab[0],q_stab[1];\n", // SWAP step 1
        "cx q_stab[1],q_stab[0];\n", // SWAP step 2
        "cx q_stab[0],q_stab[1];\n", // SWAP step 3
        "tdg q_stab[1];\n",          // phase(e0, +7) → total 0
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 2);
    assert(regions.size() == 1);
    assert(regions[0].phases.empty());  // all terms cancelled
    assert(regions[0].phases.t_count() == 0);
    assert(regions[0].original_t_count == 2);
    PASS();
}

void test_extract_net_linear_map() {
    TEST("extract_regions: net linear map for motivating example");
    // From the motivating example:
    // CX(1,0); CX(2,0); CX(1,2); CX(2,0)
    // Net: q0→e0, q1→e1, q2→e1+e2 (= CX(1,2))
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[3];\n",
        "creg c_stab[3];\n",
        "t q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "cx q_stab[2],q_stab[0];\n",
        "cx q_stab[1],q_stab[2];\n",
        "cx q_stab[2],q_stab[0];\n",
        "t q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 3);
    assert(regions.size() == 1);
    auto& m = regions[0].linear_map;
    assert(m.rows[0] == BitVec::basis(3, 0));  // e0
    assert(m.rows[1] == BitVec::basis(3, 1));  // e1
    auto e12 = BitVec::basis(3, 1) ^ BitVec::basis(3, 2);
    assert(m.rows[2] == e12);                   // e1+e2
    PASS();
}

// =====================================================================
// Re-synthesis tests (Session 2)
// =====================================================================

void test_resynth_identity_region() {
    TEST("resynthesize: identity region (no phases, identity map)");
    CnotRegion r;
    r.num_qubits = 2;
    r.linear_map = GF2Matrix::identity(2);
    r.original_t_count = 0;
    r.original_s_count = 0;
    r.start_idx = 0;
    r.end_idx = 0;
    auto out = resynthesize_region(r);
    // No phases, identity map → no gates.
    assert(out.empty());
    PASS();
}

void test_resynth_single_t() {
    TEST("resynthesize: single T on q0, identity map");
    CnotRegion r;
    r.num_qubits = 2;
    r.linear_map = GF2Matrix::identity(2);
    r.phases.add_term(BitVec::basis(2, 0), 1);  // T on e0
    r.phases.cleanup();
    r.original_t_count = 1;
    r.original_s_count = 0;
    auto out = resynthesize_region(r);
    assert(count_gates(out, "t ") == 1);
    assert(count_gates(out, "cx ") == 0);  // no CX needed for single-qubit term
    PASS();
}

void test_resynth_cross_qubit_cancel() {
    TEST("resynthesize: motivating example → 0 T gates");
    // Extract from the motivating example circuit.
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[3];\n",
        "creg c_stab[3];\n",
        "t q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "cx q_stab[2],q_stab[0];\n",
        "cx q_stab[1],q_stab[2];\n",
        "cx q_stab[2],q_stab[0];\n",
        "t q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 3);
    assert(regions.size() == 1);

    auto out = resynthesize_region(regions[0]);
    int t = count_gates(out, "t ") + count_gates(out, "tdg ");
    assert(t == 0);  // T+T merged to S (even exponent)

    // Verify linear map is preserved.
    auto resyn_map = replay_linear_map(out, 3);
    for (int i = 0; i < 3; ++i)
        assert(resyn_map.rows[i] == regions[0].linear_map.rows[i]);

    // Verify phase polynomial is preserved.
    auto resyn_pp = extract_phases(out, 3);
    // Original has (e0, 2). Re-synthesized should match.
    auto e0 = BitVec::basis(3, 0);
    assert(resyn_pp.terms.count(e0) == 1);
    assert(resyn_pp.terms[e0] == 2);
    PASS();
}

void test_resynth_cx_cycle() {
    TEST("resynthesize: CX cycle T+T → S, 0 T gates");
    // T q0; CX(1,0); CX(1,0); T q0 → two T on same function e0
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "t q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "t q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 2);
    auto out = resynthesize_region(regions[0]);
    int t = count_gates(out, "t ") + count_gates(out, "tdg ");
    assert(t == 0);
    PASS();
}

void test_resynth_swap_cancel() {
    TEST("resynthesize: SWAP-mediated T+Tdg → full cancellation");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "t q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n",
        "cx q_stab[1],q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n",
        "tdg q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 2);
    auto out = resynthesize_region(regions[0]);
    int t = count_gates(out, "t ") + count_gates(out, "tdg ");
    assert(t == 0);  // T + Tdg cancel completely

    // Phase polynomial should be empty.
    auto resyn_pp = extract_phases(out, 2);
    assert(resyn_pp.empty());
    PASS();
}

void test_resynth_linear_map_preserved() {
    TEST("resynthesize: linear map preserved for non-trivial CX");
    // CX(0,1); CX(1,2); T q0 — linear map has off-diagonal entries.
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[3];\n",
        "creg c_stab[3];\n",
        "cx q_stab[0],q_stab[1];\n",
        "cx q_stab[1],q_stab[2];\n",
        "t q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    auto regions = extract_regions(circ, 3);
    auto out = resynthesize_region(regions[0]);

    // Verify the re-synthesized circuit's linear map matches.
    auto resyn_map = replay_linear_map(out, 3);
    for (int i = 0; i < 3; ++i)
        assert(resyn_map.rows[i] == regions[0].linear_map.rows[i]);
    PASS();
}

void test_resynth_multi_term() {
    TEST("resynthesize: two distinct phase terms preserved");
    // T q0; T q1 with identity map → two terms: (e0,1) and (e1,1).
    CnotRegion r;
    r.num_qubits = 3;
    r.linear_map = GF2Matrix::identity(3);
    r.phases.add_term(BitVec::basis(3, 0), 1);
    r.phases.add_term(BitVec::basis(3, 1), 1);
    r.phases.cleanup();
    r.original_t_count = 2;
    r.original_s_count = 0;
    auto out = resynthesize_region(r);

    assert(count_gates(out, "t ") + count_gates(out, "tdg ") == 2);

    auto resyn_pp = extract_phases(out, 3);
    auto e0 = BitVec::basis(3, 0);
    auto e1 = BitVec::basis(3, 1);
    assert(resyn_pp.terms.count(e0) && resyn_pp.terms[e0] == 1);
    assert(resyn_pp.terms.count(e1) && resyn_pp.terms[e1] == 1);
    PASS();
}

void test_resynth_cross_qubit_term() {
    TEST("resynthesize: phase on e0+e1 uses CX compute/uncompute");
    // Phase term on function e0+e1 — needs CX to prepare.
    CnotRegion r;
    r.num_qubits = 2;
    r.linear_map = GF2Matrix::identity(2);
    auto f = BitVec::basis(2, 0) ^ BitVec::basis(2, 1);  // e0+e1
    r.phases.add_term(f, 1);
    r.phases.cleanup();
    r.original_t_count = 1;
    r.original_s_count = 0;
    auto out = resynthesize_region(r);

    // Should have 1 T gate and CX compute+uncompute pair.
    assert(count_gates(out, "t ") == 1);
    assert(count_gates(out, "cx ") == 2);  // CX + undo CX

    // Verify phase polynomial.
    auto resyn_pp = extract_phases(out, 2);
    assert(resyn_pp.terms.count(f) && resyn_pp.terms[f] == 1);

    // Verify linear map is identity (no net CX effect).
    auto resyn_map = replay_linear_map(out, 2);
    for (int i = 0; i < 2; ++i)
        assert(resyn_map.rows[i] == BitVec::basis(2, i));
    PASS();
}

// =====================================================================
// optimize_phase_poly integration tests (Session 2)
// =====================================================================

void test_opt_no_improvement_keeps_original() {
    TEST("optimize_phase_poly: no improvement → keeps original gates");
    // Single T gate, no cross-qubit opportunity.
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int tc = 1;
    int removed = optimize_phase_poly(circ, tc);
    assert(removed == 0);
    assert(tc == 1);
    // Original gates preserved.
    assert(count_gates(circ, "t ") == 1);
    PASS();
}

void test_opt_cross_qubit_pipeline() {
    TEST("optimize_phase_poly: cross-qubit cancellation end-to-end");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[3];\n",
        "creg c_stab[3];\n",
        "t q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "cx q_stab[2],q_stab[0];\n",
        "cx q_stab[1],q_stab[2];\n",
        "cx q_stab[2],q_stab[0];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int tc = 2;
    int removed = optimize_phase_poly(circ, tc);
    assert(removed == 2);  // both T gates eliminated (merged to S)
    assert(tc == 0);
    PASS();
}

void test_opt_multi_region() {
    TEST("optimize_phase_poly: multi-region, only beneficial region replaced");
    // Region 1: T q0; CX(1,0); CX(1,0); T q0 (cross-qubit, cancels to S)
    // Region 2: T q0 (single T, no improvement)
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "t q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "cx q_stab[1],q_stab[0];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",           // boundary
        "t q_stab[1];\n",           // region 2: single T
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int tc = 3;
    int removed = optimize_phase_poly(circ, tc);
    assert(removed == 2);  // region 1: 2 T → 0; region 2: unchanged
    assert(tc == 1);       // only the lone T in region 2 remains
    PASS();
}

void test_opt_no_regions_no_change() {
    TEST("optimize_phase_poly: no regions → no change");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "h q_stab[0];\n",
        "h q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int tc = 0;
    int removed = optimize_phase_poly(circ, tc);
    assert(removed == 0);
    assert(tc == 0);
    PASS();
}

// =====================================================================
// Main
// =====================================================================

int main() {
    std::cout << "=== Phase Polynomial Data Structures & Extraction Tests ===" << std::endl;

    // BitVec
    test_bitvec_basis();
    test_bitvec_xor();
    test_bitvec_comparison();
    test_bitvec_hash();

    // GF2Matrix
    test_gf2matrix_identity();
    test_gf2matrix_apply_cx();
    test_gf2matrix_multi_cx();
    test_gf2matrix_synthesize_identity();
    test_gf2matrix_synthesize_single_cx();
    test_gf2matrix_synthesize_swap();
    test_gf2matrix_synthesize_4x4();

    // PhasePolynomial
    test_phase_poly_add_merge();
    test_phase_poly_cancel();
    test_phase_poly_distinct_functions();
    test_phase_poly_s_as_t_squared();
    test_phase_poly_zero_function_ignored();

    // Region extraction
    test_extract_no_regions();
    test_extract_single_region();
    test_extract_multiple_regions();
    test_extract_linear_map();
    test_extract_phase_polynomial();
    test_extract_s_in_polynomial();
    test_extract_cx_cycle_merge();
    test_extract_swap_merge();
    test_extract_net_linear_map();

    // Re-synthesis (Session 2)
    test_resynth_identity_region();
    test_resynth_single_t();
    test_resynth_cross_qubit_cancel();
    test_resynth_cx_cycle();
    test_resynth_swap_cancel();
    test_resynth_linear_map_preserved();
    test_resynth_multi_term();
    test_resynth_cross_qubit_term();

    // optimize_phase_poly integration (Session 2)
    test_opt_no_improvement_keeps_original();
    test_opt_cross_qubit_pipeline();
    test_opt_multi_region();
    test_opt_no_regions_no_change();

    std::cout << "\n=== " << tests_passed << "/" << tests_run
              << " tests passed ===" << std::endl;
    return (tests_passed == tests_run) ? 0 : 1;
}
