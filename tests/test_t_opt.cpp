// test_t_opt.cpp — unit tests for the T-count optimizer.
// Tests commutation, merging, cancellation, and measure-absorption.

#include "../src/t_opt.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static int tests_passed = 0;
static int tests_run = 0;

#define TEST(name) do { ++tests_run; std::cout << "  " << name << "... "; } while(0)
#define PASS() do { ++tests_passed; std::cout << "OK" << std::endl; } while(0)

// Helper: count occurrences of lines starting with prefix.
static int count_gates(const std::vector<std::string>& circ,
                       const std::string& prefix) {
    int n = 0;
    for (const auto& line : circ)
        if (line.size() >= prefix.size() &&
            line.compare(0, prefix.size(), prefix) == 0)
            ++n;
    return n;
}

// ---------- Tests ----------

void test_no_t_gates() {
    TEST("no T gates: circuit unchanged");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "h q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
        "measure q_stab[1] -> c_stab[1];\n",
    };
    auto orig = circ;
    int t = 0;
    int removed = optimize_t_count(circ, t);
    assert(removed == 0);
    assert(t == 0);
    assert(circ == orig);
    PASS();
}

void test_single_t_no_merge() {
    TEST("single T: no change");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "h q_stab[0];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 1;
    int removed = optimize_t_count(circ, t);
    assert(removed == 0);
    assert(t == 1);
    assert(count_gates(circ, "t ") == 1);
    PASS();
}

void test_t_t_merge_to_s() {
    TEST("T + T → S (2 T gates → 0)");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "h q_stab[0];\n",
        "t q_stab[0];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    assert(removed == 2);
    assert(t == 0);
    assert(count_gates(circ, "t ") == 0);
    assert(count_gates(circ, "s ") == 1);
    PASS();
}

void test_t_tdg_cancel() {
    TEST("T + T† → identity (cancel)");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "h q_stab[0];\n",
        "t q_stab[0];\n",
        "tdg q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    assert(removed == 2);
    assert(t == 0);
    assert(count_gates(circ, "t ") == 0);
    assert(count_gates(circ, "tdg ") == 0);
    PASS();
}

void test_tdg_tdg_merge() {
    TEST("T† + T† → S S S (exp 14 mod 8 = 6)");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "h q_stab[0];\n",
        "tdg q_stab[0];\n",
        "tdg q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    assert(removed == 2);
    assert(t == 0);
    assert(count_gates(circ, "s ") == 3);
    PASS();
}

void test_triple_t() {
    TEST("T + T + T → S + T (exp 3)");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "h q_stab[0];\n",
        "t q_stab[0];\n",
        "t q_stab[0];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 3;
    int removed = optimize_t_count(circ, t);
    assert(removed == 2);
    assert(t == 1);
    assert(count_gates(circ, "s ") == 1);
    assert(count_gates(circ, "t ") == 1);
    PASS();
}

void test_four_t_is_z() {
    TEST("T^4 = Z → S S (exp 4, 0 T gates)");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "h q_stab[0];\n",
        "t q_stab[0];\n",
        "t q_stab[0];\n",
        "t q_stab[0];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 4;
    int removed = optimize_t_count(circ, t);
    assert(removed == 4);
    assert(t == 0);
    assert(count_gates(circ, "s ") == 2);
    PASS();
}

void test_t_before_measure_removed() {
    TEST("T before measure → removed (unobservable phase)");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "h q_stab[0];\n",
        "t q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 1;
    int removed = optimize_t_count(circ, t);
    assert(removed == 1);
    assert(t == 0);
    PASS();
}

void test_tdg_before_measure_removed() {
    TEST("T† before measure → removed (unobservable phase)");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "h q_stab[0];\n",
        "tdg q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 1;
    int removed = optimize_t_count(circ, t);
    assert(removed == 1);
    assert(t == 0);
    PASS();
}

void test_t_commutes_through_cx_control() {
    TEST("T on CX control commutes past → can cancel with T† after CX");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "h q_stab[0];\n",
        "t q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n",
        "tdg q_stab[0];\n",    // T absorbed earlier, T† absorbed here → cancel
        "h q_stab[0];\n",
        "h q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
        "measure q_stab[1] -> c_stab[1];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    // T + T† = exp 0 = identity → both removed
    assert(removed == 2);
    assert(t == 0);
    PASS();
}

void test_t_blocked_by_cx_target() {
    TEST("T on CX target → flushed before CX (no commutation)");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "h q_stab[0];\n",
        "h q_stab[1];\n",
        "t q_stab[1];\n",          // T on q[1]
        "cx q_stab[0],q_stab[1];\n", // q[1] is target → flush T before CX
        "tdg q_stab[1];\n",       // new T† on q[1], separate from the flushed T
        "h q_stab[0];\n",
        "h q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
        "measure q_stab[1] -> c_stab[1];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    // T is flushed before CX (can't commute through target), T† stays → no cancellation
    assert(removed == 0);
    assert(t == 2);
    PASS();
}

void test_t_blocked_by_h() {
    TEST("T blocked by H → flushed before H");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",         // blocks commutation
        "tdg q_stab[0];\n",      // separate from the T above
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    // T flushed before first H, T† flushed before second H → no cancellation
    assert(removed == 0);
    assert(t == 2);
    PASS();
}

void test_t_commutes_through_s() {
    TEST("T commutes through S (both diagonal)");
    // T, S, T on same qubit → accumulated exponent = 1 (T) + 1 (T) = 2 (S),
    // BUT S is not absorbed! Only T/T† go into the accumulator.
    // So: first T absorbed (exp=1), S stays in place, second T absorbed (exp=2),
    // then flushed as S before the H.
    // Result: S (original) + S (from T+T merge) + H + measure.
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "t q_stab[0];\n",
        "s q_stab[0];\n",
        "t q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    assert(removed == 2);
    assert(t == 0);
    // Original S is kept + one S from T+T merge → 2 S gates total
    assert(count_gates(circ, "s ") == 2);
    PASS();
}

void test_t_commutes_through_cx_control_to_measure() {
    TEST("T commutes through CX-control to measure → removed");
    // This is the Toffoli0 pattern: t qr[0]; cx qr[0],qr[1]; measure qr[0];
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "h q_stab[0];\n",
        "h q_stab[1];\n",
        "t q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
        "measure q_stab[1] -> c_stab[1];\n",
    };
    int t = 1;
    int removed = optimize_t_count(circ, t);
    assert(removed == 1);
    assert(t == 0);
    PASS();
}

void test_barrier_blocks_commutation() {
    TEST("barrier blocks T commutation");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[1];\n",
        "creg c_stab[1];\n",
        "t q_stab[0];\n",
        "barrier q_stab[0];\n",
        "tdg q_stab[0];\n",
        "h q_stab[0];\n",
        "measure q_stab[0] -> c_stab[0];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    // T flushed before barrier, T† flushed before H → no cancellation
    assert(removed == 0);
    assert(t == 2);
    PASS();
}

void test_multi_qubit_independent() {
    TEST("T gates on different qubits are independent");
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "t q_stab[0];\n",
        "t q_stab[1];\n",
        "t q_stab[0];\n",          // merges with first T on q[0] → S
        "h q_stab[0];\n",
        "h q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
        "measure q_stab[1] -> c_stab[1];\n",
    };
    int t = 3;
    int removed = optimize_t_count(circ, t);
    // q[0]: T+T = S (removed 2), q[1]: T stays (flushed before H)
    assert(removed == 2);
    assert(t == 1);
    PASS();
}

void test_entangled_t_before_measure() {
    TEST("T before measure on entangled qubit → still removed");
    // Even if qubits are entangled, T before measure is unobservable
    // because T is diagonal in the computational basis.
    std::vector<std::string> circ = {
        "OPENQASM 2.0;\n",
        "include \"qelib1.inc\";\n",
        "qreg q_stab[2];\n",
        "creg c_stab[2];\n",
        "h q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n",  // entangle
        "t q_stab[0];\n",
        "t q_stab[1];\n",
        "measure q_stab[0] -> c_stab[0];\n",
        "measure q_stab[1] -> c_stab[1];\n",
    };
    int t = 2;
    int removed = optimize_t_count(circ, t);
    assert(removed == 2);
    assert(t == 0);
    PASS();
}

// ---------- Main ----------


// ---------- [magic fork, 2026-12-02] rotation merging ----------
// Rotation lines as the parser emits them: "rz(<theta in [0, 2pi)>) q_stab[i];".

static const double PI_ = 3.14159265358979323846;

static std::string Q(int i) { return "q_stab[" + std::to_string(i) + "];\n"; }
static std::string RZ(double th, int i) {          // full precision, as the parser
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", th);
    return "rz(" + std::string(buf) + ") " + Q(i);
}

static std::vector<std::string> circ_of(int n, const std::vector<std::string>& body,
                                        const std::vector<int>& measured) {
    std::vector<std::string> c = {"OPENQASM 2.0;\n", "include \"qelib1.inc\";\n",
                                  "qreg q_stab[" + std::to_string(n) + "];\n",
                                  "creg c_stab[" + std::to_string(n) + "];\n"};
    for (const auto& l : body) c.push_back(l);
    for (int m : measured)
        c.push_back("measure q_stab[" + std::to_string(m) + "] -> c_stab[" +
                    std::to_string(m) + "];\n");
    return c;
}

// Angles of the rz lines, in order.
static std::vector<double> rz_angles(const std::vector<std::string>& c) {
    std::vector<double> out;
    for (const auto& l : c)
        if (l.rfind("rz(", 0) == 0) out.push_back(std::stod(l.substr(3)));
    return out;
}

static bool same_angle(double a, double b) {
    double d = std::fmod(a - b, 2 * PI_);
    if (d < 0) d += 2 * PI_;
    return d < 1e-6 || 2 * PI_ - d < 1e-6;
}

static std::vector<std::string> opt(std::vector<std::string> c, int& t) {
    t = count_gates(c, "t ") + count_gates(c, "tdg ");
    optimize_t_count(c, t);
    return c;
}

void test_rot_t_merge() {
    TEST("[rot] T + rz(0.3) -> one rz(0.3 + pi/4), no T");
    int t;
    auto c = opt(circ_of(1, {"h " + Q(0), "t " + Q(0), RZ(0.3, 0), "h " + Q(0)}, {0}), t);
    auto a = rz_angles(c);
    assert(t == 0 && a.size() == 1 && same_angle(a[0], 0.3 + PI_ / 4));
    PASS();
}

void test_rot_rot_merge() {
    TEST("[rot] rz(0.3) rz(0.5) -> rz(0.8)");
    int t;
    auto c = opt(circ_of(1, {"h " + Q(0), RZ(0.3, 0), RZ(0.5, 0), "h " + Q(0)}, {0}), t);
    auto a = rz_angles(c);
    assert(t == 0 && a.size() == 1 && same_angle(a[0], 0.8));
    PASS();
}

void test_rot_sum_is_t() {
    TEST("[rot] rz(pi/8) rz(pi/8) -> T (no ladder)");
    int t;
    auto c = opt(circ_of(1, {"h " + Q(0), RZ(PI_ / 8, 0), RZ(PI_ / 8, 0), "h " + Q(0)}, {0}), t);
    assert(rz_angles(c).empty() && t == 1 && count_gates(c, "t ") == 1);
    PASS();
}

void test_rot_sum_is_clifford() {
    TEST("[rot] rz(0.3) rz(2pi - 0.3) -> nothing; rz(pi/4+0.2) tdg -> rz(0.2)");
    int t;
    auto c = opt(circ_of(1, {"h " + Q(0), RZ(0.3, 0), RZ(2 * PI_ - 0.3, 0), "h " + Q(0)}, {0}), t);
    assert(rz_angles(c).empty() && t == 0 && count_gates(c, "s ") == 0);
    c = opt(circ_of(1, {"h " + Q(0), RZ(PI_ / 4 + 0.2, 0), "tdg " + Q(0), "h " + Q(0)}, {0}), t);
    auto a = rz_angles(c);
    assert(t == 0 && a.size() == 1 && same_angle(a[0], 0.2));
    PASS();
}

void test_rot_commutation() {
    TEST("[rot] merges past S, CX control, CCZ; blocked by H and CX target");
    int t;
    // past S and a CX control
    auto c = opt(circ_of(2, {"h " + Q(0), RZ(0.3, 0), "s " + Q(0), "cx q_stab[0],q_stab[1];\n",
                             RZ(0.4, 0), "h " + Q(0), "h " + Q(1)}, {0, 1}), t);
    auto a = rz_angles(c);
    assert(a.size() == 1 && same_angle(a[0], 0.7) && count_gates(c, "s ") == 1);
    // past a CCZ (diagonal)
    c = opt(circ_of(3, {"h " + Q(0), "h " + Q(1), "h " + Q(2), RZ(0.3, 0),
                        "ccz q_stab[0],q_stab[1],q_stab[2];\n", RZ(0.2, 0), "h " + Q(0)},
                    {0, 1, 2}), t);
    a = rz_angles(c);
    assert(a.size() == 1 && same_angle(a[0], 0.5) && count_gates(c, "ccz ") == 1);
    // blocked by H
    c = opt(circ_of(1, {"h " + Q(0), RZ(0.3, 0), "h " + Q(0), RZ(0.4, 0), "h " + Q(0)}, {0}), t);
    assert(rz_angles(c).size() == 2);
    // blocked by a CX target
    c = opt(circ_of(2, {"h " + Q(0), "h " + Q(1), RZ(0.3, 1), "cx q_stab[0],q_stab[1];\n",
                        RZ(0.4, 1), "h " + Q(1)}, {0, 1}), t);
    assert(rz_angles(c).size() == 2);
    PASS();
}

void test_rot_dropped() {
    TEST("[rot] dropped before measure / on |0> / never measured; kept otherwise");
    int t;
    // before its measurement
    auto c = opt(circ_of(1, {"h " + Q(0), RZ(0.3, 0)}, {0}), t);
    assert(rz_angles(c).empty());
    // on |0> (with a T merged into it)
    c = opt(circ_of(1, {RZ(0.3, 0), "t " + Q(0), "h " + Q(0)}, {0}), t);
    assert(rz_angles(c).empty() && t == 0);
    // on the target of a CX whose control is in |0>: still |0>
    c = opt(circ_of(2, {"cx q_stab[0],q_stab[1];\n", RZ(0.3, 1), "h " + Q(1)}, {0, 1}), t);
    assert(rz_angles(c).empty());
    // ... but not when the control is not in |0>
    c = opt(circ_of(2, {"h " + Q(0), "cx q_stab[0],q_stab[1];\n", RZ(0.3, 1), "h " + Q(1)},
                    {0, 1}), t);
    assert(rz_angles(c).size() == 1);
    // on a qubit that is never measured
    c = opt(circ_of(2, {"h " + Q(0), RZ(0.3, 0), "h " + Q(1)}, {1}), t);
    assert(rz_angles(c).empty());
    PASS();
}

void test_t_only_rules_unchanged() {
    TEST("[rot] without rotations: T on |0> and on unmeasured qubits kept (inherited)");
    int t;
    auto c = opt(circ_of(1, {"t " + Q(0), "h " + Q(0)}, {0}), t);
    assert(t == 1);
    c = opt(circ_of(2, {"h " + Q(0), "t " + Q(0), "h " + Q(1)}, {1}), t);
    assert(t == 1);
    PASS();
}

int main() {
    std::cout << "=== T-count optimizer tests ===" << std::endl;

    test_no_t_gates();
    test_single_t_no_merge();
    test_t_t_merge_to_s();
    test_t_tdg_cancel();
    test_tdg_tdg_merge();
    test_triple_t();
    test_four_t_is_z();
    test_t_before_measure_removed();
    test_tdg_before_measure_removed();
    test_t_commutes_through_cx_control();
    test_t_blocked_by_cx_target();
    test_t_blocked_by_h();
    test_t_commutes_through_s();
    test_t_commutes_through_cx_control_to_measure();
    test_barrier_blocks_commutation();
    test_multi_qubit_independent();
    test_entangled_t_before_measure();
    test_rot_t_merge();
    test_rot_rot_merge();
    test_rot_sum_is_t();
    test_rot_sum_is_clifford();
    test_rot_commutation();
    test_rot_dropped();
    test_t_only_rules_unchanged();

    std::cout << "\n" << tests_passed << "/" << tests_run
              << " tests passed." << std::endl;
    return (tests_passed == tests_run) ? 0 : 1;
}
