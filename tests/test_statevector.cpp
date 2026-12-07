// test_statevector.cpp — unit tests for the statevector simulator
// and real-simulation mode of run_pbc.
// Session 4 of the PBC C++ port.

#include "../src/pbc_compiler.h"
#include "../src/statevector.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cmath>
#include <complex>
#include <filesystem>
#include <iostream>
#include <random>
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

static constexpr double EPS = 1e-10;
static constexpr double INV_SQRT2 = 0.7071067811865475;

static bool close(double a, double b) { return std::abs(a - b) < EPS; }
static bool cclose(std::complex<double> a, std::complex<double> b) {
    return std::abs(a - b) < EPS;
}

// ===== Statevector unit tests =====

void test_init_zero() {
    TEST("Statevector: |0⟩ state");
    Statevector sv(1);
    assert(cclose(sv.amps[0], {1, 0}));
    assert(cclose(sv.amps[1], {0, 0}));
    PASS();
}

void test_hadamard() {
    TEST("Statevector: H|0⟩ = |+⟩");
    Statevector sv(1);
    sv.h(0);
    assert(cclose(sv.amps[0], {INV_SQRT2, 0}));
    assert(cclose(sv.amps[1], {INV_SQRT2, 0}));
    PASS();
}

void test_hadamard_involution() {
    TEST("Statevector: H·H = I");
    Statevector sv(1);
    sv.h(0);
    sv.h(0);
    assert(cclose(sv.amps[0], {1, 0}));
    assert(cclose(sv.amps[1], {0, 0}));
    PASS();
}

void test_t_gate() {
    TEST("Statevector: T|1⟩ = e^{iπ/4}|1⟩");
    Statevector sv(1);
    sv.x(0);  // |1⟩
    sv.t(0);
    assert(cclose(sv.amps[0], {0, 0}));
    assert(cclose(sv.amps[1], {INV_SQRT2, INV_SQRT2}));  // e^{iπ/4}
    PASS();
}

void test_s_gate() {
    TEST("Statevector: S|1⟩ = i|1⟩");
    Statevector sv(1);
    sv.x(0);
    sv.s(0);
    assert(cclose(sv.amps[0], {0, 0}));
    assert(cclose(sv.amps[1], {0, 1}));
    PASS();
}

void test_s_squared_is_z() {
    TEST("Statevector: S² = Z");
    Statevector sv(1);
    sv.h(0);  // |+⟩
    sv.s(0);
    sv.s(0);  // Z|+⟩ = |−⟩
    assert(cclose(sv.amps[0], {INV_SQRT2, 0}));
    assert(cclose(sv.amps[1], {-INV_SQRT2, 0}));
    PASS();
}

void test_cx_bell() {
    TEST("Statevector: CX on |+0⟩ = Bell state");
    Statevector sv(2);
    sv.h(0);       // |+0⟩
    sv.cx(0, 1);   // → (|00⟩ + |11⟩)/√2
    assert(cclose(sv.amps[0b00], {INV_SQRT2, 0}));
    assert(cclose(sv.amps[0b01], {0, 0}));
    assert(cclose(sv.amps[0b10], {0, 0}));
    assert(cclose(sv.amps[0b11], {INV_SQRT2, 0}));
    PASS();
}

void test_measure_deterministic_0() {
    TEST("Statevector: measure |0⟩ gives 0");
    Statevector sv(1);
    std::mt19937 rng(42);
    int outcome = sv.measure(0, rng);
    assert(outcome == 0);
    assert(cclose(sv.amps[0], {1, 0}));
    PASS();
}

void test_measure_deterministic_1() {
    TEST("Statevector: measure |1⟩ gives 1");
    Statevector sv(1);
    sv.x(0);
    std::mt19937 rng(42);
    int outcome = sv.measure(0, rng);
    assert(outcome == 1);
    assert(cclose(sv.amps[1], {1, 0}));
    PASS();
}

void test_measure_statistics() {
    TEST("Statevector: measure |+⟩ gives ~50/50");
    int count0 = 0;
    int N = 10000;
    std::mt19937 rng(12345);
    for (int i = 0; i < N; ++i) {
        Statevector sv(1);
        sv.h(0);
        int outcome = sv.measure(0, rng);
        if (outcome == 0) ++count0;
    }
    double frac = static_cast<double>(count0) / N;
    // Should be ~0.5 within statistical tolerance
    assert(frac > 0.45 && frac < 0.55);
    PASS();
}

void test_magic_state_prep() {
    TEST("Statevector: H·T|0⟩ = |A⟩ magic state");
    Statevector sv(1);
    sv.h(0);
    sv.t(0);
    // |A⟩ = (|0⟩ + e^{iπ/4}|1⟩)/√2
    assert(cclose(sv.amps[0], {INV_SQRT2, 0}));
    assert(cclose(sv.amps[1], {0.5, 0.5}));  // e^{iπ/4}/√2 = (1+i)/(2)
    PASS();
}

void test_prob0() {
    TEST("Statevector: prob0 of |A⟩ state in Z basis = 1/2");
    Statevector sv(1);
    sv.h(0);
    sv.t(0);
    assert(close(sv.prob0(0), 0.5));
    PASS();
}

void test_reset() {
    TEST("Statevector: reset qubit to |0⟩");
    Statevector sv(1);
    sv.x(0);  // |1⟩
    std::mt19937 rng(42);
    sv.reset(0, rng);
    // Should be |0⟩ (up to global phase)
    assert(close(std::norm(sv.amps[0]), 1.0));
    assert(close(std::norm(sv.amps[1]), 0.0));
    PASS();
}

// ===== qu_computing unit tests =====

void test_qu_computing_single_qubit_z() {
    TEST("qu_computing: single qubit Z measurement of |A⟩");
    // q_count=1, t_count=1, Pauli = Z on magic qubit
    // bin_vec layout for q=1, t=1, n=2: [x_stab, x_magic, z_stab, z_magic, sign]
    // Z on magic = [0, 0, 0, 1, 0]
    std::vector<uint8_t> bv = {0, 0, 0, 1, 0};
    PauliOperator P(bv);
    std::vector<Statevector::Complex> sv;
    std::mt19937 rng(42);

    int count0 = 0;
    int N = 5000;
    for (int i = 0; i < N; ++i) {
        sv.clear();
        rng.seed(42 + i);
        auto result = qu_computing(1, 1, P, sv, {}, rng);
        if (result.outcome == 0) ++count0;
    }
    // Z measurement of |A⟩: P(0) = |⟨0|A⟩|² = 1/2
    double frac = static_cast<double>(count0) / N;
    assert(frac > 0.45 && frac < 0.55);
    PASS();
}

void test_qu_computing_single_qubit_x() {
    TEST("qu_computing: single qubit X measurement of |A⟩");
    // X on magic = [0, 1, 0, 0, 0]
    std::vector<uint8_t> bv = {0, 1, 0, 0, 0};
    PauliOperator P(bv);
    std::vector<Statevector::Complex> sv;
    std::mt19937 rng(42);

    int count0 = 0;
    int N = 5000;
    for (int i = 0; i < N; ++i) {
        sv.clear();
        rng.seed(42 + i);
        auto result = qu_computing(1, 1, P, sv, {}, rng);
        if (result.outcome == 0) ++count0;
    }
    // X measurement of |A⟩ = H·T·H|0⟩:
    // P(+) = |⟨+|A⟩|² = |⟨+|H·T|0⟩|² ...
    // |A⟩ = (|0⟩ + e^{iπ/4}|1⟩)/√2
    // ⟨+|A⟩ = (1 + e^{iπ/4})/2 → |⟨+|A⟩|² = (2 + √2)/4 ≈ 0.854
    double frac = static_cast<double>(count0) / N;
    assert(frac > 0.80 && frac < 0.90);
    PASS();
}

void test_qu_computing_sign_flip() {
    TEST("qu_computing: sign bit flips outcome");
    // -Z on magic = [0, 0, 0, 1, 1]
    std::vector<uint8_t> bv_minus = {0, 0, 0, 1, 1};
    std::vector<uint8_t> bv_plus  = {0, 0, 0, 1, 0};
    PauliOperator Pm(bv_minus), Pp(bv_plus);

    int count_m0 = 0, count_p0 = 0;
    int N = 5000;
    for (int i = 0; i < N; ++i) {
        std::vector<Statevector::Complex> sv1, sv2;
        std::mt19937 rng1(42 + i), rng2(42 + i);
        auto r1 = qu_computing(1, 1, Pm, sv1, {}, rng1);
        auto r2 = qu_computing(1, 1, Pp, sv2, {}, rng2);
        if (r1.outcome == 0) ++count_m0;
        if (r2.outcome == 0) ++count_p0;
    }
    // Sign flip: count_m0 ≈ N - count_p0
    assert(std::abs(count_m0 - (N - count_p0)) < 5);
    PASS();
}

void test_qu_computing_multi_qubit() {
    TEST("qu_computing: 2-qubit Hadamard test produces valid outcomes");
    // q_count=1, t_count=2, n=3
    // Pauli bin_vec: [x_stab, x_m0, x_m1, z_stab, z_m0, z_m1, sign]
    // ZI on magic: [0, 0, 0, 0, 1, 0, 0]
    std::vector<uint8_t> bv = {0, 0, 0, 0, 1, 0, 0};
    PauliOperator P(bv);

    int count0 = 0;
    int N = 5000;
    for (int i = 0; i < N; ++i) {
        std::vector<Statevector::Complex> sv;
        std::mt19937 rng(42 + i);
        auto result = qu_computing(1, 2, P, sv, {}, rng);
        assert(result.outcome == 0 || result.outcome == 1);
        if (result.outcome == 0) ++count0;
        // State vector should have 2^3 = 8 amplitudes (2 magic + 1 ancilla)
        assert(static_cast<int>(sv.size()) == 8);
    }
    // Z on first magic qubit of |A⟩⊗|A⟩: P(0) = 1/2
    double frac = static_cast<double>(count0) / N;
    assert(frac > 0.45 && frac < 0.55);
    PASS();
}

void test_qu_computing_subsequent_call() {
    TEST("qu_computing: second call re-uses state vector");
    // q_count=1, t_count=2
    // First call: measures ZI
    std::vector<uint8_t> bv1 = {0, 0, 0, 0, 1, 0, 0};
    PauliOperator P1(bv1);
    std::vector<Statevector::Complex> sv;
    std::mt19937 rng(42);
    qu_computing(1, 2, P1, sv, {}, rng);
    assert(!sv.empty());

    // Second call: measures IZ, re-using post-measurement state
    std::vector<uint8_t> bv2 = {0, 0, 0, 0, 0, 1, 0};
    PauliOperator P2(bv2);
    auto r2 = qu_computing(1, 2, P2, sv, {}, rng);
    assert(r2.outcome == 0 || r2.outcome == 1);
    PASS();
}

// ===== run_pbc with real simulation =====

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_statevector");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_statevector");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_statevector");

void test_run_pbc_real_toy1() {
    TEST("run_pbc real: Toy1 distribution matches H·T·H|0⟩");
    // Toy1 = H·T·H|0⟩ then measure.
    // P(0) = (2+√2)/4 ≈ 0.854, P(1) = (2-√2)/4 ≈ 0.146
    int shots = 5000;
    auto result = run_pbc(TOY1_DIR, "Toy1-input", "MSI_sv", "Comp_sv", "Res_sv",
                          shots, 0, /*dummy=*/false, -1, /*seed=*/98765);

    int total = 0;
    for (const auto& [key, val] : result.histogram) {
        assert(key.size() == 1);
        total += val;
    }
    assert(total == shots);

    int count0 = result.histogram.count("0") ? result.histogram.at("0") : 0;
    double frac0 = static_cast<double>(count0) / shots;
    double expected = (2.0 + std::sqrt(2.0)) / 4.0;  // ≈ 0.854
    // Allow ±5% tolerance
    assert(frac0 > expected - 0.05 && frac0 < expected + 0.05);

    // Clean up
    namespace fs = std::filesystem;
    fs::remove_all(TOY1_DIR + "output");
    fs::remove(TOY1_DIR + "MSI_sv.qasm");
    PASS();
}

void test_run_pbc_real_toy2() {
    TEST("run_pbc real: Toy2 produces valid histogram");
    int shots = 2000;
    auto result = run_pbc(TOY2_DIR, "Toy2-input", "MSI_sv", "Comp_sv", "Res_sv",
                          shots, 0, /*dummy=*/false, 1, /*seed=*/11111);

    int total = 0;
    for (const auto& [key, val] : result.histogram) {
        assert(key.size() == 2);
        total += val;
    }
    assert(total == shots);

    namespace fs = std::filesystem;
    fs::remove_all(TOY2_DIR + "output");
    fs::remove(TOY2_DIR + "MSI_sv.qasm");
    PASS();
}

void test_run_pbc_real_toffoli0() {
    TEST("run_pbc real: Toffoli0 produces valid histogram");
    int shots = 500;
    auto result = run_pbc(TOY3_DIR, "Toffoli0", "MSI_sv", "Comp_sv", "Res_sv",
                          shots, 0, /*dummy=*/false, 1, /*seed=*/22222);

    int total = 0;
    for (const auto& [key, val] : result.histogram) {
        assert(key.size() == 3);
        total += val;
    }
    assert(total == shots);

    namespace fs = std::filesystem;
    fs::remove_all(TOY3_DIR + "output");
    fs::remove(TOY3_DIR + "MSI_sv.qasm");
    PASS();
}

void test_run_pbc_real_deterministic_seed() {
    TEST("run_pbc real: same seed gives same histogram");
    auto r1 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_sv", "C1", "R1",
                       200, 0, false, -1, 33333);
    auto r2 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_sv", "C2", "R2",
                       200, 0, false, -1, 33333);
    assert(r1.histogram == r2.histogram);

    namespace fs = std::filesystem;
    fs::remove_all(TOY1_DIR + "output");
    fs::remove(TOY1_DIR + "MSI_sv.qasm");
    PASS();
}

// ---------- Main ----------

int main() {
    std::cout << "=== Statevector simulator tests ===" << std::endl;

    // Basic gate tests
    test_init_zero();
    test_hadamard();
    test_hadamard_involution();
    test_t_gate();
    test_s_gate();
    test_s_squared_is_z();
    test_cx_bell();

    // Measurement tests
    test_measure_deterministic_0();
    test_measure_deterministic_1();
    test_measure_statistics();
    test_magic_state_prep();
    test_prob0();
    test_reset();

    // qu_computing tests
    test_qu_computing_single_qubit_z();
    test_qu_computing_single_qubit_x();
    test_qu_computing_sign_flip();
    test_qu_computing_multi_qubit();
    test_qu_computing_subsequent_call();

    // run_pbc with real simulation
    test_run_pbc_real_toy1();
    test_run_pbc_real_toy2();
    test_run_pbc_real_toffoli0();
    test_run_pbc_real_deterministic_seed();

    std::cout << "\n" << tests_passed << "/" << tests_run
              << " tests passed." << std::endl;
    return (tests_passed == tests_run) ? 0 : 1;
}
