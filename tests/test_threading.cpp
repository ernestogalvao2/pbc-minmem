// test_threading.cpp — verify multi-threaded shots produce identical results
// to single-threaded runs (determinism) and actually use multiple threads.
// [OPT FORK]

#include "../src/pbc_compiler.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <thread>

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

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_threading");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_threading");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_threading");

// ---------- Task 1: run_pbc determinism across thread counts ----------

void test_run_pbc_threads_determinism_toy1() {
    TEST("run_pbc Toy1: 1 thread == 2 threads == 4 threads (seed=42, 256 shots)");
    unsigned seed = 42;
    int shots = 256;

    auto r1 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_t1", "R_t1",
                       shots, 0, true, -1, seed, 1);
    auto r2 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_t2", "R_t2",
                       shots, 0, true, -1, seed, 2);
    auto r4 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_t4", "R_t4",
                       shots, 0, true, -1, seed, 4);

    assert(r1.histogram == r2.histogram);
    assert(r1.histogram == r4.histogram);
    // Resource averages should also match.
    assert(std::abs(r1.compiled_depth - r2.compiled_depth) < 1e-9);
    assert(std::abs(r1.compiled_depth - r4.compiled_depth) < 1e-9);
    PASS();
}

void test_run_pbc_threads_determinism_toy2() {
    TEST("run_pbc Toy2: 1 thread == 4 threads (seed=123, 512 shots)");
    unsigned seed = 123;
    int shots = 512;

    auto r1 = run_pbc(TOY2_DIR, "Toy2-input", "MSI_cpp", "C_t1", "R_t1",
                       shots, 0, true, -1, seed, 1);
    auto r4 = run_pbc(TOY2_DIR, "Toy2-input", "MSI_cpp", "C_t4", "R_t4",
                       shots, 0, true, -1, seed, 4);

    assert(r1.histogram == r4.histogram);
    PASS();
}

void test_run_pbc_threads_determinism_toffoli() {
    TEST("run_pbc Toffoli0: 1 thread == 8 threads (seed=7, 128 shots)");
    unsigned seed = 7;
    int shots = 128;

    auto r1 = run_pbc(TOY3_DIR, "Toffoli0", "MSI_cpp", "C_t1", "R_t1",
                       shots, 0, true, -1, seed, 1);
    auto r8 = run_pbc(TOY3_DIR, "Toffoli0", "MSI_cpp", "C_t8", "R_t8",
                       shots, 0, true, -1, seed, 8);

    assert(r1.histogram == r8.histogram);
    PASS();
}

void test_run_pbc_threads_statevector() {
    TEST("run_pbc Toy1 statevector: 1 thread == 4 threads (seed=99, 256 shots)");
    unsigned seed = 99;
    int shots = 256;

    auto r1 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_sv1", "R_sv1",
                       shots, 0, false, -1, seed, 1);
    auto r4 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_sv4", "R_sv4",
                       shots, 0, false, -1, seed, 4);

    assert(r1.histogram == r4.histogram);
    PASS();
}

void test_run_pbc_threads_with_paths() {
    TEST("run_pbc Toy1: paths_to_file output identical with threads");
    unsigned seed = 42;
    int shots = 16;
    int paths = 4;

    // Just verify it doesn't crash and produces same histogram.
    auto r1 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_p1", "R_p1",
                       shots, paths, true, -1, seed, 1);
    auto r4 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_p4", "R_p4",
                       shots, paths, true, -1, seed, 4);

    assert(r1.histogram == r4.histogram);
    PASS();
}

// ---------- Task 2: hybrid_pbc determinism across thread counts ----------

void test_hybrid_pbc_threads_determinism() {
    TEST("hybrid_pbc Toy2 vq=1: 1 thread == 4 threads (seed=55)");
    unsigned seed = 55;

    auto r1 = hybrid_pbc(TOY2_DIR, "Toy2-input-hybrid", "MSI_cpp", "Rh_t1",
                          -1, 1, 0.1, 0.99, seed, 1);
    auto r4 = hybrid_pbc(TOY2_DIR, "Toy2-input-hybrid", "MSI_cpp", "Rh_t4",
                          -1, 1, 0.1, 0.99, seed, 4);

    assert(r1.nr_samples == r4.nr_samples);
    assert(std::abs(r1.probability - r4.probability) < 1e-12);
    // Check all individual ξ values match.
    for (int i = 0; i < r1.nr_samples; ++i)
        assert(std::abs(r1.results[i] - r4.results[i]) < 1e-12);
    PASS();
}

void test_hybrid_pbc_threads_toffoli() {
    TEST("hybrid_pbc Toffoli0 vq=1: 1 thread == 2 threads (seed=77)");
    unsigned seed = 77;

    auto r1 = hybrid_pbc(TOY3_DIR, "Toffoli0-hybrid", "MSI_cpp", "Rh_tf1",
                          -1, 1, 0.1, 0.99, seed, 1);
    auto r2 = hybrid_pbc(TOY3_DIR, "Toffoli0-hybrid", "MSI_cpp", "Rh_tf2",
                          -1, 1, 0.1, 0.99, seed, 2);

    assert(r1.nr_samples == r2.nr_samples);
    assert(std::abs(r1.probability - r2.probability) < 1e-12);
    PASS();
}

// ---------- Speedup sanity check ----------

void test_threading_speedup() {
    TEST("run_pbc Toffoli0: 4 threads faster than 1 thread (2048 shots, dummy)");
    unsigned seed = 42;
    int shots = 2048;

    auto t0 = std::chrono::steady_clock::now();
    run_pbc(TOY3_DIR, "Toffoli0", "MSI_cpp", "C_sp1", "R_sp1",
            shots, 0, true, -1, seed, 1);
    auto t1 = std::chrono::steady_clock::now();
    run_pbc(TOY3_DIR, "Toffoli0", "MSI_cpp", "C_sp4", "R_sp4",
            shots, 0, true, -1, seed, 4);
    auto t2 = std::chrono::steady_clock::now();

    double time_1t = std::chrono::duration<double>(t1 - t0).count();
    double time_4t = std::chrono::duration<double>(t2 - t1).count();

    std::cout << "(1t=" << time_1t << "s, 4t=" << time_4t << "s, "
              << "speedup=" << time_1t / time_4t << "x) ";

    // On any multi-core machine, 4 threads should be faster.
    // We use a conservative threshold: at least 1.2x speedup.
    // On single-core CI, we still pass — just skip the assertion.
    int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (hw_threads >= 4) {
        assert(time_4t < time_1t * 0.85);  // at least ~1.2x speedup
    } else {
        std::cout << "[skipped speedup check: only " << hw_threads << " hw threads] ";
    }
    PASS();
}

// ---------- Edge cases ----------

void test_threads_more_than_shots() {
    TEST("run_pbc: num_threads > shots handled gracefully");
    auto r = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_edge", "R_edge",
                      4, 0, true, -1, 42, 16);  // 4 shots, 16 threads
    int total = 0;
    for (const auto& [k, v] : r.histogram) total += v;
    assert(total == 4);
    PASS();
}

void test_threads_one_shot() {
    TEST("run_pbc: 1 shot with multiple threads");
    auto r1 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_1s1", "R_1s1",
                       1, 0, true, -1, 42, 1);
    auto r4 = run_pbc(TOY1_DIR, "Toy1-input", "MSI_cpp", "C_1s4", "R_1s4",
                       1, 0, true, -1, 42, 4);
    assert(r1.histogram == r4.histogram);
    PASS();
}

// ---------- main ----------

int main() {
    std::cout << "\n=== Threading tests ===\n\n";
    std::cout << "Hardware concurrency: "
              << std::thread::hardware_concurrency() << " threads\n\n";

    std::cout << "--- Task 1 (run_pbc) determinism ---\n";
    test_run_pbc_threads_determinism_toy1();
    test_run_pbc_threads_determinism_toy2();
    test_run_pbc_threads_determinism_toffoli();
    test_run_pbc_threads_statevector();
    test_run_pbc_threads_with_paths();

    std::cout << "\n--- Task 2 (hybrid_pbc) determinism ---\n";
    test_hybrid_pbc_threads_determinism();
    test_hybrid_pbc_threads_toffoli();

    std::cout << "\n--- Speedup ---\n";
    test_threading_speedup();

    std::cout << "\n--- Edge cases ---\n";
    test_threads_more_than_shots();
    test_threads_one_shot();

    std::cout << "\n" << tests_passed << "/" << tests_run << " tests passed.\n";
    return (tests_passed == tests_run) ? 0 : 1;
}
