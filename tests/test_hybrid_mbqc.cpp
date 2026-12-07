// test_hybrid_mbqc.cpp — tests for hybrid_pbc_mbqc (Task 2 MBQC pipeline).
//
// Tests:
//   1. hybrid_pbc_mbqc runs to completion on Toy2-hybrid vq=1.
//   2. Same seed → same ξ vector (determinism).
//   3. Same ξ values as hybrid_pbc for the same seed (cross-validation).
//   4. hybrid_pbc_mbqc on Toffoli0-hybrid vq=1 runs to completion.
//   5. Toffoli0 vq=2 runs to completion.
//   6. Hoeffding sample count matches (same formula as hybrid_pbc).
//   7. Multi-thread gives same result as single-thread (determinism under threads).

#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

static int test_count = 0;
static int pass_count = 0;

#define TEST(name)                                                        \
    do {                                                                  \
        ++test_count;                                                     \
        std::cout << "  " << name << "... " << std::flush;               \
    } while (0)
#define OK()                                                              \
    do {                                                                  \
        ++pass_count;                                                     \
        std::cout << "OK" << std::endl;                                   \
    } while (0)

static const std::string TOY2_DIR  = isolated_dir("circuits/ToyExample2/", "test_hybrid_mbqc");
static const std::string TOY3_DIR  = isolated_dir("circuits/ToyExample3/", "test_hybrid_mbqc");

// Helper: copy qasm file to tmp_dir and return the tmp_dir path.
static std::string setup_tmp(const std::string& src_dir,
                              const std::string& circuit,
                              const std::string& tag) {
    namespace fs = std::filesystem;
    std::string tmp = "test_hmbqc_" + tag + "/";
    fs::create_directories(tmp);
    fs::copy_file(src_dir + circuit + ".qasm",
                  tmp  + circuit + ".qasm",
                  fs::copy_options::overwrite_existing);
    return tmp;
}

// ==========================================================================
// Test 1: runs to completion on Toy2-hybrid vq=1
// ==========================================================================

static void test_toy2_runs() {
    TEST("hybrid_pbc_mbqc: Toy2-hybrid vq=1 runs to completion");

    auto tmp = setup_tmp(TOY2_DIR, "Toy2-input-hybrid", "t1");

    auto result = hybrid_pbc_mbqc(
        tmp, "Toy2-input-hybrid", "MSI-mbqc", "Res-mbqc",
        /*greedy_order=*/-1, /*vq=*/1,
        /*precision=*/0.5, /*confidence=*/0.90, /*seed=*/12345);

    assert(result.nr_samples > 0);
    assert(static_cast<int>(result.results.size()) == result.nr_samples);
    assert(result.l1_norm > 0.0);
    assert(result.probability >= -0.5 && result.probability <= 1.5);
    assert(std::filesystem::exists(tmp + "output/Res-mbqc--results.txt"));
    assert(std::filesystem::exists(tmp + "output/Res-mbqc.txt"));

    std::filesystem::remove_all(tmp);
    OK();
}

// ==========================================================================
// Test 2: determinism — same seed → same ξ vector
// ==========================================================================

static void test_determinism() {
    TEST("hybrid_pbc_mbqc: same seed gives identical ξ vectors");

    auto tmp = setup_tmp(TOY2_DIR, "Toy2-input-hybrid", "t2");

    auto r1 = hybrid_pbc_mbqc(tmp, "Toy2-input-hybrid", "MSI1", "Res1",
                               -1, 1, 0.5, 0.90, 99);
    auto r2 = hybrid_pbc_mbqc(tmp, "Toy2-input-hybrid", "MSI2", "Res2",
                               -1, 1, 0.5, 0.90, 99);

    assert(r1.results.size() == r2.results.size());
    for (size_t i = 0; i < r1.results.size(); ++i)
        assert(r1.results[i] == r2.results[i]);
    assert(r1.probability == r2.probability);

    std::filesystem::remove_all(tmp);
    OK();
}

// ==========================================================================
// Test 3: cross-validation — same ξ values as hybrid_pbc for same seed
// ==========================================================================

static void test_cross_validation_toy2() {
    TEST("hybrid_pbc_mbqc vs hybrid_pbc: Toy2-hybrid vq=1 identical ξ vectors");

    auto tmp = setup_tmp(TOY2_DIR, "Toy2-input-hybrid", "t3");

    constexpr unsigned SEED = 777;

    auto ref  = hybrid_pbc(     tmp, "Toy2-input-hybrid", "MSI-ref",  "Res-ref",
                                -1, 1, 0.5, 0.90, SEED);
    auto mbqc = hybrid_pbc_mbqc(tmp, "Toy2-input-hybrid", "MSI-mbqc", "Res-mbqc",
                                -1, 1, 0.5, 0.90, SEED);

    assert(ref.nr_samples  == mbqc.nr_samples);
    assert(ref.results.size() == mbqc.results.size());
    for (size_t i = 0; i < ref.results.size(); ++i)
        assert(ref.results[i] == mbqc.results[i]);
    assert(ref.probability == mbqc.probability);

    std::filesystem::remove_all(tmp);
    OK();
}

// ==========================================================================
// Test 4: Toffoli0-hybrid vq=1
// ==========================================================================

static void test_toffoli_vq1() {
    TEST("hybrid_pbc_mbqc: Toffoli0-hybrid vq=1 runs and produces valid probability");

    auto tmp = setup_tmp(TOY3_DIR, "Toffoli0-hybrid", "t4");

    auto result = hybrid_pbc_mbqc(
        tmp, "Toffoli0-hybrid", "MSI-mbqc", "Res-mbqc",
        /*greedy_order=*/1, /*vq=*/1,
        /*precision=*/0.5, /*confidence=*/0.90, /*seed=*/42);

    assert(result.nr_samples > 0);
    assert(result.probability >= -0.5 && result.probability <= 1.5);

    std::filesystem::remove_all(tmp);
    OK();
}

// ==========================================================================
// Test 5: Toffoli0-hybrid vq=2
// ==========================================================================

static void test_toffoli_vq2() {
    TEST("hybrid_pbc_mbqc: Toffoli0-hybrid vq=2 runs and produces valid probability");

    auto tmp = setup_tmp(TOY3_DIR, "Toffoli0-hybrid", "t5");

    auto result = hybrid_pbc_mbqc(
        tmp, "Toffoli0-hybrid", "MSI-mbqc", "Res-mbqc",
        /*greedy_order=*/1, /*vq=*/2,
        /*precision=*/0.5, /*confidence=*/0.90, /*seed=*/123);

    assert(result.nr_samples > 0);
    assert(result.probability >= -0.5 && result.probability <= 1.5);

    std::filesystem::remove_all(tmp);
    OK();
}

// ==========================================================================
// Test 6: Hoeffding sample count matches hybrid_pbc
// ==========================================================================

static void test_sample_count() {
    TEST("hybrid_pbc_mbqc: Hoeffding sample count matches hybrid_pbc");

    auto tmp = setup_tmp(TOY2_DIR, "Toy2-input-hybrid", "t6");

    auto ref  = hybrid_pbc(     tmp, "Toy2-input-hybrid", "MSI-ref",  "Res-ref",
                                -1, 1, 0.1, 0.99, 1);
    auto mbqc = hybrid_pbc_mbqc(tmp, "Toy2-input-hybrid", "MSI-mbqc", "Res-mbqc",
                                -1, 1, 0.1, 0.99, 1);

    assert(ref.nr_samples == mbqc.nr_samples);

    std::filesystem::remove_all(tmp);
    OK();
}

// ==========================================================================
// Test 7: multi-thread determinism
// ==========================================================================

static void test_multithread_determinism() {
    TEST("hybrid_pbc_mbqc: 4-thread result matches single-thread for same seed");

    auto tmp = setup_tmp(TOY3_DIR, "Toffoli0-hybrid", "t7");

    constexpr unsigned SEED = 555;

    auto r1 = hybrid_pbc_mbqc(tmp, "Toffoli0-hybrid", "MSI1", "Res1",
                               1, 1, 0.5, 0.90, SEED, /*threads=*/1);
    auto r4 = hybrid_pbc_mbqc(tmp, "Toffoli0-hybrid", "MSI4", "Res4",
                               1, 1, 0.5, 0.90, SEED, /*threads=*/4);

    assert(r1.results.size() == r4.results.size());
    for (size_t i = 0; i < r1.results.size(); ++i)
        assert(r1.results[i] == r4.results[i]);

    std::filesystem::remove_all(tmp);
    OK();
}

// ==========================================================================

int main() {
    std::cout << "\n=== hybrid_pbc_mbqc tests ===\n\n";

    test_toy2_runs();
    test_determinism();
    test_cross_validation_toy2();
    test_toffoli_vq1();
    test_toffoli_vq2();
    test_sample_count();
    test_multithread_determinism();

    std::cout << "\n" << pass_count << "/" << test_count
              << " tests passed." << std::endl;
    return (pass_count == test_count) ? 0 : 1;
}
