// test_session6.cpp — Session 6 tests:
//   1. Multi-ISA SIMD & cache-blocked fused statevector kernels vs scalar reference
//      (including intra-shot parallel sv_threads = 1 vs 4 across all mask shapes).
//   2. Dynamic work-stealing determinism across thread counts (multi-shot & 1-shot wide).
// Note: the experimental online MPS backend tests live in backends/mps/ (`make test_mps_backend`).

#include "../src/pbc_compiler.h"
#include "../src/reference_backend.h"
#include "../src/statevector.h"

#include <cassert>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int tests_run = 0;
int tests_passed = 0;

void pass(const char* name) {
    ++tests_passed;
    std::cout << "  " << name << "... OK\n";
}

using Complex = Statevector::Complex;

std::vector<Complex> random_state(int n, std::mt19937& rng) {
    const size_t dim = size_t(1) << n;
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Complex> v(dim);
    double nsq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double r = nd(rng), im = nd(rng);
        v[i] = {r, im};
        nsq += r * r + im * im;
    }
    const double inv = 1.0 / std::sqrt(nsq);
    for (size_t i = 0; i < dim; ++i) v[i] *= inv;
    return v;
}

double max_diff(const std::vector<Complex>& a, const std::vector<Complex>& b) {
    assert(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

void scalar_h_hs(std::vector<Complex>& a, uint64_t x_mask, uint64_t y_mask) {
    constexpr double S2 = 0.7071067811865475;
    const size_t d = a.size();
    uint64_t m = x_mask | y_mask;
    while (m) {
        const int q = __builtin_ctzll(m);
        m &= m - 1ULL;
        const bool is_hs = ((y_mask >> q) & 1ULL) != 0;
        const size_t step = size_t(1) << q;
        const size_t stride = step << 1;
        for (size_t base = 0; base < d; base += stride) {
            for (size_t j = 0; j < step; ++j) {
                const Complex u = a[base + j];
                Complex v = a[base + j + step];
                if (is_hs) v = Complex(-v.imag(), v.real());
                a[base + j] = (u + v) * S2;
                a[base + j + step] = (u - v) * S2;
            }
        }
    }
}

double scalar_prob0(const std::vector<Complex>& a, int k, uint64_t other_mask) {
    const uint64_t S = other_mask | (uint64_t(1) << k);
    double p = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if ((__builtin_parityll(static_cast<uint64_t>(i) & S)) == 0)
            p += std::norm(a[i]);
    }
    return p;
}

std::vector<Complex> scalar_shrink(const std::vector<Complex>& a, int k, uint64_t other_mask,
                                   uint64_t bit, double inv) {
    const size_t d = a.size();
    const size_t step = size_t(1) << k;
    const size_t stride = step << 1;
    std::vector<Complex> out(d / 2);
    size_t idx = 0;
    for (size_t base = 0; base < d; base += stride) {
        for (size_t j = 0; j < step; ++j) {
            const uint64_t par = bit ^ static_cast<uint64_t>(
                __builtin_parityll(static_cast<uint64_t>(base + j) & other_mask));
            out[idx++] = a[(base + j) | (static_cast<size_t>(par) << k)] * inv;
        }
    }
    return out;
}

void test_simd_fused_kernels() {
    ++tests_run;
    std::cout << "  SIMD ISA detected: " << sv_simd_isa_name() << "\n";
    std::mt19937 rng(12345);

    // 1a. Statevector basic gates & prob0 vs scalar reference.
    {
        const int n = 12;
        auto base = random_state(n, rng);
        Statevector sv(base);
        for (int q : {0, 3, 9, 10, 11}) {
            sv.h(q);  scalar_h_hs(base, uint64_t(1) << q, 0);
            sv.hs(q); scalar_h_hs(base, 0, uint64_t(1) << q);
            assert(max_diff(sv.amps, base) < 1e-12);
        }
        const Complex tph{0.7071067811865475, 0.7071067811865475};
        const Complex tdph{0.7071067811865475, -0.7071067811865475};
        sv.t(2); sv.tdg(10); sv.s(11);
        for (size_t i = 0; i < base.size(); ++i) {
            if ((i >> 2) & 1) base[i] *= tph;
            if ((i >> 10) & 1) base[i] *= tdph;
            if ((i >> 11) & 1) base[i] = {-base[i].imag(), base[i].real()};
        }
        assert(max_diff(sv.amps, base) < 1e-12);
        for (int q : {0, 5, 11}) {
            assert(std::abs(sv.prob0(q) - scalar_prob0(base, q, 0)) < 1e-12);
        }
    }

    // 1b. sv_apply_h_hs_masks across low, 1/2/3 high bits, and multi-thread.
    for (int n : {1, 2, 4, 8, 10, 11, 12, 14}) {
        const uint64_t all = (uint64_t(1) << n) - 1ULL;
        const std::vector<std::pair<uint64_t, uint64_t>> masks = {
            {all, 0},
            {0, all},
            {all & 0x5555ULL, all & 0xAAAAULL},
            {(n >= 12 ? ((1ULL << 10) | (1ULL << 11) | 0x5ULL) : (1ULL << (n - 1))),
             (n >= 11 ? (1ULL << 10) : 0ULL)},
            {(n >= 14 ? ((1ULL << 10) | (1ULL << 12)) : 1ULL),
             (n >= 14 ? ((1ULL << 11) | (1ULL << 13) | 0x2ULL) : 0ULL)},
        };
        for (const auto& [xm_raw, ym_raw] : masks) {
            const uint64_t xm = xm_raw & all;
            const uint64_t ym = (ym_raw & all) & ~xm;
            auto ref = random_state(n, rng);
            auto v1 = ref;
            auto v4 = ref;
            scalar_h_hs(ref, xm, ym);
            sv_apply_h_hs_masks(v1.data(), v1.size(), xm, ym, 1);
            sv_apply_h_hs_masks(v4.data(), v4.size(), xm, ym, 4);
            assert(max_diff(v1, ref) < 1e-12);
            assert(max_diff(v4, ref) < 1e-12);
        }
    }

    // 1c. sv_fused_prob0 & sv_fused_shrink across all mask shapes (b0 = 0,1,2,3, zero, k=0,mid,W-1).
    for (int n : {1, 4, 10, 12, 14}) {
        auto state = random_state(n, rng);
        const std::vector<int> ks = (n == 1) ? std::vector<int>{0}
                                             : std::vector<int>{0, n / 2, n - 1};
        const uint64_t all = (uint64_t(1) << n) - 1ULL;
        const std::vector<uint64_t> oms = {
            0ULL,
            (1ULL << (n - 1)),        // other_lo == 0 when k < n-1
            1ULL,                      // b0 == 0
            2ULL,                      // b0 == 1
            4ULL | (1ULL << (n - 1)),  // b0 == 2
            8ULL | 16ULL,              // b0 == 3
            all,
        };
        for (int k : ks) {
            for (uint64_t om_raw : oms) {
                const uint64_t om = (om_raw & all) & ~(uint64_t(1) << k);
                const double p_ref = scalar_prob0(state, k, om);
                const double p1 = sv_fused_prob0(state.data(), state.size(), k, om, 1);
                const double p4 = sv_fused_prob0(state.data(), state.size(), k, om, 4);
                assert(std::abs(p1 - p_ref) < 1e-12);
                assert(std::abs(p4 - p_ref) < 1e-12);
                for (uint64_t bit : {0ULL, 1ULL}) {
                    const double w = bit ? (1.0 - p_ref) : p_ref;
                    if (w < 1e-9) continue;
                    const double inv = 1.0 / std::sqrt(w);
                    auto ref_s = scalar_shrink(state, k, om, bit, inv);
                    std::vector<Complex> s1(state.size() / 2), s4(state.size() / 2);
                    sv_fused_shrink(state.data(), state.size(), k, om, bit, inv, s1.data(), 1);
                    sv_fused_shrink(state.data(), state.size(), k, om, bit, inv, s4.data(), 4);
                    assert(max_diff(s1, ref_s) < 1e-12);
                    assert(max_diff(s4, ref_s) < 1e-12);
                }
            }
        }
    }

    // 1d. sv_tensor_magic_block (sizes 2, 4, 8) with sv_threads = 1 vs 4.
    {
        auto src = random_state(12, rng);
        for (size_t bdim : {size_t(2), size_t(4), size_t(8)}) {
            std::vector<Complex> blk(bdim);
            for (size_t b = 0; b < bdim; ++b) blk[b] = {0.2 * (b + 1), -0.1 * b};
            std::vector<Complex> d1(src.size() * bdim), d4(src.size() * bdim);
            sv_tensor_magic_block(src.data(), src.size(), blk.data(), bdim, d1.data(), 1);
            sv_tensor_magic_block(src.data(), src.size(), blk.data(), bdim, d4.data(), 4);
            assert(max_diff(d1, d4) < 1e-13);
            for (size_t b = 0; b < bdim; ++b) {
                for (size_t i = 0; i < 64; ++i) {
                    assert(std::abs(d1[b * src.size() + i] - src[i] * blk[b]) < 1e-13);
                }
            }
        }
    }

    // 1e. Deferred-top primitives: sv_parity0_prob, sv_apply_parity_diag_inplace,
    //     sv_apply_low_h_hs_and_parity0 across all lo2 cases (0,1,2,3) and 1T/4T.
    {
        for (int n : {1, 4, 10, 12, 14}) {
            auto st = random_state(n, rng);
            const uint64_t all = (uint64_t(1) << n) - 1ULL;
            const std::vector<uint64_t> masks = {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 8ULL | (1ULL << (n - 1)), all};
            const Complex c0{0.8, 0.3}, c1{-0.4, 0.7};
            for (uint64_t mr : masks) {
                const uint64_t m = mr & all;
                double p_ref = 0.0;
                auto d_ref = st;
                for (size_t i = 0; i < st.size(); ++i) {
                    const int par = __builtin_parityll(static_cast<uint64_t>(i) & m);
                    if (par == 0) p_ref += std::norm(st[i]);
                    d_ref[i] *= (par == 0 ? c0 : c1);
                }
                assert(std::abs(sv_parity0_prob(st.data(), st.size(), m, 1) - p_ref) < 1e-12);
                assert(std::abs(sv_parity0_prob(st.data(), st.size(), m, 4) - p_ref) < 1e-12);
                auto d1 = st, d4 = st;
                sv_apply_parity_diag_inplace(d1.data(), d1.size(), m, c0, c1, 1);
                sv_apply_parity_diag_inplace(d4.data(), d4.size(), m, c0, c1, 4);
                assert(max_diff(d1, d_ref) < 1e-12);
                assert(max_diff(d4, d_ref) < 1e-12);

                const uint64_t lx = 0x55ULL & all;
                const uint64_t ly = 0x22ULL & all & ~lx;
                auto h_ref = st, h1 = st, h4 = st;
                scalar_h_hs(h_ref, lx, ly);
                double e_ref = 0.0;
                for (size_t i = 0; i < h_ref.size(); ++i)
                    if (__builtin_parityll(static_cast<uint64_t>(i) & m) == 0) e_ref += std::norm(h_ref[i]);
                const double e1 = sv_apply_low_h_hs_and_parity0(h1.data(), h1.size(), lx, ly, m, 1);
                const double e4 = sv_apply_low_h_hs_and_parity0(h4.data(), h4.size(), lx, ly, m, 4);
                assert(std::abs(e1 - e_ref) < 1e-12);
                assert(std::abs(e4 - e_ref) < 1e-12);
                assert(max_diff(h1, h_ref) < 1e-12);
                assert(max_diff(h4, h_ref) < 1e-12);
            }
        }
    }

    pass("SIMD & cache-blocked fused kernels (NEON/AVX2/scalar, L2, lo2, deferred-top, 1T/4T)");
}

void test_work_stealing_determinism() {
    ++tests_run;
    namespace fs = std::filesystem;
    const std::string scratch = "/tmp/pbc_s6_ws_" + std::to_string(getpid());
    fs::create_directories(scratch);

    // Wide 17q circuit exercising intra-shot parallelism on 1 shot + multi-shot work-stealing.
    std::string qasm = "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[17];\ncreg c[17];\n";
    for (int q = 0; q < 17; ++q) qasm += "h q[" + std::to_string(q) + "];\n";
    for (int q = 0; q < 17; ++q) qasm += "t q[" + std::to_string(q) + "];\n";
    for (int q = 0; q + 1 < 17; ++q)
        qasm += "cx q[" + std::to_string(q) + "],q[" + std::to_string(q + 1) + "];\n";
    for (int q = 0; q < 17; ++q) qasm += "h q[" + std::to_string(q) + "];\n";
    for (int q = 0; q < 17; ++q) qasm += "t q[" + std::to_string(q) + "];\n";
    for (int q = 0; q < 17; ++q) qasm += "h q[" + std::to_string(q) + "];\n";
    for (int q = 0; q < 17; ++q)
        qasm += "measure q[" + std::to_string(q) + "] -> c[" + std::to_string(q) + "];\n";
    {
        std::ofstream f(scratch + "/wide17.qasm");
        f << qasm;
    }

    QuCirc::group_mode_default() = 0;
    pivot_policy_default() = PivotPolicy::Newest;
    auto r1 = run_pbc_mbqc(scratch + "/", "wide17", "M1", "C1", "R1",
                           1, 0, false, -1, 19u, 1, false, 20, SvMode::Compressed);
    auto r4 = run_pbc_mbqc(scratch + "/", "wide17", "M4", "C4", "R4",
                           1, 0, false, -1, 19u, 4, false, 20, SvMode::Compressed);
    auto r8 = run_pbc_mbqc(scratch + "/", "wide17", "M8", "C8", "R8",
                           1, 0, false, -1, 19u, 8, false, 20, SvMode::Compressed);
    assert(r1.histogram == r4.histogram);
    assert(r1.histogram == r8.histogram);
    {
        ReferenceBackend ref;
        auto rref = run_pbc_mbqc_prebuilt(scratch + "/", "wide17", "Mref", "Cref", "Rref",
                                          1, 0, false, -1, 19u, 1, false, 20, SvMode::Compressed,
                                          nullptr, &ref);
        assert(r1.histogram == rref.histogram);
    }

    // Multi-shot determinism (1, 2, 4, 8 threads) on smaller circuit.
    std::string q2 =
        "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[4];\ncreg c[4];\n"
        "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
        "cx q[0],q[1];\ncx q[2],q[3];\n"
        "t q[0];\nt q[1];\ntdg q[2];\nt q[3];\n"
        "h q[0];\nh q[2];\ncx q[1],q[2];\n"
        "cs q[0],q[2];\nccz q[1],q[2],q[3];\n"
        "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\nmeasure q[3] -> c[3];\n";
    {
        std::ofstream f(scratch + "/multi4.qasm");
        f << q2;
    }
    auto m1 = run_pbc_mbqc(scratch + "/", "multi4", "Mm1", "Cm1", "Rm1",
                           128, 0, false, -1, 77u, 1, false, 20, SvMode::Compressed);
    for (int nt : {2, 4, 8}) {
        auto mt = run_pbc_mbqc(scratch + "/", "multi4", "Mmt", "Cmt", "Rmt",
                               128, 0, false, -1, 77u, nt, false, 20, SvMode::Compressed);
        assert(m1.histogram == mt.histogram);
    }

    std::error_code ec;
    fs::remove_all(scratch, ec);
    pass("Dynamic work-stealing & intra-shot thread determinism (1/2/4/8T)");
}

}  // namespace

int main() {
    std::cout << "=== Session 6 Tests ===\n";
    test_simd_fused_kernels();
    test_work_stealing_determinism();
    std::cout << "Passed " << tests_passed << "/" << tests_run << " Session 6 test groups.\n";
    return (tests_passed == tests_run) ? 0 : 1;
}
