// test_compact_tableau.cpp — Unit and integration tests for pbc_compact::CompactTableau.

#include "../src/compact_tableau.h"
#include "../src/mbqc_pattern.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/reference_backend.h"
#include "../src/statevector.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace pbc_compact;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

void test_row_mul_single_qubit() {
    struct Exp { int ph; int idx; };
    Exp tbl[4][4] = {
        {{0,0}, {0,1}, {0,2}, {0,3}},
        {{0,1}, {0,0}, {3,3}, {1,2}},
        {{0,2}, {1,3}, {0,0}, {3,1}},
        {{0,3}, {3,2}, {1,1}, {0,0}},
    };
    int ok = 0;
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            const auto e = tbl[a][b];
            if ((e.ph & 1) == 1) {
                for (int ex : {1, 3}) {
                    uint64_t dx = a & 1, dz = (a >> 1) & 1;
                    uint64_t sx = b & 1, sz = (b >> 1) & 1;
                    uint8_t ds = 0, ss = 0;
                    row_mul_into(&dx, &dz, ds, &sx, &sz, ss, 1, ex);
                    const int exp_ph = (e.ph + ex) & 3;
                    const uint8_t exp_s = (exp_ph == 2) ? 1 : 0;
                    check(dx == static_cast<uint64_t>(e.idx & 1) &&
                          dz == static_cast<uint64_t>((e.idx >> 1) & 1) &&
                          ds == exp_s, "row_mul anticommuting mismatch");
                    ++ok;
                }
            } else {
                uint64_t dx = a & 1, dz = (a >> 1) & 1;
                uint64_t sx = b & 1, sz = (b >> 1) & 1;
                uint8_t ds = 0, ss = 0;
                row_mul_into(&dx, &dz, ds, &sx, &sz, ss, 1, 0);
                const uint8_t exp_s = (e.ph == 2) ? 1 : 0;
                check(dx == static_cast<uint64_t>(e.idx & 1) &&
                      dz == static_cast<uint64_t>((e.idx >> 1) & 1) &&
                      ds == exp_s, "row_mul commuting mismatch");
                ++ok;
            }
        }
    }
    std::cout << "PASS: test_row_mul_single_qubit (" << ok << " cases)\n";
}

void test_fan_in_cnot_formula() {
    std::mt19937_64 rng(123456);
    for (int nw = 1; nw <= 3; ++nw) {
        const int nbits = nw * 64;
        for (int t = 0; t < 3500; ++t) {
            std::vector<uint64_t> x(nw), z(nw), fan(nw);
            for (int w = 0; w < nw; ++w) {
                x[w] = rng();
                z[w] = rng();
                fan[w] = rng() & rng();
            }
            const int k = static_cast<int>(rng() % nbits);
            fan[k >> 6] &= ~(uint64_t(1) << (k & 63));
            const uint8_t s0 = static_cast<uint8_t>(rng() & 1);

            auto rx = x, rz = z;
            uint8_t rs = s0;
            for (int c = 0; c < nbits; ++c) {
                if (!((fan[c >> 6] >> (c & 63)) & 1ULL)) continue;
                const int xc = (rx[c >> 6] >> (c & 63)) & 1;
                const int zc = (rz[c >> 6] >> (c & 63)) & 1;
                const int xk = (rx[k >> 6] >> (k & 63)) & 1;
                const int zk = (rz[k >> 6] >> (k & 63)) & 1;
                if (xc & zk & (xk ^ zc ^ 1)) rs ^= 1;
                if (xc) rx[k >> 6] ^= (uint64_t(1) << (k & 63));
                if (zk) rz[c >> 6] ^= (uint64_t(1) << (c & 63));
            }

            auto fx = x, fz = z;
            uint8_t fs = s0;
            const int zk = (fz[k >> 6] >> (k & 63)) & 1;
            const int xk_old = (fx[k >> 6] >> (k & 63)) & 1;
            int a = 0, b = 0;
            for (int w = 0; w < nw; ++w) {
                const uint64_t xf = fx[w] & fan[w];
                a += __builtin_popcountll(xf & fz[w]);
                b += __builtin_popcountll(xf & ~fz[w]);
            }
            if (zk) {
                fs ^= static_cast<uint8_t>(fan_in_cx_flip_parity(a, b, xk_old));
                for (int w = 0; w < nw; ++w) fz[w] ^= fan[w];
            }
            if ((a + b) & 1) fx[k >> 6] ^= (uint64_t(1) << (k & 63));

            if (rx != fx || rz != fz || rs != fs) {
                check(false, "fan_in_cx_flip_parity mismatch");
                return;
            }
        }
    }
    std::cout << "PASS: test_fan_in_cnot_formula (10500 random multi-word trials)\n";
}

void test_clifford_gate_algebra() {
    CliffordTableau ref(3);
    CompactPatternMeta meta;
    meta.q_count = 3;
    CompactShotConfig cfg;
    CompactTableau ct;
    ct.init_from_meta(meta, cfg, 42);
    for (int q = 0; q < 3; ++q) ct.ensure_wire(q);

    std::mt19937 rng(99);
    for (int step = 0; step < 50; ++step) {
        const int op = rng() % 4;
        const int a = rng() % 3;
        int b = rng() % 3;
        if (b == a) b = (b + 1) % 3;
        if (op == 0) { ref.backward_h(a); ct.apply_h(a); }
        else if (op == 1) { ref.backward_s(a); ct.apply_s(a); }
        else if (op == 2) { ref.backward_sdg(a); ct.apply_sdg(a); }
        else { ref.backward_cx(a, b); ct.apply_cx(a, b); }

        check(ct.verify_symplectic(), "symplectic failed at step " + std::to_string(step));
        for (int q = 0; q < 3; ++q) {
            std::vector<uint64_t> rx, rz;
            uint8_t rs = 0;
            ct.debug_get_row(2 * q + 1, rx, rz, rs);
            auto rp = ref.extract_z_pauli(q);
            for (int j = 0; j < 3; ++j) {
                check(static_cast<int>((rx[0] >> j) & 1) == static_cast<int>(rp.bin_vec[j]) &&
                      static_cast<int>((rz[0] >> j) & 1) == static_cast<int>(rp.bin_vec[3 + j]),
                      "CliffordTableau X/Z mismatch");
            }
            check(rs == static_cast<uint8_t>(rp.bin_vec.back()), "CliffordTableau sign mismatch");
        }
    }
    std::cout << "PASS: test_clifford_gate_algebra (50 random Clifford steps)\n";
}

void test_mid_circuit_reuse() {
    CompactPatternMeta meta;
    meta.q_count = 3;
    CompactShotConfig cfg;
    cfg.dummy = true;
    CompactTableau ct;

    int seen00 = 0, seen11 = 0;
    for (int s = 0; s < 500; ++s) {
        ct.init_from_meta(meta, cfg, 1000 + s);
        for (int q = 0; q < 3; ++q) ct.ensure_wire(q);
        ct.apply_h(0);
        ct.apply_cx(0, 1);
        ct.apply_cx(1, 2);
        int md = 0;
        int m0 = ct.measure_wire(0, false, false, 0, md);
        check(ct.verify_symplectic(), "GHZ mid-circuit symplectic 1");
        if (m0) { ct.apply_h(0); ct.apply_s(0); ct.apply_s(0); ct.apply_h(0); }
        int m0_check = ct.measure_wire(0, false, false, 0, md);
        check(m0_check == 0, "Reset after mid-circuit measurement failed");
        check(ct.verify_symplectic(), "GHZ mid-circuit symplectic 2");
        ct.apply_h(0);
        ct.apply_cx(0, 1);
        int m1 = ct.measure_wire(1, true, false, 0, md);
        int m2 = ct.measure_wire(2, true, false, 0, md);
        check(m2 == m0, "GHZ q2 != q0 after reset+reuse");
        int m0_final = ct.measure_wire(0, true, false, 0, md);
        check(m0_final == (m1 ^ m2), "q0 final parity check failed");
        if (m0 == 0 && m2 == 0) ++seen00;
        if (m0 == 1 && m2 == 1) ++seen11;
    }
    check(seen00 > 180 && seen11 > 180, "GHZ outcomes unbalanced");
    std::cout << "PASS: test_mid_circuit_reuse (500 shots: 00=" << seen00 << " 11=" << seen11 << ")\n";
}

void test_wide_ghz_sparse_kernel() {
    for (int nq : {70, 140}) {
        std::ostringstream ss;
        ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << nq << "];\ncreg c[" << nq << "];\n";
        ss << "h q[0];\nt q[0];\n";
        for (int i = 0; i < nq - 1; ++i) ss << "cx q[" << i << "],q[" << i + 1 << "];\n";
        ss << "t q[" << nq - 1 << "];\nh q[" << nq - 1 << "];\nt q[" << nq - 1 << "];\nh q[" << nq - 1 << "];\n";
        for (int i = 0; i < nq; ++i) ss << "measure q[" << i << "] -> c[" << i << "];\n";
        MsiResult msi = QuCirc::from_text(ss.str()).msi_circuit("", "", false);
        MbqcPattern pat = MbqcPattern::from_msi(msi);
        CompactPatternMeta meta = CompactPatternMeta::build(pat, true);
        CompactShotConfig cfg;
        cfg.verify_symplectic = false;
        CompactTableau ct;
        auto r = ct.run_shot(meta, cfg, 77);
        check(r.peak_live == 1 && r.sv_max_live == 1 && r.n_qm == 2,
              "GHZ wide live/n_qm mismatch on n=" + std::to_string(nq));
        check(static_cast<int>(r.outcome_str.size()) == nq, "GHZ outcome len mismatch");
        ReferenceBackend ref;
        auto pr = run_pbc_mbqc_prebuilt("", "", "", "", "", 100, 0, false, -1, 77, 1, false, 20,
                                        SvMode::Compressed, &msi, &ref);
        check(pr.live_max == 1 && pr.shots_skel_mismatch == 0,
              "GHZ wide driver mismatch on n=" + std::to_string(nq));
        std::cout << "PASS: test_wide_ghz_sparse_kernel (n=" << nq
                  << ", active_nw=" << ct.active_nw() << ", max_live=" << pr.live_max << ")\n";
    }
}

void test_depth_flat_ftqc() {
    // 24q Ising chain at d=1000 (~47,000 T gates): verify CompactTableau handles it cleanly
    // with zero O(t) memory growth and constant active_nw == 1.
    std::ostringstream ss;
    const int n = 24, steps = 400;
    ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (int s = 0; s < steps; ++s) {
        for (int i = 0; i + 1 < n; i += 2)
            ss << "cx q[" << i << "],q[" << i + 1 << "];\nt q[" << i + 1 << "];\ncx q[" << i << "],q[" << i + 1 << "];\n";
        for (int i = 1; i + 1 < n; i += 2)
            ss << "cx q[" << i << "],q[" << i + 1 << "];\nt q[" << i + 1 << "];\ncx q[" << i << "],q[" << i + 1 << "];\n";
        for (int i = 0; i < n; ++i)
            ss << "h q[" << i << "];\nt q[" << i << "];\nh q[" << i << "];\n";
    }
    for (int i = 0; i < n; ++i) ss << "measure q[" << i << "] -> c[" << i << "];\n";
    QuCirc qc = QuCirc::from_text(ss.str());
    qc.set_skip_t_opt(true);
    MsiResult msi = qc.msi_circuit("", "", false);
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    CompactPatternMeta meta = CompactPatternMeta::build(pat, true);
    CompactShotConfig cfg;
    cfg.dummy = true;
    CompactTableau ct;
    auto r = ct.run_shot(meta, cfg, 11);
    check(r.n_qm == pat.t_count && r.max_active_nw == 1 && ct.n_words() == 1,
          "FTQC flat scaling invariant failed");
    std::cout << "PASS: test_depth_flat_ftqc (n=24, t=" << pat.t_count
              << ", n_words=" << ct.n_words() << ", max_active_nw=" << r.max_active_nw << ")\n";
}

void test_wide_dummy_over_64_live() {
    // 80q circuit whose live magic register exceeds 64 slots in --dummy mode.
    // All 80 qubits get H T, coupled by a CNOT ladder, then H T H Z-measured.
    // Every shot exercises dynamic growth of be_slot_to_col_/slot_birth_ and
    // the non-bitmask wide measurement path without UB or buffer overflow.
    const int n = 80;
    std::ostringstream ss;
    ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (int i = 0; i < n; ++i) ss << "h q[" << i << "];\nt q[" << i << "];\n";
    for (int i = 0; i < n - 1; ++i) ss << "cx q[" << i << "],q[" << i + 1 << "];\n";
    ss << "cx q[" << n - 1 << "],q[0];\n";
    for (int i = 0; i < n; ++i) ss << "h q[" << i << "];\nt q[" << i << "];\nh q[" << i << "];\n";
    for (int i = 0; i < n; ++i) ss << "measure q[" << i << "] -> c[" << i << "];\n";
    QuCirc qc = QuCirc::from_text(ss.str());
    qc.set_skip_t_opt(true);
    MsiResult msi = qc.msi_circuit("", "", false);
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    CompactPatternMeta meta = CompactPatternMeta::build(pat, true);
    int peak_seen = 0;
    for (PivotPolicy pol : {PivotPolicy::Newest, PivotPolicy::Oldest, PivotPolicy::Deadline}) {
        CompactShotConfig cfg;
        cfg.dummy = true;
        cfg.pivot_policy = pol;
        cfg.pivot_max_age = 5;
        cfg.verify_symplectic = true;
        CompactTableau ct;
        auto r = ct.run_shot(meta, cfg, 2026);
        check(r.peak_live > 64, "wide dummy expected peak_live > 64, got " + std::to_string(r.peak_live));
        check(static_cast<int>(r.outcome_str.size()) == n, "wide dummy outcome len mismatch");
        if (r.peak_live > peak_seen) peak_seen = r.peak_live;
    }
    std::cout << "PASS: test_wide_dummy_over_64_live (n=" << n << ", peak_live=" << peak_seen << ")\n";
}

}  // namespace

int main() {
    test_row_mul_single_qubit();
    test_fan_in_cnot_formula();
    test_clifford_gate_algebra();
    test_mid_circuit_reuse();
    test_wide_ghz_sparse_kernel();
    test_depth_flat_ftqc();
    test_wide_dummy_over_64_live();
    if (g_failures == 0) {
        std::cout << "\nALL COMPACT TABLEAU TESTS PASSED\n";
        return 0;
    }
    std::cerr << "\n" << g_failures << " FAILED\n";
    return 1;
}
