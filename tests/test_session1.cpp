// tests/test_session1.cpp — Verification suite for Session 1 features:
//   1. 63-qubit LiveRead/frame bitmasks (NullBackend + ProfilingBackend + HwReportBackend at W=41)
//   2. Native post-free-groups --complete-readouts joint (Paper 1 Theorem 3.2):
//      - five_t.qasm (4 -> 3 -> 2) with exact marginal Pr(1) = 3/8
//      - Randomized partial-readout circuits: joint <= xyz <= off + marginal agreement
//      - Post-free-groups deletion preservation with irrelevant tail T gates
//      - Planted-error control complete_readouts_test_bad()
//   3. C ABI (pbc_run_task1_qasm_json, pbc_run_task2_cap_qasm_json, error handling)

#include "../src/hw_report.h"
#include "../src/hybrid_cap.h"
#include "../src/pbc_c_api.h"
#include "../src/pbc_compiler.h"
#include "../src/profiling_backend.h"
#include "../src/rot_reduce.h"
#include "test_dirs.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FAIL: " + msg);
}

static void write_file(const std::string& path, const std::string& content) {
    std::ofstream f(path);
    require(static_cast<bool>(f), "cannot write " + path);
    f << content;
}

static double p1_from_hist(const std::map<std::string, int>& h) {
    int n1 = 0, tot = 0;
    for (const auto& [s, c] : h) {
        tot += c;
        if (!s.empty() && s.back() == '1') n1 += c;
    }
    return tot ? static_cast<double>(n1) / tot : 0.0;
}

static double p1_first_bit(const std::map<std::string, int>& h) {
    int n1 = 0, tot = 0;
    for (const auto& [s, c] : h) {
        tot += c;
        if (!s.empty() && s[0] == '1') n1 += c;
    }
    return tot ? static_cast<double>(n1) / tot : 0.0;
}

static std::string make_random_partial_qasm(int n, int m, int n_t, std::mt19937& rng) {
    std::ostringstream ss;
    ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    ss << "qreg q[" << n << "];\ncreg c[" << m << "];\n";
    std::uniform_int_distribution<int> qd(0, n - 1);
    std::uniform_int_distribution<int> gd(0, 4);
    for (int i = 0; i < n_t; ++i) {
        const int g = gd(rng);
        for (int s = 0; s < 3; ++s) {
            const int q = qd(rng);
            if (g <= 1) ss << "h q[" << q << "];\n";
            else if (g == 2) ss << "s q[" << q << "];\n";
            else {
                const int q2 = (q + 1 + (rng() % (n - 1))) % n;
                ss << "cx q[" << q << "],q[" << q2 << "];\n";
            }
        }
        ss << ((rng() & 1) ? "t" : "tdg") << " q[" << qd(rng) << "];\n";
    }
    for (int i = 0; i < m; ++i)
        ss << "measure q[" << i << "] -> c[" << i << "];\n";
    return ss.str();
}

int main() {
    // ------------------------------------------------------------------
    // 1. 63-qubit NullBackend + ProfilingBackend + HwReportBackend (W=41)
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/", "test_s1_63q");
        std::ostringstream q;
        const int n = 40;
        q << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
        q << "qreg q[" << n << "];\ncreg c[" << n << "];\n";
        for (int i = 0; i < n; ++i) q << "h q[" << i << "];\nt q[" << i << "];\nh q[" << i << "];\n";
        for (int i = 0; i < n; ++i) q << "t q[" << i << "];\n";
        for (int i = 0; i < n; ++i) q << "h q[" << i << "];\nmeasure q[" << i << "] -> c[" << i << "];\n";
        write_file(dir + "w41.qasm", q.str());

        QuCirc::group_mode_default() = 0; // keep explicit X_0..X_39, Z_0..Z_39 order -> exact peak W=41
        complete_readouts_mode() = 0;
        pivot_policy_default() = PivotPolicy::Oldest;

        NullBackend null_dev;
        ProfilingBackend prof(null_dev, "null-controller");
        HwReportBackend hwr(prof);
        const auto r = run_pbc_mbqc_prebuilt(
            dir, "w41", "msi", "out", "res",
            5, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, nullptr, &hwr);
        require(prof.peak_live() == 41, "expected peak_live == 41, got " + std::to_string(prof.peak_live()));
        require(r.live_probe == 41, "expected live_probe == 41");
        const uint64_t expected_area = static_cast<uint64_t>(std::llround(
            prof.mean_qubit_lifetime_steps() * static_cast<double>(prof.read_release())));
        require(prof.qubit_step_area() == expected_area, "Little's Law mismatch at W=41");
        const auto rows = hwr.rows(prof.inter_step_p50_us());
        require(rows.size() == 5, "expected 5 hardware report rows");
        for (const auto& row : rows) {
            require(std::isfinite(row.shot_ms) && row.shot_ms > 0.0, "bad shot_ms");
            require(std::isfinite(row.max_age_over_t2) && row.max_age_over_t2 > 0.0, "bad t2 ratio");
        }
        QuCirc::group_mode_default() = 0;
        pivot_policy_default() = PivotPolicy::Newest;
        std::cout << "[OK] Test 1: 63q NullBackend/HwReportBackend at W=41\n";
    }

    // ------------------------------------------------------------------
    // 2. Native --complete-readouts joint (Paper 1 Theorem 3.2)
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/", "test_s1_joint");
        const int peaks_ts[3] = {4, 3, 2};
        const int modes[3] = {0, 2, 3};
        for (int gmode : {3, 4}) {
            QuCirc::group_mode_default() = gmode;
            for (int i = 0; i < 3; ++i) {
                complete_readouts_mode() = modes[i];
                const auto r = run_pbc_mbqc_prebuilt(
                    dir, "five_t", "msi", "out", "res",
                    8192, 0, false, -1, 13, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
                require(r.live_probe == peaks_ts[i],
                        "five_t mode=" + std::to_string(gmode) + " comp=" + std::to_string(modes[i]) +
                        " expected peak " + std::to_string(peaks_ts[i]) +
                        " got " + std::to_string(r.live_probe));
                const double p1 = p1_first_bit(r.histogram);
                require(std::abs(p1 - 0.375) < 0.03,
                        "five_t marginal mismatch: got " + std::to_string(p1));
            }
        }

        // Planted-error control must distort the output marginal (adds X on measured[0]).
        {
            QuCirc::group_mode_default() = 3;
            complete_readouts_mode() = 3;
            complete_readouts_test_bad() = 1;
            const auto r_bad = run_pbc_mbqc_prebuilt(
                dir, "five_t", "msi_bad", "out_bad", "res_bad",
                2048, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
            complete_readouts_test_bad() = 0;
            const double p_bad = p1_first_bit(r_bad.histogram);
            require(std::abs(p_bad - 0.375) > 0.08,
                    "complete_readouts_test_bad control did not distort marginal: " + std::to_string(p_bad));
        }

        // Post-free-groups deletion preservation: tail T on unread wire must still be deleted.
        {
            std::string tail =
                "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
                "qreg q[4];\ncreg c[1];\n"
                "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
                "t q[0];\nt q[1];\nt q[2];\nt q[3];\n"
                "cx q[0],q[1];\ncx q[1],q[2];\ncx q[2],q[3];\n"
                "t q[1];\nt q[2];\nt q[3];\n"
                "h q[0];\nmeasure q[0] -> c[0];\n";
            write_file(dir + "tail.qasm", tail);
            QuCirc::group_mode_default() = 3;
            complete_readouts_mode() = 0;
            QuCirc q0(dir, "tail");
            const auto m0 = q0.msi_circuit(dir, "msi0", false);
            complete_readouts_mode() = 3;
            QuCirc q3(dir, "tail");
            const auto m3 = q3.msi_circuit(dir, "msi3", false);
            require(m0.group.magic_out == m3.group.magic_out,
                    "joint completion ran before free-groups deletion: " +
                    std::to_string(m0.group.magic_out) + " vs " + std::to_string(m3.group.magic_out));
        }

        // Randomized partial-readout check: joint <= xyz <= off + marginal consistency.
        std::mt19937 rng(20261220);
        for (int tc = 0; tc < 12; ++tc) {
            const int n = 4 + (tc % 4);
            const int m = 1 + (tc % (n - 1));
            const int nt = 8 + (tc % 7);
            const std::string cname = "rnd_" + std::to_string(tc);
            write_file(dir + cname + ".qasm", make_random_partial_qasm(n, m, nt, rng));

            QuCirc::group_mode_default() = 3; // fixed order: Thm 3.2 strictly dominates local xyz and off
            complete_readouts_mode() = 0;
            const auto r_off = run_pbc_mbqc_prebuilt(
                dir, cname, "m0", "o0", "r0", 2048, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
            complete_readouts_mode() = 2;
            const auto r_xyz = run_pbc_mbqc_prebuilt(
                dir, cname, "m2", "o2", "r2", 2048, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
            complete_readouts_mode() = 3;
            const auto r_jnt = run_pbc_mbqc_prebuilt(
                dir, cname, "m3", "o3", "r3", 2048, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, nullptr);

            require(r_jnt.live_probe <= r_xyz.live_probe && r_xyz.live_probe <= r_off.live_probe,
                    "monotonicity failed on " + cname + ": jnt=" + std::to_string(r_jnt.live_probe) +
                    " xyz=" + std::to_string(r_xyz.live_probe) + " off=" + std::to_string(r_off.live_probe));
            require(std::abs(p1_from_hist(r_jnt.histogram) - p1_from_hist(r_off.histogram)) < 0.06,
                    "marginal mismatch on " + cname);
        }
        QuCirc::group_mode_default() = 0;
        complete_readouts_mode() = 0;
        std::cout << "[OK] Test 2: native --complete-readouts joint (five_t, tail, bad control, 12 random)\n";
    }

    // ------------------------------------------------------------------
    // 3. C ABI smoke tests (Task 1 + Task 2 + error handling)
    // ------------------------------------------------------------------
    {
        std::ifstream f("examples/five_t.qasm");
        std::ostringstream ss;
        ss << f.rdbuf();
        const std::string five_t_qasm = ss.str();

        PbcTask1Options o1 = pbc_default_task1_options();
        o1.shots = 512;
        o1.group_mode = 4;
        o1.complete_readouts = 3;
        o1.pivot_policy = 1;
        o1.seed = 7;
        o1.hw_report = 1;
        char* err = nullptr;
        char* out1 = pbc_run_task1_qasm_json(five_t_qasm.c_str(), &o1, &err);
        require(out1 != nullptr && err == nullptr, "C ABI Task 1 failed");
        const std::string s1(out1);
        pbc_free_string(out1);
        require(s1.find("\"live_probe\":2") != std::string::npos, "C ABI five_t joint peak != 2: " + s1);
        require(s1.find("\"hw_report\":[") != std::string::npos, "C ABI missing hw_report");

        std::ifstream fc("tests/cap/e2e_ising6x3.qasm");
        std::ostringstream ssc;
        ssc << fc.rdbuf();
        PbcTask2CapOptions o2 = pbc_default_task2_cap_options();
        o2.cap = 2;
        o2.seed = 7;
        o2.hw_report = 1;
        char* out2 = pbc_run_task2_cap_qasm_json(ssc.str().c_str(), &o2, &err);
        require(out2 != nullptr && err == nullptr, "C ABI Task 2 failed");
        const std::string s2(out2);
        pbc_free_string(out2);
        require(s2.find("\"n_over_cap\":0") != std::string::npos, "C ABI Task 2 exceeded cap");
        require(s2.find("\"hw_report\":[") != std::string::npos, "C ABI Task 2 missing hw_report");

        char* bad = pbc_run_task1_qasm_json("NOT VALID QASM", &o1, &err);
        require(bad == nullptr && err != nullptr, "C ABI should report error on invalid QASM");
        pbc_free_string(err);
        std::cout << "[OK] Test 3: C ABI Task 1, Task 2, and error handling\n";
    }

    // ------------------------------------------------------------------
    // 4. Prop. 2.1 partial-readout t/3 tightness family (m=1, t=3k-1, k=2,3,4)
    //    Uses free-gate-irreducible circuits attaining exact peak k+1 = (t+1)/3 + 1.
    // ------------------------------------------------------------------
    {
        auto rot_pauli = [](const std::string& p) {
            std::vector<int> act;
            for (int i = 0; i < static_cast<int>(p.size()); ++i)
                if (p[i] != 'I') act.push_back(i);
            std::string pre, post;
            for (int i : act) {
                if (p[i] == 'X') {
                    pre += "h q[" + std::to_string(i) + "];\n";
                    post = "h q[" + std::to_string(i) + "];\n" + post;
                } else if (p[i] == 'Y') {
                    pre += "s q[" + std::to_string(i) + "];\ns q[" + std::to_string(i) + "];\ns q[" +
                           std::to_string(i) + "];\nh q[" + std::to_string(i) + "];\n";
                    post = "h q[" + std::to_string(i) + "];\ns q[" + std::to_string(i) + "];\n" + post;
                }
            }
            const int piv = act.back();
            for (size_t idx = 0; idx + 1 < act.size(); ++idx) {
                const int i = act[idx];
                pre += "cx q[" + std::to_string(i) + "],q[" + std::to_string(piv) + "];\n";
                post = "cx q[" + std::to_string(i) + "],q[" + std::to_string(piv) + "];\n" + post;
            }
            return pre + "t q[" + std::to_string(piv) + "];\n" + post;
        };

        struct T3Case { int k; std::vector<std::string> axes; };
        const std::vector<T3Case> cases = {
            {2, {"ZX", "YI", "ZY", "ZX", "ZI"}},
            {3, {"YZY", "XYY", "XYI", "XXX", "ZZY", "XYI", "XIY", "ZYI"}},
            {4, {"IIXX", "IXXX", "ZIXZ", "YYXI", "XYII", "YZZX", "IXIY", "IIYZ", "YIYI", "ZZIZ", "YZXZ"}},
        };
        const auto dir = isolated_dir("examples/", "test_s1_t3");
        for (const auto& tc : cases) {
            const int k = tc.k;
            const int t = static_cast<int>(tc.axes.size());
            const int expected_peak = k + 1; // floor((t + 1) / 3) + 1
            std::ostringstream q;
            q << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
            q << "qreg q[" << k << "];\ncreg c[1];\n";
            for (const auto& ax : tc.axes) q << rot_pauli(ax);
            q << "h q[0];\nmeasure q[0] -> c[0];\n";
            const std::string cname = "t3_k" + std::to_string(k);
            write_file(dir + cname + ".qasm", q.str());

            // Task 1: exact peak == (t+1)/3 + 1
            QuCirc::group_mode_default() = 3;
            complete_readouts_mode() = 3;
            const auto r1 = run_pbc_mbqc_prebuilt(
                dir, cname, "m", "o", "r",
                256, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
            require(r1.live_probe == expected_peak,
                    cname + " Task 1 joint expected peak " + std::to_string(expected_peak) +
                    " got " + std::to_string(r1.live_probe) + " (t=" + std::to_string(t) + ")");

            // Task 2: default joint completion achieves reg_base <= expected_peak with 0 virtualizations
            cap::CapOptions o2;
            o2.cap = expected_peak;
            o2.precision = 0.05;
            o2.confidence = 0.99;
            o2.seed = 7;
            o2.opt_sampling = true;
            const auto r2 = cap::hybrid_cap(dir, cname, o2);
            require(r2.reg_base <= expected_peak,
                    cname + " Task 2 expected reg_base <= " + std::to_string(expected_peak) +
                    " got " + std::to_string(r2.reg_base));
            require(r2.V.empty() && std::abs(r2.l1_norm - 1.0) < 1e-12,
                    cname + " Task 2 should require zero virtualization at cap=k+1");
            require(r2.live_max <= expected_peak && r2.n_over_cap == 0,
                    cname + " Task 2 exceeded cap");
        }
        QuCirc::group_mode_default() = 0;
        complete_readouts_mode() = 0;
        std::cout << "[OK] Test 4: Prop. 2.1 irreducible t/3 tightness family (k=2,3,4; Task 1 & Task 2)\n";
    }

    // ------------------------------------------------------------------
    // 5. Prop. 6.1 whole-block partial-readout tightness family (b_max=2,3, m=1)
    // ------------------------------------------------------------------
    {
        auto rot_pauli = [](const std::string& p) {
            std::vector<int> act;
            for (int i = 0; i < static_cast<int>(p.size()); ++i)
                if (p[i] != 'I') act.push_back(i);
            std::string pre, post;
            for (int i : act) {
                if (p[i] == 'X') {
                    pre += "h q[" + std::to_string(i) + "];\n";
                    post = "h q[" + std::to_string(i) + "];\n" + post;
                } else if (p[i] == 'Y') {
                    pre += "s q[" + std::to_string(i) + "];\ns q[" + std::to_string(i) + "];\ns q[" +
                           std::to_string(i) + "];\nh q[" + std::to_string(i) + "];\n";
                    post = "h q[" + std::to_string(i) + "];\ns q[" + std::to_string(i) + "];\n" + post;
                }
            }
            const int piv = act.back();
            for (size_t idx = 0; idx + 1 < act.size(); ++idx) {
                const int i = act[idx];
                pre += "cx q[" + std::to_string(i) + "],q[" + std::to_string(piv) + "];\n";
                post = "cx q[" + std::to_string(i) + "],q[" + std::to_string(piv) + "];\n" + post;
            }
            return pre + "t q[" + std::to_string(piv) + "];\n" + post;
        };

        const auto dir = isolated_dir("examples/", "test_s1_blk_t3");
        // (a) Free-gate-irreducible b_max=2 (CS), k=3, m=1, g=8 -> exact peak = 5 = floor((8+1)/3) + 2
        {
            std::ostringstream q;
            q << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[1];\n";
            q << rot_pauli("YIX") << rot_pauli("YYY") << rot_pauli("XYZ");
            q << "cs q[0],q[1];\n";
            q << rot_pauli("YXI") << rot_pauli("ZXX") << rot_pauli("YXZ");
            q << "h q[0];\nmeasure q[0] -> c[0];\n";
            write_file(dir + "blk_cs_k3.qasm", q.str());
            QuCirc::group_mode_default() = 3;
            complete_readouts_mode() = 3;
            const auto r = run_pbc_mbqc_prebuilt(
                dir, "blk_cs_k3", "m", "o", "r",
                256, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
            require(r.live_probe == 5, "blk_cs_k3 expected exact peak 5, got " + std::to_string(r.live_probe));
        }
        // (b) b_max=2 (CS), k=2, m=1, g=5 -> bound 4 = floor((5+1)/3) + 2 (lazy executes at peak 3)
        {
            std::ostringstream q;
            q << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n";
            q << rot_pauli("XI") << rot_pauli("IX") << "cs q[0],q[1];\n" << rot_pauli("ZX");
            q << "h q[0];\nmeasure q[0] -> c[0];\n";
            write_file(dir + "blk_cs_k2.qasm", q.str());
            QuCirc::group_mode_default() = 3;
            complete_readouts_mode() = 3;
            const auto r = run_pbc_mbqc_prebuilt(
                dir, "blk_cs_k2", "m", "o", "r",
                256, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
            require(r.live_probe <= 4, "blk_cs_k2 exceeded bound 4, got " + std::to_string(r.live_probe));
        }
        // (c) b_max=3 (CCZ), k=3, m=1, g=8 -> bound 6 = floor((8+1)/3) + 3
        {
            std::ostringstream q;
            q << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[1];\n";
            q << rot_pauli("XII") << rot_pauli("IXI") << rot_pauli("IIX");
            q << "ccz q[0],q[1],q[2];\n" << rot_pauli("ZXI") << rot_pauli("ZIX");
            q << "h q[0];\nmeasure q[0] -> c[0];\n";
            write_file(dir + "blk_ccz_k3.qasm", q.str());
            QuCirc::group_mode_default() = 3;
            complete_readouts_mode() = 3;
            const auto r = run_pbc_mbqc_prebuilt(
                dir, "blk_ccz_k3", "m", "o", "r",
                256, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, nullptr, nullptr);
            require(r.live_probe <= 6, "blk_ccz_k3 exceeded bound 6, got " + std::to_string(r.live_probe));
        }
        QuCirc::group_mode_default() = 0;
        complete_readouts_mode() = 0;
        std::cout << "[OK] Test 5: Prop. 6.1 whole-block partial-readout bounds & tightness (CS k=3 exact=5, CS k=2, CCZ k=3)\n";
    }

    // ------------------------------------------------------------------
    // 6. five_t.qasm Task 2 joint default vs legacy Z fallback + CLI check
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/", "test_s1_five_t_cap");
        cap::CapOptions oj;
        oj.cap = 2;
        oj.precision = 0.05;
        oj.confidence = 0.99;
        oj.seed = 7;
        oj.opt_sampling = true;
        // Default complete_readouts == 3 (joint)
        require(oj.complete_readouts == 3, "CapOptions default complete_readouts should be 3 (joint)");
        const auto rj = cap::hybrid_cap(dir, "five_t", oj);
        require(rj.reg_base == 2, "five_t joint expected reg_base == 2, got " + std::to_string(rj.reg_base));
        require(rj.n_compiled == 1 && std::abs(rj.l1_norm - 1.0) < 1e-12,
                "five_t joint at cap=2 should need 0 virtualizations");
        require(rj.live_max == 2 && rj.n_over_cap == 0, "five_t joint violated cap=2");
        require(std::abs(rj.probability - 0.375) < 0.06,
                "five_t joint probability mismatch: " + std::to_string(rj.probability));

        // Legacy Z fallback: reg_base == 3, requires virtualization at cap=2
        cap::CapOptions oz = oj;
        oz.complete_readouts = 1;
        const auto rz = cap::hybrid_cap(dir, "five_t", oz);
        require(rz.reg_base == 3, "five_t z expected reg_base == 3, got " + std::to_string(rz.reg_base));
        require(rz.l1_norm > 1.0 + 1e-9, "five_t z at cap=2 should require virtualization");
        require(rz.live_max <= 2 && rz.n_over_cap == 0, "five_t z violated cap=2");

        // CLI check: joint and z succeed; off and xyz are rejected cleanly.
        const int rc_j = std::system("./build/pbc --task2 examples/five_t.qasm --cap 2 --opt-sampling --precision 0.05 --seed 7 --complete-readouts joint > /dev/null 2>&1");
        const int rc_z = std::system("./build/pbc --task2 examples/five_t.qasm --cap 2 --opt-sampling --precision 0.05 --seed 7 --complete-readouts z > /dev/null 2>&1");
        const int rc_off = std::system("./build/pbc --task2 examples/five_t.qasm --cap 2 --complete-readouts off > /dev/null 2>&1");
        const int rc_xyz = std::system("./build/pbc --task2 examples/five_t.qasm --cap 2 --complete-readouts xyz > /dev/null 2>&1");
        require(rc_j == 0, "CLI --task2 --cap 2 --complete-readouts joint failed");
        require(rc_z == 0, "CLI --task2 --cap 2 --complete-readouts z failed");
        require(rc_off != 0, "CLI --task2 --cap 2 --complete-readouts off should fail");
        require(rc_xyz != 0, "CLI --task2 --cap 2 --complete-readouts xyz should fail");
        std::cout << "[OK] Test 6: five_t Task 2 joint default (reg_base=2, l1=1) vs z (reg_base=3, l1>1) + CLI\n";
    }

    // ------------------------------------------------------------------
    // 7. Task 1 L_*(D)-scored --reorder --complete-readouts joint (bound + marginal)
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/", "test_s1_lstar_re");
        std::mt19937 rng(20261221);
        for (int tc = 0; tc < 12; ++tc) {
            const int n = 4 + (tc % 4);
            const int m = 1 + (tc % (n - 1));
            const int nt = 8 + (tc % 7);
            const std::string cname = "ls_" + std::to_string(tc);
            write_file(dir + cname + ".qasm", make_random_partial_qasm(n, m, nt, rng));

            QuCirc::group_mode_default() = 3;
            complete_readouts_mode() = 0;
            const auto r_ref = run_pbc_mbqc_prebuilt(
                dir, cname, "m0", "o0", "r0", 2048, 0, false, -1, 23, 1, false, 20, SvMode::Compressed, nullptr, nullptr);

            QuCirc::group_mode_default() = 4;
            complete_readouts_mode() = 3;
            const auto r_re = run_pbc_mbqc_prebuilt(
                dir, cname, "m4", "o4", "r4", 2048, 0, false, -1, 23, 1, false, 20, SvMode::Compressed, nullptr, nullptr);

            const int bound = std::min({n + 1, nt / 2 + 1, (nt + m) / 3 + 1});
            require(r_re.live_probe <= bound,
                    cname + " exceeded universal partial bound " + std::to_string(bound) +
                    ": got " + std::to_string(r_re.live_probe));
            require(std::abs(p1_from_hist(r_re.histogram) - p1_from_hist(r_ref.histogram)) < 0.06,
                    cname + " L* reorder marginal mismatch");
        }
        QuCirc::group_mode_default() = 0;
        complete_readouts_mode() = 0;
        std::cout << "[OK] Test 7: Task 1 L*-scored --reorder --complete-readouts joint (12 random)\n";
    }

    std::cout << "ALL SESSION 1 TESTS PASSED!\n";
    return 0;
}
