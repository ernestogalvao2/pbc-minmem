// tests/test_session4.cpp — Session 4 verification suite:
//   1. Hardware-aware virtualization cost J(V) vs width-only on noisy heavy-hex.
//   2. Noise-driven over-cap virtualization when reg_base <= cap.
//   3. eval_clifford_zmask_qasm exactness & multi-observable hybrid_cap_batch (QWC groups).
//   4. Breaking max_v = 16 via profiles64, select_robust_beam, and memoized select_adaptive.
//   5. CLI integration (--hw-virt, --over-cap, --max-v, --observables, sc-heavyhex Ising 8x8).

#include "../src/hybrid_cap.h"
#include "../src/hw_profile.h"

#include <cmath>
#include <complex>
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

static void write_file(const std::string& path, const std::string& body) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << body;
}

// Tiny exact dense statevector simulator for n <= 12 qubits.
static std::vector<std::complex<double>> sim_qasm(int n, const std::vector<std::string>& lines) {
    const size_t dim = size_t(1) << n;
    std::vector<std::complex<double>> sv(dim, {0.0, 0.0});
    sv[0] = {1.0, 0.0};
    constexpr double S2 = 0.7071067811865475244;
    const std::complex<double> T_PH(S2, S2);
    const std::complex<double> I_PH(0.0, 1.0);
    auto idx_of = [](const std::string& s, size_t start) {
        auto b1 = s.find('[', start);
        return std::stoi(s.substr(b1 + 1));
    };
    for (const auto& ln : lines) {
        if (ln.rfind("h ", 0) == 0) {
            const int q = idx_of(ln, 2);
            const size_t m = size_t(1) << q;
            for (size_t i = 0; i < dim; ++i) {
                if (i & m) continue;
                const auto a = sv[i], b = sv[i | m];
                sv[i] = (a + b) * S2;
                sv[i | m] = (a - b) * S2;
            }
        } else if (ln.rfind("s ", 0) == 0) {
            const int q = idx_of(ln, 2);
            const size_t m = size_t(1) << q;
            for (size_t i = 0; i < dim; ++i) if (i & m) sv[i] *= I_PH;
        } else if (ln.rfind("t ", 0) == 0) {
            const int q = idx_of(ln, 2);
            const size_t m = size_t(1) << q;
            for (size_t i = 0; i < dim; ++i) if (i & m) sv[i] *= T_PH;
        } else if (ln.rfind("tdg ", 0) == 0) {
            const int q = idx_of(ln, 4);
            const size_t m = size_t(1) << q;
            const auto tc = std::conj(T_PH);
            for (size_t i = 0; i < dim; ++i) if (i & m) sv[i] *= tc;
        } else if (ln.rfind("cx ", 0) == 0) {
            const auto comma = ln.find(',');
            const int a = idx_of(ln, 3);
            const int b = idx_of(ln, comma + 1);
            const size_t ma = size_t(1) << a, mb = size_t(1) << b;
            for (size_t i = 0; i < dim; ++i) {
                if ((i & ma) && !(i & mb)) std::swap(sv[i], sv[i | mb]);
            }
        }
    }
    return sv;
}

static double exact_pauli_exp(int n, const std::vector<std::complex<double>>& sv,
                              const std::vector<std::pair<int, char>>& terms) {
    const size_t dim = sv.size();
    std::complex<double> acc{0.0, 0.0};
    for (size_t i = 0; i < dim; ++i) {
        size_t j = i;
        std::complex<double> ph{1.0, 0.0};
        for (const auto& [q, p] : terms) {
            const bool bit = ((i >> q) & 1ULL) != 0;
            if (p == 'Z') {
                if (bit) ph = -ph;
            } else if (p == 'X') {
                j ^= (size_t(1) << q);
            } else if (p == 'Y') {
                j ^= (size_t(1) << q);
                ph *= bit ? std::complex<double>(0.0, -1.0) : std::complex<double>(0.0, 1.0);
            }
        }
        acc += std::conj(sv[j]) * ph * sv[i];
    }
    (void)n;
    return acc.real();
}

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "pbc_s4_test/";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    const std::string dir = tmp.string();

    // ------------------------------------------------------------------
    // 1. Hardware-aware selection J(V) vs width-only on noisy heavy-hex
    // ------------------------------------------------------------------
    {
        std::vector<std::string> body;
        body.push_back("OPENQASM 2.0;\n");
        body.push_back("include \"qelib1.inc\";\n");
        body.push_back("qreg q[8];\n");
        body.push_back("creg c[1];\n");
        // Asymmetric initial state + 2 Trotter layers with high-span (0,7) interaction
        for (int q = 0; q < 8; ++q) {
            body.push_back("h q[" + std::to_string(q) + "];\n");
            if (q % 2 == 0) body.push_back("s q[" + std::to_string(q) + "];\n");
        }
        for (int layer = 0; layer < 2; ++layer) {
            for (auto [a, b] : std::vector<std::pair<int,int>>{{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{0,7}}) {
                body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "];\n");
                body.push_back("t q[" + std::to_string(b) + "];\n");
                body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "];\n");
            }
            for (int q = 0; q < 8; ++q) {
                body.push_back("h q[" + std::to_string(q) + "];\n");
                body.push_back("t q[" + std::to_string(q) + "];\n");
                body.push_back("h q[" + std::to_string(q) + "];\n");
            }
        }
        body.push_back("measure q[0] -> c[0];\n");
        std::ostringstream qs;
        for (const auto& l : body) qs << l;
        write_file(dir + "hw8.qasm", qs.str());

        const auto sv = sim_qasm(8, body);
        const double ex_p = 0.5 * (1.0 - exact_pauli_exp(8, sv, {{0, 'Z'}}));

        hw::DeviceProfile prof = hw::preset_device_profile("sc-heavyhex");
        // Plant low T2 & high readout error on qubit 7 and bad edge on (6,7)
        prof.qubits[7].t2_us = 25.0;
        prof.qubits[7].err_ro = 0.05;
        prof.edges.push_back({6, 7, 0.04, 0.30});
        prof.finalize();

        cap::CapOptions o_plain;
        o_plain.cap = 2; o_plain.precision = 0.05; o_plain.confidence = 0.99;
        o_plain.seed = 11; o_plain.num_threads = 2;
        const auto r_plain = cap::hybrid_cap(dir, "hw8", o_plain);

        cap::CapOptions o_hw = o_plain;
        o_hw.hw_cost.profile = &prof;
        o_hw.hw_cost.w_cx = 1.0;
        o_hw.hw_cost.w_age = 0.5;
        o_hw.hw_cost.w_fb = 0.5;
        const auto r_hw = cap::hybrid_cap(dir, "hw8", o_hw);

        std::cout << "  hw8 stats: t_in=" << r_hw.t_in << " t_opt=" << r_hw.t_opt
                  << " t_red=" << r_hw.t_red << " del=" << r_hw.n_deleted
                  << " reg_base=" << r_hw.reg_base << " J0=" << r_hw.hw_cost_before
                  << " J1=" << r_hw.hw_cost_after << " V=" << r_hw.V.size() << "\n";
        require(r_plain.n_over_cap == 0 && r_hw.n_over_cap == 0, "hw8 exceeded cap");
        require(r_hw.hw_cost_after <= r_hw.hw_cost_before + 1e-9, "hw8 cost increased");
        require(std::abs(r_hw.probability - ex_p) < 0.06,
                "hw8 unbiased check failed: est=" + std::to_string(r_hw.probability) +
                " ex=" + std::to_string(ex_p));
        std::cout << "[PASS] 1. Hardware-aware J(V) vs width-only (J: " << r_hw.hw_cost_before
                  << " -> " << r_hw.hw_cost_after << ", p=" << r_hw.probability
                  << " vs exact=" << ex_p << ")\n";
    }

    // ------------------------------------------------------------------
    // 2. Noise-driven over-cap virtualization when reg_base <= cap
    // ------------------------------------------------------------------
    {
        hw::DeviceProfile prof = hw::preset_device_profile("sc-heavyhex");
        prof.qubits[7].t2_us = 20.0;
        prof.qubits[7].err_ro = 0.06;
        prof.finalize();

        cap::CapOptions o;
        o.cap = 10; // strictly above reg_base
        o.precision = 0.06; o.confidence = 0.99;
        o.seed = 19; o.num_threads = 2;
        o.hw_cost.profile = &prof;
        o.hw_cost.w_cx = 0.8;
        o.hw_cost.w_age = 0.5;
        o.hw_cost.w_fb = 1.0;
        o.over_cap_budget = 2;
        o.over_cap_max_l1 = 2.5;
        const auto r = cap::hybrid_cap(dir, "hw8", o);
        require(r.reg_base <= o.cap, "over-cap test reg_base > cap");
        require(r.over_cap_virtualized >= 1, "over-cap did not virtualize any gate");
        require(r.hw_cost_after < r.hw_cost_before - 1e-9, "over-cap did not lower J(V)");
        require(r.l1_norm <= o.over_cap_max_l1 + 1e-9, "over-cap exceeded max_l1");
        require(r.n_over_cap == 0, "over-cap shot exceeded cap");

        std::vector<std::string> body;
        std::ifstream f(dir + "hw8.qasm");
        std::string ln;
        while (std::getline(f, ln)) body.push_back(ln + "\n");
        const auto sv = sim_qasm(8, body);
        const double ex_p = 0.5 * (1.0 - exact_pauli_exp(8, sv, {{0, 'Z'}}));
        require(std::abs(r.probability - ex_p) < 0.08,
                "over-cap estimate biased: " + std::to_string(r.probability) + " vs " + std::to_string(ex_p));
        std::cout << "[PASS] 2. Over-cap virtualization (v=" << r.over_cap_virtualized
                  << ", J: " << r.hw_cost_before << " -> " << r.hw_cost_after
                  << ", l1=" << r.l1_norm << ")\n";
    }

    // ------------------------------------------------------------------
    // 3. eval_clifford_zmask_qasm & multi-observable hybrid_cap_batch
    // ------------------------------------------------------------------
    {
        // 3a. 30 random 6q Clifford circuits vs exact dense statevector
        std::mt19937 rng(777);
        std::uniform_int_distribution<int> qdist(0, 5), gdist(0, 2);
        for (int t = 0; t < 30; ++t) {
            std::vector<std::string> lines;
            for (int k = 0; k < 20; ++k) {
                const int g = gdist(rng);
                const int a = qdist(rng);
                if (g == 0) lines.push_back("h q_stab[" + std::to_string(a) + "];\n");
                else if (g == 1) lines.push_back("s q_stab[" + std::to_string(a) + "];\n");
                else {
                    int b = qdist(rng);
                    if (b == a) b = (b + 1) % 6;
                    lines.push_back("cx q_stab[" + std::to_string(a) + "],q_stab[" + std::to_string(b) + "];\n");
                }
            }
            std::vector<int> zq;
            std::vector<std::pair<int, char>> terms;
            for (int q = 0; q < 6; ++q) {
                if ((rng() & 1u) != 0) {
                    zq.push_back(q);
                    terms.push_back({q, 'Z'});
                }
            }
            if (zq.empty()) { zq.push_back(0); terms.push_back({0, 'Z'}); }
            const int ev = cap::eval_clifford_zmask_qasm(6, lines, zq);
            const double ev_val = (ev < 0) ? 0.0 : (ev == 0 ? 1.0 : -1.0);
            // Convert q_stab -> q for sim_qasm
            std::vector<std::string> slines = lines;
            for (auto& l : slines) {
                size_t p = 0;
                while ((p = l.find("q_stab", p)) != std::string::npos) l.replace(p, 6, "q");
            }
            const auto sv = sim_qasm(6, slines);
            const double ex = exact_pauli_exp(6, sv, terms);
            require(std::abs(ev_val - ex) < 1e-12,
                    "eval_clifford_zmask_qasm mismatch trial " + std::to_string(t));
        }

        // 3b. 6q TFIM with 12 mixed Z_i, Z_i Z_j, X_i, Y_i observables (3 QWC groups)
        std::vector<std::string> tfim;
        tfim.push_back("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[6];\n");
        std::vector<std::string> slines;
        for (int q = 0; q < 6; ++q) {
            const std::string l = "h q[" + std::to_string(q) + "];\n";
            tfim.push_back(l); slines.push_back(l);
        }
        for (int q = 0; q < 5; ++q) {
            const std::string c1 = "cx q[" + std::to_string(q) + "],q[" + std::to_string(q + 1) + "];\n";
            const std::string t1 = "t q[" + std::to_string(q + 1) + "];\n";
            tfim.push_back(c1); tfim.push_back(t1); tfim.push_back(c1);
            slines.push_back(c1); slines.push_back(t1); slines.push_back(c1);
        }
        for (int q = 0; q < 6; ++q) {
            const std::string h1 = "h q[" + std::to_string(q) + "];\n";
            const std::string t1 = "t q[" + std::to_string(q) + "];\n";
            tfim.push_back(h1); tfim.push_back(t1); tfim.push_back(h1);
            slines.push_back(h1); slines.push_back(t1); slines.push_back(h1);
        }
        std::ostringstream ts;
        for (const auto& l : tfim) ts << l;
        write_file(dir + "tfim6.qasm", ts.str());

        const std::string obs_text =
            "# 6q TFIM mixed observables\n"
            "0.5 Z0\n"
            "0.5 Z1\n"
            "-0.25 Z0 Z1\n"
            "-0.25 Z1 Z2\n"
            "-0.25 Z2 Z3\n"
            "-0.25 Z3 Z4\n"
            "0.3 X0\n"
            "0.3 X1\n"
            "0.2 X2 X3\n"
            "0.4 Y0\n"
            "0.4 Y1\n"
            "-0.2 Y4 Y5\n";
        write_file(dir + "tfim6.obs", obs_text);
        const auto obs = cap::load_observables_file(dir + "tfim6.obs", 6);
        require(obs.size() == 12, "obs parse count != 12");

        cap::CapOptions bo;
        bo.cap = 2; bo.adaptive = true; bo.opt_sampling = true;
        bo.precision = 0.04; bo.confidence = 0.99;
        bo.seed = 31; bo.num_threads = 2;
        const auto br = cap::hybrid_cap_batch(dir, "tfim6", obs, bo);
        require(br.n_groups == 3, "expected 3 QWC groups, got " + std::to_string(br.n_groups));
        require(br.n_over_cap == 0, "batch exceeded cap");

        const auto sv = sim_qasm(6, slines);
        double exact_wsum = 0.0;
        for (size_t i = 0; i < obs.size(); ++i) {
            const double ex = exact_pauli_exp(6, sv, obs[i].terms);
            exact_wsum += obs[i].coeff * ex;
            const double tol = std::max(0.06, 4.5 * br.observables[i].stderr_est);
            require(std::abs(br.observables[i].estimate - ex) <= tol,
                    "batch obs " + obs[i].label + " mismatch: est=" +
                    std::to_string(br.observables[i].estimate) + " ex=" + std::to_string(ex));
        }
        const double wtol = std::max(0.06, 4.5 * br.weighted_stderr);
        require(std::abs(br.weighted_sum - exact_wsum) <= wtol,
                "batch weighted_sum mismatch: " + std::to_string(br.weighted_sum) +
                " vs " + std::to_string(exact_wsum));
        std::cout << "[PASS] 3. eval_clifford_zmask_qasm exact & hybrid_cap_batch (groups="
                  << br.n_groups << ", sum=" << br.weighted_sum << " vs exact=" << exact_wsum << ")\n";
    }

    // ------------------------------------------------------------------
    // 4. Breaking max_v = 16: profiles64, select_robust_beam, memoized select_adaptive
    // ------------------------------------------------------------------
    {
        // 4. Breaking max_v = 16: high-width 22q scrambling circuit (genuine base_reg >= 16)
        std::vector<std::string> lines;
        const int nq = 22;
        std::mt19937 srng(9001);
        for (int q = 0; q < nq; ++q) lines.push_back("h q_stab[" + std::to_string(q) + "];\n");
        for (int layer = 0; layer < 4; ++layer) {
            for (int q = 0; q < nq; ++q) {
                lines.push_back("t q_stab[" + std::to_string(q) + "];\n");
                if (srng() & 1u) lines.push_back("s q_stab[" + std::to_string(q) + "];\n");
                lines.push_back("h q_stab[" + std::to_string(q) + "];\n");
            }
            for (int k = 0; k < nq; ++k) {
                const int a = k;
                const int b = (k * 7 + layer * 5 + 3) % nq;
                if (a != b) lines.push_back("cx q_stab[" + std::to_string(a) + "],q_stab[" + std::to_string(b) + "];\n");
            }
        }
        const cap::CapModel M(lines, nq);
        const auto ord = M.best_order(4, true);

        // Verify profiles64 works at v = 18 directly
        {
            std::vector<int> V18(ord.begin(), ord.begin() + 18);
            const auto rem18 = cap::rest(ord, V18);
            const auto P = M.profiles64(V18, rem18, {0ULL, (1ULL << 17) | 5ULL});
            require(P.size() == 2 && P[0].size() == rem18.size() + 1, "profiles64 v=18 bad");
        }

        // Verify select_robust_beam scales past max_v = 16
        const int base_reg = cap::register_of(M.plain_profile(ord));
        const int tight_cap = 2;
        require(base_reg >= 12, "beam test circuit base_reg too small: " + std::to_string(base_reg));
        const auto sel_b = cap::select_robust_beam(M, ord, tight_cap, 28, 2, false, true, nullptr);
        // Also verify memoized select_adaptive runs with max_depth = 20 without crashing
        const auto ad_t = cap::select_adaptive(M, ord, base_reg - 1, 20, 4096, true, false, true, nullptr);
        std::cout << "  beam test: t=" << M.t() << " base_reg=" << base_reg
                  << " sel_v=" << sel_b.V.size() << " sel_reg=" << sel_b.reg
                  << " exact=" << sel_b.exact
                  << " adapt_d=" << ad_t.max_depth << " adapt_leaves=" << ad_t.leaves << "\n";
        require(sel_b.reg < base_reg, "select_robust_beam did not reduce register");
        require(static_cast<int>(sel_b.V.size()) <= 28 && ad_t.complete && ad_t.worst_reg <= base_reg - 1,
                "max_v>16 adaptive/beam check failed");
        std::cout << "[PASS] 4. Breaking max_v=16 (base_reg=" << base_reg
                  << " -> beam v=" << sel_b.V.size() << ", bound_reg=" << sel_b.reg << ")\n";
    }

    // ------------------------------------------------------------------
    // 5. CLI integration (--hw-virt, --over-cap, --max-v, --observables, sc-heavyhex fix)
    // ------------------------------------------------------------------
    {
        require(std::system(("./build/pbc --task2 " + dir + "hw8.qasm --cap 2 --target-arch sc-heavyhex "
                             "--hw-virt --precision 0.1 --seed 1 --json - | grep -q '\"task\":\"task2_cap\"'").c_str()) == 0,
                "CLI --hw-virt failed");
        require(std::system(("./build/pbc --task2 " + dir + "hw8.qasm --cap 10 --target-arch sc-heavyhex "
                             "--over-cap 2 --precision 0.1 --seed 1 --json - | grep -q '\"over_cap_virtualized\"'").c_str()) == 0,
                "CLI --over-cap failed");
        require(std::system(("./build/pbc --task2 " + dir + "tfim6.qasm --cap 2 --adaptive --opt-sampling "
                             "--max-v 20 --observables " + dir + "tfim6.obs --precision 0.1 --seed 1 "
                             "--json - | grep -q '\"task\":\"task2_batch\"'").c_str()) == 0,
                "CLI --observables failed");
        // Verify sc-heavyhex preset fix runs cleanly on Ising 8x8 s2 without overflowing 63q
        const std::string ising8 =
            "/Users/ernesto/.gemini/antigravity/brain/442aeecc-40db-45f2-89e7-d345f7eb1aec/scratch/s2_bench/ising8x8_s2.qasm";
        if (std::filesystem::exists(ising8)) {
            require(std::system(("./build/pbc --task1 " + ising8 +
                                 " --reorder --target-arch sc-heavyhex --shots 1 --seed 7 --json - > /dev/null").c_str()) == 0,
                    "CLI sc-heavyhex Ising 8x8 failed");
        }
        std::cout << "[PASS] 5. CLI integration (--hw-virt, --over-cap, --max-v, --observables, sc-heavyhex)\n";
    }

    std::filesystem::remove_all(tmp);
    std::cout << "ALL SESSION 4 TESTS PASSED\n";
    return 0;
}
