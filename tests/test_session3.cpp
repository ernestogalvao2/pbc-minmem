// tests/test_session3.cpp — Session 3 verification suite:
//   1. Topology generators (all-to-all, line, grid:4x4, heavy-hex:65 degree<=3 connected,
//      qccd-zones:4x16) + JSON loader on all 4 starter profiles + malformed JSON guard.
//   2. Exact statevector verification (<1e-12) of 4-pass steiner_parity_cxs on line (8q),
//      grid:3x3 (9q), and heavy-hex (10q) across 50 random entangled states each
//      (with live bystanders both above and below terminals, plus idle |0> ancillas).
//   3. End-to-end RoutedLiveBackend(ReferenceBackend, prof) tests on chain_layers,
//      cs_native, ccz_native, mixed across all-to-all (routed==all_to_all), line,
//      grid:4x4, and sc-heavyhex (newest and hw-aware).
//   4. CLI integration check for all 4 --target-arch presets and --hw-profile --json -.

#include "../src/hw_profile.h"
#include "../src/pbc_compiler.h"
#include "../src/profiling_backend.h"
#include "../src/reference_backend.h"
#include "../src/routed_backend.h"
#include "../src/statevector.h"
#include "test_dirs.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FAIL: " + msg);
}

static double tv_distance(const std::map<std::string, int>& a, int na,
                          const std::map<std::string, int>& b, int nb) {
    double sum = 0.0;
    std::map<std::string, int> keys = a;
    for (const auto& kv : b) keys[kv.first] += 0;
    for (const auto& kv : keys) {
        const auto ia = a.find(kv.first);
        const auto ib = b.find(kv.first);
        const double pa = (ia == a.end()) ? 0.0 : static_cast<double>(ia->second) / na;
        const double pb = (ib == b.end()) ? 0.0 : static_cast<double>(ib->second) / nb;
        sum += std::abs(pa - pb);
    }
    return 0.5 * sum;
}

static void apply_cx_sv(std::vector<std::complex<double>>& sv, int ctrl, int tgt) {
    const size_t dim = sv.size();
    const size_t cm = size_t(1) << ctrl;
    const size_t tm = size_t(1) << tgt;
    for (size_t i = 0; i < dim; ++i) {
        if ((i & cm) && !(i & tm)) std::swap(sv[i], sv[i | tm]);
    }
}

static void test_steiner_exact(const hw::DeviceProfile& prof, const std::string& label, int trials) {
    const int n = prof.n_qubits;
    const size_t dim = size_t(1) << n;
    std::mt19937 rng(1234 + n);
    std::normal_distribution<double> gaus(0.0, 1.0);
    std::uniform_int_distribution<int> coin(0, 1);

    for (int t = 0; t < trials; ++t) {
        // Choose random live set (with at least 2 terminals and guaranteed bystanders).
        std::vector<int> perm(n);
        for (int i = 0; i < n; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        const int n_terms = 2 + (t % std::min(4, n - 1));
        std::vector<int> terms(perm.begin(), perm.begin() + n_terms);
        const int root = terms[0];

        std::vector<bool> is_live(n, false);
        for (int v : terms) is_live[v] = true;
        // Mix live bystanders and idle |0> ancillas among non-terminals.
        for (int i = n_terms; i < n; ++i) is_live[perm[i]] = (coin(rng) == 1);

        // Initialize entangled random state on live qubits and |0> on idle ancillas.
        size_t idle_mask = 0;
        for (int q = 0; q < n; ++q) if (!is_live[q]) idle_mask |= (size_t(1) << q);
        std::vector<std::complex<double>> sv_ref(dim, {0.0, 0.0});
        double nrm2 = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            if (i & idle_mask) continue;
            sv_ref[i] = {gaus(rng), gaus(rng)};
            nrm2 += std::norm(sv_ref[i]);
        }
        const double inv = 1.0 / std::sqrt(nrm2);
        for (auto& a : sv_ref) a *= inv;
        auto sv_routed = sv_ref;

        // Reference all-to-all parity fan-in: CX(c -> root)
        for (int c : terms) {
            if (c != root) apply_cx_sv(sv_ref, c, root);
        }

        // Routed 4-pass Steiner parity fan-in
        const auto cxs = steiner_parity_cxs(prof, terms, root, is_live);
        for (const auto& cx : cxs) {
            require(prof.find_edge(cx.ctrl, cx.target) != nullptr,
                    label + ": illegal non-edge CNOT (" + std::to_string(cx.ctrl) + "," +
                    std::to_string(cx.target) + ")");
            apply_cx_sv(sv_routed, cx.ctrl, cx.target);
        }

        double max_err = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            max_err = std::max(max_err, std::abs(sv_ref[i] - sv_routed[i]));
        }
        require(max_err < 1e-12,
                label + " trial " + std::to_string(t) + ": max_err=" + std::to_string(max_err));
    }
}

int main() {
    // ------------------------------------------------------------------
    // 1. Topology generators & JSON loader
    // ------------------------------------------------------------------
    {
        hw::DeviceProfile p_all;
        p_all.n_qubits = 12;
        hw::generate_topology(p_all, "all-to-all");
        p_all.finalize();
        require(p_all.is_connected() && p_all.is_complete && p_all.max_degree() == 11 &&
                p_all.hop(0, 11) == 1 && p_all.find_edge(0, 11) != nullptr, "all-to-all 12q bad");

        hw::DeviceProfile p_line;
        p_line.n_qubits = 10;
        hw::generate_topology(p_line, "line");
        p_line.finalize();
        require(p_line.is_connected() && p_line.edges.size() == 9 && p_line.hop(0, 9) == 9,
                "line 10q bad");

        hw::DeviceProfile p_grid;
        hw::generate_topology(p_grid, "grid:4x4");
        p_grid.finalize();
        require(p_grid.n_qubits == 16 && p_grid.is_connected() && p_grid.edges.size() == 24,
                "grid:4x4 bad");

        hw::DeviceProfile p_hh;
        hw::generate_topology(p_hh, "heavy-hex:65");
        p_hh.finalize();
        require(p_hh.n_qubits == 65 && p_hh.is_connected() && p_hh.max_degree() <= 3,
                "heavy-hex:65 bad (deg=" + std::to_string(p_hh.max_degree()) + ")");

        hw::DeviceProfile p_qccd;
        p_qccd.shuttle_us = 150.0;
        hw::generate_topology(p_qccd, "qccd-zones:4x16");
        p_qccd.finalize();
        require(p_qccd.n_qubits == 64 && p_qccd.is_connected() && p_qccd.hop(0, 16) == 1 &&
                p_qccd.hop(0, 32) == 2 && p_qccd.hop(0, 48) == 3,
                "qccd-zones:4x16 bad");

        // Starter JSON profiles
        for (const char* path : {"profiles/ion_qccd.json", "profiles/neutral_atom.json",
                                 "profiles/sc_heavyhex.json", "profiles/ftqc_lattice.json"}) {
            auto p = hw::load_device_profile_json(path);
            require(p.is_connected() && p.n_qubits >= 64, std::string("profile load bad: ") + path);
        }
        auto sc = hw::load_device_profile_json("profiles/sc_heavyhex.json");
        require(sc.max_degree() <= 3 && std::abs(sc.qubits[0].t2_us - 195.0) < 1e-6 &&
                std::abs(sc.qubits[5].err_ro - 0.022) < 1e-6,
                "sc_heavyhex heterogeneous overrides missing");

        // Malformed JSON guard
        bool threw = false;
        try { (void)hw::parse_device_profile_json("{\"n_qubits\": 4, \"edges\": [0,}"); }
        catch (const std::exception&) { threw = true; }
        require(threw, "malformed JSON did not throw");

        std::cout << "[PASS] 1. Topology generators, starter JSON profiles, and malformed-JSON guard\n";
    }

    // ------------------------------------------------------------------
    // 2. Exact statevector verification of 4-pass steiner_parity_cxs
    // ------------------------------------------------------------------
    {
        hw::DeviceProfile line8; line8.n_qubits = 8; hw::generate_topology(line8, "line"); line8.finalize();
        hw::DeviceProfile grid3; hw::generate_topology(grid3, "grid:3x3"); grid3.finalize();
        hw::DeviceProfile hh10; hw::generate_topology(hh10, "heavy-hex:10"); hh10.finalize();

        test_steiner_exact(line8, "line:8", 50);
        test_steiner_exact(grid3, "grid:3x3", 50);
        test_steiner_exact(hh10, "heavy-hex:10", 50);
        std::cout << "[PASS] 2. steiner_parity_cxs exact (<1e-12) across 150 random entangled states\n";
    }

    // ------------------------------------------------------------------
    // 3. End-to-end RoutedLiveBackend(ReferenceBackend) tests
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/paper/", "test_s3_routed");
        QuCirc::group_mode_default() = 3; // --two-sided

        hw::DeviceProfile p_all; p_all.n_qubits = 16; hw::generate_topology(p_all, "all-to-all"); p_all.finalize();
        hw::DeviceProfile p_line; p_line.n_qubits = 16; hw::generate_topology(p_line, "line"); p_line.finalize();
        hw::DeviceProfile p_grid; hw::generate_topology(p_grid, "grid:4x4"); p_grid.finalize();
        hw::DeviceProfile p_hh = hw::preset_device_profile("sc-heavyhex");

        for (const char* name : {"chain_layers", "cs_native", "ccz_native", "mixed"}) {
            pivot_policy_default() = PivotPolicy::Newest;
            const auto r_ref = run_pbc_mbqc_prebuilt(
                dir, name, "msi_ref", "out_ref", "res_ref",
                4096, 0, false, -1, 13, 1, false, 20, SvMode::Compressed, nullptr, nullptr);

            // all-to-all: routed_cx == all_to_all_cx, bit-identical histogram
            {
                ReferenceBackend ref;
                RoutedLiveBackend routed(ref, p_all);
                const auto r = run_pbc_mbqc_prebuilt(
                    dir, name, "msi_a", "out_a", "res_a",
                    4096, 0, false, -1, 13, 1, false, 20, SvMode::Compressed, nullptr, &routed);
                require(r.histogram == r_ref.histogram, std::string("all-to-all mismatch on ") + name);
                require(routed.routed_cx() == routed.all_to_all_cx(),
                        std::string("all-to-all routed_cx != all_to_all_cx on ") + name);
            }

            // line, grid:4x4, sc-heavyhex under Newest & HwAware
            for (const auto& [tlabel, prof] : std::vector<std::pair<std::string, hw::DeviceProfile>>{
                     {"line", p_line}, {"grid4x4", p_grid}, {"sc-heavyhex", p_hh}}) {
                pivot_policy_default() = PivotPolicy::Newest;
                ReferenceBackend ref_n;
                RoutedLiveBackend routed_n(ref_n, prof);
                ProfilingBackend prof_n(routed_n, "cpu-reference");
                const auto r_n = run_pbc_mbqc_prebuilt(
                    dir, name, "msi_rn", "out_rn", "res_rn",
                    4096, 0, false, -1, 13, 1, false, 20, SvMode::Compressed, nullptr, &prof_n);
                require(r_n.histogram == r_ref.histogram,
                        tlabel + " newest mismatch on " + name);
                require(routed_n.routed_cx() >= routed_n.all_to_all_cx(),
                        tlabel + " routed_cx < all_to_all_cx on " + name);

                pivot_policy_default() = PivotPolicy::HwAware;
                ReferenceBackend ref_h;
                RoutedLiveBackend routed_h(ref_h, prof);
                ProfilingBackend prof_h(routed_h, "cpu-reference");
                const auto r_h = run_pbc_mbqc_prebuilt(
                    dir, name, "msi_rh", "out_rh", "res_rh",
                    4096, 0, false, -1, 13, 1, false, 20, SvMode::Compressed, nullptr, &prof_h);
                const double tv = tv_distance(r_ref.histogram, 4096, r_h.histogram, 4096);
                require(tv < 0.045, tlabel + " hw-aware TV too high on " + name + ": " + std::to_string(tv));
                require(prof_h.inter_step_count() > 0 && routed_h.heuristic_survival_proxy(0.0) > 0.0 &&
                        routed_h.heuristic_survival_proxy(0.0) <= 1.0,
                        tlabel + " bad survival proxy on " + name);
                require(routed_h.shot_ms(5.0) > routed_h.shot_ms(0.0),
                        tlabel + " shot_ms(5.0) must exceed shot_ms(0.0) on " + name);
                require(routed_h.max_age_over_t2(5.0) > routed_h.max_age_over_t2(0.0),
                        tlabel + " max_age_over_t2(5.0) must exceed max_age_over_t2(0.0) on " + name);
                require(routed_h.heuristic_survival_proxy(5.0) <= routed_h.heuristic_survival_proxy(0.0) + 1e-12,
                        tlabel + " heuristic_survival_proxy(5.0) must not exceed (0.0) on " + name);
            }
        }
        QuCirc::group_mode_default() = 0;
        pivot_policy_default() = PivotPolicy::Newest;
        std::cout << "[PASS] 3. RoutedLiveBackend E2E exactness on all-to-all, line, grid:4x4, sc-heavyhex\n";
    }

    // ------------------------------------------------------------------
    // 4. CLI integration check for --target-arch presets & --hw-profile
    // ------------------------------------------------------------------
    {
        for (const char* arch : {"ion-qccd", "neutral-atom", "sc-heavyhex", "ftqc-lattice"}) {
            const std::string cmd =
                std::string("./build/pbc --task1 examples/paper/chain_layers.qasm --reorder --target-arch ") +
                arch + " --shots 2 --seed 1 --json - > /dev/null";
            require(std::system(cmd.c_str()) == 0, std::string("CLI failed for --target-arch ") + arch);
        }
        const std::string cmd_prof =
            "./build/pbc --task1 examples/paper/chain_layers.qasm --reorder "
            "--hw-profile profiles/sc_heavyhex.json --shots 2 --seed 1 --json - | grep -q '\"routed_report\"'";
        require(std::system(cmd_prof.c_str()) == 0, "CLI --hw-profile missing routed_report JSON");
        const std::string cmd_e2 =
            "./build/pbc --task1 examples/paper/chain_layers.qasm --mbqc --reorder --null-backend "
            "--profile-latency --hw-report --target-arch sc-heavyhex --shots 5 --seed 7 --json - | "
            "python3 -B -c \"import json,sys; d=json.load(sys.stdin); rr=d['routed_report']; "
            "assert rr['effective_pivot_policy']=='hw-aware', rr; "
            "assert rr['includes_host_ctrl_latency'] is True, rr; "
            "assert rr['includes_routing_ctrl_latency'] is True, rr; "
            "assert 'host_ctrl_p50_us' in rr['timing_components'] and 'routing_ctrl_us_mean' in rr['timing_components'], rr; "
            "assert rr['shot_ms'] > rr['hw_only_shot_ms'], rr\"";
        require(std::system(cmd_e2.c_str()) == 0, "CLI sc-heavyhex routed host-latency metadata check failed");
        std::cout << "[PASS] 4. CLI --target-arch (4 presets) and --hw-profile JSON integration\n";
    }

    std::cout << "ALL SESSION 3 TESTS PASSED\n";
    return 0;
}
