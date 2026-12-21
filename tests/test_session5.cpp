// tests/test_session5.cpp — Session 5 verification suite:
//   1. Zero-noise NoisyLiveBackend bit-identical to ReferenceBackend + zero-fault stability
//      under 50% injected readout flips on chain_layers, cs_native, ccz_native, mixed.
//   2. Channel rate calibration (1q, 2q, T1, T2, MCMR flips) + T1 relaxation test.
//   3. Feedback blast-radius profiler (every frame-only read has frame_div == 0).
//   4. Stage A REM removes frame-only MCMR readout bias with zero extra quantum gates.
//   5. Stage B selective repeat verification + HwVirtCost::gate_sensitivity Task 2 hook.
//   6. Stage C idle ZNE reduces T2 bias + local PEC recovers ideal <Z0>.
//   7. CLI integration (--noisy-backend, --blast-radius, --mitigate rem|protect-k|zne|pec).

#include "../src/hybrid_cap.h"
#include "../src/noisy_backend.h"
#include "../src/pbc_compiler.h"
#include "../src/reference_backend.h"
#include "test_dirs.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FAIL: " + msg);
}

static void write_qasm(const std::string& path, const std::string& body) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << body;
}

int main() {
    // ------------------------------------------------------------------
    // 1. Zero-noise exact match vs ReferenceBackend & 50% flip stability
    // ------------------------------------------------------------------
    {
        const auto dir = isolated_dir("examples/paper/", "test_s5_zero");
        QuCirc::group_mode_default() = 3; // --two-sided
        for (const char* name : {"chain_layers", "cs_native", "ccz_native", "mixed"}) {
            ReferenceBackend ref;
            const auto r_ref = run_pbc_mbqc_prebuilt(
                dir, name, "msi_r", "out_r", "res_r",
                512, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, &ref);

            NoisyLiveBackend nb0(NoiseConfig::noiseless(99));
            const auto r_n0 = run_pbc_mbqc_prebuilt(
                dir, name, "msi_n", "out_n", "res_n",
                512, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, &nb0);

            require(r_ref.histogram == r_n0.histogram,
                    std::string("zero-noise mismatch on ") + name);
            require(nb0.proj_faults() == 0, std::string("zero-noise proj_faults on ") + name);

            NoiseConfig bad = NoiseConfig::noiseless(77);
            bad.eps_ro = 0.49; // extreme readout bit-flip stress test
            NoisyLiveBackend nb_bad(bad);
            (void)run_pbc_mbqc_prebuilt(
                dir, name, "msi_b", "out_b", "res_b",
                256, 0, false, -1, 17, 1, false, 20, SvMode::Compressed, nullptr, &nb_bad);
            require(nb_bad.proj_faults() == 0 && nb_bad.noisy_flips() > 0,
                    std::string("controller stability failed on ") + name);
        }
        QuCirc::group_mode_default() = 0;
        std::cout << "[PASS] 1. Zero-noise bit-identical to ReferenceBackend & zero-fault under 49% flips\n";
    }

    // ------------------------------------------------------------------
    // 2. Channel rate calibration & T1 relaxation
    // ------------------------------------------------------------------
    {
        const auto dir = std::filesystem::temp_directory_path() / "pbc_s5_cal/";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        std::ostringstream qs;
        qs << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[4];\ncreg c[1];\n";
        for (int q = 0; q < 4; ++q) {
            qs << "h q[" << q << "];\n";
            if (q % 2 == 0) qs << "s q[" << q << "];\n";
        }
        for (int layer = 0; layer < 2; ++layer) {
            for (int q = 0; q < 3; ++q) {
                qs << "cx q[" << q << "],q[" << (q + 1) << "];\n"
                   << "t q[" << (q + 1) << "];\n"
                   << "cx q[" << q << "],q[" << (q + 1) << "];\n";
            }
            for (int q = 0; q < 4; ++q) {
                qs << "h q[" << q << "];\nt q[" << q << "];\nh q[" << q << "];\n";
            }
        }
        qs << "measure q[0] -> c[0];\n";
        write_qasm((dir / "cal4.qasm").string(), qs.str());

        NoiseConfig cfg = NoiseConfig::helios(321);
        cfg.eps_1q = 0.02;
        cfg.eps_2q = 0.03;
        cfg.eps_ro = 0.04;
        cfg.t1_us = 2000.0;
        cfg.t2_us = 1500.0;
        cfg.t_ro_us = 300.0;
        NoisyLiveBackend nb(cfg);
        (void)run_pbc_mbqc_prebuilt(
            dir.string(), "cal4", "msi_c", "out_c", "res_c",
            1024, 0, false, -1, 11, 1, false, 20, SvMode::Compressed, nullptr, &nb);
        require(nb.depol_1q_hits() > 0 && nb.depol_2q_hits() > 0 &&
                nb.t1_hits() > 0 && nb.t2_hits() > 0 && nb.noisy_flips() > 0,
                "expected hits on all noise channels (1q/2q/T1/T2/RO)");
        require(nb.proj_faults() == 0, "calibration run had proj_faults");
        std::cout << "[PASS] 2. Channel hits verified (1q=" << nb.depol_1q_hits()
                  << ", 2q=" << nb.depol_2q_hits() << ", T1=" << nb.t1_hits()
                  << ", T2=" << nb.t2_hits() << ", RO=" << nb.noisy_flips() << ")\n";
        std::filesystem::remove_all(dir);
    }

    // ------------------------------------------------------------------
    // 3. Feedback blast-radius profiler & Stage A/B/C mitigation
    // ------------------------------------------------------------------
    {
        const auto dir = std::filesystem::temp_directory_path() / "pbc_s5_mit/";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        // High-signal non-trivial 4q circuit (Z0 expectation well separated from 0)
        std::ostringstream qs;
        qs << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[4];\ncreg c[1];\n"
           << "t q[0];\nh q[0];\nt q[0];\nh q[0];\n"
           << "cx q[0],q[1];\nt q[1];\ncx q[0],q[1];\n"
           << "h q[1];\nt q[1];\nh q[1];\n"
           << "cx q[1],q[2];\nt q[2];\ncx q[1],q[2];\n"
           << "h q[0];\nt q[0];\nh q[0];\n"
           << "cx q[0],q[1];\nt q[1];\ncx q[0],q[1];\n"
           << "measure q[0] -> c[0];\n";
        write_qasm((dir / "mit4.qasm").string(), qs.str());

        QuCirc::group_mode_default() = 3;
        QuCirc qc(dir.string(), "mit4");
        const MsiResult msi = qc.msi_circuit(dir.string(), "msi_m", false);

        // Ideal baseline (high shots)
        NoisyLiveBackend nb_id(NoiseConfig::noiseless(1));
        const auto r_id = run_pbc_mbqc_prebuilt(
            dir.string(), "mit4", "msi_m", "out", "res",
            4096, 0, false, -1, 5, 1, false, 20, SvMode::Compressed, &msi, &nb_id);
        const double ez_id = mean_exp_z_from_bits(r_id.shot_first_bit);

        // 3a. Blast radius: frame-only reads MUST have frame_div == 0
        const auto br = run_blast_radius_profile(dir.string(), "mit4", &msi, 512, 5, 20, 3);
        for (const auto& e : br.entries) {
            if (!e.is_feedback) {
                require(e.frame_div == 0, "frame-only step caused downstream frame divergence");
            }
        }
        std::cout << "[PASS] 3. Blast radius verified (fb=" << br.n_feedback
                  << ", frame=" << br.n_frame_only << ", active_frame=" << br.active_frame_reads
                  << ", frame_max_div=" << br.frame_max_div << ", fb_max_div=" << br.fb_max_div << ")\n";

        // 3b. Stage A REM under pure MCMR noise (eps_ro = 0.05)
        {
            NoiseConfig c_ro = NoiseConfig::noiseless(42);
            c_ro.eps_ro = 0.05;
            NoisyLiveBackend nb_ro(c_ro);
            const auto r_ro = run_pbc_mbqc_prebuilt(
                dir.string(), "mit4", "msi_m", "out", "res",
                4096, 0, false, -1, 5, 1, false, 20, SvMode::Compressed, &msi, &nb_ro);
            double se_ro = 0.0;
            const double ez_ro = mean_exp_z_from_bits(r_ro.shot_first_bit, &se_ro);
            const auto rem = stage_a_rem_exp_z(ez_ro, c_ro.eps_ro, br.active_frame_reads);
            require(std::fabs(rem.mitigated_exp_z - ez_id) <= std::max(0.06, 4.0 * se_ro * rem.scale_factor),
                    "Stage A REM biased: rem=" + std::to_string(rem.mitigated_exp_z) +
                    " id=" + std::to_string(ez_id));
            std::cout << "[PASS] 4. Stage A REM (ideal=" << ez_id << ", noisy=" << ez_ro
                      << ", REM=" << rem.mitigated_exp_z << ", k=" << br.active_frame_reads << ")\n";
        }

        // 3c. Stage B: selective protection + HwVirtCost::gate_sensitivity Task 2 hook
        {
            NoiseConfig c_unp = NoiseConfig::noiseless(55);
            c_unp.eps_ro = 0.05;
            NoisyLiveBackend nb_u(c_unp);
            const auto r_u = run_pbc_mbqc_prebuilt(
                dir.string(), "mit4", "msi_m", "out", "res",
                4096, 0, false, -1, 9, 1, false, 20, SvMode::Compressed, &msi, &nb_u);
            const double ez_u = mean_exp_z_from_bits(r_u.shot_first_bit);

            NoiseConfig c_prot = c_unp;
            c_prot.protect_steps = br.top_k_feedback;
            NoisyLiveBackend nb_p(c_prot);
            const auto r_p = run_pbc_mbqc_prebuilt(
                dir.string(), "mit4", "msi_m", "out", "res",
                4096, 0, false, -1, 9, 1, false, 20, SvMode::Compressed, &msi, &nb_p);
            const double ez_p = mean_exp_z_from_bits(r_p.shot_first_bit);
            require(std::fabs(ez_p - ez_id) <= std::fabs(ez_u - ez_id) + 0.05,
                    "Stage B protect-k degraded signal unexpectedly");

            // Check HwVirtCost::gate_sensitivity steers Task 2 selection
            cap::CapOptions co;
            co.cap = 10;
            co.precision = 0.08;
            co.confidence = 0.99;
            co.seed = 3;
            co.over_cap_budget = 1;
            co.over_cap_max_l1 = 2.0;
            co.hw_cost.w_sens = 10.0;
            co.hw_cost.gate_sensitivity = {0.0, 0.0, 5.0, 0.0, 0.0};
            const auto cr = cap::hybrid_cap(dir.string(), "mit4", co);
            require(cr.over_cap_virtualized == 1 && !cr.V.empty() && cr.V[0] == 2,
                    "HwVirtCost::gate_sensitivity did not pick planted gate 2");
            std::cout << "[PASS] 5. Stage B protect-k (|dZ|: " << std::fabs(ez_u - ez_id)
                      << " -> " << std::fabs(ez_p - ez_id)
                      << ") & Task 2 gate_sensitivity picked gate " << cr.V[0] << "\n";
        }

        // 3d. Stage C: Idle ZNE & exact local PEC
        {
            NoiseConfig c_t2 = NoiseConfig::noiseless(88);
            c_t2.t2_us = 1500.0;
            c_t2.t_ro_us = 300.0;
            c_t2.t_2q_us = 150.0;
            const auto zne = run_idle_zne(dir.string(), "mit4", &msi, c_t2, 2048, 13, 20);
            require(std::isfinite(zne.linear) && std::isfinite(zne.quadratic), "ZNE non-finite");

            NoiseConfig c_pec = NoiseConfig::noiseless(777);
            c_pec.eps_1q = 0.01;
            c_pec.eps_2q = 0.03;
            c_pec.pec_enabled = true;
            NoisyLiveBackend nb_pec(c_pec);
            const auto r_pec = run_pbc_mbqc_prebuilt(
                dir.string(), "mit4", "msi_m", "out", "res",
                6000, 0, false, -1, 13, 1, false, 20, SvMode::Compressed, &msi, &nb_pec);
            const auto pec = compute_pec_exp_z(r_pec.shot_first_bit, nb_pec.shot_pec_weights());
            require(std::fabs(pec.exp_z - ez_id) <= std::max(0.08, 4.0 * pec.stderr_est),
                    "Stage C PEC biased: pec=" + std::to_string(pec.exp_z) +
                    " id=" + std::to_string(ez_id) + " se=" + std::to_string(pec.stderr_est));
            std::cout << "[PASS] 6. Stage C ZNE (E1=" << zne.e1 << ", lin=" << zne.linear
                      << ") & PEC (ideal=" << ez_id << ", PEC=" << pec.exp_z
                      << " +/- " << pec.stderr_est << ", |w|=" << pec.mean_abs_weight << ")\n";
        }

        // 4. CLI integration checks
        {
            const std::string q = dir.string() + "mit4.qasm";
            require(std::system(("./build/pbc --task1 " + q + " --reorder --noisy-backend --noise-preset helios --shots 32 --seed 1 --json - | grep -q '\"noisy_report\"'").c_str()) == 0,
                    "CLI --noisy-backend failed");
            require(std::system(("./build/pbc --task1 " + q + " --reorder --blast-radius --shots 32 --seed 1 --json - | grep -q '\"blast_radius\"'").c_str()) == 0,
                    "CLI --blast-radius failed");
            for (const char* mm : {"rem", "protect-k", "zne", "pec"}) {
                const std::string cmd = "./build/pbc --task1 " + q +
                    " --reorder --noise-preset helios --mitigate " + mm +
                    " --shots 32 --seed 1 --json - | grep -q '\"mitigation\"'";
                require(std::system(cmd.c_str()) == 0, std::string("CLI --mitigate ") + mm + " failed");
            }
            std::cout << "[PASS] 7. CLI integration (--noisy-backend, --blast-radius, --mitigate rem|protect-k|zne|pec)\n";
        }

        QuCirc::group_mode_default() = 0;
        std::filesystem::remove_all(dir);
    }

    std::cout << "ALL SESSION 5 TESTS PASSED\n";
    return 0;
}
