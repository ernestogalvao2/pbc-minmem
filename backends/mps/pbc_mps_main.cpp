// pbc_mps_main.cpp — Experimental online compressed-window MPS Task 1 runner & self-test.
//
// Builds separately from the core exact `pbc` binary (`make pbc-mps`).

#include "mps_backend.h"
#include "pbc_compiler.h"
#include "reference_backend.h"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unistd.h>

static int run_self_test() {
    namespace fs = std::filesystem;
    const std::string scratch = "/tmp/pbc_mps_selftest_" + std::to_string(getpid());
    fs::create_directories(scratch);

    auto compare_exact = [&](const char* name, const std::string& qasm, int shots) -> bool {
        std::ofstream f(scratch + "/" + name + ".qasm");
        f << qasm;
        f.close();
        QuCirc::group_mode_default() = 0;
        for (PivotPolicy pol : {PivotPolicy::Newest, PivotPolicy::Oldest}) {
            pivot_policy_default() = pol;
            MpsLiveBackend mps(64, 1e-13);
            ReferenceBackend ref;
            auto rm = run_pbc_mbqc_prebuilt(scratch + "/", name, "Mm", "Cm", "Rm",
                                            shots, 0, false, -1, 42u, 1, false, 20, SvMode::Compressed,
                                            nullptr, &mps);
            auto rr = run_pbc_mbqc_prebuilt(scratch + "/", name, "Mr", "Cr", "Rr",
                                            shots, 0, false, -1, 42u, 1, false, 20, SvMode::Compressed,
                                            nullptr, &ref);
            if (rm.histogram != rr.histogram) {
                std::cerr << "FAIL " << name << " (pivot="
                          << (pol == PivotPolicy::Oldest ? "oldest" : "newest")
                          << ") MPS histogram != ReferenceBackend\n";
                return false;
            }
            if (!(mps.min_step_fidelity() > 1.0 - 1e-10)) {
                std::cerr << "FAIL " << name << " unexpected truncation: min_step_fidelity="
                          << mps.min_step_fidelity() << "\n";
                return false;
            }
        }
        std::cout << "  MPS exact match: " << name << " (newest & oldest) OK\n";
        return true;
    };

    bool all_ok = true;

    all_ok &= compare_exact("five_t",
        "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[4];\ncreg c[4];\n"
        "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
        "cx q[0],q[1];\ncx q[1],q[2];\ncx q[2],q[3];\n"
        "t q[0];\nt q[1];\ntdg q[2];\nt q[3];\n"
        "h q[0];\nh q[1];\ncx q[0],q[2];\nt q[2];\nh q[2];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\nmeasure q[3] -> c[3];\n", 32);

    all_ok &= compare_exact("cs_ccz",
        "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[4];\ncreg c[4];\n"
        "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
        "cs q[0],q[1];\nccz q[1],q[2],q[3];\nh q[0];\nh q[2];\n"
        "cx q[0],q[3];\nt q[3];\nh q[3];\ncs q[2],q[3];\nh q[2];\nh q[3];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\nmeasure q[3] -> c[3];\n", 32);

    std::mt19937 rng(99);
    for (int ci = 0; ci < 4; ++ci) {
        std::string qasm = "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[8];\ncreg c[8];\n";
        for (int g = 0; g < 36; ++g) {
            const int kind = rng() % 5;
            const int a = rng() % 8;
            if (kind == 0) qasm += "h q[" + std::to_string(a) + "];\n";
            else if (kind == 1) qasm += "s q[" + std::to_string(a) + "];\n";
            else if (kind == 2) qasm += "t q[" + std::to_string(a) + "];\n";
            else if (kind == 3) qasm += "tdg q[" + std::to_string(a) + "];\n";
            else {
                int b = rng() % 8;
                if (b == a) b = (a + 1) % 8;
                qasm += "cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "];\n";
            }
        }
        for (int q = 0; q < 8; ++q)
            qasm += "measure q[" + std::to_string(q) + "] -> c[" + std::to_string(q) + "];\n";
        all_ok &= compare_exact(("rand8_" + std::to_string(ci)).c_str(), qasm, 8);
    }

    // Beyond-26q smoke test: W=30 (peak_live=31) with chi=4.
    {
        std::string q30 = "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[30];\ncreg c[30];\n";
        for (int q = 0; q < 30; ++q) q30 += "h q[" + std::to_string(q) + "];\n";
        for (int q = 0; q < 30; ++q) q30 += "t q[" + std::to_string(q) + "];\n";
        for (int q = 0; q + 1 < 30; ++q)
            q30 += "cx q[" + std::to_string(q) + "],q[" + std::to_string(q + 1) + "];\n";
        for (int q = 0; q < 30; ++q) q30 += "h q[" + std::to_string(q) + "];\n";
        for (int q = 0; q < 30; ++q) q30 += "t q[" + std::to_string(q) + "];\n";
        for (int q = 0; q < 30; ++q) q30 += "h q[" + std::to_string(q) + "];\n";
        for (int q = 0; q < 30; ++q)
            q30 += "measure q[" + std::to_string(q) + "] -> c[" + std::to_string(q) + "];\n";
        std::ofstream f(scratch + "/w30.qasm");
        f << q30;
        f.close();

        QuCirc::group_mode_default() = 0;
        pivot_policy_default() = PivotPolicy::Oldest;
        MpsLiveBackend mps30(4, 1e-10);
        auto r30 = run_pbc_mbqc_prebuilt(scratch + "/", "w30", "M30", "C30", "R30",
                                         1, 0, false, -1, 7u, 1, false, 20, SvMode::Compressed,
                                         nullptr, &mps30);
        if (mps30.peak_live() != 31 || mps30.peak_bond_dim() > 4 ||
            !std::isfinite(mps30.min_step_fidelity()) || r30.histogram.size() != 1) {
            std::cerr << "FAIL w30 smoke test\n";
            all_ok = false;
        } else {
            std::cout << "  MPS W=30 smoke: peak_live=" << mps30.peak_live()
                      << ", peak_chi=" << mps30.peak_bond_dim()
                      << ", min_step_fid=" << mps30.min_step_fidelity() << " OK\n";
        }
    }

    // Active truncation test (ensures chi cap actually truncates under both newest & oldest).
    {
        std::string qtr = "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[8];\ncreg c[8];\n";
        for (int q = 0; q < 8; ++q) qtr += "h q[" + std::to_string(q) + "];\n";
        for (int r = 0; r < 3; ++r) {
            for (int q = 0; q < 8; ++q) qtr += "t q[" + std::to_string(q) + "];\n";
            for (int q = 0; q + 1 < 8; ++q)
                qtr += "cx q[" + std::to_string(q) + "],q[" + std::to_string((q + 3) % 8) + "];\n";
            for (int q = 0; q < 8; ++q) qtr += "h q[" + std::to_string(q) + "];\n";
        }
        for (int q = 0; q < 8; ++q)
            qtr += "measure q[" + std::to_string(q) + "] -> c[" + std::to_string(q) + "];\n";
        std::ofstream f(scratch + "/trunc8.qasm");
        f << qtr;
        f.close();

        for (PivotPolicy pol : {PivotPolicy::Newest, PivotPolicy::Oldest}) {
            QuCirc::group_mode_default() = 0;
            pivot_policy_default() = pol;
            MpsLiveBackend mps_t(2, 1e-12);
            auto rt = run_pbc_mbqc_prebuilt(scratch + "/", "trunc8", "Mt", "Ct", "Rt",
                                            4, 0, false, -1, 7u, 1, false, 20, SvMode::Compressed,
                                            nullptr, &mps_t);
            int total = 0;
            for (const auto& [_, cnt] : rt.histogram) total += cnt;
            if (total != 4 || mps_t.peak_bond_dim() != 2 || !(mps_t.min_step_fidelity() < 1.0) ||
                !(mps_t.max_norm_error() < 1e-9)) {
                std::cerr << "FAIL trunc8 active-truncation test (pivot="
                          << (pol == PivotPolicy::Oldest ? "oldest" : "newest")
                          << ", peak_chi=" << mps_t.peak_bond_dim()
                          << ", min_step_fid=" << mps_t.min_step_fidelity()
                          << ", max_norm_err=" << mps_t.max_norm_error() << ")\n";
                all_ok = false;
            }
        }
        if (all_ok) {
            std::cout << "  MPS active truncation (chi=2, newest & oldest, unit norm) OK\n";
        }
    }

    // Active truncation chi=2 test on examples/large/tfim2d_8x8_2.qasm (verifies unit norm & finite error).
    if (fs::exists("examples/large/tfim2d_8x8_2.qasm")) {
        fs::copy_file("examples/large/tfim2d_8x8_2.qasm", scratch + "/tfim2d_8x8_2.qasm",
                      fs::copy_options::overwrite_existing);
        for (PivotPolicy pol : {PivotPolicy::Newest, PivotPolicy::Oldest}) {
            QuCirc::group_mode_default() = 4;
            pivot_policy_default() = pol;
            MpsLiveBackend mps_tf(2, 1e-12);
            auto rtf = run_pbc_mbqc_prebuilt(scratch + "/", "tfim2d_8x8_2", "Mtf", "Ctf", "Rtf",
                                             4, 0, false, -1, 7u, 1, false, 20, SvMode::Compressed,
                                             nullptr, &mps_tf);
            int total = 0;
            for (const auto& [_, cnt] : rtf.histogram) total += cnt;
            if (total != 4 || mps_tf.peak_bond_dim() > 2 ||
                !std::isfinite(mps_tf.total_trunc_error()) || !(mps_tf.max_norm_error() < 1e-9)) {
                std::cerr << "FAIL tfim2d_8x8_2 chi=2 test (pivot="
                          << (pol == PivotPolicy::Oldest ? "oldest" : "newest")
                          << ", peak_chi=" << mps_tf.peak_bond_dim()
                          << ", max_norm_err=" << mps_tf.max_norm_error() << ")\n";
                all_ok = false;
            }
        }
        QuCirc::group_mode_default() = 0;
        if (all_ok) {
            std::cout << "  MPS tfim2d_8x8_2 (chi=2, newest & oldest, unit norm < 1e-9) OK\n";
        }
    }

    // Enforce chi=1 cap even inside prepare() for CS/CCZ blocks.
    {
        QuCirc::group_mode_default() = 0;
        pivot_policy_default() = PivotPolicy::Newest;
        MpsLiveBackend mps1(1, 1e-12);
        auto r1 = run_pbc_mbqc_prebuilt(scratch + "/", "cs_ccz", "Mc1", "Cc1", "Rc1",
                                        4, 0, false, -1, 7u, 1, false, 20, SvMode::Compressed,
                                        nullptr, &mps1);
        int total = 0;
        for (const auto& [_, cnt] : r1.histogram) total += cnt;
        if (total != 4 || mps1.peak_bond_dim() > 1 || !(mps1.max_norm_error() < 1e-9)) {
            std::cerr << "FAIL cs_ccz chi=1 cap test (peak_chi=" << mps1.peak_bond_dim()
                      << ", max_norm_err=" << mps1.max_norm_error() << ")\n";
            all_ok = false;
        } else {
            std::cout << "  MPS cs_ccz prepare chi=1 cap OK\n";
        }
    }

    std::error_code ec;
    fs::remove_all(scratch, ec);
    return all_ok ? 0 : 1;
}

int main(int argc, char* argv[]) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        return run_self_test();
    }
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  " << argv[0] << " --self-test\n"
                  << "  " << argv[0] << " <circuit.qasm> [--shots N] [--seed S] [--two-sided|--reorder] "
                  << "[--pivot-policy newest|oldest] [--chi N] [--eps E]\n";
        return 1;
    }

    int shots = 1;
    unsigned seed = 7;
    int group_mode = 0;
    int max_chi = 64;
    double svd_eps = 1e-12;
    PivotPolicy pol = PivotPolicy::Newest;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--shots" && i + 1 < argc) shots = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<unsigned>(std::atoi(argv[++i]));
        else if (a == "--reorder") group_mode = 4;
        else if (a == "--two-sided") group_mode = std::max(group_mode, 3);
        else if (a == "--chi" && i + 1 < argc) max_chi = std::atoi(argv[++i]);
        else if (a == "--eps" && i + 1 < argc) svd_eps = std::atof(argv[++i]);
        else if (a == "--pivot-policy" && i + 1 < argc) {
            std::string p = argv[++i];
            if (p == "oldest" || p == "fifo") pol = PivotPolicy::Oldest;
        }
    }
    if (max_chi < 1 || svd_eps < 0.0 || shots < 1) {
        std::cerr << "Error: require --shots >= 1, --chi >= 1, --eps >= 0\n";
        return 1;
    }

    namespace fs = std::filesystem;
    fs::path src(argv[1]);
    std::string wd = "/tmp/pbc_mps_run_" + std::to_string(getpid());
    fs::create_directories(wd);
    fs::copy_file(src, fs::path(wd) / src.filename(), fs::copy_options::overwrite_existing);

    int rc = 0;
    try {
        QuCirc::group_mode_default() = group_mode;
        pivot_policy_default() = pol;
        MpsLiveBackend mps(max_chi, svd_eps);
        auto res = run_pbc_mbqc_prebuilt(wd + "/", src.stem().string(), "MSI", "Comp", "Res",
                                         shots, 0, false, -1, seed, 1, false, 20, SvMode::Compressed,
                                         nullptr, &mps);
        mps.report(std::cout);
        std::cout << "Shots: " << shots << "  Wall: " << res.total_time_s
                  << " s  Peak live: " << mps.peak_live() << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        rc = 1;
    }

    std::error_code ec;
    fs::remove_all(wd, ec);
    return rc;
}
