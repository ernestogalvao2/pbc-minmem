// test_coherent_qec_ext.cpp — Unit and statistical verification tests for PBC-MinMem v1.0.0
// opt-in coherent-QEC classical simulation extensions:
//   E2  (--sim-direct-rz): Direct deterministic Pauli rotation injection in CompactTableau
//   E6a (--sv-fp32):       Single-precision std::complex<float> live statevector kernels
//   E1  (native reset):    In-place ancilla measure + reset with O(1) wires
//   E5  (pauli_noise + --out-b8): Zero-width per-shot stochastic Pauli noise + Stim .b8 I/O

#include "../src/compact_tableau.h"
#include "../src/mbqc_pattern.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/statevector.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& label) {
    if (cond) {
        std::cout << "  PASS: " << label << "\n";
        ++g_pass;
    } else {
        std::cerr << "  FAIL: " << label << "\n";
        ++g_fail;
    }
}

// Independent dense 2^n statevector reference supporting h, s, t, tdg, cx, rz(theta).
std::vector<double> exact_probs_from_qasm(const std::string& qasm, int n) {
    Statevector sv(n);
    std::istringstream iss(qasm);
    std::string line;
    auto parse_q = [](const std::string& s, size_t pos) {
        auto lb = s.find('[', pos);
        auto rb = s.find(']', lb);
        return std::stoi(s.substr(lb + 1, rb - lb - 1));
    };
    while (std::getline(iss, line)) {
        if (line.rfind("h q[", 0) == 0) {
            sv.h(parse_q(line, 0));
        } else if (line.rfind("s q[", 0) == 0) {
            sv.s(parse_q(line, 0));
        } else if (line.rfind("t q[", 0) == 0) {
            sv.t(parse_q(line, 0));
        } else if (line.rfind("tdg q[", 0) == 0) {
            sv.tdg(parse_q(line, 0));
        } else if (line.rfind("cx q[", 0) == 0) {
            auto comma = line.find(',');
            int c = parse_q(line, 0);
            int t = parse_q(line, comma);
            sv.cx(c, t);
        } else if (line.rfind("rz(", 0) == 0) {
            auto rp = line.find(')');
            double ang = std::stod(line.substr(3, rp - 3));
            int q = parse_q(line, rp);
            const size_t d = sv.amps.size();
            const size_t bit = size_t(1) << q;
            const Statevector::Complex p0(std::cos(-0.5 * ang), std::sin(-0.5 * ang));
            const Statevector::Complex p1(std::cos(0.5 * ang), std::sin(0.5 * ang));
            for (size_t i = 0; i < d; ++i) {
                sv.amps[i] *= ((i & bit) ? p1 : p0);
            }
        }
    }
    std::vector<double> probs(size_t(1) << n, 0.0);
    for (size_t i = 0; i < sv.amps.size(); ++i) probs[i] = std::norm(sv.amps[i]);
    return probs;
}

std::map<std::string, int> sample_direct(const std::string& qasm, int shots, bool fp32,
                                         bool verify_symp, int group_mode,
                                         int* out_peak = nullptr, int* out_rus_q = nullptr) {
    QuCirc qc = QuCirc::from_text(qasm);
    qc.set_sim_direct_rz(true);
    qc.set_group_mode(group_mode);
    qc.set_prepass_mode(PrepassMode::Off);
    MsiResult msi = qc.msi_circuit("", "", false);
    if (out_rus_q) *out_rus_q = msi.n_rus_qubits;
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    auto meta = pbc_compact::CompactPatternMeta::build(pat, true);

    pbc_compact::CompactShotConfig cfg;
    cfg.dummy = false;
    cfg.sv_fp32 = fp32;
    cfg.verify_symplectic = verify_symp;

    pbc_compact::CompactTableau ws;
    std::map<std::string, int> hist;
    int max_w = 0;
    for (int s = 0; s < shots; ++s) {
        auto r = ws.run_shot(meta, cfg, mix_shot_seed(12345u, s));
        hist[r.outcome_str]++;
        if (r.peak_live > max_w) max_w = r.peak_live;
    }
    if (out_peak) *out_peak = max_w;
    return hist;
}

double tvd_against_probs(const std::map<std::string, int>& hist, int shots,
                         const std::vector<double>& probs, int n) {
    double tvd = 0.0;
    for (size_t idx = 0; idx < probs.size(); ++idx) {
        std::string bs(n, '0');
        for (int q = 0; q < n; ++q) bs[q] = ((idx >> q) & 1u) ? '1' : '0';
        auto it = hist.find(bs);
        double emp = (it == hist.end()) ? 0.0 : static_cast<double>(it->second) / shots;
        tvd += std::abs(emp - probs[idx]);
    }
    return 0.5 * tvd;
}

void test_e2_e6a_random_circuits() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> ang_dist(-2.9, 2.9);
    const int n = 5;
    double worst_tvd64 = 0.0, worst_tvd32 = 0.0;
    bool all_zero_rus = true;

    for (int ci = 0; ci < 6; ++ci) {
        std::ostringstream qs;
        qs << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[" << n << "];\n";
        for (int g = 0; g < 30; ++g) {
            int kind = rng() % 6;
            int a = rng() % n;
            if (kind == 0) qs << "h q[" << a << "];\n";
            else if (kind == 1) qs << "s q[" << a << "];\n";
            else if (kind == 2) {
                int b = (a + 1 + (rng() % (n - 1))) % n;
                qs << "cx q[" << a << "],q[" << b << "];\n";
            } else if (kind == 3) {
                qs << "rz(" << ang_dist(rng) << ") q[" << a << "];\n";
            } else if (kind == 4) {
                qs << "t q[" << a << "];\n";
            } else {
                qs << "tdg q[" << a << "];\n";
            }
        }
        for (int q = 0; q < n; ++q) qs << "measure q[" << q << "] -> c[" << q << "];\n";
        const std::string qasm = qs.str();
        const auto exact = exact_probs_from_qasm(qasm, n);

        int rus_q64 = -1, rus_q32 = -1;
        auto h64 = sample_direct(qasm, 20000, /*fp32=*/false, /*verify_symp=*/(ci < 2), 0, nullptr, &rus_q64);
        auto h32 = sample_direct(qasm, 20000, /*fp32=*/true,  /*verify_symp=*/false, 4, nullptr, &rus_q32);
        if (rus_q64 != 0 || rus_q32 != 0) all_zero_rus = false;
        worst_tvd64 = std::max(worst_tvd64, tvd_against_probs(h64, 20000, exact, n));
        worst_tvd32 = std::max(worst_tvd32, tvd_against_probs(h32, 20000, exact, n));
    }
    check(all_zero_rus, "E2 --sim-direct-rz allocates 0 RUS magic qubits");
    check(worst_tvd64 < 0.02, "E2 direct-rz fp64 matches exact SV + symplectic invariant (max TVD=" +
                                  std::to_string(worst_tvd64) + ")");
    check(worst_tvd32 < 0.02, "E2+E6a --reorder direct-rz fp32 matches exact SV (max TVD=" +
                                  std::to_string(worst_tvd32) + ")");
}

void test_e1_native_reset() {
    // 3-qubit X-basis repetition code (|+++> encoded) with 2 rounds of coherent Z + ZZ noise.
    // Compare 5-wire in-place reset circuit against 7-wire deferred-ancilla exact SV!
    auto build_rep = [](int rounds, bool use_reset) {
        const int n_data = 3, rX = 2;
        const int n_tot = use_reset ? (n_data + rX) : (n_data + rounds * rX);
        const int n_meas = rounds * rX + n_data;
        std::ostringstream qs;
        qs << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
           << "qreg q[" << n_tot << "];\ncreg c[" << n_meas << "];\n"
           << "h q[0];\ncx q[0],q[1];\ncx q[0],q[2];\n";  // |000>+|111> -> X0X1, X1X2, Z0Z1Z2
        // Wait: prepare |+++> stabilized by X0,X1,X2 -> instead prepare |000>+|111> stabilized by X0X1X2, Z0Z1, Z1Z2;
        // or prepare |+>_L for Z-noise repetition code: |+++> has X0X1=+1, X1X2=+1, X0X1X2=+1!
        qs.str("");
        qs << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
           << "qreg q[" << n_tot << "];\ncreg c[" << n_meas << "];\n"
           << "h q[0];\nh q[1];\nh q[2];\n";
        int ci = 0;
        for (int r = 0; r < rounds; ++r) {
            qs << "rz(0.45) q[0];\nrz(0.45) q[1];\nrz(0.45) q[2];\n"
               << "cx q[0],q[1];\nrz(0.30) q[1];\ncx q[0],q[1];\n";
            for (int k = 0; k < 2; ++k) {
                int a = use_reset ? (3 + k) : (3 + r * 2 + k);
                qs << "h q[" << a << "];\ncx q[" << a << "],q[" << k << "];\n"
                   << "cx q[" << a << "],q[" << (k + 1) << "];\nh q[" << a << "];\n"
                   << "measure q[" << a << "] -> c[" << ci++ << "];\n";
                if (use_reset && r + 1 < rounds) qs << "reset q[" << a << "];\n";
            }
        }
        for (int i = 0; i < 3; ++i) {
            qs << "h q[" << i << "];\nmeasure q[" << i << "] -> c[" << ci++ << "];\n";
        }
        return qs.str();
    };

    const std::string q_def = build_rep(2, false);
    const std::string q_rst = build_rep(2, true);
    const auto exact = exact_probs_from_qasm(q_def, 7);
    // Exact marginal order: c[0..3] are q[3..6], c[4..6] are q[0..2].
    std::map<std::string, double> exact_map;
    for (size_t idx = 0; idx < exact.size(); ++idx) {
        std::string bs(7, '0');
        bs[0] = ((idx >> 3) & 1u) ? '1' : '0';
        bs[1] = ((idx >> 4) & 1u) ? '1' : '0';
        bs[2] = ((idx >> 5) & 1u) ? '1' : '0';
        bs[3] = ((idx >> 6) & 1u) ? '1' : '0';
        bs[4] = ((idx >> 0) & 1u) ? '1' : '0';
        bs[5] = ((idx >> 1) & 1u) ? '1' : '0';
        bs[6] = ((idx >> 2) & 1u) ? '1' : '0';
        exact_map[bs] += exact[idx];
    }

    auto h_rst = sample_direct(q_rst, 25000, false, true, 0);
    double tvd = 0.0;
    for (const auto& [bs, p] : exact_map) {
        auto it = h_rst.find(bs);
        double emp = (it == h_rst.end()) ? 0.0 : static_cast<double>(it->second) / 25000.0;
        tvd += std::abs(emp - p);
    }
    tvd *= 0.5;
    check(tvd < 0.02, "E1 native reset (5q) matches 2-round deferred exact SV (7q) (TVD=" +
                          std::to_string(tvd) + ")");

    // Verify O(1) wires and constant width across R = 20 rounds.
    const std::string q_r20 = build_rep(20, true);
    QuCirc qc20 = QuCirc::from_text(q_r20);
    qc20.set_sim_direct_rz(true);
    MsiResult msi20 = qc20.msi_circuit("", "", false);
    int peak20 = 0;
    (void)sample_direct(q_r20, 32, true, false, 0, &peak20);
    check(msi20.q_count == 5 && peak20 <= 3,
          "E1 R=20 streaming reset keeps q_count=5 and W=" + std::to_string(peak20));
}

void test_e5_pauli_noise_and_b8() {
    // 1. Pure stochastic Pauli noise (W = 0): x_err(0.15) on q0, depol1(0.18) on q1 (P(1)=0.12),
    //    pauli_noise(0.05, 0.07, 0.08) on q2 (P(1)=0.12).
    const std::string q_pn =
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\n"
        "x_err(0.15) q[0];\ndepol1(0.18) q[1];\npauli_noise(0.05,0.07,0.08) q[2];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\n";
    int peak_pn = -1;
    const int S = 40000;
    auto h_pn = sample_direct(q_pn, S, false, false, 0, &peak_pn);
    double p0 = 0.0, p1 = 0.0, p2 = 0.0;
    for (const auto& [bs, cnt] : h_pn) {
        if (bs[0] == '1') p0 += cnt;
        if (bs[1] == '1') p1 += cnt;
        if (bs[2] == '1') p2 += cnt;
    }
    p0 /= S; p1 /= S; p2 /= S;
    auto z_ok = [](double emp, double exp_p) {
        return std::abs(emp - exp_p) < 3.5 * std::sqrt(exp_p * (1.0 - exp_p) / 40000.0);
    };
    check(peak_pn == 0, "E5 pure Pauli noise has strictly 0 live magic qubits (W=0)");
    check(z_ok(p0, 0.15) && z_ok(p1, 0.12) && z_ok(p2, 0.12),
          "E5 x_err/depol1/pauli_noise match exact analytical rates");

    // 2. Hybrid coherent rz(0.6) + x_err(0.10) in X basis:
    //    Exact P(1) = (1 - 0.10) * sin^2(0.3) + 0.10 * cos^2(0.3).
    const std::string q_hyb =
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\n"
        "h q[0];\nrz(0.6) q[0];\nh q[0];\nx_err(0.10) q[0];\nmeasure q[0] -> c[0];\n";
    auto h_hyb = sample_direct(q_hyb, S, true, false, 0);
    double emp_hyb = (h_hyb.count("1") ? static_cast<double>(h_hyb["1"]) : 0.0) / S;
    double exp_hyb = 0.90 * std::pow(std::sin(0.3), 2) + 0.10 * std::pow(std::cos(0.3), 2);
    check(z_ok(emp_hyb, exp_hyb),
          "E5+E2 hybrid coherent rz + x_err matches exact Kraus rate");

    // 3. Bit-packed --out-b8 verification across 11 output bits (2 bytes/shot).
    std::ostringstream q11;
    q11 << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[11];\ncreg c[11];\n"
        << "rz(0.3) q[0];\n";  // no-op on |0>, satisfies non-Clifford check
    // Flip deterministic pattern 10110010101 on qubits {0,2,3,6,8,10}.
    const int flips[] = {0, 2, 3, 6, 8, 10};
    for (int f : flips) q11 << "x q[" << f << "];\n";
    for (int i = 0; i < 11; ++i) q11 << "measure q[" << i << "] -> c[" << i << "];\n";

    const auto tmp_dir = std::filesystem::temp_directory_path() / "pbc_test_b8";
    std::filesystem::create_directories(tmp_dir);
    const std::string q_path = (tmp_dir / "pat11.qasm").string();
    const std::string b8_path = (tmp_dir / "pat11.b8").string();
    {
        std::ofstream f(q_path);
        f << q11.str();
    }
    QuCirc::sim_direct_rz_default() = true;
    out_b8_path_default() = b8_path;
    (void)run_pbc_mbqc(tmp_dir.string() + "/", "pat11", "msi_pat11", "out_pat11", "res_pat11",
                       8, 0, false, -1, 7, 1, false, 20, SvMode::Compressed);
    out_b8_path_default().clear();
    QuCirc::sim_direct_rz_default() = false;

    std::ifstream b8in(b8_path, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(b8in)),
                               std::istreambuf_iterator<char>());
    // Expected LSB-first bytes for bits {0,2,3,6,8,10}:
    // byte 0 = (1<<0)|(1<<2)|(1<<3)|(1<<6) = 1 + 4 + 8 + 64 = 77 (0x4d)
    // byte 1 = (1<<0)|(1<<2) = 1 + 4 = 5 (0x05)
    bool b8_ok = (bytes.size() == 16);
    for (size_t s = 0; b8_ok && s < 8; ++s) {
        if (bytes[2 * s] != 0x4du || bytes[2 * s + 1] != 0x05u) b8_ok = false;
    }
    std::filesystem::remove_all(tmp_dir);
    check(b8_ok, "E5 --out-b8 writes exact Stim-compatible LSB-first bit-packed records");
}

}  // namespace

int main() {
    std::cout << "=== PBC-MinMem v1.0.0 Coherent-QEC Extensions Tests (E1/E2/E5/E6a) ===\n";
    test_e2_e6a_random_circuits();
    test_e1_native_reset();
    test_e5_pauli_noise_and_b8();
    std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed.\n";
    return g_fail == 0 ? 0 : 1;
}
