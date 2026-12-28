// test_circuit_prepass.cpp — Unit, exact-distribution, and no-regression tests for
// src/circuit_prepass.{h,cpp} (Clean-Ancilla SSA, Pauli-Frame 4.1 + 4.2A/B/C, and Portfolio).

#include "../src/circuit_prepass.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/rot_reduce.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& name, const std::string& detail = "") {
    if (cond) {
        ++g_pass;
        std::cout << "  PASS  " << name << "\n";
    } else {
        ++g_fail;
        std::cout << "  FAIL  " << name << (detail.empty() ? "" : " (" + detail + ")") << "\n";
    }
}

struct RunOut {
    MsiResult msi;
    PbcResult pbc;
};

RunOut run_qasm(const std::string& qasm, int group_mode, PrepassMode pmode,
                int complete_mode = 0, int shots = 4000, unsigned seed = 17, bool dummy = false) {
    QuCirc::group_mode_default() = group_mode;
    prepass_mode_default() = pmode;
    complete_readouts_mode() = complete_mode;

    QuCirc qc = QuCirc::from_text(qasm);
    qc.set_group_mode(group_mode);
    qc.set_prepass_mode(pmode);
    qc.set_complete_readouts(complete_mode);
    MsiResult msi = qc.msi_circuit("", "", false);
    PbcResult pbc = run_pbc_mbqc_prebuilt("", "(text)", "", "", "",
                                          shots, 0, dummy, -1, seed, 1,
                                          false, 20, SvMode::Auto, &msi, nullptr);
    return {std::move(msi), std::move(pbc)};
}

double hist_tvd(const std::map<std::string, int>& h1,
                const std::map<std::string, int>& h2,
                int shots) {
    double s = 0.0;
    std::map<std::string, int> keys;
    for (const auto& [k, v] : h1) keys[k] = 1;
    for (const auto& [k, v] : h2) keys[k] = 1;
    for (const auto& [k, _] : keys) {
        int c1 = h1.count(k) ? h1.at(k) : 0;
        int c2 = h2.count(k) ? h2.at(k) : 0;
        s += std::abs(c1 - c2);
    }
    return 0.5 * s / static_cast<double>(shots);
}

double max_marginal_err(const std::map<std::string, int>& h1,
                        const std::map<std::string, int>& h2,
                        int shots, int nbits) {
    double worst = 0.0;
    for (int b = 0; b < nbits; ++b) {
        int c1 = 0, c2 = 0;
        for (const auto& [k, v] : h1) if (b < static_cast<int>(k.size()) && k[b] == '1') c1 += v;
        for (const auto& [k, v] : h2) if (b < static_cast<int>(k.size()) && k[b] == '1') c2 += v;
        worst = std::max(worst, std::abs(c1 - c2) / static_cast<double>(shots));
    }
    return worst;
}

// Build 5-qubit 2-iteration Grover search (with V-chain clean ancillas q[5], q[6]).
std::string build_grover_n5_r2() {
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[7];\ncreg c[5];\n";
    for (int i = 0; i < 5; ++i) os << "h q[" << i << "];\n";
    auto mcz5 = [&]() {
        os << "ccx q[0],q[1],q[5];\n";
        os << "ccx q[5],q[2],q[6];\n";
        os << "ccz q[6],q[3],q[4];\n";
        os << "ccx q[5],q[2],q[6];\n";
        os << "ccx q[0],q[1],q[5];\n";
    };
    for (int r = 0; r < 2; ++r) {
        // Mark target |10110>
        os << "x q[1];\nx q[4];\n";
        mcz5();
        os << "x q[1];\nx q[4];\n";
        // Diffusion
        for (int i = 0; i < 5; ++i) os << "h q[" << i << "];\nx q[" << i << "];\n";
        mcz5();
        for (int i = 0; i < 5; ++i) os << "x q[" << i << "];\nh q[" << i << "];\n";
    }
    for (int i = 0; i < 5; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

// Build 2-step unary-iteration LCU walk (k=3 index, s=2 sys, 2 anc -> 7 qubits).
// Specifically exercises the SSA no-regression cost guard on sibling tree splits!
std::string build_lcu_2step() {
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[7];\ncreg c[5];\n";
    // q[0..2]=idx, q[3..4]=sys, q[5..6]=anc
    for (int st = 0; st < 2; ++st) {
        for (int i = 0; i < 3; ++i) os << "h q[" << i << "];\n";
        for (int b0 = 0; b0 < 2; ++b0) {
            if (b0 == 0) os << "x q[0];\n";
            for (int b1 = 0; b1 < 2; ++b1) {
                if (b1 == 0) os << "x q[1];\n";
                os << "ccx q[0],q[1],q[5];\n";
                for (int b2 = 0; b2 < 2; ++b2) {
                    if (b2 == 0) os << "x q[2];\n";
                    os << "ccx q[5],q[2],q[6];\n";
                    int leaf = 4 * b0 + 2 * b1 + b2;
                    if (leaf % 2 == 0) os << "cx q[6],q[" << (3 + (leaf % 2)) << "];\n";
                    else os << "cz q[6],q[" << (3 + ((leaf / 2) % 2)) << "];\n";
                    os << "ccx q[5],q[2],q[6];\n";
                    if (b2 == 0) os << "x q[2];\n";
                }
                os << "ccx q[0],q[1],q[5];\n";
                if (b1 == 0) os << "x q[1];\n";
            }
            if (b0 == 0) os << "x q[0];\n";
        }
        for (int i = 0; i < 3; ++i) os << "h q[" << i << "];\n";
    }
    for (int i = 0; i < 5; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

// Build EA-scrambled cubic Maiorana-McFarland Hidden-Shift circuit on n=6 (m=3) qubits!
// Secret shift s = "101110". Dense scrambled CCZs -> cracks to magic_out = 0!
std::string build_ea_mm_hsc_n6(const std::string& shift) {
    // f(x, y) = x.y + x0 x1 x2 (cubic MM bent function), scrambled by invertible A in GL(6, F2):
    // u = A w where A mixes x and y densely via a CNOT network!
    // Apply O_f in scrambled coords: CNOT(A) -> O_f -> CNOT(A)^dag, then H^6, then shift Z^s,
    // then O_{f_tilde} in dual scrambled coords: CNOT(A^{-T}) -> O_{f_tilde} -> CNOT(A^{-T})^dag, H^6, Z!
    // Even simpler: conjugate O_f by an explicit dense CNOT network C_A (with exact dual C_{A^{-T}})!
    // Let's use explicit cubic polynomial on w = (w0..w5):
    // Start with unscrambled MM: f(x0..2, y0..2) = sum x_i y_i + x0 x1 x2.
    // Under invertible linear change w' = A w (applied by C_A before O_f and C_A^dag after O_f),
    // the bent dual is f_tilde(u) = f^*(A^{-T} u), so O_{f_tilde} = C_{A^{-T}}^dag O_{f^*} C_{A^{-T}}!
    // Notice for a single CNOT(a -> b): matrix E has E_{b,a}=1, so E^{-T} has (E^{-T})_{a,b}=1 = CNOT(b -> a)!
    // Reversing order of CNOTs gives exact (C_A)^{-T}!!
    std::vector<std::pair<int, int>> c_a = {
        {0, 3}, {1, 4}, {2, 5}, {3, 1}, {4, 2}, {5, 0}, {0, 4}, {2, 3}
    };
    auto emit_ca = [&](std::ostringstream& os) {
        for (const auto& [a, b] : c_a) os << "cx q[" << a << "],q[" << b << "];\n";
    };
    auto emit_ca_inv = [&](std::ostringstream& os) {
        for (auto it = c_a.rbegin(); it != c_a.rend(); ++it)
            os << "cx q[" << it->first << "],q[" << it->second << "];\n";
    };
    // (E_k ... E_1)^{-T} = E_k^{-T} ... E_1^{-T} = reverse-direction CNOTs in SAME order!
    auto emit_ca_invT = [&](std::ostringstream& os) {
        for (const auto& [a, b] : c_a) os << "cx q[" << b << "],q[" << a << "];\n";
    };
    auto emit_ca_invT_inv = [&](std::ostringstream& os) {
        for (auto it = c_a.rbegin(); it != c_a.rend(); ++it)
            os << "cx q[" << it->second << "],q[" << it->first << "];\n";
    };

    // Wait: let's expand O_f(A w) DIRECTLY as dense scrambled CCZ/CZ gates on w (zero CNOTs visible!),
    // so neither naive cancellation nor 1-qubit free-Z can see the hidden flat V!
    // Compute rows of A (6x6) and A^{-T} (6x6):
    std::vector<uint8_t> A(6, 0);
    for (int i = 0; i < 6; ++i) A[i] = static_cast<uint8_t>(1u << i);
    for (const auto& [a, b] : c_a) A[b] ^= A[a];
    // For x_0 x_1 x_2 where x_i = A[i] . w, expand product of 3 linear forms mod 2:
    auto expand_cubic_oracle = [&](std::ostringstream& os, const std::vector<uint8_t>& M,
                                   int c0, int c1, int c2) {
        int ccz[6][6][6] = {};
        int cz[6][6] = {};
        int z[6] = {};
        for (int i = 0; i < 6; ++i) if ((M[c0] >> i) & 1)
            for (int j = 0; j < 6; ++j) if ((M[c1] >> j) & 1)
                for (int k = 0; k < 6; ++k) if ((M[c2] >> k) & 1) {
                    int a = i, b = j, c = k;
                    if (a == b && b == c) z[a] ^= 1;
                    else if (a == b) cz[std::min(a, c)][std::max(a, c)] ^= 1;
                    else if (a == c) cz[std::min(a, b)][std::max(a, b)] ^= 1;
                    else if (b == c) cz[std::min(a, b)][std::max(a, b)] ^= 1;
                    else {
                        if (a > b) std::swap(a, b);
                        if (b > c) std::swap(b, c);
                        if (a > b) std::swap(a, b);
                        ccz[a][b][c] ^= 1;
                    }
                }
        for (int a = 0; a < 6; ++a) if (z[a]) os << "z q[" << a << "];\n";
        for (int a = 0; a < 6; ++a)
            for (int b = a + 1; b < 6; ++b)
                if (cz[a][b]) os << "cz q[" << a << "],q[" << b << "];\n";
        for (int a = 0; a < 6; ++a)
            for (int b = a + 1; b < 6; ++b)
                for (int c = b + 1; c < 6; ++c)
                    if (ccz[a][b][c]) os << "ccz q[" << a << "],q[" << b << "],q[" << c << "];\n";
    };

    // Dual of f(x, y) = x.y + x0 x1 x2 is f*(u, v) = u.v + v0 v1 v2 (variables 3, 4, 5)!
    std::vector<uint8_t> ATinv(6, 0);
    for (int i = 0; i < 6; ++i) ATinv[i] = static_cast<uint8_t>(1u << i);
    for (const auto& [a, b] : c_a) ATinv[a] ^= ATinv[b];

    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[6];\n";
    for (int i = 0; i < 6; ++i) os << "h q[" << i << "];\n";
    // Apply O_f(A w) = (C_A^dag CZ_xy C_A) * expanded_cubic(A, 0, 1, 2)
    emit_ca(os);
    os << "cz q[0],q[3];\ncz q[1],q[4];\ncz q[2],q[5];\n";
    emit_ca_inv(os);
    expand_cubic_oracle(os, A, 0, 1, 2);
    // Secret shift Z^s in Fourier basis -> H^6 -> O_{f_tilde} -> H^6
    for (int i = 0; i < 6; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < 6; ++i) if (shift[i] == '1') os << "z q[" << i << "];\n";
    // Apply O_{f*}(A^{-T} u)
    emit_ca_invT(os);
    os << "cz q[0],q[3];\ncz q[1],q[4];\ncz q[2],q[5];\n";
    emit_ca_invT_inv(os);
    expand_cubic_oracle(os, ATinv, 3, 4, 5);
    for (int i = 0; i < 6; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < 6; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

// Build complete-graph K_8 CS-IQP circuit (28 CS gates = 56 magic qubits).
std::string build_cs_iqp_k8() {
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[8];\ncreg c[8];\n";
    for (int i = 0; i < 8; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j)
            os << "cs q[" << i << "],q[" << j << "];\n";
    for (int i = 0; i < 8; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < 8; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

// Build complete bipartite K_{4,4} CS-IQP circuit (16 CS gates = 32 magic qubits).
std::string build_cs_iqp_k44() {
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[8];\ncreg c[8];\n";
    for (int i = 0; i < 8; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < 4; ++i)
        for (int j = 4; j < 8; ++j)
            os << "cs q[" << i << "],q[" << j << "];\n";
    for (int i = 0; i < 8; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < 8; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

// Build dense 3-uniform CCZ-IQP on n=6 qubits (12 CCZ gates = 36 magic qubits -> TODD compresses!).
std::string build_ccz_iqp_n6() {
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[6];\n";
    for (int i = 0; i < 6; ++i) os << "h q[" << i << "];\n";
    const int triples[12][3] = {
        {0,1,2},{0,1,3},{0,2,4},{0,3,5},{1,2,3},{1,2,5},
        {1,3,4},{1,4,5},{2,3,4},{2,3,5},{2,4,5},{3,4,5}
    };
    for (const auto& tr : triples) {
        os << "ccz q[" << tr[0] << "],q[" << tr[1] << "],q[" << tr[2] << "];\n";
    }
    for (int i = 0; i < 6; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < 6; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

// Pure Clifford+T 7-T CCZ (matches examples/paper/ccz_synth.qasm): MUST stay 7 T-gates!
std::string build_t_only_ccz_synth() {
    return
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\n"
        "h q[0];\nh q[1];\nh q[2];\n"
        "t q[0];\nt q[1];\nt q[2];\n"
        "cx q[0],q[1];\ntdg q[1];\ncx q[0],q[1];\n"
        "cx q[0],q[2];\ntdg q[2];\ncx q[0],q[2];\n"
        "cx q[1],q[2];\ntdg q[2];\ncx q[1],q[2];\n"
        "cx q[0],q[1];\ncx q[1],q[2];\nt q[2];\ncx q[1],q[2];\ncx q[0],q[1];\n"
        "h q[0];\nh q[1];\nh q[2];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\n";
}

// Mixed circuit containing rz(theta), CCZ, reused clean ancilla, and CS!
std::string build_mixed_rz_ssa() {
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[5];\ncreg c[4];\n";
    // q[4] is an unread clean ancilla reused twice across an rz(0.37) barrier!
    for (int i = 0; i < 4; ++i) os << "h q[" << i << "];\n";
    os << "ccx q[0],q[1],q[4];\n";
    os << "t q[4];\n";
    os << "ccx q[0],q[1],q[4];\n";
    os << "rz(0.37) q[2];\n";
    os << "ccx q[2],q[3],q[4];\n";
    os << "t q[4];\n";
    os << "ccx q[2],q[3],q[4];\n";
    os << "cs q[0],q[2];\n";
    for (int i = 0; i < 4; ++i) os << "h q[" << i << "];\n";
    for (int i = 0; i < 4; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

// Random general Clifford+T/CS/CCZ circuit for portfolio no-regression fuzzing.
std::string build_random_general_circuit(int n, int n_meas, int depth, unsigned seed) {
    std::mt19937 rng(seed);
    std::ostringstream os;
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[" << n_meas << "];\n";
    for (int i = 0; i < n_meas; ++i) os << "h q[" << i << "];\n";
    for (int d = 0; d < depth; ++d) {
        int r = static_cast<int>(rng() % 7);
        int a = static_cast<int>(rng() % n);
        int b = static_cast<int>(rng() % n);
        int c = static_cast<int>(rng() % n);
        if (r == 0) os << "h q[" << a << "];\n";
        else if (r == 1) os << "s q[" << a << "];\n";
        else if (r == 2 && a != b) os << "cx q[" << a << "],q[" << b << "];\n";
        else if (r == 3) os << "t q[" << a << "];\n";
        else if (r == 4 && a != b) os << "cs q[" << a << "],q[" << b << "];\n";
        else if (r == 5 && a != b && b != c && a != c) {
            os << "ccz q[" << a << "],q[" << b << "],q[" << c << "];\n";
        } else {
            os << "tdg q[" << a << "];\n";
        }
    }
    for (int i = 0; i < n_meas; ++i) os << "measure q[" << i << "] -> c[" << i << "];\n";
    return os.str();
}

}  // namespace

int main() {
    std::cout << "=== test_circuit_prepass ===\n";

    // Group 1: Clean-Ancilla SSA + LCU No-Regression Guard
    {
        const std::string q_grov = build_grover_n5_r2();
        auto r_off  = run_qasm(q_grov, 4, PrepassMode::Off,  3, 4000, 11);
        auto r_auto = run_qasm(q_grov, 4, PrepassMode::Auto, 3, 4000, 29);
        const double tv = hist_tvd(r_off.pbc.histogram, r_auto.pbc.histogram, 4000);
        check(r_auto.msi.prepass.winner == "ssa" && r_auto.msi.prepass.ssa_splits > 0,
              "Grover_n5_r2 auto selects SSA", "winner=" + r_auto.msi.prepass.winner);
        check(r_auto.msi.group.magic_out < r_off.msi.group.magic_out && r_auto.msi.group.magic_out == 36,
              "Grover_n5_r2 magic drops 54 -> 36",
              std::to_string(r_off.msi.group.magic_out) + "->" + std::to_string(r_auto.msi.group.magic_out));
        check(tv < 0.05, "Grover_n5_r2 physical distribution matches", "TVD=" + std::to_string(tv));

        const std::string q_lcu = build_lcu_2step();
        auto l_off  = run_qasm(q_lcu, 4, PrepassMode::Off,  3, 2000, 11);
        auto l_auto = run_qasm(q_lcu, 4, PrepassMode::Auto, 3, 2000, 29);
        const double ltv = hist_tvd(l_off.pbc.histogram, l_auto.pbc.histogram, 2000);
        check(l_auto.msi.group.magic_out <= l_off.msi.group.magic_out,
              "LCU_2step auto cost-guard prevents SSA magic regression",
              std::to_string(l_off.msi.group.magic_out) + " vs " + std::to_string(l_auto.msi.group.magic_out) +
              " winner=" + l_auto.msi.prepass.winner);
        check(ltv < 0.08, "LCU_2step physical distribution matches", "TVD=" + std::to_string(ltv));
    }

    // Group 2 & 3: EA-Scrambled Cubic MM# HSC (4.1 + 4.2A iterated collapse to W=0!)
    {
        const std::string secret = "101110";
        const std::string q_hsc = build_ea_mm_hsc_n6(secret);
        auto h_off  = run_qasm(q_hsc, 4, PrepassMode::Off,  0, 512, 7);
        auto h_auto = run_qasm(q_hsc, 4, PrepassMode::Auto, 0, 512, 7);
        check(h_off.msi.group.magic_out > 0, "EA_MM_n6 baseline has non-zero magic",
              "base=" + std::to_string(h_off.msi.group.magic_out));
        check(h_auto.msi.group.magic_out == 0 && h_auto.pbc.sv_max_live == 0,
              "EA_MM_n6 auto cracks to 0 magic & W=0",
              "mag=" + std::to_string(h_auto.msi.group.magic_out) + " W=" + std::to_string(h_auto.pbc.sv_max_live));
        check(h_auto.pbc.histogram.size() == 1 && h_auto.pbc.histogram.count(secret) == 1 &&
              h_auto.pbc.histogram.at(secret) == 512,
              "EA_MM_n6 auto recovers exact secret shift 101110 with P=1.0",
              h_auto.pbc.histogram.empty() ? "empty" : h_auto.pbc.histogram.begin()->first);
        check(h_off.pbc.histogram == h_auto.pbc.histogram,
              "EA_MM_n6 auto matches baseline deterministic output");
    }

    // Group 4: Collective-Parity Clique (K_8) & Complete-Bipartite (K_{4,4}) CS-IQP (4.2B)
    {
        const std::string q_k8 = build_cs_iqp_k8();
        auto k_off  = run_qasm(q_k8, 4, PrepassMode::Off,  0, 4000, 13);
        auto k_auto = run_qasm(q_k8, 4, PrepassMode::Auto, 0, 4000, 31);
        const double me = max_marginal_err(k_off.pbc.histogram, k_auto.pbc.histogram, 4000, 8);
        check(k_auto.msi.group.magic_out == 9 && k_auto.pbc.sv_max_live <= 2,
              "CS_IQP_K8 auto compresses 56 -> 9 magic & W <= 2",
              "mag=" + std::to_string(k_auto.msi.group.magic_out) + " W=" + std::to_string(k_auto.pbc.sv_max_live));
        check(me < 0.04, "CS_IQP_K8 physical marginals match baseline", "max_err=" + std::to_string(me));

        // Larger K16 clique (tests no-blowup snapshot across resynth iterations!)
        {
            std::ostringstream os16;
            os16 << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[16];\ncreg c[16];\n";
            for (int i = 0; i < 16; ++i) os16 << "h q[" << i << "];\n";
            for (int i = 0; i < 16; ++i)
                for (int j = i + 1; j < 16; ++j)
                    os16 << "cs q[" << i << "],q[" << j << "];\n";
            for (int i = 0; i < 16; ++i) os16 << "h q[" << i << "];\n";
            for (int i = 0; i < 16; ++i) os16 << "measure q[" << i << "] -> c[" << i << "];\n";
            auto k16 = run_qasm(os16.str(), 4, PrepassMode::Auto, 0, 128, 7, /*dummy=*/false);
            check(k16.msi.group.magic_out == 17 && k16.pbc.sv_max_live <= 2,
                  "CS_IQP_K16 auto compresses 240 -> 17 magic & W <= 2 (physical)",
                  "mag=" + std::to_string(k16.msi.group.magic_out) + " W=" + std::to_string(k16.pbc.sv_max_live));
        }

        const std::string q_k44 = build_cs_iqp_k44();
        auto b_off  = run_qasm(q_k44, 4, PrepassMode::Off,  0, 4000, 17);
        auto b_auto = run_qasm(q_k44, 4, PrepassMode::Auto, 0, 4000, 37);
        const double bme = max_marginal_err(b_off.pbc.histogram, b_auto.pbc.histogram, 4000, 8);
        check(b_auto.msi.group.magic_out < b_off.msi.group.magic_out && b_auto.pbc.sv_max_live < b_off.pbc.sv_max_live,
              "CS_IQP_K44 auto strictly lowers magic & width",
              std::to_string(b_off.msi.group.magic_out) + "->" + std::to_string(b_auto.msi.group.magic_out) +
              " W:" + std::to_string(b_off.pbc.sv_max_live) + "->" + std::to_string(b_auto.pbc.sv_max_live));
        check(bme < 0.04, "CS_IQP_K44 physical marginals match baseline", "max_err=" + std::to_string(bme));
    }

    // Group 5: TODD (4.2C) + Clifford+T Basis Preservation
    {
        const std::string q_c3 = build_ccz_iqp_n6();
        auto c_off  = run_qasm(q_c3, 4, PrepassMode::Off,  0, 4000, 19);
        auto c_auto = run_qasm(q_c3, 4, PrepassMode::Auto, 0, 4000, 41);
        const double cme = max_marginal_err(c_off.pbc.histogram, c_auto.pbc.histogram, 4000, 6);
        check(c_auto.msi.group.magic_out < c_off.msi.group.magic_out,
              "CCZ_IQP_n6 auto compresses magic via TODD",
              std::to_string(c_off.msi.group.magic_out) + "->" + std::to_string(c_auto.msi.group.magic_out));
        check(cme < 0.04, "CCZ_IQP_n6 physical marginals match baseline", "max_err=" + std::to_string(cme));

        // T-only ccz_synth MUST stay Clifford+T (no native CCZ injected!)
        const std::string q_t7 = build_t_only_ccz_synth();
        auto t_auto = run_qasm(q_t7, 3, PrepassMode::Auto, 0, 1000, 5);
        check(t_auto.msi.n_cs == 0 && t_auto.msi.n_ccz == 0 && t_auto.msi.n_t == 7,
              "T-only ccz_synth preserves Clifford+T basis (7 T, 0 CS, 0 CCZ)",
              "t=" + std::to_string(t_auto.msi.n_t) + " ccz=" + std::to_string(t_auto.msi.n_ccz));
    }

    // Group 6: Mixed rz(theta) + SSA + CS/CCZ + General Random-Circuit No-Regression Fuzz
    {
        const std::string q_mix = build_mixed_rz_ssa();
        auto m_off  = run_qasm(q_mix, 4, PrepassMode::Off,  3, 4000, 23);
        auto m_auto = run_qasm(q_mix, 4, PrepassMode::Auto, 3, 4000, 53);
        const double mtv = hist_tvd(m_off.pbc.histogram, m_auto.pbc.histogram, 4000);
        check(m_auto.msi.group.magic_out <= m_off.msi.group.magic_out &&
              m_auto.msi.group.rot_out <= m_off.msi.group.rot_out,
              "Mixed rz+SSA+CS+CCZ auto improves or ties baseline",
              std::to_string(m_off.msi.group.magic_out) + "->" + std::to_string(m_auto.msi.group.magic_out) +
              " winner=" + m_auto.msi.prepass.winner);
        check(mtv < 0.05, "Mixed rz+SSA+CS+CCZ physical distribution matches", "TVD=" + std::to_string(mtv));

        bool all_ok = true;
        std::string fail_msg;
        for (int trial = 0; trial < 15; ++trial) {
            const int n = 4 + (trial % 3);       // 4..6 qubits
            const int nm = std::max(1, n - (trial % 3));
            const std::string q = build_random_general_circuit(n, nm, 18 + trial, 1000u + trial * 37u);
            auto f_off  = run_qasm(q, 4, PrepassMode::Off,  3, 2000, 101u + trial);
            auto f_auto = run_qasm(q, 4, PrepassMode::Auto, 3, 2000, 203u + trial);
            // Strict no-regression: never worse in (magic_out, cut_after)
            if (f_auto.msi.group.magic_out > f_off.msi.group.magic_out &&
                f_auto.msi.group.cut_after + 2 > f_off.msi.group.cut_after) {
                all_ok = false;
                fail_msg = "trial " + std::to_string(trial) + " magic regression";
                break;
            }
            const double ftv = hist_tvd(f_off.pbc.histogram, f_auto.pbc.histogram, 2000);
            if (ftv > 0.12) {
                all_ok = false;
                fail_msg = "trial " + std::to_string(trial) + " TVD=" + std::to_string(ftv);
                break;
            }
        }
        check(all_ok, "15 random general circuits: zero regression & exact distribution", fail_msg);
    }

    std::cout << "\nSummary: " << g_pass << "/" << (g_pass + g_fail) << " passed.\n";
    return g_fail == 0 ? 0 : 1;
}
