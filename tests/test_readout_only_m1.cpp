// test_readout_only_m1.cpp — Comprehensive correctness, exactness, and regression tests
// for the opt-in --readout-only-m1 compiler and exact sampler.
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/readout_only_m1.h"
#include "../src/rot_reduce.h"
#include "../src/statevector.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& name, const std::string& detail = "") {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "FAIL: " << name;
        if (!detail.empty()) std::cerr << " (" << detail << ")";
        std::cerr << "\n";
    }
}

using C = std::complex<double>;
using Mat = std::vector<C>;

Mat mat_eye(int d) {
    Mat m(static_cast<size_t>(d) * d, C(0, 0));
    for (int i = 0; i < d; ++i) m[static_cast<size_t>(i) * d + i] = C(1, 0);
    return m;
}

Mat mat_mul(const Mat& A, const Mat& B, int d) {
    Mat R(static_cast<size_t>(d) * d, C(0, 0));
    for (int i = 0; i < d; ++i) {
        for (int k = 0; k < d; ++k) {
            const C aik = A[static_cast<size_t>(i) * d + k];
            if (std::abs(aik) == 0.0) continue;
            for (int j = 0; j < d; ++j) {
                R[static_cast<size_t>(i) * d + j] += aik * B[static_cast<size_t>(k) * d + j];
            }
        }
    }
    return R;
}

Mat mat_dag(const Mat& A, int d) {
    Mat R(static_cast<size_t>(d) * d, C(0, 0));
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j)
            R[static_cast<size_t>(j) * d + i] = std::conj(A[static_cast<size_t>(i) * d + j]);
    return R;
}

// LSB qubit ordering: bit q of basis index is qubit q.
Mat pauli_mat(const ReadoutOnlyPauli& p, int n) {
    const int d = 1 << n;
    Mat m(static_cast<size_t>(d) * d, C(0, 0));
    const uint64_t x = p.x.empty() ? 0ULL : p.x[0];
    const uint64_t z = p.z.empty() ? 0ULL : p.z[0];
    static const C i_pows[4] = {C(1, 0), C(0, 1), C(-1, 0), C(0, -1)};
    const C ph = i_pows[p.r & 3];
    for (int col = 0; col < d; ++col) {
        const int zpar = __builtin_popcountll(static_cast<uint64_t>(col) & z) & 1;
        const int row = col ^ static_cast<int>(x);
        m[static_cast<size_t>(row) * d + col] = zpar ? -ph : ph;
    }
    return m;
}

Mat proj_mat(const Mat& P, int sign_bit, int d) {
    Mat m = mat_eye(d);
    const double s = sign_bit ? -0.5 : 0.5;
    for (size_t i = 0; i < m.size(); ++i) m[i] = 0.5 * m[i] + s * P[i];
    return m;
}

Mat rot_pi8_mat(const Mat& P, int a_bit, int d) {
    const C e_ip4(std::cos(kPi / 4.0), std::sin(kPi / 4.0));
    Mat m = mat_eye(d);
    Mat p0 = proj_mat(P, 0, d);
    Mat p1 = proj_mat(P, 1, d);
    for (size_t i = 0; i < m.size(); ++i) m[i] = p0[i] + e_ip4 * p1[i];
    return a_bit ? mat_mul(P, m, d) : m;
}

Mat s_axis_mat(const Mat& P, int s_pow, int d) {
    s_pow &= 3;
    if (s_pow == 0) return mat_eye(d);
    const C ph = (s_pow == 1) ? C(0, 1) : (s_pow == 2) ? C(-1, 0) : C(0, -1);
    Mat p0 = proj_mat(P, 0, d);
    Mat p1 = proj_mat(P, 1, d);
    Mat m(static_cast<size_t>(d) * d, C(0, 0));
    for (size_t i = 0; i < m.size(); ++i) m[i] = p0[i] + ph * p1[i];
    return m;
}

// Exact density-matrix evaluation of P(o=0 | a) for PostGFProgram (small n <= 5, t <= 10).
double dense_prog_prob0(const PostGFProgram& prog, uint64_t a_bits, bool drop_aux = false) {
    const int n = prog.n;
    const int d = 1 << n;
    Mat rho(static_cast<size_t>(d) * d, C(0, 0));
    rho[0] = C(1, 0);
    int u = 0;
    for (const auto& ev : prog.events) {
        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
            const Mat P = pauli_mat(ev.p1, n);
            const Mat U = rot_pi8_mat(P, static_cast<int>((a_bits >> u) & 1ULL), d);
            rho = mat_mul(mat_mul(U, rho, d), mat_dag(U, d), d);
            ++u;
        } else if (!drop_aux) {
            const Mat M = pauli_mat(ev.p1, n);
            const Mat p0 = proj_mat(M, 0, d);
            const Mat p1 = proj_mat(M, 1, d);
            const Mat S = s_axis_mat(pauli_mat(ev.p2, n), ev.s_pow, d);
            const Mat r0 = mat_mul(mat_mul(p0, rho, d), p0, d);
            const Mat r1pre = mat_mul(mat_mul(p1, rho, d), p1, d);
            const Mat r1 = mat_mul(mat_mul(S, r1pre, d), mat_dag(S, d), d);
            for (size_t i = 0; i < rho.size(); ++i) rho[i] = r0[i] + r1[i];
        }
    }
    const Mat O = pauli_mat(prog.O, n);
    const Mat po0 = proj_mat(O, 0, d);
    const Mat pr = mat_mul(po0, rho, d);
    double tr = 0.0;
    for (int i = 0; i < d; ++i) tr += std::real(pr[static_cast<size_t>(i) * d + i]);
    return tr;
}

// Direct statevector simulation of original Clifford+T OpenQASM (n <= 8, m = 1) -> P(c[0] == 0).
double sv_qasm_prob0(const std::string& qasm_text) {
    QuCirc qc = QuCirc::from_text(qasm_text);
    const VerifyResult vr = qc.verify_input_circuit();
    Statevector sv(vr.q_count);
    int meas_q = -1;
    for (const auto& line : vr.circuit_list) {
        if (line.rfind("h ", 0) == 0) {
            sv.h(std::stoi(line.substr(line.find('[') + 1)));
        } else if (line.rfind("s ", 0) == 0) {
            sv.s(std::stoi(line.substr(line.find('[') + 1)));
        } else if (line.rfind("t ", 0) == 0) {
            sv.t(std::stoi(line.substr(line.find('[') + 1)));
        } else if (line.rfind("tdg ", 0) == 0) {
            sv.tdg(std::stoi(line.substr(line.find('[') + 1)));
        } else if (line.rfind("cx ", 0) == 0) {
            const size_t b1 = line.find('[');
            const size_t c = line.find(',');
            const size_t b2 = line.find('[', c);
            sv.cx(std::stoi(line.substr(b1 + 1)), std::stoi(line.substr(b2 + 1)));
        } else if (line.rfind("measure ", 0) == 0 && line.find("c_stab[0]") != std::string::npos) {
            meas_q = std::stoi(line.substr(line.find('[') + 1));
        }
    }
    assert(meas_q >= 0);
    return sv.prob0(meas_q);
}

std::string random_clifford_t_qasm(int n, int depth, bool force_aux_pattern, std::mt19937& rng) {
    std::ostringstream ss;
    ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[1];\n";
    if (force_aux_pattern && n >= 2) {
        // Inject commuting T pair whose product is free (guarantees n_aux >= 1).
        ss << "h q[0];\nh q[1];\nt q[0];\ncx q[1],q[0];\n"
           << ((rng() & 1) ? "tdg" : "t") << " q[0];\ncx q[1],q[0];\n";
    }
    for (int d = 0; d < depth; ++d) {
        const int g = static_cast<int>(rng() % 5);
        const int q0 = static_cast<int>(rng() % n);
        if (g == 0) ss << "h q[" << q0 << "];\n";
        else if (g == 1) ss << "s q[" << q0 << "];\n";
        else if (g == 2) ss << "t q[" << q0 << "];\n";
        else if (g == 3) ss << "tdg q[" << q0 << "];\n";
        else if (n >= 2) {
            int q1 = static_cast<int>(rng() % (n - 1));
            if (q1 >= q0) ++q1;
            ss << "cx q[" << q0 << "],q[" << q1 << "];\n";
        }
    }
    // Ensure at least one T gate in the circuit.
    ss << "t q[0];\n";
    const int mq = static_cast<int>(rng() % n);
    ss << "measure q[" << mq << "] -> c[0];\n";
    return ss.str();
}

std::string strip_to_single_measure(const std::string& path, int q_idx) {
    std::ifstream f(path);
    std::ostringstream out;
    std::string line;
    int creg_n = 1;
    while (std::getline(f, line)) {
        if (line.rfind("creg ", 0) == 0) {
            out << "creg c[1];\n";
            (void)creg_n;
            continue;
        }
        if (line.rfind("measure ", 0) == 0) continue;
        out << line << "\n";
    }
    out << "measure q[" << q_idx << "] -> c[0];\n";
    return out.str();
}

} // namespace

int main() {
    std::cout << "=== test_readout_only_m1 ===\n";

    // Group 1: BigInt / BitVec multi-word & wide-qubit (>256 bits) stress test.
    {
        // 300-qubit pure-Clifford-plus-one-T circuit exercises BitVec heap fallback (>256 bits)
        // for both Pauli x/z and 2*n symplectic vectors (600 bits).
        std::ostringstream ss;
        ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[300];\ncreg c[1];\n";
        ss << "h q[290];\nt q[290];\ncx q[290],q[295];\nh q[295];\nt q[295];\nh q[295];\ncx q[290],q[295];\n";
        ss << "measure q[295] -> c[0];\n";
        QuCirc qc = QuCirc::from_text(ss.str());
        auto ro = compile_readout_only_m1_qasm(qc);
        check(ro.eligible, "G1 wide 300q eligible", ro.skip_reason);
        check(ro.uses_custom_sampler(), "G1 wide 300q custom sampler", ro.method);
        check(ro.w_sim <= 2, "G1 wide 300q w_sim<=2", std::to_string(ro.w_sim));
        auto sr = sample_readout_only_m1(ro, 1000, 42);
        check(sr.count0 + sr.count1 == 1000, "G1 wide 300q shot count");

        // Large-n (>64 aux) dyadic weight test via many independent free-product pairs.
        std::ostringstream sa;
        sa << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[70];\ncreg c[1];\n";
        for (int k = 0; k < 34; ++k) {
            sa << "h q[" << (2 * k) << "];\nh q[" << (2 * k + 1) << "];\n"
               << "t q[" << (2 * k) << "];\ncx q[" << (2 * k + 1) << "],q[" << (2 * k) << "];\n"
               << "t q[" << (2 * k) << "];\ncx q[" << (2 * k + 1) << "],q[" << (2 * k) << "];\n";
        }
        sa << "measure q[0] -> c[0];\n";
        auto ro_wide_aux = compile_readout_only_m1_qasm(QuCirc::from_text(sa.str()));
        check(ro_wide_aux.eligible, "G1 70q wide aux eligible", ro_wide_aux.skip_reason);
        check(ro_wide_aux.uses_custom_sampler() && ro_wide_aux.w_sim <= 2, "G1 70q wide aux width<=2", ro_wide_aux.method);
        std::cout << "  Group 1 (BigInt/BitVec >256-bit & 70q aux): OK\n";
    }

    // Group 2: extract_post_gf_program exactness vs Statevector across aux.qasm + 40 random has_aux circuits.
    {
        const std::string aux_qasm =
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n"
            "h q[0];\nh q[1];\nt q[0];\ncx q[1],q[0];\nt q[0];\ncx q[1],q[0];\nh q[0];\n"
            "measure q[0] -> c[0];\n";
        const auto prog_aux = extract_post_gf_program(QuCirc::from_text(aux_qasm));
        check(prog_aux.eligible && prog_aux.n_aux >= 1, "G2 aux.qasm has n_aux>=1");
        const double p0_sv = sv_qasm_prob0(aux_qasm);
        const double p0_pg = dense_prog_prob0(prog_aux, 0ULL);
        check(std::abs(p0_sv - 0.75) < 1e-12 && std::abs(p0_pg - p0_sv) < 1e-13,
              "G2 aux.qasm exact P(0)=0.75", "sv=" + std::to_string(p0_sv) + " pg=" + std::to_string(p0_pg));

        std::mt19937 rng(20261223);
        int aux_hits = 0;
        double max_err = 0.0;
        int checked = 0;
        for (int trial = 0; trial < 200 && (checked < 40 || aux_hits < 20); ++trial) {
            const int n = 3 + static_cast<int>(rng() % 3); // 3..5
            const int depth = 16 + static_cast<int>(rng() % 18);
            const std::string qt = random_clifford_t_qasm(n, depth, /*force_aux_pattern=*/(aux_hits < 20 || trial < 65), rng);
            const auto prog = extract_post_gf_program(QuCirc::from_text(qt));
            if (!prog.eligible || prog.magic_out > 10) continue;
            if (prog.n_aux > 0) ++aux_hits;
            const double p_sv = sv_qasm_prob0(qt);
            const double p_pg = dense_prog_prob0(prog, 0ULL);
            const double err = std::abs(p_sv - p_pg);
            if (err > max_err) max_err = err;
            check(err <= 1e-13, "G2 extract vs SV trial " + std::to_string(trial),
                  "err=" + std::to_string(err));
            ++checked;
        }
        check(checked >= 30 && aux_hits >= 15, "G2 coverage",
              "checked=" + std::to_string(checked) + " aux_hits=" + std::to_string(aux_hits));
        std::cout << "  Group 2 (extract_post_gf vs SV): " << checked << " circuits ("
                  << aux_hits << " has_aux), max_err=" << std::scientific << max_err << std::defaultfloat << "\n";
    }

    // Group 3: Sparse adjoint Fourier + L1c_aux + L2_fast_aux exactness vs dense POVM + negative control.
    {
        std::mt19937 rng(20261224);
        int checked = 0, neg_caught = 0, neg_tested = 0;
        double max_err = 0.0;
        for (int trial = 0; trial < 150 && checked < 35; ++trial) {
            const int n = 3 + (trial % 2); // 3..4
            const int depth = 10 + static_cast<int>(rng() % 14);
            const std::string qt = random_clifford_t_qasm(n, depth, true, rng);
            const auto prog = extract_post_gf_program(QuCirc::from_text(qt));
            if (!prog.eligible || prog.magic_out == 0 || prog.magic_out > 7) continue;

            const auto diag = run_readout_only_diagnostics_for_test(prog);
            check(diag.fourier_status == "EXACT" || diag.fourier_status == "FAIR_COIN",
                  "G3 fourier status exact", diag.fourier_status);
            if (diag.fourier_status == "CAPPED") continue;

            const int t = prog.magic_out;
            const size_t dim_a = 1ULL << t;
            std::vector<double> mu_dense(dim_a, 0.0);
            for (size_t a = 0; a < dim_a; ++a) {
                mu_dense[a] = 2.0 * dense_prog_prob0(prog, a) - 1.0;
            }
            // Fast Walsh-Hadamard transform of mu_dense.
            std::vector<double> hat_dense = mu_dense;
            for (size_t h = 1; h < dim_a; h <<= 1) {
                for (size_t i = 0; i < dim_a; i += 2 * h) {
                    for (size_t j = i; j < i + h; ++j) {
                        const double u = hat_dense[j];
                        const double v = hat_dense[j + h];
                        hat_dense[j] = u + v;
                        hat_dense[j + h] = u - v;
                    }
                }
            }
            for (double& x : hat_dense) x /= static_cast<double>(dim_a);

            for (size_t s = 0; s < dim_a; ++s) {
                const double err = std::abs(diag.hat_mu_dense[s] - hat_dense[s]);
                if (err > max_err) max_err = err;
                check(err <= 1e-13, "G3 FWHT coeff match trial " + std::to_string(trial) + " s=" + std::to_string(s),
                      "err=" + std::to_string(err));
            }
            // Verify zero false positives in L1c_aux / L2_fast_aux discards and pair classes.
            auto check_sound = [&](const std::string& tag,
                                   const std::vector<int>& discs,
                                   const std::vector<std::vector<int>>& clss) {
                for (int d : discs) {
                    for (size_t s = 0; s < dim_a; ++s) {
                        if ((s >> d) & 1ULL) {
                            check(std::abs(hat_dense[s]) <= 1e-12, "G3 " + tag + " discard sound",
                                  "d=" + std::to_string(d) + " hat=" + std::to_string(hat_dense[s]));
                        }
                    }
                }
                for (const auto& cls : clss) {
                    for (size_t i = 1; i < cls.size(); ++i) {
                        for (size_t s = 0; s < dim_a; ++s) {
                            if ((((s >> cls[0]) ^ (s >> cls[i])) & 1ULL) != 0ULL) {
                                check(std::abs(hat_dense[s]) <= 1e-12, "G3 " + tag + " class sound");
                            }
                        }
                    }
                }
            };
            check_sound("L1c", diag.l1c_discards, diag.l1c_classes);
            if (diag.l2_status == "EXACT") check_sound("L2f", diag.l2_discards, diag.l2_classes);

            if (prog.n_aux > 0) {
                ReadoutOnlyM1Options bad_opts;
                bad_opts.drop_aux_buggy_test = true;
                const auto bad_diag = run_readout_only_diagnostics_for_test(prog, bad_opts);
                double max_bad = 0.0;
                if (bad_diag.hat_mu_dense.size() == dim_a) {
                    for (size_t s = 0; s < dim_a; ++s) {
                        max_bad = std::max(max_bad, std::abs(bad_diag.hat_mu_dense[s] - hat_dense[s]));
                    }
                }
                ++neg_tested;
                if (max_bad > 0.05) ++neg_caught;
            }
            ++checked;
        }
        check(checked >= 20, "G3 sufficient random circuits", std::to_string(checked));
        check(neg_tested > 0 && neg_caught > 0, "G3 negative control drop_aux_buggy caught",
              std::to_string(neg_caught) + "/" + std::to_string(neg_tested));
        std::cout << "  Group 3 (Fourier/L1c/L2f vs dense FWHT): " << checked
                  << " circuits, max_err=" << std::scientific << max_err << std::defaultfloat
                  << ", neg_ctrl caught=" << neg_caught << "/" << neg_tested << "\n";
    }

    // Group 4: stoch_k0 (dyadic has_aux), mix2, and jit_pair_contract exactness + 20k-shot checks.
    {
        std::mt19937 rng(20261225);
        int n_stoch = 0, n_mix2 = 0, n_jit = 0, n_fair = 0;
        double max_jit_err = 0.0, max_z = 0.0;

        // Synthetic guaranteed JIT pair-contract check (allow_mix=false forces Stage 6!).
        for (int trial = 0; trial < 200 && (n_mix2 < 4 || n_jit < 6 || n_stoch < 4); ++trial) {
            const int n = 3 + (trial % 3);
            const int depth = 14 + static_cast<int>(rng() % 22);
            const std::string qt = random_clifford_t_qasm(n, depth, (trial % 2 == 0), rng);
            const auto prog = extract_post_gf_program(QuCirc::from_text(qt));
            if (!prog.eligible || prog.magic_out == 0 || prog.magic_out > 8) continue;

            // Default full pipeline check:
            const auto ro = compile_readout_only_m1(prog);
            if (ro.method == "fair") ++n_fair;
            else if (ro.method == "stoch_k0") ++n_stoch;
            else if (ro.method == "mix2") ++n_mix2;

            if (ro.method == "stoch_k0" || ro.method == "mix2") {
                const double exact_p0 = dense_prog_prob0(prog, 0ULL);
                const double plan_mu = eval_mix_plan_mu_for_test(ro.mix_plan, 0ULL);
                const double plan_p0 = 0.5 * (1.0 + plan_mu);
                check(std::abs(plan_p0 - exact_p0) <= 1e-13,
                      "G4 mix exact p0", "method=" + ro.method + " err=" + std::to_string(std::abs(plan_p0 - exact_p0)));
                // Also verify arbitrary nonzero resource input a_bits on first 3 cases.
                if (n_stoch + n_mix2 <= 6) {
                    const uint64_t a = (trial % 3) + 1;
                    const double ex_a = dense_prog_prob0(prog, a);
                    const double pl_a = 0.5 * (1.0 + eval_mix_plan_mu_for_test(ro.mix_plan, a));
                    check(std::abs(pl_a - ex_a) <= 1e-13, "G4 mix exact p0 on a>0");
                }
                if (n_stoch <= 3 && n_mix2 <= 3) {
                    const auto sr = sample_readout_only_m1(ro, 20000, 100 + trial);
                    const double exact_mu = 2.0 * exact_p0 - 1.0;
                    const double se = std::sqrt(std::max(1e-9, 1.0 - exact_mu * exact_mu) / 20000.0);
                    const double z = std::abs(sr.exp_o() - exact_mu) / se;
                    if (z > max_z) max_z = z;
                    check(z <= 4.0, "G4 mix 20k shots z<=4", "z=" + std::to_string(z));
                    check(sr.w_sim_observed <= 2 && sr.w_ret_observed <= 1, "G4 mix certified width");
                }
            }

            // Force Stage 6 (allow_mix=false) to directly verify compress_pair_spans + JIT + Q_k^perp.
            ReadoutOnlyM1Options jopts;
            jopts.allow_mix = false;
            const auto roj = compile_readout_only_m1(prog, jopts);
            if (roj.method == "jit_pair_contract" && n_jit < 12) {
                ++n_jit;
                const double exact_p0 = dense_prog_prob0(prog, 0ULL);
                const double jit_p0 = eval_jit_contract_prob0_for_test(roj, 0ULL);
                const double err = std::abs(jit_p0 - exact_p0);
                if (err > max_jit_err) max_jit_err = err;
                check(err <= 1e-12, "G4 jit exact prob0", "err=" + std::to_string(err));
                if (n_jit <= 4 || std::abs(2.0 * exact_p0 - 1.0) > 0.05) {
                    const auto sr = sample_readout_only_m1(roj, 20000, 500 + trial);
                    const double exact_mu = 2.0 * exact_p0 - 1.0;
                    const double se = std::sqrt(std::max(1e-9, 1.0 - exact_mu * exact_mu) / 20000.0);
                    const double z = std::abs(sr.exp_o() - exact_mu) / se;
                    if (z > max_z) max_z = z;
                    check(z <= 4.0, "G4 jit 20k shots z<=4", "z=" + std::to_string(z));
                }
            }
        }
        // Regression TR1: biased Bell-pair jit_pair_contract circuit (Z[bw] aliasing bug).
        {
            const std::string tr1_qasm =
                "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n"
                "sdg q[0];\nh q[0];\nt q[0];\nh q[0];\ns q[0];\nt q[0];\nh q[0];\n"
                "h q[1];\ncx q[0],q[1];\ntdg q[1];\ncx q[0],q[1];\nh q[0];\nh q[1];\n"
                "h q[0];\ntdg q[0];\nh q[0];\nsdg q[1];\nh q[1];\ncx q[0],q[1];\n"
                "t q[1];\ncx q[0],q[1];\nh q[1];\ns q[1];\ncx q[0],q[1];\nt q[1];\n"
                "cx q[0],q[1];\nh q[0];\ncx q[0],q[1];\nmeasure q[1] -> c[0];\n";
            const auto prog_tr1 = extract_post_gf_program(QuCirc::from_text(tr1_qasm));
            check(prog_tr1.eligible, "G4 TR1 eligible");
            ReadoutOnlyM1Options jopts;
            jopts.allow_mix = false;
            const auto ro_tr1 = compile_readout_only_m1(prog_tr1, jopts);
            check(ro_tr1.method == "jit_pair_contract" && !ro_tr1.jit_pairs.empty(),
                  "G4 TR1 hits jit_pair_contract with Bell pair");
            const double exact_p0 = dense_prog_prob0(prog_tr1, 0ULL);
            const double exact_mu = 2.0 * exact_p0 - 1.0;
            const auto sr = sample_readout_only_m1(ro_tr1, 20000, 777);
            const double se = std::sqrt(std::max(1e-9, 1.0 - exact_mu * exact_mu) / 20000.0);
            const double z = std::abs(sr.exp_o() - exact_mu) / se;
            check(std::abs(exact_mu) > 0.3 && z <= 4.0, "G4 TR1 jit_pair_contract exact bias",
                  "exact_mu=" + std::to_string(exact_mu) + " emp_mu=" + std::to_string(sr.exp_o()) + " z=" + std::to_string(z));
        }
        check(n_stoch > 0 && n_mix2 > 0 && n_jit > 0, "G4 exercised all samplers",
              "fair=" + std::to_string(n_fair) + " stoch=" + std::to_string(n_stoch) +
              " mix2=" + std::to_string(n_mix2) + " jit=" + std::to_string(n_jit));
        std::cout << "  Group 4 (samplers): fair=" << n_fair << " stoch_k0=" << n_stoch
                  << " mix2=" << n_mix2 << " jit=" << n_jit
                  << ", max_jit_err=" << std::scientific << max_jit_err
                  << std::defaultfloat << ", max_|z|=" << max_z << "\n";
    }

    // Group 5: Real repository benchmark circuits cross-checked against standard MBQC.
    {
        auto check_real_circuit = [&](const std::string& label, const std::string& qasm_text,
                                      int shots, const std::string& expect_method = "") {
            QuCirc qc = QuCirc::from_text(qasm_text);
            const auto ro = compile_readout_only_m1_qasm(qc);
            check(ro.eligible, "G5 real " + label + " eligible", ro.skip_reason);
            if (!expect_method.empty()) {
                check(ro.method == expect_method, "G5 real " + label + " method",
                      "got=" + ro.method + " want=" + expect_method);
            }
            if (!ro.uses_custom_sampler()) {
                std::cout << "    " << label << ": method=" << ro.method
                          << " W_j=" << ro.w_joint << " t_out=" << ro.prog.magic_out
                          << " C2=" << ro.c_mix2 << "\n";
                return;
            }
            const auto rs = sample_readout_only_m1(ro, shots, 777);
            // Cross-check against live MBQC pipeline on identical circuit.
            QuCirc::group_mode_default() = 4;
            complete_readouts_mode() = 3;
            const std::string tmp_dir = "/tmp/pbc_ro_test_tmp/";
            std::filesystem::create_directories(tmp_dir);
            const std::string fname = "real_" + label;
            {
                std::ofstream f(tmp_dir + fname + ".qasm");
                f << qasm_text;
            }
            QuCirc qc_mbqc(tmp_dir, fname);
            const MsiResult msi = qc_mbqc.msi_circuit(tmp_dir, "MSI", false);
            const auto mbqc = run_pbc_mbqc_prebuilt(tmp_dir, fname, "MSI", "O", "R",
                                                    shots, 0, false, -1, 888, 1, false,
                                                    20, SvMode::Compressed, &msi);
            QuCirc::group_mode_default() = 0;
            complete_readouts_mode() = 0;
            int c0_m = 0, c1_m = 0;
            for (const auto& [k, v] : mbqc.histogram) {
                if (k == "0") c0_m += v; else if (k == "1") c1_m += v;
            }
            const double mu_r = rs.exp_o();
            const double mu_m = static_cast<double>(c0_m - c1_m) / static_cast<double>(shots);
            const double p_r = 0.5 * (1.0 + mu_r);
            const double p_m = 0.5 * (1.0 + mu_m);
            const double se_diff = std::sqrt((p_r * (1.0 - p_r) + p_m * (1.0 - p_m) + 1e-9) * 4.0 / shots);
            const double z = std::abs(mu_r - mu_m) / se_diff;
            check(z <= 4.0, "G5 real " + label + " vs MBQC",
                  "ro=" + std::to_string(mu_r) + " mbqc=" + std::to_string(mu_m) + " z=" + std::to_string(z));
            std::cout << "    " << label << ": method=" << ro.method
                      << " W=" << ro.w_joint << "->" << ro.w_sim
                      << " (ret=" << ro.w_ret << ", phys=" << ro.w_phys_held << ")"
                      << " ro=" << std::fixed << std::setprecision(4) << mu_r
                      << " mbqc=" << mu_m << " z=" << z << "\n";
        };

        // five_t (exact k=0 -> stoch_k0 with C_mix1 <= 1 or mix2)
        if (std::filesystem::exists("examples/five_t.qasm")) {
            check_real_circuit("five_t", strip_to_single_measure("examples/five_t.qasm", 0), 20000);
        }
        // heis1d_80_1[q0_Z] (t_out=0, n_aux>0 -> stoch_k0 <O>=+0.5!) & [q40_Z] (3 -> 2 mix2!)
        if (std::filesystem::exists("examples/large/heis1d_80_1.qasm")) {
            check_real_circuit("heis1d_80_1_q0", strip_to_single_measure("examples/large/heis1d_80_1.qasm", 0), 20000, "stoch_k0");
            check_real_circuit("heis1d_80_1_q40", strip_to_single_measure("examples/large/heis1d_80_1.qasm", 40), 20000, "mix2");
        }
        // grover_3_7t[q0] (C_mix2 > 1 -> fallback cleanly)
        if (std::filesystem::exists("circuits/bench/grover/grover_3_7t.qasm")) {
            check_real_circuit("grover_3_7t_q0", strip_to_single_measure("circuits/bench/grover/grover_3_7t.qasm", 0), 2000);
        }
        std::filesystem::remove_all("/tmp/pbc_ro_test_tmp");
        std::cout << "  Group 5 (real benchmark circuits): OK\n";
    }

    // Group 6: Ineligibility & cap safety checks.
    {
        // m > 1 skipped cleanly.
        const std::string m2_qasm =
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\n"
            "t q[0];\nt q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n";
        const auto r_m2 = compile_readout_only_m1_qasm(QuCirc::from_text(m2_qasm));
        check(!r_m2.eligible && r_m2.method == "skipped", "G6 m=2 skipped");

        // Surviving ccz skipped cleanly.
        const std::string ccz_qasm =
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[1];\n"
            "h q[0];\nh q[1];\nh q[2];\nccz q[0],q[1],q[2];\nh q[0];\nmeasure q[0] -> c[0];\n";
        const auto r_ccz = compile_readout_only_m1_qasm(QuCirc::from_text(ccz_qasm));
        check(!r_ccz.eligible && r_ccz.method == "skipped", "G6 ccz skipped");

        // Surviving rz skipped cleanly.
        const std::string rz_qasm =
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n"
            "h q[0];\nrz(0.3) q[0];\nh q[0];\nmeasure q[0] -> c[0];\n";
        const auto r_rz = compile_readout_only_m1_qasm(QuCirc::from_text(rz_qasm));
        check(!r_rz.eligible && r_rz.method == "skipped", "G6 rz skipped");

        // Tiny max_states cap triggers graceful CAPPED without crash.
        std::mt19937 rng(99);
        const std::string hard = random_clifford_t_qasm(5, 45, true, rng);
        ReadoutOnlyM1Options copts;
        copts.max_states_l2 = 2;
        copts.max_states_fourier = 2;
        const auto r_cap = compile_readout_only_m1_qasm(QuCirc::from_text(hard), copts);
        check(r_cap.eligible && (r_cap.l2_capped || r_cap.fourier_capped || r_cap.uses_custom_sampler() || r_cap.method == "fallback"),
              "G6 tiny cap safe");
        std::cout << "  Group 6 (ineligibility & cap safety): OK\n";
    }

    // Group 7: compress_spectators_prog exact parity (random + heis1d_80_1[q40]: 80 -> 4).
    {
        std::mt19937 rng(20261223);
        int n_compressed = 0;
        for (int trial = 0; trial < 20; ++trial) {
            const int n = 4 + (trial % 3);
            const std::string qtxt = random_clifford_t_qasm(n, 10 + (trial % 6), (trial >= 10), rng);
            const auto prog = extract_post_gf_program(QuCirc::from_text(qtxt), false);
            if (!prog.eligible || prog.magic_out == 0) continue;
            const auto cprog = compress_spectators_prog(prog);
            check(cprog.n <= prog.n, "G7 cprog.n <= prog.n");
            if (cprog.n < prog.n) ++n_compressed;
            ReadoutOnlyM1Options o_on, o_off;
            o_on.compress_spectators = true;
            o_off.compress_spectators = false;
            const auto r_on = compile_readout_only_m1(prog, o_on);
            const auto r_off = compile_readout_only_m1(prog, o_off);
            check(r_on.w_joint == r_off.w_joint, "G7 w_joint match");
            check(r_on.has_exact_exp_o == r_off.has_exact_exp_o, "G7 has_exact_exp_o match");
            if (r_on.has_exact_exp_o) {
                check(std::fabs(r_on.exact_exp_o - r_off.exact_exp_o) < 1e-12, "G7 exact_exp_o match");
            }
            if (r_on.has_c_mix && r_off.has_c_mix) {
                check(std::fabs(r_on.c_mix2 - r_off.c_mix2) < 1e-12, "G7 c_mix2 match");
            }
        }
        if (std::filesystem::exists("examples/large/heis1d_80_1.qasm")) {
            const std::string qh = strip_to_single_measure("examples/large/heis1d_80_1.qasm", 40);
            const auto rh = compile_readout_only_m1_qasm(QuCirc::from_text(qh));
            check(rh.d_x == 4 && rh.method == "mix2" && rh.w_sim == 2 &&
                      std::fabs(rh.exact_exp_o - 0.75) < 1e-12,
                  "G7 heis1d_80_1[q40] d_x=4 exact");
        }
        std::cout << "  Group 7 (compress_spectators_prog): compressed=" << n_compressed << "/20 OK\n";
    }

    // Group 8: block_mix2 (SWITCH + TRI) and adapt_block2 exactness + real circuits.
    {
        auto rand_pauli = [](int n, std::mt19937& rng) -> ReadoutOnlyPauli {
            const uint64_t mask = (1ULL << n) - 1ULL;
            uint64_t x = static_cast<uint64_t>(rng()) & mask;
            uint64_t z = static_cast<uint64_t>(rng()) & mask;
            if (x == 0 && z == 0) x = 1ULL << (rng() % static_cast<unsigned>(n));
            const int sgn = static_cast<int>(rng() & 1U);
            const int r = (__builtin_popcountll(x & z) + 2 * sgn) & 3;
            return {{x}, {z}, r};
        };
        std::mt19937 rng(314159);
        int n_blk = 0, n_adp = 0, n_sw = 0, n_tri = 0;
        double max_povm_err = 0.0;
        for (int trial = 0; trial < 2000 && (n_blk < 6 || n_adp < 4 || n_sw == 0 || n_tri == 0); ++trial) {
            const int n = 3;
            const int t_in = 6 + (trial % 3);
            PostGFProgram prog;
            prog.n = n;
            prog.magic_in = t_in;
            prog.magic_out = t_in;
            prog.eligible = true;
            for (int k = 0; k < t_in; ++k) {
                ReadoutOnlyEvent ev;
                ev.kind = ReadoutOnlyEvent::Kind::Magic;
                ev.p1 = rand_pauli(n, rng);
                prog.events.push_back(std::move(ev));
            }
            prog.O = rand_pauli(n, rng);
            const auto ro = compile_readout_only_m1(prog);
            if (ro.method != "block_mix2" && ro.method != "adapt_block2") continue;
            if (ro.method == "block_mix2") {
                if (n_blk >= 6 && (n_sw > 0 || ro.n_block_switch == 0) && (n_tri > 0 || ro.n_block_tri == 0)) continue;
                ++n_blk;
                n_sw += ro.n_block_switch;
                n_tri += ro.n_block_tri;
                check(ro.c_block_le_1 && ro.c_block <= 1.0 + 1e-12, "G8 block_mix2 c_block <= 1");
                check(ro.n_block_switch + ro.n_block_tri >= 1, "G8 block_mix2 used SWITCH/TRI");
            } else {
                if (n_adp >= 4) continue;
                ++n_adp;
            }
            check(ro.w_sim <= 2 && ro.w_ret <= 1, "G8 width <= (2, 1)");
            const auto diag = run_readout_only_diagnostics_for_test(prog);
            const int t = prog.magic_out;
            const uint64_t n_a = 1ULL << t;
            double e_max = 0.0;
            for (uint64_t a = 0; a < n_a; ++a) {
                double mu_ref = 0.0;
                for (uint64_t s = 0; s < n_a; ++s) {
                    const double h = diag.hat_mu_dense[s];
                    if (h != 0.0) mu_ref += (__builtin_popcountll(a & s) & 1) ? -h : h;
                }
                const double mu_p = eval_mix_plan_mu_for_test(ro.mix_plan, a);
                e_max = std::max(e_max, std::fabs(mu_p - mu_ref));
            }
            max_povm_err = std::max(max_povm_err, e_max);
            check(e_max < 1e-12, "G8 POVM err=" + std::to_string(e_max));
            // 20k-shot MC check on first 2 block_mix2 and first 2 adapt_block2 circuits.
            if ((ro.method == "block_mix2" && n_blk <= 2) || (ro.method == "adapt_block2" && n_adp <= 2)) {
                const auto sr = sample_readout_only_m1(ro, 20000, 900 + trial);
                const double se = std::sqrt(std::max(1e-9, 1.0 - ro.exact_exp_o * ro.exact_exp_o) / 20000.0);
                const double z = std::fabs(sr.exp_o() - ro.exact_exp_o) / se;
                check(sr.w_sim_observed <= 2 && sr.w_ret_observed <= 1, "G8 MC width <= (2, 1)");
                check(z <= 3.5, "G8 MC z=" + std::to_string(z));
            }
        }
        check(n_blk > 0 && n_adp > 0 && n_sw > 0 && n_tri > 0, "G8 exercised SWITCH, TRI & adapt_block2",
              "blk=" + std::to_string(n_blk) + " adp=" + std::to_string(n_adp) +
              " sw=" + std::to_string(n_sw) + " tri=" + std::to_string(n_tri));

        // Real circuit: examples/paper/mixed_synth.qasm -> adapt_block2, W: 4 -> 2!
        if (std::filesystem::exists("examples/paper/mixed_synth.qasm")) {
            const QuCirc qc("examples/paper/", "mixed_synth");
            const auto ro = compile_readout_only_m1_qasm(qc);
            check(ro.method == "adapt_block2" && ro.w_joint == 4 && ro.w_sim == 2 && ro.w_ret == 1,
                  "G8 mixed_synth adapt_block2 W: 4->2",
                  "got method=" + ro.method + " w_j=" + std::to_string(ro.w_joint) +
                  " w_sim=" + std::to_string(ro.w_sim));
            const auto sr = sample_readout_only_m1(ro, 20000, 7);
            const double se = std::sqrt(std::max(1e-9, 1.0 - ro.exact_exp_o * ro.exact_exp_o) / 20000.0);
            const double z = std::fabs(sr.exp_o() - ro.exact_exp_o) / se;
            check(sr.w_sim_observed <= 2 && sr.w_ret_observed <= 1 && z <= 3.5,
                  "G8 mixed_synth 20k MC z=" + std::to_string(z));
        }
        // Real circuit: grover_3_7t[q0] -> c_block (2.1875) < c_mix2 (2.4375), clean fallback.
        if (std::filesystem::exists("circuits/bench/grover/grover_3_7t.qasm")) {
            const std::string qg = strip_to_single_measure("circuits/bench/grover/grover_3_7t.qasm", 0);
            const auto rg = compile_readout_only_m1_qasm(QuCirc::from_text(qg));
            check(rg.c_block > 0.0 && rg.c_block < rg.c_mix2 - 0.1 &&
                      std::fabs(rg.c_block - 2.1875) < 1e-6,
                  "G8 grover_3_7t[q0] c_block=2.1875 < c_mix2=2.4375",
                  "got c_block=" + std::to_string(rg.c_block));
        }
        std::filesystem::remove_all("/tmp/pbc_ro_test_tmp");
        std::cout << "  Group 8 (block_mix2 & adapt_block2): blk=" << n_blk << " adp=" << n_adp
                  << " max_povm_err=" << std::scientific << max_povm_err << std::defaultfloat << " OK\n";
    }

    // Group 9: Conservative control-bit upper bound (bound_jit) across stress plans.
    {
        auto label = [](int k) -> ReadoutOnlyPauli {
            const int x = k & 7, z = k >> 3;
            return {{static_cast<uint64_t>(x)}, {static_cast<uint64_t>(z)},
                    __builtin_popcount(x & z) % 4};
        };
        std::mt19937 g(1532);
        int total_plans = 0, exceeded = 0, tight = 0, conservative = 0, probe_misses_h4 = 0;
        for (int h = 0; h < 5; ++h) {
            const int trials = (h == 4) ? 16 : 180;
            for (int j = 0; j < trials; ++j) {
                PostGFProgram p;
                p.eligible = true;
                p.n = 3;
                p.magic_out = (h == 4) ? 12 : (5 + (j % 2));
                p.magic_in = p.magic_out;
                auto gen = [&]() { return label(1 + static_cast<int>(g() % 63)); };
                for (int i = 0; i < p.magic_out; ++i) {
                    p.events.push_back({ReadoutOnlyEvent::Kind::Magic, gen(), {}, 0});
                    if ((h == 1 || h == 3) && (i == 1 || i == 3)) {
                        auto a = gen(), b = gen();
                        while (__builtin_popcountll((a.x[0] & b.z[0]) ^ (a.z[0] & b.x[0])) % 2) {
                            b = gen();
                        }
                        p.events.push_back({ReadoutOnlyEvent::Kind::AuxMeas, a, b, 1});
                        p.n_aux++;
                    }
                }
                p.O = gen();
                std::vector<std::pair<int, int>> pairs;
                if (h == 2 || h == 3) pairs = {{0, 3}};
                if (h == 4) pairs = {{0, 4}, {1, 5}, {2, 6}, {3, 7}};

                const int b = bound_jit_for_test(p, {}, pairs, true, 8);
                if (h != 4) {
                    const int full = bound_jit_for_test(p, {}, pairs, true, 12);
                    check(full <= b, "G9 full control bound <= limit-8 bound");
                }
                const int probe = eval_jit_probe_width_for_test(p, {}, pairs, 8, 7);
                const int mx = sample_jit_width_max_for_test(p, {}, pairs, 100, static_cast<unsigned>(7919 + j));
                if (mx > b) ++exceeded;
                else if (mx == b) ++tight;
                else ++conservative;
                if (h == 4 && probe < mx) ++probe_misses_h4;
                ++total_plans;
            }
        }
        check(exceeded == 0, "G9 bound_jit never exceeded",
              "exceeded=" + std::to_string(exceeded));
        check(tight > 0 && conservative > 0, "G9 bound_jit exercised tight & conservative cases",
              "tight=" + std::to_string(tight) + " conservative=" + std::to_string(conservative));
        std::cout << "  Group 9 (bound_jit stress): plans=" << total_plans
                  << " tight=" << tight << " conservative=" << conservative
                  << " exceeded=" << exceeded << " probe_misses_h4=" << probe_misses_h4 << " OK\n";
    }

    std::cout << "=== RESULT: " << g_pass << " passed, " << g_fail << " failed ===\n";
    return g_fail == 0 ? 0 : 1;
}
