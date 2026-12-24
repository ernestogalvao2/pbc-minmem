// test_task2_ro_m1.cpp — Unit, exactness, and regression tests for B1+B2 readout-only m=1
// integration inside Task 2 (--cap --readout-only-m1).
#include "../src/hybrid_cap.h"
#include "../src/qasm_parser.h"
#include "../src/readout_only_m1.h"

#include <cmath>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "FAIL: " << msg << "\n";
    }
}

std::string write_temp_qasm(const std::filesystem::path& dir, const std::string& name,
                            const std::string& text) {
    std::ofstream f(dir / (name + ".qasm"));
    f << text;
    return name;
}

std::string make_single_meas_from_file(const std::string& path, int target_q) {
    std::ifstream f(path);
    std::string line, out;
    bool got_creg = false;
    while (std::getline(f, line)) {
        if (line.rfind("creg ", 0) == 0) {
            if (!got_creg) {
                out += "creg c[1];\n";
                got_creg = true;
            }
        } else if (line.rfind("measure ", 0) == 0) {
            continue;
        } else {
            out += line + "\n";
        }
    }
    out += "measure q[" + std::to_string(target_q) + "] -> c[0];\n";
    return out;
}

// ---------------------------------------------------------------------------
// Exact dense statevector oracle for PostGFProgram (n <= 6)
// ---------------------------------------------------------------------------
std::vector<std::complex<double>> apply_pauli_sv(const std::vector<std::complex<double>>& psi,
                                                 const ReadoutOnlyPauli& p, int n) {
    const size_t dim = 1ULL << n;
    const uint64_t xmask = p.x.empty() ? 0ULL : p.x[0];
    const uint64_t zmask = p.z.empty() ? 0ULL : p.z[0];
    static constexpr std::complex<double> kIPow[4] = {
        {1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}
    };
    const std::complex<double> ph = kIPow[p.r & 3];
    std::vector<std::complex<double>> out(dim, {0.0, 0.0});
    for (size_t idx = 0; idx < dim; ++idx) {
        const int par = __builtin_popcountll(static_cast<uint64_t>(idx) & zmask) & 1;
        out[idx ^ static_cast<size_t>(xmask)] = (par ? -ph : ph) * psi[idx];
    }
    return out;
}

double sv_exp_post_gf_rec(const PostGFProgram& prog, const std::vector<std::complex<double>>& psi,
                          size_t step) {
    const int n = prog.n;
    const double c = std::cos(M_PI / 8.0);
    const double s = std::sin(M_PI / 8.0);
    constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
    std::vector<std::complex<double>> cur = psi;
    while (step < prog.events.size()) {
        const auto& ev = prog.events[step];
        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
            const auto rpsi = apply_pauli_sv(cur, ev.p1, n);
            for (size_t i = 0; i < cur.size(); ++i) {
                cur[i] = c * cur[i] - std::complex<double>(0.0, s) * rpsi[i];
            }
            ++step;
        } else {
            const auto mpsi = apply_pauli_sv(cur, ev.p1, n);
            std::vector<std::complex<double>> p0(cur.size()), p1(cur.size());
            double prob0 = 0.0, prob1 = 0.0;
            for (size_t i = 0; i < cur.size(); ++i) {
                p0[i] = 0.5 * (cur[i] + mpsi[i]);
                p1[i] = 0.5 * (cur[i] - mpsi[i]);
                prob0 += std::norm(p0[i]);
                prob1 += std::norm(p1[i]);
            }
            double acc = 0.0;
            if (prob0 > 1e-18) acc += sv_exp_post_gf_rec(prog, p0, step + 1);
            if (prob1 > 1e-18) {
                const int sp = ev.s_pow & 3;
                if (sp == 0) {
                    acc += sv_exp_post_gf_rec(prog, p1, step + 1);
                } else {
                    const auto tpsi = apply_pauli_sv(p1, ev.p2, n);
                    std::vector<std::complex<double>> p1r(cur.size());
                    if (sp == 2) {
                        for (size_t i = 0; i < cur.size(); ++i) p1r[i] = -std::complex<double>(0.0, 1.0) * tpsi[i];
                    } else {
                        const double sgn = (sp == 1) ? -1.0 : 1.0;
                        for (size_t i = 0; i < cur.size(); ++i) {
                            p1r[i] = kInvSqrt2 * (p1[i] + std::complex<double>(0.0, sgn) * tpsi[i]);
                        }
                    }
                    acc += sv_exp_post_gf_rec(prog, p1r, step + 1);
                }
            }
            return acc;
        }
    }
    const auto opsi = apply_pauli_sv(cur, prog.O, n);
    double ex = 0.0;
    for (size_t i = 0; i < cur.size(); ++i) {
        ex += (std::conj(cur[i]) * opsi[i]).real();
    }
    return ex;
}

double exact_sv_exp_post_gf(const PostGFProgram& prog) {
    std::vector<std::complex<double>> psi0(1ULL << prog.n, {0.0, 0.0});
    psi0[0] = {1.0, 0.0};
    return sv_exp_post_gf_rec(prog, psi0, 0);
}

ReadoutOnlyPauli random_herm_pauli(int n, std::mt19937_64& rng, bool allow_id = false) {
    const uint64_t mask = (1ULL << n) - 1ULL;
    uint64_t x = 0, z = 0;
    do {
        x = rng() & mask;
        z = rng() & mask;
    } while (!allow_id && x == 0 && z == 0);
    ReadoutOnlyPauli p;
    p.x = {x};
    p.z = {z};
    const int xz = __builtin_popcountll(x & z) & 1;
    p.r = ((rng() & 1ULL) ? 2 : 0) + xz;
    return p;
}

void test_virtualize_magic_event_vs_sv() {
    static constexpr double kW[3] = {0.5, 0.5 * (1.0 - M_SQRT2), M_SQRT1_2};
    std::mt19937_64 rng(20261223ULL);
    double max_err = 0.0;
    int aux_circuits = 0;
    const int n_circ = 30;
    for (int ci = 0; ci < n_circ; ++ci) {
        PostGFProgram prog;
        prog.n = 2 + static_cast<int>(rng() % 3); // n in {2,3,4}
        prog.eligible = true;
        const bool with_aux = (ci < 12) || ((rng() & 1ULL) != 0ULL);
        const int n_ev = 3 + static_cast<int>(rng() % 4);
        int magic_cnt = 0, aux_cnt = 0;
        for (int e = 0; e < n_ev; ++e) {
            const bool is_aux = with_aux && (e == 1 || ((rng() % 3ULL) == 0ULL));
            ReadoutOnlyEvent ev;
            if (is_aux && aux_cnt < 2) {
                ev.kind = ReadoutOnlyEvent::Kind::AuxMeas;
                ev.p1 = random_herm_pauli(prog.n, rng, false);
                ev.p2 = random_herm_pauli(prog.n, rng, false);
                ev.s_pow = 1 + static_cast<int>(rng() % 3);
                ++aux_cnt;
            } else {
                ev.kind = ReadoutOnlyEvent::Kind::Magic;
                ev.p1 = random_herm_pauli(prog.n, rng, false);
                ++magic_cnt;
            }
            prog.events.push_back(ev);
        }
        if (magic_cnt == 0) {
            ReadoutOnlyEvent ev;
            ev.kind = ReadoutOnlyEvent::Kind::Magic;
            ev.p1 = random_herm_pauli(prog.n, rng, false);
            prog.events.push_back(ev);
            ++magic_cnt;
        }
        prog.magic_in = magic_cnt;
        prog.magic_out = magic_cnt;
        prog.n_aux = aux_cnt;
        prog.O = random_herm_pauli(prog.n, rng, false);
        if (aux_cnt > 0) ++aux_circuits;

        const double ref = exact_sv_exp_post_gf(prog);
        const int pick = static_cast<int>(rng() % static_cast<uint64_t>(magic_cnt));
        const auto branches = virtualize_magic_event(prog, pick);
        double sum3 = 0.0;
        for (int ty = 0; ty < 3; ++ty) {
            sum3 += kW[ty] * exact_sv_exp_post_gf(branches[ty]);
            if (branches[ty].magic_out != magic_cnt - 1) {
                check(false, "virtualize_magic_event magic_out mismatch");
            }
        }
        const double err = std::fabs(sum3 - ref);
        if (err > max_err) max_err = err;
        check(err < 1e-14,
              "virtualize_magic_event circ=" + std::to_string(ci) +
              " n=" + std::to_string(prog.n) + " aux=" + std::to_string(aux_cnt) +
              " err=" + std::to_string(err));
    }
    std::cout << "[virtualize_magic_event] " << n_circ << " circuits (" << aux_circuits
              << " with c_aux), max_err=" << std::scientific << max_err << std::defaultfloat << "\n";
}

void test_strip_discards_prog() {
    PostGFProgram prog;
    prog.n = 2;
    prog.eligible = true;
    ReadoutOnlyEvent m0, a0, m1, m2;
    m0.kind = ReadoutOnlyEvent::Kind::Magic;
    m0.p1 = {{1}, {0}, 0};
    a0.kind = ReadoutOnlyEvent::Kind::AuxMeas;
    a0.p1 = {{0}, {1}, 0};
    a0.p2 = {{2}, {0}, 0};
    a0.s_pow = 1;
    m1.kind = ReadoutOnlyEvent::Kind::Magic;
    m1.p1 = {{2}, {0}, 0};
    m2.kind = ReadoutOnlyEvent::Kind::Magic;
    m2.p1 = {{0}, {2}, 0};
    prog.events = {m0, a0, m1, m2};
    prog.magic_in = 3;
    prog.magic_out = 3;
    prog.n_aux = 1;
    prog.O = {{0}, {1}, 0};

    const PostGFProgram stripped = strip_discards_prog(prog, {0, 2});
    check(stripped.magic_out == 1, "strip_discards_prog magic_out == 1");
    check(stripped.n_aux == 1, "strip_discards_prog preserves n_aux");
    check(stripped.events.size() == 2, "strip_discards_prog event count == 2");
    check(stripped.events[0].kind == ReadoutOnlyEvent::Kind::AuxMeas, "strip_discards_prog keeps AuxMeas");
    check(stripped.events[1].kind == ReadoutOnlyEvent::Kind::Magic && stripped.events[1].p1.x[0] == 2,
          "strip_discards_prog keeps magic index 1");
}

double z_score(const cap::CapResult& r, double p_exact) {
    if (r.nr_samples <= 0) return std::fabs(r.probability - p_exact) < 1e-12 ? 0.0 : 1e9;
    // Standard error of p_hat = (1 - mean(xi))/2 where |xi| <= max(1, l1_norm).
    // Note: when xi has constant magnitude L, Var(p_hat) <= L^2 / (4 N).
    // Use empirical SE if sample variance > 0, else worst-case bound.
    double mean_xi = 0.0;
    for (double v : r.xi) mean_xi += v;
    mean_xi /= static_cast<double>(r.nr_samples);
    double var_xi = 0.0;
    for (double v : r.xi) {
        const double d = v - mean_xi;
        var_xi += d * d;
    }
    var_xi /= std::max(1.0, static_cast<double>(r.nr_samples - 1));
    const double se_p = 0.5 * std::sqrt(std::max(var_xi, 1e-12) / static_cast<double>(r.nr_samples));
    return std::fabs(r.probability - p_exact) / se_p;
}

double exact_p1_from_qasm(const std::string& dir, const std::string& name) {
    QuCirc qc(dir, name);
    const PostGFProgram pg = extract_post_gf_program(qc, false);
    const auto ro = compile_readout_only_m1_prog(pg);
    if (!ro.has_exact_exp_o) {
        throw std::runtime_error("no exact_exp_o for " + name);
    }
    return 0.5 * (1.0 - ro.exact_exp_o);
}

void check_bench_case(const std::string& label, const std::string& dir, const std::string& name,
                      int cap, double p_exact, double max_expected_l1, bool expect_ro_used,
                      bool expect_fallback = false, bool check_fair = false,
                      unsigned seed = 42, int threads = 1) {
    cap::CapOptions opt;
    opt.cap = cap;
    opt.precision = 0.05;
    opt.confidence = 0.99;
    opt.opt_sampling = true;
    opt.adaptive = true;
    opt.readout_only_m1 = true;
    opt.ro_force_sample = !check_fair;
    opt.seed = seed;
    opt.num_threads = threads;

    const cap::CapResult r = cap::hybrid_cap(dir, name, opt);
    check(r.ro_eligible, label + " ro_eligible");
    check(r.ro_used == expect_ro_used, label + " ro_used=" + std::to_string(r.ro_used));
    check(r.ro_baseline_fallback == expect_fallback,
          label + " ro_baseline_fallback=" + std::to_string(r.ro_baseline_fallback));
    check(r.live_max <= cap, label + " live_max=" + std::to_string(r.live_max) + " <= cap=" + std::to_string(cap));
    check(r.n_over_cap == 0, label + " n_over_cap=" + std::to_string(r.n_over_cap));
    check(r.l1_norm <= max_expected_l1 + 1e-6,
          label + " l1=" + std::to_string(r.l1_norm) + " <= " + std::to_string(max_expected_l1));
    if (check_fair) {
        check(r.ro_method == "fair" && r.l1_norm == 0.0 && r.nr_samples == 0 &&
                  std::fabs(r.probability - 0.5) < 1e-12 && r.live_max == 0,
              label + " exact FAIR_COIN");
    } else {
        const double z = z_score(r, p_exact);
        check(z <= 3.0, label + " |z|=" + std::to_string(z) + " <= 3.0 (p=" +
                            std::to_string(r.probability) + " vs exact=" + std::to_string(p_exact) + ")");
        std::cout << "  " << std::setw(26) << std::left << label
                  << " method=" << std::setw(18) << r.ro_method
                  << " L1=" << std::fixed << std::setprecision(4) << r.l1_norm
                  << " N=" << std::setw(6) << r.nr_samples
                  << " live=" << r.live_max << "/" << cap
                  << " fair_drop=" << r.ro_fair_dropped
                  << " p=" << r.probability << " (exact=" << p_exact << ", z=" << std::setprecision(2) << z << ")\n";
    }
}

void test_benchmarks_and_regressions() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "pbc_test_task2_ro_m1";
    fs::create_directories(tmp);

    // 1. five_t (cap=1): L1=1.0 vs baseline ~2.768
    const double p_five_t = exact_p1_from_qasm("examples/", "five_t");
    check_bench_case("five_t cap=1", "examples/", "five_t", 1, p_five_t, 1.0, true);

    // 2. e2e_ising8 (cap=1): L1=1.0, exact p1 = 0.3125
    check_bench_case("e2e_ising8 cap=1", "tests/cap/", "e2e_ising8", 1, 0.3125, 1.0, true);

    // 3. mixed_synth (cap=2): adapt_block2 collapses to L1=1.0 (703 shots) vs baseline 3.414!
    const double p_mixed = exact_p1_from_qasm("examples/paper/", "mixed_synth");
    {
        cap::CapOptions base_opt;
        base_opt.cap = 2;
        base_opt.precision = 0.05;
        base_opt.confidence = 0.99;
        base_opt.opt_sampling = true;
        base_opt.adaptive = true;
        base_opt.seed = 42;
        const auto br = cap::hybrid_cap("examples/paper/", "mixed_synth", base_opt);
        check(br.l1_norm > 3.0, "mixed_synth baseline cap=2 L1=" + std::to_string(br.l1_norm));
        check_bench_case("mixed_synth cap=2", "examples/paper/", "mixed_synth", 2, p_mixed, 1.000001, true);
        // Threading determinism check on mixed_synth cap=2 (forced sampling path)
        cap::CapOptions t1 = base_opt, t2 = base_opt;
        t1.readout_only_m1 = true; t1.ro_force_sample = true; t1.num_threads = 1;
        t2.readout_only_m1 = true; t2.ro_force_sample = true; t2.num_threads = 2;
        const auto r1 = cap::hybrid_cap("examples/paper/", "mixed_synth", t1);
        const auto r2 = cap::hybrid_cap("examples/paper/", "mixed_synth", t2);
        check(r1.ro_method == "adapt_block2" && r1.nr_samples == 703,
              "mixed_synth cap=2 uses adapt_block2 N=703 (got " + r1.ro_method +
              " N=" + std::to_string(r1.nr_samples) + ")");
        check(std::fabs(r1.probability - r2.probability) < 1e-12 && r1.nr_samples == r2.nr_samples,
              "mixed_synth cap=2 1-thread vs 2-thread deterministic match");
    }

    // 4. heis1d_80_1[q40] (cap=1, cap=2)
    write_temp_qasm(tmp, "heis80_q40", make_single_meas_from_file("examples/large/heis1d_80_1.qasm", 40));
    const double p_heis = exact_p1_from_qasm(tmp.string() + "/", "heis80_q40");
    check_bench_case("heis1d_80_1[q40] cap=1", tmp.string() + "/", "heis80_q40", 1, p_heis, 1.71, true);
    check_bench_case("heis1d_80_1[q40] cap=2", tmp.string() + "/", "heis80_q40", 2, p_heis, 1.0, true);

    // 5. e2e_ising6x3 (cap=2: RO wins or ties; cap=3: strict no-regression guard falls back to baseline L1=1.0)
    check_bench_case("e2e_ising6x3 cap=2", "tests/cap/", "e2e_ising6x3", 2, 0.392276701303609, 2.0, true);
    check_bench_case("e2e_ising6x3 cap=3", "tests/cap/", "e2e_ising6x3", 3, 0.392276701303609, 1.0, false, true);

    // 6. Exact FAIR_COIN circuit (t_out > 0, all mu(a) == 0): find deterministically in C++.
    {
        std::mt19937 frng(20261225u);
        std::string fair_qasm;
        for (int trial = 0; trial < 300; ++trial) {
            const int nq = 3 + (trial % 2);
            std::ostringstream qs;
            qs << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
               << "qreg q[" << nq << "];\ncreg c[1];\n";
            const int depth = 12 + static_cast<int>(frng() % 18);
            for (int d = 0; d < depth; ++d) {
                const int r = static_cast<int>(frng() % 10);
                if (r < 2) qs << "h q[" << (frng() % static_cast<unsigned>(nq)) << "];\n";
                else if (r < 3) qs << "s q[" << (frng() % static_cast<unsigned>(nq)) << "];\n";
                else if (r < 6) qs << "t q[" << (frng() % static_cast<unsigned>(nq)) << "];\n";
                else {
                    const int a = static_cast<int>(frng() % static_cast<unsigned>(nq));
                    int b = static_cast<int>(frng() % static_cast<unsigned>(nq - 1));
                    if (b >= a) ++b;
                    qs << "cx q[" << a << "],q[" << b << "];\n";
                }
            }
            qs << "measure q[" << (frng() % static_cast<unsigned>(nq)) << "] -> c[0];\n";
            const std::string txt = qs.str();
            const PostGFProgram pg = extract_post_gf_program(QuCirc::from_text(txt), false);
            if (!pg.eligible || pg.magic_out == 0) continue;
            const auto ro = compile_readout_only_m1_prog(pg);
            if (ro.method == "fair") {
                fair_qasm = txt;
                break;
            }
        }
        check(!fair_qasm.empty(), "found deterministic FAIR_COIN circuit with t_out > 0");
        if (!fair_qasm.empty()) {
            write_temp_qasm(tmp, "fair_coin_nt", fair_qasm);
            check_bench_case("fair_coin_nt cap=0", tmp.string() + "/", "fair_coin_nt", 0, 0.5, 0.0, true, false, true);
        }
    }

    // 7. Ineligible native CS (m=1) circuit -> clean skip & standard hybrid_cap fallback.
    //    Use two CS gates separated by Hadamards so CS survives free_group_pass.
    write_temp_qasm(tmp, "cs_m1",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
        "qreg q[3];\ncreg c[1];\n"
        "h q[0];\nh q[1];\nh q[2];\n"
        "cs q[0],q[1];\ncs q[1],q[2];\n"
        "h q[0];\nh q[1];\nh q[2];\n"
        "cs q[0],q[2];\n"
        "h q[0];\ncx q[0],q[1];\ncx q[1],q[2];\n"
        "measure q[2] -> c[0];\n");
    {
        cap::CapOptions opt;
        opt.cap = 2;
        opt.precision = 0.05;
        opt.confidence = 0.99;
        opt.opt_sampling = true;
        opt.readout_only_m1 = true;
        opt.seed = 7;
        const auto r = cap::hybrid_cap(tmp.string() + "/", "cs_m1", opt);
        check(!r.ro_eligible && !r.ro_used && r.ro_method == "skipped" && !r.ro_skip_reason.empty(),
              "cs_m1 native CS skipped cleanly: method=" + r.ro_method + " reason=" + r.ro_skip_reason);
        check(r.live_max <= 2 && r.n_over_cap == 0, "cs_m1 fallback respects cap=2");
    }

    // 8. Ineligible native CCZ (m=1) circuit -> clean skip & standard hybrid_cap fallback.
    write_temp_qasm(tmp, "ccz_m1",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
        "qreg q[3];\ncreg c[1];\n"
        "h q[0];\nh q[1];\nh q[2];\nccz q[0],q[1],q[2];\n"
        "h q[0];\nh q[1];\nh q[2];\nccz q[0],q[1],q[2];\n"
        "h q[0];\ncx q[0],q[1];\ncx q[1],q[2];\n"
        "measure q[2] -> c[0];\n");
    {
        cap::CapOptions opt;
        opt.cap = 3;
        opt.precision = 0.05;
        opt.confidence = 0.99;
        opt.opt_sampling = true;
        opt.readout_only_m1 = true;
        opt.seed = 7;
        const auto r = cap::hybrid_cap(tmp.string() + "/", "ccz_m1", opt);
        check(!r.ro_eligible && !r.ro_used && r.ro_method == "skipped" && !r.ro_skip_reason.empty(),
              "ccz_m1 native CCZ skipped cleanly: method=" + r.ro_method + " reason=" + r.ro_skip_reason);
        check(r.live_max <= 3 && r.n_over_cap == 0, "ccz_m1 fallback respects cap=3");
    }

    // 9. FAIR_DROP inside Layer 2 adaptive tree (fc_parity exercises fair_dropped > 0).
    write_temp_qasm(tmp, "fc_parity",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
        "qreg q[2];\ncreg c[1];\n"
        "h q[0];\nh q[1];\n"
        "t q[0];\nh q[0];\nt q[1];\nh q[1];\n"
        "cx q[0],q[1];\nt q[1];\nh q[1];\ncx q[1],q[0];\n"
        "measure q[0] -> c[0];\n");
    {
        cap::CapOptions opt;
        opt.cap = 0;
        opt.precision = 0.05;
        opt.confidence = 0.99;
        opt.opt_sampling = true;
        opt.adaptive = true;
        opt.readout_only_m1 = true;
        opt.ro_force_sample = true;
        opt.seed = 42;
        const auto r = cap::hybrid_cap(tmp.string() + "/", "fc_parity", opt);
        const double p_exact = exact_p1_from_qasm(tmp.string() + "/", "fc_parity");
        check(r.ro_used && r.ro_method == "ro_adaptive_tree" && r.ro_fair_dropped >= 1,
              "fc_parity Layer 2 FAIR_DROP active: fair_dropped=" + std::to_string(r.ro_fair_dropped));
        check(r.live_max == 0 && r.n_over_cap == 0, "fc_parity cap=0 live_max=0");
        check(z_score(r, p_exact) <= 3.0, "fc_parity |z| <= 3.0");
        check(r.rus_guarantee_valid && std::fabs(r.rus_stat_precision - opt.precision) < 1e-12 &&
                  r.static_samples_ref_status == "not_computed",
              "fc_parity Layer 2 RUS stat precision and static_samples_ref_status set cleanly");
    }

    // 10. S2 regression: seed independence, identical-seed replay, and 1T vs 4T bit-identity
    //     for both Layer 1 (direct RO, five_t) and Layer 2 (ro_adaptive_tree, fc_parity).
    {
        // Layer 1 (direct RO): five_t
        cap::CapOptions opt1;
        opt1.cap = 2;
        opt1.precision = 0.05;
        opt1.confidence = 0.95;
        opt1.opt_sampling = true;
        opt1.adaptive = true;
        opt1.readout_only_m1 = true;
        opt1.ro_force_sample = true;
        opt1.num_threads = 1;
        std::set<double> probs1;
        cap::CapResult r1_s1, r1_s2;
        for (unsigned sd = 1; sd <= 20; ++sd) {
            opt1.seed = sd;
            auto rr = cap::hybrid_cap("examples/", "five_t", opt1);
            probs1.insert(rr.probability);
            if (sd == 1) r1_s1 = rr;
            if (sd == 2) r1_s2 = rr;
        }
        int shifted_eq1 = 0;
        const size_t cmp1 = std::min(r1_s1.xi.size() - 1, r1_s2.xi.size());
        for (size_t i = 0; i < cmp1; ++i) {
            if (r1_s1.xi[i + 1] == r1_s2.xi[i]) ++shifted_eq1;
        }
        check(shifted_eq1 < static_cast<int>(0.8 * static_cast<double>(cmp1)),
              "S2 Layer 1 adjacent seeds do not collide on shifted index: " +
                  std::to_string(shifted_eq1) + "/" + std::to_string(cmp1));
        check(probs1.size() > 3,
              "S2 Layer 1 seeds 1..20 produce distinct estimates: unique=" + std::to_string(probs1.size()));
        check(r1_s1.rus_guarantee_valid && std::fabs(r1_s1.rus_stat_precision - opt1.precision) < 1e-12 &&
                  r1_s1.static_samples_ref_status == "not_computed",
              "five_t Layer 1 RUS stat precision and static_samples_ref_status set cleanly");

        opt1.seed = 7;
        opt1.num_threads = 1;
        const auto l1_a = cap::hybrid_cap("examples/", "five_t", opt1);
        const auto l1_b = cap::hybrid_cap("examples/", "five_t", opt1);
        opt1.num_threads = 4;
        const auto l1_4t = cap::hybrid_cap("examples/", "five_t", opt1);
        check(l1_a.probability == l1_b.probability && l1_a.xi == l1_b.xi,
              "S2 Layer 1 identical-seed replay is deterministic");
        check(l1_a.probability == l1_4t.probability && l1_a.xi == l1_4t.xi,
              "S2 Layer 1 1-thread vs 4-thread bit-identical");

        // Layer 2 (adaptive tree): fc_parity
        cap::CapOptions opt2;
        opt2.cap = 0;
        opt2.precision = 0.05;
        opt2.confidence = 0.99;
        opt2.opt_sampling = true;
        opt2.adaptive = true;
        opt2.readout_only_m1 = true;
        opt2.ro_force_sample = true;
        opt2.num_threads = 1;
        std::set<double> probs2;
        cap::CapResult r2_s1, r2_s2;
        for (unsigned sd = 1; sd <= 10; ++sd) {
            opt2.seed = sd;
            auto rr = cap::hybrid_cap(tmp.string() + "/", "fc_parity", opt2);
            probs2.insert(rr.probability);
            if (sd == 1) r2_s1 = rr;
            if (sd == 2) r2_s2 = rr;
        }
        int shifted_eq2 = 0;
        const size_t cmp2 = std::min(r2_s1.xi.size() - 1, r2_s2.xi.size());
        for (size_t i = 0; i < cmp2; ++i) {
            if (r2_s1.xi[i + 1] == r2_s2.xi[i]) ++shifted_eq2;
        }
        check(shifted_eq2 < static_cast<int>(0.8 * static_cast<double>(cmp2)),
              "S2 Layer 2 adjacent seeds do not collide on shifted index: " +
                  std::to_string(shifted_eq2) + "/" + std::to_string(cmp2));
        check(probs2.size() > 3,
              "S2 Layer 2 seeds 1..10 produce distinct estimates: unique=" + std::to_string(probs2.size()));

        opt2.seed = 7;
        opt2.num_threads = 1;
        const auto l2_a = cap::hybrid_cap(tmp.string() + "/", "fc_parity", opt2);
        const auto l2_b = cap::hybrid_cap(tmp.string() + "/", "fc_parity", opt2);
        opt2.num_threads = 4;
        const auto l2_4t = cap::hybrid_cap(tmp.string() + "/", "fc_parity", opt2);
        check(l2_a.probability == l2_b.probability && l2_a.xi == l2_b.xi,
              "S2 Layer 2 identical-seed replay is deterministic");
        check(l2_a.probability == l2_4t.probability && l2_a.xi == l2_4t.xi,
              "S2 Layer 2 1-thread vs 4-thread bit-identical");
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

void test_exact_fourier_zero_shot() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "pbc_test_task2_ro_exact";
    fs::create_directories(tmp);

    auto check_exact_case = [&](const std::string& label, const std::string& dir,
                                const std::string& name, int cap,
                                const std::string& want_a, const std::string& want_b, int want_d,
                                double want_p1, const std::string& want_method = "exact_fourier") {
        cap::CapOptions opt;
        opt.cap = cap;
        opt.precision = 0.05;
        opt.confidence = 0.99;
        opt.opt_sampling = true;
        opt.adaptive = true;
        opt.readout_only_m1 = true;
        opt.seed = 42;
        const cap::CapResult r = cap::hybrid_cap(dir, name, opt);
        check(r.ro_eligible && r.ro_used && r.ro_exact_mean,
              label + " exact_mean flag set");
        check(r.ro_method == want_method,
              label + " method=" + r.ro_method + " (want " + want_method + ")");
        check(r.nr_samples == 0 && r.xi.empty() && r.live_max == 0 && r.n_over_cap == 0 &&
                  r.l1_norm == 0.0 && r.n_compiled == 0 && r.worst_reg == 0,
              label + " zero shots, zero live qubits, empty xi");
        check(r.ro_exact_mu_a_hex == want_a && r.ro_exact_mu_b_hex == want_b &&
                  r.ro_exact_mu_exp2 == want_d,
              label + " triple=(" + r.ro_exact_mu_a_hex + "," + r.ro_exact_mu_b_hex + ",2^" +
                  std::to_string(r.ro_exact_mu_exp2) + ") want (" + want_a + "," + want_b +
                  ",2^" + std::to_string(want_d) + ")");
        check(std::fabs(r.probability - want_p1) < 1e-14,
              label + " p1=" + std::to_string(r.probability) + " want " + std::to_string(want_p1));
        check(r.rus_guarantee_valid && std::fabs(r.rus_stat_precision - opt.precision) < 1e-12 &&
                  r.static_samples_ref_status == "not_computed",
              label + " metadata fields set cleanly");
        std::cout << "  [exact] " << std::setw(22) << std::left << label
                  << " (" << r.ro_exact_mu_a_hex << "," << r.ro_exact_mu_b_hex << ",2^"
                  << r.ro_exact_mu_exp2 << ") p1=" << std::setprecision(12) << r.probability
                  << " peak=" << r.ro_fourier_peak_entries << "\n";
    };

    // Verified exact Z[sqrt(2)]/2^D triples matching Session 5 independent check table.
    check_exact_case("five_t cap=0", "examples/", "five_t", 0, "1", "0", 2, 0.375);
    check_exact_case("e2e_ising8 cap=1", "tests/cap/", "e2e_ising8", 1, "3", "0", 3, 0.3125);
    check_exact_case("mixed_synth cap=0", "examples/paper/", "mixed_synth", 0,
                     "0", "-1", 3, 0.5 * (1.0 + M_SQRT2 / 8.0));
    write_temp_qasm(tmp, "heis80_q40", make_single_meas_from_file("examples/large/heis1d_80_1.qasm", 40));
    check_exact_case("heis1d_80_1[q40] c=1", tmp.string() + "/", "heis80_q40", 1, "3", "0", 2, 0.125);
    check_exact_case("e2e_ising6x3 cap=1", "tests/cap/", "e2e_ising6x3", 1,
                     "0", "27", 8, 0.5 * (1.0 - 39.0 * M_SQRT2 / 256.0));

    // Exact triv0 endpoints: T gate on an unread qubit survives T-opt, then free_group deletes it
    // leaving t_out=0, n_aux=0 (method="triv0") with deterministic 0 and deterministic 1.
    write_temp_qasm(tmp, "det0",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n"
        "h q[1];\nt q[1];\nh q[1];\nmeasure q[0] -> c[0];\n");
    write_temp_qasm(tmp, "det1",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n"
        "x q[0];\nh q[1];\nt q[1];\nh q[1];\nmeasure q[0] -> c[0];\n");
    check_exact_case("det0 triv0", tmp.string() + "/", "det0", 0, "1", "0", 0, 0.0, "triv0");
    check_exact_case("det1 triv0", tmp.string() + "/", "det1", 0, "-1", "0", 0, 1.0, "triv0");

    // Non-fair circuit with exact zero ideal mean (tests exact (0,0,0) cancellation with zero noise).
    // R0=X0 (+pi/4), R1=Z0 X1 (+pi/4), R2=Y0 X2 (+pi/4), R3=X0 (-pi/4), readout O=Y0:
    // on ideal inputs (Y0,Z0) becomes (-1/2, 1/2) before R3, so R3 cancels <Y0> = -1/(2sqrt2)+1/(2sqrt2) = 0,
    // while flipping port 3 gives <Y0> != 0 (so method="exact_fourier", not "fair").
    write_temp_qasm(tmp, "zero_cancel",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[1];\n"
        "h q[0];\nt q[0];\nh q[0];\n"
        "h q[1];\ncx q[0],q[1];\nt q[1];\ncx q[0],q[1];\nh q[1];\n"
        "sdg q[0];\nh q[0];\nh q[2];\ncx q[0],q[2];\nt q[2];\ncx q[0],q[2];\nh q[2];\nh q[0];\ns q[0];\n"
        "h q[0];\ntdg q[0];\nh q[0];\n"
        "sdg q[0];\nh q[0];\nmeasure q[0] -> c[0];\n");
    {
        cap::CapOptions opt;
        opt.cap = 0;
        opt.precision = 0.05;
        opt.confidence = 0.99;
        opt.readout_only_m1 = true;
        const auto r = cap::hybrid_cap(tmp.string() + "/", "zero_cancel", opt);
        check(r.ro_exact_mean && r.ro_method == "exact_fourier" &&
                  r.ro_exact_mu_a_hex == "0" && r.ro_exact_mu_b_hex == "0" &&
                  r.ro_exact_mu_exp2 == 0 && r.probability == 0.5 && r.nr_samples == 0,
              "zero_cancel returns exact_fourier (0,0,0) and p1=0.5 with zero floating noise (got method=" +
                  r.ro_method + " a=" + r.ro_exact_mu_a_hex + " b=" + r.ro_exact_mu_b_hex +
                  " p1=" + std::to_string(r.probability) + ")");
    }

    // Capped Fourier spectrum MUST NOT return ro_exact_mean (must fall back to sampling).
    {
        cap::CapOptions opt;
        opt.cap = 2;
        opt.precision = 0.05;
        opt.confidence = 0.99;
        opt.opt_sampling = true;
        opt.adaptive = true;
        opt.readout_only_m1 = true;
        opt.ro_max_states = 5; // below e2e_ising6x3 peak entries (42)
        opt.seed = 42;
        const auto r = cap::hybrid_cap("tests/cap/", "e2e_ising6x3", opt);
        check(!r.ro_exact_mean && r.nr_samples > 0 && r.live_max <= 2 && r.n_over_cap == 0,
              "capped ro_max_states=5 does not fabricate exact_mean and falls back safely");
    }

    // Option validation must still reject invalid precision/confidence even on exact circuits.
    for (double bad_p : {0.0, -0.1, 1.0, 1.5}) {
        cap::CapOptions opt;
        opt.cap = 1;
        opt.precision = bad_p;
        opt.confidence = 0.99;
        opt.readout_only_m1 = true;
        bool threw = false;
        try { (void)cap::hybrid_cap("examples/", "five_t", opt); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "invalid precision=" + std::to_string(bad_p) + " rejected on exact path");
    }
    for (double bad_c : {0.0, -0.5, 1.0, 1.5}) {
        cap::CapOptions opt;
        opt.cap = 1;
        opt.precision = 0.05;
        opt.confidence = bad_c;
        opt.readout_only_m1 = true;
        bool threw = false;
        try { (void)cap::hybrid_cap("examples/", "five_t", opt); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "invalid confidence=" + std::to_string(bad_c) + " rejected on exact path");
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

} // namespace

int main() {
    std::cout << "=== test_task2_ro_m1 ===\n";
    test_virtualize_magic_event_vs_sv();
    test_strip_discards_prog();
    test_exact_fourier_zero_shot();
    test_benchmarks_and_regressions();
    std::cout << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
