// test_rus.cpp — [magic fork, M5] arbitrary-angle rotations rz / p / u1 by
// repeat-until-success (RUS) gadget ladders.
//
// Group 1: angle expressions and dyadic analysis.
// Group 2: multiples of pi/4 are rewritten as Clifford+T (MSI identical to t / s / tdg input).
// Group 3: ladder structure (rungs, conditions, final Clifford / rusfail).
// Group 4: random circuits with rotations (+ T, CCX) vs exact simulation, both
//          pipelines (statevector with lazily activated rungs), string == MBQC shot by
//          shot, ladder failures actually exercised; circuits that reach the end of
//          the ladder (final Clifford correction) with known probability.
// Group 5: capped ladders count their failures; guards for paths without RUS support.
// Group 6: [#2] compressed statevector -- same shots as the lazy (RUS) and eager
//          (no rotations) representations for the same seed; benchmark instances the
//          lazy representation could not hold vs exact; live register <= q + block.
// Group 7: [2026-12-02] rotation merging in the T-count optimizer -- random circuits
//          full of merge opportunities (rotation next to rotation / T / T† / S, across
//          CNOT controls, on |0>, before a measurement, pairs summing to Clifford+T)
//          vs exact, both pipelines; merges happen and ladder failures occur.

#include "../src/gadgets.h"
#include "../src/graph_pbc.h"
#include "../src/lc_optimizer.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/statevector.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

static int tests_run = 0, tests_passed = 0;
#define TEST(name) do { ++tests_run; printf("  %-62s ", (name)); fflush(stdout); } while (0)
#define PASS() do { ++tests_passed; printf("OK\n"); } while (0)

static const std::string DIR = "build/test_rus_tmp/";
static const double P_MIN = 1e-4;
static const double PI = 3.14159265358979323846;

static bool sw(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }
static std::string q(int i) { return "q[" + std::to_string(i) + "]"; }

static void write_circuit(const std::string& name, int n, const std::vector<std::string>& body) {
    std::filesystem::create_directories(DIR);
    std::ofstream f(DIR + name + ".qasm");
    f << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (const auto& l : body) f << l << ";\n";
    for (int i = 0; i < n; ++i) f << "measure q[" << i << "] -> c[" << i << "];\n";
}

// ── exact simulation of the input circuit ────────────────────────────────────

static std::vector<int> operands(const std::string& line) {
    std::vector<int> out;
    size_t p = line.find(") ") != std::string::npos && line.find('(') < line.find(' ')
                   ? line.find(") ") : 0;   // skip an angle "( ... )"
    while ((p = line.find('[', p)) != std::string::npos) {
        auto r = line.find(']', p);
        out.push_back(std::stoi(line.substr(p + 1, r - p - 1)));
        p = r;
    }
    return out;
}

static void phase_all_one(Statevector& sv, const std::vector<int>& qs, Statevector::Complex ph) {
    int mask = 0;
    for (int x : qs) mask |= 1 << x;
    for (int i = 0; i < sv.dim(); ++i)
        if ((i & mask) == mask) sv.amps[i] *= ph;
}

static std::map<std::string, double> simulate_exact(const std::string& name) {
    std::ifstream f(DIR + name + ".qasm");
    std::string line;
    int n = 0;
    std::vector<std::string> lines;
    while (std::getline(f, line)) {
        if (sw(line, "qreg ")) n = operands(line)[0];
        lines.push_back(line);
    }
    Statevector sv(n);
    std::vector<int> meas;
    for (const auto& l : lines) {
        if (sw(l, "OPENQASM") || sw(l, "include") || sw(l, "qreg") || sw(l, "creg")) continue;
        auto o = operands(l);
        if (sw(l, "h "))          sv.h(o[0]);
        else if (sw(l, "s "))     sv.s(o[0]);
        else if (sw(l, "t "))     sv.t(o[0]);
        else if (sw(l, "tdg "))   sv.tdg(o[0]);
        else if (sw(l, "cx "))    sv.cx(o[0], o[1]);
        else if (sw(l, "ccx ")) { sv.h(o[2]); phase_all_one(sv, {o[0], o[1], o[2]}, {-1, 0}); sv.h(o[2]); }
        else if (sw(l, "rz(") || sw(l, "p(") || sw(l, "u1(")) {
            auto lp = l.find('('), rp = l.find(") ");
            double th = parse_angle(l.substr(lp + 1, rp - lp - 1));
            phase_all_one(sv, {o[0]}, std::polar(1.0, th));
        }
        else if (sw(l, "measure ")) meas.push_back(o[0]);
        else throw std::runtime_error("simulate_exact: unknown line " + l);
    }
    std::map<std::string, double> probs;
    for (int i = 0; i < sv.dim(); ++i) {
        double p = std::norm(sv.amps[i]);
        if (p < 1e-15) continue;
        std::string bits(meas.size(), '0');
        for (size_t m = 0; m < meas.size(); ++m)
            if (i & (1 << meas[m])) bits[m] = '1';
        probs[bits] += p;
    }
    return probs;
}

// ── chi-squared (rare bins pooled) ───────────────────────────────────────────

static double lower_gamma_reg(double a, double x) {
    if (x <= 0.0) return 0.0;
    double term = 1.0 / a, sum = term;
    for (int k = 1; k < 500; ++k) {
        term *= x / (a + k);
        sum += term;
        if (std::abs(term) < 1e-15 * std::abs(sum)) break;
    }
    return std::exp(a * std::log(x) - x - std::lgamma(a) + std::log(sum));
}

static double chi2_pvalue(double chi2, int dof) {
    if (chi2 <= 0.0) return 1.0;
    double a = dof / 2.0, x = chi2 / 2.0;
    if (x < a + 1.0) return 1.0 - lower_gamma_reg(a, x);
    double k = dof, cube = std::cbrt(chi2 / k);
    double mu = 1.0 - 2.0 / (9.0 * k), sigma = std::sqrt(2.0 / (9.0 * k));
    return 0.5 * std::erfc((cube - mu) / sigma / std::sqrt(2.0));
}

static double chi2_p(const std::map<std::string, double>& exact,
                     const std::map<std::string, int>& hist, int shots) {
    for (const auto& [o, c] : hist)
        if (!exact.count(o) || exact.at(o) < 1e-12) return 0.0;
    double chi2 = 0, rare_e = 0, rare_o = 0;
    int bins = 0;
    for (const auto& [o, p] : exact) {
        double e = p * shots, obs = hist.count(o) ? hist.at(o) : 0;
        if (e < 5) { rare_e += e; rare_o += obs; continue; }
        chi2 += (obs - e) * (obs - e) / e;
        ++bins;
    }
    if (rare_e > 0) { chi2 += (rare_o - rare_e) * (rare_o - rare_e) / std::max(rare_e, 1e-9); ++bins; }
    if (bins <= 1) return 1.0;
    return chi2_pvalue(chi2, bins - 1);
}

static PbcResult pbc(const std::string& name, int shots, unsigned seed, bool mbqc,
                     bool dummy = false, int cap = 20, SvMode mode = SvMode::Auto) {
    if (mbqc)
        return run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", shots, 0, dummy, -1, seed, 1, false,
                            cap, mode);
    return run_pbc(DIR, name, "MSI_" + name, "", "", shots, 0, dummy, -1, seed, 1, false, cap,
                   mode);
}

static MsiResult msi_of(const std::string& name, int cap = 20) {
    QuCirc qc(DIR, name);
    qc.set_rus_cap(cap);
    return qc.msi_circuit("", "");
}

// ── Group 1 ──────────────────────────────────────────────────────────────────

void test_angles() {
    TEST("angle expressions and dyadic analysis");
    auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    assert(near(parse_angle("pi/8"), PI / 8));
    assert(near(parse_angle("-3*pi/16"), -3 * PI / 16));
    assert(near(parse_angle("(pi+pi)/4"), PI / 2));
    assert(near(parse_angle(" 0.3 "), 0.3));
    assert(near(parse_angle("1e-2"), 0.01));
    assert(near(parse_angle("2*pi + pi/4"), 2 * PI + PI / 4));
    for (const char* bad : {"pi/", "abc", "", "(pi", "pi pi"}) {
        bool threw = false;
        try { parse_angle(bad); } catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    }
    long long a = -1;
    assert(dyadic_angle(PI / 8, &a, nullptr) == 3 && a == 1);
    assert(dyadic_angle(-PI / 8, &a, nullptr) == 3 && a == 15);     // 15 pi / 8
    assert(dyadic_angle(3 * PI / 16, &a, nullptr) == 4 && a == 3);
    assert(dyadic_angle(PI / 4, &a, nullptr) == 2 && a == 1);
    assert(dyadic_angle(PI, &a, nullptr) == 0 && a == 1);
    assert(dyadic_angle(0.0, &a, nullptr) == 0 && a == 0);
    assert(dyadic_angle(4 * PI + PI / 2, &a, nullptr) == 1 && a == 1);
    assert(dyadic_angle(0.3, &a, nullptr) == -1);
    assert(dyadic_angle(1.0, &a, nullptr) == -1);
    PASS();
}

// ── Group 2 ──────────────────────────────────────────────────────────────────

void test_canonical() {
    TEST("rz/p/u1 at multiples of pi/4 == t, s, tdg input (same MSI)");
    const std::vector<std::pair<std::string, std::vector<std::string>>> cases = {
        {"rz(pi/4)", {"t"}}, {"rz(-pi/4)", {"tdg"}}, {"p(pi/2)", {"s"}},
        {"u1(pi)", {"s", "s"}}, {"rz(3*pi/4)", {"s", "t"}}, {"p(-pi/2)", {"s", "s", "s"}},
        {"u1(9*pi/4)", {"t"}}};
    int idx = 0;
    for (const auto& [rot, gates] : cases) {
        std::vector<std::string> a = {"h " + q(0), "t " + q(1), "h " + q(1), "cx " + q(0) + "," + q(1),
                                      rot + " " + q(0), "h " + q(0), "cx " + q(1) + "," + q(0)};
        std::vector<std::string> b = {"h " + q(0), "t " + q(1), "h " + q(1), "cx " + q(0) + "," + q(1)};
        for (const auto& g : gates) b.push_back(g + " " + q(0));
        b.push_back("h " + q(0));
        b.push_back("cx " + q(1) + "," + q(0));
        std::string na = "canon_a" + std::to_string(idx), nb = "canon_b" + std::to_string(idx++);
        write_circuit(na, 2, a);
        write_circuit(nb, 2, b);
        auto ma = msi_of(na), mb = msi_of(nb);
        assert(ma.n_rot == 0 && ma.n_rus_qubits == 0);
        assert(ma.circuit_list == mb.circuit_list && ma.t_count == mb.t_count);
    }
    write_circuit("canon_cliff", 1, {"h " + q(0), "rz(2*pi) " + q(0), "h " + q(0)});
    bool threw = false;
    try { msi_of("canon_cliff"); } catch (const StabilizerInputError&) { threw = true; }
    assert(threw);
    PASS();
}

// ── Group 3 ──────────────────────────────────────────────────────────────────

static int count_prefix(const std::vector<std::string>& lines, const std::string& p) {
    int n = 0;
    for (const auto& l : lines) n += sw(l, p);
    return n;
}

void test_ladder_structure() {
    TEST("ladders: pi/8 (2 rungs+S), 3pi/16 (3+S^3), 0.3 capped, pi/64 > cap");
    write_circuit("lad1", 1, {"h " + q(0), "rz(pi/8) " + q(0), "h " + q(0)});
    auto m = msi_of("lad1");
    assert(m.n_rot == 1 && m.n_rus_qubits == 2 && m.t_count == 2);
    assert(m.magic_blocks.size() == 2 && m.magic_blocks[0].kind == GadgetKind::Rot);
    assert(std::abs(m.magic_blocks[0].angle - PI / 8) < 1e-12);
    assert(std::abs(m.magic_blocks[1].angle - PI / 4) < 1e-12);
    const auto& L = m.circuit_list;
    assert(count_prefix(L, "cx q_stab[0],q_magic[0];") == 1);
    assert(count_prefix(L, "if(c_magic[0]==1) cx q_stab[0],q_magic[1];") == 1);
    assert(count_prefix(L, "if(c_magic[0]==1) measure q_magic[1] -> c_magic[1];") == 1);
    assert(count_prefix(L, "if(c_magic[1]==1) s q_stab[0];") == 1);

    write_circuit("lad2", 1, {"h " + q(0), "p(3*pi/16) " + q(0), "h " + q(0)});
    m = msi_of("lad2");
    assert(m.n_rus_qubits == 3 && count_prefix(m.circuit_list, "if(c_magic[2]==1) s q_stab[0];") == 3);

    write_circuit("lad3", 1, {"h " + q(0), "u1(0.3) " + q(0), "h " + q(0)});
    m = msi_of("lad3", 5);
    assert(m.n_rus_qubits == 5 && count_prefix(m.circuit_list, "if(c_magic[4]==1) rusfail q_stab[0];") == 1);
    for (int j = 0; j < 5; ++j)   // rung angles 2^j * 0.3
        assert(std::abs(m.magic_blocks[j].angle - std::fmod(0.3 * (1 << j), 2 * PI)) < 1e-12);

    write_circuit("lad4", 1, {"h " + q(0), "rz(pi/64) " + q(0), "h " + q(0)});
    assert(msi_of("lad4", 20).n_rus_qubits == 5);                    // m = 6: 5 rungs, exact
    m = msi_of("lad4", 4);                                          // cap 4 < 5: capped
    assert(m.n_rus_qubits == 4 && count_prefix(m.circuit_list, "if(c_magic[3]==1) rusfail") == 1);
    PASS();
}

// ── Group 4 ──────────────────────────────────────────────────────────────────

static std::string random_angle(std::mt19937& rng) {
    std::uniform_int_distribution<int> coin(0, 1);
    const char* name = (const char*[]){"rz", "p", "u1"}[std::uniform_int_distribution<int>(0, 2)(rng)];
    if (coin(rng)) {                                  // dyadic pi * a / 2^m, m = 3..5, a odd
        int m = std::uniform_int_distribution<int>(3, 5)(rng);
        int a = 2 * std::uniform_int_distribution<int>(0, (1 << m) - 1)(rng) + 1;
        return std::string(name) + "(" + (coin(rng) ? "-" : "") + std::to_string(a) + "*pi/" +
               std::to_string(1 << m) + ")";
    }
    char buf[48];
    std::snprintf(buf, sizeof buf, "%s(%.9f)", name,
                  std::uniform_real_distribution<double>(-2 * PI, 2 * PI)(rng));
    return buf;
}

static std::vector<std::string> random_body(int n, std::mt19937& rng, bool rotations = true) {
    std::vector<std::string> body;
    std::uniform_real_distribution<double> u(0, 1);
    std::uniform_int_distribution<int> qd(0, n - 1);
    int n_rot = 0, n_t = 0, n_ccx = 0;
    int len = std::uniform_int_distribution<int>(12, 24)(rng);
    for (int g = 0; g < len; ++g) {
        double r = u(rng);
        int a = qd(rng);
        if (r < 0.28) body.push_back("h " + q(a));
        else if (r < 0.36) body.push_back("s " + q(a));
        else if (r < 0.56) {
            int b = qd(rng);
            if (b != a) body.push_back("cx " + q(a) + "," + q(b));
        } else if (r < 0.64 && n_t < 3) { body.push_back((u(rng) < 0.5 ? "t " : "tdg ") + q(a)); ++n_t; }
        else if (r < 0.68 && n >= 3 && n_ccx < 1) {
            int b = (a + 1) % n, c = (a + 2) % n;
            body.push_back("ccx " + q(a) + "," + q(b) + "," + q(c));
            ++n_ccx;
        } else if (rotations && n_rot < 3) { body.push_back(random_angle(rng) + " " + q(a)); ++n_rot; }
    }
    if (rotations && n_rot == 0) body.push_back("rz(0.7) " + q(0));
    if (!rotations && n_t == 0 && n_ccx == 0) body.push_back("t " + q(0));
    body.push_back("h " + q(0));
    return body;
}

void test_random_vs_exact() {
    TEST("20 random circuits with rotations: PBC == exact (chi2), both pipelines");
    std::mt19937 rng(2026);
    double rungs = 0, rots = 0, min_p = 1.0;
    int passed = 0;
    const int N = 20, SHOTS = 2000;
    for (int i = 0; i < N; ++i) {
        int n = 2 + i % 3;
        std::string name = "rand" + std::to_string(i);
        write_circuit(name, n, random_body(n, rng));
        auto exact = simulate_exact(name);
        auto rs = pbc(name, SHOTS, 100 + i, false);
        auto rm = pbc(name, SHOTS, 100 + i, true);
        double ps = chi2_p(exact, rs.histogram, SHOTS), pm = chi2_p(exact, rm.histogram, SHOTS);
        // Compact tableau folds caller_sign into s_P, preserving exact outcome laws while
        // mirroring Bernoulli draw polarity on biased RUS steps with caller_sign == 1.
        bool meas_close = std::abs(rs.avg_gadget_meas - rm.avg_gadget_meas) < 0.25;
        if (ps > P_MIN && pm > P_MIN && meas_close) ++passed;
        else printf("\n    [%s] p(string)=%.3g p(mbqc)=%.3g avg_g=%.3f/%.3f",
                    name.c_str(), ps, pm, rs.avg_gadget_meas, rm.avg_gadget_meas);
        min_p = std::min(min_p, std::min(ps, pm));
        // [2026-12-02] only circuits that still have ladders after rotation merging
        // (avg_gadget_meas is recorded in RUS mode only)
        if (rs.n_rot > 0) {
            rungs += rs.avg_gadget_meas - (rs.n_t + 2 * rs.n_cs + 3 * rs.n_ccz);
            rots += rs.n_rot;
        }
        assert(rs.rus_failures == 0 && rm.rus_failures == 0);
        // quantum measurements == magic qubits consumed, shot by shot: report Proposition 1
        // (every qubit is measured here), with ladders of random length
        assert(rs.shots_meas_ne_gadget == 0 && rm.shots_meas_ne_gadget == 0);
    }
    printf("\n    %d/%d pass, min p %.3g; mean rungs per rotation %.3f (exact-rate RUS: <2)\n  %-62s ",
           passed, N, min_p, rungs / rots, "");
    assert(passed == N);
    // failure branches were exercised.  [2026-12-02] was > 1.1 (mean 1.63): rotation
    // merging now drops the rotations on |0> and before a measurement, which failed
    // most often; the remaining ones give 1.09.  Group 7 exercises failures directly.
    assert(rungs / rots > 1.05);
    PASS();
}

void test_final_correction() {
    TEST("ladder end reached: final S^a correction (pi/8, 3pi/8, 3pi/16)");
    // A T gadget on the same qubit first makes the rungs genuine 50/50 measurements
    // (for the first magic on a qubit, a genuine rung means the data is in a Z
    // eigenstate and the rotation is invisible); here the full ladder fails with
    // probability 2^-L and a wrong final S^a (= a Z error) would shift P(1).
    struct Case { const char* name; std::vector<std::string> body; double rungs; };
    const std::vector<Case> cases = {
        {"fin1", {"h " + q(0), "t " + q(0), "h " + q(0), "t " + q(0), "u1(pi/8) " + q(0), "h " + q(0)}, 1.5},
        {"fin2", {"h " + q(0), "t " + q(0), "h " + q(0), "u1(3*pi/8) " + q(0), "h " + q(0)}, 1.5},
        {"fin3", {"h " + q(0), "t " + q(0), "h " + q(0), "p(3*pi/16) " + q(0), "h " + q(0)}, 1.75}};
    const int SHOTS = 8000;
    for (const auto& c : cases) {
        write_circuit(c.name, 1, c.body);
        auto exact = simulate_exact(c.name);
        for (bool mbqc : {false, true}) {
            auto r = pbc(c.name, SHOTS, 21, mbqc);
            double p = chi2_p(exact, r.histogram, SHOTS);
            double rungs = r.avg_gadget_meas - r.n_t;
            if (p <= P_MIN || std::abs(rungs - c.rungs) > 0.06)
                printf("\n    [%s %s] p=%.3g rungs=%.3f (expected %.2f)", c.name,
                       mbqc ? "mbqc" : "string", p, rungs, c.rungs);
            assert(p > P_MIN && std::abs(rungs - c.rungs) <= 0.06);
        }
    }
    PASS();
}

// ── Group 5 ──────────────────────────────────────────────────────────────────

void test_capped_failures() {
    TEST("capped ladder: failures counted (cap 1 ~ 1/2, cap 20 none)");
    // P(0.3) on a Z eigenstate: the rung's Pauli is Z_m on the magic register (times a
    // known Z_d) -> genuine 50/50.  [2026-12-02] was u1(0.3) on |0> before the
    // measurement, which rotation merging now drops: |1> = H S S H |0>, and an H after
    // the rotation keeps it.
    write_circuit("cap", 1, {"h " + q(0), "s " + q(0), "s " + q(0), "h " + q(0),
                             "u1(0.3) " + q(0), "h " + q(0)});
    const int SHOTS = 4000;
    for (bool mbqc : {false, true}) {
        auto r1 = pbc("cap", SHOTS, 9, mbqc, /*dummy=*/false, /*cap=*/1);
        assert(r1.rus_failures > 0.45 * SHOTS && r1.rus_failures < 0.55 * SHOTS);
        auto r20 = pbc("cap", SHOTS, 9, mbqc, false, 20);
        assert(r20.rus_failures == 0);
        assert(std::abs(r20.avg_gadget_meas - 2.0) < 0.1);   // E[rungs] = 2 (1 - 2^-20)
    }
    PASS();
}

void test_guards() {
    TEST("--o1 / --lc / --precompile / --h-gadget / task2 refuse rotations");
    // [2026-12-02] the final "h q0" keeps the rotation (without it rotation merging drops
    // it before the measurement, and the circuit is T-only: accepted, checked below).
    write_circuit("guard", 2, {"h " + q(0), "rz(pi/8) " + q(0), "cx " + q(0) + "," + q(1),
                               "h " + q(0)});
    write_circuit("guard_gone", 2, {"h " + q(0), "rz(pi/8) " + q(0), "cx " + q(0) + "," + q(1),
                                    "t " + q(1), "h " + q(1)});
    {
        auto r = run_pbc_o1(DIR, "guard_gone", "", "", "", 10, 0, true, -1, 1, 1, false);
        assert(r.n_rot == 0 && r.t_count == 1);
    }
    int threw = 0;
    try { run_pbc_o1(DIR, "guard", "", "", "", 10, 0, true, -1, 1, 1, false); }
    catch (const TOnlyPathError&) { ++threw; }
    try { run_pbc_o1_lc(DIR, "guard", "", "", "", 10, 0, true, -1, 1, 1, false); }
    catch (const TOnlyPathError&) { ++threw; }
    try { run_pbc_1wqc(DIR, "guard", "", "", "", ProcessingOrder::O1, 10, 0, true, -1, 1, 1, false); }
    catch (const TOnlyPathError&) { ++threw; }
    try { run_pbc(DIR, "guard", "", "", "", 10, 0, true, -1, 1, 1, true); }
    catch (const TOnlyPathError&) { ++threw; }
    {
        std::ofstream f(DIR + "guard2.qasm");
        f << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\n"
          << "h q[0];\nt q[0];\nh q[0];\nrz(pi/8) q[0];\nh q[0];\nmeasure q[0] -> c[0];\n";
    }
    try { QuCircT2(DIR, "guard2", 1).msi_circuit("", ""); }
    catch (const NonCliffordTGenInputError&) { ++threw; }
    assert(threw == 5);
    PASS();
}

void test_rus_cap_validation() {
    TEST("--rus-cap outside 1..52 is rejected (B2)");
    write_circuit("capv", 1, {"h " + q(0), "rz(0.3) " + q(0), "h " + q(0)});
    for (int bad : {0, -1, 53}) {
        bool threw = false;
        try { QuCirc(DIR, "capv").set_rus_cap(bad); }
        catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
        threw = false;
        try { pbc("capv", 10, 1, false, true, bad); }
        catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }
    for (int ok : {1, 52}) {
        QuCirc qc(DIR, "capv");
        qc.set_rus_cap(ok);
        assert(qc.msi_circuit("", "").n_rus_qubits == ok);
    }
    PASS();
}

// ── Group 6 [#2]: compressed statevector ─────────────────────────────────────

void test_compressed_same_shots() {
    TEST("compressed == lazy (RUS) and == eager (no rotations), same seed");
    // Compressed draws the random numbers of the mode it replaces (lazy: one per
    // quantum measurement; eager: one more after the first, see SvMode), so equal
    // seeds must give equal histograms.
    std::mt19937 rng(2027);
    int max_excess = -99;
    for (int i = 0; i < 24; ++i) {
        const bool rot = i < 16;
        int n = 2 + i % 4;
        std::string name = "cmp" + std::to_string(i);
        write_circuit(name, n, random_body(n, rng, rot));
        for (bool mbqc : {false, true}) {
            const int shots = mbqc ? 1000 : 300;
            auto rc = pbc(name, shots, 500 + i, mbqc, false, 20, SvMode::Compressed);
            auto ra = pbc(name, shots, 500 + i, mbqc, false, 20, SvMode::Auto);
            // [2026-12-02] the reference follows the COMPILED circuit: rotation merging
            // can remove every rotation, and then the circuit runs as T-only (eager stream).
            const bool rus = rc.n_rot > 0;
            assert(rot || !rus);
            assert(rc.sv_mode == SvMode::Compressed);
            // Auto = compressed (since 2026-12-02 also without rotations)
            assert(ra.sv_mode == SvMode::Compressed);
            if (!mbqc) {
                auto rr = pbc(name, shots, 500 + i, mbqc, false, 20, rus ? SvMode::Lazy : SvMode::Eager);
                if (rc.histogram != rr.histogram || ra.histogram != rr.histogram) {
                    printf("\n    [%s string] compressed != %s", name.c_str(),
                           rus ? "lazy" : "eager");
                    assert(false);
                }
            } else {
                if (rc.histogram != ra.histogram) {
                    printf("\n    [%s mbqc] compressed != auto", name.c_str());
                    assert(false);
                }
                const auto exact = simulate_exact(name);
                const double p = chi2_p(exact, rc.histogram, shots);
                if (!(p > P_MIN)) {
                    printf("\n    [%s mbqc] chi2 vs exact failed (p=%.3g)", name.c_str(), p);
                    assert(false);
                }
            }
            // live register <= q + one block (CCZ: 3 qubits) at activation time
            assert(rc.sv_max_live <= n + 3);
            max_excess = std::max(max_excess, rc.sv_max_live - n);
        }
    }
    printf("\n    largest live register - q over all runs: %+d\n  %-62s ", max_excess, "");
    PASS();
}

void test_compressed_large_vs_exact() {
    TEST("compressed: benchmark instances beyond the lazy cap == exact");
    // These needed more than 24 active magic qubits in the lazy representation
    // (report section 6 validated only the 3 smallest instances).  tfim_8_4 (1200
    // reserved magic qubits) is validated by circuits/gen/rus_bench.py --validate.
    struct Inst { const char* dir; const char* name; };
    const Inst insts[] = {{"tfim", "tfim_6_2"}, {"rot_layers", "rot_layers_6_4"},
                          {"qft_rt", "qft_rt_6"}};
    const int SHOTS = 1500;
    for (const auto& in : insts) {
        std::filesystem::create_directories(DIR);
        std::filesystem::copy_file(std::string("circuits/rus/") + in.dir + "/" + in.name + ".qasm",
                                   DIR + in.name + ".qasm",
                                   std::filesystem::copy_options::overwrite_existing);
        auto exact = simulate_exact(in.name);
        auto r = pbc(in.name, SHOTS, 77, true);
        double p = chi2_p(exact, r.histogram, SHOTS);
        printf("\n    %-16s q=%d magic=%4d live<=%2d  p=%.3g", in.name, r.q_count, r.t_count,
               r.sv_max_live, p);
        assert(r.sv_mode == SvMode::Compressed);
        assert(p > P_MIN);
        assert(r.sv_max_live <= r.q_count + 1);
        assert(r.shots_meas_ne_gadget == 0);
    }
    printf("\n  %-62s ", "");
    PASS();
}

// [C5, 2026-12-02] The live-register cap is checked before anything is allocated:
// a Pauli touching 27 fresh magic qubits (one T block each, plus a 3-qubit CCZ block
// to check that a block is counted once) throws and leaves the state untouched.
// The previous per-block check built a 2^26-amplitude vector (1 GB) first.
void test_compressed_cap_before_alloc() {
    TEST("compressed: cap (26 live) checked before allocating");
    const int q = 1, nT = 24, t = nT + 3, n = q + t;
    std::vector<MagicBlock> blocks;
    for (int j = 0; j < nT; ++j) blocks.push_back({GadgetKind::T, j, 1});
    blocks.push_back({GadgetKind::CCZ, nT, 3});
    std::vector<uint8_t> bv(2 * n + 1, 0);
    for (int j = 0; j < t; ++j) bv[n + q + j] = 1;           // Z on every magic qubit
    PauliOperator P(bv);
    CompressedMagicState st;
    std::mt19937 rng(1);
    bool threw = false;
    try { (void)qu_computing_compressed(q, t, P, st, blocks, rng); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    assert(st.amps.size() == 1 && st.n_live == 0 && st.pos.empty());
    // 26 = 23 T + CCZ: allowed by the count (not run: it would allocate 1 GB).
    // 2 fresh qubits fit and are activated; the CCZ block counts 3, not 1 per touch.
    std::vector<uint8_t> bv2(2 * n + 1, 0);
    bv2[n + q + 0] = 1;
    bv2[n + q + nT] = 1;                                      // touches the CCZ block once
    CompressedMagicState st2;
    (void)qu_computing_compressed(q, t, PauliOperator(bv2), st2, blocks, rng);
    assert(st2.max_live == 1 + 3);
    PASS();
}

// [C5, 2026-12-02] LiveCount (structural count, every mode) == the compressed
// register's actual peak in every shot; the probe shot predicts it.  Without
// rotations the peak is the same in every shot (report Proposition 4, greedy off);
// with rotations that is only observed, and is checked here too.
void test_live_count() {
    TEST("live register: count == actual, probe predicts it (random circuits)");
    std::mt19937 rng(4242);
    int runs = 0, rus_runs = 0;
    for (int i = 0; i < 40; ++i) {
        const bool rot = i % 2 == 0;
        int n = 2 + i % 5;
        std::string name = "live" + std::to_string(i);
        write_circuit(name, n, random_body(n, rng, rot));
        for (bool mbqc : {false, true}) {
            auto r = pbc(name, 200, 900 + i, mbqc);
            auto d = pbc(name, 200, 900 + i, mbqc, true);           // dummy mode
            assert(r.sv_mode == SvMode::Compressed);
            assert(r.shots_live_mismatch == 0);
            assert(r.live_max == r.sv_max_live);
            assert(r.live_min == r.live_max && r.live_max == r.live_probe);
            assert(d.live_probe == r.live_probe);                   // probe is a dummy shot
            assert(d.live_min == d.live_max && d.live_max == r.live_max);
            ++runs;
            rus_runs += r.n_rot > 0;
        }
    }
    printf("\n    %d runs (%d with rotations): count == actual in every shot, constant, "
           "== probe\n  %-62s ", runs, rus_runs, "");
    PASS();
}

// ── Group 7 [2026-12-02]: rotation merging ───────────────────────────────────

static std::vector<std::string> merge_body(int n, std::mt19937& rng) {
    std::vector<std::string> body;
    std::uniform_real_distribution<double> u(0, 1);
    std::uniform_int_distribution<int> qd(0, n - 1);
    auto rot = [&](int a) { body.push_back(random_angle(rng) + " " + q(a)); };
    for (int a = 0; a < n; ++a)                       // rotations on |0>: dropped
        if (u(rng) < 0.3) rot(a);
    // Each qubit in |+>, in |1> = H S S H |0> (a Z eigenstate that the optimizer does not
    // see as |0>), or left in |0>: on a Z eigenstate every rung is a genuine 50/50
    // measurement, so ladders fail; on |+> the first rung anti-commutes and succeeds for
    // free; a qubit left in |0> leaves it only as the target of a CNOT whose control is
    // not in |0> (the optimizer must notice, or it drops a rotation that matters).
    std::vector<int> plus, zero;
    for (int a = 0; a < n; ++a) {
        const double v = u(rng);
        if (v < 0.25) { zero.push_back(a); continue; }
        body.push_back("h " + q(a));
        if (v < 0.6) {
            body.push_back("s " + q(a)); body.push_back("s " + q(a)); body.push_back("h " + q(a));
        } else {
            plus.push_back(a);
        }
    }
    // A qubit in |0> made the target of a CNOT from a |+> qubit is no longer in |0>: a
    // rotation on it now changes the output (P(a == b) = (1 + cos theta) / 2 after the H).
    for (int a : zero)
        if (!plus.empty() && u(rng) < 0.8) {
            const int b = plus[std::uniform_int_distribution<int>(0, plus.size() - 1)(rng)];
            body.push_back("cx " + q(b) + "," + q(a));
            rot(a);
            body.push_back("h " + q(a));
        }
    const int len = std::uniform_int_distribution<int>(8, 14)(rng);
    for (int g = 0; g < len; ++g) {
        const double r = u(rng);
        const int a = qd(rng), b = (a + 1) % n;
        if (r < 0.25) { rot(a); rot(a); }                                   // rot + rot
        else if (r < 0.40) { rot(a); body.push_back((u(rng) < .5 ? "t " : "tdg ") + q(a)); }
        else if (r < 0.50) { rot(a); body.push_back("s " + q(a)); rot(a); } // across S
        else if (r < 0.62) { rot(a); body.push_back("cx " + q(a) + "," + q(b)); rot(a); }
        else if (r < 0.70) { body.push_back("p(pi/8) " + q(a)); body.push_back("rz(pi/8) " + q(a)); }
        else if (r < 0.85) body.push_back("h " + q(a));
        else body.push_back("cx " + q(b) + "," + q(a));
    }
    if (u(rng) < 0.6) rot(qd(rng));                   // before the measurements: dropped
    return body;
}

void test_merge_vs_exact() {
    TEST("rotation merging: 16 random circuits == exact (chi2), both pipelines");
    std::mt19937 rng(1202);
    const int N = 16, SHOTS = 2000;
    int passed = 0, rot_in = 0, rot_out = 0;
    double rungs = 0, rots = 0, min_p = 1.0;
    for (int i = 0; i < N; ++i) {
        const int n = 2 + i % 3;
        const std::string name = "merge" + std::to_string(i);
        write_circuit(name, n, merge_body(n, rng));
        auto exact = simulate_exact(name);
        auto rs = pbc(name, SHOTS, 300 + i, false);
        auto rm = pbc(name, SHOTS, 300 + i, true);
        const double ps = chi2_p(exact, rs.histogram, SHOTS), pm = chi2_p(exact, rm.histogram, SHOTS);
        if (ps > P_MIN && pm > P_MIN) ++passed;
        else printf("\n    [%s] p(string)=%.3g p(mbqc)=%.3g", name.c_str(), ps, pm);
        min_p = std::min(min_p, std::min(ps, pm));
        rot_in += rs.n_rot_input;
        rot_out += rs.n_rot;
        assert(rs.n_rot <= rs.n_rot_input && rm.n_rot == rs.n_rot);
        if (rs.n_rot > 0) {
            rungs += rs.avg_gadget_meas - (rs.n_t + 2 * rs.n_cs + 3 * rs.n_ccz);
            rots += rs.n_rot;
        }
        assert(rs.rus_failures == 0 && rm.rus_failures == 0);
        assert(rs.shots_meas_ne_gadget == 0 && rm.shots_meas_ne_gadget == 0);
    }
    printf("\n    %d/%d pass, min p %.3g; rotations %d in input -> %d compiled; mean rungs "
           "per compiled rotation %.3f\n  %-62s ", passed, N, min_p, rot_in, rot_out,
           rots > 0 ? rungs / rots : 0.0, "");
    assert(passed == N);
    assert(rot_out < rot_in / 2);        // merging happened
    assert(rots > 0 && rungs / rots > 1.2);  // ladder failures exercised
    PASS();
}

// ── Group 8 [P5, 2026-12-03]: report Proposition 5 checked in every shot ─────

// The T2 generator (../T2_A_characterization_2026-12-02/gen.py): family 0 Clifford+T,
// 1 + CS/CCZ, 2 + rotations, 3 everything with a random subset of qubits measured.
static void write_t2_circuit(const std::string& name, int n, int fam, std::mt19937& rng) {
    std::uniform_real_distribution<double> u(0, 1);
    std::uniform_int_distribution<int> qd(0, n - 1);
    auto other = [&](int a) { return (a + 1 + std::uniform_int_distribution<int>(0, n - 2)(rng)) % n; };
    std::vector<std::string> body;
    const int len = std::uniform_int_distribution<int>(4, 6 * n)(rng);
    for (int k = 0; k < len; ++k) {
        const double r = u(rng);
        const int a = qd(rng);
        if (r < .25) body.push_back("h " + q(a));
        else if (r < .33) body.push_back("s " + q(a));
        else if (r < .50) { const int b = qd(rng); if (b != a) body.push_back("cx " + q(a) + "," + q(b)); }
        else if (r < .62) body.push_back((u(rng) < .5 ? "t " : "tdg ") + q(a));
        else if (r < .75 && (fam == 1 || fam == 3) && n >= 2)
            body.push_back((u(rng) < .5 ? "cs " : "csdg ") + q(a) + "," + q(other(a)));
        else if (r < .82 && (fam == 1 || fam == 3) && n >= 3) {
            const int b = other(a);
            int c = other(a);
            while (c == b) c = other(a);
            body.push_back((u(rng) < .5 ? "ccz " : "ccx ") + q(a) + "," + q(b) + "," + q(c));
        } else if (r < .92 && (fam == 2 || fam == 3)) {
            char buf[48];
            snprintf(buf, sizeof buf, "rz(%.6f) ", 0.05 + 2.95 * u(rng));
            body.push_back(buf + q(a));
        }
    }
    if (fam == 2 || fam == 3) {                       // one rotation the optimizer keeps
        char buf[48];                                 // (an X rotation before a Z measurement)
        const int a = qd(rng);
        snprintf(buf, sizeof buf, "rz(%.6f) ", 0.05 + 2.95 * u(rng));
        body.push_back("h " + q(a));
        body.push_back(buf + q(a));
        body.push_back("h " + q(a));
    }
    bool magic = false;                               // the T2 sweep kept non-stabilizer
    for (const auto& l : body)                        // circuits only
        magic |= sw(l, "t ") || sw(l, "tdg ") || sw(l, "cs") || sw(l, "cc") || sw(l, "rz(");
    if (!magic) body.push_back("t " + q(qd(rng)));
    std::vector<int> meas;
    for (int i = 0; i < n; ++i)
        if (fam != 3 || u(rng) < 0.6) meas.push_back(i);
    if (meas.empty()) meas.push_back(qd(rng));
    std::filesystem::create_directories(DIR);
    std::ofstream f(DIR + name + ".qasm");
    f << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (const auto& l : body) f << l << ";\n";
    for (int i : meas) f << "measure q[" << i << "] -> c[" << i << "];\n";
}

void test_skeleton_random() {
    TEST("Prop. 5: A, D, r == dephased skeleton in every shot (random)");
    std::mt19937 rng(20261203);
    int runs = 0, with_rot = 0, partial = 0, s_pos = 0, d_pos = 0, a_lt_q = 0;
    for (int i = 0; i < 160; ++i) {
        const int n = 2 + i % 5, fam = i % 4;
        const std::string name = "skel" + std::to_string(i);
        write_t2_circuit(name, n, fam, rng);
        for (bool mbqc : {false, true})
            for (bool dummy : {true, false}) {
                if (!dummy && i % 2) continue;              // statevector on every second one
                const auto r = pbc(name, 30, 700 + i, mbqc, dummy);
                assert(r.skel.valid);
                assert(r.shots_skel_mismatch == 0);
                assert(r.skel.q == r.q_count && r.skel.A >= 0 && r.skel.D >= 0);
                ++runs;
                if (!mbqc && dummy) {
                    with_rot += r.n_rot > 0;
                    partial += r.skel.m < r.skel.q;
                    s_pos += r.skel.s > 0;
                    d_pos += r.skel.D > 0;
                    a_lt_q += r.skel.A < r.skel.q;
                }
            }
    }
    printf("\n    %d runs, 160 circuits: %d with rotations, %d partly measured (%d with s > 0), "
           "%d with D > 0, %d with A < q\n  %-62s ", runs, with_rot, partial, s_pos, d_pos,
           a_lt_q, "");
    assert(with_rot >= 60 && partial >= 20 && s_pos >= 10 && d_pos >= 20 && a_lt_q >= 40);
    PASS();
}

void test_skeleton_benchmarks() {
    TEST("Prop. 5 on the 64 benchmarks: A = q - D, every shot");
    namespace fs = std::filesystem;
    fs::create_directories(DIR);
    // D = 1 (one deterministic output parity survives the dephasing): QFT + QFT^-1 and the
    // Toffoli cascades on 4 and 10 qubits (both forms); D = 0 in the other 56.
    auto has_d = [](const std::string& c) {
        return sw(c, "qft_rt") || sw(c, "cascade_4_") || sw(c, "cascade_10_");
    };
    int n_circ = 0, n_d = 0;
    for (const char* top : {"circuits/bench", "circuits/rus"})
        for (const auto& fam : fs::directory_iterator(top)) {
            if (!fam.is_directory()) continue;
            for (const auto& f : fs::directory_iterator(fam.path())) {
                const std::string stem = f.path().stem().string();
                if (f.path().extension() != ".qasm" || sw(stem, "MSI")) continue;
                const std::string name = "bm_" + stem;
                fs::copy_file(f.path(), DIR + name + ".qasm", fs::copy_options::overwrite_existing);
                const bool d1 = has_d(stem);
                for (bool mbqc : {false, true}) {
                    const auto r = pbc(name, 8, 7, mbqc, true);
                    assert(r.skel.valid && r.shots_skel_mismatch == 0);
                    assert(r.skel.A == r.q_count - (d1 ? 1 : 0));
                    assert(r.skel.D == (d1 ? 1 : 0) && r.skel.offset == 0);
                }
                ++n_circ;
                n_d += d1;
            }
        }
    printf("\n    %d benchmarks x {string, MBQC}; D = 1 in %d (qft_rt, cascade_4, cascade_10)"
           "\n  %-62s ", n_circ, n_d, "");
    assert(n_circ == 64 && n_d == 8);
    PASS();
}

int main() {
    printf("=== test_rus (magic fork M5) ===\n");
    std::filesystem::remove_all(DIR);
    test_angles();
    test_canonical();
    test_ladder_structure();
    test_random_vs_exact();
    test_final_correction();
    test_capped_failures();
    test_guards();
    test_rus_cap_validation();
    test_compressed_same_shots();
    test_compressed_large_vs_exact();
    test_compressed_cap_before_alloc();
    test_live_count();
    test_merge_vs_exact();
    test_skeleton_random();       // [P5]
    test_skeleton_benchmarks();   // [P5]
    printf("%d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
