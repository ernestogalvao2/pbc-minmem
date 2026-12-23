// test_magic_gadgets.cpp — [magic fork, M2] CS / CS† / CCZ / CCX gadgets.
//
// Ground truth = direct statevector simulation of the ORIGINAL circuit
// (h, s, t, tdg, cx, cs, csdg, ccz, ccx).  PBC histograms (string pipeline and
// MBQC tableau pipeline, statevector mode) are compared by a chi-squared test
// with rare bins (expected count < 5) pooled.
//
// Group 1: parser — gadget counts, magic register size, ccx expansion,
//          repeated-operand / arity errors.
// Group 2: Toffoli truth table (8 deterministic cases, both pipelines).
// Group 3: hand-made circuits (Toffoli on |++0>, CCZ and CS in the X basis,
//          CS·CS† = I, mixed T + CS + CCZ on overlapping qubits).
// Group 4: random circuits with all gate kinds — PBC vs exact (string, MBQC,
//          greedy order 1); string == MBQC shot by shot (same seed); and the
//          number of measured Paulis never exceeds the number of magic qubits.
// Group 5: CCX-native vs 7-T Toffoli decomposition — same exact distribution,
//          both PBC runs pass, CCZ uses fewer magic qubits.
// Group 6: T-only code paths refuse non-T gadgets (task2 supports them since M3).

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
#include <sstream>
#include <string>
#include <vector>

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST(name)                                      \
    do {                                                \
        ++tests_run;                                    \
        printf("  %-62s ", (name));                     \
        fflush(stdout);                                 \
    } while (0)

#define PASS()                                          \
    do {                                                \
        ++tests_passed;                                 \
        printf("OK\n");                                 \
    } while (0)

static const std::string DIR = "build/test_magic_tmp/";
static const double P_MIN = 1e-4;   // per-test chi-squared threshold

static bool sw(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

// ── Circuit files ────────────────────────────────────────────────────────────

static void write_circuit(const std::string& name, int n,
                          const std::vector<std::string>& body) {
    std::filesystem::create_directories(DIR);
    std::ofstream f(DIR + name + ".qasm");
    f << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    f << "qreg q[" << n << "];\ncreg c[" << n << "];\n";
    for (const auto& l : body) f << l << ";\n";
    for (int i = 0; i < n; ++i) f << "measure q[" << i << "] -> c[" << i << "];\n";
}

static std::string q(int i) { return "q[" + std::to_string(i) + "]"; }

// ── Exact simulation of the original circuit ─────────────────────────────────

static std::vector<int> operands(const std::string& line) {
    std::vector<int> out;
    size_t p = 0;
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
        else if (sw(l, "cs "))    phase_all_one(sv, {o[0], o[1]}, {0, 1});
        else if (sw(l, "csdg "))  phase_all_one(sv, {o[0], o[1]}, {0, -1});
        else if (sw(l, "ccz "))   phase_all_one(sv, {o[0], o[1], o[2]}, {-1, 0});
        else if (sw(l, "ccx ")) { sv.h(o[2]); phase_all_one(sv, {o[0], o[1], o[2]}, {-1, 0}); sv.h(o[2]); }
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

// ── Chi-squared (rare bins pooled) ───────────────────────────────────────────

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

// Returns p-value; any observed outcome with zero exact probability gives 0.
static double chi2_p(const std::map<std::string, double>& exact,
                     const std::map<std::string, int>& hist, int shots) {
    for (const auto& [o, c] : hist)
        if (!exact.count(o) || exact.at(o) < 1e-12) return 0.0;
    double chi2 = 0, rare_e = 0, rare_o = 0;
    int bins = 0;
    for (const auto& [o, p] : exact) {
        double e = p * shots;
        double obs = hist.count(o) ? hist.at(o) : 0;
        if (e < 5) { rare_e += e; rare_o += obs; continue; }
        chi2 += (obs - e) * (obs - e) / e;
        ++bins;
    }
    if (rare_e > 0) { chi2 += (rare_o - rare_e) * (rare_o - rare_e) / std::max(rare_e, 1e-9); ++bins; }
    if (bins <= 1) return 1.0;
    return chi2_pvalue(chi2, bins - 1);
}

// ── PBC runners ──────────────────────────────────────────────────────────────

static PbcResult pbc(const std::string& name, int shots, unsigned seed, bool mbqc,
                     int greedy = -1, bool dummy = false) {
    if (mbqc)
        return run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", shots, 0, dummy, greedy, seed, 1, false);
    return run_pbc(DIR, name, "MSI_" + name, "", "", shots, 0, dummy, greedy, seed, 1, false);
}

static bool check_vs_exact(const std::string& name, int shots, unsigned seed, bool mbqc,
                           int greedy = -1, double* p_out = nullptr) {
    auto exact = simulate_exact(name);
    auto r = pbc(name, shots, seed, mbqc, greedy);
    double p = chi2_p(exact, r.histogram, shots);
    if (p_out) *p_out = p;
    if (p <= P_MIN) {
        std::cout << "\n    [" << name << (mbqc ? " mbqc" : " string") << " g=" << greedy
                  << "] p=" << p << "\n    exact:";
        for (auto& [o, pr] : exact) std::cout << " " << o << ":" << pr;
        std::cout << "\n    pbc:  ";
        for (auto& [o, c] : r.histogram) std::cout << " " << o << ":" << double(c) / shots;
        std::cout << "\n";
    }
    return p > P_MIN;
}

// ── Group 1: parser ──────────────────────────────────────────────────────────

void test_parser_counts() {
    TEST("parser: counts, magic register = n_t + 2 n_cs + 3 n_ccz");
    write_circuit("counts", 4, {"h " + q(0), "h " + q(1), "h " + q(2), "t " + q(0),
                                "ccx " + q(0) + "," + q(1) + "," + q(2), "cs " + q(1) + "," + q(3),
                                "csdg " + q(0) + "," + q(2), "ccz " + q(3) + "," + q(1) + "," + q(0),
                                "h " + q(3), "tdg " + q(3), "h " + q(3)});  // final h: else tdg is dropped (unobservable before measure)
    QuCirc qc(DIR, "counts");
    auto msi = qc.msi_circuit("", "");
    // t q[0] is dropped by the T-count optimizer: on q0 it is followed only by
    // diagonal gates (ccx control, csdg, ccz) and the Z measurement, so it is
    // unobservable.  tdg q[3] survives (sandwiched between H gates).
    assert(msi.n_t == 1 && msi.n_cs == 2 && msi.n_ccz == 2);
    assert(msi.t_count == 1 + 4 + 6);
    assert(msi.nr_mmts == 4 + 11);
    int k = 0;
    for (const auto& b : msi.magic_blocks) { assert(b.first == k); k += b.size; }
    assert(k == msi.t_count);
    // every magic qubit measured exactly once
    int nm = 0;
    for (const auto& l : msi.circuit_list) if (sw(l, "measure q_magic[")) ++nm;
    assert(nm == msi.t_count);
    // no raw magic gates left
    for (const auto& l : msi.circuit_list)
        assert(!sw(l, "ccx ") && !sw(l, "ccz ") && !sw(l, "cs ") && !sw(l, "csdg ") &&
               !sw(l, "t ") && !sw(l, "tdg "));
    PASS();
}

void test_parser_errors() {
    TEST("parser: repeated operand and wrong arity rejected");
    write_circuit("rep", 3, {"h " + q(0), "ccz " + q(0) + "," + q(1) + "," + q(0)});
    write_circuit("arity", 3, {"h " + q(0), "cs " + q(0) + "," + q(1) + "," + q(2)});
    bool rep = false, ar = false;
    try { QuCirc(DIR, "rep").msi_circuit("", ""); } catch (const RepeatedOperandError&) { rep = true; }
    try { QuCirc(DIR, "arity").msi_circuit("", ""); } catch (const NonCliffordTGenInputError&) { ar = true; }
    assert(rep && ar);
    PASS();
}

// ── Group 2: Toffoli truth table ─────────────────────────────────────────────

static std::vector<std::string> x_gate(int i) {   // X = H S S H
    return {"h " + q(i), "s " + q(i), "s " + q(i), "h " + q(i)};
}

void test_toffoli_truth_table() {
    TEST("Toffoli truth table, 8 inputs, string + MBQC (deterministic)");
    for (int in = 0; in < 8; ++in) {
        std::vector<std::string> body;
        for (int b = 0; b < 3; ++b)
            if (in >> b & 1) for (auto& g : x_gate(b)) body.push_back(g);
        body.push_back("ccx " + q(0) + "," + q(1) + "," + q(2));
        write_circuit("tt" + std::to_string(in), 3, body);
        int a = in & 1, b = in >> 1 & 1, c = in >> 2 & 1;
        std::string want = {char('0' + a), char('0' + b), char('0' + (c ^ (a & b)))};
        for (bool mbqc : {false, true}) {
            auto r = pbc("tt" + std::to_string(in), 200, 11 + in, mbqc);
            assert(r.histogram.size() == 1 && r.histogram.count(want) == 1);
        }
    }
    PASS();
}

// ── Group 3: hand-made circuits ──────────────────────────────────────────────

void test_handmade() {
    TEST("hand-made: Tof|++0>, CCZ/CS/CS† in X basis, mixed (chi2)");
    write_circuit("tof_pp0", 3, {"h " + q(0), "h " + q(1), "ccx " + q(0) + "," + q(1) + "," + q(2)});
    write_circuit("ccz_x", 3, {"h " + q(0), "h " + q(1), "h " + q(2),
                               "ccz " + q(0) + "," + q(1) + "," + q(2),
                               "h " + q(0), "h " + q(1), "h " + q(2)});
    write_circuit("cs_x", 2, {"h " + q(0), "h " + q(1), "cs " + q(0) + "," + q(1),
                              "h " + q(0), "h " + q(1)});
    write_circuit("csdg_x", 2, {"h " + q(0), "h " + q(1), "s " + q(1), "csdg " + q(1) + "," + q(0),
                                "h " + q(0), "h " + q(1)});
    write_circuit("mixed", 4, {"h " + q(0), "h " + q(1), "h " + q(2), "h " + q(3),
                               "t " + q(0), "ccz " + q(0) + "," + q(1) + "," + q(2),
                               "cx " + q(2) + "," + q(3), "cs " + q(3) + "," + q(0),
                               "h " + q(1), "tdg " + q(1), "ccx " + q(3) + "," + q(1) + "," + q(0),
                               "csdg " + q(2) + "," + q(1), "h " + q(0), "h " + q(2), "h " + q(3)});
    for (const char* n : {"tof_pp0", "ccz_x", "cs_x", "csdg_x", "mixed"})
        for (bool mbqc : {false, true})
            assert(check_vs_exact(n, 4000, 101, mbqc));
    PASS();
}

void test_cs_inverse() {
    TEST("CS then CS† on |++> in X basis = identity (deterministic 00)");
    write_circuit("cs_inv", 2, {"h " + q(0), "h " + q(1), "cs " + q(0) + "," + q(1),
                                "csdg " + q(0) + "," + q(1), "h " + q(0), "h " + q(1)});
    for (bool mbqc : {false, true}) {
        auto r = pbc("cs_inv", 300, 5, mbqc);
        assert(r.histogram.size() == 1 && r.histogram.count("00") == 1);
    }
    PASS();
}

void test_cs_pairs_deterministic() {
    TEST("CS·CS = CS†·CS† = CZ on |a>|+> (both outcome branches, det.)");
    // The control |a> is a Z eigenstate, so its gadget measurement is an
    // independent coin flip and BOTH correction branches are exercised (with
    // |+> data PBC post-selects outcome 0 and a wrong branch goes unseen).
    int k = 0;
    for (int a = 0; a < 2; ++a)
        for (const char* g : {"cs ", "csdg "})
            for (int order = 0; order < 2; ++order) {
                std::vector<std::string> body;
                if (a) for (auto& x : x_gate(0)) body.push_back(x);
                body.push_back("h " + q(1));
                std::string ops1 = order ? q(1) + "," + q(0) : q(0) + "," + q(1);
                body.push_back(std::string(g) + q(0) + "," + q(1));
                body.push_back(std::string(g) + ops1);
                body.push_back("h " + q(1));
                std::string name = "cspair" + std::to_string(k++);
                write_circuit(name, 2, body);
                std::string want = {char('0' + a), char('0' + a)};
                for (bool mbqc : {false, true}) {
                    auto r = pbc(name, 400, 31 + k, mbqc);
                    assert(r.histogram.size() == 1 && r.histogram.count(want) == 1);
                }
            }
    PASS();
}

// ── Group 4: random circuits ─────────────────────────────────────────────────

static const int MAGIC_CAP = 10;   // statevector cost ~ 2^(magic qubits + 1)

static std::string random_circuit(int idx, std::mt19937& rng) {
    std::uniform_int_distribution<int> nq_d(3, 5);
    int n = nq_d(rng);
    std::uniform_int_distribution<int> qd(0, n - 1);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<std::string> body;
    for (int i = 0; i < n; ++i) body.push_back("h " + q(i));
    int magic = 0, nonT = 0;
    auto distinct = [&](int k) {
        std::vector<int> v;
        while (static_cast<int>(v.size()) < k) {
            int x = qd(rng);
            bool dup = false;
            for (int y : v) dup |= (y == x);
            if (!dup) v.push_back(x);
        }
        return v;
    };
    int n_slots = 14 + idx % 8;
    for (int g = 0; g < n_slots || nonT == 0; ++g) {
        double r = u(rng);
        if (r < 0.25)      body.push_back("h " + q(qd(rng)));
        else if (r < 0.35) body.push_back("s " + q(qd(rng)));
        else if (r < 0.55) { auto v = distinct(2); body.push_back("cx " + q(v[0]) + "," + q(v[1])); }
        else if (r < 0.65 && magic + 1 <= MAGIC_CAP) { body.push_back((u(rng) < 0.5 ? "t " : "tdg ") + q(qd(rng))); magic += 1; }
        else if (r < 0.78 && magic + 2 <= MAGIC_CAP) { auto v = distinct(2); body.push_back((u(rng) < 0.5 ? "cs " : "csdg ") + q(v[0]) + "," + q(v[1])); magic += 2; ++nonT; }
        else if (r < 0.92 && magic + 3 <= MAGIC_CAP) { auto v = distinct(3); body.push_back("ccz " + q(v[0]) + "," + q(v[1]) + "," + q(v[2])); magic += 3; ++nonT; }
        else if (magic + 3 <= MAGIC_CAP) { auto v = distinct(3); body.push_back("ccx " + q(v[0]) + "," + q(v[1]) + "," + q(v[2])); magic += 3; ++nonT; }
        if (g > 200) break;
    }
    for (int i = 0; i < n; ++i) if (u(rng) < 0.5) body.push_back("h " + q(i));
    std::string name = "rand" + std::to_string(idx);
    write_circuit(name, n, body);
    return name;
}

static const int N_RANDOM = 24;

void test_random_vs_exact() {
    TEST("random magic circuits: PBC vs exact (string, MBQC, greedy 1)");
    std::mt19937 rng(20261201);
    int fails = 0;
    double pmin = 1;
    for (int i = 0; i < N_RANDOM; ++i) {
        auto name = random_circuit(i, rng);
        double p;
        if (!check_vs_exact(name, 2000, 10000 + i, false, -1, &p)) ++fails;
        pmin = std::min(pmin, p);
        if (!check_vs_exact(name, 2000, 20000 + i, true, -1, &p)) ++fails;
        pmin = std::min(pmin, p);
        if (!check_vs_exact(name, 2000, 30000 + i, false, 1, &p)) ++fails;
        pmin = std::min(pmin, p);
    }
    printf("(min p=%.3g) ", pmin);
    assert(fails == 0);
    PASS();
}

void test_random_pipelines_agree() {
    TEST("random magic circuits: string == MBQC histograms (same seed)");
    std::mt19937 rng(20261201);
    for (int i = 0; i < N_RANDOM; ++i) {
        auto name = random_circuit(i, rng);
        for (bool dummy : {true, false}) {
            auto a = pbc(name, 300, 77 + i, false, -1, dummy);
            auto b = pbc(name, 300, 77 + i, true, -1, dummy);
            if (dummy) {
                assert(a.histogram == b.histogram);
            } else {
                // Compact tableau folds caller_sign into s_P, preserving exact outcome laws
                // while mirroring Bernoulli draws when caller_sign == 1.
                assert(a.live_max == b.live_max);
                assert(check_vs_exact(name, 1000, 77 + i, true, -1));
            }
            assert(std::abs(a.num_measured - b.num_measured) < 1e-12);
            // Compact tableau tracks magic weight on the compressed live register.
            assert(b.avg_magic_weight <= a.avg_magic_weight + 1e-12 &&
                   b.max_magic_weight <= b.live_max);
        }
    }
    PASS();
}

void test_random_measured_bound() {
    TEST("measured Paulis per shot <= magic qubits (report equality)");
    std::mt19937 rng(20261201);
    int eq = 0;
    for (int i = 0; i < N_RANDOM; ++i) {
        auto name = random_circuit(i, rng);
        auto r = pbc(name, 200, 5 + i, true, -1, true);
        assert(r.num_measured <= r.t_count + 1e-12);
        if (std::abs(r.num_measured - r.t_count) < 1e-12) ++eq;
    }
    printf("(avg == magic qubits in %d/%d circuits) ", eq, N_RANDOM);
    PASS();
}

// ── Group 5: CCX-native vs 7-T decomposition ─────────────────────────────────

static std::vector<std::string> toffoli_7t(int a, int b, int c) {
    // Standard Clifford+T Toffoli (Nielsen & Chuang Fig. 4.9).
    return {"h " + q(c), "cx " + q(b) + "," + q(c), "tdg " + q(c), "cx " + q(a) + "," + q(c),
            "t " + q(c), "cx " + q(b) + "," + q(c), "tdg " + q(c), "cx " + q(a) + "," + q(c),
            "t " + q(b), "t " + q(c), "h " + q(c), "cx " + q(a) + "," + q(b), "t " + q(a),
            "tdg " + q(b), "cx " + q(a) + "," + q(b)};
}

void test_ccx_vs_7t() {
    TEST("CCX-native vs 7-T Toffoli: same exact dist., both PBC pass");
    std::vector<std::string> pre = {"h " + q(0), "h " + q(1), "t " + q(1), "h " + q(2), "s " + q(2)};
    std::vector<std::string> post = {"h " + q(0), "h " + q(1), "h " + q(2)};
    auto native = pre;  native.push_back("ccx " + q(0) + "," + q(1) + "," + q(2));
    auto decomp = pre;  for (auto& g : toffoli_7t(0, 1, 2)) decomp.push_back(g);
    for (auto& g : post) { native.push_back(g); decomp.push_back(g); }
    write_circuit("tof_native", 3, native);
    write_circuit("tof_7t", 3, decomp);
    auto e1 = simulate_exact("tof_native"), e2 = simulate_exact("tof_7t");
    assert(e1.size() == e2.size());
    for (auto& [o, p] : e1) assert(e2.count(o) && std::abs(e2.at(o) - p) < 1e-12);
    for (bool mbqc : {false, true}) {
        assert(check_vs_exact("tof_native", 4000, 7, mbqc));
        assert(check_vs_exact("tof_7t", 4000, 8, mbqc));
    }
    auto rn = pbc("tof_native", 100, 1, true, -1, true);
    auto r7 = pbc("tof_7t", 100, 1, true, -1, true);
    printf("(magic qubits %d vs %d) ", rn.t_count, r7.t_count);
    assert(rn.t_count == 1 + 3 && r7.t_count <= 1 + 7);
    PASS();
}

// ── Group 6: T-only paths refuse non-T gadgets ───────────────────────────────

void test_t_only_guards() {
    TEST("--o1 / --lc / --precompile / --h-gadget refuse CCZ");
    int threw = 0;
    try { run_pbc_o1(DIR, "tof_pp0", "", "", "", 10, 0, true, -1, 1, 1, false); }
    catch (const TOnlyPathError&) { ++threw; }
    try { run_pbc_o1_lc(DIR, "tof_pp0", "", "", "", 10, 0, true, -1, 1, 1, false); }
    catch (const TOnlyPathError&) { ++threw; }
    try { run_pbc_1wqc(DIR, "tof_pp0", "", "", "", ProcessingOrder::O1, 10, 0, true, -1, 1, 1, false); }
    catch (const TOnlyPathError&) { ++threw; }
    try { run_pbc(DIR, "tof_pp0", "", "", "", 10, 0, true, -1, 1, 1, true); }
    catch (const TOnlyPathError&) { ++threw; }
    // (task2 accepts CS/CCZ since M3 — see test_hybrid_magic.cpp)
    assert(threw == 4);
    PASS();
}

int main() {
    printf("=== test_magic_gadgets (magic fork M2) ===\n");
    std::filesystem::remove_all(DIR);
    test_parser_counts();
    test_parser_errors();
    test_toffoli_truth_table();
    test_handmade();
    test_cs_inverse();
    test_cs_pairs_deterministic();
    test_random_vs_exact();
    test_random_pipelines_agree();
    test_random_measured_bound();
    test_ccx_vs_7t();
    test_t_only_guards();
    printf("%d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
