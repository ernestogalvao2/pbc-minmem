// test_hybrid_magic.cpp — [magic fork, M3] hybrid PBC (Task 2) with virtual
// T† / CS / CS† / CCZ gadgets.
//
// Group 1: decomposition tables — sum_j w_j |s_j><s_j| reproduces the gadget's
//          resource state (statevector prep of every term); l1 values
//          (sqrt2, 11/5, 23/9); cost ordering CCZ < T < CS per saved qubit.
// Group 2: virtual-gadget selection (--vq first-N; --max-magic exact minimum of prod l1^2).
// Group 3: estimates vs exact P(1): |p_hat - p| <= precision (Hoeffding, the
//          run's confidence 0.999) for virtual T† (PBC_cpp_opt bug), CS, CS†,
//          CCZ/CCX and a mixed circuit; string and MBQC pipelines give the same
//          per-sample results.

#include "../src/gadgets.h"
#include "../src/hybrid_decomp.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/statevector.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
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

using C = std::complex<double>;
static const std::string DIR = "build/test_hybrid_magic_tmp/";

static bool sw(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }
static std::string q(int i) { return "q[" + std::to_string(i) + "]"; }

// ── circuits + exact simulation (single measured qubit) ─────────────────────

static void write_circuit(const std::string& name, int n, const std::vector<std::string>& body,
                          int measured) {
    std::filesystem::create_directories(DIR);
    std::ofstream f(DIR + name + ".qasm");
    f << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c[1];\n";
    for (const auto& l : body) f << l << ";\n";
    f << "measure q[" << measured << "] -> c[0];\n";
}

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

static void phase_all_one(Statevector& sv, const std::vector<int>& qs, C ph) {
    int mask = 0;
    for (int x : qs) mask |= 1 << x;
    for (int i = 0; i < sv.dim(); ++i)
        if ((i & mask) == mask) sv.amps[i] *= ph;
}

static double exact_p1(const std::string& name) {
    std::ifstream f(DIR + name + ".qasm");
    std::string l;
    int n = 0, meas = -1;
    std::vector<std::string> lines;
    while (std::getline(f, l)) { if (sw(l, "qreg ")) n = operands(l)[0]; lines.push_back(l); }
    Statevector sv(n);
    for (const auto& x : lines) {
        if (sw(x, "OPENQASM") || sw(x, "include") || sw(x, "qreg") || sw(x, "creg")) continue;
        auto o = operands(x);
        if (sw(x, "h "))         sv.h(o[0]);
        else if (sw(x, "s "))    sv.s(o[0]);
        else if (sw(x, "t "))    sv.t(o[0]);
        else if (sw(x, "tdg "))  sv.tdg(o[0]);
        else if (sw(x, "cx "))   sv.cx(o[0], o[1]);
        else if (sw(x, "cs "))   phase_all_one(sv, {o[0], o[1]}, {0, 1});
        else if (sw(x, "csdg ")) phase_all_one(sv, {o[0], o[1]}, {0, -1});
        else if (sw(x, "ccz "))  phase_all_one(sv, {o[0], o[1], o[2]}, {-1, 0});
        else if (sw(x, "ccx ")) { sv.h(o[2]); phase_all_one(sv, {o[0], o[1], o[2]}, {-1, 0}); sv.h(o[2]); }
        else if (sw(x, "measure ")) meas = o[0];
        else throw std::runtime_error("exact_p1: unknown line " + x);
    }
    double p = 0;
    for (int i = 0; i < sv.dim(); ++i) if (i >> meas & 1) p += std::norm(sv.amps[i]);
    return p;
}

// ── Group 1: decomposition tables ────────────────────────────────────────────

static std::vector<C> density(const Statevector& sv) {
    int d = sv.dim();
    std::vector<C> rho(d * d);
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j) rho[i * d + j] = sv.amps[i] * std::conj(sv.amps[j]);
    return rho;
}

void test_tables_reproduce_states() {
    TEST("sum_j w_j |s_j><s_j| == resource state (all kinds)");
    for (GadgetKind k : {GadgetKind::T, GadgetKind::Tdg, GadgetKind::CS, GadgetKind::CSdg,
                         GadgetKind::CCZ}) {
        int n = gadget_size(k);
        Statevector target(n);
        prepare_magic_block(target, {k, 0, n});
        auto rho_t = density(target);
        const auto& d = virtual_decomp(k);
        std::vector<C> rho(rho_t.size(), 0.0);
        double l1 = 0;
        for (size_t j = 0; j < d.weights.size(); ++j) {
            Statevector sv(n);
            for (const auto& g : d.preps[j]) {
                if (g.op == 'h') sv.h(g.a);
                else if (g.op == 's') sv.s(g.a);
                else sv.cx(g.a, g.b);
            }
            auto r = density(sv);
            for (size_t x = 0; x < rho.size(); ++x) rho[x] += d.weights[j] * r[x];
            l1 += std::abs(d.weights[j]);
            assert(std::abs(d.probs[j] / std::abs(d.weights[j]) - d.probs[0] / std::abs(d.weights[0])) < 1e-12);
        }
        double err = 0;
        for (size_t x = 0; x < rho.size(); ++x) err = std::max(err, std::abs(rho[x] - rho_t[x]));
        assert(err < 1e-12);
        assert(std::abs(l1 - d.l1) < 1e-12);
    }
    PASS();
}

void test_l1_values() {
    TEST("l1: T,T† sqrt2; CS,CS† 11/5; CCZ 23/9; cost CCZ < T < CS");
    assert(std::abs(virtual_decomp(GadgetKind::T).l1 - std::sqrt(2.0)) < 1e-15);
    assert(virtual_decomp(GadgetKind::T).l1_sq == 2.0);
    assert(std::abs(virtual_decomp(GadgetKind::Tdg).l1 - std::sqrt(2.0)) < 1e-15);
    assert(std::abs(virtual_decomp(GadgetKind::CS).l1 - 11.0 / 5.0) < 1e-12);
    assert(std::abs(virtual_decomp(GadgetKind::CSdg).l1 - 11.0 / 5.0) < 1e-12);
    assert(std::abs(virtual_decomp(GadgetKind::CCZ).l1 - 23.0 / 9.0) < 1e-12);
    double cz = virtual_cost_per_qubit(GadgetKind::CCZ), ct = virtual_cost_per_qubit(GadgetKind::T),
           cs = virtual_cost_per_qubit(GadgetKind::CS);
    printf("(per qubit: CCZ %.4f, T %.4f, CS %.4f) ", cz, ct, cs);
    assert(cz < ct && ct < cs);
    PASS();
}

// ── Group 2: selection ───────────────────────────────────────────────────────

static const std::vector<std::string> MIXED = {
    "h " + q(0), "h " + q(1), "h " + q(2), "h " + q(3),
    "t " + q(0), "h " + q(0),   // h pins the T (else t_opt commutes it past the diagonal gates)
    "cs " + q(1) + "," + q(2), "ccz " + q(0) + "," + q(1) + "," + q(3),
    "h " + q(1), "csdg " + q(3) + "," + q(0), "h " + q(3), "tdg " + q(3), "h " + q(3),
    "cx " + q(3) + "," + q(2), "h " + q(0), "h " + q(2)};

void test_selection() {
    TEST("--vq first-N and --max-magic minimum-overhead selection");
    write_circuit("mixed", 4, MIXED, 2);
    // gadgets in order: T(1) CS(2) CCZ(3) CSdg(2) Tdg(1) = 9 magic qubits
    {
        auto msi = QuCircT2(DIR, "mixed", 2).msi_circuit("", "");
        assert(msi.t_count == 9 && msi.n_virtual_qubits == 3);
        assert(msi.virtual_blocks.size() == 2);
        assert(msi.virtual_blocks[0].kind == GadgetKind::T && msi.virtual_blocks[1].kind == GadgetKind::CS);
        assert(msi.virtual_blocks[0].first == 4 && msi.virtual_blocks[1].first == 5);
        int phys = 0;
        for (const auto& b : msi.magic_blocks) { assert(b.first == phys); phys += b.size; }
        assert(phys == 6);
    }
    {   // max 6 physical: cheapest per qubit = CCZ (saves 3) -> done
        auto msi = QuCircT2(DIR, "mixed", 1, 6).msi_circuit("", "");
        assert(msi.virtual_blocks.size() == 1 && msi.virtual_blocks[0].kind == GadgetKind::CCZ);
        assert(msi.n_virtual_qubits == 3);
    }
    {   // max 4: CCZ, then T (earliest T-type), then Tdg
        auto msi = QuCircT2(DIR, "mixed", 1, 4).msi_circuit("", "");
        assert(msi.n_virtual_qubits == 5 && msi.virtual_blocks.size() == 3);
        int nccz = 0, nt = 0;
        for (auto& b : msi.virtual_blocks) { nccz += b.kind == GadgetKind::CCZ; nt += is_t_like(b.kind); }
        assert(nccz == 1 && nt == 2);
    }
    {   // [M4] exact minimum, no overshoot: gadgets T, CCZ, CCZ (7 qubits), max 3 => save 4.
        // CCZ+T: l1^2 = 2 (23/9)^2 = 13.06; both CCZs (the M3 per-qubit rule): 42.6.
        write_circuit("overshoot", 4, {"h " + q(0), "h " + q(1), "h " + q(2), "h " + q(3),
                                       "t " + q(0), "h " + q(0),
                                       "ccz " + q(0) + "," + q(1) + "," + q(2), "h " + q(2),
                                       "ccz " + q(1) + "," + q(2) + "," + q(3), "h " + q(1)}, 0);
        auto msi = QuCircT2(DIR, "overshoot", 1, 3).msi_circuit("", "");
        assert(msi.t_count == 7 && msi.n_virtual_qubits == 4 && msi.virtual_blocks.size() == 2);
        int nccz = 0, nt = 0;
        for (auto& b : msi.virtual_blocks) { nccz += b.kind == GadgetKind::CCZ; nt += is_t_like(b.kind); }
        assert(nccz == 1 && nt == 1);
        int phys = 0;
        for (const auto& b : msi.magic_blocks) phys += b.size;
        assert(phys == 3 && msi.magic_blocks.size() == 1 && msi.magic_blocks[0].kind == GadgetKind::CCZ);
    }
    bool threw = false;   // nothing to virtualize
    try { QuCircT2(DIR, "mixed", 1, 9).msi_circuit("", ""); } catch (const VirtualQubitError&) { threw = true; }
    assert(threw);
    threw = false;        // more virtual gadgets than gadgets
    try { QuCircT2(DIR, "mixed", 6).msi_circuit("", ""); } catch (const VirtualQubitError&) { threw = true; }
    assert(threw);
    PASS();
}

// ── Group 3: estimates vs exact ──────────────────────────────────────────────

static const double EPS = 0.025, CONF = 0.999;

static void check_estimate(const std::string& name, int vq, int max_magic, unsigned seed,
                           double expect_l1 = -1, bool both_pipelines = true) {
    double p = exact_p1(name);
    auto r = hybrid_pbc(DIR, name, "MSI_" + name, "Res_" + name, -1, vq, EPS, CONF, seed, 4,
                        false, max_magic);
    printf("\n    %-10s vq=%d max=%2d  exact %.4f  est %.4f  samples %lld  l1 %.4f", name.c_str(),
           vq, max_magic, p, r.probability, static_cast<long long>(r.nr_samples), r.l1_norm);
    assert(std::abs(r.probability - p) <= EPS);
    if (expect_l1 > 0) assert(std::abs(r.l1_norm - expect_l1) < 1e-12);
    if (both_pipelines) {
        auto m = hybrid_pbc_mbqc(DIR, name, "MSI_" + name, "Res_" + name, -1, vq, EPS, CONF, seed, 4,
                                 false, max_magic);
        assert(m.results == r.results);
    }
}

void test_estimates() {
    TEST("hybrid estimates within precision of exact (virtual T†,CS,CCZ)");
    // virtual T† (PBC_cpp_opt used |A> for it: estimate 0.25 instead of 0.75)
    write_circuit("vtdg", 1, {"h " + q(0), "tdg " + q(0), "h " + q(0), "t " + q(0), "h " + q(0)}, 0);
    check_estimate("vtdg", 1, -1, 3, std::sqrt(2.0));
    // virtual CS / CS† (Z-basis control so both correction branches occur)
    // (CS is the FIRST gadget, so --vq 1 virtualizes it; H S H puts the control in
    //  an unbiased Z-basis superposition)
    write_circuit("vcs", 2, {"h " + q(0), "s " + q(0), "h " + q(0), "h " + q(1),
                             "cs " + q(0) + "," + q(1), "h " + q(1), "t " + q(1), "h " + q(1)}, 1);
    check_estimate("vcs", 1, -1, 4, 11.0 / 5.0);
    write_circuit("vcsdg", 2, {"h " + q(0), "s " + q(0), "h " + q(0), "h " + q(1),
                               "csdg " + q(0) + "," + q(1), "h " + q(1), "t " + q(1), "h " + q(1)}, 1);
    check_estimate("vcsdg", 1, -1, 5, 11.0 / 5.0);
    // virtual CCZ (via ccx), one physical T afterwards
    write_circuit("vccz", 3, {"h " + q(0), "t " + q(0), "h " + q(0), "h " + q(1),
                              "ccx " + q(0) + "," + q(1) + "," + q(2), "h " + q(2), "t " + q(2),
                              "h " + q(2)}, 2);
    check_estimate("vccz", 2, -1, 6, std::sqrt(2.0) * 23.0 / 9.0);    // virtual: T and CCZ
    check_estimate("vccz", 1, 2, 7, 23.0 / 9.0);     // --max-magic 2: CCZ virtual, T,T physical
    // mixed circuit, minimum overhead down to 4 physical magic qubits
    check_estimate("mixed", 1, 4, 8, 2.0 * 23.0 / 9.0);
    printf("\n  %-62s ", "");
    PASS();
}

int main() {
    printf("=== test_hybrid_magic (magic fork M3) ===\n");
    std::filesystem::remove_all(DIR);
    test_tables_reproduce_states();
    test_l1_values();
    test_selection();
    test_estimates();
    printf("%d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
