// test_nf_tree.cpp — [2b, 2026-12-03] normal-form tree (--nf-tree) and free-gadget
// removal (--free-gadgets), nf_tree.{h,cpp}.  T/T† scope (PLAN_2b_nf_free.md, S1).
//
// Group 1: Deutsch-Jozsa circuit of arXiv:2610.30315 SM F (Fig. S2(b)), four readout
//          choices: free gadgets, magic qubits left, r, A, D, layers, reference Paulis
//          and the deterministic y1 = 1, as in the paper and in PACTS.
// Group 2: small cases: T on |0> is free; H T H is not; the pass through QuCirc
//          (flag) equals remove_free_gadgets; the flag is off by default.
// Group 3: random T/T† circuits (all or some qubits measured), exact laws:
//          the law of the MSI with the free gadgets deleted = law of the input circuit;
//          control: deleting a NON-free gadget changes the law in most circuits.
// Group 4: tree counts A, D, r = report Proposition 5 (dephased skeleton) before and
//          after deletion; r = magic qubits after deletion when every qubit is measured;
//          every quantum Pauli acts on the magic register.
// Group 5: the real pipelines (string and --mbqc, statevector mode) with the flag on, on
//          the DJ variants and random circuits: histograms vs the exact law (chi-squared),
//          and the pass really ran (fewer magic qubits).  This also checks the correction
//          lines and the renumbering, which the exact-law test of Group 3 ignores.
// Group 6: [S1.4] Task 2 (hybrid, string and MBQC) with the flag: free gadgets are deleted
//          before the virtual ones are chosen (--max-magic); estimates vs the exact
//          probability; the number of virtual qubits (sample overhead) never grows and
//          shrinks when gadgets are freed.  Flag off, one virtual gadget: estimates vs exact
//          (regression for B3: Task 2 read the LAST outcome instead of the readout).
// Group 7: [S3] CS/CS†/CCZ/CCX circuits: free qubits of a block => the block is replaced
//          by Z measurements of its free wires (auxiliary q_stab qubits, c_aux bits) and
//          the gate restricted to the outcomes (reduce_blocks).  Exact laws by a branch-sum
//          simulator of the rewritten MSI (aux measurements = branches, aux-conditioned
//          lines applied per branch, remaining gadgets re-expanded to their gates); control:
//          reducing a NON-free block qubit changes the law in most circuits; real pipelines
//          (string, --mbqc, statevector) vs the exact input law; --nf-tree refuses.
// Group 8: [P2] free-group pass (rot_reduce.h), --merge-commuting and --free-groups, on random
//          T/T†/CS/CS†/CCZ/CCX circuits with Pauli X gates (sign flips): exact law of the
//          rewritten MSI = input law (both modes); merge mode adds no auxiliary qubit; magic
//          qubits never more than without the pass, merge mode, or --free-gadgets (S3);
//          deterministic; --nf-tree refuses circuits with auxiliary qubits; real pipelines
//          (string, --mbqc) vs the exact input law.
// Group 9: [B4] --free-groups on grid circuits of the PG23 / arXiv:2610.30315 kind (Boixo CZ
//          layouts, idle slots S/H/T): exact law of the rewritten MSI = input law (both modes),
//          on circuits/magic/grid_b4.qasm (the circuit that exposed B4: a merged member was
//          moved past a gate of an earlier group that it anticommutes with) and on random 3x3 /
//          2x4 / 3x4 grids (1200; the old code fails on 1 of them, and on grid_b4); magic never
//          more than with --free-gadgets.
// Group 10: [two-sided] --two-sided (mode 3 of the group pass): early measurements of readout
//          products that commute with every magic gate still to come.  Exact law of the rewritten
//          MSI = input law on random T/T†/CS/CS†/CCZ/CCX circuits (all or some qubits measured)
//          and on 2x3 / 2x4 / 3x3 grids, with a branch-sum simulator on the data qubits only
//          (checked against msi_law_blocks); control: the same measurements made one magic gate
//          too early change the law; same magic count as --free-groups; real pipelines (string,
//          --mbqc) vs the exact law; the live register shrinks and is <= floor(T/2) + 1.
// Group 13: [review 2026-12-05, bug 10] a merged class whose members cancel exactly (T and T†
//          on one axis that the T-count optimizer could not bring together) emits nothing and
//          records no event: exact laws in modes 1-4; on a 2-qubit example the two-sided
//          schedule makes one more early readout and holds one qubit less than with the event
//          kept (control: identity_event_test_keep, the behaviour before the fix); a class
//          left as a Clifford (T T = S) keeps its event; random circuits with a planted
//          cancelling pair; real pipelines against the exact law.
// Group 14: [review 2026-12-05, P1.1] group_rank_cap() above 12: on 13- and 14-qubit circuits with
//          one layer of commuting rotations of rank n, the layer is one group with the cap at
//          63 and several with the default; exact law of the pass output = input law for both,
//          modes 2-4; default cap = explicit 12, line for line; pipelines against the exact law.
// Group 11: [reorder] --reorder (mode 4): the magic gates in a new order (only commuting ones
//          exchanged) chosen to lower the register, then written at the front in the rotation
//          frame.  Exact law of the rewritten MSI = input law on layered random T/T†/CS/CS†/CCZ
//          circuits (Trotter-like; all or some qubits measured) and on grids; control: one
//          anticommuting pair exchanged changes the law; same magic count and non-early auxiliary
//          measurements as --two-sided; predicted register never larger; deterministic; Trotter /
//          QAOA circuits (register n+1 -> a few qubits, = prediction + 1); real pipelines vs the
//          exact law.

#include "../src/nf_tree.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/rot_reduce.h"
#include "../src/statevector.h"
#include "../src/t_opt.h"
#include "../src/gadgets.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

static int tests_run = 0, tests_passed = 0;
#define TEST(name) do { ++tests_run; printf("  %-62s ", (name)); fflush(stdout); } while (0)
#define PASS() do { ++tests_passed; printf("OK\n"); } while (0)
#define FAIL(msg) do { printf("FAIL: %s\n", (msg)); } while (0)

static const std::string DIR = "build/test_dirs/test_nf_tree/";

static bool sw(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

static void write_qasm(const std::string& name, int n, const std::vector<std::string>& body,
                       const std::vector<int>& measured) {
    std::filesystem::create_directories(DIR);
    std::ofstream f(DIR + name + ".qasm");
    f << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << n << "];\ncreg c["
      << measured.size() << "];\n";
    for (const auto& l : body) f << l << ";\n";
    for (size_t i = 0; i < measured.size(); ++i)
        f << "measure q[" << measured[i] << "] -> c[" << i << "];\n";
}

static std::vector<int> brackets(const std::string& line) {
    std::vector<int> out;
    size_t p = 0;
    while ((p = line.find('[', p)) != std::string::npos) {
        auto r = line.find(']', p);
        out.push_back(std::stoi(line.substr(p + 1, r - p - 1)));
        p = r;
    }
    return out;
}

using Law = std::map<std::string, double>;

static Law law_of(const Statevector& sv, const std::vector<int>& measured) {
    Law L;
    for (int i = 0; i < sv.dim(); ++i) {
        const double p = std::norm(sv.amps[i]);
        if (p < 1e-14) continue;
        std::string key;
        for (int m : measured) key += ((i >> m) & 1) ? '1' : '0';
        L[key] += p;
    }
    return L;
}

static double tvd(const Law& a, const Law& b) {
    std::set<std::string> keys;
    for (auto& [k, v] : a) keys.insert(k);
    for (auto& [k, v] : b) keys.insert(k);
    double d = 0;
    for (auto& k : keys) {
        auto ia = a.find(k), ib = b.find(k);
        d += std::fabs((ia == a.end() ? 0 : ia->second) - (ib == b.end() ? 0 : ib->second));
    }
    return d / 2;
}

// Exact law of an input circuit (gates h, s, cx, t, tdg; measure lines at the end).
static Law input_law(const std::string& name, int n) {
    std::ifstream f(DIR + name + ".qasm");
    std::string line;
    Statevector sv(n);
    std::vector<int> measured;
    while (std::getline(f, line)) {
        auto o = brackets(line);
        if (sw(line, "h ")) sv.h(o[0]);
        else if (sw(line, "s ")) sv.s(o[0]);
        else if (sw(line, "tdg ")) sv.tdg(o[0]);
        else if (sw(line, "t ")) sv.t(o[0]);
        else if (sw(line, "cx ")) sv.cx(o[0], o[1]);
        else if (sw(line, "measure ")) measured.push_back(o[0]);
    }
    return law_of(sv, measured);
}

// Exact law of a gadgetized circuit with every remaining gadget re-expanded to T / T†
// on its data qubit (gadget CNOT -> phase gate; magic measures and if-lines ignored).
static Law msi_law(const MsiResult& msi) {
    Statevector sv(msi.q_count);
    std::set<int> tdg(msi.tdg_indices.begin(), msi.tdg_indices.end());
    std::vector<int> measured;
    for (const auto& line : msi.circuit_list) {
        if (sw(line, "if(")) continue;
        auto o = brackets(line);
        if (sw(line, "cx q_stab[") && line.find("q_magic[") != std::string::npos) {
            if (tdg.count(o[1])) sv.tdg(o[0]); else sv.t(o[0]);
        } else if (sw(line, "cx ")) sv.cx(o[0], o[1]);
        else if (sw(line, "h ")) sv.h(o[0]);
        else if (sw(line, "s ")) sv.s(o[0]);
        else if (sw(line, "measure q_stab[")) measured.push_back(o[0]);
    }
    return law_of(sv, measured);
}


// chi-squared p-value with rare bins pooled (as in test_rus.cpp)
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
static double chi2_p(const Law& exact, const std::map<std::string, int>& hist, int shots) {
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

static MsiResult msi_of(const std::string& name, bool free_flag = false) {
    QuCirc qc(DIR, name);
    qc.set_free_gadgets(free_flag);
    return qc.msi_circuit("", "");
}

// ───────────────────────── Group 1: Deutsch-Jozsa (SM F) ─────────────────────────

static std::vector<std::string> dj_body() {
    // Fig. S2(b) of arXiv:2610.30315 (x = h s s h, T† = t s s s), gate set {h, s, cx, t}
    return {"h q[3]", "s q[3]", "s q[3]", "h q[3]",
            "h q[0]", "h q[1]", "h q[2]", "h q[3]", "h q[3]",
            "cx q[2],q[3]", "t q[3]", "s q[3]", "s q[3]", "s q[3]",
            "cx q[1],q[3]", "t q[3]",
            "cx q[2],q[3]", "t q[3]", "s q[3]", "s q[3]", "s q[3]",
            "t q[2]", "cx q[1],q[3]", "t q[3]", "cx q[1],q[2]", "h q[3]",
            "t q[1]", "t q[2]", "s q[2]", "s q[2]", "s q[2]", "cx q[1],q[2]",
            "cx q[0],q[3]", "h q[0]", "h q[1]", "h q[2]"};
}

static void group1() {
    printf("Group 1: Deutsch-Jozsa example (SM F of arXiv:2610.30315)\n");
    struct Case { const char* name; std::vector<int> meas; int t_left, r, A, D, layers; };
    const Case cases[] = {{"dj_all", {0, 1, 2}, 6, 6, 2, 1, 2},
                          {"dj_y1", {0}, 0, 0, 0, 1, 0},
                          {"dj_y2", {1}, 4, 3, 2, 0, 2},
                          {"dj_y3", {2}, 4, 3, 2, 0, 2}};
    for (const auto& c : cases) {
        write_qasm(c.name, 4, dj_body(), c.meas);
        const MsiResult m0 = msi_of(c.name);
        std::vector<int> removed;
        const MsiResult m1 = remove_free_gadgets(m0, &removed);
        const NfTree tr = build_nf_tree(m1);
        char label[96];
        std::snprintf(label, sizeof label, "%s: 7 T -> %d magic, r=%d A=%d D=%d, %d layers", c.name,
                      c.t_left, c.r, c.A, c.D, c.layers);
        TEST(label);
        if (m0.t_count != 7 || m1.t_count != c.t_left || tr.r != c.r || tr.A != c.A ||
            tr.D != c.D || tr.layers != c.layers || tr.depth_dag != c.layers ||
            static_cast<int>(removed.size()) != 7 - c.t_left) {
            char b[160];
            std::snprintf(b, sizeof b, "t %d->%d r=%d A=%d D=%d layers=%d dag=%d", m0.t_count,
                          m1.t_count, tr.r, tr.A, tr.D, tr.layers, tr.depth_dag);
            FAIL(b);
        } else PASS();
        TEST((std::string(c.name) + ": law unchanged by the deletion (exact)").c_str());
        const double d = tvd(input_law(c.name, 4), msi_law(m1));
        if (d > 1e-9) FAIL(("TVD " + std::to_string(d)).c_str()); else PASS();
    }
    {   // y1 deterministic = 1 (first readout of dj_all is d1 with outcome 1)
        const NfTree tr = build_nf_tree(remove_free_gadgets(msi_of("dj_all")));
        TEST("dj_all: first readout is d1 with pseudo-outcome 1 (y1 = 1)");
        const int r0 = tr.n_gadget_meas;
        if (tr.types.at(r0) != "d1" || tr.pseudo.at(r0) != 1) FAIL(tr.types.at(r0).c_str());
        else PASS();
    }
    {   // reference Paulis of the y3 variant = PACTS output (-ZIZI, -IZIZ, -YYXX)
        const NfTree tr = build_nf_tree(remove_free_gadgets(msi_of("dj_y3")));
        TEST("dj_y3: reference Paulis -ZIZI, -IZIZ, -YYXX (as PACTS)");
        std::vector<std::string> got;
        for (int i = 0; i < tr.r; ++i) got.push_back(tr.magic_string(i));
        if (got != std::vector<std::string>{"-ZIZI", "-IZIZ", "-YYXX"}) {
            std::string s;
            for (auto& g : got) s += g + " ";
            FAIL(s.c_str());
        } else PASS();
    }
}

// ───────────────────────── Group 2: small cases, flag ─────────────────────────

static void group2() {
    printf("Group 2: small cases and the QuCirc flag\n");
    // q0: T on |0> (free; not removed by the T-count optimizer), then H;
    // q1: H T H (not free).  Both measured.
    write_qasm("small", 2, {"t q[0]", "h q[0]", "h q[1]", "t q[1]", "h q[1]"}, {0, 1});
    const MsiResult m0 = msi_of("small");
    TEST("small: optimizer keeps both T gates");
    if (m0.t_count != 2) FAIL(std::to_string(m0.t_count).c_str()); else PASS();
    TEST("small: free gadgets = {T on |0>} only");
    const auto f = free_gadgets(m0);
    if (f != std::vector<int>{0}) FAIL(("size " + std::to_string(f.size())).c_str()); else PASS();
    TEST("small: flag on QuCirc gives the same MSI as remove_free_gadgets");
    const MsiResult a = msi_of("small", true), b = remove_free_gadgets(m0);
    if (a.circuit_list != b.circuit_list || a.free_pass != 1 || a.free_removed != std::vector<int>{0})
        FAIL("differs"); else PASS();
    TEST("small: flag off by default (free_pass = -1, MSI unchanged)");
    QuCirc qc(DIR, "small");
    const MsiResult c = qc.msi_circuit("", "");
    if (c.free_pass != -1 || c.circuit_list != m0.circuit_list) FAIL("default on"); else PASS();
    TEST("small: deleted MSI is well formed (registers, counts)");
    bool ok = b.t_count == 1 && b.nr_mmts == m0.nr_mmts - 1 && b.n_t == 1 &&
              b.magic_blocks.size() == 1 && b.magic_blocks[0].first == 0;
    for (const auto& l : b.circuit_list) {
        if (sw(l, "qreg q_magic[") && l != "qreg q_magic[1];\n") ok = false;
        if (l.find("q_magic[1]") != std::string::npos && !sw(l, "qreg")) ok = false;
    }
    if (!ok) FAIL("malformed"); else PASS();
    TEST("small: law unchanged (exact)");
    const double d = tvd(input_law("small", 2), msi_law(b));
    if (d > 1e-9) FAIL(std::to_string(d).c_str()); else PASS();
}

// ───────────────────────── Group 3: random circuits, exact ─────────────────────────

static std::vector<std::string> random_body(std::mt19937& rng, int n, int ng, int nt) {
    std::vector<std::string> g;
    for (int i = 0; i < nt; ++i) g.push_back(rng() % 4 == 0 ? "tdg" : "t");
    const char* cl[] = {"h", "s", "cx", "cx", "h"};
    while (static_cast<int>(g.size()) < ng) g.push_back(cl[rng() % 5]);
    std::shuffle(g.begin(), g.end(), rng);
    std::vector<std::string> body;
    for (const auto& x : g) {
        if (x == "cx") {
            int a = rng() % n, b = rng() % (n - 1);
            if (b >= a) ++b;
            body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "]");
        } else {
            body.push_back(x + " q[" + std::to_string(rng() % n) + "]");
        }
    }
    return body;
}

struct G3Stats { int circuits = 0, with_free = 0, freed = 0, law_ok = 0, law_bad = 0;
                 int ctrl_tested = 0, ctrl_changed = 0, skel_ok = 0, skel_bad = 0,
                 r_eq_t = 0, all_meas = 0, magic_ok = 0; };

static void run_random(std::mt19937& rng, bool all_measured, G3Stats& s, int ncirc) {
    for (int c = 0; c < ncirc; ++c) {
        const int n = 2 + rng() % 4;               // 2..5 qubits
        const int nt = 1 + rng() % 9;               // 1..9 T-type gates
        const int ng = nt + 4 + rng() % 40;
        std::vector<int> meas;
        for (int i = 0; i < n; ++i)
            if (all_measured || rng() % 2 || i == n - 1) meas.push_back(i);
        const std::string name = std::string("rnd_") + (all_measured ? "a" : "s") +
                                 std::to_string(c);
        write_qasm(name, n, random_body(rng, n, ng, nt), meas);
        MsiResult m0;
        try { m0 = msi_of(name); } catch (const StabilizerInputError&) { continue; }
        ++s.circuits;
        const Law exact = input_law(name, n);
        std::vector<int> removed;
        const MsiResult m1 = remove_free_gadgets(m0, &removed);
        if (!removed.empty()) { ++s.with_free; s.freed += static_cast<int>(removed.size()); }
        (tvd(exact, msi_law(m1)) < 1e-9 ? s.law_ok : s.law_bad)++;
        // control: delete one NON-free gadget
        std::set<int> fr(removed.begin(), removed.end());
        for (int k = 0; k < m0.t_count; ++k) {
            if (fr.count(k)) continue;
            ++s.ctrl_tested;
            if (tvd(exact, msi_law(delete_gadgets(m0, {k}))) > 1e-9) ++s.ctrl_changed;
            break;
        }
        // Group 4 checks on both MSIs
        for (const MsiResult* m : {static_cast<const MsiResult*>(&m0), &m1}) {
            const NfTree tr = build_nf_tree(*m);
            const SkeletonCounts sk = dephased_skeleton_counts(m->circuit_list, m->q_count);
            const bool ok = sk.valid && sk.A == tr.A && sk.D == tr.D &&
                            m->t_count - sk.offset == tr.r;
            (ok ? s.skel_ok : s.skel_bad)++;
            bool mag = true;
            for (int i = 0; i < tr.r; ++i) {
                const std::string ms = tr.magic_string(i);
                if (ms.find_first_not_of("+-I") == std::string::npos) mag = false;
            }
            if (mag) ++s.magic_ok;
        }
        if (all_measured) { ++s.all_meas; if (build_nf_tree(m1).r == m1.t_count) ++s.r_eq_t; }
    }
}

static void group3_4() {
    printf("Group 3: random T/T-dagger circuits, exact laws\n");
    std::mt19937 rng(20261203);
    G3Stats s;
    run_random(rng, true, s, 150);
    run_random(rng, false, s, 150);
    char b[128];
    std::snprintf(b, sizeof b, "%d circuits, %d with free gadgets (%d gadgets deleted)",
                  s.circuits, s.with_free, s.freed);
    TEST(b);
    if (s.circuits < 250 || s.with_free < 50) FAIL("too few"); else PASS();
    std::snprintf(b, sizeof b, "law unchanged after deletion: %d/%d", s.law_ok, s.law_ok + s.law_bad);
    TEST(b);
    if (s.law_bad) FAIL("law changed"); else PASS();
    std::snprintf(b, sizeof b, "control, non-free deleted: law changed %d/%d", s.ctrl_changed,
                  s.ctrl_tested);
    TEST(b);
    if (s.ctrl_tested < 100 || s.ctrl_changed < 0.8 * s.ctrl_tested) FAIL("control"); else PASS();
    printf("Group 4: tree counts vs report Proposition 5\n");
    std::snprintf(b, sizeof b, "A, D, r = dephased skeleton: %d/%d", s.skel_ok, s.skel_ok + s.skel_bad);
    TEST(b);
    if (s.skel_bad) FAIL("mismatch"); else PASS();
    std::snprintf(b, sizeof b, "all measured: r = magic qubits after deletion %d/%d", s.r_eq_t,
                  s.all_meas);
    TEST(b);
    if (s.r_eq_t != s.all_meas) FAIL("r != t"); else PASS();
    std::snprintf(b, sizeof b, "every quantum Pauli acts on the magic register (%d)", s.magic_ok);
    TEST(b);
    if (s.magic_ok != 2 * s.circuits) FAIL("trivial Pauli"); else PASS();
}


// ───────────────────────── Group 5: real pipelines with the flag ─────────────────────────

static void group5() {
    printf("Group 5: string and MBQC pipelines with --free-gadgets (statevector)\n");
    const int SHOTS = 3000;
    std::vector<std::pair<std::string, int>> circs = {{"dj_all", 4}, {"dj_y1", 4}, {"dj_y2", 4},
                                                      {"dj_y3", 4}, {"small", 2}};
    std::mt19937 rng(777);
    for (int c = 0; c < 40; ++c) {
        const int n = 2 + rng() % 3, nt = 2 + rng() % 6, ng = nt + 6 + rng() % 25;
        std::vector<int> meas;
        for (int i = 0; i < n; ++i) if (c % 2 == 0 || rng() % 2 || i == 0) meas.push_back(i);
        const std::string name = "pipe" + std::to_string(c);
        write_qasm(name, n, random_body(rng, n, ng, nt), meas);
        circs.push_back({name, n});
    }
    int ran = 0, reduced = 0, bad = 0, worst_i = -1;
    double worst = 1.0;
    QuCirc::free_gadgets_default() = true;
    for (size_t i = 0; i < circs.size(); ++i) {
        const auto& [name, n] = circs[i];
        MsiResult m_off;
        { QuCirc qc(DIR, name); qc.set_free_gadgets(false);
          try { m_off = qc.msi_circuit("", ""); } catch (const StabilizerInputError&) { continue; } }
        const Law exact = input_law(name, n);
        for (int mbqc = 0; mbqc < 2; ++mbqc) {
            PbcResult r = mbqc
                ? run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, 11 + i, 1)
                : run_pbc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, 11 + i, 1);
            ++ran;
            if (r.t_count < m_off.t_count) ++reduced;
            const double p = chi2_p(exact, r.histogram, SHOTS);
            if (p < worst) { worst = p; worst_i = static_cast<int>(i); }
            if (p < 1e-4) ++bad;
        }
    }
    QuCirc::free_gadgets_default() = false;
    char b[128];
    std::snprintf(b, sizeof b, "%d runs, %d with fewer magic qubits", ran, reduced);
    TEST(b);
    if (ran < 80 || reduced < 30) FAIL("pass not exercised"); else PASS();
    std::snprintf(b, sizeof b, "histograms vs exact: chi2 p >= 1e-4 in all (min %.3g)", worst);
    TEST(b);
    if (bad) FAIL(circs[worst_i].first.c_str()); else PASS();
}


// ───────────────────────── Group 6: Task 2 (hybrid) with the flag ─────────────────────────

static void group6() {
    printf("Group 6: Task 2 (hybrid) with --free-gadgets\n");
    const double PREC = 0.05;
    std::vector<std::pair<std::string, int>> circs = {{"dj_y2", 4}, {"dj_y3", 4}};
    std::mt19937 rng(4242);
    for (int c = 0; c < 120; ++c) {
        const int n = 3 + rng() % 3, nt = 5 + rng() % 8, ng = nt + 10 + rng() % 30;
        const std::string name = "hyb" + std::to_string(c);
        write_qasm(name, n, random_body(rng, n, ng, nt), {static_cast<int>(rng() % n)});
        circs.push_back({name, n});
    }
    int runs = 0, within = 0, l1_up = 0, l1_down = 0, no_virtual = 0;
    int runs_off = 0, within_off = 0;
    double worst = 0, worst_off = 0;
    for (size_t i = 0; i < circs.size(); ++i) {
        const auto& [name, n] = circs[i];
        const Law ex = input_law(name, n);
        const double p1 = ex.count("1") ? ex.at("1") : 0.0;
        int t_free = 0;      // magic qubits left by the pass (Task 1 view of the same circuit)
        try { t_free = msi_of(name, true).t_count; } catch (const StabilizerInputError&) { continue; }
        if (t_free < 2) continue;
        const int max_magic = t_free - 2;          // two virtual T gadgets with the flag
        // virtual qubits chosen by Task 2 without / with the pass (structural, no sampling)
        int v_off = -1, v_on = -1;
        for (int flag = 0; flag < 2; ++flag) {
            QuCircT2 qc(DIR, name, 1, max_magic);
            qc.set_free_gadgets(flag == 1);
            try { (flag ? v_on : v_off) = qc.msi_circuit("", "").n_virtual_qubits; }
            catch (const std::exception&) {}
        }
        if (v_off >= 0 && v_on >= 0) {
            if (v_on > v_off) ++l1_up;
            if (v_on < v_off) ++l1_down;
        }
        QuCirc::free_gadgets_default() = true;
        for (int mbqc = 0; mbqc < 2; ++mbqc) {
            try {
                HybridPbcResult r = mbqc
                    ? hybrid_pbc_mbqc(DIR, name, "MSI_" + name, "", -1, 1, PREC, 0.99, 21 + i, 1,
                                      false, max_magic)
                    : hybrid_pbc(DIR, name, "MSI_" + name, "", -1, 1, PREC, 0.99, 21 + i, 1,
                                 false, max_magic);
                ++runs;
                const double e = std::fabs(r.probability - p1);
                worst = std::max(worst, e);
                if (e <= PREC) ++within;
                if (std::fabs(r.l1_norm - 2.0) > 1e-9) ++l1_up;   // two virtual T: l1 = sqrt2^2
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("needs no virtual gadget") != std::string::npos)
                    ++no_virtual;
                else { ++runs; worst = 1; }
            }
        }
        QuCirc::free_gadgets_default() = false;
        // [B3] flag off, one virtual gadget: the readout must be the output bit even when the
        // optimizer leaves a gadget measurement after it (estimates were ~1/2 before the fix)
        int t_opt = 0;
        try { t_opt = msi_of(name).t_count; } catch (const StabilizerInputError&) { continue; }
        for (int mbqc = 0; mbqc < 2; ++mbqc) {
            try {
                HybridPbcResult r = mbqc
                    ? hybrid_pbc_mbqc(DIR, name, "MSI_" + name, "", -1, 1, PREC, 0.99, 31 + i, 1,
                                      false, t_opt - 1)
                    : hybrid_pbc(DIR, name, "MSI_" + name, "", -1, 1, PREC, 0.99, 31 + i, 1,
                                 false, t_opt - 1);
                ++runs_off;
                const double e = std::fabs(r.probability - p1);
                worst_off = std::max(worst_off, e);
                if (e <= PREC) ++within_off;
            } catch (const std::exception&) { ++runs_off; worst_off = 1; }
        }
    }
    char b[128];
    std::snprintf(b, sizeof b, "%d estimates within %.2f of exact: %d (worst %.3f)", runs, PREC,
                  within, worst);
    TEST(b);
    if (runs < 20 || within != runs) FAIL("estimate off"); else PASS();
    std::snprintf(b, sizeof b, "flag off, 1 virtual: %d estimates within %.2f: %d (worst %.3f)",
                  runs_off, PREC, within_off, worst_off);
    TEST(b);
    if (runs_off < 20 || within_off != runs_off) FAIL("estimate off (B3?)"); else PASS();
    std::snprintf(b, sizeof b, "virtual qubits never grow (%d), fewer in %d; %d need none",
                  l1_up, l1_down, no_virtual);
    TEST(b);
    if (l1_up || l1_down < 5) FAIL("l1"); else PASS();
}

// ───────────────────────── Group 7: CS/CCZ blocks (S3) ─────────────────────────

static void diag_phase(Statevector& sv, const std::vector<int>& qs, std::complex<double> ph) {
    for (int i = 0; i < sv.dim(); ++i) {
        bool all = true;
        for (int q : qs) all = all && ((i >> q) & 1);
        if (all) sv.amps[i] *= ph;
    }
}
static const std::complex<double> I1(0.0, 1.0);

// Exact law of an input circuit with h, s, cx, t, tdg, cs, csdg, ccz, ccx.
static Law input_law_blocks(const std::string& name, int n) {
    std::ifstream f(DIR + name + ".qasm");
    std::string line;
    Statevector sv(n);
    std::vector<int> measured;
    while (std::getline(f, line)) {
        auto o = brackets(line);
        if (sw(line, "h ")) sv.h(o[0]);
        else if (sw(line, "s ")) sv.s(o[0]);
        else if (sw(line, "tdg ")) sv.tdg(o[0]);
        else if (sw(line, "t ")) sv.t(o[0]);
        else if (sw(line, "cx ")) sv.cx(o[0], o[1]);
        else if (sw(line, "csdg ")) diag_phase(sv, {o[0], o[1]}, -I1);
        else if (sw(line, "cs ")) diag_phase(sv, {o[0], o[1]}, I1);
        else if (sw(line, "ccz ")) diag_phase(sv, {o[0], o[1], o[2]}, -1.0);
        else if (sw(line, "ccx ")) { sv.h(o[2]); diag_phase(sv, {o[0], o[1], o[2]}, -1.0); sv.h(o[2]); }
        else if (sw(line, "measure ")) measured.push_back(o[0]);
    }
    return law_of(sv, measured);
}

// Exact law of a rewritten MSI: remaining gadget blocks re-expanded to their gates (their
// c_magic corrections ignored), auxiliary measurements into c_aux = branches, lines
// conditioned on c_aux bits applied per branch.
static Law msi_law_blocks(const MsiResult& msi) {
    struct Br { Statevector sv; std::map<std::string, int> bits; };
    std::vector<Br> brs{{Statevector(msi.q_count), {}}};
    std::vector<int> blk(msi.t_count, -1), wire(msi.t_count, -1);
    for (size_t i = 0; i < msi.magic_blocks.size(); ++i)
        for (int j = 0; j < msi.magic_blocks[i].size; ++j) blk[msi.magic_blocks[i].first + j] = i;
    std::vector<int> seen(msi.magic_blocks.size(), 0);
    std::vector<int> measured;
    for (const auto& line : msi.circuit_list) {
        std::string body = line;
        std::vector<std::string> keys;
        if (sw(line, "if(")) {
            size_t gp = 0;
            keys = parse_if_condition(line, &gp);
            if (sw(keys[0], "c_magic[")) continue;          // gadget correction
            body = line.substr(gp);
        }
        auto o = brackets(body);
        auto apply = [&](Br& b) {
            if (sw(body, "h ")) b.sv.h(o[0]);
            else if (sw(body, "s ")) b.sv.s(o[0]);
            else if (sw(body, "cx ")) b.sv.cx(o[0], o[1]);
        };
        if (sw(body, "cx q_stab[") && body.find("q_magic[") != std::string::npos) {
            const int m = o[1], bi = blk[m];
            wire[m] = o[0];
            if (++seen[bi] < msi.magic_blocks[bi].size) continue;
            const MagicBlock& B = msi.magic_blocks[bi];
            std::vector<int> w;
            for (int j = 0; j < B.size; ++j) w.push_back(wire[B.first + j]);
            for (auto& b : brs) {
                switch (B.kind) {
                    case GadgetKind::T: b.sv.t(w[0]); break;
                    case GadgetKind::Tdg: b.sv.tdg(w[0]); break;
                    case GadgetKind::CS: diag_phase(b.sv, w, I1); break;
                    case GadgetKind::CSdg: diag_phase(b.sv, w, -I1); break;
                    case GadgetKind::CCZ: diag_phase(b.sv, w, -1.0); break;
                    default: break;
                }
            }
        } else if (sw(body, "measure q_stab[") && body.find("c_aux[") != std::string::npos) {
            const std::string key = body.substr(body.find("c_aux["), body.find(']', body.find("c_aux[")) -
                                                body.find("c_aux[") + 1);
            std::vector<Br> next;
            for (auto& b : brs)
                for (int z = 0; z < 2; ++z) {
                    Br c = b;
                    double nrm = 0;
                    for (int i = 0; i < c.sv.dim(); ++i) {
                        if (((i >> o[0]) & 1) != z) c.sv.amps[i] = 0;
                        nrm += std::norm(c.sv.amps[i]);
                    }
                    if (nrm < 1e-16) continue;
                    c.bits[key] = z;
                    next.push_back(std::move(c));
                }
            brs = std::move(next);
        } else if (sw(body, "measure q_stab[")) {
            measured.push_back(o[0]);
        } else if (sw(body, "h ") || sw(body, "s ") || sw(body, "cx ")) {
            for (auto& b : brs) {
                bool on = true;
                for (const auto& k : keys) on = on && b.bits.count(k) && b.bits.at(k) == 1;
                if (on) apply(b);
            }
        }
    }
    Law L;
    for (const auto& b : brs)
        for (const auto& [k, v] : law_of(b.sv, measured)) L[k] += v;
    return L;
}

static std::vector<std::string> random_body_blocks(std::mt19937& rng, int n, int ng, int nb) {
    std::vector<std::string> g;
    const char* nc[] = {"t", "tdg", "cs", "csdg", "ccz", "ccx", "ccz", "cs"};
    for (int i = 0; i < nb; ++i) g.push_back(nc[rng() % (n >= 3 ? 8 : 4)]);
    const char* cl[] = {"h", "s", "cx", "cx", "h"};
    while (static_cast<int>(g.size()) < ng) g.push_back(cl[rng() % 5]);
    std::shuffle(g.begin(), g.end(), rng);
    std::vector<std::string> body;
    for (const auto& x : g) {
        std::vector<int> qs(n);
        for (int i = 0; i < n; ++i) qs[i] = i;
        std::shuffle(qs.begin(), qs.end(), rng);
        auto Q = [&](int i) { return "q[" + std::to_string(qs[i]) + "]"; };
        if (x == "cx" || x == "cs" || x == "csdg") body.push_back(x + " " + Q(0) + "," + Q(1));
        else if (x == "ccz" || x == "ccx") body.push_back(x + " " + Q(0) + "," + Q(1) + "," + Q(2));
        else body.push_back(x + " " + Q(0));
    }
    return body;
}

static void group7() {
    printf("Group 7: [S3] CS/CCZ blocks with free qubits -> Clifford + Z measurement\n");
    std::mt19937 rng(20261204);
    int circuits = 0, with_red = 0, blocks = 0, qubits_removed = 0, aux = 0, law_ok = 0,
        law_bad = 0, sim_ok = 0, ctrl = 0, ctrl_changed = 0, nf_refused = 0, kinds_cs = 0,
        kinds_ccz = 0, two_free = 0;
    std::vector<std::pair<std::string, int>> pipe;          // circuits for the pipeline part
    for (int c = 0; c < 400; ++c) {
        const int n = 2 + rng() % 4;               // 2..5 qubits
        const int nb = 1 + rng() % 5;              // 1..5 non-Clifford gates
        const int ng = nb + 4 + rng() % 30;
        std::vector<int> meas;
        for (int i = 0; i < n; ++i) if (c % 2 == 0 || rng() % 2 || i == n - 1) meas.push_back(i);
        const std::string name = "blk" + std::to_string(c);
        write_qasm(name, n, random_body_blocks(rng, n, ng, nb), meas);
        MsiResult m0;
        try { m0 = msi_of(name); } catch (const StabilizerInputError&) { continue; }
        ++circuits;
        const Law exact = input_law_blocks(name, n);
        if (tvd(exact, msi_law_blocks(m0)) < 1e-9) ++sim_ok;
        const MsiResult m1 = remove_free_gadgets(m0);
        if (m1.free_blocks > 0) {
            ++with_red;
            blocks += m1.free_blocks;
            qubits_removed += m1.free_block_qubits;
            aux += m1.n_aux;
            for (const auto& l : m1.circuit_list)
                if (sw(l, "if(c_aux[") && l.find("&&") != std::string::npos) { ++two_free; break; }
            if (m0.n_cs > m1.n_cs) ++kinds_cs;
            if (m0.n_ccz > m1.n_ccz) ++kinds_ccz;
            try { build_nf_tree(m1); } catch (const std::runtime_error&) { ++nf_refused; }
            if (static_cast<int>(pipe.size()) < 50) pipe.push_back({name, n});
        }
        (tvd(exact, msi_law_blocks(m1)) < 1e-9 ? law_ok : law_bad)++;
        // control: reduce ONE non-free qubit of a CS/CCZ block (no T deleted)
        const auto fr = free_gadgets(m0);
        const std::set<int> frs(fr.begin(), fr.end());
        for (const auto& B : m0.magic_blocks) {
            if (is_t_like(B.kind)) continue;
            int k = -1;
            for (int j = 0; j < B.size; ++j) if (!frs.count(B.first + j)) { k = B.first + j; break; }
            if (k < 0) continue;
            ++ctrl;
            if (tvd(exact, msi_law_blocks(reduce_blocks(m0, {k}))) > 1e-9) ++ctrl_changed;
            break;
        }
    }
    char b[200];
    std::snprintf(b, sizeof b, "%d circuits; branch-sum simulator = exact on the plain MSI %d/%d",
                  circuits, sim_ok, circuits);
    TEST(b);
    if (circuits < 300 || sim_ok != circuits) FAIL("simulator"); else PASS();
    std::snprintf(b, sizeof b, "%d with reduced blocks (%d blocks: CS in %d, CCZ in %d circuits; "
                  "%d magic qubits -> %d aux)", with_red, blocks, kinds_cs, kinds_ccz,
                  qubits_removed, aux);
    TEST(b);
    if (with_red < 80 || kinds_cs < 20 || kinds_ccz < 20 || two_free < 5) FAIL("too few");
    else PASS();
    std::snprintf(b, sizeof b, "law unchanged after the pass: %d/%d", law_ok, law_ok + law_bad);
    TEST(b);
    if (law_bad) FAIL("law changed"); else PASS();
    std::snprintf(b, sizeof b, "control, non-free block qubit reduced: law changed %d/%d",
                  ctrl_changed, ctrl);
    TEST(b);
    if (ctrl < 80 || ctrl_changed < 0.5 * ctrl) FAIL("control"); else PASS();
    std::snprintf(b, sizeof b, "--nf-tree refuses reduced circuits: %d/%d", nf_refused, with_red);
    TEST(b);
    if (nf_refused != with_red) FAIL("nf tree"); else PASS();

    // real pipelines (statevector) with the flag on
    const int SHOTS = 3000;
    int ran = 0, bad = 0, worst_i = -1;
    double worst = 1.0;
    QuCirc::free_gadgets_default() = true;
    for (size_t i = 0; i < pipe.size(); ++i) {
        const auto& [name, n] = pipe[i];
        const Law exact = input_law_blocks(name, n);
        for (int mbqc = 0; mbqc < 2; ++mbqc) {
            PbcResult r = mbqc
                ? run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, 31 + i, 1)
                : run_pbc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, 31 + i, 1);
            ++ran;
            const double p = chi2_p(exact, r.histogram, SHOTS);
            if (p < worst) { worst = p; worst_i = static_cast<int>(i); }
            if (p < 1e-4) ++bad;
        }
    }
    QuCirc::free_gadgets_default() = false;
    std::snprintf(b, sizeof b, "pipelines with reduced blocks: %d runs, chi2 p >= 1e-4 (min %.3g)",
                  ran, worst);
    TEST(b);
    if (ran < 80 || bad) FAIL(worst_i >= 0 ? pipe[worst_i].first.c_str() : "too few"); else PASS();
}

// ───────────────────────── Group 8: free-group pass (P2) ─────────────────────────

static std::vector<std::string> random_body_groups(std::mt19937& rng, int n, int ng, int nb) {
    std::vector<std::string> g;
    const char* nc[] = {"t", "tdg", "t", "tdg", "t", "cs", "csdg", "ccz", "ccx", "tdg"};
    for (int i = 0; i < nb; ++i) g.push_back(nc[rng() % (n >= 3 ? 10 : 7)]);
    const char* cl[] = {"h", "s", "cx", "cx", "h", "x"};
    while (static_cast<int>(g.size()) < ng) g.push_back(cl[rng() % 6]);
    std::shuffle(g.begin(), g.end(), rng);
    std::vector<std::string> body;
    for (const auto& x : g) {
        std::vector<int> qs(n);
        for (int i = 0; i < n; ++i) qs[i] = i;
        std::shuffle(qs.begin(), qs.end(), rng);
        auto Q = [&](int i) { return "q[" + std::to_string(qs[i]) + "]"; };
        if (x == "x") for (const char* y : {"h", "s", "s", "h"}) body.push_back(std::string(y) + " " + Q(0));
        else if (x == "cx" || x == "cs" || x == "csdg") body.push_back(x + " " + Q(0) + "," + Q(1));
        else if (x == "ccz" || x == "ccx") body.push_back(x + " " + Q(0) + "," + Q(1) + "," + Q(2));
        else body.push_back(x + " " + Q(0));
    }
    return body;
}

static MsiResult msi_mode(const std::string& name, int mode, bool free_flag = false) {
    QuCirc qc(DIR, name);
    qc.set_group_mode(mode);
    qc.set_free_gadgets(free_flag);
    return qc.msi_circuit("", "");
}

static void group8() {
    printf("Group 8: [P2] free-group pass (--merge-commuting, --free-groups)\n");
    std::mt19937 rng(20261205);
    int circuits = 0, ran = 0, law2_ok = 0, law2_bad = 0, law1_ok = 0, law1_bad = 0, merge_aux = 0,
        with_aux = 0, with_merge = 0, with_meas_merge = 0, blk_del = 0, blk_red = 0, blk_pauli = 0,
        worse_s3 = 0, worse_merge = 0, worse_off = 0, nondet = 0, nf_refused = 0, m_in = 0, m_s3 = 0,
        m_out = 0;
    std::vector<std::pair<std::string, int>> pipe;
    for (int c = 0; c < 400; ++c) {
        const int n = 2 + rng() % 4;               // 2..5 qubits
        const int nb = 2 + rng() % 9;              // 2..10 non-Clifford gates
        const int ng = nb + 4 + rng() % 30;
        std::vector<int> meas;
        for (int i = 0; i < n; ++i) if (c % 2 == 0 || rng() % 2 || i == n - 1) meas.push_back(i);
        const std::string name = "grp" + std::to_string(c);
        write_qasm(name, n, random_body_groups(rng, n, ng, nb), meas);
        MsiResult m0;
        try { m0 = msi_of(name); } catch (const StabilizerInputError&) { continue; }
        ++circuits;
        const Law exact = input_law_blocks(name, n);
        const MsiResult m2 = msi_mode(name, 2), m1 = msi_mode(name, 1);
        const MsiResult m3 = msi_of(name, true);
        if (m2.group.ran) ++ran;
        (tvd(exact, msi_law_blocks(m2)) < 1e-9 ? law2_ok : law2_bad)++;
        (tvd(exact, msi_law_blocks(m1)) < 1e-9 ? law1_ok : law1_bad)++;
        if (m1.n_aux) ++merge_aux;
        if (m2.n_aux) {
            ++with_aux;
            try { build_nf_tree(m2); } catch (const std::runtime_error&) { ++nf_refused; }
            if (static_cast<int>(pipe.size()) < 40) pipe.push_back({name, n});
        }
        if (m1.group.merged) ++with_merge;
        if (m2.group.merged > m1.group.merged) ++with_meas_merge;
        blk_del += m2.group.blocks_deleted;
        blk_red += m2.group.blocks_reduced;
        blk_pauli += m2.group.blocks_pauli;
        if (m2.t_count > m3.t_count) ++worse_s3;
        if (m2.t_count > m1.t_count) ++worse_merge;
        if (m1.t_count > m0.t_count) ++worse_off;
        m_in += m0.t_count; m_s3 += m3.t_count; m_out += m2.t_count;
        if (msi_mode(name, 2).circuit_list != m2.circuit_list) ++nondet;
    }
    char b[220];
    std::snprintf(b, sizeof b, "%d circuits, pass ran on %d; law unchanged (--free-groups) %d/%d",
                  circuits, ran, law2_ok, law2_ok + law2_bad);
    TEST(b);
    if (circuits < 300 || ran < circuits - 5 || law2_bad) FAIL("law changed"); else PASS();
    std::snprintf(b, sizeof b, "law unchanged (--merge-commuting) %d/%d; no auxiliary qubit there "
                  "(%d with)", law1_ok, law1_ok + law1_bad, merge_aux);
    TEST(b);
    if (law1_bad || merge_aux) FAIL("merge mode"); else PASS();
    std::snprintf(b, sizeof b, "features: aux in %d circuits, merges in %d, measured merges in %d; "
                  "blocks deleted %d, reduced %d (Pauli %d)", with_aux, with_merge, with_meas_merge,
                  blk_del, blk_red, blk_pauli);
    TEST(b);
    if (with_aux < 80 || with_merge < 20 || with_meas_merge < 5 || blk_del < 20 || blk_red < 20 ||
        blk_pauli < 3) FAIL("too few"); else PASS();
    std::snprintf(b, sizeof b, "magic qubits %d (off) -> %d (S3) -> %d; never more than S3, merge "
                  "or off (%d/%d/%d)", m_in, m_s3, m_out, worse_s3, worse_merge, worse_off);
    TEST(b);
    if (worse_s3 || worse_merge || worse_off || m_out >= m_s3) FAIL("more magic"); else PASS();
    std::snprintf(b, sizeof b, "deterministic (%d differ); --nf-tree refuses aux circuits %d/%d",
                  nondet, nf_refused, with_aux);
    TEST(b);
    if (nondet || nf_refused != with_aux) FAIL("determinism / nf tree"); else PASS();

    const int SHOTS = 3000;
    int runs = 0, bad = 0, worst_i = -1;
    double worst = 1.0;
    QuCirc::group_mode_default() = 2;
    for (size_t i = 0; i < pipe.size(); ++i) {
        const auto& [name, n] = pipe[i];
        const Law exact = input_law_blocks(name, n);
        for (int mbqc = 0; mbqc < 2; ++mbqc) {
            const uint64_t seed = 1000003ULL * (i + 1);
            PbcResult r = mbqc
                ? run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, seed, 1)
                : run_pbc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, seed, 1);
            ++runs;
            const double p = chi2_p(exact, r.histogram, SHOTS);
            if (p < worst) { worst = p; worst_i = static_cast<int>(i); }
            if (p < 1e-4) ++bad;
        }
    }
    QuCirc::group_mode_default() = 0;
    std::snprintf(b, sizeof b, "pipelines with --free-groups: %d runs, chi2 p >= 1e-4 (min %.3g)",
                  runs, worst);
    TEST(b);
    if (runs < 60 || bad) FAIL(worst_i >= 0 ? pipe[worst_i].first.c_str() : "too few"); else PASS();
}

// ───────────────────────── Group 9: grid circuits (B4) ─────────────────────────

// Port of make_rqc (PBC/pacts_review_2026-12-03/rqc_pacts.py): R x C grid, H on all, ncyc
// cycles of the 8 Boixo-2018 CZ layouts (CZ = H CX H), every idle slot gets S, H or T, with
// exactly t T gates (fewer if there are fewer slots); all qubits measured.
static std::vector<std::string> grid_body(std::mt19937& rng, int R, int C, int ncyc, int t) {
    const int n = R * C, map8[8] = {0, 3, 2, 1, 4, 7, 6, 5};
    std::vector<std::vector<std::pair<int, int>>> czs(ncyc);
    std::vector<std::vector<int>> idle(ncyc);
    for (int k = 0; k < ncyc; ++k) {
        const int in = map8[k % 8], dr = in % 2, dc = 1 - dr, shift = (in >> 1) % 4;
        std::vector<int> busy(n, 0);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                const int r2 = r + dr, c2 = c + dc;
                if (r2 >= R || c2 >= C || (r * (2 - dr) + c * (2 - dc)) % 4 != shift) continue;
                czs[k].push_back({r * C + c, r2 * C + c2});
                busy[r * C + c] = busy[r2 * C + c2] = 1;
            }
        for (int i = 0; i < n; ++i) if (!busy[i]) idle[k].push_back(i);
    }
    int slots = 0;
    for (const auto& v : idle) slots += static_cast<int>(v.size());
    std::vector<int> idx(slots), isT(slots, 0);
    for (int i = 0; i < slots; ++i) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), rng);
    for (int i = 0; i < std::min(t, slots); ++i) isT[idx[i]] = 1;
    std::vector<std::string> body;
    auto Q = [](int i) { return "q[" + std::to_string(i) + "]"; };
    for (int i = 0; i < n; ++i) body.push_back("h " + Q(i));
    int sl = 0;
    for (int k = 0; k < ncyc; ++k) {
        for (auto [a, b] : czs[k]) {
            body.push_back("h " + Q(b)); body.push_back("cx " + Q(a) + "," + Q(b)); body.push_back("h " + Q(b));
        }
        for (int i : idle[k]) body.push_back((isT[sl++] ? "t " : (rng() % 2 ? "h " : "s ")) + Q(i));
    }
    return body;
}

static void group9() {
    printf("Group 9: [B4] --free-groups on grid circuits (PG23 / 2610.30315 kind)\n");
    // the circuit that exposed B4 (9 qubits, 13 T gates)
    std::filesystem::create_directories(DIR);
    std::filesystem::copy_file("circuits/magic/grid_b4.qasm", DIR + "grid_b4.qasm",
                               std::filesystem::copy_options::overwrite_existing);
    {
        const Law exact = input_law_blocks("grid_b4", 9);
        const MsiResult m2 = msi_mode("grid_b4", 2), m1 = msi_mode("grid_b4", 1);
        const double d2 = tvd(exact, msi_law_blocks(m2)), d1 = tvd(exact, msi_law_blocks(m1));
        char b[220];
        std::snprintf(b, sizeof b, "grid_b4.qasm: law unchanged (TVD %.2g / %.2g), %d -> %d magic",
                      d2, d1, msi_of("grid_b4").t_count, m2.t_count);
        TEST(b);
        if (d2 > 1e-9 || d1 > 1e-9) FAIL("law changed"); else PASS();
    }
    std::mt19937 rng(20261203);
    const int shapes[3][2] = {{3, 3}, {2, 4}, {3, 4}};
    int circuits = 0, informative = 0, ok2 = 0, bad2 = 0, ok1 = 0, bad1 = 0, worse = 0, m_fg = 0,
        m_grp = 0;
    std::string first_bad;
    for (int c = 0; c < 1200; ++c) {
        const int* sh = shapes[c % 3];
        const int ncyc = 20 + 10 * static_cast<int>(rng() % 2), t = 6 + static_cast<int>(rng() % 9);
        const std::string name = "grid" + std::to_string(c);
        std::vector<int> meas(sh[0] * sh[1]);
        for (int i = 0; i < sh[0] * sh[1]; ++i) meas[i] = i;
        write_qasm(name, sh[0] * sh[1], grid_body(rng, sh[0], sh[1], ncyc, t), meas);
        MsiResult m3;
        try { m3 = msi_of(name, true); } catch (const StabilizerInputError&) { continue; }
        ++circuits;
        const Law exact = input_law_blocks(name, sh[0] * sh[1]);
        const MsiResult m2 = msi_mode(name, 2), m1 = msi_mode(name, 1);
        if (m2.t_count < m3.t_count) ++informative;
        if (m2.t_count > m3.t_count) ++worse;
        m_fg += m3.t_count; m_grp += m2.t_count;
        if (tvd(exact, msi_law_blocks(m2)) < 1e-9) ++ok2;
        else { ++bad2; if (first_bad.empty()) first_bad = name; }
        (tvd(exact, msi_law_blocks(m1)) < 1e-9 ? ok1 : bad1)++;
    }
    char b[220];
    std::snprintf(b, sizeof b, "%d grids (%d where groups beat S3): law unchanged %d/%d, merge %d/%d",
                  circuits, informative, ok2, ok2 + bad2, ok1, ok1 + bad1);
    TEST(b);
    if (circuits < 1000 || informative < 400 || bad2 || bad1) FAIL(first_bad.empty() ? "too few" : first_bad.c_str());
    else PASS();
    std::snprintf(b, sizeof b, "magic qubits %d (--free-gadgets) -> %d; never more (%d)", m_fg, m_grp,
                  worse);
    TEST(b);
    if (worse || m_grp >= m_fg) FAIL("more magic"); else PASS();
}

// ───────────────────────── Group 10: two-sided schedule ─────────────────────────

// Branch-sum simulator on the DATA qubits only: an auxiliary q_stab qubit only ever receives
// CXs and is then measured, so it is kept as the Z-parity mask of its controls and its
// measurement is a projection of the data register onto that parity.  (msi_law_blocks keeps the
// auxiliary qubits in the statevector, which is too large with one more per readout.)
static Law msi_law_data(const MsiResult& msi) {
    const int nd = msi.q_count - msi.n_aux;
    struct Br { Statevector sv; std::map<std::string, int> bits; };
    std::vector<Br> brs{{Statevector(nd), {}}};
    std::vector<int> blk(msi.t_count, -1), wire(msi.t_count, -1);
    for (size_t i = 0; i < msi.magic_blocks.size(); ++i)
        for (int j = 0; j < msi.magic_blocks[i].size; ++j) blk[msi.magic_blocks[i].first + j] = i;
    std::vector<int> seen(msi.magic_blocks.size(), 0);
    std::vector<int> measured;
    std::map<int, int> pending;                    // auxiliary qubit -> parity mask
    for (const auto& line : msi.circuit_list) {
        std::string body = line;
        std::vector<std::string> keys;
        if (sw(line, "if(")) {
            size_t gp = 0;
            keys = parse_if_condition(line, &gp);
            if (sw(keys[0], "c_magic[")) continue;          // gadget correction
            body = line.substr(gp);
        }
        auto o = brackets(body);
        const bool gate = sw(body, "h ") || sw(body, "s ") || sw(body, "cx ");
        if (sw(body, "cx q_stab[") && body.find("q_magic[") != std::string::npos) {
            const int m = o[1], bi = blk[m];
            wire[m] = o[0];
            if (++seen[bi] < msi.magic_blocks[bi].size) continue;
            const MagicBlock& B = msi.magic_blocks[bi];
            std::vector<int> w;
            for (int j = 0; j < B.size; ++j) w.push_back(wire[B.first + j]);
            for (auto& b : brs) {
                switch (B.kind) {
                    case GadgetKind::T: b.sv.t(w[0]); break;
                    case GadgetKind::Tdg: b.sv.tdg(w[0]); break;
                    case GadgetKind::CS: diag_phase(b.sv, w, I1); break;
                    case GadgetKind::CSdg: diag_phase(b.sv, w, -I1); break;
                    case GadgetKind::CCZ: diag_phase(b.sv, w, -1.0); break;
                    default: break;
                }
            }
        } else if (sw(body, "cx ") && o[1] >= nd) {         // parity onto an auxiliary qubit
            if (o[0] >= nd || !keys.empty()) throw std::logic_error("msi_law_data: aux as control");
            pending[o[1]] ^= 1 << o[0];
        } else if (sw(body, "measure q_stab[") && body.find("c_aux[") != std::string::npos) {
            const std::string key = body.substr(body.find("c_aux["), body.find(']', body.find("c_aux[")) -
                                                body.find("c_aux[") + 1);
            const int mask = pending.count(o[0]) ? pending[o[0]] : 0;
            pending.erase(o[0]);
            std::vector<Br> next;
            for (auto& b : brs)
                for (int z = 0; z < 2; ++z) {
                    Br c = b;
                    double nrm = 0;
                    for (int i = 0; i < c.sv.dim(); ++i) {
                        if ((__builtin_popcount(i & mask) & 1) != z) c.sv.amps[i] = 0;
                        nrm += std::norm(c.sv.amps[i]);
                    }
                    if (nrm < 1e-16) continue;
                    c.bits[key] = z;
                    next.push_back(std::move(c));
                }
            brs = std::move(next);
        } else if (sw(body, "measure q_stab[")) {
            measured.push_back(o[0]);
        } else if (gate) {
            // a gate on a data qubit while a parity is pending would change what is measured
            for (int q : o) {
                if (q >= nd) throw std::logic_error("msi_law_data: gate on an auxiliary qubit");
                for (const auto& [a, mk] : pending)
                    if ((mk >> q) & 1) throw std::logic_error("msi_law_data: gate inside a parity measurement");
            }
            for (auto& b : brs) {
                bool on = true;
                for (const auto& k : keys) on = on && b.bits.count(k) && b.bits.at(k) == 1;
                if (!on) continue;
                if (sw(body, "h ")) b.sv.h(o[0]);
                else if (sw(body, "s ")) b.sv.s(o[0]);
                else b.sv.cx(o[0], o[1]);
            }
        }
    }
    Law L;
    for (const auto& b : brs)
        for (const auto& [k, v] : law_of(b.sv, measured)) L[k] += v;
    return L;
}

static int live_of(const std::string& name, int mode, unsigned seed) {
    QuCirc::group_mode_default() = mode;
    const PbcResult r = run_pbc(DIR, name, "MSI_" + name, "", "", 1, 0, true, -1, seed, 1, false, 20,
                                SvMode::Compressed);
    QuCirc::group_mode_default() = 0;
    return r.live_max;
}

static void group10() {
    printf("Group 10: [two-sided] --two-sided (early readout measurements)\n");
    char b[240];
    // (a) random T/T†/CS/CS†/CCZ/CCX circuits, all or some qubits measured
    {
        std::mt19937 rng(20261207);
        int circuits = 0, sim_ok = 0, law_ok = 0, law_bad = 0, law_old_ok = 0, law_old = 0,
            with_early = 0, early = 0, too_many = 0, magic_diff = 0, nondet = 0, ctrl = 0,
            ctrl_changed = 0, partial = 0, partial_early = 0;
        std::string first_bad;
        std::vector<std::pair<std::string, int>> pipe;
        for (int c = 0; c < 400; ++c) {
            const int n = 2 + rng() % 4, nb = 2 + rng() % 9, ng = nb + 4 + rng() % 30;
            std::vector<int> meas;
            for (int i = 0; i < n; ++i) if (c % 2 == 0 || rng() % 2 || i == n - 1) meas.push_back(i);
            const std::string name = "ts" + std::to_string(c);
            write_qasm(name, n, random_body_groups(rng, n, ng, nb), meas);
            try { msi_of(name); } catch (const StabilizerInputError&) { continue; }
            ++circuits;
            const Law exact = input_law_blocks(name, n);
            const MsiResult m2 = msi_mode(name, 2), m3 = msi_mode(name, 3);
            if (tvd(msi_law_blocks(m2), msi_law_data(m2)) < 1e-9) ++sim_ok;
            if (tvd(exact, msi_law_data(m3)) < 1e-9) ++law_ok;
            else { ++law_bad; if (first_bad.empty()) first_bad = name; }
            if (m3.q_count <= 13) { ++law_old; if (tvd(exact, msi_law_blocks(m3)) < 1e-9) ++law_old_ok; }
            if (m3.group.n_early) {
                ++with_early; early += m3.group.n_early;
                if (static_cast<int>(pipe.size()) < 40) pipe.push_back({name, n});
            }
            if (static_cast<int>(meas.size()) < n) { ++partial; if (m3.group.n_early) ++partial_early; }
            if (m3.group.n_early > static_cast<int>(meas.size())) ++too_many;
            if (m3.t_count != m2.t_count || m3.n_aux != m2.n_aux + m3.group.n_early) ++magic_diff;
            if (msi_mode(name, 3).circuit_list != m3.circuit_list) ++nondet;
            // control: the same measurements one magic gate too early
            two_sided_test_shift() = 1;
            const MsiResult mc = msi_mode(name, 3);
            two_sided_test_shift() = 0;
            if (mc.circuit_list != m3.circuit_list) {
                ++ctrl;
                if (tvd(exact, msi_law_data(mc)) > 1e-9) ++ctrl_changed;
            }
        }
        std::snprintf(b, sizeof b, "%d random circuits: data-only simulator = msi_law_blocks %d/%d",
                      circuits, sim_ok, circuits);
        TEST(b);
        if (circuits < 300 || sim_ok != circuits) FAIL("simulator"); else PASS();
        std::snprintf(b, sizeof b, "law unchanged (--two-sided) %d/%d; old simulator %d/%d",
                      law_ok, law_ok + law_bad, law_old_ok, law_old);
        TEST(b);
        if (law_bad || law_old_ok != law_old || law_old < 100) FAIL(first_bad.empty() ? "old simulator" : first_bad.c_str());
        else PASS();
        std::snprintf(b, sizeof b, "early readouts in %d circuits (%d; partial readout %d/%d); never "
                      "more than the readouts (%d)", with_early, early, partial_early, partial, too_many);
        TEST(b);
        if (with_early < 100 || partial_early < 15 || too_many) FAIL("too few / too many"); else PASS();
        std::snprintf(b, sizeof b, "same magic and other aux as --free-groups (%d differ); "
                      "deterministic (%d differ)", magic_diff, nondet);
        TEST(b);
        if (magic_diff || nondet) FAIL("differs"); else PASS();
        std::snprintf(b, sizeof b, "control, measured one magic gate too early: law changed %d/%d",
                      ctrl_changed, ctrl);
        TEST(b);
        if (ctrl < 100 || ctrl_changed < 0.4 * ctrl) FAIL("control"); else PASS();

        const int SHOTS = 3000;
        int runs = 0, bad = 0, worst_i = -1;
        double worst = 1.0;
        QuCirc::group_mode_default() = 3;
        for (size_t i = 0; i < pipe.size(); ++i) {
            const auto& [name, n] = pipe[i];
            const Law exact = input_law_blocks(name, n);
            for (int mbqc = 0; mbqc < 2; ++mbqc) {
                const uint64_t seed = 1000033ULL * (i + 1);
                PbcResult r = mbqc
                    ? run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, seed, 1)
                    : run_pbc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, seed, 1);
                ++runs;
                const double p = chi2_p(exact, r.histogram, SHOTS);
                if (p < worst) { worst = p; worst_i = static_cast<int>(i); }
                if (p < 1e-4) ++bad;
            }
        }
        QuCirc::group_mode_default() = 0;
        std::snprintf(b, sizeof b, "pipelines with --two-sided: %d runs, chi2 p >= 1e-4 (min %.3g)",
                      runs, worst);
        TEST(b);
        if (runs < 60 || bad) FAIL(worst_i >= 0 ? pipe[worst_i].first.c_str() : "too few"); else PASS();
    }
    // (b) grid circuits (T only, all qubits read): exact law, live register
    {
        std::mt19937 rng(20261208);
        const int shapes[3][2] = {{2, 3}, {2, 4}, {3, 3}};
        int circuits = 0, ok = 0, bad = 0, live2 = 0, live3 = 0, larger = 0, smaller = 0,
            over_bound = 0, early = 0;
        std::string first_bad;
        for (int c = 0; c < 300; ++c) {
            const int* sh = shapes[c % 3];
            const int n = sh[0] * sh[1];
            const int ncyc = 20 + 10 * static_cast<int>(rng() % 2), t = 6 + static_cast<int>(rng() % 9);
            const std::string name = "tsg" + std::to_string(c);
            std::vector<int> meas(n);
            for (int i = 0; i < n; ++i) meas[i] = i;
            write_qasm(name, n, grid_body(rng, sh[0], sh[1], ncyc, t), meas);
            MsiResult m0;
            try { m0 = msi_of(name); } catch (const StabilizerInputError&) { continue; }
            ++circuits;
            const Law exact = input_law_blocks(name, n);
            const MsiResult m3 = msi_mode(name, 3);
            early += m3.group.n_early;
            if (tvd(exact, msi_law_data(m3)) < 1e-9) ++ok;
            else { ++bad; if (first_bad.empty()) first_bad = name; }
            const int l2 = live_of(name, 2, 7 + c), l3 = live_of(name, 3, 7 + c);
            live2 += l2; live3 += l3;
            if (l3 > l2) ++larger;
            if (l3 < l2) ++smaller;
            if (l3 > m3.group.magic_in / 2 + 1) ++over_bound;
        }
        std::snprintf(b, sizeof b, "%d grids (2x3, 2x4, 3x3): law unchanged %d/%d (%d early readouts)",
                      circuits, ok, ok + bad, early);
        TEST(b);
        if (circuits < 250 || bad) FAIL(first_bad.empty() ? "too few" : first_bad.c_str()); else PASS();
        std::snprintf(b, sizeof b, "live register %d (--free-groups) -> %d; smaller in %d, larger in %d",
                      live2, live3, smaller, larger);
        TEST(b);
        if (live3 >= 0.9 * live2 || larger > circuits / 20) FAIL("no gain"); else PASS();
        std::snprintf(b, sizeof b, "live register <= floor(T gates / 2) + 1 on every grid (%d over)",
                      over_bound);
        TEST(b);
        if (over_bound) FAIL("bound"); else PASS();
    }
}

// ───────────────────────── Group 11: reordered two-sided schedule ─────────────────────────

// 1D transverse-field Ising Trotter steps (ZZ = CX T CX on even then odd bonds, X = H T H on
// every qubit) and depth-1 QAOA on a ring (|+> start): register n+1 with --two-sided, a few
// qubits after reordering.
static std::vector<std::string> trotter_body(int n, int steps) {
    std::vector<std::string> b;
    auto Q = [](int i) { return "q[" + std::to_string(i) + "]"; };
    for (int s = 0; s < steps; ++s) {
        for (int par = 0; par < 2; ++par)
            for (int a = par; a + 1 < n; a += 2) {
                b.push_back("cx " + Q(a) + "," + Q(a + 1)); b.push_back("t " + Q(a + 1));
                b.push_back("cx " + Q(a) + "," + Q(a + 1));
            }
        for (int q = 0; q < n; ++q) { b.push_back("h " + Q(q)); b.push_back("t " + Q(q)); b.push_back("h " + Q(q)); }
    }
    return b;
}
static std::vector<std::string> qaoa_ring_body(int n) {
    std::vector<std::string> b;
    auto Q = [](int i) { return "q[" + std::to_string(i) + "]"; };
    for (int q = 0; q < n; ++q) b.push_back("h " + Q(q));
    for (int a = 0; a < n; ++a) {
        const int c = (a + 1) % n;
        b.push_back("cx " + Q(a) + "," + Q(c)); b.push_back("t " + Q(c)); b.push_back("cx " + Q(a) + "," + Q(c));
    }
    for (int q = 0; q < n; ++q) { b.push_back("h " + Q(q)); b.push_back("t " + Q(q)); b.push_back("h " + Q(q)); }
    return b;
}

// Layered random circuits (Trotter-like): each layer is diagonal (ZZ rotations CX T CX, single T,
// CS/CS†, CCZ on random qubits), optionally conjugated by H on every qubit; an S now and then.
// Gates commute inside a layer and mostly anticommute across X/Z layers, so reordering applies.
static std::vector<std::string> layered_body(std::mt19937& rng, int n, int layers) {
    std::vector<std::string> b;
    auto Q = [](int i) { return "q[" + std::to_string(i) + "]"; };
    auto pick = [&](int k) {
        std::vector<int> qs(n);
        for (int i = 0; i < n; ++i) qs[i] = i;
        std::shuffle(qs.begin(), qs.end(), rng);
        qs.resize(k);
        return qs;
    };
    for (int l = 0; l < layers; ++l) {
        const bool xl = rng() % 2;
        if (xl) for (int q = 0; q < n; ++q) b.push_back("h " + Q(q));
        const int ng = 1 + static_cast<int>(rng() % n);
        for (int g = 0; g < ng; ++g) {
            const int r = static_cast<int>(rng() % 100);
            const std::string t = rng() % 2 ? "t " : "tdg ";
            if (r < 15 && n >= 3) { auto q = pick(3); b.push_back("ccz " + Q(q[0]) + "," + Q(q[1]) + "," + Q(q[2])); }
            else if (r < 30) { auto q = pick(2); b.push_back(std::string(rng() % 2 ? "cs " : "csdg ") + Q(q[0]) + "," + Q(q[1])); }
            else if (r < 70) {
                auto q = pick(2);
                b.push_back("cx " + Q(q[0]) + "," + Q(q[1])); b.push_back(t + Q(q[1])); b.push_back("cx " + Q(q[0]) + "," + Q(q[1]));
            } else b.push_back(t + Q(pick(1)[0]));
        }
        if (xl) for (int q = 0; q < n; ++q) b.push_back("h " + Q(q));
        if (rng() % 10 < 3) b.push_back("s " + Q(pick(1)[0]));
    }
    return b;
}

static void group11() {
    printf("Group 11: [reorder] --reorder (magic gates reordered, then early readouts)\n");
    char b[260];
    // (a) layered random T/T†/CS/CS†/CCZ circuits (3-7 qubits), all or some qubits measured.
    // (Dense random circuits of Group 10's kind are reordered in under 5% of cases: too small.)
    {
        std::mt19937 rng(20261204);
        int circuits = 0, law_ok = 0, law_bad = 0, moved = 0, magic_diff = 0, nondet = 0,
            worse_cut = 0, ctrl = 0, ctrl_changed = 0, with_blocks = 0, moved_partial = 0;
        std::string first_bad;
        std::vector<std::pair<std::string, int>> pipe;
        for (int c = 0; c < 400; ++c) {
            const int n = 3 + rng() % 5, layers = 3 + rng() % 4;
            std::vector<int> meas;
            for (int i = 0; i < n; ++i) if (c % 2 == 0 || rng() % 2 || i == n - 1) meas.push_back(i);
            const std::string name = "ro" + std::to_string(c);
            write_qasm(name, n, layered_body(rng, n, layers), meas);
            try { msi_of(name); } catch (const StabilizerInputError&) { continue; }
            ++circuits;
            const Law exact = input_law_blocks(name, n);
            const MsiResult m3 = msi_mode(name, 3), m4 = msi_mode(name, 4);
            if (tvd(exact, msi_law_data(m4)) < 1e-9) ++law_ok;
            else { ++law_bad; if (first_bad.empty()) first_bad = name; }
            if (m4.group.moved) {
                ++moved;
                if (m4.n_cs + m4.n_ccz > 0) ++with_blocks;
                if (static_cast<int>(meas.size()) < n) ++moved_partial;
                if (static_cast<int>(pipe.size()) < 40) pipe.push_back({name, n});
            }
            if (m4.t_count != m3.t_count || m4.n_cs != m3.n_cs || m4.n_ccz != m3.n_ccz ||
                m4.n_aux - m4.group.n_early != m3.n_aux - m3.group.n_early) ++magic_diff;
            if (m4.group.cut_after > m4.group.cut_before) ++worse_cut;
            if (msi_mode(name, 4).circuit_list != m4.circuit_list) ++nondet;
            reorder_test_violate() = 1;
            const MsiResult mc = msi_mode(name, 4);
            reorder_test_violate() = 0;
            if (mc.circuit_list != m4.circuit_list) {
                ++ctrl;
                if (tvd(exact, msi_law_data(mc)) > 1e-9) ++ctrl_changed;
            }
        }
        std::snprintf(b, sizeof b, "%d layered circuits: law unchanged (--reorder) %d/%d; reordered %d "
                      "(%d with CS/CCZ left, %d partial readout)", circuits, law_ok, law_ok + law_bad, moved,
                      with_blocks, moved_partial);
        TEST(b);
        if (circuits < 380 || law_bad || moved < 120 || with_blocks < 60 || moved_partial < 30)
            FAIL(first_bad.empty() ? "too few" : first_bad.c_str());
        else PASS();
        std::snprintf(b, sizeof b, "same magic and other aux as --two-sided (%d differ); predicted "
                      "register never larger (%d); deterministic (%d)", magic_diff, worse_cut, nondet);
        TEST(b);
        if (magic_diff || worse_cut || nondet) FAIL("differs"); else PASS();
        std::snprintf(b, sizeof b, "control, one anticommuting pair exchanged: law changed %d/%d",
                      ctrl_changed, ctrl);
        TEST(b);
        if (ctrl < 100 || ctrl_changed < 0.5 * ctrl) FAIL("control"); else PASS();

        const int SHOTS = 3000;
        int runs = 0, bad = 0, worst_i = -1;
        double worst = 1.0;
        QuCirc::group_mode_default() = 4;
        for (size_t i = 0; i < pipe.size(); ++i) {
            const auto& [name, n] = pipe[i];
            const Law exact = input_law_blocks(name, n);
            for (int mbqc = 0; mbqc < 2; ++mbqc) {
                const uint64_t seed = 2000003ULL * (i + 1);
                PbcResult r = mbqc
                    ? run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, seed, 1)
                    : run_pbc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, seed, 1);
                ++runs;
                const double p = chi2_p(exact, r.histogram, SHOTS);
                if (p < worst) { worst = p; worst_i = static_cast<int>(i); }
                if (p < 1e-4) ++bad;
            }
        }
        QuCirc::group_mode_default() = 0;
        std::snprintf(b, sizeof b, "pipelines with --reorder: %d runs, chi2 p >= 1e-4 (min %.3g)",
                      runs, worst);
        TEST(b);
        if (runs < 60 || bad) FAIL(worst_i >= 0 ? pipe[worst_i].first.c_str() : "too few"); else PASS();
    }
    // (b) grid circuits (T only, all qubits read): exact law, live register
    {
        std::mt19937 rng(20261209);
        const int shapes[3][2] = {{2, 3}, {2, 4}, {3, 3}};
        int circuits = 0, ok = 0, bad = 0, live3 = 0, live4 = 0, larger = 0, smaller = 0,
            over_bound = 0, moved = 0;
        std::string first_bad;
        for (int c = 0; c < 300; ++c) {
            const int* sh = shapes[c % 3];
            const int n = sh[0] * sh[1];
            const int ncyc = 20 + 10 * static_cast<int>(rng() % 2), t = 6 + static_cast<int>(rng() % 9);
            const std::string name = "rog" + std::to_string(c);
            std::vector<int> meas(n);
            for (int i = 0; i < n; ++i) meas[i] = i;
            write_qasm(name, n, grid_body(rng, sh[0], sh[1], ncyc, t), meas);
            try { msi_of(name); } catch (const StabilizerInputError&) { continue; }
            ++circuits;
            const Law exact = input_law_blocks(name, n);
            const MsiResult m4 = msi_mode(name, 4);
            moved += m4.group.moved > 0;
            if (tvd(exact, msi_law_data(m4)) < 1e-9) ++ok;
            else { ++bad; if (first_bad.empty()) first_bad = name; }
            const int l3 = live_of(name, 3, 7 + c), l4 = live_of(name, 4, 7 + c);
            live3 += l3; live4 += l4;
            if (l4 > l3) ++larger;
            if (l4 < l3) ++smaller;
            if (l4 > m4.group.magic_in / 2 + 1) ++over_bound;
        }
        std::snprintf(b, sizeof b, "%d grids: law unchanged %d/%d (%d reordered)", circuits, ok, ok + bad, moved);
        TEST(b);
        if (circuits < 250 || bad || moved < 50) FAIL(first_bad.empty() ? "too few" : first_bad.c_str()); else PASS();
        std::snprintf(b, sizeof b, "live register %d (--two-sided) -> %d; smaller in %d, larger in %d",
                      live3, live4, smaller, larger);
        TEST(b);
        if (live4 >= live3 || larger > circuits / 20) FAIL("no gain"); else PASS();
        std::snprintf(b, sizeof b, "live register <= floor(T gates / 2) + 1 on every grid (%d over)", over_bound);
        TEST(b);
        if (over_bound) FAIL("bound"); else PASS();
    }
    // (c) structured circuits: register n+1 -> a few qubits, = predicted register + 1, exact law
    {
        struct Case { std::string name; int n; std::vector<std::string> body; int max_live; };
        const std::vector<Case> cases = {{"ro_tfim_10_2", 10, trotter_body(10, 2), 3},
                                         {"ro_tfim_8_3", 8, trotter_body(8, 3), 4},
                                         {"ro_qaoa_10", 10, qaoa_ring_body(10), 4}};
        for (const auto& cs : cases) {
            std::vector<int> meas(cs.n);
            for (int i = 0; i < cs.n; ++i) meas[i] = i;
            write_qasm(cs.name, cs.n, cs.body, meas);
            const Law exact = input_law_blocks(cs.name, cs.n);
            const MsiResult m4 = msi_mode(cs.name, 4);
            const double d = tvd(exact, msi_law_data(m4));
            const int l3 = live_of(cs.name, 3, 11), l4 = live_of(cs.name, 4, 11);
            std::snprintf(b, sizeof b, "%s: live %d -> %d (predicted %d + 1), TVD %.1g", cs.name.c_str(),
                          l3, l4, m4.group.cut_after, d);
            TEST(b);
            if (d > 1e-9 || l4 > cs.max_live || l4 != m4.group.cut_after + 1 || l3 < cs.n) FAIL("structured");
            else PASS();
        }
    }
}

// ───────────────────────── Group 12: rotations in the group pass ─────────────────────────

// [rotations, 2026-12-04] Exact law of gadget-free lines (the group pass's input or output):
// data qubits q_stab[0, nd), gates h s cx t tdg cs csdg ccz rz(theta) (rz = diag(1, e^{i theta})).
// An auxiliary qubit (index >= nd) only receives CXs from data qubits and is then measured into
// c_aux: it is kept as a parity mask and its measurement branches the state; an
// if(c_aux[..]==1&&..) line acts in the branches where every bit is 1.  Readouts = "measure ..
// -> c_stab[..]" (law over the measured qubits in line order, as law_of).  The rotations are
// simulated as written (no ladders): this tests the pass itself; the pipelines are tested below.
static Law lines_law(const std::vector<std::string>& lines, int nd, int* max_branches = nullptr) {
    struct Br { Statevector sv; std::map<std::string, int> bits; };
    std::vector<Br> brs{{Statevector(nd), {}}};
    std::map<int, int> pending;                    // auxiliary qubit -> parity mask
    std::vector<int> measured;
    int maxbr = 1;
    for (const auto& raw : lines) {
        if (sw(raw, "OPENQASM") || sw(raw, "include") || sw(raw, "qreg") || sw(raw, "creg") ||
            sw(raw, "barrier"))
            continue;
        std::string body = raw;
        std::vector<std::string> keys;
        if (sw(raw, "if(")) {
            size_t gp = 0;
            keys = parse_if_condition(raw, &gp);
            for (const auto& k : keys)
                if (!sw(k, "c_aux[")) throw std::logic_error("lines_law: condition on " + k);
            body = raw.substr(gp);
        }
        const auto o = brackets(body);
        if (sw(body, "measure ")) {
            if (!keys.empty()) throw std::logic_error("lines_law: conditioned measurement");
            if (body.find("c_stab[") != std::string::npos) { measured.push_back(o[0]); continue; }
            const std::string key = "c_aux[" + std::to_string(o[1]) + "]";
            const int mask = pending.count(o[0]) ? pending[o[0]] : 0;
            pending.erase(o[0]);
            std::vector<Br> next;
            for (auto& b : brs)
                for (int z = 0; z < 2; ++z) {
                    Br c = b;
                    double nrm = 0;
                    for (int i = 0; i < c.sv.dim(); ++i) {
                        if ((__builtin_popcount(i & mask) & 1) != z) c.sv.amps[i] = 0;
                        nrm += std::norm(c.sv.amps[i]);
                    }
                    if (nrm < 1e-16) continue;
                    c.bits[key] = z;
                    next.push_back(std::move(c));
                }
            brs = std::move(next);
            maxbr = std::max(maxbr, static_cast<int>(brs.size()));
            continue;
        }
        if (sw(body, "cx ") && o[1] >= nd) {
            if (o[0] >= nd || !keys.empty()) throw std::logic_error("lines_law: auxiliary qubit misuse");
            pending[o[1]] ^= 1 << o[0];
            continue;
        }
        for (int q : o) {
            if (q >= nd) throw std::logic_error("lines_law: gate on an auxiliary qubit");
            for (const auto& [a, mk] : pending)
                if ((mk >> q) & 1) throw std::logic_error("lines_law: gate inside a parity measurement");
        }
        for (auto& b : brs) {
            bool on = true;
            for (const auto& k : keys) on = on && b.bits.count(k) && b.bits.at(k) == 1;
            if (!on) continue;
            if (sw(body, "h ")) b.sv.h(o[0]);
            else if (sw(body, "s ")) b.sv.s(o[0]);
            else if (sw(body, "tdg ")) b.sv.tdg(o[0]);
            else if (sw(body, "t ")) b.sv.t(o[0]);
            else if (sw(body, "cx ")) b.sv.cx(o[0], o[1]);
            else if (sw(body, "csdg ")) diag_phase(b.sv, {o[0], o[1]}, -I1);
            else if (sw(body, "cs ")) diag_phase(b.sv, {o[0], o[1]}, I1);
            else if (sw(body, "ccz ")) diag_phase(b.sv, {o[0], o[1], o[2]}, -1.0);
            else if (sw(body, "rz(")) diag_phase(b.sv, {o[0]}, std::polar(1.0, std::stod(body.substr(3))));
            else throw std::logic_error("lines_law: unknown line " + body);
        }
    }
    if (!pending.empty()) throw std::logic_error("lines_law: parity never measured");
    Law L;
    for (const auto& b : brs)
        for (const auto& [k, v] : law_of(b.sv, measured)) L[k] += v;
    if (max_branches) *max_branches = maxbr;
    return L;
}

// The group pass exactly as QuCirc::msi_circuit runs it: parser lines, T-count optimizer, pass.
struct PassOut { std::vector<std::string> lines; GroupPassStats st; };
static PassOut pass_of(const VerifyResult& v, int mode) {
    PassOut p{v.circuit_list, {}};
    int tc = v.t_count;
    optimize_t_count(p.lines, tc);
    p.st = free_group_pass(p.lines, v.q_count, mode);
    return p;
}
static int count_rz(const std::vector<std::string>& lines) {
    int k = 0;
    for (const auto& l : lines) k += sw(l, "rz(");
    return k;
}

// Angles: a quarter dyadic (pi a / 8 or pi a / 16, a odd: short ladders), the rest generic
// (uniform, away from multiples of pi/4, which the parser turns into Clifford+T).
static std::string rot_angle(std::mt19937& rng) {
    const double PI = 3.14159265358979323846;
    double th;
    if (rng() % 4 == 0) {
        const int m = 3 + static_cast<int>(rng() % 2);
        th = PI * (2.0 * (rng() % (1u << m)) + 1.0) / (1 << m);
    } else {
        do th = 0.05 + 6.15 * (rng() / 4294967296.0);
        while (std::fabs(th / (PI / 4) - std::round(th / (PI / 4))) < 1e-3);
    }
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", th);
    return buf;
}
// Layered_body with rotations: ZZ rotations CX p CX and single p(theta) besides T / CS / CCZ.
static std::vector<std::string> layered_rot_body(std::mt19937& rng, int n, int layers) {
    std::vector<std::string> b;
    auto Q = [](int i) { return "q[" + std::to_string(i) + "]"; };
    auto pick = [&](int k) {
        std::vector<int> qs(n);
        for (int i = 0; i < n; ++i) qs[i] = i;
        std::shuffle(qs.begin(), qs.end(), rng);
        qs.resize(k);
        return qs;
    };
    for (int l = 0; l < layers; ++l) {
        const bool xl = rng() % 2;
        if (xl) for (int q = 0; q < n; ++q) b.push_back("h " + Q(q));
        const int ng = 1 + static_cast<int>(rng() % n);
        for (int g = 0; g < ng; ++g) {
            const int r = static_cast<int>(rng() % 100);
            const std::string t = rng() % 2 ? "t " : "tdg ";
            if (r < 10 && n >= 3) { auto q = pick(3); b.push_back("ccz " + Q(q[0]) + "," + Q(q[1]) + "," + Q(q[2])); }
            else if (r < 20) { auto q = pick(2); b.push_back(std::string(rng() % 2 ? "cs " : "csdg ") + Q(q[0]) + "," + Q(q[1])); }
            else if (r < 60) {
                auto q = pick(2);
                const std::string g1 = r < 45 ? "p(" + rot_angle(rng) + ") " : t;
                b.push_back("cx " + Q(q[0]) + "," + Q(q[1])); b.push_back(g1 + Q(q[1])); b.push_back("cx " + Q(q[0]) + "," + Q(q[1]));
            } else if (r < 85) b.push_back("p(" + rot_angle(rng) + ") " + Q(pick(1)[0]));
            else b.push_back(t + Q(pick(1)[0]));
        }
        if (xl) for (int q = 0; q < n; ++q) b.push_back("h " + Q(q));
        if (rng() % 10 < 3) b.push_back("s " + Q(pick(1)[0]));
    }
    return b;
}
// Half of the T / T† lines of a body become rotations p(theta).
static std::vector<std::string> with_rotations(std::mt19937& rng, std::vector<std::string> body) {
    for (auto& l : body)
        if ((sw(l, "t ") || sw(l, "tdg ")) && rng() % 2) l = "p(" + rot_angle(rng) + ") " + l.substr(l.find(' ') + 1);
    return body;
}
static std::vector<std::string> trotter_rot_body(int n, int steps) {       // TFIM, generic angles
    std::vector<std::string> b;
    auto Q = [](int i) { return "q[" + std::to_string(i) + "]"; };
    for (int s = 0; s < steps; ++s) {
        for (int par = 0; par < 2; ++par)
            for (int a = par; a + 1 < n; a += 2) {
                b.push_back("cx " + Q(a) + "," + Q(a + 1)); b.push_back("p(0.3) " + Q(a + 1));
                b.push_back("cx " + Q(a) + "," + Q(a + 1));
            }
        for (int q = 0; q < n; ++q) { b.push_back("h " + Q(q)); b.push_back("p(0.47) " + Q(q)); b.push_back("h " + Q(q)); }
    }
    return b;
}
static std::vector<std::string> qaoa_ring_rot_body(int n) {                 // depth 1, generic angles
    std::vector<std::string> b;
    auto Q = [](int i) { return "q[" + std::to_string(i) + "]"; };
    for (int q = 0; q < n; ++q) b.push_back("h " + Q(q));
    for (int a = 0; a < n; ++a) {
        const int c = (a + 1) % n;
        b.push_back("cx " + Q(a) + "," + Q(c)); b.push_back("p(0.61) " + Q(c)); b.push_back("cx " + Q(a) + "," + Q(c));
    }
    for (int q = 0; q < n; ++q) { b.push_back("h " + Q(q)); b.push_back("p(1.13) " + Q(q)); b.push_back("h " + Q(q)); }
    return b;
}

static void group12() {
    printf("Group 12: [rotations] rz(theta) in --free-groups / --two-sided / --reorder\n");
    char b[300];
    // (a)+(b) random circuits with rotations: layered (Trotter-like; reordering applies) and
    // dense (Group 8's kind); all or some qubits read.  Exact law of the pass output, modes 1-4.
    struct Circ { std::string name; int n; bool layered; };
    std::vector<Circ> cs;
    {
        std::mt19937 rng(20261212);
        for (int c = 0; c < 700; ++c) {
            const bool layered = c < 400;
            const int n = 3 + rng() % 5;
            std::vector<int> meas;
            for (int i = 0; i < n; ++i) if (c % 2 == 0 || rng() % 2 || i == n - 1) meas.push_back(i);
            const std::string name = "rz" + std::to_string(c);
            write_qasm(name, n, layered ? layered_rot_body(rng, n, 3 + rng() % 4)
                                        : with_rotations(rng, random_body_groups(rng, n, 12 + rng() % 14, 3 + rng() % 5)),
                       meas);
            try { msi_of(name); } catch (const StabilizerInputError&) { continue; }
            cs.push_back({name, n, layered});
        }
    }
    int circuits = 0, with_rot = 0, law_bad[5] = {0, 0, 0, 0, 0}, skipped = 0, rot_in = 0, rot_del = 0,
        circ_del = 0, moved_rot = 0, n_early = 0, inconsistent = 0, nondet = 0, msi_bad = 0, maxbr = 0,
        empty = 0;
    std::string first_bad;
    std::vector<std::pair<std::string, int>> pipe;   // for (e): deleted rotations or reordered
    int ctrl[3] = {0, 0, 0}, ctrl_changed[3] = {0, 0, 0};
    for (const auto& c : cs) {
        QuCirc qc(DIR, c.name);
        const VerifyResult v = qc.verify_input_circuit();
        ++circuits;
        int br = 0;
        const Law exact = lines_law(v.circuit_list, c.n, &br);
        const int rz_parsed = count_rz(v.circuit_list);
        if (rz_parsed > 0) ++with_rot;
        PassOut P[5];
        for (int mode = 1; mode <= 4; ++mode) {
            P[mode] = pass_of(v, mode);
            if (!P[mode].st.ran) {          // "no magic gate": the optimizer dropped all (allowed)
                if (P[mode].st.skip == "no magic gate") ++empty; else ++skipped;
                continue;
            }
            int b2 = 0;
            const Law L = lines_law(P[mode].lines, c.n, &b2);
            maxbr = std::max(maxbr, b2);
            if (tvd(exact, L) > 1e-9) { ++law_bad[mode]; if (first_bad.empty()) first_bad = c.name + " mode " + std::to_string(mode); }
            if (P[mode].st.rot_out != count_rz(P[mode].lines)) ++inconsistent;
        }
        // closure and reordering do not depend on the early readouts: same rotations and magic
        // left in modes 2-4; mode 1 deletes nothing
        if (P[1].st.rot_deleted || P[2].st.rot_out != P[3].st.rot_out || P[3].st.rot_out != P[4].st.rot_out ||
            P[2].st.magic_out != P[4].st.magic_out)
            ++inconsistent;
        rot_in += P[2].st.rot_in;
        rot_del += P[2].st.rot_deleted;
        circ_del += P[2].st.rot_deleted > 0;
        n_early += P[3].st.n_early;
        if (P[4].st.moved && P[4].st.rot_out > 0) ++moved_rot;
        if (pass_of(v, 4).lines != P[4].lines) ++nondet;
        {   // the MSI compiles exactly the rotations left by the pass
            const MsiResult m = msi_mode(c.name, 4);
            if (m.n_rot != P[4].st.rot_out) ++msi_bad;
        }
        if ((P[2].st.rot_deleted > 0 || (P[4].st.moved && P[4].st.rot_out > 0)) && pipe.size() < 40)
            pipe.push_back({c.name, c.n});
        // controls: (0) a kept rotation deleted as if free (mode 2); (1) kept rotations no
        // constraint for the other free tests and early readouts (mode 3); (2) one anticommuting
        // pair exchanged (mode 4).  Counted only where the mutant output differs.
        for (int k = 0; k < 3; ++k) {
            const int mode = k == 0 ? 2 : k == 1 ? 3 : 4;
            if (P[mode].st.rot_out == 0) continue;
            if (k < 2) rot_test_mutation() = k + 1; else reorder_test_violate() = 1;
            const PassOut M = pass_of(v, mode);
            rot_test_mutation() = 0; reorder_test_violate() = 0;
            if (M.lines == P[mode].lines) continue;
            ++ctrl[k];
            if (tvd(exact, lines_law(M.lines, c.n)) > 1e-9) ++ctrl_changed[k];
        }
    }
    std::snprintf(b, sizeof b, "%d random circuits (%d with rotations, %d rotations): pass output law = "
                  "input law, modes 1-4: %d/%d/%d/%d bad, %d skipped (+%d runs: no magic gate left)",
                  circuits, with_rot, rot_in, law_bad[1], law_bad[2], law_bad[3], law_bad[4], skipped, empty);
    TEST(b);
    if (circuits < 600 || with_rot < 550 || skipped || law_bad[1] + law_bad[2] + law_bad[3] + law_bad[4])
        FAIL(first_bad.empty() ? "too few / skipped" : first_bad.c_str());
    else PASS();
    std::snprintf(b, sizeof b, "free rotations deleted: %d of %d (in %d circuits); reordered with "
                  "rotations left: %d; early readouts: %d", rot_del, rot_in, circ_del, moved_rot, n_early);
    TEST(b);
    if (rot_del < 50 || circ_del < 30 || moved_rot < 60) FAIL("too few"); else PASS();
    std::snprintf(b, sizeof b, "counts consistent (%d), mode 4 deterministic (%d), MSI ladders = "
                  "rotations left (%d bad)", inconsistent, nondet, msi_bad);
    TEST(b);
    if (inconsistent || nondet || msi_bad) FAIL("differs"); else PASS();
    std::snprintf(b, sizeof b, "controls: kept rotation deleted %d/%d, rotations not constraints "
                  "%d/%d, anticommuting pair exchanged %d/%d (law changed)", ctrl_changed[0], ctrl[0],
                  ctrl_changed[1], ctrl[1], ctrl_changed[2], ctrl[2]);
    TEST(b);
    if (ctrl[0] < 200 || ctrl_changed[0] < 0.8 * ctrl[0] || ctrl[1] < 30 || ctrl_changed[1] < 0.3 * ctrl[1] ||
        ctrl[2] < 60 || ctrl_changed[2] < 0.5 * ctrl[2])
        FAIL("control");
    else PASS();
    printf("    (largest number of branches in the exact simulation: %d)\n", maxbr);

    // (c) grids with rotations (half of the T gates become p(theta)), all qubits read: exact
    // law in modes 3-4, live register (dummy probe shot) mode 3 -> mode 4
    {
        std::mt19937 rng(20261213);
        const int shapes[3][2] = {{2, 3}, {2, 4}, {3, 3}};
        int grids = 0, ok = 0, bad = 0, moved = 0, live3 = 0, live4 = 0, larger = 0, smaller = 0;
        std::string fb;
        for (int c = 0; c < 150; ++c) {
            const int* sh = shapes[c % 3];
            const int n = sh[0] * sh[1];
            const std::string name = "rzg" + std::to_string(c);
            std::vector<int> meas(n);
            for (int i = 0; i < n; ++i) meas[i] = i;
            write_qasm(name, n, with_rotations(rng, grid_body(rng, sh[0], sh[1], 20 + 10 * (rng() % 2), 6 + rng() % 9)), meas);
            try { msi_of(name); } catch (const StabilizerInputError&) { continue; }
            ++grids;
            QuCirc qc(DIR, name);
            const VerifyResult v = qc.verify_input_circuit();
            const Law exact = lines_law(v.circuit_list, n);
            bool good = true;
            for (int mode = 3; mode <= 4; ++mode) {
                const PassOut P = pass_of(v, mode);
                if (mode == 4) moved += P.st.moved > 0;
                good = good && P.st.ran && tvd(exact, lines_law(P.lines, n)) < 1e-9;
            }
            if (good) ++ok; else { ++bad; if (fb.empty()) fb = name; }
            const int l3 = live_of(name, 3, 7 + c), l4 = live_of(name, 4, 7 + c);
            live3 += l3; live4 += l4; larger += l4 > l3; smaller += l4 < l3;
        }
        std::snprintf(b, sizeof b, "%d grids with rotations: law unchanged (modes 3, 4) %d/%d (%d reordered)",
                      grids, ok, ok + bad, moved);
        TEST(b);
        if (grids < 130 || bad || moved < 20) FAIL(fb.empty() ? "too few" : fb.c_str()); else PASS();
        std::snprintf(b, sizeof b, "grids: live register %d (--two-sided) -> %d (--reorder); smaller in %d, larger in %d",
                      live3, live4, smaller, larger);
        TEST(b);
        if (live4 >= live3 || larger > grids / 10) FAIL("no gain"); else PASS();
    }

    // (d) the real pipelines (string and MBQC, statevector, RUS ladders) against the exact law
    // of the input, on circuits where rotations were deleted or reordered; modes 2 and 4.
    {
        const int SHOTS = 3000;
        int runs = 0, bad = 0, worst_i = -1;
        double worst = 1.0;
        for (size_t i = 0; i < pipe.size(); ++i) {
            const auto& [name, n] = pipe[i];
            QuCirc qc(DIR, name);
            const Law exact = lines_law(qc.verify_input_circuit().circuit_list, n);
            QuCirc::group_mode_default() = i % 2 ? 2 : 4;
            for (int mbqc = 0; mbqc < 2; ++mbqc) {
                const uint64_t seed = 3000017ULL * (i + 1);
                PbcResult r = mbqc
                    ? run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, seed, 1)
                    : run_pbc(DIR, name, "MSI_" + name, "", "", SHOTS, 0, false, -1, seed, 1);
                ++runs;
                const double p = chi2_p(exact, r.histogram, SHOTS);
                if (p < worst) { worst = p; worst_i = static_cast<int>(i); }
                if (p < 1e-4) ++bad;
            }
            QuCirc::group_mode_default() = 0;
        }
        std::snprintf(b, sizeof b, "pipelines with rotations (modes 2, 4): %d runs, chi2 p >= 1e-4 (min %.3g)",
                      runs, worst);
        TEST(b);
        if (runs < 60 || bad) FAIL(worst_i >= 0 ? pipe[worst_i].first.c_str() : "too few"); else PASS();
    }

    // (e) structured circuits with generic angles: register n+1 -> a few qubits, exact law
    {
        struct Case { std::string name; int n; std::vector<std::string> body; int max_live; };
        const std::vector<Case> cases = {{"rz_tfim_10_2", 10, trotter_rot_body(10, 2), 3},
                                         {"rz_tfim_8_3", 8, trotter_rot_body(8, 3), 4},
                                         {"rz_qaoa_10", 10, qaoa_ring_rot_body(10), 4}};
        for (const auto& c : cases) {
            std::vector<int> meas(c.n);
            for (int i = 0; i < c.n; ++i) meas[i] = i;
            write_qasm(c.name, c.n, c.body, meas);
            QuCirc qc(DIR, c.name);
            const VerifyResult v = qc.verify_input_circuit();
            const PassOut P = pass_of(v, 4);
            const double d = tvd(lines_law(v.circuit_list, c.n), lines_law(P.lines, c.n));
            const int l3 = live_of(c.name, 3, 11), l4 = live_of(c.name, 4, 11);
            std::snprintf(b, sizeof b, "%s: %d rotations, live %d -> %d (predicted %d + 1), TVD %.1g",
                          c.name.c_str(), P.st.rot_out, l3, l4, P.st.cut_after, d);
            TEST(b);
            if (d > 1e-9 || l4 > c.max_live || l3 < c.n) FAIL("structured"); else PASS();
        }
    }
}

// ───────────────────────── Group 13: cancelled classes record no event ─────────────────────────

// T on X_a, a CNOT that commutes with X_a, T† on X_a: the T-count optimizer does not merge the
// two (H gates in between), the group pass does (one class, C = 1 - 1 = 0, nothing emitted).
static std::vector<std::string> cancelling_pair(int a, int b, bool dagger_second = true) {
    const std::string A = "q[" + std::to_string(a) + "]", B = "q[" + std::to_string(b) + "]";
    return {"h " + A, "t " + A, "h " + A, "cx " + B + "," + A, "h " + A,
            std::string(dagger_second ? "tdg " : "t ") + A, "h " + A};
}

static void group13() {
    printf("Group 13: [review, bug 10] merged classes that cancel exactly record no event\n");
    // Isolate bug 10's event-recording control comparison on the legacy single pass.
    struct IterGuard {
        int saved;
        IterGuard() : saved(iter_free_merge_mode()) { iter_free_merge_mode() = 0; }
        ~IterGuard() { iter_free_merge_mode() = saved; }
    } iter_guard;
    char b[300];
    // the example: T(X0), T(Z0), then the pair on X0.  The pair's axis anticommutes with the
    // readout of q0, so as an event it holds that readout back until the end.
    std::vector<std::string> body{"h q[1]", "h q[0]", "t q[0]", "h q[0]", "t q[0]"};
    for (const auto& l : cancelling_pair(0, 1)) body.push_back(l);
    write_qasm("idc", 2, body, {0, 1});
    const VerifyResult v = QuCirc(DIR, "idc").verify_input_circuit();
    const Law exact = lines_law(v.circuit_list, 2);

    PassOut fix[5], old[5];
    for (int mode = 1; mode <= 4; ++mode) {
        fix[mode] = pass_of(v, mode);
        identity_event_test_keep() = 1;
        old[mode] = pass_of(v, mode);
        identity_event_test_keep() = 0;
    }
    TEST("example: the pair is one class that emits nothing (4 -> 2 magic qubits)");
    {
        bool ok = true;
        for (int mode = 2; mode <= 4; ++mode)
            ok = ok && fix[mode].st.ran && fix[mode].st.identity_classes == 1 && fix[mode].st.merged == 1 &&
                 fix[mode].st.magic_in == 4 && fix[mode].st.magic_out == 2;
        if (ok) PASS(); else FAIL("pass statistics");
    }
    TEST("example: exact law of the pass output = input law, modes 1-4 (fix and control)");
    {
        double worst = 0;
        for (int mode = 1; mode <= 4; ++mode) {
            worst = std::max(worst, tvd(exact, lines_law(fix[mode].lines, 2)));
            worst = std::max(worst, tvd(exact, lines_law(old[mode].lines, 2)));
        }
        if (worst < 1e-9) PASS(); else { snprintf(b, sizeof b, "tvd %.3g", worst); FAIL(b); }
    }
    TEST("example: --free-groups output unchanged by the fix (only the schedule uses events)");
    if (fix[2].lines == old[2].lines && fix[1].lines == old[1].lines) PASS(); else FAIL("mode 1/2 lines differ");

    const int live_fix3 = live_of("idc", 3, 5), live_fix4 = live_of("idc", 4, 5);
    identity_event_test_keep() = 1;
    const int live_old3 = live_of("idc", 3, 5), live_old4 = live_of("idc", 4, 5);
    identity_event_test_keep() = 0;
    snprintf(b, sizeof b, "example --two-sided: early readouts %d (control %d), live register %d (control %d)",
             fix[3].st.n_early, old[3].st.n_early, live_fix3, live_old3);
    TEST(b);
    if (fix[3].st.n_early == 2 && old[3].st.n_early == 1 && live_fix3 == 1 && live_old3 == 2) PASS();
    else FAIL("expected 2 (1) early readouts and register 1 (2)");
    snprintf(b, sizeof b, "example --reorder: predicted register %d (control %d), live %d (control %d)",
             fix[4].st.cut_before, old[4].st.cut_before, live_fix4, live_old4);
    TEST(b);
    if (fix[4].st.cut_before == 0 && old[4].st.cut_before == 1 && live_fix4 == 1 && live_old4 == 2) PASS();
    else FAIL("expected predicted 0 (1) and register 1 (2)");

    TEST("example: the readout of q0 is measured before the last magic gate (control: never early)");
    {
        // early readouts (c_aux measurements) that involve q_stab[0], and whether one of them
        // stands before the last T line: T(X0) anticommutes with it, T(Z0) does not, so it can
        // be measured between the two; the cancelled pair's axis X0 used to forbid that.
        auto q0_early = [](const std::vector<std::string>& lines, bool* before_last_t) {
            int last_t = -1;
            for (size_t i = 0; i < lines.size(); ++i) if (sw(lines[i], "t ") || sw(lines[i], "tdg ")) last_t = static_cast<int>(i);
            int n = 0;
            bool q0 = false;
            *before_last_t = false;
            for (size_t i = 0; i < lines.size(); ++i) {
                const auto& l = lines[i];
                if (sw(l, "cx q_stab[0],q_stab[") && brackets(l).at(1) >= 2) q0 = true;   // onto an auxiliary qubit
                if (sw(l, "measure ") && l.find("c_aux[") != std::string::npos) {
                    if (q0) { ++n; *before_last_t = *before_last_t || static_cast<int>(i) < last_t; }
                    q0 = false;
                }
            }
            return n;
        };
        bool bf = false, bo = false;
        const int nf = q0_early(fix[3].lines, &bf), no = q0_early(old[3].lines, &bo);
        if (nf == 1 && bf && no == 0) PASS();
        else { snprintf(b, sizeof b, "fix %d (before last T %d), control %d", nf, bf, no); FAIL(b); }
    }

    // a class that is left as a Clifford keeps its event: T T on X0 = S on that axis
    {
        std::vector<std::string> body2{"h q[1]", "h q[0]", "t q[0]", "h q[0]", "t q[0]"};
        for (const auto& l : cancelling_pair(0, 1, false)) body2.push_back(l);
        write_qasm("idc_s", 2, body2, {0, 1});
        const VerifyResult v2 = QuCirc(DIR, "idc_s").verify_input_circuit();
        const Law exact2 = lines_law(v2.circuit_list, 2);
        TEST("T T on one axis (class = S, a Clifford): event kept, same output with the control");
        bool ok = true;
        double worst = 0;
        for (int mode = 2; mode <= 4; ++mode) {
            const PassOut p = pass_of(v2, mode);
            identity_event_test_keep() = 1;
            const PassOut q = pass_of(v2, mode);
            identity_event_test_keep() = 0;
            ok = ok && p.st.identity_classes == 0 && p.st.merged == 1 && p.lines == q.lines;
            worst = std::max(worst, tvd(exact2, lines_law(p.lines, 2)));
        }
        if (ok && worst < 1e-9) PASS(); else { snprintf(b, sizeof b, "tvd %.3g", worst); FAIL(b); }
    }

    // random T/T† circuits with a planted pair
    std::mt19937 rng(20261213);
    int circuits = 0, with_id = 0, law_bad = 0, ctl_law_bad = 0, lines_differ = 0, lower = 0, equal = 0,
        higher = 0, more_early = 0, fewer_early = 0, m2_differ = 0, nondet = 0;
    std::vector<std::pair<std::string, int>> pipe;
    for (int c = 0; c < 300; ++c) {
        const int n = 3 + rng() % 3;
        std::vector<std::string> rb = random_body(rng, n, 14 + rng() % 16, 3 + rng() % 4);
        const int a = rng() % n, bq = (a + 1 + rng() % (n - 1)) % n;
        const auto pair = cancelling_pair(a, bq);
        rb.insert(rb.begin() + rng() % (rb.size() + 1), pair.begin(), pair.end());
        std::vector<int> meas;
        for (int i = 0; i < n; ++i) if (c % 2 == 0 || rng() % 2 || i == n - 1) meas.push_back(i);
        const std::string name = "idr" + std::to_string(c);
        write_qasm(name, n, rb, meas);
        VerifyResult vr;
        try { vr = QuCirc(DIR, name).verify_input_circuit(); } catch (const StabilizerInputError&) { continue; }
        ++circuits;
        const Law ex = lines_law(vr.circuit_list, n);
        bool has_id = false;
        for (int mode = 2; mode <= 4; ++mode) {
            const PassOut p = pass_of(vr, mode);
            const PassOut p2 = pass_of(vr, mode);
            nondet += p.lines != p2.lines;
            identity_event_test_keep() = 1;
            const PassOut q = pass_of(vr, mode);
            identity_event_test_keep() = 0;
            law_bad += tvd(ex, lines_law(p.lines, n)) > 1e-9;
            ctl_law_bad += tvd(ex, lines_law(q.lines, n)) > 1e-9;
            has_id = has_id || p.st.identity_classes > 0;
            if (mode == 2) m2_differ += p.lines != q.lines;
            if (mode == 3 && p.st.identity_classes > 0) {
                lines_differ += p.lines != q.lines;
                more_early += p.st.n_early > q.st.n_early;
                fewer_early += p.st.n_early < q.st.n_early;
                const int lf = live_of(name, 3, 7);
                identity_event_test_keep() = 1;
                const int lo = live_of(name, 3, 7);
                identity_event_test_keep() = 0;
                (lf < lo ? lower : lf == lo ? equal : higher)++;
                if (p.lines != q.lines && pipe.size() < 6) pipe.push_back({name, n});
            }
        }
        with_id += has_id;
    }
    snprintf(b, sizeof b, "%d random circuits with a planted pair (%d with a cancelled class): exact laws", circuits, with_id);
    TEST(b);
    if (circuits >= 250 && with_id >= 100 && law_bad == 0 && ctl_law_bad == 0 && nondet == 0) PASS();
    else { snprintf(b, sizeof b, "%d wrong laws (%d with the control), %d non-deterministic", law_bad, ctl_law_bad, nondet); FAIL(b); }
    TEST("  --free-groups output never depends on the event (0 circuits differ)");
    if (m2_differ == 0) PASS(); else { snprintf(b, sizeof b, "%d differ", m2_differ); FAIL(b); }
    snprintf(b, sizeof b, "  --two-sided: schedule changed in %d; register lower %d, equal %d, higher %d", lines_differ, lower, equal, higher);
    TEST(b);
    // Expected never higher: without the event the rows of the gates still to come are a
    // subset, so at every position at least the same readout products can be measured.  (The
    // COUNT of early readouts can go either way: a product that was measured before a late
    // cancelled class is, without it, left to the readouts themselves, which are not counted.)
    if (lines_differ >= 20 && lower >= 1 && higher == 0) PASS();
    else FAIL("register higher without the event, or too few changed schedules");
    printf("    (early-readout count: more in %d, fewer in %d of the changed schedules)\n", more_early, fewer_early);

    // real pipelines (statevector) on the example and on changed random circuits
    pipe.insert(pipe.begin(), {"idc", 2});
    int runs = 0, bad = 0;
    const int shots = 4000;
    for (const auto& [name, n] : pipe) {
        const Law ex = lines_law(QuCirc(DIR, name).verify_input_circuit().circuit_list, n);
        for (int mode = 3; mode <= 4; ++mode) {
            QuCirc::group_mode_default() = mode;
            const PbcResult r1 = run_pbc(DIR, name, "MSI_" + name, "", "", shots, 0, false, -1, 71 + runs, 2, false, 20, SvMode::Auto);
            const PbcResult r2 = run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", shots, 0, false, -1, 72 + runs, 2, false, 20, SvMode::Auto);
            QuCirc::group_mode_default() = 0;
            runs += 2;
            bad += chi2_p(ex, r1.histogram, shots) < 1e-3;
            bad += chi2_p(ex, r2.histogram, shots) < 1e-3;
        }
    }
    snprintf(b, sizeof b, "string and MBQC pipelines, --two-sided / --reorder: %d runs against the exact law", runs);
    TEST(b);
    if (runs >= 8 && bad == 0) PASS(); else { snprintf(b, sizeof b, "%d of %d fail chi-squared", bad, runs); FAIL(b); }
}

// ───────────────────────── Group 14: rank cap above 12 (P1.1) ─────────────────────────

// |+>^n, then ONE layer of commuting Z-type rotations by pi/4: a T or T† on every qubit (so the
// layer has rank n) and n more on random ZZ parities; H on some qubits; a few more gates.
static std::vector<std::string> wide_layer_body(std::mt19937& rng, int n) {
    std::vector<std::string> b;
    auto Q = [](int q) { return "q[" + std::to_string(q) + "]"; };
    for (int q = 0; q < n; ++q) b.push_back("h " + Q(q));
    std::vector<int> ord(n);
    for (int q = 0; q < n; ++q) ord[q] = q;
    std::shuffle(ord.begin(), ord.end(), rng);
    for (int q : ord) b.push_back(std::string(rng() % 4 ? "t " : "tdg ") + Q(q));
    for (int k = 0; k < n; ++k) {
        const int a = rng() % n, c = (a + 1 + rng() % (n - 1)) % n;
        b.push_back("cx " + Q(a) + "," + Q(c));
        b.push_back(std::string(rng() % 4 ? "t " : "tdg ") + Q(c));
        b.push_back("cx " + Q(a) + "," + Q(c));
    }
    for (int q = 0; q < n; ++q) if (rng() % 2) b.push_back("h " + Q(q));
    for (int k = 0; k < 4; ++k) {
        const int a = rng() % n, c = (a + 1 + rng() % (n - 1)) % n;
        if (rng() % 2) b.push_back("cx " + Q(a) + "," + Q(c));
        b.push_back("t " + Q(rng() % n));
    }
    return b;
}

static void group14() {
    printf("Group 14: [review, P1.1] rank cap above 12 (--group-rank-cap)\n");
    char b[300];
    std::mt19937 rng(20261215);
    int circuits = 0, fewer_groups = 0, law_bad12 = 0, law_bad63 = 0, laws = 0, skipped = 0, same_default = 0,
        m12 = 0, m63 = 0, big = 0, changed = 0, same_small = 0;
    bool rank_ok = true;
    std::vector<std::pair<std::string, int>> pipe;
    for (int c = 0; c < 24; ++c) {
        const int n = 13 + c % 2;
        std::vector<int> meas;
        for (int i = 0; i < n; ++i) if (rng() % 4 == 0 || i == n - 1) meas.push_back(i);
        const std::string name = "wide" + std::to_string(c);
        write_qasm(name, n, wide_layer_body(rng, n), meas);
        const VerifyResult v = QuCirc(DIR, name).verify_input_circuit();
        ++circuits;
        const Law exact = lines_law(v.circuit_list, n);
        for (int mode = 2; mode <= 4; ++mode) {
            const PassOut d = pass_of(v, mode);                 // default cap
            group_rank_cap() = 12;
            const PassOut p12 = pass_of(v, mode);
            group_rank_cap() = 63;
            const PassOut p63 = pass_of(v, mode);
            group_rank_cap() = 63;
            same_default += d.lines == p63.lines;
            if (mode == 2) {
                const int saved_iter = iter_free_merge_mode();
                iter_free_merge_mode() = 0;
                group_rank_cap() = 12;
                const PassOut s12 = pass_of(v, mode);
                group_rank_cap() = 63;
                const PassOut s63 = pass_of(v, mode);
                iter_free_merge_mode() = saved_iter;
                // the cap matters exactly when some group reaches a rank above 12 without it
                rank_ok = rank_ok && p12.st.max_rank <= 12 && p63.st.max_rank >= p12.st.max_rank &&
                          s12.st.max_rank <= 12 && s63.st.max_rank >= s12.st.max_rank;
                if (s63.st.max_rank > 12) {
                    ++big;
                    fewer_groups += s63.st.groups < s12.st.groups;
                    changed += s63.lines != s12.lines;
                } else {
                    same_small += s63.lines == s12.lines;
                }
                m12 += p12.st.magic_out;
                m63 += p63.st.magic_out;
                if (p63.st.n_aux <= 6 && pipe.size() < 3) pipe.push_back({name, n});
            }
            for (const PassOut* P : {&p12, &p63}) {
                if (P->st.n_aux > 7) { ++skipped; continue; }    // 2^n_aux branches of 2^n amplitudes
                ++laws;
                (P == &p12 ? law_bad12 : law_bad63) += tvd(exact, lines_law(P->lines, n)) > 1e-9;
            }
        }
    }
    snprintf(b, sizeof b, "%d circuits on 13-14 qubits: a group of rank > 12 at cap 63 in %d (output changed in %d, fewer groups in %d)",
             circuits, big, changed, fewer_groups);
    TEST(b);
    // cap 12 is respected; where no group exceeds rank 12 the two caps give the same lines; where
    // one does, the output need not change (the gates beyond the cap formed a second group that
    // was handled alike), but it does in some
    if (circuits == 24 && rank_ok && big >= 8 && changed >= 1 && same_small == circuits - big) PASS();
    else { snprintf(b, sizeof b, "rank_ok %d, changed %d of %d, same %d of %d", rank_ok, changed, big, same_small, circuits - big); FAIL(b); }
    snprintf(b, sizeof b, "  exact law of the pass output = input law, modes 2-4, both caps (%d laws, %d too large)", laws, skipped);
    TEST(b);
    if (laws >= 60 && law_bad12 == 0 && law_bad63 == 0) PASS();
    else { snprintf(b, sizeof b, "%d wrong with cap 12, %d with cap 63", law_bad12, law_bad63); FAIL(b); }
    TEST("  default cap = explicit 63, line for line");
    if (same_default == 3 * circuits) PASS(); else FAIL("differs");
    printf("    (magic qubits after --free-groups, sum: cap 12 %d, cap 63 %d)\n", m12, m63);

    int runs = 0, bad = 0;
    const int shots = 3000;
    for (const auto& [name, n] : pipe) {
        const Law ex = lines_law(QuCirc(DIR, name).verify_input_circuit().circuit_list, n);
        group_rank_cap() = 63;
        for (int mode = 2; mode <= 3; ++mode) {
            QuCirc::group_mode_default() = mode;
            try {
                const PbcResult r1 = run_pbc(DIR, name, "MSI_" + name, "", "", shots, 0, false, -1, 81 + runs, 2, false, 20, SvMode::Auto);
                const PbcResult r2 = run_pbc_mbqc(DIR, name, "MSI_" + name, "", "", shots, 0, false, -1, 82 + runs, 2, false, 20, SvMode::Auto);
                bad += chi2_p(ex, r1.histogram, shots) < 1e-3;
                bad += chi2_p(ex, r2.histogram, shots) < 1e-3;
            } catch (const std::exception& e) { printf("    %s: %s\n", name.c_str(), e.what()); ++bad; }
            QuCirc::group_mode_default() = 0;
            runs += 2;
        }
        group_rank_cap() = 63;
    }
    snprintf(b, sizeof b, "  string and MBQC pipelines with cap 63, statevector mode: %d runs against the exact law", runs);
    TEST(b);
    if (runs >= 4 && bad == 0) PASS(); else { snprintf(b, sizeof b, "%d of %d fail", bad, runs); FAIL(b); }

    // More than 32 generators (the masks were 32-bit): 40 qubits in 20 pairs (2i, 2i+1), |+> on
    // every qubit, then ONE commuting layer: T on each qubit and T on each pair's ZZ parity (60 T
    // gates, axes X_a, X_b, X_a X_b: rank 40), then H on every qubit.  The pairs are independent,
    // so the law of qubits 38, 39 (last pair) and 35 is a product of two 2-qubit simulations; the
    // generators of these qubits are numbers 35-40 of the group.
    {
        const int n = 40;
        auto Q = [](int q) { return "q[" + std::to_string(q) + "]"; };
        std::vector<std::string> body;
        for (int q = 0; q < n; ++q) body.push_back("h " + Q(q));
        for (int q = 0; q < n; ++q) body.push_back(std::string(q % 3 == 1 ? "tdg " : "t ") + Q(q));
        for (int i = 0; i < n / 2; ++i) {
            body.push_back("cx " + Q(2 * i) + "," + Q(2 * i + 1));
            body.push_back("t " + Q(2 * i + 1));
            body.push_back("cx " + Q(2 * i) + "," + Q(2 * i + 1));
        }
        for (int q = 0; q < n; ++q) body.push_back("h " + Q(q));
        write_qasm("wide40", n, body, {38, 39, 35});
        // exact law: pair (38, 39) jointly, and qubit 35 of pair (34, 35)
        auto pair_law = [&](int a, const std::vector<int>& keep) {
            Statevector sv(2);
            sv.h(0); sv.h(1);
            for (int w = 0; w < 2; ++w) { if ((a + w) % 3 == 1) sv.tdg(w); else sv.t(w); }
            sv.cx(0, 1); sv.t(1); sv.cx(0, 1);
            sv.h(0); sv.h(1);
            return law_of(sv, keep);
        };
        const Law l1 = pair_law(38, {0, 1}), l2 = pair_law(34, {1});
        Law ex;
        for (const auto& [k1, p1] : l1) for (const auto& [k2, p2] : l2) ex[k1 + k2] += p1 * p2;
        const VerifyResult v40 = QuCirc(DIR, "wide40").verify_input_circuit();
        const int saved_iter40 = iter_free_merge_mode();
        iter_free_merge_mode() = 0;
        group_rank_cap() = 63;
        const PassOut p63 = pass_of(v40, 2), p63b = pass_of(v40, 3);
        group_rank_cap() = 12;
        const PassOut p12 = pass_of(v40, 2);
        iter_free_merge_mode() = saved_iter40;
        int runs40 = 0, bad40 = 0;
        const int sh = 4000;
        for (int cap : {12, 63}) {
            group_rank_cap() = cap;
            for (int mode = 2; mode <= 4; ++mode) {
                QuCirc::group_mode_default() = mode;
                try {
                    const PbcResult r = run_pbc_mbqc(DIR, "wide40", "MSI_wide40", "", "", sh, 0, false, -1, 900 + runs40, 2, false, 20, SvMode::Auto);
                    bad40 += chi2_p(ex, r.histogram, sh) < 1e-3;
                } catch (const std::exception& e) { printf("    wide40 cap %d mode %d: %s\n", cap, mode, e.what()); ++bad40; }
                QuCirc::group_mode_default() = 0;
                ++runs40;
            }
        }
        group_rank_cap() = 63;
        snprintf(b, sizeof b, "  40 qubits, one layer of rank %d (cap 63; %d with cap 12): %d runs against the exact product law",
                 p63.st.max_rank, p12.st.max_rank, runs40);
        TEST(b);
        if (p63.st.max_rank == 40 && p12.st.max_rank <= 12 && p63.st.groups == 1 && p12.st.groups > 1 &&
            p63.st.magic_out == p12.st.magic_out && p63b.st.ran && runs40 == 6 && bad40 == 0 && ex.size() >= 4)
            PASS();
        else { snprintf(b, sizeof b, "%d of %d fail; magic %d / %d, groups %d / %d", bad40, runs40, p63.st.magic_out, p12.st.magic_out, p63.st.groups, p12.st.groups); FAIL(b); }
        printf("    (magic qubits after --free-groups: %d of 60 with both caps)\n", p63.st.magic_out);
    }
}

int main(int argc, char** argv) {
    printf("=== test_nf_tree: NF tree and free-gadget removal (2b) ===\n");
    if (argc > 1 && std::string(argv[1]) == "12") {    // [rotations] Group 12 alone (development)
        group12();
        printf("\n%d/%d tests passed\n", tests_passed, tests_run);
        return tests_passed == tests_run ? 0 : 1;
    }
    if (argc > 1 && std::string(argv[1]) == "13") {    // [review, bug 10] Group 13 alone
        group13();
        printf("\n%d/%d tests passed\n", tests_passed, tests_run);
        return tests_passed == tests_run ? 0 : 1;
    }
    if (argc > 1 && std::string(argv[1]) == "14") {    // [review, P1.1] Group 14 alone
        group14();
        printf("\n%d/%d tests passed\n", tests_passed, tests_run);
        return tests_passed == tests_run ? 0 : 1;
    }
    group1();
    group2();
    group3_4();
    group5();
    group6();
    group7();
    group8();
    group9();
    group10();
    group11();
    group12();
    group13();
    group14();
    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
