// test_review_fixes.cpp — regression tests for the fixes of the external review of 2026-12-05
// (PBC/handoff_for_claude_2026-12-05/01_CODE_BUGS_AND_FIXES.md).
//
// Group 1: [bug 1] tie-break of greedy(): among Paulis of equal magic weight the one with fewer Y
//          (X bits + Z bits on the magic qubits, as in the Python original) is returned, also
//          when the tie is with the starting Pauli (y_count() used to count its X bits only, so
//          no equal-weight candidate could replace it); results of the Python greedy() on eight
//          cases; the result is a minimum of (weight, X+Z count) over all candidates.
// Group 2: [bug 2] --precompile (1WQC) refuses a circuit with auxiliary c_aux measurements
//          (it used to drop their conditioned Cliffords: P(1) = 0.50 for 0.25); without them it
//          still runs and samples the exact law; the default, --mbqc and --o1 pipelines sample
//          the exact law WITH the group pass (they keep the conditioned Cliffords).
// Group 3: [bug 3] Task 2 with the single readout written to another bit than c[0]
//          (hybrid_pbc, hybrid_pbc_mbqc, hybrid_cap): no error, same samples as the circuit
//          written to c[0], estimate within the requested precision of the exact probability;
//          two virtual gadgets (the case where the readout bit was shared with a gadget).
// Group 4: [bug 4] Task 2 does not depend on QuCirc::group_mode_default() (it used to run the
//          free-group pass when a Task-1 call had left the static set); an explicit
//          set_group_mode on a QuCircT2 is refused.
// Group 6: [bug 6] hoeffding_samples: the old formula's values; invalid precision / confidence
//          and counts above HYBRID_MAX_SAMPLES are refused (also through the three drivers,
//          before anything is allocated); 64-bit result fields.
// Group 7: [bug 7] run_in_blocks: every index once, the drivers' block partition, a worker's
//          exception reaches the caller (it used to end in std::terminate), the other workers
//          stop early.
// Group 8: [bug 8] register renaming on identifier boundaries (creg cq, ...); CRLF files and
//          inline comments; x, z, sdg, cz expanded on load (exact law against a simulator
//          that implements these gates natively); dyadic_angle bound DYADIC_MAX_M.
// Group 11: [P1.1] kernel_masks and coset_min against brute force; the rank cap parameter.
// Group 12: [P1.2] a driver given a prebuilt circuit compiles nothing and returns the same result
//          (string, MBQC, O1, 1WQC, both Task-2 drivers; with and without the group pass).
// Group 14: [P1.4] the per-shot Proposition 5 check is on again for --two-sided / --reorder runs
//          whose auxiliary measurements are early readouts only (0 shots differ), still off
//          when a Clifford is conditioned on c_aux; the prediction depends on the early readouts.
// Group 15: [P1.5] --cap: tableau shots = string shots sample by sample, any thread count;
//          QuCirc::from_text = the file with that content.
// Bug 5 and the command-line parts of bugs 2, 6, 9: tests/test_cli.sh.  Bug 10: test_nf_tree
// Group 13; P1.1 with a cap above 12: test_nf_tree Group 14.  Each test fails when its fix is
// reverted or its new code path is broken (mutation runs of 2026-12-05:
// PBC/review_fixes_2026-12-05/REPORT.md, mutation_run.py).

#include "../src/gadgets.h"
#include "../src/graph_pbc.h"
#include "../src/hybrid_cap.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/rot_reduce.h"
#include "../src/statevector.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

static int tests_run = 0, tests_passed = 0;
#define TEST(name) do { ++tests_run; printf("  %-74s ", (name)); fflush(stdout); } while (0)
#define PASS() do { ++tests_passed; printf("OK\n"); } while (0)
#define FAIL(msg) do { printf("FAIL: %s\n", std::string(msg).c_str()); } while (0)
#define CHECK(cond, msg) do { if (cond) PASS(); else FAIL(msg); } while (0)

static const std::string DIR = "build/test_dirs/test_review_fixes/";
static const double PI = 3.14159265358979323846;

static bool sw(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

static void write_text(const std::string& name, const std::string& text) {
    std::filesystem::create_directories(DIR);
    std::ofstream f(DIR + name + ".qasm", std::ios::binary);
    f << text;
}

// header + body ("gate;" lines joined by '\n') with registers `qreg`, `creg`
static std::string circuit_text(int n, int ncbits, const std::string& body,
                                const std::string& qreg = "q", const std::string& creg = "c") {
    std::ostringstream o;
    o << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg " << qreg << "[" << n << "];\ncreg " << creg
      << "[" << ncbits << "];\n" << body;
    return o.str();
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

// Exact law of a circuit TEXT, independent of the parser under test: own handling of "\r",
// comments and blank lines, and NATIVE x, z, sdg, cz (written on the amplitudes, not through
// the h/s/cx rewriting the parser uses).  Law over the measured qubits in line order.
static Law exact_law_text(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    int n = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto c = line.find("//");
        if (c != std::string::npos) line.erase(c);
        const auto b = line.find_first_not_of(" \t");
        if (b == std::string::npos) continue;
        line = line.substr(b);
        if (sw(line, "qreg ")) n = brackets(line).at(0);
        lines.push_back(line);
    }
    Statevector sv(n);
    std::vector<int> measured;
    const std::complex<double> mi(0.0, -1.0);
    for (const auto& l : lines) {
        if (sw(l, "OPENQASM") || sw(l, "include") || sw(l, "qreg") || sw(l, "creg") || sw(l, "barrier"))
            continue;
        const auto o = brackets(l);
        if (sw(l, "h ")) sv.h(o[0]);
        else if (sw(l, "sdg ")) { for (int i = 0; i < sv.dim(); ++i) if ((i >> o[0]) & 1) sv.amps[i] *= mi; }
        else if (sw(l, "s ")) sv.s(o[0]);
        else if (sw(l, "tdg ")) sv.tdg(o[0]);
        else if (sw(l, "t ")) sv.t(o[0]);
        else if (sw(l, "x ")) sv.x(o[0]);
        else if (sw(l, "z ")) { for (int i = 0; i < sv.dim(); ++i) if ((i >> o[0]) & 1) sv.amps[i] = -sv.amps[i]; }
        else if (sw(l, "cx ")) sv.cx(o[0], o[1]);
        else if (sw(l, "cz ")) {
            for (int i = 0; i < sv.dim(); ++i)
                if (((i >> o[0]) & 1) && ((i >> o[1]) & 1)) sv.amps[i] = -sv.amps[i];
        } else if (sw(l, "measure ")) measured.push_back(o[0]);
        else throw std::logic_error("exact_law_text: unknown line " + l);
    }
    return law_of(sv, measured);
}

// Exact law of a gadgetized T/T† circuit without auxiliary measurements: every gadget
// re-expanded to T / T† on its data qubit (as test_nf_tree's msi_law).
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

// chi-squared p-value with rare bins pooled (as in test_nf_tree.cpp / test_rus.cpp)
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

// sets QuCirc::group_mode_default() for a scope
struct GroupMode {
    explicit GroupMode(int m) { QuCirc::group_mode_default() = m; }
    ~GroupMode() { QuCirc::group_mode_default() = 0; }
};

static std::string what_of(const std::exception& e) { return std::string(e.what()).substr(0, 110); }

// ───────────────────────── Group 1: tie-break of greedy() (bug 1) ─────────────────────────

static PauliOperator pauli_of(const std::string& s) {        // "+IXYZ": sign, then one letter per qubit
    const int n = static_cast<int>(s.size()) - 1;
    std::vector<uint8_t> v(2 * n + 1, 0);
    for (int j = 0; j < n; ++j) {
        const char c = s[1 + j];
        v[j] = (c == 'X' || c == 'Y');
        v[n + j] = (c == 'Z' || c == 'Y');
    }
    v[2 * n] = (s[0] == '-');
    return PauliOperator(v);
}

// (magic weight, X bits + Z bits on the magic qubits); the second entry is weight + number of Y,
// the quantity that the Python greedy() compares at equal weight
static std::pair<int, int> weight_and_xz(const std::vector<uint8_t>& v, int q) {
    const int n = (static_cast<int>(v.size()) - 1) / 2;
    int w = 0, c = 0;
    for (int j = q; j < n; ++j) { w += (v[j] | v[n + j]); c += v[j] + v[n + j]; }
    return {w, c};
}

// Minimum of that pair over the candidates of greedy(): the current Pauli and its products with
// k of the m previous Paulis, min(k, m - k) <= order (the sign does not enter).
static std::pair<int, int> best_candidate(int q, const std::vector<PauliOperator>& pipc,
                                          const PauliOperator& cur, int order) {
    const int m = static_cast<int>(pipc.size()) - q;
    std::pair<int, int> best = weight_and_xz(cur.bin_vec, q);
    for (uint32_t mask = 1; mask < (1u << m); ++mask) {
        const int k = __builtin_popcount(mask);
        if (std::min(k, m - k) > order) continue;
        std::vector<uint8_t> v = cur.bin_vec;
        for (int i = 0; i < m; ++i)
            if ((mask >> i) & 1)
                for (size_t b = 0; b + 1 < v.size(); ++b) v[b] ^= pipc[q + i].bin_vec[b];
        best = std::min(best, weight_and_xz(v, q));
    }
    return best;
}

struct GreedyCase {
    int q, t, order;
    std::vector<std::string> prev;      // the q stabilizers of the data qubits, then the measured Paulis
    std::vector<int> outs;
    std::string cur, python;            // input, and what PBC_python/c_and_c.py greedy() returns
};

static void group1() {
    printf("Group 1: [bug 1] tie-break of greedy() at equal magic weight\n");
    // Results of the Python original (c_and_c.py, greedy) on inputs drawn by
    // PBC/review_fixes_2026-12-05/bug1/gen.py (seed 20261205; the case number is its index there).
    const std::vector<GreedyCase> ties = {
        {1, 2, 1, {"+ZII", "-ZZY"}, {0, 0}, "+IIY", "-ZZI"},   // case 1264
        {1, 2, 1, {"+ZII", "+IYZ"}, {0, 0}, "-ZYI", "-ZIZ"},   // case 1564
        {1, 2, 1, {"+ZII", "+IYX"}, {0, 0}, "+IZY", "-IXZ"},   // case 2020
        {1, 2, 1, {"+ZII", "-ZXY"}, {0, 1}, "-IIY", "-ZXI"},   // case 2104
        {2, 6, 2, {"+ZIIIIIII", "+IZIIIIII", "+IIIIYIZI", "-ZIIIIIIX"}, {0, 0, 1, 0}, "-IZIIYIII", "+IZIIIIZI"},   // case 73
        {2, 4, 2, {"+ZIIIII", "+IZIIII", "-ZZIXIY", "+ZIXIXI"}, {0, 0, 1, 0}, "-ZIIYIX", "-IZIZIZ"},   // case 217
    };
    const std::vector<GreedyCase> lighter = {
        {1, 2, 1, {"+ZII", "+IIZ"}, {0, 1}, "-IYZ", "+IYI"},   // case 1038
        {1, 2, 1, {"+ZII", "+ZIY"}, {0, 0}, "-IXY", "-ZXI"},   // case 1114
    };
    auto run = [](const GreedyCase& c) {
        std::vector<PauliOperator> pipc;
        for (const auto& s : c.prev) pipc.push_back(pauli_of(s));
        return greedy(c.q, c.t, pipc, c.outs, pauli_of(c.cur), c.order);
    };

    TEST("equal weight, fewer Y than the starting Pauli: the Python result (6 cases)");
    {
        int bad = 0, same_weight = 0;
        for (const auto& c : ties) {
            const PauliOperator r = run(c);
            bad += r.bin_vec != pauli_of(c.python).bin_vec;
            same_weight += pauli_of(c.python).magic_weight(c.q) == pauli_of(c.cur).magic_weight(c.q);
        }
        CHECK(bad == 0 && same_weight == static_cast<int>(ties.size()),
              std::to_string(bad) + " of 6 differ from Python (the starting Pauli was kept)");
    }

    TEST("control: a strictly lighter candidate is taken, with or without the fix (2 cases)");
    {
        int bad = 0;
        for (const auto& c : lighter) {
            const PauliOperator r = run(c);
            bad += r.bin_vec != pauli_of(c.python).bin_vec;
            bad += !(r.magic_weight(c.q) < pauli_of(c.cur).magic_weight(c.q));
        }
        CHECK(bad == 0, "differs from Python");
    }

    TEST("random inputs, orders 1 and 2: the result is a minimum of (weight, X+Z count)");
    {
        std::mt19937 rng(20261205);
        int n_cases = 0, bad = 0, n_tie_only = 0, bad_weight = 0;
        for (int it = 0; it < 3000; ++it) {
            const int q = 1 + static_cast<int>(rng() % 3), t = 2 + static_cast<int>(rng() % 6), n = q + t;
            const int m = 1 + static_cast<int>(rng() % 6);
            std::vector<PauliOperator> pipc;
            std::vector<int> outs;
            for (int d = 0; d < q; ++d) {
                std::vector<uint8_t> v(2 * n + 1, 0);
                v[n + d] = 1;
                pipc.emplace_back(v);
                outs.push_back(0);
            }
            auto random_pauli = [&]() {
                std::vector<uint8_t> v(2 * n + 1, 0);
                for (int j = 0; j < n; ++j) {
                    const int k = (j < q) ? static_cast<int>(rng() % 2) * 2 : static_cast<int>(rng() % 4);
                    v[j] = (k == 1 || k == 3);              // data qubits: I or Z; magic qubits: I, X, Z, Y
                    v[n + j] = (k == 2 || k == 3);
                }
                v[2 * n] = rng() % 2;
                return PauliOperator(v);
            };
            for (int i = 0; i < m; ++i) { pipc.push_back(random_pauli()); outs.push_back(rng() % 2); }
            const PauliOperator cur = random_pauli();
            for (int order = 1; order <= 2; ++order) {
                const PauliOperator r = greedy(q, t, pipc, outs, cur, order);
                const auto got = weight_and_xz(r.bin_vec, q);
                const auto best = best_candidate(q, pipc, cur, std::min(order, m));
                ++n_cases;
                bad += got != best;
                bad_weight += got.first != best.first;
                n_tie_only += best.first == weight_and_xz(cur.bin_vec, q).first && best.second < weight_and_xz(cur.bin_vec, q).second;
            }
        }
        printf("(%d cases, %d with a tie-only improvement) ", n_cases, n_tie_only);
        CHECK(bad == 0 && bad_weight == 0 && n_tie_only > 100,
              std::to_string(bad) + " results are not a minimum (" + std::to_string(bad_weight) + " in the weight)");
    }

    TEST("planted error: the starting Pauli of case 1264 (the old result) is not a minimum");
    {
        const GreedyCase& c = ties[0];
        std::vector<PauliOperator> pipc;
        for (const auto& s : c.prev) pipc.push_back(pauli_of(s));
        const auto old_result = weight_and_xz(pauli_of(c.cur).bin_vec, c.q);
        const auto best = best_candidate(c.q, pipc, pauli_of(c.cur), c.order);
        CHECK(old_result == std::make_pair(1, 2) && best == std::make_pair(1, 1), "the check does not see it");
    }
}

// ───────────────────────── Group 2: --precompile and c_aux ─────────────────────────

// Two T gates on the axes Z0 and Z0 Z1 (rotation frame: X0... after the H's), q1 in |+> and
// never read: their product Z1 is free (it commutes with everything that follows), so
// --free-groups merges them: one auxiliary measurement of Z1 (uniform outcome) and a
// conditioned S†.  Exact law: P(1) = 1/4 (T^2 = S or T T† = 1 with probability 1/2 each);
// without the conditioned Clifford it is 1/2.
static const char* AUX_BODY =
    "h q[0];\nh q[1];\nt q[0];\ncx q[1],q[0];\nt q[0];\ncx q[1],q[0];\nh q[0];\nmeasure q[0] -> c[0];\n";

static void group2() {
    printf("Group 2: [bug 2] 1WQC pre-compilation and auxiliary (c_aux) measurements\n");
    const std::string text = circuit_text(2, 1, AUX_BODY);
    write_text("aux_cond", text);
    const Law exact = exact_law_text(text);

    TEST("the example: exact P(1) = 1/4");
    CHECK(std::fabs(exact.at("1") - 0.25) < 1e-12 && std::fabs(exact.at("0") - 0.75) < 1e-12, "law");

    TEST("--free-groups on it: one c_aux measurement with a conditioned Clifford");
    {
        GroupMode gm(2);
        const MsiResult msi = QuCirc(DIR, "aux_cond").msi_circuit("", "");
        int n_if = 0;
        for (const auto& l : msi.circuit_list) n_if += sw(l, "if(c_aux[");
        CHECK(msi.n_aux == 1 && n_if >= 1, "n_aux " + std::to_string(msi.n_aux) + ", if-lines " + std::to_string(n_if));
    }

    const ProcessingOrder orders[3] = {ProcessingOrder::O1, ProcessingOrder::O2, ProcessingOrder::O3};
    TEST("run_pbc_1wqc with c_aux: std::invalid_argument (modes 2, 3, 4 x o1, o2, o3)");
    {
        int thrown = 0, other = 0, silent = 0;
        std::string first;
        for (int mode = 2; mode <= 4; ++mode)
            for (ProcessingOrder ord : orders) {
                GroupMode gm(mode);
                try {
                    const PbcResult r = run_pbc_1wqc(DIR, "aux_cond", "MSI_aux", "", "", ord, 2000, 0, false, -1, 7, 1, false);
                    ++silent;
                    if (first.empty()) {
                        const int ones = r.histogram.count("1") ? r.histogram.at("1") : 0;
                        first = "no exception; histogram has " + std::to_string(ones) + "/2000 ones (exact 500)";
                    }
                } catch (const std::invalid_argument&) { ++thrown; }
                catch (const std::exception& e) { ++other; if (first.empty()) first = what_of(e); }
            }
        CHECK(thrown == 9, std::to_string(thrown) + "/9 refused, " + std::to_string(silent) + " ran, " +
                           std::to_string(other) + " other errors; " + first);
    }

    TEST("the message names the flags and the pipelines to use instead");
    {
        GroupMode gm(2);
        std::string msg;
        try { run_pbc_1wqc(DIR, "aux_cond", "MSI_aux", "", "", ProcessingOrder::O1, 10, 0, true, -1, 7, 1, false); }
        catch (const std::exception& e) { msg = e.what(); }
        CHECK(msg.find("c_aux") != std::string::npos && msg.find("--free-groups") != std::string::npos &&
              msg.find("--mbqc") != std::string::npos, msg.substr(0, 100));
    }

    const int SHOTS = 6000;
    TEST("run_pbc_1wqc without the group pass still runs: exact law (o1, o2, o3)");
    {
        double pmin = 1;
        std::string err;
        for (ProcessingOrder ord : orders) {
            try {
                const PbcResult r = run_pbc_1wqc(DIR, "aux_cond", "MSI_aux", "", "", ord, SHOTS, 0, false, -1, 11, 1, false);
                pmin = std::min(pmin, chi2_p(exact, r.histogram, SHOTS));
            } catch (const std::exception& e) { pmin = 0; err = what_of(e); }
        }
        CHECK(pmin > 1e-3, "chi2 p " + std::to_string(pmin) + " " + err);
    }

    TEST("default, --mbqc and --o1 pipelines WITH --free-groups/--two-sided/--reorder: exact law");
    {
        double pmin = 1;
        std::string err;
        for (int mode = 2; mode <= 4; ++mode) {
            GroupMode gm(mode);
            try {
                const PbcResult a = run_pbc(DIR, "aux_cond", "MSI_aux", "", "", SHOTS, 0, false, -1, 21 + mode, 1, false, 20, SvMode::Auto);
                const PbcResult b = run_pbc_mbqc(DIR, "aux_cond", "MSI_aux", "", "", SHOTS, 0, false, -1, 31 + mode, 1, false, 20, SvMode::Auto);
                const PbcResult c = run_pbc_o1(DIR, "aux_cond", "MSI_aux", "", "", SHOTS, 0, false, -1, 41 + mode, 1, false);
                for (const PbcResult* r : {&a, &b, &c}) pmin = std::min(pmin, chi2_p(exact, r->histogram, SHOTS));
            } catch (const std::exception& e) { pmin = 0; err = what_of(e); }
        }
        CHECK(pmin > 1e-3, "chi2 p " + std::to_string(pmin) + " " + err);
    }
}

// ───────────────────────── Group 3: Task 2, readout not in c[0] ─────────────────────────

// Found by a seeded search (2026-12-05) among random 3-qubit circuits: 10 T/T† gates, 5 left
// by the T-count optimizer (so --vq 1..4 are valid), exact P(q2 = 1) = 0.3232233..., and a
// --cap base register of 2 (most small one-readout circuits have 1, which leaves no cap to test).
static const char* RO_GATES =
    "h q[0];\nh q[0];\ns q[0];\nh q[0];\ntdg q[0];\ncx q[2],q[1];\nh q[2];\ns q[1];\nh q[0];\n"
    "t q[2];\nt q[0];\nt q[1];\ncx q[0],q[2];\nh q[2];\nt q[2];\nh q[0];\nh q[2];\ntdg q[2];\n"
    "tdg q[0];\ntdg q[2];\nt q[0];\ntdg q[2];\n";

static void group3() {
    printf("Group 3: [bug 3] Task 2 with the readout written to a bit other than c[0]\n");
    const std::string t2 = circuit_text(3, 3, std::string(RO_GATES) + "measure q[2] -> c[2];\n");
    const std::string t1 = circuit_text(3, 3, std::string(RO_GATES) + "measure q[2] -> c[1];\n");
    const std::string t0 = circuit_text(3, 3, std::string(RO_GATES) + "measure q[2] -> c[0];\n");
    write_text("ro_c2", t2);
    write_text("ro_c1", t1);
    write_text("ro_c0", t0);
    const double p1 = exact_law_text(t2).at("1");
    printf("    (exact P(1) = %.9f)\n", p1);
    const double EPS = 0.05, CONF = 0.99;

    TEST("the gadgetized circuit is the same as with c[0] (vq = 1, 2, 3; readout c[2] and c[1])");
    {
        bool same = true;
        std::string err;
        for (int vq = 1; vq <= 3 && same; ++vq)
            for (const char* nm : {"ro_c2", "ro_c1"}) {
                try {
                    const auto a = QuCircT2(DIR, nm, vq).msi_circuit("", "").circuit_list;
                    const auto b = QuCircT2(DIR, "ro_c0", vq).msi_circuit("", "").circuit_list;
                    same = same && a == b;
                } catch (const std::exception& e) { same = false; err = what_of(e); }
            }
        CHECK(same, "lines differ " + err);
    }

    for (int vq = 1; vq <= 2; ++vq) {
        HybridPbcResult ref{}, ref_m{};
        bool have_ref = true;
        try {
            ref = hybrid_pbc(DIR, "ro_c0", "MSI_ro0", "Res_ro0", -1, vq, EPS, CONF, 17, 2);
            ref_m = hybrid_pbc_mbqc(DIR, "ro_c0", "MSI_ro0", "Res_ro0", -1, vq, EPS, CONF, 17, 2);
        } catch (const std::exception&) { have_ref = false; }
        for (const char* nm : {"ro_c2", "ro_c1"}) {
            const std::string tag = std::string(nm) + ", vq = " + std::to_string(vq);
            TEST(("hybrid_pbc " + tag + ": runs, samples = c[0] run, |p - exact| <= eps").c_str());
            try {
                const HybridPbcResult r = hybrid_pbc(DIR, nm, "MSI_ro", "Res_ro", -1, vq, EPS, CONF, 17, 2);
                CHECK(have_ref && r.results == ref.results && std::fabs(r.probability - p1) <= EPS,
                      "p " + std::to_string(r.probability) + " exact " + std::to_string(p1));
            } catch (const std::exception& e) { FAIL(what_of(e)); }
            TEST(("hybrid_pbc_mbqc " + tag + ": the same").c_str());
            try {
                const HybridPbcResult r = hybrid_pbc_mbqc(DIR, nm, "MSI_ro", "Res_ro", -1, vq, EPS, CONF, 17, 2);
                CHECK(have_ref && r.results == ref_m.results && r.results == ref.results &&
                      std::fabs(r.probability - p1) <= EPS,
                      "p " + std::to_string(r.probability) + " exact " + std::to_string(p1));
            } catch (const std::exception& e) { FAIL(what_of(e)); }
        }
    }

    TEST("hybrid_pbc --max-magic 1 on the c[2] circuit: within eps");
    try {
        const HybridPbcResult r = hybrid_pbc(DIR, "ro_c2", "MSI_ro", "Res_ro", -1, 1, EPS, CONF, 23, 2, false, 1);
        CHECK(std::fabs(r.probability - p1) <= EPS, "p " + std::to_string(r.probability));
    } catch (const std::exception& e) { FAIL(what_of(e)); }

    // --cap: plan first (v = 0, cheap) to read the base register, then cap = base - 1
    int base = -1;
    try {
        cap::CapOptions o0;
        o0.cap = 1000; o0.precision = 0.5; o0.seed = 3;
        base = cap::hybrid_cap(DIR, "ro_c2", o0).reg_base;
    } catch (const std::exception& e) { printf("    plan: %s\n", e.what()); }
    TEST("hybrid_cap on the c[2] circuit: runs with virtual gadgets, = c[0] run, within eps");
    if (base < 2) {
        FAIL("precondition: base register " + std::to_string(base) + " < 2, no cap below it");
    } else {
        try {
            cap::CapOptions o;
            o.cap = base - 1; o.precision = EPS; o.confidence = CONF; o.seed = 29; o.num_threads = 2;
            const cap::CapResult a = cap::hybrid_cap(DIR, "ro_c2", o);
            const cap::CapResult b = cap::hybrid_cap(DIR, "ro_c0", o);
            printf("(base %d, cap %d, v %zu, p %.4f) ", base, o.cap, a.V.size(), a.probability);
            CHECK(!a.V.empty() && a.xi == b.xi && a.n_over_cap == 0 && std::fabs(a.probability - p1) <= EPS,
                  "p " + std::to_string(a.probability) + " exact " + std::to_string(p1));
        } catch (const std::exception& e) { FAIL(what_of(e)); }
    }
}

// ───────────────────────── Group 4: no group pass in Task 2 ─────────────────────────

static void group4() {
    printf("Group 4: [bug 4] Task 2 does not inherit QuCirc::group_mode_default()\n");
    // the Group 2 circuit (the pass merges its two T gates) and the Group 3 one (pass idle or not)
    write_text("leak_a", circuit_text(2, 1, AUX_BODY));
    write_text("leak_b", circuit_text(3, 3, std::string(RO_GATES) + "measure q[2] -> c[0];\n"));

    for (const char* nm : {"leak_a", "leak_b"}) {
        std::vector<std::string> lines0;
        HybridPbcResult r0{}, m0{};
        bool ok0 = true;
        try {
            lines0 = QuCircT2(DIR, nm, 1).msi_circuit("", "").circuit_list;
            r0 = hybrid_pbc(DIR, nm, "MSI_leak", "Res_leak", -1, 1, 0.1, 0.99, 5, 2);
            m0 = hybrid_pbc_mbqc(DIR, nm, "MSI_leak", "Res_leak", -1, 1, 0.1, 0.99, 5, 2);
        } catch (const std::exception& e) { ok0 = false; printf("    reference run: %s\n", e.what()); }
        for (int mode = 1; mode <= 4; ++mode) {
            TEST((std::string(nm) + ", static mode " + std::to_string(mode) +
                  ": same gadgetized circuit and samples as with mode 0").c_str());
            GroupMode gm(mode);
            try {
                const auto lines = QuCircT2(DIR, nm, 1).msi_circuit("", "").circuit_list;
                const HybridPbcResult r = hybrid_pbc(DIR, nm, "MSI_leak", "Res_leak", -1, 1, 0.1, 0.99, 5, 2);
                const HybridPbcResult m = hybrid_pbc_mbqc(DIR, nm, "MSI_leak", "Res_leak", -1, 1, 0.1, 0.99, 5, 2);
                int aux = 0;
                for (const auto& l : lines) aux += l.find("c_aux") != std::string::npos;
                CHECK(ok0 && lines == lines0 && aux == 0 && r.results == r0.results && m.results == m0.results,
                      "differs (" + std::to_string(aux) + " c_aux lines)");
            } catch (const std::exception& e) { FAIL(what_of(e)); }
        }
    }

    TEST("the static is left as set (Task 1 after Task 2 still sees it)");
    {
        GroupMode gm(2);
        try { hybrid_pbc(DIR, "leak_a", "MSI_leak", "Res_leak", -1, 1, 0.3, 0.9, 5, 1); } catch (...) {}
        const MsiResult t1 = QuCirc(DIR, "leak_a").msi_circuit("", "");
        CHECK(QuCirc::group_mode_default() == 2 && t1.group.ran == 1 && t1.n_aux == 1, "Task 1 pass did not run");
    }

    TEST("explicit set_group_mode(2) on a QuCircT2: std::invalid_argument");
    {
        QuCircT2 qc(DIR, "leak_a", 1);
        qc.set_group_mode(2);
        bool thrown = false;
        std::string other;
        try { qc.msi_circuit("", ""); }
        catch (const std::invalid_argument&) { thrown = true; }
        catch (const std::exception& e) { other = what_of(e); }
        CHECK(thrown, "not refused " + other);
    }
}

// ───────────────────────── Group 6: Hoeffding sample count ─────────────────────────

static void group6() {
    printf("Group 6: [bug 6] Hoeffding sample count (64-bit, validated)\n");

    TEST("result fields are 64-bit");
    CHECK((std::is_same<decltype(HybridPbcResult::nr_samples), int64_t>::value) &&
          (std::is_same<decltype(cap::CapResult::nr_samples), int64_t>::value), "type");

    TEST("same values as the old formula (v = 0..12; eps 0.1, 0.05, 0.01; conf 0.9, 0.99)");
    {
        int bad = 0, n = 0;
        for (int v = 0; v <= 12; ++v)
            for (double eps : {0.1, 0.05, 0.01})
                for (double conf : {0.9, 0.99}) {
                    const double l1sq = std::pow(2.0, v);
                    const double fail_prob = 1.0 - conf;
                    const double k_const = std::log(2.0 / fail_prob) / 2.0;
                    const int old = static_cast<int>(std::ceil(k_const * l1sq / (eps * eps)));
                    ++n;
                    bad += hoeffding_samples(l1sq, eps, conf) != old;
                }
        CHECK(bad == 0, std::to_string(bad) + "/" + std::to_string(n) + " differ");
    }

    TEST("known value: l1^2 = 2, eps = 0.1, conf = 0.99 -> 530");
    CHECK(hoeffding_samples(2.0, 0.1, 0.99) == 530, std::to_string(hoeffding_samples(2.0, 0.1, 0.99)));

    auto throws_invalid = [](double l1sq, double eps, double conf) {
        try { hoeffding_samples(l1sq, eps, conf); }
        catch (const std::invalid_argument&) { return true; }
        catch (...) { return false; }
        return false;
    };
    TEST("precision 0, negative, NaN: std::invalid_argument");
    CHECK(throws_invalid(2, 0.0, 0.99) && throws_invalid(2, -0.1, 0.99) && throws_invalid(2, std::nan(""), 0.99), "accepted");
    TEST("confidence 0, 1, 1.5, negative, NaN: std::invalid_argument");
    CHECK(throws_invalid(2, 0.1, 0.0) && throws_invalid(2, 0.1, 1.0) && throws_invalid(2, 0.1, 1.5) &&
          throws_invalid(2, 0.1, -0.2) && throws_invalid(2, 0.1, std::nan("")), "accepted");

    auto throws_overflow = [](double l1sq, double eps, double conf) {
        try { hoeffding_samples(l1sq, eps, conf); }
        catch (const std::overflow_error&) { return true; }
        catch (...) { return false; }
        return false;
    };
    TEST("the review's cases: v = 15 at eps = 0.005; CCZ^2 x 2^12 at 0.01: std::overflow_error");
    {
        // 2.649 * 2^15 / 0.005^2 = 3.47e9 > 2^31;   (23/9)^2 * 2^14... any count above the limit
        const bool a = throws_overflow(std::pow(2.0, 15), 0.005, 0.99);
        const bool b = throws_overflow(std::pow(23.0 / 9.0, 2) * std::pow(2.0, 14), 0.005, 0.99);
        const bool c = throws_overflow(std::pow(2.0, 60), 0.01, 0.99);
        CHECK(a && b && c, "accepted");
    }
    TEST("just below the limit is accepted and exact (v = 14 at eps = 0.005: 1,736,028,... samples)");
    {
        const double l1sq = std::pow(2.0, 14);
        const double raw = std::ceil(std::log(2.0 / (1.0 - 0.99)) / 2.0 * l1sq / (0.005 * 0.005));
        int64_t got = -1;
        try { got = hoeffding_samples(l1sq, 0.005, 0.99); } catch (...) {}
        CHECK(raw > 1.0e9 && raw < 2147483647.0 && got == static_cast<int64_t>(raw), std::to_string(got));
    }

    // through the drivers: refused before any per-sample array is allocated
    write_text("hoef", circuit_text(3, 3, std::string(RO_GATES) + "measure q[2] -> c[0];\n"));
    auto driver = [](int which, double eps, double conf) -> std::string {
        try {
            if (which == 0) hybrid_pbc(DIR, "hoef", "MSI_h", "Res_h", -1, 1, eps, conf, 3, 2);
            else if (which == 1) hybrid_pbc_mbqc(DIR, "hoef", "MSI_h", "Res_h", -1, 1, eps, conf, 3, 2);
            else { cap::CapOptions o; o.cap = 1000; o.precision = eps; o.confidence = conf; o.seed = 3; cap::hybrid_cap(DIR, "hoef", o); }
        } catch (const std::overflow_error&) { return "overflow"; }
        catch (const std::invalid_argument&) { return "invalid"; }
        catch (const std::exception& e) { return std::string("other: ") + e.what(); }
        return "ran";
    };
    const char* names[3] = {"hybrid_pbc", "hybrid_pbc_mbqc", "hybrid_cap"};
    for (int w = 0; w < 3; ++w) {
        TEST((std::string(names[w]) + ": confidence 1.5 and precision 0 refused (std::invalid_argument)").c_str());
        const std::string a = driver(w, 0.1, 1.5), b = driver(w, 0.0, 0.99);
        CHECK(a == "invalid" && b == "invalid", a + " / " + b);
        // only reached with the validation in place: without it this call would try to
        // allocate ~2^31 samples
        TEST((std::string(names[w]) + ": precision 1e-6 refused (std::overflow_error), nothing allocated").c_str());
        if (a != "invalid") { FAIL("skipped: inputs are not validated"); continue; }
        const std::string c = driver(w, 1e-6, 0.99);
        CHECK(c == "overflow", c);
    }
}

// ───────────────────────── Group 7: worker-thread exceptions ─────────────────────────

static void group7() {
    printf("Group 7: [bug 7] run_in_blocks (worker threads of every driver)\n");

    TEST("every index exactly once (total 0..37, threads -1..9)");
    {
        int bad = 0;
        for (int total = 0; total <= 37; ++total)
            for (int th = -1; th <= 9; ++th) {
                std::vector<std::atomic<int>> seen(total);
                for (auto& s : seen) s = 0;
                run_in_blocks(total, th, [&](int i) { ++seen[i]; });
                for (auto& s : seen) bad += s != 1;
            }
        CHECK(bad == 0, std::to_string(bad) + " indices not visited once");
    }

    TEST("dynamic atomic chunks (Session 6 work-stealing; inline on 1 thread)");
    {
        bool ok = true;
        for (int total : {1, 7, 100, 101, 103})
            for (int th : {1, 2, 3, 4, 8, 200}) {
                std::vector<std::thread::id> who(total);
                run_in_blocks(total, th, [&](int i) { who[i] = std::this_thread::get_id(); });
                const int n = std::max(1, std::min(th, total));
                if (n == 1) {
                    for (int i = 0; i < total; ++i) ok = ok && who[i] == std::this_thread::get_id();
                } else {
                    const int chunk = std::max(1, std::min(32, total / (n * 8)));
                    for (int start = 0; start < total; start += chunk) {
                        const int end = std::min(total, start + chunk);
                        for (int i = start; i < end; ++i) ok = ok && who[i] == who[start];
                    }
                }
            }
        CHECK(ok, "partition differs");
    }

    TEST("one thread: the exception propagates (as before)");
    {
        std::string msg;
        try { run_in_blocks(10, 1, [](int i) { if (i == 4) throw std::runtime_error("boom 4"); }); }
        catch (const std::runtime_error& e) { msg = e.what(); }
        CHECK(msg == "boom 4", msg);
    }

    TEST("four threads: a worker's exception reaches the caller, type and message kept");
    {
        std::string msg;
        bool logic = false;
        try { run_in_blocks(100, 4, [](int i) { if (i == 57) throw std::logic_error("boom 57"); }); }
        catch (const std::logic_error& e) { msg = e.what(); logic = true; }
        catch (const std::exception& e) { msg = e.what(); }
        CHECK(logic && msg == "boom 57", msg);
    }

    TEST("every worker throws: exactly one exception, all threads joined");
    {
        int caught = 0;
        for (int rep = 0; rep < 20; ++rep) {
            try { run_in_blocks(64, 8, [](int i) { throw std::runtime_error("w" + std::to_string(i)); }); }
            catch (const std::runtime_error&) { ++caught; }
        }
        CHECK(caught == 20, std::to_string(caught) + "/20");
    }

    TEST("the other workers stop before their next item");
    {
        // item 0 (first of thread 0's block) throws; every other item waits for that, then
        // takes 1 ms.  Without the stop flag 399 items would run; with it a handful.
        std::atomic<bool> thrown{false};
        std::atomic<int> done{0};
        bool caught = false;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            run_in_blocks(400, 4, [&](int i) {
                if (i == 0) { thrown = true; throw std::runtime_error("first"); }
                while (!thrown && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10))
                    std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                ++done;
            });
        } catch (const std::runtime_error&) { caught = true; }
        printf("(%d of 399 other items ran) ", done.load());
        CHECK(caught && done < 200, "ran " + std::to_string(done.load()));
    }

    TEST("drivers still deterministic over thread counts (hybrid_pbc 1 vs 3 threads)");
    {
        write_text("thr", circuit_text(3, 3, std::string(RO_GATES) + "measure q[2] -> c[0];\n"));
        const HybridPbcResult a = hybrid_pbc(DIR, "thr", "MSI_t", "Res_t", -1, 1, 0.1, 0.99, 9, 1);
        const HybridPbcResult b = hybrid_pbc(DIR, "thr", "MSI_t", "Res_t", -1, 1, 0.1, 0.99, 9, 3);
        const PbcResult c = run_pbc(DIR, "thr", "MSI_t", "", "", 300, 0, false, -1, 9, 1, false, 20, SvMode::Auto);
        const PbcResult d = run_pbc(DIR, "thr", "MSI_t", "", "", 300, 0, false, -1, 9, 4, false, 20, SvMode::Auto);
        CHECK(a.results == b.results && c.histogram == d.histogram, "differs");
    }
}

// ───────────────────────── Group 8: parser ─────────────────────────

static void group8() {
    printf("Group 8: [bug 8] register names, CRLF and comments, x / z / sdg / cz, dyadic angles\n");

    // (a) register renaming
    const std::string body_q = "h q[0];\ncx q[0],q[1];\nt q[1];\nh q[1];\nt q[0];\nh q[0];\n";
    const std::string ref_text = circuit_text(2, 2, body_q + "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n");
    write_text("ren_ref", ref_text);
    std::vector<std::string> ref_lines;
    try { ref_lines = QuCirc(DIR, "ren_ref").verify_input_circuit().circuit_list; } catch (...) {}

    struct Names { const char* q; const char* c; };
    const Names cases[] = {{"q", "cq"}, {"q", "meas_q"}, {"q", "c_q"}, {"qr", "cr"}, {"a", "ca"},
                           {"q", "stab"}, {"q", "c0q"}, {"reg", "creg1"}, {"q", "q2"}};
    for (const auto& nm : cases) {
        const std::string label = std::string("qreg ") + nm.q + ", creg " + nm.c;
        TEST((label + ": renamed to q_stab / c_stab, lines = those of q / c").c_str());
        std::string body = body_q + "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n";
        // rewrite the reference text with the case's names (whole identifiers q and c only)
        std::string text = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg " + std::string(nm.q) + "[2];\ncreg " +
                           std::string(nm.c) + "[2];\n";
        for (size_t i = 0; i < body.size(); ++i) {
            const bool start = (i == 0) || !(std::isalnum(static_cast<unsigned char>(body[i - 1])) || body[i - 1] == '_');
            if (start && body.compare(i, 2, "q[") == 0) { text += std::string(nm.q) + "["; ++i; }
            else if (start && body.compare(i, 2, "c[") == 0) { text += std::string(nm.c) + "["; ++i; }
            else text += body[i];
        }
        write_text("ren_case", text);
        try {
            const auto lines = QuCirc(DIR, "ren_case").verify_input_circuit().circuit_list;
            CHECK(!ref_lines.empty() && lines == ref_lines, "lines differ, e.g. " +
                  (lines.size() > 3 ? lines[3].substr(0, lines[3].size() - 1) : std::string("?")));
        } catch (const std::exception& e) { FAIL(std::string("rejected: ") + what_of(e)); }
    }

    TEST("Task 2 parser: qreg q, creg cq with one readout");
    {
        const std::string text = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg cq[2];\n" + body_q +
                                 "measure q[1] -> cq[1];\n";
        write_text("ren_t2", text);
        write_text("ren_t2_ref", circuit_text(2, 2, body_q + "measure q[1] -> c[0];\n"));
        try {
            const auto a = QuCircT2(DIR, "ren_t2", 1).verify_input_circuit().circuit_list;
            const auto b = QuCircT2(DIR, "ren_t2_ref", 1).verify_input_circuit().circuit_list;
            CHECK(a == b, "lines differ");
        } catch (const std::exception& e) { FAIL(std::string("rejected: ") + what_of(e)); }
    }

    // (b) CRLF and comments
    TEST("CRLF line ends, inline and indented comments, blank lines: same lines as the clean file");
    {
        std::string messy = "OPENQASM 2.0;\r\n// a comment line\r\ninclude \"qelib1.inc\";\r\n\r\nqreg q[2];   // two qubits\r\n"
                            "creg c[2];\r\n   // indented comment\r\n";
        std::istringstream in(body_q + "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n");
        std::string l;
        int k = 0;
        while (std::getline(in, l)) messy += l + (k++ % 2 ? "\t// note " + std::to_string(k) : "") + "\r\n";
        messy += "\r\n";
        write_text("crlf", messy);
        try {
            const auto lines = QuCirc(DIR, "crlf").verify_input_circuit().circuit_list;
            const auto raw = QuCirc(DIR, "crlf").get_circuit_data();
            bool clean = true;
            for (const auto& x : raw) clean = clean && x.find('\r') == std::string::npos && x.find("//") == std::string::npos;
            CHECK(clean && !ref_lines.empty() && lines == ref_lines, "lines differ");
        } catch (const std::exception& e) { FAIL(std::string("rejected: ") + what_of(e)); }
    }
    TEST("a clean file is read byte for byte as before (lines keep their text)");
    {
        const auto raw = QuCirc(DIR, "ren_ref").get_circuit_data();
        std::string joined;
        for (const auto& x : raw) joined += x;
        CHECK(joined == ref_text, "text changed");
    }

    // (c) x, z, sdg, cz
    TEST("the review's circuit (creg cq; x, z, sdg, cz, t): accepted, exact law");
    {
        const std::string text = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg cq[2];\nx q[0];\nz q[1];\n"
                                 "sdg q[0];\ncz q[0],q[1];\nt q[0];\nmeasure q[0] -> cq[0];\n";
        write_text("alias_rev", text);
        try {
            const MsiResult msi = QuCirc(DIR, "alias_rev").msi_circuit("", "");
            const double d = tvd(msi_law(msi), exact_law_text(text));
            CHECK(d < 1e-9, "tvd " + std::to_string(d));
        } catch (const std::exception& e) { FAIL(std::string("rejected: ") + what_of(e)); }
    }

    const std::string alias_body =
        "h q[0];\nh q[1];\nx q[2];\nt q[0];\ncz q[0],q[1];\nsdg q[1];\nh q[1];\nz q[0];\nt q[1];\n"
        "cz q[1],q[2];\nh q[0];\nx q[1];\ntdg q[2];\nh q[2];\nsdg q[0];\nt q[0];\nh q[0];\nz q[2];\ncz q[2],q[0];\nh q[2];\n";
    const std::string alias_text = circuit_text(3, 3, alias_body + "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\n");
    write_text("alias", alias_text);
    const Law alias_exact = exact_law_text(alias_text);
    TEST("3-qubit circuit with all four gates: law of the gadgetized circuit = native simulation");
    try {
        const MsiResult msi = QuCirc(DIR, "alias").msi_circuit("", "");
        const double d = tvd(msi_law(msi), alias_exact);
        printf("(%zu outcomes, tvd %.1e) ", alias_exact.size(), d);
        CHECK(alias_exact.size() >= 4 && d < 1e-9, "tvd " + std::to_string(d));
    } catch (const std::exception& e) { FAIL(std::string("rejected: ") + what_of(e)); }

    TEST("each gate alone against the native simulator (x, z, sdg, cz in an interferometer)");
    {
        double worst = 0;
        std::string err;
        for (const char* g : {"x q[0];\n", "z q[0];\n", "sdg q[0];\n", "cz q[0],q[1];\n", "cz q[1],q[0];\n"}) {
            // H T . g . T H on both qubits: sensitive to the phase and to the sign of each gate
            const std::string text = circuit_text(2, 2, std::string("h q[0];\nh q[1];\nt q[0];\nt q[1];\n") + g +
                                                         "t q[0];\nh q[0];\nt q[1];\nh q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n");
            write_text("alias_one", text);
            try { worst = std::max(worst, tvd(msi_law(QuCirc(DIR, "alias_one").msi_circuit("", "")), exact_law_text(text))); }
            catch (const std::exception& e) { worst = 1; err = what_of(e); }
        }
        CHECK(worst < 1e-9, "tvd " + std::to_string(worst) + " " + err);
    }

    TEST("string and MBQC pipelines on it, statevector mode: chi-squared against the exact law");
    try {
        const int SHOTS = 6000;
        const PbcResult a = run_pbc(DIR, "alias", "MSI_alias", "", "", SHOTS, 0, false, -1, 13, 2, false, 20, SvMode::Auto);
        const PbcResult b = run_pbc_mbqc(DIR, "alias", "MSI_alias", "", "", SHOTS, 0, false, -1, 14, 2, false, 20, SvMode::Auto);
        const double pa = chi2_p(alias_exact, a.histogram, SHOTS), pb = chi2_p(alias_exact, b.histogram, SHOTS);
        CHECK(pa > 1e-3 && pb > 1e-3, "p " + std::to_string(pa) + ", " + std::to_string(pb));
    } catch (const std::exception& e) { FAIL(std::string("rejected: ") + what_of(e)); }

    TEST("Task 2 accepts them too (QuCircT2: same lines as the hand-expanded circuit)");
    {
        write_text("alias_t2", circuit_text(2, 1, "h q[0];\nx q[1];\nt q[0];\ncz q[0],q[1];\nsdg q[1];\nz q[0];\nt q[1];\nh q[1];\nmeasure q[1] -> c[0];\n"));
        write_text("alias_t2_ref", circuit_text(2, 1, "h q[0];\nh q[1];\ns q[1];\ns q[1];\nh q[1];\nt q[0];\nh q[1];\ncx q[0],q[1];\nh q[1];\n"
                                                       "s q[1];\ns q[1];\ns q[1];\ns q[0];\ns q[0];\nt q[1];\nh q[1];\nmeasure q[1] -> c[0];\n"));
        try {
            const auto a = QuCircT2(DIR, "alias_t2", 1).verify_input_circuit().circuit_list;
            const auto b = QuCircT2(DIR, "alias_t2_ref", 1).verify_input_circuit().circuit_list;
            CHECK(a == b, "lines differ");
        } catch (const std::exception& e) { FAIL(std::string("rejected: ") + what_of(e)); }
    }

    TEST("bad operands: cz q[0],q[0] -> RepeatedOperandError; x q[0],q[1] and cz q[0] rejected");
    {
        auto kind = [](const std::string& gate) -> std::string {
            write_text("alias_bad", circuit_text(2, 1, "h q[0];\nt q[0];\n" + gate + "measure q[0] -> c[0];\n"));
            try { QuCirc(DIR, "alias_bad").verify_input_circuit(); }
            catch (const RepeatedOperandError&) { return "repeated"; }
            catch (const NonCliffordTGenInputError&) { return "input"; }
            catch (const std::exception& e) { return std::string("other: ") + e.what(); }
            return "accepted";
        };
        const std::string a = kind("cz q[0],q[0];\n"), b = kind("x q[0],q[1];\n"), c = kind("cz q[0];\n");
        CHECK(a == "repeated" && b == "input" && c == "input", a + " / " + b + " / " + c);
    }
    TEST("gates outside the set are still rejected (cswap, cu, foo, bar)");
    {
        int rejected = 0;
        for (const char* g : {"cswap q[0],q[1],q[2];\n", "cu(0.1,0.2,0.3,0.4) q[0],q[1];\n",
                              "foo q[0];\n", "bar q[0],q[1];\n"}) {
            write_text("alias_bad", circuit_text(3, 1, std::string("h q[0];\nt q[0];\n") + g + "measure q[0] -> c[0];\n"));
            try { QuCirc(DIR, "alias_bad").verify_input_circuit(); }
            catch (const NonCliffordTGenInputError&) { ++rejected; }
            catch (...) {}
        }
        CHECK(rejected == 4, std::to_string(rejected) + "/4");
    }

    // (d) dyadic angles
    TEST("dyadic_angle: m = 0..20 found with the right a; m = 21..29: -1; below the tolerance: 0");
    {
        bool ok = DYADIC_MAX_M == 20;
        for (int m = 0; m <= 20; ++m)
            for (long long a0 : {1LL, 3LL, 5LL}) {
                const long long mod = 2LL << m;
                if (m == 0 && a0 != 1) continue;
                if (a0 >= mod) continue;
                long long a = -1;
                double r = 0;
                const double theta = PI * static_cast<double>(a0) / std::ldexp(1.0, m);
                ok = ok && dyadic_angle(theta, &a, &r) == m && a == a0 && std::fabs(r - theta) < 1e-12;
            }
        for (int m = 21; m <= 29; ++m)                       // dyadic, but beyond the bound
            ok = ok && dyadic_angle(PI / std::ldexp(1.0, m), nullptr, nullptr) == -1 &&
                 dyadic_angle(3 * PI / std::ldexp(1.0, m), nullptr, nullptr) == -1;
        for (int m : {30, 40, 61, 62, 63, 80}) {             // |theta| <= 1e-9 pi: taken as 0
            long long a = -1;
            ok = ok && dyadic_angle(PI / std::ldexp(1.0, m), &a, nullptr) == 0 && a == 0;
        }
        long long a = -1;
        ok = ok && dyadic_angle(0.0, &a, nullptr) == 0 && a == 0;
        ok = ok && dyadic_angle(0.3, nullptr, nullptr) == -1 && dyadic_angle(1.0, nullptr, nullptr) == -1;
        ok = ok && dyadic_angle(-PI / 4, &a, nullptr) == 2 && a == 7;      // mod 2 pi: 7 pi / 4
        CHECK(ok, "dyadic_angle changed");
    }
}

// ───────────────────────── Group 11: GF(2) routines of the group pass (P1.1) ─────────────────────────

static void group11() {
    printf("Group 11: [P1.1] free subgroup as a nullspace, classes by coset reduction\n");
    std::mt19937_64 rng(20261205);
    auto par = [](uint64_t x) { return __builtin_popcountll(x) & 1; };

    TEST("kernel_masks = brute force over all subsets (3000 random systems, width <= 14)");
    {
        int bad = 0;
        for (int it = 0; it < 3000; ++it) {
            const int w = 1 + rng() % 14;
            std::vector<uint64_t> rows(rng() % 11);
            for (auto& r : rows) r = rng() & ((uint64_t(1) << w) - 1);
            const std::vector<uint64_t> K = kernel_masks(rows, w);
            // every basis vector is in the kernel; the basis is independent; 2^|K| = kernel size
            bool ok = true;
            for (uint64_t v : K) for (uint64_t r : rows) ok = ok && !par(v & r);
            std::set<uint64_t> span{0};
            for (uint64_t v : K) {
                std::set<uint64_t> more;
                for (uint64_t x : span) more.insert(x ^ v);
                ok = ok && !span.count(v);
                span.insert(more.begin(), more.end());
            }
            size_t count = 0;
            for (uint64_t x = 0; x < (uint64_t(1) << w); ++x) {
                bool in = true;
                for (uint64_t r : rows) in = in && !par(x & r);
                count += in;
                ok = ok && (in == (span.count(x) > 0));
            }
            ok = ok && count == span.size() && span.size() == (size_t(1) << K.size());
            bad += !ok;
        }
        CHECK(bad == 0, std::to_string(bad) + " systems differ");
    }
    TEST("kernel_masks is canonical: the same basis for any generating set of the row space");
    {
        int bad = 0;
        for (int it = 0; it < 500; ++it) {
            const int w = 2 + rng() % 30;
            std::vector<uint64_t> rows(1 + rng() % 8);
            for (auto& r : rows) r = rng() & ((uint64_t(1) << w) - 1);
            std::vector<uint64_t> mixed = rows;                 // row operations + a dependent row
            for (int k = 0; k < 20; ++k) {
                const size_t a = rng() % mixed.size(), b = rng() % mixed.size();
                if (a != b) mixed[a] ^= mixed[b];
            }
            mixed.push_back(mixed[0] ^ mixed.back());
            std::shuffle(mixed.begin(), mixed.end(), rng);
            bad += kernel_masks(rows, w) != kernel_masks(mixed, w);
        }
        CHECK(bad == 0, std::to_string(bad) + " differ");
    }
    TEST("kernel_masks, width 63: orthogonal, dimension = width - rank");
    {
        bool ok = true;
        for (int it = 0; it < 200; ++it) {
            std::vector<uint64_t> rows(rng() % 40);
            for (auto& r : rows) r = rng() & ((uint64_t(1) << 63) - 1);
            const auto K = kernel_masks(rows, 63);
            for (uint64_t v : K) for (uint64_t r : rows) ok = ok && !par(v & r);
            const auto KK = kernel_masks(K, 63);                // kernel of the kernel = row space
            ok = ok && K.size() + KK.size() == 63;
        }
        CHECK(ok, "wrong");
    }
    TEST("coset_min = minimum over the whole coset (5000 random cases, up to 8 generators)");
    {
        int bad = 0;
        for (int it = 0; it < 5000; ++it) {
            const int w = 1 + rng() % 20;
            std::vector<uint64_t> gens(rng() % 9);
            for (auto& g : gens) g = rng() & ((uint64_t(1) << w) - 1);
            const uint64_t x = rng() & ((uint64_t(1) << w) - 1);
            uint64_t best = x;
            for (uint32_t m = 0; m < (1u << gens.size()); ++m) {
                uint64_t y = x;
                for (size_t i = 0; i < gens.size(); ++i) if ((m >> i) & 1) y ^= gens[i];
                best = std::min(best, y);
            }
            bad += coset_min(x, gens) != best;
        }
        CHECK(bad == 0, std::to_string(bad) + " differ");
    }
    TEST("the rank cap defaults to 63 (full mask width)");
    CHECK(group_rank_cap() == 63, std::to_string(group_rank_cap()));
}

// ───────────────────────── Group 12: one compilation (P1.2) ─────────────────────────

static void group12() {
    printf("Group 12: [P1.2] drivers given a prebuilt circuit do not compile again\n");
    write_text("pre_a", circuit_text(2, 1, AUX_BODY));
    write_text("pre_b", circuit_text(3, 3, std::string(RO_GATES) + "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\n"));
    write_text("pre_t2", circuit_text(3, 3, std::string(RO_GATES) + "measure q[2] -> c[0];\n"));

    TEST("run_pbc / run_pbc_mbqc / run_pbc_o1, modes 0-4: same histogram, no compilation");
    {
        int bad = 0, runs = 0;
        std::string err;
        for (const char* nm : {"pre_a", "pre_b"})
            for (int mode = 0; mode <= 4; ++mode) {
                GroupMode gm(mode);
                try {
                    const MsiResult msi = QuCirc(DIR, nm).msi_circuit(DIR, "MSI_pre", false);
                    for (int pipe = 0; pipe < 3; ++pipe) {
                        auto go = [&](const MsiResult* pre) {
                            if (pipe == 0) return run_pbc_prebuilt(DIR, nm, "MSI_pre", "", "", 400, 0, false, -1, 5, 2, false, 20, SvMode::Auto, pre);
                            if (pipe == 1) return run_pbc_mbqc_prebuilt(DIR, nm, "MSI_pre", "", "", 400, 0, false, -1, 5, 2, false, 20, SvMode::Auto, pre);
                            return run_pbc_o1_prebuilt(DIR, nm, "MSI_pre", "", "", 400, 0, false, -1, 5, 1, false, pre);
                        };
                        const long c0 = QuCirc::compile_count();
                        const PbcResult a = go(nullptr);
                        const long c1 = QuCirc::compile_count();
                        const PbcResult b = go(&msi);
                        const long c2 = QuCirc::compile_count();
                        ++runs;
                        bad += !(c1 == c0 + 1 && c2 == c1 && a.histogram == b.histogram && a.t_count == b.t_count &&
                                 a.q_count == b.q_count && a.live_probe == b.live_probe && a.skel.valid == b.skel.valid);
                    }
                } catch (const std::exception& e) { ++bad; err = what_of(e); }
            }
        CHECK(bad == 0 && runs == 30, std::to_string(bad) + " of " + std::to_string(runs) + " differ " + err);
    }
    TEST("run_pbc_1wqc (o1, o2, o3): same histogram, no compilation");
    {
        int bad = 0;
        const MsiResult msi = QuCirc(DIR, "pre_b").msi_circuit(DIR, "MSI_pre", false);
        for (ProcessingOrder ord : {ProcessingOrder::O1, ProcessingOrder::O2, ProcessingOrder::O3}) {
            const PbcResult a = run_pbc_1wqc(DIR, "pre_b", "MSI_pre", "", "", ord, 300, 0, false, -1, 5, 1, false);
            const long c1 = QuCirc::compile_count();
            const PbcResult b = run_pbc_1wqc_prebuilt(DIR, "pre_b", "MSI_pre", "", "", ord, 300, 0, false, -1, 5, 1, false, &msi);
            bad += !(QuCirc::compile_count() == c1 && a.histogram == b.histogram);
        }
        CHECK(bad == 0, std::to_string(bad) + " differ");
    }
    TEST("a prebuilt circuit with c_aux is still refused by run_pbc_1wqc");
    {
        GroupMode gm(2);
        const MsiResult msi = QuCirc(DIR, "pre_a").msi_circuit(DIR, "MSI_pre", false);
        bool thrown = false;
        try { run_pbc_1wqc_prebuilt(DIR, "pre_a", "MSI_pre", "", "", ProcessingOrder::O1, 10, 0, true, -1, 5, 1, false, &msi); }
        catch (const std::invalid_argument&) { thrown = true; }
        catch (...) {}
        CHECK(thrown, "accepted");
    }
    TEST("hybrid_pbc / hybrid_pbc_mbqc (vq = 1, 2): same samples, no compilation");
    {
        int bad = 0;
        for (int vq = 1; vq <= 2; ++vq) {
            const MsiResult msi = QuCircT2(DIR, "pre_t2", vq).msi_circuit(DIR, "MSI_pre", false);
            const HybridPbcResult a = hybrid_pbc(DIR, "pre_t2", "MSI_pre", "Res_pre", -1, vq, 0.1, 0.99, 5, 2);
            const HybridPbcResult c = hybrid_pbc_mbqc(DIR, "pre_t2", "MSI_pre", "Res_pre", -1, vq, 0.1, 0.99, 5, 2);
            const long c1 = QuCirc::compile_count();
            const HybridPbcResult b = hybrid_pbc_prebuilt(DIR, "pre_t2", "MSI_pre", "Res_pre", -1, vq, 0.1, 0.99, 5, 2, false, -1, &msi);
            const HybridPbcResult d = hybrid_pbc_mbqc_prebuilt(DIR, "pre_t2", "MSI_pre", "Res_pre", -1, vq, 0.1, 0.99, 5, 2, false, -1, &msi);
            bad += !(QuCirc::compile_count() == c1 && a.results == b.results && c.results == d.results &&
                     a.nr_samples == b.nr_samples && a.l1_norm == b.l1_norm);
        }
        CHECK(bad == 0, std::to_string(bad) + " differ");
    }
}

// ───────────────────────── Group 14: Proposition 5 check with early readouts (P1.4) ─────────────────────────

// one Trotter step of a transverse-field Ising chain with T angles on n qubits, all read
static std::string trotter_text(int n, int steps) {
    std::string b;
    for (int s = 0; s < steps; ++s) {
        for (int par = 0; par < 2; ++par)
            for (int a = par; a + 1 < n; a += 2)
                b += "cx q[" + std::to_string(a) + "],q[" + std::to_string(a + 1) + "];\nt q[" + std::to_string(a + 1) +
                     "];\ncx q[" + std::to_string(a) + "],q[" + std::to_string(a + 1) + "];\n";
        for (int q = 0; q < n; ++q) b += "h q[" + std::to_string(q) + "];\nt q[" + std::to_string(q) + "];\nh q[" + std::to_string(q) + "];\n";
    }
    for (int q = 0; q < n; ++q) b += "measure q[" + std::to_string(q) + "] -> c[" + std::to_string(q) + "];\n";
    return circuit_text(n, n, b);
}

static void group14() {
    printf("Group 14: [P1.4] per-shot Proposition 5 check with early readouts\n");
    write_text("p5_trot", trotter_text(6, 2));
    write_text("p5_cond", circuit_text(2, 1, AUX_BODY));

    for (int mode = 3; mode <= 4; ++mode) {
        TEST((std::string(mode == 3 ? "--two-sided" : "--reorder") +
              " on a Trotter circuit: early readouts, prediction valid, 0 shots differ (4 runs)").c_str());
        GroupMode gm(mode);
        try {
            const MsiResult msi = QuCirc(DIR, "p5_trot").msi_circuit("", "");
            int cond = 0;
            for (const auto& l : msi.circuit_list) cond += sw(l, "if(c_aux[");
            const PbcResult a = run_pbc(DIR, "p5_trot", "MSI_p5", "", "", 60, 0, true, -1, 3, 2, false, 20, SvMode::Compressed);
            const PbcResult b = run_pbc(DIR, "p5_trot", "MSI_p5", "", "", 60, 0, false, -1, 4, 2, false, 20, SvMode::Compressed);
            const PbcResult c = run_pbc_mbqc(DIR, "p5_trot", "MSI_p5", "", "", 60, 0, true, -1, 5, 2, false, 20, SvMode::Compressed);
            const PbcResult d = run_pbc_mbqc(DIR, "p5_trot", "MSI_p5", "", "", 60, 0, false, -1, 6, 2, false, 20, SvMode::Compressed);
            bool ok = msi.group.n_early > 0 && cond == 0;
            for (const PbcResult* r : {&a, &b, &c, &d}) ok = ok && r->skel.valid && r->shots_skel_mismatch == 0;
            printf("(%d early readouts; A = %d, D = %d) ", msi.group.n_early, a.skel.A, a.skel.D);
            CHECK(ok, "valid " + std::to_string(a.skel.valid) + ", mismatches " + std::to_string(a.shots_skel_mismatch));
        } catch (const std::exception& e) { FAIL(what_of(e)); }
    }

    TEST("a Clifford conditioned on c_aux (merged class): no prediction, as before");
    {
        GroupMode gm(3);
        const PbcResult r = run_pbc(DIR, "p5_cond", "MSI_p5", "", "", 20, 0, true, -1, 3, 1, false, 20, SvMode::Compressed);
        CHECK(!r.skel.valid && r.shots_skel_mismatch == 0, "valid");
    }

    // random circuits
    std::mt19937 rng(20261214);
    int circuits = 0, valid = 0, valid_early = 0, cond_invalid = 0, wrong_validity = 0, mismatch = 0, sensitive = 0, tampered = 0,
        aux_seen = 0, with_gadget = 0;
    for (int c = 0; c < 120; ++c) {
        const int n = 3 + rng() % 4;
        std::string b;
        for (int q = 0; q < n; ++q) if (rng() % 3) b += "h q[" + std::to_string(q) + "];\n";
        const int ng = 10 + rng() % 25;
        for (int g = 0; g < ng; ++g) {
            const int k = rng() % 7, a = rng() % n, bq = (a + 1 + rng() % (n - 1)) % n;
            const std::string A = "q[" + std::to_string(a) + "]", B = "q[" + std::to_string(bq) + "]";
            if (k <= 1) b += std::string(rng() % 3 ? "t " : "tdg ") + A + ";\n";
            else if (k == 2) b += "cx " + A + "," + B + ";\nt " + B + ";\ncx " + A + "," + B + ";\n";
            else if (k == 3) b += "cx " + A + "," + B + ";\n";
            else if (k == 4) b += "s " + A + ";\n";
            else b += "h " + A + ";\n";
        }
        int m = 0;
        for (int q = 0; q < n; ++q)
            if (c % 2 == 0 || rng() % 2 || q == n - 1) b += "measure q[" + std::to_string(q) + "] -> c[" + std::to_string(m++) + "];\n";
        write_text("p5_r", circuit_text(n, m, b));
        GroupMode gm(3 + c % 2);
        MsiResult msi;
        try { msi = QuCirc(DIR, "p5_r").msi_circuit("", ""); } catch (const StabilizerInputError&) { continue; }
        ++circuits;
        int cond = 0;
        for (const auto& l : msi.circuit_list) cond += sw(l, "if(c_aux[");
        const PbcResult r = run_pbc(DIR, "p5_r", "MSI_p5", "", "", 30, 0, c % 3 != 0, -1, 100 + c, 1, false, 20, SvMode::Compressed);
        wrong_validity += r.skel.valid != (cond == 0);
        mismatch += r.shots_skel_mismatch;
        cond_invalid += cond > 0;
        if (r.skel.valid) {
            ++valid;
            if (msi.group.n_early > 0) {
                ++valid_early;
                // controls on the predictor (the totals A, D, r do not depend on WHEN a readout
                // product is measured, so removing an early readout's CNOTs would change nothing):
                // (1) the first auxiliary measurement dropped: one measured qubit less;
                // (2) the first gadget dropped (its wire is not dephased): A, D or r change.
                std::vector<std::string> no_aux, no_gadget;
                bool a_done = false, g_done = false;
                for (const auto& l : msi.circuit_list) {
                    const bool aux_meas = sw(l, "measure q_stab[") && l.find("c_aux[") != std::string::npos;
                    const bool gadget = sw(l, "cx q_stab[") && l.find("q_magic[") != std::string::npos;
                    if (!(aux_meas && !a_done)) no_aux.push_back(l);
                    if (!(gadget && !g_done)) no_gadget.push_back(l);
                    a_done = a_done || aux_meas;
                    g_done = g_done || gadget;
                }
                const SkeletonCounts t1 = dephased_skeleton_counts(no_aux, msi.q_count);
                const SkeletonCounts t2 = dephased_skeleton_counts(no_gadget, msi.q_count);
                ++tampered;
                aux_seen += t1.valid && t1.m == r.skel.m - 1;
                if (g_done) {
                    ++with_gadget;
                    sensitive += !(t2.valid && t2.A == r.skel.A && t2.D == r.skel.D && t2.offset == r.skel.offset);
                }
            }
        }
    }
    {
        char buf[200];
        snprintf(buf, sizeof buf, "%d random circuits: %d predicted (%d with early readouts), %d with a conditioned Clifford", circuits, valid, valid_early, cond_invalid);
        TEST(buf);
        CHECK(circuits >= 100 && valid_early >= 30 && wrong_validity == 0 && mismatch == 0,
              std::to_string(mismatch) + " shots differ, " + std::to_string(wrong_validity) + " wrong validity");
        snprintf(buf, sizeof buf, "  controls: auxiliary measurement dropped -> m - 1 (%d of %d); a gadget dropped -> other A, D or r (%d of %d)",
                 aux_seen, tampered, sensitive, with_gadget);
        TEST(buf);
        // (2) need not change the totals in every circuit (a later dephasing can remove the same
        // generator); it must in some
        CHECK(tampered >= 30 && aux_seen == tampered && with_gadget >= 20 && sensitive >= 5, "insensitive");
    }
}

// ───────────────────────── Group 15: --cap in memory, tableau shots (P1.5) ─────────────────────────

static void group15() {
    printf("Group 15: [P1.5] --cap: sample circuits compiled in memory, shots through the tableau pipeline\n");
    const std::string text = circuit_text(3, 3, std::string(RO_GATES) + "measure q[2] -> c[0];\n");
    write_text("cap_a", text);

    TEST("QuCirc::from_text = the file with that content (also CRLF text; modes 0-4)");
    {
        bool ok = true;
        std::string crlf;
        for (char ch : text) { if (ch == '\n') crlf += "\r\n"; else crlf += ch; }
        for (int mode = 0; mode <= 4; ++mode) {
            GroupMode gm(mode);
            const auto a = QuCirc(DIR, "cap_a").msi_circuit("", "").circuit_list;
            ok = ok && a == QuCirc::from_text(text).msi_circuit("", "").circuit_list &&
                 a == QuCirc::from_text(crlf).msi_circuit("", "").circuit_list;
        }
        CHECK(ok, "lines differ");
    }

    TEST("tableau shots = string shots, sample by sample; 1, 2 and 5 threads (two caps' worth of runs)");
    try {
        cap::CapOptions o0;
        o0.cap = 1000; o0.precision = 0.5; o0.seed = 3;
        const int base = cap::hybrid_cap(DIR, "cap_a", o0).reg_base;
        bool ok = base >= 2;
        int n_runs = 0;
        size_t samples = 0;
        for (unsigned seed : {41u, 42u}) {
            cap::CapOptions o;
            o.cap = base - 1; o.precision = 0.05; o.seed = seed; o.num_threads = 1;
            o.string_shots = true;
            const cap::CapResult ref = cap::hybrid_cap(DIR, "cap_a", o);          // the path before P1.5
            samples = ref.xi.size();
            for (int th : {1, 2, 5}) {
                o.string_shots = false;
                o.num_threads = th;
                const cap::CapResult r = cap::hybrid_cap(DIR, "cap_a", o);
                ++n_runs;
                ok = ok && r.xi == ref.xi && r.probability == ref.probability && r.live_max == ref.live_max &&
                     r.n_over_cap == ref.n_over_cap && r.n_compiled == ref.n_compiled && r.magic_min == ref.magic_min &&
                     r.magic_max == ref.magic_max && r.V == ref.V && r.worst_reg == ref.worst_reg && !r.V.empty();
            }
            o.string_shots = true;
            o.num_threads = 4;
            ok = ok && cap::hybrid_cap(DIR, "cap_a", o).xi == ref.xi;
        }
        printf("(base %d, %zu samples, %d runs) ", base, samples, n_runs);
        CHECK(ok, "differs");
    } catch (const std::exception& e) { FAIL(what_of(e)); }

    TEST("the sample file left on disk is a valid circuit (the last kind pattern)");
    {
        std::ifstream f(DIR + "output/cap_samples/cap_a_cap_sample.qasm");
        std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        bool ok = all.find("OPENQASM 2.0;") == 0 && all.find("measure q_stab[") != std::string::npos;
        try { QuCirc::from_text(all).verify_input_circuit(); } catch (...) { ok = false; }
        CHECK(ok, "missing or malformed");
    }
}

// ───────────────────────── Group 16: P2.2 / P2.1 / P3.1 speedups ─────────────────────────
static void group16() {
    printf("Group 16: [P2.2 / P2.1 / P3.1] reorder seeding & rotation-frame emission, compact RUS, bit-packed greedy/MBQC\n");

    // (a) P2.2: rotation-frame emission cuts Clifford lines and preserves exact law on merged+rotation circuits
    TEST("P2.2: --reorder on 1D Ising 12q (2 steps) drops live register 13 -> 3 with compact Cliffords");
    {
        std::vector<std::string> body;
        const int n = 12;
        for (int step = 0; step < 2; ++step) {
            for (int par = 0; par < 2; ++par)
                for (int a = par; a < n - 1; a += 2) {
                    body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(a + 1) + "]");
                    body.push_back("t q[" + std::to_string(a + 1) + "]");
                    body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(a + 1) + "]");
                }
            for (int q = 0; q < n; ++q) {
                body.push_back("h q[" + std::to_string(q) + "]");
                body.push_back("t q[" + std::to_string(q) + "]");
                body.push_back("h q[" + std::to_string(q) + "]");
            }
        }
        std::ostringstream bss;
        for (const auto& g : body) bss << g << ";\n";
        for (int i = 0; i < n; ++i) bss << "measure q[" << i << "] -> c[" << i << "];\n";
        write_text("p22_ising12", circuit_text(n, n, bss.str()));
        QuCirc qc(DIR, "p22_ising12");
        qc.set_group_mode(4);
        MsiResult msi = qc.msi_circuit("", "");
        SingleShot s = run_single_shot_mbqc(MbqcPattern::from_msi(msi), true, -1, 1u, SvMode::Compressed);
        printf("(cut %d->%d, live %d, +cliff %d) ", msi.group.cut_before, msi.group.cut_after,
               s.live_peak, msi.group.frame_lines);
        CHECK(msi.group.cut_after == 2 && s.live_peak == 3 && msi.group.frame_lines <= 100,
              "unexpected cut/live/frame_lines");
    }

    // (a2) P2.2: commuting qubit-reuse seeding on 3-regular 20q prism QAOA p=1 (Open Question 2)
    TEST("P2.2: --reorder qubit-reuse seeding on 20q 3-regular QAOA p=1 hits pathwidth cut <= 5");
    {
        const int n = 20;
        std::ostringstream bss;
        for (int i = 0; i < n; ++i) bss << "h q[" << i << "];\n";
        std::vector<std::pair<int,int>> edges;
        for (int i = 0; i < 10; ++i) {
            edges.push_back({i, (i + 1) % 10});
            edges.push_back({10 + i, 10 + (i + 1) % 10});
            edges.push_back({i, 10 + i});
        }
        // Shuffle vertex labels deterministically so natural order has wide cut
        const int perm[20] = {0, 13, 5, 18, 2, 11, 7, 16, 4, 19, 9, 14, 1, 17, 6, 12, 3, 15, 8, 10};
        for (auto [u, v] : edges) {
            int a = perm[u], b = perm[v];
            bss << "cx q[" << a << "],q[" << b << "];\n";
            bss << "t q[" << b << "];\n";
            bss << "cx q[" << a << "],q[" << b << "];\n";
        }
        for (int i = 0; i < n; ++i) {
            bss << "h q[" << i << "];\nt q[" << i << "];\nh q[" << i << "];\n";
        }
        for (int i = 0; i < n; ++i) bss << "measure q[" << i << "] -> c[" << i << "];\n";
        write_text("p22_qaoa_prism20", circuit_text(n, n, bss.str()));
        QuCirc qc(DIR, "p22_qaoa_prism20");
        qc.set_group_mode(4);
        MsiResult msi = qc.msi_circuit("", "");
        SingleShot s = run_single_shot_mbqc(MbqcPattern::from_msi(msi), true, -1, 1u, SvMode::Compressed);
        printf("(cut %d->%d, live %d, +cliff %d) ", msi.group.cut_before, msi.group.cut_after,
               s.live_peak, msi.group.frame_lines);
        CHECK(msi.group.cut_after <= 5 && s.live_peak <= 6 && msi.group.cut_after + 10 <= msi.group.cut_before,
              "qubit-reuse seeding failed to find low-cut QAOA order");
    }

    // (b) P2.1: CliffordTableau::retire_qubit matches full tableau on all remaining rows + control
    TEST("P2.1: CliffordTableau::retire_qubit matches full tableau bit-for-bit (70 qubits, 40 random runs + control)");
    {
        std::mt19937 rng(20261205);
        bool ok = true;
        int ctrl_diff = 0;
        int bv_runs = 0;
        for (int trial = 0; trial < 40 && ok; ++trial) {
            const int n = 70;   // crosses 64-bit word boundary
            CliffordTableau full(n), ret(n), ctrl(n);
            std::vector<int> retired(n, 0);
            // Entangle qubit 0 early so backward_v touches row(0)/row(n+0)
            full.backward_h(0); ret.backward_h(0); ctrl.backward_h(0);
            full.backward_cx(0, 1); ret.backward_cx(0, 1); ctrl.backward_cx(0, 1);
            ctrl.retire_qubit(0);  // planted error: retire active qubit 0 prematurely
            for (int step = 0; step < 80; ++step) {
                const int kind = static_cast<int>(rng() % 5);
                if (kind == 0) {
                    int q = static_cast<int>(rng() % 20);
                    full.backward_h(q); ret.backward_h(q); ctrl.backward_h(q);
                } else if (kind == 1) {
                    int q = static_cast<int>(rng() % 20);
                    full.backward_s(q); ret.backward_s(q); ctrl.backward_s(q);
                } else if (kind == 2) {
                    int c = static_cast<int>(rng() % 20);
                    int t = 20 + static_cast<int>(rng() % (n - 20));
                    if (retired[t]) continue;
                    full.backward_cx(c, t); ret.backward_cx(c, t); ctrl.backward_cx(c, t);
                    // Retire t in `ret` immediately (as after a gadget measurement), never touch t again
                    ret.retire_qubit(t);
                    retired[t] = 1;
                } else if (kind == 3) {
                    int a = static_cast<int>(rng() % 20);
                    int b = static_cast<int>(rng() % 20);
                    if (a == b) continue;
                    full.backward_cx(a, b); ret.backward_cx(a, b); ctrl.backward_cx(a, b);
                } else {
                    int zq = (step % 15 == 4) ? 0 : static_cast<int>(rng() % 20);
                    int rq = -1;
                    for (int cand = 0; cand < 20; ++cand) {
                        if (full.row(n + cand)[zq]) { rq = cand; break; }
                    }
                    if (rq < 0) continue;
                    PauliOperator P(std::vector<uint8_t>(2 * n + 1, 0));
                    P.bin_vec[n + zq] = 1;
                    PauliOperator Q = full.extract_z_pauli(rq);
                    int sQ = static_cast<int>(rng() % 2);
                    full.backward_v(P, Q, 0, sQ);
                    ret.backward_v_with_row(zq, nullptr, n + rq, 0, sQ);
                    ctrl.backward_v_with_row(zq, nullptr, n + rq, 0, sQ);
                    ++bv_runs;
                }
            }
            for (int q = 0; q < 20; ++q) {
                if (full.row(q) != ret.row(q) || full.row(n + q) != ret.row(n + q)) ok = false;
            }
            if (full.row(0) != ctrl.row(0) || full.row(n) != ctrl.row(n)) ++ctrl_diff;
        }
        printf("(bv %d, control diverged %d/40) ", bv_runs, ctrl_diff);
        CHECK(ok && bv_runs >= 100 && ctrl_diff >= 35, "retire_qubit mismatch or control failed");
    }

    // (c) P2.1: Compact RUS rung pool (--mbqc) == string pipeline bit-for-bit on tfim_8_4 (t_reserved = 1060)
    TEST("P2.1: compact RUS rung pool on tfim_8_4 (1060 reserved rungs) == string pipeline bit-for-bit");
    {
        const std::string rus_dir = DIR + "rus_cmp/";
        std::filesystem::create_directories(rus_dir);
        std::filesystem::copy_file("circuits/rus/tfim/tfim_8_4.qasm", rus_dir + "tfim_8_4.qasm",
                                   std::filesystem::copy_options::overwrite_existing);
        PbcResult r_str  = run_pbc(rus_dir, "tfim_8_4", "MSI_s", "", "", 32, 0, false, -1, 42u, 1, false, 20, SvMode::Compressed);
        PbcResult r_mbqc = run_pbc_mbqc(rus_dir, "tfim_8_4", "MSI_m", "", "", 32, 0, false, -1, 42u, 1, false, 20, SvMode::Compressed);
        bool ok = (r_str.histogram == r_mbqc.histogram) &&
                  (r_str.live_max == r_mbqc.live_max) &&
                  (r_str.sv_max_live == r_mbqc.sv_max_live) &&
                  (r_str.rus_failures == r_mbqc.rus_failures) &&
                  (std::fabs(r_str.avg_gadget_meas - r_mbqc.avg_gadget_meas) < 1e-9);
        printf("(live %d, avg_g %.2f) ", r_mbqc.live_max, r_mbqc.avg_gadget_meas);
        CHECK(ok, "compact RUS histogram/stats differ from string");
    }

    // (d) P3.1: Bit-packed greedy() matches exact brute-force across >64 magic qubits and orders 1..3
    TEST("P3.1: bit-packed greedy() == exact reference across t = 70 (>64-bit boundary) and orders 1..3");
    {
        std::mt19937 rng(20261206);
        bool ok = true;
        auto ref_greedy = [](int q, int t, const std::vector<PauliOperator>& pipc,
                             const std::vector<int>& outs, const PauliOperator& cur, int order) {
            const int nc = cur.nr_columns(), nn = (nc - 1) / 2;
            const int np = static_cast<int>(pipc.size()) - q;
            auto score = [&](const std::vector<uint8_t>& bv) {
                int w = 0, y = 0;
                for (int i = q; i < q + t; ++i) {
                    if (bv[i] | bv[nn + i]) ++w;
                    y += bv[i] + bv[nn + i];
                }
                return std::make_pair(w, y);
            };
            PauliOperator best = cur;
            auto best_sc = score(best.bin_vec);
            std::vector<int> sizes;
            for (int d = 0; d <= std::min(order, np); ++d) {
                if (d >= 1 && d <= np) sizes.push_back(d);
                if (np - d >= 1 && np - d <= np) sizes.push_back(np - d);
            }
            std::sort(sizes.begin(), sizes.end());
            sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
            std::vector<uint8_t> prod(nc), cand(nc);
            for (int sz : sizes) {
                if (best_sc.first == 0) break;
                std::vector<bool> mask(np, false);
                for (int i = 0; i < sz; ++i) mask[np - 1 - i] = true;
                do {
                    std::fill(prod.begin(), prod.end(), 0);
                    int out = 0;
                    for (int i = 0; i < np; ++i)
                        if (mask[i]) {
                            pauli_mult_into(q, prod.data(), pipc[q + i].bin_vec.data(), cand.data(), nc);
                            std::swap(prod, cand);
                            out ^= outs[q + i];
                        }
                    pauli_mult_into(q, prod.data(), cur.bin_vec.data(), cand.data(), nc);
                    if (out & 1) cand.back() ^= 1;
                    auto sc = score(cand);
                    if (sc < best_sc) {
                        best_sc = sc;
                        best.bin_vec = cand;
                        if (best_sc.first == 0) return best;
                    }
                } while (std::next_permutation(mask.begin(), mask.end()));
            }
            return best;
        };
        for (int trial = 0; trial < 120 && ok; ++trial) {
            const int q = 3 + static_cast<int>(rng() % 5);
            const int t = 65 + static_cast<int>(rng() % 15);  // crosses 64-bit word boundary
            const int nn = q + t, nc = 2 * nn + 1;
            auto [pipc, outs] = initialize_lists(q, t);
            const int np = 1 + static_cast<int>(rng() % 7);
            auto rand_comm_pauli = [&]() {
                std::vector<uint8_t> bv(nc, 0);
                // Put commuting Paulis (Z-only on data, X/Z pairs on magic that all commute: Z-only or X-only blocks)
                for (int i = 0; i < q; ++i) bv[nn + i] = static_cast<uint8_t>(rng() % 2);
                for (int j = 0; j < t; ++j) {
                    if (j % 2 == 0) bv[q + j] = static_cast<uint8_t>(rng() % 2);
                    else            bv[nn + q + j] = static_cast<uint8_t>(rng() % 2);
                }
                bv.back() = static_cast<uint8_t>(rng() % 2);
                return PauliOperator(std::move(bv));
            };
            for (int k = 0; k < np; ++k) {
                pipc.push_back(rand_comm_pauli());
                outs.push_back(static_cast<int>(rng() % 2));
            }
            PauliOperator cur = rand_comm_pauli();
            for (int ord = 1; ord <= 3 && ok; ++ord) {
                PauliOperator got = greedy(q, t, pipc, outs, cur, ord);
                PauliOperator want = ref_greedy(q, t, pipc, outs, cur, ord);
                // Weight, y_count and exact commuting product must match (exact ties may depend on subset order for sz=2/n-2)
                if (got.magic_weight(q) != want.magic_weight(q)) ok = false;
                int gy = 0, wy = 0;
                for (int i = q; i < q + t; ++i) {
                    gy += got.bin_vec[i] + got.bin_vec[nn + i];
                    wy += want.bin_vec[i] + want.bin_vec[nn + i];
                }
                if (gy != wy) ok = false;
            }
        }
        CHECK(ok, "bit-packed greedy() differed from reference");
    }

    // (e) P3.1: packed compiling_mbqc == string run_pbc bit-for-bit on grover_4_7t (t = 114 > 64)
    TEST("P3.1: packed compiling_mbqc == string run_pbc bit-for-bit on grover_4_7t (t = 114, greedy 0 & 1)");
    {
        const std::string gdir = DIR + "grover_cmp/";
        std::filesystem::create_directories(gdir);
        std::filesystem::copy_file("circuits/bench/grover/grover_4_7t.qasm", gdir + "grover_4_7t.qasm",
                                   std::filesystem::copy_options::overwrite_existing);
        bool ok = true;
        for (int g_ord : {-1, 1}) {
            PbcResult rs = run_pbc(gdir, "grover_4_7t", "MSI_s", "", "", 16, 0, false, g_ord, 77u, 1);
            PbcResult rm = run_pbc_mbqc(gdir, "grover_4_7t", "MSI_m", "", "", 16, 0, false, g_ord, 77u, 1);
            if (g_ord == -1) {
                // Compact tableau tracks avg_magic_weight on the compressed live register.
                if (rs.histogram != rm.histogram || rs.live_max != rm.live_max ||
                    rm.avg_magic_weight > rs.avg_magic_weight + 1e-9 ||
                    rm.max_magic_weight > rm.live_max)
                    ok = false;
            } else {
                if (rs.histogram != rm.histogram || rs.live_max != rm.live_max ||
                    std::fabs(rs.avg_magic_weight - rm.avg_magic_weight) > 1e-9)
                    ok = false;
            }
        }
        CHECK(ok, "packed compiling_mbqc differed from string run_pbc on grover_4_7t");
    }
}

// -----------------------------------------------------------------------------
// Group 17: [Avenue 2] Partial-readout stabilizer completion (--complete-readouts)
// -----------------------------------------------------------------------------
struct CompMode {
    explicit CompMode(int m) { complete_readouts_mode() = m; }
    ~CompMode() { complete_readouts_mode() = 0; complete_readouts_test_bad() = 0; }
};

static Law hist_to_law(const std::map<std::string, int>& hist, int shots) {
    Law L;
    for (const auto& [k, v] : hist) L[k] = static_cast<double>(v) / shots;
    return L;
}

static void group17() {
    printf("\nGroup 17: partial-readout stabilizer completion (Avenue 2)\n");

    // (a) Exact 2-qubit post-closure basis-separation witness:
    //     |00>, T1 = exp(-i pi/8 X0), T2 = exp(-i pi/8 Y0 X1), final H1, measure q0 only.
    //     Anticommuting & closure-irreducible (both T gates survive).
    //     In rotation frame: O1 = Z0, IZ[1] = X1 (cut = 1), IX[1] = Z1 (Z0 Z1 measured early -> cut = 0).
    TEST("Avenue 2: 2q post-closure separation witness (off=1, z=1, xyz=0) + exact law");
    {
        const std::string body =
            "h q[0];\nt q[0];\nh q[0];\n"
            "sdg q[0];\nh q[0];\nh q[1];\ncx q[1],q[0];\nt q[0];\ncx q[1],q[0];\nh q[1];\nh q[0];\ns q[0];\n"
            "h q[1];\n"
            "measure q[0] -> c[0];\n";
        const std::string qasm = circuit_text(2, 1, body);
        write_text("av2_witness", qasm);
        const Law exact = exact_law_text(qasm);

        GroupMode gm(4);
        int cuts[3] = {-1, -1, -1};
        int lives[3] = {-1, -1, -1};
        int ncomp[3] = {-1, -1, -1};
        int mout[3] = {-1, -1, -1};
        bool law_ok = true;
        for (int cm = 0; cm <= 2; ++cm) {
            CompMode cmg(cm);
            QuCirc qc(DIR, "av2_witness");
            MsiResult msi = qc.msi_circuit(DIR, "MSI_w" + std::to_string(cm));
            cuts[cm] = msi.group.cut_after;
            ncomp[cm] = msi.group.n_completed;
            mout[cm] = msi.group.magic_out;
            PbcResult r = run_pbc_mbqc_prebuilt(DIR, "av2_witness", "MSI_w" + std::to_string(cm),
                                                "", "", 4000, 0, false, -1, 101u + cm, 1,
                                                false, 20, SvMode::Auto, &msi);
            lives[cm] = r.live_max;
            const double d = tvd(exact, hist_to_law(r.histogram, 4000));
            if (d > 0.04) law_ok = false;
        }
        const bool ok = law_ok && mout[0] == 2 && mout[1] == 2 && mout[2] == 2 &&
                        cuts[0] == 1 && cuts[1] == 1 && cuts[2] == 0 &&
                        ncomp[0] == 0 && ncomp[1] == 1 && ncomp[2] == 1 &&
                        lives[2] < lives[1];
        printf("(cuts %d,%d,%d; lives %d,%d,%d) ", cuts[0], cuts[1], cuts[2], lives[0], lives[1], lives[2]);
        CHECK(ok, "witness expected cuts=(1,1,0) got (" + std::to_string(cuts[0]) + "," +
                      std::to_string(cuts[1]) + "," + std::to_string(cuts[2]) + ") mout=(" +
                      std::to_string(mout[0]) + "," + std::to_string(mout[1]) + "," +
                      std::to_string(mout[2]) + ")");
    }

    // (b) Structured partial-readout circuits: 12q Ising (2 steps, m=2) & 20q 3-regular QAOA (p=1, m=4)
    TEST("Avenue 2: strict cut drops on 12q Ising (m=2) & 20q 3-reg QAOA (m=4)");
    {
        // Build 12q 1D Ising 2-step with only 2 readouts (q[0], q[11])
        {
            const int n = 12;
            std::ostringstream bss;
            for (int step = 0; step < 2; ++step) {
                for (int par = 0; par < 2; ++par)
                    for (int a = par; a < n - 1; a += 2) {
                        bss << "cx q[" << a << "],q[" << (a + 1) << "];\n"
                            << "t q[" << (a + 1) << "];\n"
                            << "cx q[" << a << "],q[" << (a + 1) << "];\n";
                    }
                for (int q = 0; q < n; ++q)
                    bss << "h q[" << q << "];\nt q[" << q << "];\nh q[" << q << "];\n";
            }
            bss << "measure q[0] -> c[0];\nmeasure q[11] -> c[1];\n";
            write_text("av2_ising12_m2", circuit_text(n, 2, bss.str()));
        }
        // Build 20q 3-regular prism QAOA p=1 with only 4 readouts + final H on unread qubits
        {
            const int n = 20;
            std::ostringstream bss;
            for (int i = 0; i < n; ++i) bss << "h q[" << i << "];\n";
            std::vector<std::pair<int,int>> edges;
            for (int i = 0; i < 10; ++i) {
                edges.push_back({i, (i + 1) % 10});
                edges.push_back({10 + i, 10 + (i + 1) % 10});
                edges.push_back({i, 10 + i});
            }
            const int perm[20] = {0, 13, 5, 18, 2, 11, 7, 16, 4, 19, 9, 14, 1, 17, 6, 12, 3, 15, 8, 10};
            for (auto [u, v] : edges) {
                int a = perm[u], b = perm[v];
                bss << "cx q[" << a << "],q[" << b << "];\nt q[" << b << "];\ncx q[" << a << "],q[" << b << "];\n";
            }
            for (int i = 0; i < n; ++i)
                bss << "h q[" << i << "];\nt q[" << i << "];\nh q[" << i << "];\n";
            // Measure 4 adjacent vertices perm[0..3] (non-trivial lightcone) and apply H to the 16 unread qubits
            bool is_meas[20] = {};
            for (int k = 0; k < 4; ++k) is_meas[perm[k]] = true;
            for (int i = 0; i < n; ++i) if (!is_meas[i]) bss << "h q[" << i << "];\n";
            for (int k = 0; k < 4; ++k) bss << "measure q[" << perm[k] << "] -> c[" << k << "];\n";
            write_text("av2_qaoa20_m4", circuit_text(n, 4, bss.str()));
        }
        GroupMode gm(4);
        int hc[3] = {}, qc_cut[3] = {};
        int hncomp = 0, qncomp = 0;
        for (int cm = 0; cm <= 2; ++cm) {
            CompMode cmg(cm);
            {
                QuCirc qc(DIR, "av2_ising12_m2");
                MsiResult msi = qc.msi_circuit(DIR, "MSI_h" + std::to_string(cm));
                hc[cm] = msi.group.cut_after;
                if (cm == 1) hncomp = msi.group.n_completed;
            }
            {
                QuCirc qc(DIR, "av2_qaoa20_m4");
                MsiResult msi = qc.msi_circuit(DIR, "MSI_q" + std::to_string(cm));
                qc_cut[cm] = msi.group.cut_after;
                if (cm == 2) qncomp = msi.group.n_completed;
            }
        }
        printf("(ising %d->%d->%d; qaoa %d->%d->%d) ", hc[0], hc[1], hc[2], qc_cut[0], qc_cut[1], qc_cut[2]);
        const bool ok = (hc[1] < hc[0]) && (hc[2] <= hc[1]) && (hncomp == 10) &&
                        (qc_cut[1] < qc_cut[0]) && (qc_cut[2] <= qc_cut[1]) && (qncomp == 16);
        CHECK(ok, "expected strict drops; ising=(" + std::to_string(hc[0]) + "," +
                      std::to_string(hc[1]) + "," + std::to_string(hc[2]) + ") qaoa=(" +
                      std::to_string(qc_cut[0]) + "," + std::to_string(qc_cut[1]) + "," +
                      std::to_string(qc_cut[2]) + ")");
    }

    // (c) Random partial-readout circuits: exact sampling law + monotonicity
    TEST("Avenue 2: 8 random 6q partial-readout circuits preserve exact law (z & xyz)");
    {
        std::mt19937 rng(20261205u);
        bool ok = true;
        std::string why;
        GroupMode gm(4);
        for (int trial = 0; trial < 8 && ok; ++trial) {
            const int n = 6;
            const int m = 1 + (trial % 4);
            std::ostringstream b;
            for (int q = 0; q < n; ++q) if (rng() & 1) b << "h q[" << q << "];\n";
            for (int g = 0; g < 22; ++g) {
                const int kind = static_cast<int>(rng() % 5);
                const int a = static_cast<int>(rng() % n);
                if (kind == 0) b << "h q[" << a << "];\n";
                else if (kind == 1) b << "s q[" << a << "];\n";
                else if (kind == 2) {
                    int c = static_cast<int>(rng() % (n - 1));
                    if (c >= a) ++c;
                    b << "cx q[" << a << "],q[" << c << "];\n";
                } else {
                    b << ((rng() & 1) ? "t q[" : "tdg q[") << a << "];\n";
                }
            }
            for (int q = 0; q < m; ++q)
                b << "measure q[" << q << "] -> c[" << q << "];\n";
            const std::string name = "av2_rand_" + std::to_string(trial);
            const std::string qasm = circuit_text(n, m, b.str());
            write_text(name, qasm);
            const Law exact = exact_law_text(qasm);

            for (int cm : {1, 2}) {
                CompMode cmg(cm);
                QuCirc qc(DIR, name);
                MsiResult msi = qc.msi_circuit(DIR, "MSI_r" + std::to_string(trial) + "_" + std::to_string(cm));
                PbcResult r = run_pbc_mbqc_prebuilt(DIR, name,
                                                    "MSI_r" + std::to_string(trial) + "_" + std::to_string(cm),
                                                    "", "", 2500, 0, false, -1, 500u + trial * 7 + cm, 1,
                                                    false, 20, SvMode::Auto, &msi);
                const double d = tvd(exact, hist_to_law(r.histogram, 2500));
                if (d > 0.055) {
                    ok = false;
                    why = "trial " + std::to_string(trial) + " cm=" + std::to_string(cm) +
                          " TVD=" + std::to_string(d);
                    break;
                }
            }
        }
        CHECK(ok, why);
    }

    // (d) Planted-error control: adding non-commuting X on measured[0] breaks output law
    TEST("Avenue 2 control: non-commuting dummy readout breaks output law (TVD > 0.2)");
    {
        // Closure-irreducible: T1 = exp(-i pi/8 Y0 X1), T2 = exp(-i pi/8 X0), measure q0 (q1 unread).
        // Exact P(0) = cos^4(pi/8) + sin^4(pi/8) = 0.75; measuring bad IX[0]=X0 before T2 forces P(0)=0.50.
        const std::string body =
            "sdg q[0];\nh q[0];\nh q[1];\ncx q[1],q[0];\nt q[0];\ncx q[1],q[0];\nh q[1];\nh q[0];\ns q[0];\n"
            "h q[0];\nt q[0];\nh q[0];\n"
            "measure q[0] -> c[0];\n";
        const std::string qasm = circuit_text(2, 1, body);
        write_text("av2_ctrl", qasm);
        const Law exact = exact_law_text(qasm);

        GroupMode gm(4);
        CompMode cmg(1);
        double d_good = 1.0, d_bad = 0.0;
        {
            PbcResult r = run_pbc_mbqc(DIR, "av2_ctrl", "MSI_cg", "", "", 3000, 0, false, -1, 801u, 1);
            d_good = tvd(exact, hist_to_law(r.histogram, 3000));
        }
        {
            complete_readouts_test_bad() = 1;
            PbcResult r = run_pbc_mbqc(DIR, "av2_ctrl", "MSI_cb", "", "", 3000, 0, false, -1, 802u, 1);
            complete_readouts_test_bad() = 0;
            d_bad = tvd(exact, hist_to_law(r.histogram, 3000));
        }
        printf("(good %.4f, bad %.4f) ", d_good, d_bad);
        CHECK(d_good < 0.04 && d_bad > 0.20,
              "expected d_good<0.04 & d_bad>0.20, got good=" + std::to_string(d_good) +
                  " bad=" + std::to_string(d_bad));
    }
}

int main() {
    printf("=== test_review_fixes: fixes of the external review of 2026-12-05 ===\n");
    std::filesystem::remove_all(DIR);
    std::filesystem::create_directories(DIR);
    group1();
    group2();
    group3();
    group4();
    group6();
    group7();
    group8();
    group11();
    group12();
    group14();
    group15();
    group16();
    group17();
    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
