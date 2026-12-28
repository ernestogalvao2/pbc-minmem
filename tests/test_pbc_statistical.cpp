// test_pbc_statistical.cpp — Statistical correctness test for PBC simulator.
//
// Strategy: the PBC compilation + statevector simulation (run_pbc with
// dummy=false) is a *weak* simulator — it generates individual shots.
// We compare its empirical histogram against *exact* output probabilities
// computed by directly simulating the original QASM circuit on a
// Statevector (strong simulation, no PBC compilation).
//
// Statistical test: chi-squared goodness-of-fit.
// For deterministic circuits (single outcome with p=1), we verify the
// histogram contains exactly that outcome.
//
// Tests cover: hand-crafted toy examples, Toffoli decompositions, and
// randomly generated Clifford+T circuits of varying size.
//
// Note: the random circuit tests have revealed genuine correctness issues
// in the PBC algorithm (present in both C++ and original Python code).
// Failures are NOT test flakiness — they reflect real distributional
// mismatches confirmed by independent numpy simulation.

#include "../src/pbc_compiler.h"
#include "../src/statevector.h"
#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static int tests_passed = 0;
static int tests_run = 0;
static int tests_failed = 0;

#define TEST(name) \
    do { \
        ++tests_run; \
        std::cout << "  " << name << "... " << std::flush; \
    } while (0)

#define PASS() \
    do { \
        ++tests_passed; \
        std::cout << "OK" << std::endl; \
    } while (0)

#define FAIL(msg) \
    do { \
        ++tests_failed; \
        std::cout << "FAIL: " << msg << std::endl; \
    } while (0)

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_pbc_statistical");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_pbc_statistical");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_pbc_statistical");
static const std::string RAND_DIR = "build/pbc_stat_test/";

// ============================================================
// Direct QASM simulator (ground truth)
// ============================================================

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

static int extract_qubit(const std::string& line) {
    auto lb = line.find('[');
    auto rb = line.find(']', lb);
    return std::stoi(line.substr(lb + 1, rb - lb - 1));
}

static std::pair<int, int> extract_cx(const std::string& line) {
    auto lb1 = line.find('[');
    auto rb1 = line.find(']', lb1);
    int q1 = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1);
    auto rb2 = line.find(']', lb2);
    int q2 = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {q1, q2};
}

static std::pair<int, int> extract_measure(const std::string& line) {
    auto lb1 = line.find('[');
    auto rb1 = line.find(']', lb1);
    int qi = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1);
    auto rb2 = line.find(']', lb2);
    int cj = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {qi, cj};
}

// Simulate the original QASM circuit exactly using statevector.
// Returns map: measurement-order bitstring -> probability.
static std::map<std::string, double> simulate_exact(
        const std::string& file_loc, const std::string& file_name) {
    QuCirc qc(file_loc, file_name);
    auto lines = qc.get_circuit_data();

    int q_count = 0;
    for (const auto& line : lines) {
        if (sw(line, "qreg ")) {
            auto lb = line.find('[');
            auto rb = line.find(']');
            q_count = std::stoi(line.substr(lb + 1, rb - lb - 1));
            break;
        }
    }

    Statevector sv(q_count);
    std::vector<int> meas_qubits;

    for (const auto& line : lines) {
        if (sw(line, "h ")) {
            sv.h(extract_qubit(line));
        } else if (sw(line, "t ") && !sw(line, "tdg ")) {
            sv.t(extract_qubit(line));
        } else if (sw(line, "tdg ")) {
            sv.tdg(extract_qubit(line));
        } else if (sw(line, "s ")) {
            sv.s(extract_qubit(line));
        } else if (sw(line, "cx ")) {
            auto [ctrl, tgt] = extract_cx(line);
            sv.cx(ctrl, tgt);
        } else if (sw(line, "x ")) {
            sv.x(extract_qubit(line));
        } else if (sw(line, "measure ")) {
            auto [qi, cj] = extract_measure(line);
            (void)cj;
            meas_qubits.push_back(qi);
        }
    }

    int n_meas = static_cast<int>(meas_qubits.size());
    std::map<std::string, double> probs;
    int dim = 1 << q_count;
    for (int i = 0; i < dim; ++i) {
        double p = std::norm(sv.amps[i]);
        if (p < 1e-15) continue;
        std::string bits(n_meas, '0');
        for (int m = 0; m < n_meas; ++m) {
            if (i & (1 << meas_qubits[m])) bits[m] = '1';
        }
        probs[bits] += p;
    }
    return probs;
}

// ============================================================
// Chi-squared goodness-of-fit test
// ============================================================

static double lower_gamma_reg(double a, double x) {
    if (x <= 0.0) return 0.0;
    double term = 1.0 / a;
    double sum = term;
    for (int n = 1; n < 300; ++n) {
        term *= x / (a + n);
        sum += term;
        if (std::abs(term) < 1e-15 * std::abs(sum)) break;
    }
    return std::exp(a * std::log(x) - x - std::lgamma(a) + std::log(sum));
}

static double chi2_pvalue(double chi2_stat, int dof) {
    if (chi2_stat <= 0.0) return 1.0;
    double a = dof / 2.0;
    double x = chi2_stat / 2.0;
    if (x < a + 1.0) {
        return 1.0 - lower_gamma_reg(a, x);
    } else {
        double k = static_cast<double>(dof);
        double cube = std::cbrt(chi2_stat / k);
        double mu = 1.0 - 2.0 / (9.0 * k);
        double sigma = std::sqrt(2.0 / (9.0 * k));
        double z = (cube - mu) / sigma;
        return 0.5 * std::erfc(z / std::sqrt(2.0));
    }
}

struct ChiSquaredResult {
    double chi2;
    int dof;
    double p_value;
};

static ChiSquaredResult chi_squared_test(
        const std::map<std::string, double>& expected,
        const std::map<std::string, int>& observed,
        int total_shots) {
    double chi2 = 0.0;
    int bins = 0;

    for (const auto& [outcome, prob] : expected) {
        if (prob < 1e-12) continue;
        double expected_count = prob * total_shots;
        double observed_count = 0.0;
        auto it = observed.find(outcome);
        if (it != observed.end())
            observed_count = static_cast<double>(it->second);
        double diff = observed_count - expected_count;
        chi2 += diff * diff / expected_count;
        ++bins;
    }

    for (const auto& [outcome, count] : observed) {
        if (expected.find(outcome) == expected.end() ||
            expected.at(outcome) < 1e-12) {
            chi2 += 1e6;
            ++bins;
        }
    }

    int dof = bins - 1;
    if (dof <= 0) dof = 1;
    double pval = chi2_pvalue(chi2, dof);
    return {chi2, dof, pval};
}

// ============================================================
// Random Clifford+T circuit generator
// ============================================================

// Result from random circuit generation.
struct GenCircuitResult {
    std::string name;   // file name (without .qasm)
    int t_count;        // actual number of T/Tdg gates in the circuit
};

// Generate a random Clifford+T QASM circuit and write it to a file.
// Parameters:
//   n_qubits:  number of qubits (2-5 recommended)
//   n_gates:   total number of gate slots (each slot picks CX with probability
//              cx_prob, otherwise a single-qubit gate: T/Tdg with probability
//              t_prob, else H or S with equal probability)
//   t_prob:    probability that a single-qubit gate is T or Tdg (vs H or S)
//   cx_prob:   probability that a gate slot applies CX instead of single-qubit
//   rng:       random number generator
// Returns the file name and the actual T-gate count.
static GenCircuitResult generate_random_circuit(
        const std::string& dir,
        int n_qubits,
        int n_gates,
        double t_prob,
        double cx_prob,
        std::mt19937& rng) {

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int> qubit_dist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\n";
    qasm << "include \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\n";
    qasm << "creg c[" << n_qubits << "];\n";

    int t_count = 0;
    for (int g = 0; g < n_gates; ++g) {
        if (n_qubits >= 2 && unit(rng) < cx_prob) {
            // Two-qubit gate: CX
            int ctrl = qubit_dist(rng);
            int tgt = qubit_dist(rng);
            while (tgt == ctrl) tgt = qubit_dist(rng);
            qasm << "cx q[" << ctrl << "],q[" << tgt << "];\n";
        } else {
            // Single-qubit gate
            int q = qubit_dist(rng);
            double r = unit(rng);
            if (r < t_prob) {
                // T or Tdg with equal probability
                if (unit(rng) < 0.5) {
                    qasm << "t q[" << q << "];\n";
                } else {
                    qasm << "tdg q[" << q << "];\n";
                }
                ++t_count;
            } else if (r < t_prob + (1.0 - t_prob) / 2.0) {
                qasm << "h q[" << q << "];\n";
            } else {
                qasm << "s q[" << q << "];\n";
            }
        }
    }

    // Ensure at least one T gate (required by parser).
    if (t_count == 0) {
        int q = qubit_dist(rng);
        qasm << "h q[" << q << "];\n";
        qasm << "t q[" << q << "];\n";
        qasm << "h q[" << q << "];\n";
        t_count = 1;
    }

    // Measurements for all qubits.
    for (int q = 0; q < n_qubits; ++q) {
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    }

    // Write to file.
    std::string name = "rand_" + std::to_string(n_qubits) + "q_" +
                        std::to_string(n_gates) + "g_" +
                        std::to_string(rng());
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
    out.close();

    return {name, t_count};
}

// ============================================================
// Cleanup helpers
// ============================================================

static void cleanup(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::remove_all(dir + "output");
    fs::remove(dir + "MSI_stat.qasm");
}

static void cleanup_rand() {
    std::filesystem::remove_all(RAND_DIR);
}

// ============================================================
// Generic PBC-vs-exact comparison
// ============================================================

// Run PBC and compare against exact simulation.
// For deterministic circuits: all shots must match.
// For probabilistic circuits: chi-squared p-value must exceed threshold.
// Returns true if the test passes.
static bool compare_pbc_vs_exact(
        const std::string& dir,
        const std::string& name,
        int shots,
        int greedy_order,
        unsigned seed,
        double p_threshold = 0.001,
        bool use_h_gadget = false) {

    auto exact = simulate_exact(dir, name);

    // Check if deterministic (single outcome with p~1).
    bool deterministic = (exact.size() == 1 &&
                          std::abs(exact.begin()->second - 1.0) < 1e-10);

    auto result = run_pbc(dir, name, "MSI_stat", "C_stat", "R_stat",
                          shots, 0, /*dummy=*/false, greedy_order, seed,
                          /*num_threads=*/1, use_h_gadget);
    cleanup(dir);

    // When H-gadget is used, ancilla measurements are prepended to outcomes.
    // Marginalize over ancilla bits by keeping only the last n_original bits.
    auto& hist = result.histogram;
    if (use_h_gadget && !hist.empty()) {
        int n_original = static_cast<int>(exact.begin()->first.size());
        int n_total = static_cast<int>(hist.begin()->first.size());
        if (n_total > n_original) {
            std::map<std::string, int> marginalized;
            for (const auto& [outcome, count] : hist) {
                std::string orig_bits = outcome.substr(n_total - n_original);
                marginalized[orig_bits] += count;
            }
            hist = marginalized;
        }
    }

    if (deterministic) {
        std::string expected = exact.begin()->first;
        if (result.histogram.size() != 1 ||
            result.histogram.count(expected) != 1 ||
            result.histogram.at(expected) != shots) {
            std::cout << "(expected=" << expected << ", got={";
            for (const auto& [k, v] : result.histogram)
                std::cout << k << ":" << v << " ";
            std::cout << "}) ";
            return false;
        }
        std::cout << "(deterministic, expected=" << expected << ") ";
        return true;
    }

    auto chi2 = chi_squared_test(exact, result.histogram, shots);
    std::cout << "(χ²=" << chi2.chi2 << ", dof=" << chi2.dof
              << ", p=" << chi2.p_value << ") ";

    return chi2.p_value > p_threshold;
}

// ============================================================
// Tests: chi-squared sanity
// ============================================================

void test_chi2_sanity() {
    TEST("Chi-squared p-value: known values");

    assert(std::abs(chi2_pvalue(0.0, 1) - 1.0) < 1e-6);

    double p1 = chi2_pvalue(3.841, 1);
    assert(std::abs(p1 - 0.05) < 0.005);

    double p2 = chi2_pvalue(6.635, 1);
    assert(std::abs(p2 - 0.01) < 0.005);

    double p3 = chi2_pvalue(7.815, 3);
    assert(std::abs(p3 - 0.05) < 0.005);

    PASS();
}

// ============================================================
// Tests: exact simulator analytical checks
// ============================================================

void test_exact_toy1_analytical() {
    TEST("Exact simulator Toy1: P(0) = (2+√2)/4");
    auto exact = simulate_exact(TOY1_DIR, "Toy1-input");
    assert(std::abs(exact["0"] - (2.0 + std::sqrt(2.0)) / 4.0) < 1e-10);
    assert(std::abs(exact["1"] - (2.0 - std::sqrt(2.0)) / 4.0) < 1e-10);
    PASS();
}

void test_exact_toffoli0_analytical() {
    TEST("Exact simulator Toffoli0: |000⟩ → |000⟩");
    auto exact = simulate_exact(TOY3_DIR, "Toffoli0");
    assert(exact.size() == 1);
    assert(exact.count("000") == 1);
    assert(std::abs(exact["000"] - 1.0) < 1e-10);
    PASS();
}

// ============================================================
// Tests: hand-crafted circuits (Toy1, Toy2, Toffoli0–7)
// ============================================================

void test_toy1_statistical() {
    TEST("Toy1 PBC vs exact: chi-squared");
    bool ok = compare_pbc_vs_exact(TOY1_DIR, "Toy1-input", 8192, -1, 314159);
    if (ok) PASS(); else FAIL("chi-squared test failed");
}

void test_toy2_statistical() {
    TEST("Toy2 PBC vs exact: chi-squared");
    bool ok = compare_pbc_vs_exact(TOY2_DIR, "Toy2-input", 8192, 1, 271828);
    if (ok) PASS(); else FAIL("chi-squared test failed");
}

void test_toffoli(const std::string& name) {
    TEST(name + " PBC vs exact");
    bool ok = compare_pbc_vs_exact(TOY3_DIR, name, 256, 1, 42);
    if (ok) PASS(); else FAIL("deterministic mismatch");
}

// ============================================================
// Tests: randomly generated Clifford+T circuits
// ============================================================

// Summary info for a batch of random circuits.
struct BatchSummary {
    int failures;
    int min_t, max_t;
    double avg_t;
};

// Run a batch of random circuits with given parameters.
// Returns batch summary including T-gate statistics.
static BatchSummary run_random_batch(
        const std::string& label,
        int n_circuits,
        int n_qubits,
        int n_gates,
        double t_prob,
        double cx_prob,
        int shots,
        int greedy_order,
        unsigned master_seed,
        bool use_h_gadget = false) {

    std::mt19937 gen_rng(master_seed);
    BatchSummary summary{0, 9999, 0, 0.0};

    for (int i = 0; i < n_circuits; ++i) {
        auto [name, t_count] = generate_random_circuit(
            RAND_DIR, n_qubits, n_gates, t_prob, cx_prob, gen_rng);

        summary.min_t = std::min(summary.min_t, t_count);
        summary.max_t = std::max(summary.max_t, t_count);
        summary.avg_t += t_count;

        std::string test_name = label + " #" + std::to_string(i + 1) +
                                " (t=" + std::to_string(t_count) + ")";
        TEST(test_name);

        unsigned pbc_seed = gen_rng();

        bool ok = compare_pbc_vs_exact(
            RAND_DIR, name, shots, greedy_order, pbc_seed, 0.001,
            use_h_gadget);

        if (ok) {
            std::filesystem::remove(RAND_DIR + name + ".qasm");
            PASS();
        } else {
            // Keep the failing circuit for debugging.
            std::cerr << "\n    Circuit: " << RAND_DIR + name + ".qasm\n";
            // Print exact and PBC distributions for diagnosis.
            auto exact = simulate_exact(RAND_DIR, name);
            auto pbc = run_pbc(RAND_DIR, name, "MSI_dbg", "C_dbg", "R_dbg",
                               shots, 0, false, greedy_order, pbc_seed,
                               1, use_h_gadget);
            cleanup(RAND_DIR);
            // Marginalize over ancilla bits if H-gadget was used.
            if (use_h_gadget && !pbc.histogram.empty()) {
                int n_orig = static_cast<int>(exact.begin()->first.size());
                int n_tot = static_cast<int>(pbc.histogram.begin()->first.size());
                if (n_tot > n_orig) {
                    std::map<std::string, int> marg;
                    for (const auto& [o, c] : pbc.histogram)
                        marg[o.substr(n_tot - n_orig)] += c;
                    pbc.histogram = marg;
                }
            }
            std::cerr << "    Exact vs PBC (shots=" << shots << "):\n";
            // Collect all outcome keys.
            std::set<std::string> all_keys;
            for (const auto& [k, v] : exact) all_keys.insert(k);
            for (const auto& [k, v] : pbc.histogram) all_keys.insert(k);
            for (const auto& key : all_keys) {
                double ep = exact.count(key) ? exact.at(key) : 0.0;
                int oc = pbc.histogram.count(key) ? pbc.histogram.at(key) : 0;
                double op = static_cast<double>(oc) / shots;
                std::cerr << "      " << key
                          << "  exact=" << ep
                          << "  pbc=" << op;
                if (std::abs(ep - op) > 0.03)
                    std::cerr << "  ***";
                std::cerr << "\n";
            }
            FAIL("distribution mismatch");
            ++summary.failures;
        }
    }

    summary.avg_t /= n_circuits;
    std::cout << "    T-gate stats: min=" << summary.min_t
              << " max=" << summary.max_t
              << " avg=" << summary.avg_t << std::endl;

    return summary;
}

// ============================================================
// [B1 fix, 2026-12-02] Early computational measurements.
// A measurement followed by gates on other qubits used to be processed before
// later gadget measurements: the legacy rule post-selected it to 0 when its
// Pauli anti-commuted, and the positional output string printed a gadget bit in
// its place.  Checked here on full output strings (q0 q1 q2, circuit order):
//   X circuit:    q0 = 1 always (deterministic early measurement);
//   Bell circuit: q0 == q1 in every shot, P(q0 = 1) = 1/2.
// Both fail without the fix.  q2 / q1 carry the magic gate (exact P(1) given).
// ============================================================

void test_b1_early_measurements() {
    const std::string dir = "build/b1_stat_tmp/";
    std::filesystem::create_directories(dir);
    using Runner = PbcResult (*)(const std::string&, const std::string&,
                                 const std::string&, const std::string&,
                                 const std::string&, int, int, bool, int, unsigned, int, bool, int, SvMode);
    struct NamedRunner { const char* name; Runner fn; };
    const NamedRunner runners[] = {{"string", run_pbc}, {"mbqc", run_pbc_mbqc}};
    struct GateCase { const char* name; const char* gate; double p1; };
    const GateCase gates[] = {{"t", "t", 0.14644660940672624}, {"rz", "rz(0.3)", 0.022332655723119}};
    const int shots = 2000;

    for (const auto& g : gates) {
        auto write = [&](const std::string& name, const std::string& body) {
            std::ofstream out(dir + name + ".qasm");
            out << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\n" << body;
        };
        const std::string gate = g.gate;
        write("b1_x", "h q[0];\ns q[0];\ns q[0];\nh q[0];\nmeasure q[0] -> c[0];\n"
                      "h q[1];\n" + gate + " q[1];\nh q[1];\nmeasure q[1] -> c[1];\n"
                      "measure q[2] -> c[2];\n");
        write("b1_bell", "h q[0];\ncx q[0],q[1];\nmeasure q[0] -> c[0];\n"
                         "h q[2];\n" + gate + " q[2];\nh q[2];\nmeasure q[1] -> c[1];\n"
                         "measure q[2] -> c[2];\n");
        for (const auto& r : runners) {
            TEST(std::string("B1: early deterministic measurement (") + g.name + ", " + r.name + ")");
            {
                auto res = r.fn(dir, "b1_x", "MSI_b1", "C_b1", "R_b1", shots, 0, false, -1,
                                4242, 1, false, 20, SvMode::Auto);
                bool ok = true;
                int ones = 0;
                for (const auto& [s, n] : res.histogram) {
                    if (s.size() != 3 || s[0] != '1' || s[2] != '0') ok = false;
                    if (s.size() == 3 && s[1] == '1') ones += n;
                }
                double p = static_cast<double>(ones) / shots;
                double sd = std::sqrt(g.p1 * (1 - g.p1) / shots);
                if (!ok) FAIL("q0 != 1 or q2 != 0 in some shot");
                else if (std::abs(p - g.p1) > 5 * sd + 1e-3) FAIL("P(q1=1) = " << p << ", exact " << g.p1);
                else PASS();
            }
            TEST(std::string("B1: early measurement of a Bell pair (") + g.name + ", " + r.name + ")");
            {
                auto res = r.fn(dir, "b1_bell", "MSI_b1", "C_b1", "R_b1", shots, 0, false, -1,
                                4243, 1, false, 20, SvMode::Auto);
                bool ok = true;
                int ones0 = 0, ones2 = 0;
                for (const auto& [s, n] : res.histogram) {
                    if (s.size() != 3 || s[0] != s[1]) ok = false;
                    if (s.size() == 3 && s[0] == '1') ones0 += n;
                    if (s.size() == 3 && s[2] == '1') ones2 += n;
                }
                double p0 = static_cast<double>(ones0) / shots;
                double p2 = static_cast<double>(ones2) / shots;
                double sd0 = std::sqrt(0.25 / shots);
                double sd2 = std::sqrt(g.p1 * (1 - g.p1) / shots);
                if (!ok) FAIL("q0 != q1 in some shot");
                else if (std::abs(p0 - 0.5) > 5 * sd0) FAIL("P(q0=1) = " << p0);
                else if (std::abs(p2 - g.p1) > 5 * sd2 + 1e-3) FAIL("P(q2=1) = " << p2 << ", exact " << g.p1);
                else PASS();
            }
        }
    }
    std::filesystem::remove_all(dir);
}

// ============================================================
// Main
// ============================================================

int main() {
    std::cout << "=== PBC statistical correctness tests ===" << std::endl;

    // --- Sanity checks ---
    std::cout << "\n--- Sanity checks ---" << std::endl;
    test_chi2_sanity();
    test_exact_toy1_analytical();
    test_exact_toffoli0_analytical();

    // --- Hand-crafted circuits ---
    std::cout << "\n--- Hand-crafted circuits ---" << std::endl;
    test_toy1_statistical();
    test_toy2_statistical();
    test_b1_early_measurements();   // [B1 fix]
    for (int i = 0; i < 8; ++i)
        test_toffoli("Toffoli" + std::to_string(i));

    // --- Random circuits ---
    // Each batch varies qubit count, gate count, and T-gate density.
    // We use 8192 shots for probabilistic circuits to get good statistics.
    // p_threshold = 0.001: ~0.1% false-positive rate per circuit.
    // With ~30 random circuits total, expected false positives < 0.03.

    std::cout << "\n--- Random 2-qubit circuits (shallow, T-light) ---"
              << std::endl;
    run_random_batch("Rand 2q/8g", 5, /*n_qubits=*/2, /*n_gates=*/8,
                     /*t_prob=*/0.15, /*cx_prob=*/0.3,
                     /*shots=*/8192, /*greedy=*/-1, /*seed=*/100001);

    std::cout << "\n--- Random 2-qubit circuits (deep, T-heavy) ---"
              << std::endl;
    run_random_batch("Rand 2q/20g", 5, /*n_qubits=*/2, /*n_gates=*/20,
                     /*t_prob=*/0.3, /*cx_prob=*/0.25,
                     /*shots=*/8192, /*greedy=*/1, /*seed=*/200002);

    std::cout << "\n--- Random 3-qubit circuits ---" << std::endl;
    run_random_batch("Rand 3q/15g", 5, /*n_qubits=*/3, /*n_gates=*/15,
                     /*t_prob=*/0.2, /*cx_prob=*/0.3,
                     /*shots=*/8192, /*greedy=*/1, /*seed=*/300003);

    std::cout << "\n--- Random 3-qubit circuits (deep) ---" << std::endl;
    run_random_batch("Rand 3q/30g", 5, /*n_qubits=*/3, /*n_gates=*/30,
                     /*t_prob=*/0.25, /*cx_prob=*/0.3,
                     /*shots=*/8192, /*greedy=*/1, /*seed=*/400004);

    std::cout << "\n--- Random 4-qubit circuits ---" << std::endl;
    run_random_batch("Rand 4q/20g", 5, /*n_qubits=*/4, /*n_gates=*/20,
                     /*t_prob=*/0.2, /*cx_prob=*/0.3,
                     /*shots=*/8192, /*greedy=*/1, /*seed=*/500005);

    std::cout << "\n--- Random 5-qubit circuits ---" << std::endl;
    run_random_batch("Rand 5q/25g", 5, /*n_qubits=*/5, /*n_gates=*/25,
                     /*t_prob=*/0.15, /*cx_prob=*/0.3,
                     /*shots=*/8192, /*greedy=*/1, /*seed=*/600006);

    // --- More demanding circuits: higher T counts ---
    // These push the PBC to handle more non-Clifford gates.

    std::cout << "\n--- Random 3-qubit circuits (T-heavy, ~12 T) ---"
              << std::endl;
    run_random_batch("Rand 3q/40g T-heavy", 5, /*n_qubits=*/3, /*n_gates=*/40,
                     /*t_prob=*/0.35, /*cx_prob=*/0.2,
                     /*shots=*/4096, /*greedy=*/1, /*seed=*/700007);

    std::cout << "\n--- Random 4-qubit circuits (deep, ~10 T) ---"
              << std::endl;
    run_random_batch("Rand 4q/40g", 5, /*n_qubits=*/4, /*n_gates=*/40,
                     /*t_prob=*/0.25, /*cx_prob=*/0.3,
                     /*shots=*/4096, /*greedy=*/1, /*seed=*/800008);

    std::cout << "\n--- Random 5-qubit circuits (deep, ~12 T) ---"
              << std::endl;
    run_random_batch("Rand 5q/50g", 5, /*n_qubits=*/5, /*n_gates=*/50,
                     /*t_prob=*/0.25, /*cx_prob=*/0.3,
                     /*shots=*/4096, /*greedy=*/1, /*seed=*/900009);

    std::cout << "\n--- Random 3-qubit circuits (very T-heavy, ~14 T) ---"
              << std::endl;
    run_random_batch("Rand 3q/50g vT-heavy", 5, /*n_qubits=*/3, /*n_gates=*/50,
                     /*t_prob=*/0.30, /*cx_prob=*/0.15,
                     /*shots=*/2048, /*greedy=*/1, /*seed=*/1000010);

    std::cout << "\n--- Random 4-qubit circuits (very deep, ~12 T) ---"
              << std::endl;
    run_random_batch("Rand 4q/50g deep", 5, /*n_qubits=*/4, /*n_gates=*/50,
                     /*t_prob=*/0.25, /*cx_prob=*/0.25,
                     /*shots=*/2048, /*greedy=*/1, /*seed=*/1100011);

    // --- Cleanup (skip if failures, so circuits can be inspected) ---
    if (tests_failed == 0)
        cleanup_rand();

    // --- Summary ---
    std::cout << "\n" << tests_passed << "/" << tests_run
              << " tests passed.";
    if (tests_failed > 0)
        std::cout << " (" << tests_failed << " FAILED)";
    std::cout << std::endl;

    return (tests_failed == 0) ? 0 : 1;
}
