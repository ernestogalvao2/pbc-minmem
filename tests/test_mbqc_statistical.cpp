// test_mbqc_statistical.cpp — Statistical correctness test for run_pbc_mbqc.
// [OPT FORK] Part of PBC_cpp_opt.
//
// Mirrors test_pbc_statistical.cpp but drives run_pbc_mbqc (CliffordTableau
// pipeline) instead of run_pbc (circuit-string pipeline).
// Verifies that the MBQC-path compilation produces statistically correct
// output distributions on the same toy and random circuits.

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
static int tests_run    = 0;
static int tests_failed = 0;

#define TEST(name) \
    do { ++tests_run; std::cout << "  " << name << "... " << std::flush; } while (0)

#define PASS() \
    do { ++tests_passed; std::cout << "OK" << std::endl; } while (0)

#define FAIL(msg) \
    do { ++tests_failed; std::cout << "FAIL: " << msg << std::endl; } while (0)

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_mbqc_statistical");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_mbqc_statistical");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_mbqc_statistical");
static const std::string RAND_DIR = "build/pbc_mbqc_stat/";

// ============================================================
// Direct QASM simulator (exact ground truth)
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

static std::pair<int,int> extract_cx(const std::string& line) {
    auto lb1 = line.find('[');
    auto rb1 = line.find(']', lb1);
    int q1 = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1);
    auto rb2 = line.find(']', lb2);
    int q2 = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {q1, q2};
}

static std::pair<int,int> extract_measure(const std::string& line) {
    auto lb1 = line.find('[');
    auto rb1 = line.find(']', lb1);
    int qi = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1);
    auto rb2 = line.find(']', lb2);
    int cj = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {qi, cj};
}

static std::map<std::string,double> simulate_exact(
        const std::string& file_loc, const std::string& file_name) {
    QuCirc qc(file_loc, file_name);
    auto lines = qc.get_circuit_data();

    int q_count = 0;
    for (const auto& line : lines) {
        if (sw(line, "qreg ")) {
            auto lb = line.find('['), rb = line.find(']');
            q_count = std::stoi(line.substr(lb + 1, rb - lb - 1));
            break;
        }
    }

    Statevector sv(q_count);
    std::vector<int> meas_qubits;

    for (const auto& line : lines) {
        if      (sw(line, "h "))                   sv.h(extract_qubit(line));
        else if (sw(line, "t ") && !sw(line,"tdg ")) sv.t(extract_qubit(line));
        else if (sw(line, "tdg "))                 sv.tdg(extract_qubit(line));
        else if (sw(line, "s "))                   sv.s(extract_qubit(line));
        else if (sw(line, "cx ")) {
            auto [c, t] = extract_cx(line);
            sv.cx(c, t);
        }
        else if (sw(line, "x "))                   sv.x(extract_qubit(line));
        else if (sw(line, "measure ")) {
            auto [qi, cj] = extract_measure(line);
            (void)cj;
            meas_qubits.push_back(qi);
        }
    }

    int n_meas = static_cast<int>(meas_qubits.size());
    std::map<std::string,double> probs;
    int dim = 1 << q_count;
    for (int i = 0; i < dim; ++i) {
        double p = std::norm(sv.amps[i]);
        if (p < 1e-15) continue;
        std::string bits(n_meas, '0');
        for (int m = 0; m < n_meas; ++m)
            if (i & (1 << meas_qubits[m])) bits[m] = '1';
        probs[bits] += p;
    }
    return probs;
}

// ============================================================
// Chi-squared goodness-of-fit
// ============================================================

static double lower_gamma_reg(double a, double x) {
    if (x <= 0.0) return 0.0;
    double term = 1.0 / a, sum = term;
    for (int n = 1; n < 300; ++n) {
        term *= x / (a + n);
        sum  += term;
        if (std::abs(term) < 1e-15 * std::abs(sum)) break;
    }
    return std::exp(a * std::log(x) - x - std::lgamma(a) + std::log(sum));
}

static double chi2_pvalue(double chi2_stat, int dof) {
    if (chi2_stat <= 0.0) return 1.0;
    double a = dof / 2.0, x = chi2_stat / 2.0;
    if (x < a + 1.0) {
        return 1.0 - lower_gamma_reg(a, x);
    } else {
        double k    = static_cast<double>(dof);
        double cube = std::cbrt(chi2_stat / k);
        double mu   = 1.0 - 2.0 / (9.0 * k);
        double sig  = std::sqrt(2.0 / (9.0 * k));
        double z    = (cube - mu) / sig;
        return 0.5 * std::erfc(z / std::sqrt(2.0));
    }
}

struct ChiSquaredResult { double chi2; int dof; double p_value; };

static ChiSquaredResult chi_squared_test(
        const std::map<std::string,double>& expected,
        const std::map<std::string,int>&    observed,
        int total_shots) {
    double chi2 = 0.0;
    int bins = 0;
    for (const auto& [outcome, prob] : expected) {
        if (prob < 1e-12) continue;
        double exp_c = prob * total_shots;
        double obs_c = 0.0;
        auto it = observed.find(outcome);
        if (it != observed.end()) obs_c = static_cast<double>(it->second);
        double d = obs_c - exp_c;
        chi2 += d * d / exp_c;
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
    return {chi2, dof, chi2_pvalue(chi2, dof)};
}

// ============================================================
// Random Clifford+T circuit generator
// ============================================================

struct GenCircuitResult { std::string name; int t_count; };

static GenCircuitResult generate_random_circuit(
        const std::string& dir,
        int n_qubits, int n_gates,
        double t_prob, double cx_prob,
        std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qdist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\n"
         << "include \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\n"
         << "creg c[" << n_qubits << "];\n";

    int t_count = 0;
    for (int g = 0; g < n_gates; ++g) {
        if (n_qubits >= 2 && unit(rng) < cx_prob) {
            int ctrl = qdist(rng), tgt = qdist(rng);
            while (tgt == ctrl) tgt = qdist(rng);
            qasm << "cx q[" << ctrl << "],q[" << tgt << "];\n";
        } else {
            int q = qdist(rng);
            double r = unit(rng);
            if (r < t_prob) {
                if (unit(rng) < 0.5) qasm << "t q[" << q << "];\n";
                else                 qasm << "tdg q[" << q << "];\n";
                ++t_count;
            } else if (r < t_prob + (1.0 - t_prob) / 2.0) {
                qasm << "h q[" << q << "];\n";
            } else {
                qasm << "s q[" << q << "];\n";
            }
        }
    }
    if (t_count == 0) {
        int q = qdist(rng);
        qasm << "h q[" << q << "];\n"
             << "t q[" << q << "];\n"
             << "h q[" << q << "];\n";
        t_count = 1;
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::string name = "mbqc_" + std::to_string(n_qubits) + "q_" +
                       std::to_string(n_gates) + "g_" + std::to_string(rng());
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
    return {name, t_count};
}

// ============================================================
// Cleanup helpers
// ============================================================

static void cleanup(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::remove_all(dir + "output");
    fs::remove(dir + "MSI_mstat.qasm");
}

static void cleanup_rand() { std::filesystem::remove_all(RAND_DIR); }

// ============================================================
// MBQC vs exact comparison
// ============================================================

static bool compare_mbqc_vs_exact(
        const std::string& dir,
        const std::string& name,
        int shots,
        int greedy_order,
        unsigned seed,
        double p_threshold = 0.001) {

    auto exact = simulate_exact(dir, name);
    bool deterministic = (exact.size() == 1 &&
                          std::abs(exact.begin()->second - 1.0) < 1e-10);

    auto result = run_pbc_mbqc(dir, name,
                               "MSI_mstat", "C_mstat", "R_mstat",
                               shots, 0, /*dummy=*/false,
                               greedy_order, seed, /*num_threads=*/1);
    cleanup(dir);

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
    std::cout << "(χ²=" << chi2.chi2
              << ", dof=" << chi2.dof
              << ", p=" << chi2.p_value << ") ";
    return chi2.p_value > p_threshold;
}

// ============================================================
// Hand-crafted circuit tests
// ============================================================

void test_toy1_mbqc() {
    TEST("Toy1 MBQC vs exact: chi-squared");
    bool ok = compare_mbqc_vs_exact(TOY1_DIR, "Toy1-input", 8192, -1, 314159);
    if (ok) PASS(); else FAIL("chi-squared test failed");
}

void test_toy2_mbqc() {
    TEST("Toy2 MBQC vs exact: chi-squared");
    bool ok = compare_mbqc_vs_exact(TOY2_DIR, "Toy2-input", 8192, 1, 271828);
    if (ok) PASS(); else FAIL("chi-squared test failed");
}

void test_toffoli_mbqc(const std::string& name) {
    TEST(name + " MBQC vs exact");
    bool ok = compare_mbqc_vs_exact(TOY3_DIR, name, 256, 1, 42);
    if (ok) PASS(); else FAIL("deterministic mismatch");
}

// ============================================================
// Random circuit batch runner
// ============================================================

struct BatchSummary { int failures; int min_t, max_t; double avg_t; };

static BatchSummary run_random_batch_mbqc(
        const std::string& label,
        int n_circuits,
        int n_qubits, int n_gates,
        double t_prob, double cx_prob,
        int shots, int greedy_order,
        unsigned master_seed) {

    std::mt19937 rng(master_seed);
    BatchSummary summary{0, 9999, 0, 0.0};

    for (int i = 0; i < n_circuits; ++i) {
        auto [name, t_count] = generate_random_circuit(
            RAND_DIR, n_qubits, n_gates, t_prob, cx_prob, rng);

        summary.min_t  = std::min(summary.min_t, t_count);
        summary.max_t  = std::max(summary.max_t, t_count);
        summary.avg_t += t_count;

        std::string test_name = label + " #" + std::to_string(i + 1) +
                                " (t=" + std::to_string(t_count) + ")";
        TEST(test_name);

        unsigned pbc_seed = rng();
        bool ok = compare_mbqc_vs_exact(
            RAND_DIR, name, shots, greedy_order, pbc_seed);

        if (ok) {
            std::filesystem::remove(RAND_DIR + name + ".qasm");
            PASS();
        } else {
            std::cerr << "\n    Circuit: " << RAND_DIR + name + ".qasm\n";
            // Print exact vs MBQC distributions for diagnosis.
            auto exact = simulate_exact(RAND_DIR, name);
            auto mbqc  = run_pbc_mbqc(RAND_DIR, name,
                                       "MSI_dbg_m", "C_dbg_m", "R_dbg_m",
                                       shots, 0, false, greedy_order,
                                       pbc_seed, 1);
            cleanup(RAND_DIR);
            std::cerr << "    Exact vs MBQC (shots=" << shots << "):\n";
            std::set<std::string> all_keys;
            for (const auto& [k, v] : exact)         all_keys.insert(k);
            for (const auto& [k, v] : mbqc.histogram) all_keys.insert(k);
            for (const auto& key : all_keys) {
                double ep = exact.count(key)          ? exact.at(key)       : 0.0;
                int    oc = mbqc.histogram.count(key) ? mbqc.histogram.at(key) : 0;
                double op = static_cast<double>(oc) / shots;
                std::cerr << "      " << key
                          << "  exact=" << ep
                          << "  mbqc=" << op;
                if (std::abs(ep - op) > 0.03) std::cerr << "  ***";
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
// Main
// ============================================================

int main() {
    std::cout << "=== MBQC statistical correctness tests ===" << std::endl;

    // --- Hand-crafted circuits ---
    std::cout << "\n--- Hand-crafted circuits ---" << std::endl;
    test_toy1_mbqc();
    test_toy2_mbqc();
    for (int i = 0; i < 8; ++i)
        test_toffoli_mbqc("Toffoli" + std::to_string(i));

    // --- Random circuits (matching batches from test_pbc_statistical.cpp) ---
    std::cout << "\n--- Random 2-qubit circuits (shallow, T-light) ---"
              << std::endl;
    run_random_batch_mbqc("Rand 2q/8g", 5, 2, 8, 0.15, 0.3,
                          8192, -1, 110001);

    std::cout << "\n--- Random 2-qubit circuits (deep, T-heavy) ---"
              << std::endl;
    run_random_batch_mbqc("Rand 2q/20g", 5, 2, 20, 0.3, 0.25,
                          8192, 1, 220002);

    std::cout << "\n--- Random 3-qubit circuits ---" << std::endl;
    run_random_batch_mbqc("Rand 3q/15g", 5, 3, 15, 0.2, 0.3,
                          8192, 1, 330003);

    std::cout << "\n--- Random 3-qubit circuits (deep) ---" << std::endl;
    run_random_batch_mbqc("Rand 3q/30g", 5, 3, 30, 0.25, 0.3,
                          8192, 1, 440004);

    std::cout << "\n--- Random 4-qubit circuits ---" << std::endl;
    run_random_batch_mbqc("Rand 4q/20g", 5, 4, 20, 0.2, 0.3,
                          8192, 1, 550005);

    std::cout << "\n--- Random 5-qubit circuits ---" << std::endl;
    run_random_batch_mbqc("Rand 5q/25g", 5, 5, 25, 0.15, 0.3,
                          8192, 1, 660006);

    std::cout << "\n--- Random 3-qubit circuits (T-heavy, ~12 T) ---"
              << std::endl;
    run_random_batch_mbqc("Rand 3q/40g T-heavy", 5, 3, 40, 0.35, 0.2,
                          4096, 1, 770007);

    std::cout << "\n--- Random 4-qubit circuits (deep, ~10 T) ---"
              << std::endl;
    run_random_batch_mbqc("Rand 4q/40g", 5, 4, 40, 0.25, 0.3,
                          4096, 1, 880008);

    std::cout << "\n--- Random 5-qubit circuits (deep, ~12 T) ---"
              << std::endl;
    run_random_batch_mbqc("Rand 5q/50g", 5, 5, 50, 0.25, 0.3,
                          4096, 1, 990009);

    if (tests_failed == 0) cleanup_rand();

    std::cout << "\n" << tests_passed << "/" << tests_run
              << " tests passed.";
    if (tests_failed > 0)
        std::cout << " (" << tests_failed << " FAILED)";
    std::cout << std::endl;

    return (tests_failed == 0) ? 0 : 1;
}
