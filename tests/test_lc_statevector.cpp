// test_lc_statevector.cpp — Test whether the LC pipeline gives correct
// outcomes in statevector mode (dummy=false).
//
// Compares run_lc_o1(dummy=false) against exact statevector simulation.
// If the chi-squared test passes, the LC pipeline IS a valid simulation
// pipeline, not just a weight analysis tool.
//
// Usage: make test_lc_sv && ./build/test_lc_sv

#include "../src/lc_optimizer.h"
#include "../src/graph_pbc.h"
#include "../src/graph_state.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/statevector.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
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

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_lc_statevector");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_lc_statevector");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_lc_statevector");
static const std::string RAND_DIR = "build/pbc_lc_sv_test/";

// ── Helpers from test_mbqc_statistical ───────────────────────────────────────

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

static int extract_qubit(const std::string& line) {
    auto lb = line.find('['), rb = line.find(']');
    return std::stoi(line.substr(lb + 1, rb - lb - 1));
}

static std::pair<int,int> extract_cx(const std::string& line) {
    auto lb1 = line.find('['), rb1 = line.find(']');
    int c = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1), rb2 = line.find(']', lb2);
    int t = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {c, t};
}

static std::pair<int,int> extract_measure(const std::string& line) {
    auto lb1 = line.find('['), rb1 = line.find(']');
    int qi = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1), rb2 = line.find(']', lb2);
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
        if      (sw(line, "h "))                      sv.h(extract_qubit(line));
        else if (sw(line, "t ") && !sw(line, "tdg ")) sv.t(extract_qubit(line));
        else if (sw(line, "tdg "))                    sv.tdg(extract_qubit(line));
        else if (sw(line, "s "))                      sv.s(extract_qubit(line));
        else if (sw(line, "cx ")) {
            auto [c, t] = extract_cx(line);
            sv.cx(c, t);
        }
        else if (sw(line, "x "))                      sv.x(extract_qubit(line));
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

// ── Chi-squared ──────────────────────────────────────────────────────────────

static double lower_gamma_reg(double a, double x) {
    if (x <= 0.0) return 0.0;
    double term = 1.0 / a, sum = term;
    for (int n = 1; n < 300; ++n) {
        term *= x / (a + n);
        sum  += term;
        if (std::abs(term) < 1e-15 * std::abs(sum)) break;
    }
    return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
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
    // Check for observed outcomes not in expected.
    for (const auto& [outcome, count] : observed) {
        if (expected.find(outcome) == expected.end() ||
            expected.at(outcome) < 1e-12) {
            chi2 += count;
            ++bins;
        }
    }
    int dof = std::max(bins - 1, 1);
    double p = 1.0 - lower_gamma_reg(dof / 2.0, chi2 / 2.0);
    return {chi2, dof, p};
}

// ── Random circuit generator ─────────────────────────────────────────────────

static void generate_random_circuit(
        const std::string& dir, const std::string& name,
        int n_qubits, int n_gates,
        double t_prob, double cx_prob,
        std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qdist(0, n_qubits - 1);

    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
         << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";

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
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";

    std::filesystem::create_directories(dir);
    std::ofstream(dir + name + ".qasm") << qasm.str();
}

// ── Test: LC statevector vs exact ────────────────────────────────────────────

static bool compare_lc_vs_exact(
        const std::string& dir,
        const std::string& name,
        int shots,
        int greedy_order,
        unsigned seed,
        double p_threshold = 0.001) {

    auto exact = simulate_exact(dir, name);
    bool deterministic = (exact.size() == 1 &&
                          std::abs(exact.begin()->second - 1.0) < 1e-10);

    QuCirc qc(dir, name);
    MsiResult msi = qc.msi_circuit("", "");
    if (msi.t_count == 0) {
        std::cout << "(t=0, skip) ";
        return true;
    }

    LcResult lc = run_lc_o1(msi, shots, /*dummy=*/false, greedy_order, seed);

    if (deterministic) {
        std::string expected = exact.begin()->first;
        if (lc.o1.pbc.histogram.size() != 1 ||
            lc.o1.pbc.histogram.count(expected) != 1 ||
            lc.o1.pbc.histogram.at(expected) != shots) {
            std::cout << "(deterministic: expected=" << expected << ", got={";
            for (const auto& [k, v] : lc.o1.pbc.histogram)
                std::cout << k << ":" << v << " ";
            std::cout << "}) ";
            return false;
        }
        std::cout << "(det, t=" << msi.t_count
                  << ", lc=" << lc.lc_steps
                  << ", w=" << std::fixed << std::setprecision(2)
                  << lc.o1.avg_magic_weight << ") ";
        return true;
    }

    auto chi2 = chi_squared_test(exact, lc.o1.pbc.histogram, shots);
    std::cout << "(t=" << msi.t_count
              << ", lc=" << lc.lc_steps
              << ", w=" << std::fixed << std::setprecision(2)
              << lc.o1.avg_magic_weight
              << ", χ²=" << std::setprecision(1) << chi2.chi2
              << ", p=" << std::setprecision(3) << chi2.p_value << ") ";
    return chi2.p_value > p_threshold;
}

// ── Tests ────────────────────────────────────────────────────────────────────

static void test_named_circuits() {
    TEST("LC statevector: Toy1");
    if (compare_lc_vs_exact(TOY1_DIR, "Toy1-input", 8192, -1, 42))
        PASS(); else FAIL("chi-squared");

    TEST("LC statevector: Toy2");
    if (compare_lc_vs_exact(TOY2_DIR, "Toy2-input", 8192, 1, 42))
        PASS(); else FAIL("chi-squared");

    TEST("LC statevector: Toffoli0");
    if (compare_lc_vs_exact(TOY3_DIR, "Toffoli0", 8192, 1, 42))
        PASS(); else FAIL("chi-squared");
}

static void test_random_circuits(std::mt19937& rng) {
    std::filesystem::create_directories(RAND_DIR);

    struct Cfg { int nq, ng; double tp, cp; std::string label; };
    std::vector<Cfg> cfgs = {
        {2, 10, 0.3, 0.3, "2q/10g"},
        {2, 15, 0.4, 0.3, "2q/15g"},
        {3, 15, 0.3, 0.3, "3q/15g"},
        {3, 20, 0.4, 0.3, "3q/20g"},
        {3, 25, 0.5, 0.2, "3q/25g T-heavy"},
        {4, 20, 0.3, 0.3, "4q/20g"},
        {4, 30, 0.4, 0.3, "4q/30g"},
        {4, 35, 0.5, 0.2, "4q/35g T-heavy"},
        {5, 25, 0.3, 0.3, "5q/25g"},
        {5, 35, 0.4, 0.3, "5q/35g"},
    };

    for (auto& cfg : cfgs) {
        std::string name = "lcsv_" + std::to_string(cfg.nq) + "_" +
                           std::to_string(cfg.ng) + "_" + std::to_string(rng());
        TEST("LC statevector: " + cfg.label);
        generate_random_circuit(RAND_DIR, name, cfg.nq, cfg.ng,
                                cfg.tp, cfg.cp, rng);
        if (compare_lc_vs_exact(RAND_DIR, name, 8192, 1, 42))
            PASS();
        else
            FAIL("chi-squared");
    }
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::mt19937 rng(20250419);

    std::cout << "\n1. Named circuits (LC statevector vs exact)\n"
              << "============================================\n";
    test_named_circuits();

    std::cout << "\n2. Random circuits (LC statevector vs exact)\n"
              << "=============================================\n";
    test_random_circuits(rng);

    // Cleanup.
    std::filesystem::remove_all(RAND_DIR);

    std::cout << "\n========================================\n"
              << tests_passed << "/" << tests_run << " tests passed";
    if (tests_failed > 0)
        std::cout << ", " << tests_failed << " FAILED";
    std::cout << "\n";

    return (tests_failed > 0) ? 1 : 0;
}
