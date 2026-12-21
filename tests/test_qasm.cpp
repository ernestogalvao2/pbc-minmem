// test_qasm.cpp — unit tests for QuCirc (QASM parser + MSI transform).
// Uses ToyExample1, ToyExample2, and Toffoli0 as ground truth.

#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static int tests_passed = 0;
static int tests_run = 0;

#define TEST(name) \
    do { \
        ++tests_run; \
        std::cout << "  " << name << "... "; \
    } while (0)

#define PASS() \
    do { \
        ++tests_passed; \
        std::cout << "OK" << std::endl; \
    } while (0)

// Path to the Python toy examples (read-only).
static const std::string TOY1_DIR =
    isolated_dir("circuits/ToyExample1/", "test_qasm");
static const std::string TOY2_DIR =
    isolated_dir("circuits/ToyExample2/", "test_qasm");
static const std::string TOY3_DIR =
    isolated_dir("circuits/ToyExample3/", "test_qasm");

// ---------- Helper: write a temp QASM file ----------
static std::string write_temp(const std::string& name,
                              const std::string& content) {
    std::string path = "build/test_dirs/test_qasm/" + name;
    std::ofstream out(path);
    out << content;
    return path;
}

// Remove trailing newline for comparison.
static std::string strip(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
        s.pop_back();
    return s;
}

// ---------- Tests: get_circuit_data ----------

void test_get_circuit_data_basic() {
    TEST("get_circuit_data removes blanks and comments");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    auto lines = qc.get_circuit_data();
    // Should have 8 non-blank, non-comment lines
    assert(lines.size() == 8);
    assert(lines[0].find("OPENQASM") != std::string::npos);
    assert(lines[7].find("measure") != std::string::npos);
    PASS();
}

void test_get_circuit_data_with_comments() {
    TEST("get_circuit_data skips // comments and blank lines");
    write_temp("test_comments.qasm",
        "OPENQASM 2.0;\n"
        "// this is a comment\n"
        "\n"
        "include \"qelib1.inc\";\n"
        "qreg q[1];\n"
        "creg c[1];\n"
        "// another comment\n"
        "\n"
        "t q[0];\n"
        "measure q[0] -> c[0];\n");
    QuCirc qc("build/test_dirs/test_qasm/", "test_comments");
    auto lines = qc.get_circuit_data();
    assert(lines.size() == 6);
    PASS();
}

// ---------- Tests: verify_input_circuit ----------

void test_verify_toy1() {
    TEST("verify_input_circuit Toy1: q_count=1, t_count=1, mmt=1");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    auto result = qc.verify_input_circuit();
    assert(result.q_count == 1);
    assert(result.t_count == 1);
    assert(result.mmt_count == 1);
    // Check register renaming: should contain q_stab, not q666
    for (const auto& line : result.circuit_list) {
        assert(line.find("q666") == std::string::npos);
    }
    PASS();
}

void test_verify_toy2() {
    TEST("verify_input_circuit Toy2: q_count=2, t_count=2, mmt=2");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    auto result = qc.verify_input_circuit();
    assert(result.q_count == 2);
    assert(result.t_count == 2);
    assert(result.mmt_count == 2);
    // Check register renaming: should contain q_stab, not qr
    for (const auto& line : result.circuit_list) {
        if (line.find("qreg") != std::string::npos || line.find("creg") != std::string::npos)
            continue;  // register declarations still say "qreg q_stab[...]"
        assert(line.find("qr[") == std::string::npos);
        assert(line.find("cr[") == std::string::npos);
    }
    PASS();
}

void test_verify_toffoli0() {
    TEST("verify_input_circuit Toffoli0: q_count=3, t_count=7, mmt=3");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    auto result = qc.verify_input_circuit();
    assert(result.q_count == 3);
    assert(result.t_count == 7);
    assert(result.mmt_count == 3);
    PASS();
}

// ---------- Tests: error paths ----------

void test_error_stabilizer() {
    TEST("verify rejects stabilizer circuit (no T gates)");
    write_temp("test_stab.qasm",
        "OPENQASM 2.0;\n"
        "include \"qelib1.inc\";\n"
        "qreg q[1];\n"
        "creg c[1];\n"
        "h q[0];\n"
        "measure q[0] -> c[0];\n");
    QuCirc qc("build/test_dirs/test_qasm/", "test_stab");
    bool caught = false;
    try { qc.verify_input_circuit(); }
    catch (const StabilizerInputError&) { caught = true; }
    assert(caught);
    PASS();
}

void test_error_no_measurement() {
    TEST("verify rejects circuit with no measurements");
    write_temp("test_nommt.qasm",
        "OPENQASM 2.0;\n"
        "include \"qelib1.inc\";\n"
        "qreg q[1];\n"
        "creg c[1];\n"
        "t q[0];\n");
    QuCirc qc("build/test_dirs/test_qasm/", "test_nommt");
    bool caught = false;
    try { qc.verify_input_circuit(); }
    catch (const MeasurementInputError&) { caught = true; }
    assert(caught);
    PASS();
}

void test_error_bad_gate() {
    TEST("verify rejects circuit with non-Clifford+T gate");
    write_temp("test_badgate.qasm",
        "OPENQASM 2.0;\n"
        "include \"qelib1.inc\";\n"
        "qreg q[1];\n"
        "creg c[1];\n"
        "rx(0.5) q[0];\n"
        "t q[0];\n"
        "measure q[0] -> c[0];\n");
    QuCirc qc("build/test_dirs/test_qasm/", "test_badgate");
    bool caught = false;
    try { qc.verify_input_circuit(); }
    catch (const NonCliffordTGenInputError&) { caught = true; }
    assert(caught);
    PASS();
}

void test_error_two_qregs() {
    TEST("verify rejects circuit with two qregs");
    write_temp("test_2qreg.qasm",
        "OPENQASM 2.0;\n"
        "include \"qelib1.inc\";\n"
        "qreg q[1];\n"
        "qreg r[1];\n"
        "creg c[1];\n"
        "t q[0];\n"
        "measure q[0] -> c[0];\n");
    QuCirc qc("build/test_dirs/test_qasm/", "test_2qreg");
    bool caught = false;
    try { qc.verify_input_circuit(); }
    catch (const RegisterInputError&) { caught = true; }
    assert(caught);
    PASS();
}

// ---------- Tests: msi_circuit ----------

// Read expected MSI output from the Python-generated file.
static std::vector<std::string> read_expected(const std::string& path) {
    std::ifstream in(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        line += '\n';
        lines.push_back(line);
    }
    return lines;
}

void test_msi_toy1() {
    TEST("msi_circuit Toy1 matches Python output");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    auto result = qc.msi_circuit("", "");

    assert(result.q_count == 1);
    assert(result.t_count == 1);
    assert(result.cx_count == 0);
    assert(result.hs_count == 2);  // two H gates
    assert(result.nr_mmts == 2);   // 1 original + 1 from T gadget

    auto expected = read_expected(TOY1_DIR + "MSI.qasm");
    assert(result.circuit_list.size() == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        assert(strip(result.circuit_list[i]) == strip(expected[i]));
    }
    PASS();
}

void test_msi_toy2() {
    TEST("msi_circuit Toy2 (T-optimized: t qr[1] before measure removed)");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    auto result = qc.msi_circuit("", "");

    assert(result.q_count == 2);
    assert(result.t_count == 1);   // was 2; T on q[1] removed (before measure)
    assert(result.cx_count == 1);
    assert(result.hs_count == 2);  // two H gates
    assert(result.nr_mmts == 3);   // 2 original + 1 from T gadget (was 4)
    PASS();
}

void test_msi_toffoli0() {
    TEST("msi_circuit Toffoli0 (T-optimized: t qr[0] before measure removed)");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    auto result = qc.msi_circuit("", "");

    assert(result.q_count == 3);
    assert(result.t_count == 6);   // was 7; T on q[0] removed (commutes through CX-control to measure)
    assert(result.cx_count == 6);
    // hs_count changes: original 11 (2h + 9s), minus 3s from the removed Tdg on q[1]
    // Actually the S gates are separate lines that stay; only T/Tdg are removed.
    // The optimizer only removes T gates, S gates remain untouched.
    assert(result.hs_count == 11);
    assert(result.nr_mmts == 9);   // 3 original + 6 from T gadgets (was 10)
    PASS();
}

void test_msi_writes_file() {
    TEST("msi_circuit writes output QASM file");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    qc.msi_circuit("build/test_dirs/test_qasm/", "test_msi_output");

    std::ifstream in("build/test_dirs/test_qasm/test_msi_output.qasm");
    assert(in.is_open());
    std::string content((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
    assert(content.find("q_magic") != std::string::npos);
    assert(content.find("c_magic") != std::string::npos);
    std::remove("build/test_dirs/test_qasm/test_msi_output.qasm");
    PASS();
}

// ---------- [B1 fix, 2026-12-02] early computational measurements ----------

static const std::string B1_DIR = "build/b1_tmp/";

static void b1_write(const std::string& name, const std::string& body) {
    std::filesystem::create_directories(B1_DIR);
    std::ofstream out(B1_DIR + name + ".qasm");
    out << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\n" << body;
}

void test_b1_hoist() {
    TEST("B1: measurement followed by gates on other qubits moves after the last gate");
    b1_write("b1_early", "h q[0];\nmeasure q[0] -> c[0];\nh q[1];\nt q[1];\nh q[1];\n"
                         "measure q[1] -> c[1];\n");
    b1_write("b1_late", "h q[0];\nh q[1];\nt q[1];\nh q[1];\nmeasure q[0] -> c[0];\n"
                        "measure q[1] -> c[1];\n");
    auto a = QuCirc(B1_DIR, "b1_early").verify_input_circuit().circuit_list;
    auto b = QuCirc(B1_DIR, "b1_late").verify_input_circuit().circuit_list;
    assert(a == b);
    assert(strip(a[a.size() - 2]) == "measure q_stab[0] -> c_stab[0];");
    assert(strip(a[a.size() - 1]) == "measure q_stab[1] -> c_stab[1];");
    PASS();
}

void test_b1_unchanged() {
    TEST("B1: measurements after the last gate are not reordered (barrier kept)");
    b1_write("b1_tail", "h q[0];\nt q[0];\nh q[0];\nmeasure q[0] -> c[0];\n"
                        "barrier q[0],q[1];\nmeasure q[1] -> c[1];\n");
    auto a = QuCirc(B1_DIR, "b1_tail").verify_input_circuit().circuit_list;
    size_t n = a.size();
    assert(strip(a[n - 3]) == "measure q_stab[0] -> c_stab[0];");
    assert(strip(a[n - 2]) == "barrier q_stab[0],q_stab[1];");
    assert(strip(a[n - 1]) == "measure q_stab[1] -> c_stab[1];");
    PASS();
}

void test_b1_mid_circuit_rejected() {
    TEST("B1: gate on an already measured qubit throws MidCircuitMeasurementError");
    b1_write("b1_mid", "h q[0];\nmeasure q[0] -> c[0];\nt q[0];\nh q[0];\n"
                       "measure q[0] -> c[1];\n");
    bool threw = false;
    try {
        QuCirc(B1_DIR, "b1_mid").verify_input_circuit();
    } catch (const MidCircuitMeasurementError&) {
        threw = true;
    }
    assert(threw);
    b1_write("b1_mid_t2", "h q[0];\nmeasure q[0] -> c[0];\nt q[0];\nh q[0];\nt q[0];\n");
    threw = false;
    try {
        QuCircT2(B1_DIR, "b1_mid_t2", 1).verify_input_circuit();
    } catch (const MidCircuitMeasurementError&) {
        threw = true;
    }
    assert(threw);
    PASS();
}

void test_b1_hoist_t2() {
    TEST("B1: QuCircT2 moves an early single measurement after the last gate");
    b1_write("b1_t2_early", "h q[0];\nmeasure q[0] -> c[0];\nh q[1];\nt q[1];\nh q[1];\n"
                            "t q[1];\nh q[1];\n");
    b1_write("b1_t2_late", "h q[0];\nh q[1];\nt q[1];\nh q[1];\nt q[1];\nh q[1];\n"
                           "measure q[0] -> c[0];\n");
    auto a = QuCircT2(B1_DIR, "b1_t2_early", 1).verify_input_circuit().circuit_list;
    auto b = QuCircT2(B1_DIR, "b1_t2_late", 1).verify_input_circuit().circuit_list;
    assert(a == b);
    std::filesystem::remove_all(B1_DIR);
    PASS();
}

// ---------- Main ----------

int main() {
    std::cout << "=== QuCirc / QASM parser tests ===" << std::endl;

    // get_circuit_data
    test_get_circuit_data_basic();
    test_get_circuit_data_with_comments();

    // verify_input_circuit
    test_verify_toy1();
    test_verify_toy2();
    test_verify_toffoli0();

    // error paths
    test_error_stabilizer();
    test_error_no_measurement();
    test_error_bad_gate();
    test_error_two_qregs();

    // msi_circuit
    test_msi_toy1();
    test_msi_toy2();
    test_msi_toffoli0();
    test_msi_writes_file();

    // [B1 fix] early computational measurements
    test_b1_hoist();
    test_b1_unchanged();
    test_b1_mid_circuit_rejected();
    test_b1_hoist_t2();

    std::cout << "\n" << tests_passed << "/" << tests_run
              << " tests passed." << std::endl;
    return (tests_passed == tests_run) ? 0 : 1;
}
