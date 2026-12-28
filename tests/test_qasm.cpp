// test_qasm.cpp — unit tests for QuCirc (QASM parser + MSI transform).
// Uses ToyExample1, ToyExample2, and Toffoli0 as ground truth.

#include "../src/qasm_parser.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cmath>
#include <complex>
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
    TEST("verify rejects circuit with unsupported gate");
    write_temp("test_badgate.qasm",
        "OPENQASM 2.0;\n"
        "include \"qelib1.inc\";\n"
        "qreg q[1];\n"
        "creg c[1];\n"
        "unknown_gate(0.5) q[0];\n"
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

// ---------- Tests: expanded qelib1.inc gates & rpauli ----------

namespace {
using Cpx = std::complex<double>;
constexpr double kPi = 3.14159265358979323846;

static std::vector<Cpx> apply_1q(const std::vector<Cpx>& st, int n, int q,
                                 Cpx u00, Cpx u01, Cpx u10, Cpx u11) {
    std::vector<Cpx> out = st;
    const size_t dim = size_t{1} << n;
    const size_t bit = size_t{1} << q;
    for (size_t i = 0; i < dim; ++i) {
        if (i & bit) continue;
        const size_t j = i | bit;
        Cpx a = st[i], b = st[j];
        out[i] = u00 * a + u01 * b;
        out[j] = u10 * a + u11 * b;
    }
    return out;
}

static std::vector<Cpx> apply_cx(const std::vector<Cpx>& st, int n, int c, int t) {
    std::vector<Cpx> out = st;
    const size_t dim = size_t{1} << n;
    const size_t cbit = size_t{1} << c;
    const size_t tbit = size_t{1} << t;
    for (size_t i = 0; i < dim; ++i) {
        if ((i & cbit) && !(i & tbit)) std::swap(out[i], out[i | tbit]);
    }
    return out;
}

static std::vector<Cpx> eval_lowered_circuit(const std::vector<std::string>& lines, int n) {
    std::vector<Cpx> st(size_t{1} << n, Cpx(0.0, 0.0));
    st[0] = Cpx(1.0, 0.0);
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    auto parse_q = [](const std::string& tok) {
        auto lb = tok.find('['), rb = tok.find(']');
        return std::stoi(tok.substr(lb + 1, rb - lb - 1));
    };
    for (const auto& raw : lines) {
        if (raw.rfind("OPENQASM", 0) == 0 || raw.rfind("include", 0) == 0 ||
            raw.rfind("qreg", 0) == 0 || raw.rfind("creg", 0) == 0 ||
            raw.rfind("measure", 0) == 0 || raw.rfind("barrier", 0) == 0)
            continue;
        auto sp = raw.find(' ');
        auto semi = raw.find(';');
        std::string op = raw.substr(0, sp);
        std::string args = raw.substr(sp + 1, semi - sp - 1);
        if (op == "h") {
            st = apply_1q(st, n, parse_q(args), inv_s2, inv_s2, inv_s2, -inv_s2);
        } else if (op == "s") {
            st = apply_1q(st, n, parse_q(args), 1.0, 0.0, 0.0, Cpx(0.0, 1.0));
        } else if (op == "t") {
            st = apply_1q(st, n, parse_q(args), 1.0, 0.0, 0.0, std::exp(Cpx(0.0, kPi / 4.0)));
        } else if (op == "tdg") {
            st = apply_1q(st, n, parse_q(args), 1.0, 0.0, 0.0, std::exp(Cpx(0.0, -kPi / 4.0)));
        } else if (op == "cx") {
            auto cm = args.find(',');
            st = apply_cx(st, n, parse_q(args.substr(0, cm)), parse_q(args.substr(cm + 1)));
        } else if (op.rfind("rz(", 0) == 0) {
            auto rp = op.find(')');
            double th = std::stod(op.substr(3, rp - 3));
            st = apply_1q(st, n, parse_q(args), 1.0, 0.0, 0.0, std::exp(Cpx(0.0, th)));
        } else {
            assert(false && "unexpected lowered gate in eval_lowered_circuit");
        }
    }
    return st;
}

static double state_tvd(const std::vector<Cpx>& a, const std::vector<Cpx>& b) {
    assert(a.size() == b.size());
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::abs(std::norm(a[i]) - std::norm(b[i]));
    return 0.5 * s;
}

static std::vector<Cpx> apply_pauli_rot(const std::vector<Cpx>& st, int n,
                                        double theta, const std::string& pstr,
                                        const std::vector<int>& qs) {
    const size_t dim = size_t{1} << n;
    std::vector<Cpx> p_st(dim, Cpx(0.0, 0.0));
    for (size_t i = 0; i < dim; ++i) {
        size_t j = i;
        Cpx coeff = st[i];
        for (size_t k = 0; k < pstr.size(); ++k) {
            const char c = pstr[k];
            const size_t bit = size_t{1} << qs[k];
            const bool one = (i & bit) != 0;
            if (c == 'X') {
                j ^= bit;
            } else if (c == 'Y') {
                j ^= bit;
                coeff *= one ? Cpx(0.0, -1.0) : Cpx(0.0, 1.0);
            } else if (c == 'Z') {
                if (one) coeff = -coeff;
            }
        }
        p_st[j] += coeff;
    }
    const double ca = std::cos(theta / 2.0);
    const Cpx sa(0.0, -std::sin(theta / 2.0));
    std::vector<Cpx> out(dim);
    for (size_t i = 0; i < dim; ++i) out[i] = ca * st[i] + sa * p_st[i];
    return out;
}
}  // namespace

void test_qelib1_extended_gates_exact() {
    TEST("qelib1 extended gates (id, y, sx, sxdg, cy, swap, rx, ry, u2, u3, u, rzz, rxx, ryy) exact");
    const std::string qasm =
        "OPENQASM 2.0;\n"
        "include \"qelib1.inc\";\n"
        "qreg q[3];\n"
        "creg c[3];\n"
        "h q[0];\n"
        "t q[0];\n"
        "id q[1];\n"
        "y q[0];\n"
        "sx q[1];\n"
        "sxdg q[2];\n"
        "cy q[0], q[1];\n"
        "swap q[1], q[2];\n"
        "rx(0.7) q[0];\n"
        "ry(-1.1) q[1];\n"
        "u2(0.4, -0.9) q[2];\n"
        "u3(0.8, 1.2, -0.5) q[0];\n"
        "u(0.3, -0.6, 1.4) q[1];\n"
        "rzz(0.9) q[0], q[1];\n"
        "rxx(-0.65) q[1], q[2];\n"
        "ryy(1.25) q[0], q[2];\n"
        "h q[0];\n"
        "measure q[0] -> c[0];\n"
        "measure q[1] -> c[1];\n"
        "measure q[2] -> c[2];\n";

    auto vr = QuCirc::from_text(qasm).verify_input_circuit();
    assert(vr.q_count == 3);
    assert(vr.mmt_count == 3);
    assert(vr.n_rot > 0);
    auto got = eval_lowered_circuit(vr.circuit_list, 3);

    // Direct reference statevector using exact textbook matrices.
    std::vector<Cpx> ref(8, Cpx(0.0, 0.0));
    ref[0] = 1.0;
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    auto u3_apply = [&](int q, double th, double ph, double la) {
        const double ct = std::cos(th / 2.0), st = std::sin(th / 2.0);
        ref = apply_1q(ref, 3, q,
                       Cpx(ct, 0.0), -std::exp(Cpx(0.0, la)) * st,
                       std::exp(Cpx(0.0, ph)) * st, std::exp(Cpx(0.0, ph + la)) * ct);
    };
    ref = apply_1q(ref, 3, 0, inv_s2, inv_s2, inv_s2, -inv_s2);                  // h q[0]
    ref = apply_1q(ref, 3, 0, 1.0, 0.0, 0.0, std::exp(Cpx(0.0, kPi / 4.0)));     // t q[0]
    ref = apply_1q(ref, 3, 0, 0.0, Cpx(0.0, -1.0), Cpx(0.0, 1.0), 0.0);          // y q[0]
    ref = apply_1q(ref, 3, 1, Cpx(0.5, 0.5), Cpx(0.5, -0.5), Cpx(0.5, -0.5), Cpx(0.5, 0.5));   // sx q[1]
    ref = apply_1q(ref, 3, 2, Cpx(0.5, -0.5), Cpx(0.5, 0.5), Cpx(0.5, 0.5), Cpx(0.5, -0.5));   // sxdg q[2]
    // cy q[0], q[1]
    {
        std::vector<Cpx> next = ref;
        for (size_t i = 0; i < 8; ++i) {
            if ((i & 1u) && !(i & 2u)) {
                Cpx a = ref[i], b = ref[i | 2u];
                next[i] = Cpx(0.0, -1.0) * b;
                next[i | 2u] = Cpx(0.0, 1.0) * a;
            }
        }
        ref = std::move(next);
    }
    // swap q[1], q[2]
    {
        std::vector<Cpx> next = ref;
        for (size_t i = 0; i < 8; ++i) {
            bool b1 = (i & 2u) != 0, b2 = (i & 4u) != 0;
            if (b1 != b2) next[i ^ 6u] = ref[i];
        }
        ref = std::move(next);
    }
    ref = apply_pauli_rot(ref, 3, 0.7, "X", {0});          // rx(0.7) q[0]
    ref = apply_pauli_rot(ref, 3, -1.1, "Y", {1});         // ry(-1.1) q[1]
    u3_apply(2, kPi / 2.0, 0.4, -0.9);                     // u2(0.4, -0.9) q[2]
    u3_apply(0, 0.8, 1.2, -0.5);                           // u3(0.8, 1.2, -0.5) q[0]
    u3_apply(1, 0.3, -0.6, 1.4);                           // u(0.3, -0.6, 1.4) q[1]
    ref = apply_pauli_rot(ref, 3, 0.9, "ZZ", {0, 1});      // rzz(0.9) q[0], q[1]
    ref = apply_pauli_rot(ref, 3, -0.65, "XX", {1, 2});    // rxx(-0.65) q[1], q[2]
    ref = apply_pauli_rot(ref, 3, 1.25, "YY", {0, 2});     // ryy(1.25) q[0], q[2]
    ref = apply_1q(ref, 3, 0, inv_s2, inv_s2, inv_s2, -inv_s2);

    assert(state_tvd(got, ref) < 1e-12);
    PASS();
}

void test_rpauli_exact_and_special_angles() {
    TEST("rpauli(theta, P) exact unitary, signs, I-entries, Clifford+T folding & error paths");
    const std::string qasm =
        "OPENQASM 2.0;\n"
        "include \"qelib1.inc\";\n"
        "qreg q[3];\n"
        "creg c[3];\n"
        "h q[0];\n"
        "rpauli(pi/4, \"XZY\") q[0], q[1], q[2];\n"
        "rpauli(0.55, \"-yIx\") q[0], q[1], q[2];\n"
        "rpauli(-0.4, \"ZZ\") q[1], q[2];\n"
        "rpauli(pi/2, \"+XY\") q[0], q[1];\n"
        "rpauli(0.3, \"III\") q[0], q[1], q[2];\n"
        "measure q[0] -> c[0];\n"
        "measure q[1] -> c[1];\n"
        "measure q[2] -> c[2];\n";

    auto vr = QuCirc::from_text(qasm).verify_input_circuit();
    // pi/4 -> 1 T gate; pi/2 -> Clifford; 0.55 and -0.4 -> 2 rz rotations; III -> no-op
    assert(vr.t_count == 1);
    assert(vr.n_rot == 2);
    auto got = eval_lowered_circuit(vr.circuit_list, 3);

    std::vector<Cpx> ref(8, Cpx(0.0, 0.0));
    ref[0] = 1.0;
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    ref = apply_1q(ref, 3, 0, inv_s2, inv_s2, inv_s2, -inv_s2);
    ref = apply_pauli_rot(ref, 3, kPi / 4.0, "XZY", {0, 1, 2});
    ref = apply_pauli_rot(ref, 3, -0.55, "YIX", {0, 1, 2});
    ref = apply_pauli_rot(ref, 3, -0.4, "ZZ", {1, 2});
    ref = apply_pauli_rot(ref, 3, kPi / 2.0, "XY", {0, 1});
    assert(state_tvd(got, ref) < 1e-12);

    // Commuting rpauli(pi/4, "XYZ") + rpauli(-pi/4, "XYZ") + extra T in rot_reduce cancels cleanly.
    const std::string cancel_qasm =
        "OPENQASM 2.0;\n"
        "include \"qelib1.inc\";\n"
        "qreg q[3];\n"
        "creg c[3];\n"
        "h q[0];\n"
        "t q[0];\n"
        "rpauli(pi/4, \"XYZ\") q[0], q[1], q[2];\n"
        "rpauli(-pi/4, \"XYZ\") q[0], q[1], q[2];\n"
        "h q[0];\n"
        "measure q[0] -> c[0];\n"
        "measure q[1] -> c[1];\n"
        "measure q[2] -> c[2];\n";
    auto qc_red = QuCirc::from_text(cancel_qasm);
    qc_red.set_group_mode(4);
    auto msi = qc_red.msi_circuit("", "");
    assert(msi.t_count == 1);  // the +/- pi/4 XYZ pair cancels identically in rot_reduce

    // Task 2 accepts Clifford+T rpauli(pi/4, ...) and rejects arbitrary-angle rpauli(0.3, ...).
    write_temp("rpauli_t2_ok.qasm",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n"
        "h q[0];\nrpauli(pi/4, \"XZ\") q[0], q[1];\nrpauli(pi/4, \"YX\") q[0], q[1];\n"
        "measure q[0] -> c[0];\n");
    auto vr_t2 = QuCircT2("build/test_dirs/test_qasm/", "rpauli_t2_ok", 1).verify_input_circuit();
    assert(vr_t2.t_count == 2);

    write_temp("rpauli_t2_bad.qasm",
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n"
        "h q[0];\nt q[0];\nrpauli(0.3, \"XZ\") q[0], q[1];\nmeasure q[0] -> c[0];\n");
    bool t2_rejected = false;
    try { QuCircT2("build/test_dirs/test_qasm/", "rpauli_t2_bad", 1).verify_input_circuit(); }
    catch (const NonCliffordTGenInputError&) { t2_rejected = true; }
    assert(t2_rejected);

    // Negative error paths for rpauli: bad letter, wrong arity, repeated qubit.
    auto check_bad = [](const std::string& stmt, bool expect_repeat) {
        const std::string s = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[1];\n"
                              "t q[0];\n" + stmt + "\nmeasure q[0] -> c[0];\n";
        bool ok = false;
        try { QuCirc::from_text(s).verify_input_circuit(); }
        catch (const RepeatedOperandError&) { ok = expect_repeat; }
        catch (const NonCliffordTGenInputError&) { ok = !expect_repeat; }
        assert(ok);
    };
    check_bad("rpauli(0.3, \"XQ\") q[0], q[1];", false);
    check_bad("rpauli(0.3, \"XYZ\") q[0], q[1];", false);
    check_bad("rpauli(0.3, \"XZ\") q[0], q[0];", true);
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

    // Expanded OpenQASM 2.0 (qelib1.inc) gates & native rpauli
    test_qelib1_extended_gates_exact();
    test_rpauli_exact_and_special_angles();

    std::cout << "\n" << tests_passed << "/" << tests_run
              << " tests passed." << std::endl;
    return (tests_passed == tests_run) ? 0 : 1;
}
