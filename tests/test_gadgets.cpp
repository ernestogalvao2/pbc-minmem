// test_gadgets.cpp — [magic fork, M1] gadget library + multi-bit if-conditions.
//
// Group 1: emit_gadget reproduces the legacy T / T† text exactly.
// Group 2: parse_if_condition (single, multi-bit, malformed).
// Group 3: MagicBlock bookkeeping (blocks_from_tdg, MsiResult, hybrid T2).
// Group 4: multi-bit conditions in the compile loops — a synthetic gate
//          conditioned on c_magic[0] AND c_magic[1] fires iff both outcomes are 1
//          (string pipeline), the MBQC pattern parses the same condition, and
//          both pipelines give identical Pauli sequences shot by shot.
// Group 5: malformed condition structure is rejected (two unmeasured bits).

#include "../src/gadgets.h"
#include "../src/mbqc_pattern.h"
#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/statevector.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST(name)                                      \
    do {                                                \
        ++tests_run;                                    \
        printf("  %-65s ", (name));                     \
    } while (0)

#define PASS()                                          \
    do {                                                \
        ++tests_passed;                                 \
        printf("OK\n");                                 \
    } while (0)

static const std::string TMP_DIR  = "build/test_gadgets_tmp/";
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_gadgets");

static bool starts_with(const std::string& s, const std::string& p) {
    return s.rfind(p, 0) == 0;
}

// Two T gadgets acting on |0> (so each gadget measurement commutes with the
// initial Z stabilizers and is an independent coin flip in dummy mode; with an
// H first it would anti-commute and be post-selected to 0), followed by
// Cliffords so that a conditioned H on q[1] changes the later Paulis.
static const char* TWO_T_QASM =
    "OPENQASM 2.0;\n"
    "include \"qelib1.inc\";\n"
    "qreg q[2];\n"
    "creg c[2];\n"
    "t q[0];\n"
    "t q[1];\n"
    "h q[0];\n"
    "cx q[0],q[1];\n"
    "h q[1];\n"
    "measure q[0] -> c[0];\n"
    "measure q[1] -> c[1];\n";

static MsiResult two_t_msi() {
    std::filesystem::create_directories(TMP_DIR);
    std::ofstream(TMP_DIR + "two_t.qasm") << TWO_T_QASM;
    QuCirc qc(TMP_DIR, "two_t");
    return qc.msi_circuit("", "");
}

// Insert `line` right after the last if-line that follows the measurement of
// `cbit` (e.g. "c_magic[1]"); returns its index.
static int insert_after_block(std::vector<std::string>& cl, const std::string& cbit,
                              const std::string& line) {
    for (int i = 0; i < static_cast<int>(cl.size()); ++i) {
        if (starts_with(cl[i], "measure ") && cl[i].find("-> " + cbit + ";") != std::string::npos) {
            int j = i + 1;
            while (j < static_cast<int>(cl.size()) && starts_with(cl[j], "if(")) ++j;
            cl.insert(cl.begin() + j, line);
            return j;
        }
    }
    throw std::logic_error("insert_after_block: measurement not found");
}

static int first_gate_index(const std::vector<std::string>& cl) {
    for (int i = 0; i < static_cast<int>(cl.size()); ++i)
        if (starts_with(cl[i], "h ") || starts_with(cl[i], "s ") || starts_with(cl[i], "cx "))
            return i;
    return 0;
}

// One dummy shot through the string pipeline; returns final state.
static PbcState string_shot(const MsiResult& msi, unsigned seed) {
    PbcState st;
    st.circuit_list = msi.circuit_list;
    st.q_count = msi.q_count;
    st.t_count = msi.t_count;
    st.first_gate_index = first_gate_index(msi.circuit_list);
    st.dummy = true;
    st.greedy_order = -1;
    st.magic_blocks = msi.magic_blocks;
    st.rng.seed(seed);
    auto [P, o] = initialize_lists(msi.q_count, msi.t_count);
    st.pipc_Paulis = P; st.pipc_outcomes = o; st.all_Paulis = P; st.all_outcomes = o;
    while (has_measure_line(st.circuit_list)) {          // [item 1] as run_one_shot
        MeasureInfo mi;
        PauliOperator cur = find_new_Pauli(st.circuit_list, msi.q_count, msi.t_count, &mi);
        compiling(st, cur, mi);
    }
    return st;
}

// One dummy shot through the MBQC tableau pipeline; returns all_Paulis strings.
static std::vector<std::string> mbqc_shot(const MsiResult& msi, unsigned seed,
                                          std::vector<int>* outcomes = nullptr,
                                          std::vector<int>* output_idx = nullptr) {
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    PbcStateMbqc st(pat.n());
    st.q_count = pat.q_count;
    st.t_count = pat.t_count;
    st.dummy = true;
    st.greedy_order = -1;
    st.magic_blocks = pat.magic_blocks;
    st.cbits.assign(pat.num_cbits, -1);
    st.rng.seed(seed);
    auto [P, o] = initialize_lists(pat.q_count, pat.t_count);
    st.pipc_Paulis = P; st.pipc_outcomes = o; st.all_Paulis = P; st.all_outcomes = o;
    int k = 0;
    for (const auto& line : pat.circuit_list) {
        if (starts_with(line, "measure ")) compiling_mbqc(st, pat.measurements[k++]);
        else if (!starts_with(line, "if") && !line.empty()) st.tab.backward_apply_gate(line, pat.q_count);
    }
    std::vector<std::string> out;
    for (const auto& p : st.all_Paulis) out.push_back(p.to_string());
    if (outcomes) *outcomes = st.all_outcomes;
    if (output_idx) *output_idx = st.output_idx;
    return out;
}

// ── Group 1 ──────────────────────────────────────────────────────────────────

void test_emit_t() {
    TEST("emit_gadget(T) == legacy CNOT + measure + if S");
    auto l = emit_gadget(GadgetKind::T, {"q_stab[2]"}, {"q_magic[5]"}, {"c_magic[5]"});
    assert(l.size() == 3);
    assert(l[0] == "cx q_stab[2],q_magic[5];\n");
    assert(l[1] == "measure q_magic[5] -> c_magic[5];\n");
    assert(l[2] == "if(c_magic[5]==1) s q_stab[2];\n");
    PASS();
}

void test_emit_tdg() {
    TEST("emit_gadget(Tdg) == legacy CNOT + measure + 3x if S");
    auto l = emit_gadget(GadgetKind::Tdg, {"q_stab[0]"}, {"q_stab[4]"}, {"c_stab[7]"});
    assert(l.size() == 5);
    assert(l[0] == "cx q_stab[0],q_stab[4];\n");
    assert(l[1] == "measure q_stab[4] -> c_stab[7];\n");
    for (int i = 2; i < 5; ++i) assert(l[i] == "if(c_stab[7]==1) s q_stab[0];\n");
    PASS();
}

void test_emit_bad_arity() {
    TEST("emit_gadget rejects operand count != gadget size");
    bool threw = false;
    try { emit_gadget(GadgetKind::T, {"q_stab[0]", "q_stab[1]"}, {"q_magic[0]"}, {"c_magic[0]"}); }
    catch (const std::logic_error&) { threw = true; }
    assert(threw);
    PASS();
}

// ── Group 2 ──────────────────────────────────────────────────────────────────

void test_parse_single() {
    TEST("parse_if_condition: single bit");
    size_t gp = 0;
    std::string line = "if(c_magic[3]==1) s q_stab[1];\n";
    auto k = parse_if_condition(line, &gp);
    assert(k.size() == 1 && k[0] == "c_magic[3]");
    assert(line.substr(gp) == "s q_stab[1];\n");
    PASS();
}

void test_parse_multi() {
    TEST("parse_if_condition: three bits, mixed registers");
    size_t gp = 0;
    std::string line = "if(c_magic[0]==1&&c_stab[12]==1&&c_magic[2]==1) cx q_stab[0],q_stab[1];\n";
    auto k = parse_if_condition(line, &gp);
    assert(k.size() == 3);
    assert(k[0] == "c_magic[0]" && k[1] == "c_stab[12]" && k[2] == "c_magic[2]");
    assert(line.substr(gp) == "cx q_stab[0],q_stab[1];\n");
    PASS();
}

void test_parse_bad() {
    TEST("parse_if_condition: rejects ==0, empty and non-if lines");
    int threw = 0;
    for (const char* bad : {"if(c_magic[0]==0) s q_stab[0];\n", "if() s q_stab[0];\n",
                            "s q_stab[0];\n", "if(c_magic[0]==1 s q_stab[0];\n"}) {
        try { parse_if_condition(bad, nullptr); } catch (const std::runtime_error&) { ++threw; }
    }
    assert(threw == 4);
    PASS();
}

// ── Group 3 ──────────────────────────────────────────────────────────────────

void test_blocks_from_tdg() {
    TEST("blocks_from_tdg: one block per qubit, T† where listed");
    auto b = blocks_from_tdg(4, {1, 3});
    assert(b.size() == 4);
    for (int i = 0; i < 4; ++i) { assert(b[i].first == i && b[i].size == 1); }
    assert(b[0].kind == GadgetKind::T && b[1].kind == GadgetKind::Tdg);
    assert(b[2].kind == GadgetKind::T && b[3].kind == GadgetKind::Tdg);
    PASS();
}

void test_prepare_block() {
    TEST("prepare_magic_block(T) gives T|+> amplitudes");
    Statevector sv(1);
    prepare_magic_block(sv, {GadgetKind::T, 0, 1});
    double r = 1.0 / std::sqrt(2.0);
    assert(std::abs(sv.amps[0] - Statevector::Complex(r, 0)) < 1e-12);
    assert(std::abs(sv.amps[1] - std::polar(r, M_PI / 4)) < 1e-12);
    PASS();
}

void test_msi_blocks_task1() {
    TEST("MsiResult.magic_blocks matches tdg_indices (Toffoli0)");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    auto msi = qc.msi_circuit("", "");
    assert(static_cast<int>(msi.magic_blocks.size()) == msi.t_count);
    auto ref = blocks_from_tdg(msi.t_count, msi.tdg_indices);
    for (int i = 0; i < msi.t_count; ++i) {
        assert(msi.magic_blocks[i].kind == ref[i].kind);
        assert(msi.magic_blocks[i].first == i && msi.magic_blocks[i].size == 1);
    }
    PASS();
}

void test_msi_blocks_task2() {
    TEST("QuCircT2 magic_blocks: q_magic only, shifted by vq (Toffoli0-hybrid)");
    for (int vq = 1; vq <= 3; ++vq) {
        QuCircT2 qc(TOY3_DIR, "Toffoli0-hybrid", vq);
        auto msi = qc.msi_circuit("", "");
        int t_magic = msi.t_count - vq;
        assert(static_cast<int>(msi.magic_blocks.size()) == t_magic);
        for (int i = 0; i < t_magic; ++i) {
            bool tdg = false;
            for (int x : msi.tdg_indices) if (x == i + vq) tdg = true;
            assert(msi.magic_blocks[i].first == i);
            assert(msi.magic_blocks[i].kind == (tdg ? GadgetKind::Tdg : GadgetKind::T));
        }
    }
    PASS();
}

// ── Group 4 ──────────────────────────────────────────────────────────────────

static const std::string AND_LINE = "if(c_magic[0]==1&&c_magic[1]==1) h q_stab[1];\n";

void test_and_condition_string() {
    TEST("string pipeline: AND-conditioned gate fires iff both bits are 1");
    MsiResult msi = two_t_msi();
    insert_after_block(msi.circuit_list, "c_magic[1]", AND_LINE);
    // Positions shift (compiling() inserts V lines when Paulis anti-commute), so
    // count lines instead: the circuit has one "h q_stab[1];" of its own, and a
    // second one appears exactly when the AND-conditioned gate fires.
    auto count_h1 = [](const std::vector<std::string>& cl) {
        int n = 0;
        for (const auto& l : cl) {
            assert(l.find("&&") == std::string::npos);   // every if-line consumed
            if (l == "h q_stab[1];\n") ++n;
        }
        return n;
    };
    assert(count_h1(two_t_msi().circuit_list) == 1);
    int fired = 0, idle = 0;
    for (unsigned seed = 1; seed <= 400; ++seed) {
        PbcState st = string_shot(msi, seed);
        int s0 = st.cbit_values.at("c_magic[0]");
        int s1 = st.cbit_values.at("c_magic[1]");
        // gadget outcomes are the first two entries after the q_count initial ones
        assert(s0 == st.all_outcomes[msi.q_count] && s1 == st.all_outcomes[msi.q_count + 1]);
        int n = count_h1(st.circuit_list);
        if (s0 == 1 && s1 == 1) { assert(n == 2); ++fired; }
        else                    { assert(n == 1); ++idle;  }
    }
    assert(fired > 0 && idle > 0);   // both branches exercised
    PASS();
}

void test_and_condition_pattern() {
    TEST("MbqcPattern parses AND condition into two bit ids");
    MsiResult msi = two_t_msi();
    insert_after_block(msi.circuit_list, "c_magic[1]", AND_LINE);
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    int id0 = -1, id1 = -1;
    for (const auto& m : pat.measurements) {
        if (m.qubit_idx == pat.q_count + 0) id0 = m.cbit;
        if (m.qubit_idx == pat.q_count + 1) id1 = m.cbit;
    }
    assert(id0 >= 0 && id1 >= 0 && id0 != id1);
    bool found = false;
    for (const auto& m : pat.measurements) {
        if (m.cbit != id1) continue;
        assert(m.corrections.size() == 2);          // S of the T gadget + our H
        const auto& c = m.corrections[1];
        assert(c.op == 'h' && c.a == 1 && c.b == -1);
        assert(c.cond.size() == 2 && c.cond[0] == id0 && c.cond[1] == id1);
        found = true;
    }
    assert(found);
    PASS();
}

void test_and_condition_pipelines_agree() {
    TEST("AND condition: string and MBQC pipelines agree shot by shot");
    MsiResult msi = two_t_msi();
    insert_after_block(msi.circuit_list, "c_magic[1]", AND_LINE);
    MsiResult plain = two_t_msi();
    int differ_from_plain = 0;
    for (unsigned seed = 1; seed <= 200; ++seed) {
        PbcState st = string_shot(msi, seed);
        std::vector<std::string> sp;
        for (const auto& p : st.all_Paulis) sp.push_back(p.to_string());
        std::vector<int> mo;
        auto mp = mbqc_shot(msi, seed, &mo);
        assert(sp == mp);
        assert(st.all_outcomes == mo);
        if (mbqc_shot(plain, seed) != mp) ++differ_from_plain;
    }
    assert(differ_from_plain > 0);   // the conditioned H really changes something
    PASS();
}

// ── Group 5 ──────────────────────────────────────────────────────────────────

void test_two_unmeasured_rejected() {
    TEST("if-block depending on two unmeasured bits is rejected (both pipelines)");
    MsiResult msi = two_t_msi();
    insert_after_block(msi.circuit_list, "c_magic[0]", "if(c_magic[1]==1) s q_stab[0];\n");
    bool threw_s = false, threw_m = false;
    try { string_shot(msi, 3); } catch (const std::logic_error&) { threw_s = true; }
    try { mbqc_shot(msi, 3); }   catch (const std::logic_error&) { threw_m = true; }
    assert(threw_s && threw_m);
    PASS();
}

// [item 1] The output bits are the measurements that write c_stab, wherever they
// are processed.  An extra auxiliary measurement (a q_stab qubit into another
// register, as the H-gadget emits) after the gadgets sits at position q+t, which
// the former positional rule printed as the first output bit.
void test_output_bits_by_label() {
    TEST("output bits = c_stab measurements, not a position (both pipelines)");
    MsiResult msi = two_t_msi();
    insert_after_block(msi.circuit_list, "c_magic[1]", "measure q_stab[0] -> c_aux[0];\n");
    msi.nr_mmts += 1;
    const int q = msi.q_count, t = msi.t_count;
    assert(q == 2 && t == 2);
    // processing order: q initial entries, 2 gadgets, the auxiliary one, 2 outputs
    const std::vector<int> want = {q + t + 1, q + t + 2};
    for (unsigned seed = 1; seed <= 20; ++seed) {
        PbcState st = string_shot(msi, seed);
        assert(static_cast<int>(st.all_outcomes.size()) == q + t + 3);
        assert(st.output_idx == want);
        assert(st.n_gadget_meas == t);
        std::vector<int> mi;
        mbqc_shot(msi, seed, nullptr, &mi);
        assert(mi == want);
    }
    PASS();
}

int main() {
    printf("=== test_gadgets (magic fork M1) ===\n");
    test_emit_t();
    test_emit_tdg();
    test_emit_bad_arity();
    test_parse_single();
    test_parse_multi();
    test_parse_bad();
    test_blocks_from_tdg();
    test_prepare_block();
    test_msi_blocks_task1();
    test_msi_blocks_task2();
    test_and_condition_string();
    test_and_condition_pattern();
    test_and_condition_pipelines_agree();
    test_two_unmeasured_rejected();
    test_output_bits_by_label();
    printf("%d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
