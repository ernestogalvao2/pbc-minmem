// qasm_parser.cpp — implementation of QuCirc (QASM parser + MSI transform).
// Originally a faithful port of input_prep_t1.py (F.C.R. Peres).
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.

#include "qasm_parser.h"
#include "nf_tree.h"
#include "gadgets.h"
#include "hybrid_decomp.h"
#include "h_gadget.h"
#include "t_opt.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

// [B1 fix, 2026-12-02] Move every computational measurement that is followed by
// gates (on OTHER qubits) to just after the last gate, keeping the relative order
// of the measurements.  This is exact: no later gate acts on the measured qubit
// (checked), so the measurement commutes with everything after it.
// Why: the PBC drivers assume that all gadget measurements precede all
// computational ones -- the anti-commuting post-selection rule ("the first
// q + t outcomes are gadget outcomes") and the outcome string (outcomes from
// position q + t on).  An early measurement used to be post-selected to 0 when
// its Pauli anti-commuted, and a gadget outcome was printed in its place.
// A gate on an already measured qubit throws MidCircuitMeasurementError.
// Circuits whose measurements all follow the last gate are left unchanged.
// Expects the registers already renamed to q_stab / c_stab.
static void hoist_final_measurements(std::vector<std::string>& circuit_list) {
    auto sw = [](const std::string& s, const char* p) { return s.rfind(p, 0) == 0; };
    auto is_gate = [&](const std::string& l) {
        return !l.empty() && !sw(l, "OPENQASM") && !sw(l, "include ") &&
               !sw(l, "qreg ") && !sw(l, "creg ") && !sw(l, "measure ") &&
               !sw(l, "barrier");
    };
    // q_stab indices named in a line (only the first one if first_only).
    auto qubits_of = [](const std::string& l, bool first_only) {
        std::vector<int> qs;
        const std::string tok = "q_stab[";
        for (size_t p = l.find(tok); p != std::string::npos; p = l.find(tok, p + 1)) {
            size_t b = p + tok.size();
            size_t e = l.find(']', b);
            if (e == std::string::npos) break;
            qs.push_back(std::stoi(l.substr(b, e - b)));
            if (first_only) break;
        }
        return qs;
    };

    const int n = static_cast<int>(circuit_list.size());
    int last_gate = -1;
    for (int i = 0; i < n; ++i)
        if (is_gate(circuit_list[i])) last_gate = i;

    std::vector<int> early;
    for (int i = 0; i < last_gate; ++i) {
        if (!sw(circuit_list[i], "measure ")) continue;
        auto mq = qubits_of(circuit_list[i], true);
        if (mq.empty()) continue;
        for (int j = i + 1; j <= last_gate; ++j) {
            if (!is_gate(circuit_list[j])) continue;
            auto gq = qubits_of(circuit_list[j], false);
            if (std::find(gq.begin(), gq.end(), mq[0]) != gq.end())
                throw MidCircuitMeasurementError(circuit_list[j]);
        }
        early.push_back(i);
    }
    if (early.empty()) return;

    std::vector<std::string> out;
    out.reserve(circuit_list.size());
    size_t e = 0;
    for (int i = 0; i < n; ++i) {
        if (e < early.size() && early[e] == i) { ++e; continue; }
        out.push_back(circuit_list[i]);
        if (i == last_gate)
            for (int k : early) out.push_back(circuit_list[k]);
    }
    circuit_list = std::move(out);
}

// [magic fork] Operands of "<gate> q_stab[a],q_stab[b],...;" as strings "q_stab[a]".
static std::vector<std::string> gate_operands(const std::string& line) {
    auto sp = line.find(' ');
    auto semi = line.find(';', sp);
    if (sp == std::string::npos || semi == std::string::npos)
        throw NonCliffordTGenInputError();   // malformed gate line (missing ';')
    std::string args = line.substr(sp + 1, semi - sp - 1);
    std::vector<std::string> ops;
    size_t p = 0;
    while (p <= args.size()) {
        auto c = args.find(',', p);
        if (c == std::string::npos) c = args.size();
        ops.push_back(args.substr(p, c - p));
        p = c + 1;
    }
    return ops;
}

// [magic fork] Multi-qubit magic gates: distinct operands and right arity;
// ccx a,b,c -> h c; ccz a,b,c; h c.
static std::vector<std::string> expand_magic_gates(const std::vector<std::string>& circuit_list) {
    auto sw = [](const std::string& a, const char* p) { return a.rfind(p, 0) == 0; };
    std::vector<std::string> expanded;
    expanded.reserve(circuit_list.size());
    for (const auto& line : circuit_list) {
        if (sw(line, "rz(") || sw(line, "p(") || sw(line, "u1(")) {
            // [M5] phase rotation P(theta) = diag(1, e^{i theta}) (rz differs by a
            // global phase).  Multiples of pi/4 -> Clifford+T; else "rz(<theta>) q;".
            auto lp = line.find('('), rp = line.find(") ");
            if (rp == std::string::npos) throw NonCliffordTGenInputError();
            double theta = parse_angle(line.substr(lp + 1, rp - lp - 1));
            auto ops = gate_operands(line.substr(0, lp) + line.substr(rp + 1));
            if (ops.size() != 1) throw NonCliffordTGenInputError();
            const std::string& q = ops[0];
            long long a = 0;
            double r = 0;
            int m = dyadic_angle(theta, &a, &r);
            if (m >= 0 && m <= 2) {
                int k = static_cast<int>((a << (2 - m)) % 8);   // theta = k pi/4
                static const char* seq[8][3] = {{nullptr}, {"t", nullptr}, {"s", nullptr},
                    {"s", "t", nullptr}, {"s", "s", nullptr}, {"s", "s", "t"},
                    {"s", "s", "s"}, {"tdg", nullptr}};
                for (int g = 0; g < 3 && seq[k][g]; ++g)
                    expanded.push_back(std::string(seq[k][g]) + " " + q + ";\n");
            } else {
                char buf[64];
                std::snprintf(buf, sizeof buf, "%.17g", r);
                expanded.push_back("rz(" + std::string(buf) + ") " + q + ";\n");
            }
            continue;
        }
        bool multi = sw(line, "ccx ") || sw(line, "ccz ") ||
                     sw(line, "cs ") || sw(line, "csdg ");
        if (!multi) { expanded.push_back(line); continue; }
        auto ops = gate_operands(line);
        for (size_t a = 0; a < ops.size(); ++a)
            for (size_t b = a + 1; b < ops.size(); ++b)
                if (ops[a] == ops[b]) throw RepeatedOperandError(line);
        if (sw(line, "ccx ")) {
            if (ops.size() != 3) throw NonCliffordTGenInputError();
            expanded.push_back("h " + ops[2] + ";\n");
            expanded.push_back("ccz " + ops[0] + "," + ops[1] + "," + ops[2] + ";\n");
            expanded.push_back("h " + ops[2] + ";\n");
        } else {
            size_t want = sw(line, "ccz ") ? 3 : 2;
            if (ops.size() != want) throw NonCliffordTGenInputError();
            expanded.push_back(line);
        }
    }

    return expanded;
}

void require_t_only(const MsiResult& msi, const std::string& path) {
    for (const auto& b : msi.magic_blocks)
        if (!is_t_like(b.kind)) throw TOnlyPathError(path);
    if (msi.n_cs + msi.n_ccz > 0) throw TOnlyPathError(path);
}

// [review 2026-12-05, bug 8] Clifford gates of the PACTS input set (x, z, sdg, cz) that the
// pipelines have no native line for: rewritten on load, exactly up to a global phase:
//   x a = h a; s a; s a; h a      z a = s a; s a      sdg a = s a; s a; s a
//   cz a,b = h b; cx a,b; h b
// Runs on the raw input lines (original register names), before the gate whitelist; circuits
// without these gates are returned unchanged.
static std::vector<std::string> expand_clifford_aliases(const std::vector<std::string>& circuit_list) {
    auto sw = [](const std::string& a, const char* p) { return a.rfind(p, 0) == 0; };
    std::vector<std::string> out;
    out.reserve(circuit_list.size());
    for (const auto& line : circuit_list) {
        const bool one = sw(line, "x ") || sw(line, "z ") || sw(line, "sdg ");
        if (!one && !sw(line, "cz ")) { out.push_back(line); continue; }
        const auto ops = gate_operands(line);
        if (one) {
            if (ops.size() != 1) throw NonCliffordTGenInputError();
            const std::string h = "h " + ops[0] + ";\n", sg = "s " + ops[0] + ";\n";
            if (sw(line, "x ")) { out.push_back(h); out.push_back(sg); out.push_back(sg); out.push_back(h); }
            else if (sw(line, "z ")) { out.push_back(sg); out.push_back(sg); }
            else { out.push_back(sg); out.push_back(sg); out.push_back(sg); }
        } else {
            if (ops.size() != 2) throw NonCliffordTGenInputError();
            if (ops[0] == ops[1]) throw RepeatedOperandError(line);
            out.push_back("h " + ops[1] + ";\n");
            out.push_back("cx " + ops[0] + "," + ops[1] + ";\n");
            out.push_back("h " + ops[1] + ";\n");
        }
    }
    return out;
}

// ---------- helpers ----------

bool QuCirc::starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

// [review 2026-12-05, bug 8] Rename a register: replace `name[` by `to[` only where `name` is a
// whole identifier, i.e. not preceded by a letter, digit or underscore.  The plain
// replace_all(line, "q[", "q_stab[") also hit the tail of longer names: with "qreg q[2];
// creg cq[2];" the classical register became "cq_stab" (and was then missed by its own
// renaming), so the circuit was rejected or miscompiled.
static std::string rename_register(std::string s, const std::string& name, const std::string& to) {
    const std::string from = name + "[";
    auto ident = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    std::string::size_type pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        if (pos > 0 && ident(s[pos - 1])) { pos += from.size(); continue; }
        s.replace(pos, from.size(), to + "[");
        pos += to.size() + 1;
    }
    return s;
}

// Rename the quantum and classical registers of every line to q_stab / c_stab.  The two
// renamings are made in ONE left-to-right scan of the ORIGINAL line, so the text inserted for
// one register is never rescanned for the other (a classical register called "stab" or
// "q_stab" stays correct).
static void rename_registers(std::vector<std::string>& circuit_list,
                             const std::string& qreg_name, const std::string& creg_name) {
    if (qreg_name == "q_stab" && creg_name == "c_stab") return;
    if (qreg_name == creg_name) {            // not valid OpenQASM; keep the old behaviour
        for (auto& line : circuit_list) line = rename_register(line, qreg_name, "q_stab");
        return;
    }
    auto ident = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    const std::string qf = qreg_name + "[", cf = creg_name + "[";
    for (auto& line : circuit_list) {
        std::string out;
        out.reserve(line.size() + 16);
        size_t i = 0;
        while (i < line.size()) {
            const bool boundary = (i == 0) || !ident(line[i - 1]);
            if (boundary && line.compare(i, qf.size(), qf) == 0) {
                out += "q_stab["; i += qf.size();
            } else if (boundary && line.compare(i, cf.size(), cf) == 0) {
                out += "c_stab["; i += cf.size();
            } else {
                out += line[i++];
            }
        }
        line = std::move(out);
    }
}

// ---------- QuCirc ----------

QuCirc::QuCirc(const std::string& file_loc, const std::string& file_name) {
    std::string name = file_name;
    if (name.size() < 5 || name.substr(name.size() - 5) != ".qasm")
        name += ".qasm";
    file_path_ = file_loc + name;
}

namespace { std::atomic<long> g_compile_count{0}; }   // [review 2026-12-05, P1.2]
long QuCirc::compile_count() { return g_compile_count.load(); }

QuCirc QuCirc::from_text(const std::string& qasm_text) {
    QuCirc qc("", "(text)");
    qc.from_text_ = true;
    qc.text_ = qasm_text;
    return qc;
}

QuCirc QuCirc::from_lines(std::vector<std::string> lines) {
    QuCirc qc("", "(lines)");
    qc.from_lines_ = true;
    qc.lines_ = std::move(lines);
    return qc;
}

std::vector<std::string> QuCirc::get_circuit_data() const {
    if (from_lines_) return lines_;
    // [review 2026-12-05, P1.5] one reader for both sources
    std::ifstream file;
    std::istringstream text;
    if (from_text_) {
        text.str(text_);
    } else {
        file.open(file_path_);
        if (!file.is_open())
            throw std::runtime_error("Cannot open file: " + file_path_);
    }
    std::istream& in = from_text_ ? static_cast<std::istream&>(text) : static_cast<std::istream&>(file);

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        // [review 2026-12-05, bug 8] OpenQASM hygiene: a CRLF file left "\r" on every line (its
        // blank lines then failed the whitelist), and "h q[0]; // note" was not accepted.
        // Lines without "\r" and without "//" are kept byte for byte, as before.
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto comment = line.find("//");
        if (comment != std::string::npos) {     // whole-line or inline comment
            line.erase(comment);
            while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
        }
        // keep the trailing newline to match Python behaviour
        line += '\n';
        if (line == "\n") continue;            // blank line (or comment only)
        lines.push_back(line);
    }
    return expand_clifford_aliases(lines);      // [review 2026-12-05, bug 8] x, z, sdg, cz
}

VerifyResult QuCirc::verify_input_circuit() const {
    // Allowed QASM prefixes, grouped as in the Python code.
    static const std::vector<std::string> header_prefixes = {
        "OPENQASM ", "include "};
    static const std::vector<std::string> register_prefixes = {
        "qreg ", "creg "};
    static const std::vector<std::string> operation_prefixes = {
        "h ", "s ", "cx ", "t ", "tdg ", "measure ", "barrier ",
        "ccx ", "ccz ", "cs ", "csdg ",   // [magic fork] non-T magic gates
        "rz(", "p(", "u1("};             // [M5] arbitrary-angle phase rotations

    auto circuit_list = get_circuit_data();

    int t_count = 0;
    int n_cs = 0, n_ccz = 0, n_rot = 0;
    int mmt_count = 0;
    int nr_qregs = 0;
    int q_count = 0;

    int header_count = 0;
    int register_count = 0;
    int operation_count = 0;

    for (const auto& line : circuit_list) {
        bool matched = false;

        for (const auto& p : header_prefixes) {
            if (starts_with(line, p)) { ++header_count; matched = true; break; }
        }
        if (!matched) {
            for (const auto& p : register_prefixes) {
                if (starts_with(line, p)) { ++register_count; matched = true; break; }
            }
        }
        if (!matched) {
            for (const auto& p : operation_prefixes) {
                if (starts_with(line, p)) { ++operation_count; matched = true; break; }
            }
        }

        if (starts_with(line, "t ") || starts_with(line, "tdg "))
            ++t_count;
        else if (starts_with(line, "cs ") || starts_with(line, "csdg "))
            ++n_cs;
        else if (starts_with(line, "ccz ") || starts_with(line, "ccx "))
            ++n_ccz;
        else if (starts_with(line, "rz(") || starts_with(line, "p(") || starts_with(line, "u1("))
            ++n_rot;
        else if (starts_with(line, "measure "))
            ++mmt_count;
        else if (starts_with(line, "qreg ")) {
            // extract qubit count from "qreg <name>[<n>];\n"
            auto lb = line.find('[');
            auto rb = line.find(']', lb);
            q_count = std::stoi(line.substr(lb + 1, rb - lb - 1));
            ++nr_qregs;
        }
    }

    int total = static_cast<int>(circuit_list.size());
    if (total != header_count + register_count + operation_count)
        throw NonCliffordTGenInputError();
    if (t_count + n_cs + n_ccz + n_rot <= 0)
        throw StabilizerInputError();
    if (mmt_count <= 0)
        throw MeasurementInputError();
    if (!(register_count == 2 && nr_qregs == 1))
        throw RegisterInputError();

    // Find the original register names.
    std::string qreg_name, creg_name;
    int found = 0;
    for (const auto& line : circuit_list) {
        if (starts_with(line, "qreg ")) {
            auto sp = line.find(' ');
            auto lb = line.find('[');
            qreg_name = line.substr(sp + 1, lb - sp - 1);
            ++found;
        } else if (starts_with(line, "creg ")) {
            auto sp = line.find(' ');
            auto lb = line.find('[');
            creg_name = line.substr(sp + 1, lb - sp - 1);
            ++found;
        }
        if (found == 2) break;
    }

    // Rename registers to q_stab / c_stab.
    rename_registers(circuit_list, qreg_name, creg_name);   // [review 2026-12-05, bug 8]
    hoist_final_measurements(circuit_list);   // [B1 fix, 2026-12-02]

    auto expanded = expand_magic_gates(circuit_list);

    // [M5] rz/p/u1 at multiples of pi/4 were rewritten as Clifford+T: recount.
    if (n_rot > 0) {
        t_count = n_rot = 0;
        for (const auto& line : expanded) {
            if (starts_with(line, "t ") || starts_with(line, "tdg ")) ++t_count;
            else if (starts_with(line, "rz(")) ++n_rot;
        }
        if (t_count + n_cs + n_ccz + n_rot <= 0)
            throw StabilizerInputError();
    }

    return {expanded, q_count, t_count, mmt_count, n_cs, n_ccz, n_rot};
}

MsiResult QuCirc::msi_circuit(const std::string& msi_file_loc,
                              const std::string& msi_file_name,
                              bool use_h_gadget) const {
    ++g_compile_count;                         // [review 2026-12-05, P1.2]
    auto [circuit_list, q_count, t_count, mmt_count, n_cs, n_ccz, n_rot] = verify_input_circuit();
    if (use_h_gadget && n_cs + n_ccz + n_rot > 0)
        throw TOnlyPathError("--h-gadget");

    // H-gadgetization: replace internal H gates with ancilla gadgets
    // to enlarge phase polynomial regions (Heyfron & Campbell 2018).
    HGadgetResult hg_result;
    if (use_h_gadget) {
        hg_result = gadgetize_internal_h(circuit_list, q_count);
        circuit_list = std::move(hg_result.circuit_list);
        q_count = hg_result.expanded_q_count;
    }

    // Pre-MSI T-count optimization: commute and merge T/Tdg gates.
    if (!skip_t_opt_) optimize_t_count(circuit_list, t_count);

    // [2b P2, 2026-12-03] Free-group pass in the rotation frame (rot_reduce.h).
    GroupPassStats gstats;
    if (group_mode_ > 0) {
        gstats.mode = group_mode_;
        if (use_h_gadget) {
            gstats.skip = "--h-gadget";
        } else {
            gstats = free_group_pass(circuit_list, q_count, group_mode_, complete_readouts_, no_t_merge_);
            if (gstats.ran) {
                q_count += gstats.n_aux;          // auxiliary q_stab qubits
                mmt_count += gstats.n_aux;        // their measurements (into c_aux)
                t_count = n_cs = n_ccz = 0;
                for (const auto& line : circuit_list) {
                    if (starts_with(line, "t ") || starts_with(line, "tdg ")) ++t_count;
                    else if (starts_with(line, "cs ") || starts_with(line, "csdg ")) ++n_cs;
                    else if (starts_with(line, "ccz ")) ++n_ccz;
                }
            }
        }
    }

    // Insert deferred H-gadget measurements and Z-corrections.
    if (use_h_gadget && hg_result.num_ancillas > 0) {
        insert_h_gadget_measurements(circuit_list, hg_result);
        mmt_count += hg_result.num_ancillas;
    }

    int cx_count = 0;
    int hs_count = 0;
    for (const auto& line : circuit_list) {
        if (starts_with(line, "cx "))
            ++cx_count;
        else if (starts_with(line, "h ") || starts_with(line, "s "))
            ++hs_count;
    }

    // [M5] Repeat-until-success ladders: rung angles and final Clifford power.
    struct Ladder { std::vector<double> angles; int final_s; };
    std::vector<Ladder> ladders;
    int n_rus_qubits = 0;
    for (const auto& line : circuit_list) {
        if (!starts_with(line, "rz(")) continue;
        const double PI = 3.14159265358979323846;
        double theta = std::stod(line.substr(3));
        long long a = 0;
        int m = dyadic_angle(theta, &a, nullptr);
        Ladder L;
        if (m >= 3 && m - 1 <= rus_cap_) {          // terminates: P(2^{m-1} theta) = S^a
            for (int j = 0; j < m - 1; ++j)
                L.angles.push_back(PI * static_cast<double>((a << j) % (2LL << m)) /
                                   std::ldexp(1.0, m));
            L.final_s = static_cast<int>(a % 4);
        } else {                                     // capped ladder
            for (int j = 0; j < rus_cap_; ++j)
                L.angles.push_back(std::fmod(std::ldexp(theta, j), 2 * PI));
            L.final_s = -1;
        }
        n_rus_qubits += static_cast<int>(L.angles.size());
        ladders.push_back(std::move(L));
    }

    // [magic fork] Magic-register size: t_count (T gates, after optimization)
    // plus 2 per CS/CS† and 3 per CCZ (+ the rungs of the RUS ladders).
    const int n_t = t_count;
    t_count = n_t + 2 * n_cs + 3 * n_ccz + n_rus_qubits;

    // Insert q_magic and c_magic registers after creg line.
    for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
        if (starts_with(circuit_list[i], "creg ")) {
            circuit_list.insert(circuit_list.begin() + i,
                "qreg q_magic[" + std::to_string(t_count) + "];\n");
            circuit_list.insert(circuit_list.begin() + i + 2,
                "creg c_magic[" + std::to_string(t_count) + "];\n");
            break;
        }
    }

    // Replace each magic gate with its gadget (emitted by gadgets.cpp;
    // T: CNOT + measure + conditional S, T†: ... + three conditional S = S†;
    // CS/CS†/CCZ: k CNOTs, k measurements, multi-bit conditioned corrections).
    int k = 0;
    std::vector<int> tdg_indices;
    std::vector<MagicBlock> magic_blocks;
    size_t next_ladder = 0;
    for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
        const auto& line = circuit_list[i];
        if (starts_with(line, "rz(")) {
            const Ladder& L = ladders.at(next_ladder++);
            std::vector<std::string> data = gate_operands(line.substr(line.find(") ") + 1));
            std::vector<std::string> magic, cbit;
            for (size_t j = 0; j < L.angles.size(); ++j) {
                std::string ks = std::to_string(k + static_cast<int>(j));
                magic.push_back("q_magic[" + ks + "]");
                cbit.push_back("c_magic[" + ks + "]");
                magic_blocks.push_back({GadgetKind::Rot, k + static_cast<int>(j), 1, L.angles[j]});
            }
            auto lines = emit_rus_ladder(data.at(0), magic, cbit, L.final_s);
            circuit_list[i] = lines[0];
            circuit_list.insert(circuit_list.begin() + i + 1, lines.begin() + 1, lines.end());
            i += static_cast<int>(lines.size()) - 1;
            k += static_cast<int>(L.angles.size());
            continue;
        }
        GadgetKind kind;
        if (starts_with(line, "t "))         kind = GadgetKind::T;
        else if (starts_with(line, "tdg "))  kind = GadgetKind::Tdg;
        else if (starts_with(line, "cs "))   kind = GadgetKind::CS;
        else if (starts_with(line, "csdg ")) kind = GadgetKind::CSdg;
        else if (starts_with(line, "ccz "))  kind = GadgetKind::CCZ;
        else continue;

        const int size = gadget_size(kind);
        std::vector<std::string> data = gate_operands(line), magic, cbit;
        for (int j = 0; j < size; ++j) {
            std::string ks = std::to_string(k + j);
            magic.push_back("q_magic[" + ks + "]");
            cbit.push_back("c_magic[" + ks + "]");
        }
        auto lines = emit_gadget(kind, data, magic, cbit);
        circuit_list[i] = lines[0];
        circuit_list.insert(circuit_list.begin() + i + 1, lines.begin() + 1, lines.end());
        if (kind == GadgetKind::Tdg) tdg_indices.push_back(k);
        magic_blocks.push_back({kind, k, size});
        i += static_cast<int>(lines.size()) - 1;
        k += size;
    }
    if (k != t_count)
        throw std::logic_error("msi_circuit: magic qubit count mismatch");

    int nr_mmts = mmt_count + t_count;
    // [2026-12-02] rotations actually compiled (the optimizer may merge or drop some)
    const int n_rot_compiled = static_cast<int>(ladders.size());
    MsiResult res{circuit_list, q_count, t_count, cx_count, hs_count, nr_mmts, tdg_indices,
                  magic_blocks, n_t, n_cs, n_ccz, /*virtual_blocks=*/{}, /*n_virtual_qubits=*/0,
                  n_rot_compiled, n_rus_qubits};
    res.n_rot_input = n_rot;
    for (const auto& L : ladders) res.rus_ladder_len.push_back(static_cast<int>(L.angles.size()));
    res.group = gstats;                                        // [2b P2]
    if (gstats.ran) res.n_aux = gstats.n_aux;

    // [2b, 2026-12-03] Free-gadget pass: delete free T/T† gadgets (output law unchanged).
    // [2b P2] Also the fallback of --free-groups when the group pass was skipped.
    if (free_gadgets_ || (group_mode_ >= 2 && !gstats.ran)) {
        if (group_mode_ >= 2 && gstats.ran) {                  // [2b P2]
            res.free_pass = 0;
            res.free_skip = "superseded by --free-groups";
        } else if (res.n_rot > 0) {                            // [2b S3] CS/CCZ supported
            res.free_pass = 0;
            // [rotations, 2026-12-04] kept: --free-groups (which supersedes this pass) handles
            // rotations in the rotation frame, before the ladders exist
            res.free_skip = "circuit has rotation gadgets (T/Tdg/CS/CCZ only; --free-groups handles rotations)";
        } else if (use_h_gadget) {
            res.free_pass = 0;
            res.free_skip = "--h-gadget";
        } else {
            std::vector<int> removed;
            res = remove_free_gadgets(res, &removed);
            res.free_pass = static_cast<int>(removed.size());
            res.free_removed = std::move(removed);
        }
    }

    // Write the gadgetized circuit to file (if paths given).
    if (!msi_file_loc.empty()) {
        std::string out_name = msi_file_name;
        if (out_name.size() < 5 || out_name.substr(out_name.size() - 5) != ".qasm")
            out_name += ".qasm";

        std::ofstream out(msi_file_loc + out_name);
        if (out.is_open()) {
            for (const auto& line : res.circuit_list)
                out << line;
        }
    }
    return res;
}

// ==========================================================================
// QuCircT2 — Task 2 (hybrid PBC with virtual qubits)
// Faithful port of input_prep_t2.py (F.C.R. Peres).
// ==========================================================================

QuCircT2::QuCircT2(const std::string& file_loc, const std::string& file_name,
                   int virtual_qubits, int max_magic)
    : QuCirc(file_loc, file_name), virtual_qubits_(virtual_qubits),
      max_magic_(max_magic) {
    // [review 2026-12-05, bug 4] The free-group pass is Task 1 only: Task 2 must not inherit
    // QuCirc::group_mode_default() (a process-wide static that a Task-1 call may have left
    // nonzero; main.cpp never sets it for Task 2).  See msi_circuit below.
    group_mode_ = 0;
}

VerifyResult QuCircT2::verify_input_circuit() const {
    // Re-use the base validation logic inline (Python duplicates it too).
    static const std::vector<std::string> header_prefixes = {
        "OPENQASM ", "include "};
    static const std::vector<std::string> register_prefixes = {
        "qreg ", "creg "};
    static const std::vector<std::string> operation_prefixes = {
        "h ", "s ", "cx ", "t ", "tdg ", "measure ", "barrier ",
        "ccx ", "ccz ", "cs ", "csdg "};  // [magic fork] non-T magic gates

    auto circuit_list = get_circuit_data();

    int t_count = 0, mmt_count = 0, nr_qregs = 0, q_count = 0;
    int n_cs = 0, n_ccz = 0;
    int header_count = 0, register_count = 0, operation_count = 0;

    for (const auto& line : circuit_list) {
        bool matched = false;
        for (const auto& p : header_prefixes)
            if (starts_with(line, p)) { ++header_count; matched = true; break; }
        if (!matched)
            for (const auto& p : register_prefixes)
                if (starts_with(line, p)) { ++register_count; matched = true; break; }
        if (!matched)
            for (const auto& p : operation_prefixes)
                if (starts_with(line, p)) { ++operation_count; matched = true; break; }

        if (starts_with(line, "t ") || starts_with(line, "tdg ")) ++t_count;
        else if (starts_with(line, "cs ") || starts_with(line, "csdg ")) ++n_cs;
        else if (starts_with(line, "ccz ") || starts_with(line, "ccx ")) ++n_ccz;
        else if (starts_with(line, "measure ")) ++mmt_count;
        else if (starts_with(line, "qreg ")) {
            auto lb = line.find('[');
            auto rb = line.find(']', lb);
            q_count = std::stoi(line.substr(lb + 1, rb - lb - 1));
            ++nr_qregs;
        }
    }

    const int n_gadgets = t_count + n_cs + n_ccz;
    int total = static_cast<int>(circuit_list.size());
    if (total != header_count + register_count + operation_count)
        throw NonCliffordTGenInputError();
    if (n_gadgets <= 0) throw StabilizerInputError();
    // Task 2 requires exactly 1 measurement
    if (mmt_count != 1) throw MeasurementInputError();
    if (!(register_count == 2 && nr_qregs == 1)) throw RegisterInputError();
    // Task 2: virtual gadgets must be in [1, #gadgets-1] (for Clifford+T input:
    // virtual qubits in [1, t_count-1], as in PBC_cpp_opt).  With max_magic the
    // selection happens after T-count optimization, in msi_circuit.
    if (max_magic_ < 0 && !(virtual_qubits_ > 0 && virtual_qubits_ < n_gadgets))
        throw VirtualQubitError();

    // Rename registers to q_stab / c_stab.
    std::string qreg_name, creg_name;
    int found = 0;
    for (const auto& line : circuit_list) {
        if (starts_with(line, "qreg ")) {
            auto sp = line.find(' ');
            auto lb = line.find('[');
            qreg_name = line.substr(sp + 1, lb - sp - 1);
            ++found;
        } else if (starts_with(line, "creg ")) {
            auto sp = line.find(' ');
            auto lb = line.find('[');
            creg_name = line.substr(sp + 1, lb - sp - 1);
            ++found;
        }
        if (found == 2) break;
    }

    rename_registers(circuit_list, qreg_name, creg_name);   // [review 2026-12-05, bug 8]

    // [review 2026-12-05, bug 3] Task 2 has exactly one readout and returns one probability, so
    // the classical bit it is written to carries no information.  Normalise it to c_stab[0]:
    // the samplers look for the readout under that name (run_one_hybrid_sample*), and
    // msi_circuit gives the virtual gadgets the bits c_stab[1..v].  A circuit ending in
    // "measure q[2] -> c[2];" used to throw "readout c_stab[0] not found" (or to share its
    // bit with a virtual gadget).  Lines already written to c_stab[0] are left untouched.
    for (auto& line : circuit_list) {
        if (!starts_with(line, "measure ")) continue;
        const auto arrow = line.find("->");
        if (arrow == std::string::npos) throw MeasurementInputError();
        auto tb = line.find_first_not_of(" \t", arrow + 2);
        const auto semi = line.find(';', arrow);
        if (tb == std::string::npos || semi == std::string::npos) throw MeasurementInputError();
        if (line.compare(tb, semi - tb, "c_stab[0]") != 0)
            line = line.substr(0, arrow) + "-> c_stab[0];\n";
    }
    hoist_final_measurements(circuit_list);   // [B1 fix, 2026-12-02]

    return {expand_magic_gates(circuit_list), q_count, t_count, mmt_count, n_cs, n_ccz};
}

MsiResult QuCircT2::msi_circuit(const std::string& msi_file_loc,
                                const std::string& msi_file_name,
                                bool use_h_gadget) const {
    ++g_compile_count;                         // [review 2026-12-05, P1.2]
    // (Task 2 rejects rotations: rz/p/u1 are not in its gate whitelist.)
    auto [circuit_list, q_count, t_count, mmt_count, n_cs, n_ccz, n_rot_unused] =
        verify_input_circuit();
    (void)n_rot_unused;
    if (use_h_gadget && n_cs + n_ccz > 0)
        throw TOnlyPathError("--h-gadget");

    // H-gadgetization: replace internal H gates with ancilla gadgets.
    HGadgetResult hg_result;
    if (use_h_gadget) {
        hg_result = gadgetize_internal_h(circuit_list, q_count);
        circuit_list = std::move(hg_result.circuit_list);
        q_count = hg_result.expanded_q_count;
    }

    // Pre-MSI T-count optimization: commute and merge T/Tdg gates.
    if (!skip_t_opt_) optimize_t_count(circuit_list, t_count);

    // [review 2026-12-05, bug 4] No free-group pass in Task 2.  The block that stood here ran
    // free_group_pass whenever group_mode_ was nonzero, i.e. whenever an earlier Task-1 call in
    // the same process had left QuCirc::group_mode_default() set (library and test use; the
    // CLI prints "ignored" and never sets it): the pass added auxiliary measurements, shifted
    // the virtual gadgets' c_stab indices, and its statistics were dropped.  The constructor
    // now clears the inherited mode; an explicit set_group_mode() on a QuCircT2 is refused.
    if (group_mode_ > 0)
        throw std::invalid_argument(
            "--merge-commuting / --free-groups / --two-sided / --reorder are Task 1 only "
            "(not supported with --vq / --max-magic; --cap applies its own pass)");

    // Insert deferred H-gadget measurements and Z-corrections.
    if (use_h_gadget && hg_result.num_ancillas > 0) {
        insert_h_gadget_measurements(circuit_list, hg_result);
        mmt_count += hg_result.num_ancillas;
    }

    int cx_count = 0, hs_count = 0;
    for (const auto& line : circuit_list) {
        if (starts_with(line, "cx ")) ++cx_count;
        else if (starts_with(line, "h ") || starts_with(line, "s ")) ++hs_count;
    }

    // [2b S1.4, 2026-12-03] Free-gadget pass BEFORE the virtual gadgets are chosen, so that
    // --vq / --max-magic act on the gadgets that remain.  A probe gadgetization (all
    // gadgets physical, corrections omitted: the reference branch ignores them) gives the
    // free set; the corresponding T/T† lines are deleted from the circuit, which leaves the
    // output law unchanged (review §5b).  T/T†-only circuits without --h-gadget.
    int free_pass = -1;
    std::vector<int> free_removed;
    std::string free_skip;
    if (free_gadgets_) {
        if (n_cs + n_ccz > 0) {
            free_pass = 0;
            free_skip = "circuit has CS/CCZ gadgets (T/Tdg only so far)";
        } else if (use_h_gadget) {
            free_pass = 0;
            free_skip = "--h-gadget";
        } else {
            MsiResult probe{};
            probe.q_count = q_count;
            probe.t_count = t_count;
            int k = 0;
            for (const auto& line : circuit_list) {
                if (starts_with(line, "t ") || starts_with(line, "tdg ")) {
                    const std::string ks = std::to_string(k);
                    probe.circuit_list.push_back("cx " + gate_operands(line).at(0) + ",q_magic[" +
                                                 ks + "];\n");
                    probe.circuit_list.push_back("measure q_magic[" + ks + "] -> c_magic[" + ks +
                                                 "];\n");
                    probe.magic_blocks.push_back(
                        {starts_with(line, "t ") ? GadgetKind::T : GadgetKind::Tdg, k, 1});
                    if (starts_with(line, "tdg ")) probe.tdg_indices.push_back(k);
                    ++k;
                } else {
                    probe.circuit_list.push_back(line);
                }
            }
            probe.n_t = k;
            remove_free_gadgets(probe, &free_removed);
            std::vector<char> gone(k, 0);
            for (int g : free_removed) gone[g] = 1;
            std::vector<std::string> kept;
            int j = 0;
            for (const auto& line : circuit_list) {
                if (starts_with(line, "t ") || starts_with(line, "tdg "))
                    if (gone[j++]) continue;
                kept.push_back(line);
            }
            circuit_list = std::move(kept);
            t_count -= static_cast<int>(free_removed.size());
            free_pass = static_cast<int>(free_removed.size());
        }
    }

    // [magic fork] Gadget list (circuit order, after T-count optimization).
    struct GadgetSite { GadgetKind kind; int size; bool is_virtual; };
    std::vector<GadgetSite> sites;
    for (const auto& line : circuit_list) {
        GadgetKind kind;
        if (starts_with(line, "t "))         kind = GadgetKind::T;
        else if (starts_with(line, "tdg "))  kind = GadgetKind::Tdg;
        else if (starts_with(line, "cs "))   kind = GadgetKind::CS;
        else if (starts_with(line, "csdg ")) kind = GadgetKind::CSdg;
        else if (starts_with(line, "ccz "))  kind = GadgetKind::CCZ;
        else continue;
        sites.push_back({kind, gadget_size(kind), false});
    }
    const int n_t = t_count;                       // T count after optimization
    const int t_total = n_t + 2 * n_cs + 3 * n_ccz; // all magic qubits

    // Choose virtual gadgets.
    //   max_magic_ < 0 : the first virtual_qubits_ gadgets in circuit order
    //                    (PBC_cpp_opt semantics for Clifford+T input);
    //   max_magic_ >= 0: virtualize the set of gadgets that leaves at most
    //                    max_magic_ physical magic qubits with the smallest sample
    //                    overhead prod l1^2 (exact; earliest gadgets per class).
    if (max_magic_ < 0) {
        // T-count optimization may have removed gadgets after the [1, n-1] check in
        // verify; virtualizing ALL remaining gadgets (purely classical estimate) is
        // allowed, as in PBC_cpp_opt; more than all is an error (PBC_cpp_opt would
        // emit a negative-size q_magic register).
        if (virtual_qubits_ > static_cast<int>(sites.size())) throw VirtualQubitError();
        for (int g = 0; g < virtual_qubits_; ++g) sites[g].is_virtual = true;
    } else {
        // [M4] Exact minimum: the sample count scales as prod l1^2 over the virtual
        // gadgets, and gadgets of one class (T-type, CS-type, CCZ) are interchangeable,
        // so enumerate how many of each class to virtualize such that at least
        // `need` magic qubits are saved, minimizing sum log(l1^2).  Ties -> fewer
        // virtual qubits.  Within a class the earliest gadgets are taken.
        // (The M3 rule "cheapest per saved qubit first" could overshoot: saving 4
        //  qubits from {T, CCZ, CCZ} took both CCZs, x42.7 samples, instead of CCZ+T, x13.1.)
        const int need = t_total - max_magic_;
        auto cls = [](GadgetKind k) { return is_t_like(k) ? 0 : (k == GadgetKind::CCZ ? 2 : 1); };
        int avail[3] = {0, 0, 0};
        double lcost[3] = {0, 0, 0};
        for (const auto& g : sites) {
            ++avail[cls(g.kind)];
            lcost[cls(g.kind)] = std::log(virtual_decomp(g.kind).l1_sq);
        }
        int best_n[3] = {0, 0, 0};
        double best_cost = 0;
        int best_saved = 0;
        bool found = false;
        if (need > 0) {
            for (int n2 = 0; n2 <= avail[2]; ++n2)
                for (int n1 = 0; n1 <= avail[1]; ++n1) {
                    int rest = need - 3 * n2 - 2 * n1;
                    int n0 = std::max(0, rest);
                    if (n0 > avail[0]) continue;
                    double cost = n0 * lcost[0] + n1 * lcost[1] + n2 * lcost[2];
                    int saved = n0 + 2 * n1 + 3 * n2;
                    if (!found || cost < best_cost - 1e-12 ||
                        (cost < best_cost + 1e-12 && saved < best_saved)) {
                        found = true; best_cost = cost; best_saved = saved;
                        best_n[0] = n0; best_n[1] = n1; best_n[2] = n2;
                    }
                    if (rest <= 0) break;   // more of class 1 only adds cost
                }
        }
        for (auto& g : sites) {
            int c = cls(g.kind);
            if (best_n[c] > 0) { g.is_virtual = true; --best_n[c]; }
        }
    }
    int n_virtual_qubits = 0, n_virtual_gadgets = 0;
    for (const auto& g : sites)
        if (g.is_virtual) { n_virtual_qubits += g.size; ++n_virtual_gadgets; }
    if (n_virtual_gadgets == 0) {
        if (free_pass > 0)                  // [2b S1.4]
            throw std::runtime_error(
                "after deleting " + std::to_string(free_pass) + " free gadget(s) (--free-gadgets) "
                "the circuit needs no virtual gadget (" + std::to_string(t_total) +
                " magic qubits left): use Task 1");
        throw VirtualQubitError();
    }
    const int t_magic = t_total - n_virtual_qubits;

    // Expand q_stab / c_stab by the virtual qubits; add q_magic / c_magic.
    for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
        if (starts_with(circuit_list[i], "qreg ")) {
            auto lb = circuit_list[i].find('[');
            circuit_list[i] = circuit_list[i].substr(0, lb + 1) +
                std::to_string(q_count + n_virtual_qubits) + "];\n";
        }
        if (starts_with(circuit_list[i], "creg ")) {
            auto lb = circuit_list[i].find('[');
            circuit_list[i] = circuit_list[i].substr(0, lb + 1) +
                std::to_string(mmt_count + n_virtual_qubits) + "];\n";
            circuit_list.insert(circuit_list.begin() + i,
                "qreg q_magic[" + std::to_string(t_magic) + "];\n");
            circuit_list.insert(circuit_list.begin() + i + 2,
                "creg c_magic[" + std::to_string(t_magic) + "];\n");
            break;
        }
    }

    // Replace magic gates with gadgets.  Virtual gadgets use fresh q_stab qubits
    // q_stab[q_count + o ..] measured into c_stab[mmt_count + o ..]; physical ones
    // use q_magic / c_magic.
    int site = 0, v_off = 0, p_off = 0, k = 0;
    std::vector<int> tdg_indices;
    std::vector<MagicBlock> magic_blocks, virtual_blocks;
    for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
        const auto& line = circuit_list[i];
        bool magic = starts_with(line, "t ") || starts_with(line, "tdg ") ||
                     starts_with(line, "cs ") || starts_with(line, "csdg ") ||
                     starts_with(line, "ccz ");
        if (!magic) continue;
        const GadgetSite& g = sites.at(site++);
        std::vector<std::string> data = gate_operands(line), mq, cb;
        if (g.is_virtual) {
            for (int j = 0; j < g.size; ++j) {
                mq.push_back("q_stab[" + std::to_string(q_count + v_off + j) + "]");
                cb.push_back("c_stab[" + std::to_string(mmt_count + v_off + j) + "]");
            }
            virtual_blocks.push_back({g.kind, q_count + v_off, g.size});
            v_off += g.size;
        } else {
            for (int j = 0; j < g.size; ++j) {
                mq.push_back("q_magic[" + std::to_string(p_off + j) + "]");
                cb.push_back("c_magic[" + std::to_string(p_off + j) + "]");
            }
            magic_blocks.push_back({g.kind, p_off, g.size});
            p_off += g.size;
        }
        if (g.kind == GadgetKind::Tdg) tdg_indices.push_back(k);
        auto lines = emit_gadget(g.kind, data, mq, cb);
        circuit_list[i] = lines[0];
        circuit_list.insert(circuit_list.begin() + i + 1, lines.begin() + 1, lines.end());
        ++k;
        i += static_cast<int>(lines.size()) - 1;
    }

    // Write output file
    if (!msi_file_loc.empty()) {
        std::string out_name = msi_file_name;
        if (out_name.size() < 5 || out_name.substr(out_name.size() - 5) != ".qasm")
            out_name += ".qasm";

        std::ofstream out(msi_file_loc + out_name);
        if (out.is_open()) {
            for (const auto& line : circuit_list)
                out << line;
        }
    }

    int nr_mmts = mmt_count + t_total;
    MsiResult res{circuit_list, q_count, t_total, cx_count, hs_count, nr_mmts, tdg_indices,
                  magic_blocks, n_t, n_cs, n_ccz, virtual_blocks, n_virtual_qubits};
    res.free_pass = free_pass;                 // [2b S1.4]
    res.free_removed = std::move(free_removed);
    res.free_skip = free_skip;
    return res;
}
