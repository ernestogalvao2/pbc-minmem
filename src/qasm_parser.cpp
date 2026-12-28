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
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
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

// Operands of "<gate> q_stab[a],q_stab[b],...;" as trimmed strings "q_stab[a]".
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
        std::string tok = args.substr(p, c - p);
        size_t a = tok.find_first_not_of(" \t");
        size_t b = tok.find_last_not_of(" \t");
        ops.push_back(a == std::string::npos ? std::string() : tok.substr(a, b - a + 1));
        p = c + 1;
    }
    return ops;
}

namespace {

inline std::string trim_ws(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

inline bool is_ident_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool is_ident_char(char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

inline bool is_valid_ident(std::string_view s) {
    if (s.empty() || !is_ident_start(s[0])) return false;
    for (size_t i = 1; i < s.size(); ++i)
        if (!is_ident_char(s[i])) return false;
    return true;
}

inline bool parse_nonneg_int_exact(std::string_view s, int& out) {
    if (s.empty()) return false;
    for (char c : s) if (c < '0' || c > '9') return false;
    long long v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) return false;
    if (v < 0 || v > 1000000) return false;
    out = static_cast<int>(v);
    return true;
}

// Parse "<ident>[<idx>]" strictly with no surrounding spaces.
inline bool parse_reg_indexed(std::string_view tok, std::string& reg, int& idx) {
    const auto lb = tok.find('[');
    if (lb == std::string_view::npos || tok.empty() || tok.back() != ']') return false;
    const std::string_view r = tok.substr(0, lb);
    const std::string_view num = tok.substr(lb + 1, tok.size() - lb - 2);
    if (!is_valid_ident(r)) return false;
    if (!parse_nonneg_int_exact(num, idx)) return false;
    reg.assign(r);
    return true;
}

// Split raw physical lines into individual ';'-terminated statements, stripping
// UTF-8 BOM, '\r' (including CR-only line endings), '//' comments, and
// leading/trailing whitespace.
struct SourceStmt {
    std::string text;
    int line = 0;  // 1-based physical line number in original source
};

inline std::string fmt_loc(const std::string& source_label, int line) {
    if (line > 0) return source_label + ":" + std::to_string(line);
    return source_label;
}

// Throws NonCliffordTGenInputError if a non-empty statement lacks a trailing ';'.
std::vector<SourceStmt> normalize_raw_statements(const std::vector<std::string>& raw_lines,
                                                 const std::string& source_label) {
    // First split any raw entry containing '\r' (CR-only or mixed CRLF/CR) into
    // separate physical lines so '//' comment stripping never consumes subsequent lines.
    std::vector<std::string> phys_lines;
    phys_lines.reserve(raw_lines.size());
    for (const auto& raw : raw_lines) {
        size_t pos = 0;
        const size_t n = raw.size();
        while (pos < n) {
            const size_t cr = raw.find('\r', pos);
            if (cr == std::string::npos) {
                std::string piece = raw.substr(pos);
                if (!piece.empty() && piece.back() == '\n') piece.pop_back();
                phys_lines.push_back(std::move(piece));
                break;
            }
            phys_lines.push_back(raw.substr(pos, cr - pos));
            pos = cr + 1;
            if (pos < n && raw[pos] == '\n') ++pos;
        }
        if (raw.empty()) phys_lines.emplace_back();
    }

    std::vector<SourceStmt> stmts;
    stmts.reserve(phys_lines.size());
    bool first_line = true;
    for (size_t ln_idx = 0; ln_idx < phys_lines.size(); ++ln_idx) {
        const int line_no = static_cast<int>(ln_idx + 1);
        std::string line = phys_lines[ln_idx];
        if (first_line) {
            first_line = false;
            if (line.size() >= 3 &&
                static_cast<unsigned char>(line[0]) == 0xEF &&
                static_cast<unsigned char>(line[1]) == 0xBB &&
                static_cast<unsigned char>(line[2]) == 0xBF) {
                line.erase(0, 3);
            }
        }
        // Strip '//' comment outside double quotes.
        bool in_quote = false;
        for (size_t i = 0; i + 1 < line.size(); ++i) {
            if (line[i] == '"') in_quote = !in_quote;
            else if (!in_quote && line[i] == '/' && line[i + 1] == '/') {
                line.erase(i);
                break;
            }
        }
        // Split on ';' outside double quotes.
        size_t start = 0;
        in_quote = false;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '"') {
                in_quote = !in_quote;
            } else if (!in_quote && line[i] == ';') {
                std::string s = trim_ws(std::string_view(line).substr(start, i - start));
                if (!s.empty()) stmts.push_back({s + ";\n", line_no});
                start = i + 1;
            }
        }
        std::string tail = trim_ws(std::string_view(line).substr(start));
        if (!tail.empty()) {
            throw NonCliffordTGenInputError(
                fmt_loc(source_label, line_no) +
                ": missing ';' terminator in statement '" + tail + "'");
        }
    }
    return stmts;
}

static size_t find_matching_rparen(const std::string& s, size_t lp) {
    if (lp == std::string::npos || lp >= s.size() || s[lp] != '(') return std::string::npos;
    int depth = 0;
    for (size_t i = lp; i < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        else if (s[i] == ')') {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

// Validate and canonicalize every statement in a QASM circuit, returning the
// canonical statements (registers still using original names), register info,
// and gate/measurement counts.
struct ValidatedCircuit {
    std::vector<std::string> lines;
    std::string qreg_name;
    std::string creg_name;
    int q_count = 0;
    int c_count = 0;
    int t_count = 0;
    int n_cs = 0;
    int n_ccz = 0;
    int n_rot = 0;
    int mmt_count = 0;
    bool has_reset = false;
    bool has_pauli_noise = false;
};

ValidatedCircuit validate_and_canonicalize(const std::vector<SourceStmt>& stmts,
                                           const std::string& source_label,
                                           bool allow_rotations,
                                           bool require_single_measurement) {
    ValidatedCircuit vc;
    vc.lines.reserve(stmts.size());
    int nr_qregs = 0, nr_cregs = 0;

    // Pass 1: discover register declarations so forward references or ordering are clean.
    for (size_t idx = 0; idx < stmts.size(); ++idx) {
        const auto& st = stmts[idx];
        const std::string body = trim_ws(std::string_view(st.text).substr(0, st.text.size() - 2)); // strip ";\n"
        if (body.rfind("qreg", 0) == 0 && body.size() > 4 && (body[4] == ' ' || body[4] == '\t')) {
            std::string rest = trim_ws(std::string_view(body).substr(4));
            std::string rname;
            int rsize = 0;
            if (!parse_reg_indexed(rest, rname, rsize) || rsize < 1)
                throw RegisterInputError(fmt_loc(source_label, st.line) +
                                         ": malformed qreg declaration '" + body + "'");
            vc.qreg_name = rname;
            vc.q_count = rsize;
            ++nr_qregs;
        } else if (body.rfind("creg", 0) == 0 && body.size() > 4 && (body[4] == ' ' || body[4] == '\t')) {
            std::string rest = trim_ws(std::string_view(body).substr(4));
            std::string rname;
            int rsize = 0;
            if (!parse_reg_indexed(rest, rname, rsize) || rsize < 1)
                throw RegisterInputError(fmt_loc(source_label, st.line) +
                                         ": malformed creg declaration '" + body + "'");
            vc.creg_name = rname;
            vc.c_count = rsize;
            ++nr_cregs;
        }
    }

    if (nr_qregs != 1 || nr_cregs != 1 || vc.qreg_name == vc.creg_name)
        throw RegisterInputError(source_label +
                                 ": registers are not correctly specified (expected 1 qreg and 1 creg with distinct names)");

    auto check_qubit = [&](const std::string& tok, int line_no, const std::string& stmt) -> std::string {
        std::string rname;
        int qi = -1;
        if (!parse_reg_indexed(tok, rname, qi)) {
            throw NonCliffordTGenInputError(
                fmt_loc(source_label, line_no) + ": malformed qubit operand '" + tok +
                "' in '" + stmt + "'");
        }
        if (rname != vc.qreg_name) {
            throw NonCliffordTGenInputError(
                fmt_loc(source_label, line_no) + ": undeclared quantum register '" +
                rname + "' (declared: '" + vc.qreg_name + "') in '" + stmt + "'");
        }
        if (qi < 0 || qi >= vc.q_count) {
            throw NonCliffordTGenInputError(
                fmt_loc(source_label, line_no) + ": qubit index " + std::to_string(qi) +
                " out of range [0, " + std::to_string(vc.q_count - 1) + "] in '" + stmt + "'");
        }
        return vc.qreg_name + "[" + std::to_string(qi) + "]";
    };

    auto check_cbit = [&](const std::string& tok, int line_no, const std::string& stmt, int& out_ci) -> std::string {
        std::string rname;
        int ci = -1;
        if (!parse_reg_indexed(tok, rname, ci)) {
            throw NonCliffordTGenInputError(
                fmt_loc(source_label, line_no) + ": malformed classical operand '" + tok +
                "' in '" + stmt + "'");
        }
        if (rname != vc.creg_name) {
            throw NonCliffordTGenInputError(
                fmt_loc(source_label, line_no) + ": undeclared classical register '" +
                rname + "' (declared: '" + vc.creg_name + "') in '" + stmt + "'");
        }
        if (ci < 0 || ci >= vc.c_count) {
            throw NonCliffordTGenInputError(
                fmt_loc(source_label, line_no) + ": classical bit index " + std::to_string(ci) +
                " out of range [0, " + std::to_string(vc.c_count - 1) + "] in '" + stmt + "'");
        }
        out_ci = ci;
        return vc.creg_name + "[" + std::to_string(ci) + "]";
    };

    auto split_args = [](std::string_view s) {
        std::vector<std::string> out;
        size_t p = 0;
        while (p <= s.size()) {
            size_t c = s.find(',', p);
            if (c == std::string_view::npos) c = s.size();
            out.push_back(trim_ws(s.substr(p, c - p)));
            p = c + 1;
        }
        return out;
    };

    // Split comma-separated arguments respecting balanced (...) and "...".
    auto split_top_level_args = [](std::string_view s) {
        std::vector<std::string> out;
        size_t start = 0;
        int depth = 0;
        bool in_quote = false;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '"') {
                in_quote = !in_quote;
            } else if (!in_quote) {
                if (s[i] == '(') ++depth;
                else if (s[i] == ')') --depth;
                else if (s[i] == ',' && depth == 0) {
                    out.push_back(trim_ws(s.substr(start, i - start)));
                    start = i + 1;
                }
            }
        }
        out.push_back(trim_ws(s.substr(start)));
        return out;
    };

    auto emit_rz_angle = [&](double theta, const std::string& qtok,
                             const std::string& loc, const std::string& gname,
                             const std::string& expr_raw) {
        long long a = 0;
        double r = 0.0;
        int m = dyadic_angle(theta, &a, &r);
        if (m >= 0 && m <= 2) {
            int k = static_cast<int>((a << (2 - m)) % 8);  // theta = k * pi/4
            static const char* seq[8][3] = {
                {nullptr, nullptr, nullptr},
                {"t", nullptr, nullptr},
                {"s", nullptr, nullptr},
                {"s", "t", nullptr},
                {"s", "s", nullptr},
                {"s", "s", "t"},
                {"s", "s", "s"},
                {"tdg", nullptr, nullptr},
            };
            for (int g = 0; g < 3 && seq[k][g]; ++g) {
                const std::string op_s = seq[k][g];
                if (op_s == "t" || op_s == "tdg") ++vc.t_count;
                vc.lines.push_back(op_s + " " + qtok + ";\n");
            }
            return;
        }
        if (!allow_rotations) {
            throw NonCliffordTGenInputError(
                loc + ": " + gname + "(" + expr_raw +
                ") rotations are not supported in --vq/--max-magic mode (use --cap)");
        }
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17g", r);
        ++vc.n_rot;
        vc.lines.push_back("rz(" + std::string(buf) + ") " + qtok + ";\n");
    };

    auto angle_is_zero_mod_2pi = [](double theta) {
        long long a = 0;
        return dyadic_angle(theta, &a, nullptr) == 0 && a == 0;
    };

    auto emit_basis_to_z = [&](char p, const std::string& qtok) {
        if (p == 'X') {
            vc.lines.push_back("h " + qtok + ";\n");
        } else if (p == 'Y') {
            vc.lines.push_back("s " + qtok + ";\n");
            vc.lines.push_back("s " + qtok + ";\n");
            vc.lines.push_back("s " + qtok + ";\n");
            vc.lines.push_back("h " + qtok + ";\n");
        }
    };

    auto emit_basis_from_z = [&](char p, const std::string& qtok) {
        if (p == 'X') {
            vc.lines.push_back("h " + qtok + ";\n");
        } else if (p == 'Y') {
            vc.lines.push_back("h " + qtok + ";\n");
            vc.lines.push_back("s " + qtok + ";\n");
        }
    };

    auto parse_angle_checked = [&](const std::string& expr, const std::string& loc) -> double {
        try {
            double v = parse_angle(expr);
            if (!std::isfinite(v))
                throw NonCliffordTGenInputError(loc + ": non-finite angle '" + expr + "'");
            return v;
        } catch (const NonCliffordTGenInputError&) {
            throw;
        } catch (const std::exception& e) {
            throw NonCliffordTGenInputError(loc + ": " + e.what());
        }
    };

    std::set<int> used_cbits;
    for (size_t idx = 0; idx < stmts.size(); ++idx) {
        const int line_no = stmts[idx].line;
        const std::string loc = fmt_loc(source_label, line_no);
        const std::string body = trim_ws(std::string_view(stmts[idx].text).substr(0, stmts[idx].text.size() - 2));

        // Header: OPENQASM 2.0;
        if (body.rfind("OPENQASM", 0) == 0 && body.size() > 8 && (body[8] == ' ' || body[8] == '\t')) {
            std::string ver = trim_ws(std::string_view(body).substr(8));
            if (ver != "2.0") {
                throw NonCliffordTGenInputError(
                    loc + ": unsupported OPENQASM version '" + ver + "' (only 2.0 is supported)");
            }
            vc.lines.push_back("OPENQASM 2.0;\n");
            continue;
        }
        if (body.rfind("include", 0) == 0 && body.size() > 7 && (body[7] == ' ' || body[7] == '\t')) {
            std::string rest = trim_ws(std::string_view(body).substr(7));
            if (rest.size() < 2 || rest.front() != '"' || rest.back() != '"') {
                throw NonCliffordTGenInputError(
                    loc + ": malformed include statement '" + body + "'");
            }
            vc.lines.push_back("include " + rest + ";\n");
            continue;
        }
        if (body.rfind("qreg", 0) == 0 && body.size() > 4 && (body[4] == ' ' || body[4] == '\t')) {
            vc.lines.push_back("qreg " + vc.qreg_name + "[" + std::to_string(vc.q_count) + "];\n");
            continue;
        }
        if (body.rfind("creg", 0) == 0 && body.size() > 4 && (body[4] == ' ' || body[4] == '\t')) {
            vc.lines.push_back("creg " + vc.creg_name + "[" + std::to_string(vc.c_count) + "];\n");
            continue;
        }
        if (body == "barrier" || (body.rfind("barrier", 0) == 0 && body.size() > 7 && (body[7] == ' ' || body[7] == '\t'))) {
            if (body.size() > 7) {
                std::string rest = trim_ws(std::string_view(body).substr(7));
                if (!rest.empty()) {
                    for (const auto& tok : split_args(rest)) {
                        if (tok != vc.qreg_name) (void)check_qubit(tok, line_no, body);
                    }
                }
            }
            vc.lines.push_back(body + ";\n");
            continue;
        }
        if (body.rfind("measure", 0) == 0 && body.size() > 7 && (body[7] == ' ' || body[7] == '\t')) {
            const auto arrow = body.find("->");
            if (arrow == std::string::npos) {
                throw NonCliffordTGenInputError(
                    loc + ": malformed measure statement '" + body + "'");
            }
            std::string lhs = trim_ws(std::string_view(body).substr(7, arrow - 7));
            std::string rhs = trim_ws(std::string_view(body).substr(arrow + 2));
            std::string qtok = check_qubit(lhs, line_no, body);
            int ci = -1;
            std::string ctok = check_cbit(rhs, line_no, body, ci);
            if (!used_cbits.insert(ci).second) {
                throw MeasurementInputError(
                    loc + ": duplicate measurement target " + ctok + " in '" + body + "'");
            }
            ++vc.mmt_count;
            vc.lines.push_back("measure " + qtok + " -> " + ctok + ";\n");
            continue;
        }
        // Parameterized unitary gates:
        //   1-qubit: rz/p/u1(a), rx(a), ry(a), u2(phi,lam), u/u3(theta,phi,lam)
        //   2-qubit: rzz(a), rxx(a), ryy(a)
        //   k-qubit: rpauli(a, "[+-]P0...Pk-1") q0,...,qk-1
        {
            const auto lp = body.find('(');
            const auto sp0 = body.find_first_of(" \t");
            if (lp != std::string::npos && (sp0 == std::string::npos || lp < sp0)) {
                const std::string gname = body.substr(0, lp);
                const bool is_param_unitary =
                    (gname == "rz" || gname == "p" || gname == "u1" ||
                     gname == "rx" || gname == "ry" ||
                     gname == "u" || gname == "u2" || gname == "u3" ||
                     gname == "rzz" || gname == "rxx" || gname == "ryy" ||
                     gname == "rpauli");
                if (is_param_unitary) {
                    int depth = 0;
                    bool in_q = false;
                    size_t rp = std::string::npos;
                    for (size_t i = lp; i < body.size(); ++i) {
                        if (body[i] == '"') {
                            in_q = !in_q;
                        } else if (!in_q) {
                            if (body[i] == '(') ++depth;
                            else if (body[i] == ')') {
                                --depth;
                                if (depth == 0) { rp = i; break; }
                            }
                        }
                    }
                    if (rp == std::string::npos) {
                        throw NonCliffordTGenInputError(
                            loc + ": unmatched '(' in '" + body + "'");
                    }
                    const std::string param_raw =
                        trim_ws(std::string_view(body).substr(lp + 1, rp - lp - 1));
                    auto params = split_top_level_args(param_raw);
                    std::string rest = trim_ws(std::string_view(body).substr(rp + 1));
                    auto ops = split_args(rest);

                    auto check_distinct_qubits = [&](size_t want_arity) {
                        if (ops.size() != want_arity) {
                            throw NonCliffordTGenInputError(
                                loc + ": " + gname + " expects " + std::to_string(want_arity) +
                                " operand(s), got " + std::to_string(ops.size()) + " in '" + body + "'");
                        }
                        std::vector<std::string> qs;
                        qs.reserve(ops.size());
                        for (const auto& tok : ops) qs.push_back(check_qubit(tok, line_no, body));
                        for (size_t a = 0; a < qs.size(); ++a)
                            for (size_t b = a + 1; b < qs.size(); ++b)
                                if (qs[a] == qs[b]) throw RepeatedOperandError(loc + ": " + body);
                        return qs;
                    };

                    if (gname == "rz" || gname == "p" || gname == "u1") {
                        if (params.size() != 1)
                            throw NonCliffordTGenInputError(loc + ": " + gname + " expects 1 angle in '" + body + "'");
                        double theta = parse_angle_checked(params[0], loc);
                        auto qs = check_distinct_qubits(1);
                        emit_rz_angle(theta, qs[0], loc, gname, params[0]);
                        continue;
                    }
                    if (gname == "rx" || gname == "ry") {
                        if (params.size() != 1)
                            throw NonCliffordTGenInputError(loc + ": " + gname + " expects 1 angle in '" + body + "'");
                        double theta = parse_angle_checked(params[0], loc);
                        auto qs = check_distinct_qubits(1);
                        if (!angle_is_zero_mod_2pi(theta)) {
                            const char axis = (gname == "rx") ? 'X' : 'Y';
                            emit_basis_to_z(axis, qs[0]);
                            emit_rz_angle(theta, qs[0], loc, gname, params[0]);
                            emit_basis_from_z(axis, qs[0]);
                        }
                        continue;
                    }
                    if (gname == "u2" || gname == "u3" || gname == "u") {
                        const size_t want_p = (gname == "u2") ? 2 : 3;
                        if (params.size() != want_p) {
                            throw NonCliffordTGenInputError(
                                loc + ": " + gname + " expects " + std::to_string(want_p) +
                                " angle(s) in '" + body + "'");
                        }
                        constexpr double kHalfPi = 3.14159265358979323846 / 2.0;
                        double theta = (gname == "u2") ? kHalfPi : parse_angle_checked(params[0], loc);
                        double phi   = parse_angle_checked(params[gname == "u2" ? 0 : 1], loc);
                        double lam   = parse_angle_checked(params[gname == "u2" ? 1 : 2], loc);
                        auto qs = check_distinct_qubits(1);
                        // U3(theta, phi, lam) = e^{i(phi+lam)/2} Rz(phi) Ry(theta) Rz(lam)
                        emit_rz_angle(lam, qs[0], loc, gname, params[gname == "u2" ? 1 : 2]);
                        if (!angle_is_zero_mod_2pi(theta)) {
                            emit_basis_to_z('Y', qs[0]);
                            emit_rz_angle(theta, qs[0], loc, gname, gname == "u2" ? "pi/2" : params[0]);
                            emit_basis_from_z('Y', qs[0]);
                        }
                        emit_rz_angle(phi, qs[0], loc, gname, params[gname == "u2" ? 0 : 1]);
                        continue;
                    }
                    if (gname == "rzz" || gname == "rxx" || gname == "ryy") {
                        if (params.size() != 1)
                            throw NonCliffordTGenInputError(loc + ": " + gname + " expects 1 angle in '" + body + "'");
                        double theta = parse_angle_checked(params[0], loc);
                        auto qs = check_distinct_qubits(2);
                        if (!angle_is_zero_mod_2pi(theta)) {
                            const char axis = (gname == "rxx") ? 'X' : (gname == "ryy" ? 'Y' : 'Z');
                            emit_basis_to_z(axis, qs[0]);
                            emit_basis_to_z(axis, qs[1]);
                            vc.lines.push_back("cx " + qs[0] + "," + qs[1] + ";\n");
                            emit_rz_angle(theta, qs[1], loc, gname, params[0]);
                            vc.lines.push_back("cx " + qs[0] + "," + qs[1] + ";\n");
                            emit_basis_from_z(axis, qs[0]);
                            emit_basis_from_z(axis, qs[1]);
                        }
                        continue;
                    }
                    if (gname == "rpauli") {
                        if (params.size() != 2) {
                            throw NonCliffordTGenInputError(
                                loc + ": rpauli expects 2 parameters (angle, pauli_string) in '" + body + "'");
                        }
                        double theta = parse_angle_checked(params[0], loc);
                        std::string pstr = params[1];
                        if (pstr.size() >= 2 &&
                            ((pstr.front() == '"' && pstr.back() == '"') ||
                             (pstr.front() == '\'' && pstr.back() == '\''))) {
                            pstr = trim_ws(std::string_view(pstr).substr(1, pstr.size() - 2));
                        }
                        if (!pstr.empty() && (pstr[0] == '+' || pstr[0] == '-')) {
                            if (pstr[0] == '-') theta = -theta;
                            pstr.erase(0, 1);
                        }
                        if (pstr.empty()) {
                            throw NonCliffordTGenInputError(
                                loc + ": empty Pauli string in '" + body + "'");
                        }
                        for (char& c : pstr) {
                            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                            if (c != 'I' && c != 'X' && c != 'Y' && c != 'Z') {
                                throw NonCliffordTGenInputError(
                                    loc + ": invalid Pauli character '" + std::string(1, c) +
                                    "' in '" + body + "'");
                            }
                        }
                        auto qs = check_distinct_qubits(pstr.size());
                        std::vector<size_t> active;
                        active.reserve(pstr.size());
                        for (size_t i = 0; i < pstr.size(); ++i)
                            if (pstr[i] != 'I') active.push_back(i);
                        if (!active.empty() && !angle_is_zero_mod_2pi(theta)) {
                            for (size_t idx_a : active) emit_basis_to_z(pstr[idx_a], qs[idx_a]);
                            const std::string& target = qs[active.back()];
                            for (size_t j = 0; j + 1 < active.size(); ++j)
                                vc.lines.push_back("cx " + qs[active[j]] + "," + target + ";\n");
                            emit_rz_angle(theta, target, loc, gname, params[0]);
                            for (size_t j = active.size() - 1; j-- > 0;)
                                vc.lines.push_back("cx " + qs[active[j]] + "," + target + ";\n");
                            for (size_t idx_a : active) emit_basis_from_z(pstr[idx_a], qs[idx_a]);
                        }
                        continue;
                    }
                }
            }
        }
        // [E1] Native mid-circuit reset: reset q[i];
        if (body.rfind("reset", 0) == 0 && body.size() > 5 && (body[5] == ' ' || body[5] == '\t')) {
            std::string rest = trim_ws(std::string_view(body).substr(5));
            auto ops = split_args(rest);
            if (ops.size() != 1) {
                throw NonCliffordTGenInputError(
                    loc + ": reset expects 1 operand in '" + body + "'");
            }
            std::string qtok = check_qubit(ops[0], line_no, body);
            vc.has_reset = true;
            vc.lines.push_back("reset " + qtok + ";\n");
            continue;
        }
        // [E5] Per-shot stochastic Pauli noise: x_err(p), y_err(p), z_err(p), depol1(p), pauli_noise(px,py,pz)
        if (body.rfind("x_err(", 0) == 0 || body.rfind("y_err(", 0) == 0 ||
            body.rfind("z_err(", 0) == 0 || body.rfind("depol1(", 0) == 0 ||
            body.rfind("pauli_noise(", 0) == 0) {
            const auto lp = body.find('(');
            const auto rp = body.find(')', lp);
            if (rp == std::string::npos) {
                throw NonCliffordTGenInputError(
                    loc + ": unmatched '(' in '" + body + "'");
            }
            std::string gname = body.substr(0, lp);
            auto ptoks = split_args(std::string_view(body).substr(lp + 1, rp - lp - 1));
            double px = 0.0, py = 0.0, pz = 0.0;
            auto parse_strict_prob = [&](const std::string& raw) -> double {
                const std::string s = trim_ws(raw);
                if (s.empty())
                    throw NonCliffordTGenInputError(loc + ": empty probability in '" + body + "'");
                size_t pos = 0;
                double v = 0.0;
                try {
                    v = std::stod(s, &pos);
                } catch (const std::exception&) {
                    throw NonCliffordTGenInputError(loc + ": invalid numeric probability '" + s + "' in '" + body + "'");
                }
                if (pos != s.size() || !std::isfinite(v))
                    throw NonCliffordTGenInputError(loc + ": invalid numeric probability '" + s + "' in '" + body + "'");
                return v;
            };
            if (gname == "pauli_noise") {
                if (ptoks.size() != 3)
                    throw NonCliffordTGenInputError(loc + ": pauli_noise expects 3 probabilities in '" + body + "'");
                px = parse_strict_prob(ptoks[0]);
                py = parse_strict_prob(ptoks[1]);
                pz = parse_strict_prob(ptoks[2]);
            } else {
                if (ptoks.size() != 1)
                    throw NonCliffordTGenInputError(loc + ": " + gname + " expects 1 probability in '" + body + "'");
                double p = parse_strict_prob(ptoks[0]);
                if (gname == "x_err") px = p;
                else if (gname == "y_err") py = p;
                else if (gname == "z_err") pz = p;
                else { px = py = pz = p / 3.0; }
            }
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
                px < 0.0 || py < 0.0 || pz < 0.0 || (px + py + pz) > 1.0 + 1e-12) {
                throw NonCliffordTGenInputError(loc + ": invalid Pauli noise probabilities in '" + body + "'");
            }
            std::string rest = trim_ws(std::string_view(body).substr(rp + 1));
            auto ops = split_args(rest);
            if (ops.size() != 1) {
                throw NonCliffordTGenInputError(loc + ": " + gname + " expects 1 qubit operand in '" + body + "'");
            }
            std::string qtok = check_qubit(ops[0], line_no, body);
            char buf[128];
            std::snprintf(buf, sizeof buf, "pauli_noise(%.17g,%.17g,%.17g) ", px, py, pz);
            vc.has_pauli_noise = true;
            vc.lines.push_back(std::string(buf) + qtok + ";\n");
            continue;
        }

        // Standard named gate: "<op> <args>"
        const auto sp = body.find_first_of(" \t");
        if (sp == std::string::npos) {
            throw NonCliffordTGenInputError(
                loc + ": illegal operation '" + body + "'");
        }
        std::string op = body.substr(0, sp);
        std::string rest = trim_ws(std::string_view(body).substr(sp + 1));
        auto ops = split_args(rest);

        if (op == "id") {
            if (ops.size() != 1) {
                throw NonCliffordTGenInputError(
                    loc + ": gate 'id' expects 1 operand(s), got " + std::to_string(ops.size()) +
                    " in '" + body + "'");
            }
            (void)check_qubit(ops[0], line_no, body);
            continue;
        }
        size_t expected_arity = 0;
        if (op == "h" || op == "s" || op == "t" || op == "tdg") {
            expected_arity = 1;
            if (op == "t" || op == "tdg") ++vc.t_count;
        } else if (op == "cx" || op == "cs" || op == "csdg") {
            expected_arity = 2;
            if (op == "cs" || op == "csdg") ++vc.n_cs;
        } else if (op == "ccz" || op == "ccx") {
            expected_arity = 3;
            ++vc.n_ccz;
        } else {
            throw NonCliffordTGenInputError(
                loc + ": illegal operation '" + op + "' in '" + body + "'");
        }

        if (ops.size() != expected_arity) {
            throw NonCliffordTGenInputError(
                loc + ": gate '" + op + "' expects " +
                std::to_string(expected_arity) + " operand(s), got " + std::to_string(ops.size()) +
                " in '" + body + "'");
        }
        std::vector<std::string> checked;
        checked.reserve(ops.size());
        for (const auto& tok : ops) checked.push_back(check_qubit(tok, line_no, body));
        for (size_t a = 0; a < checked.size(); ++a) {
            for (size_t b = a + 1; b < checked.size(); ++b) {
                if (checked[a] == checked[b]) throw RepeatedOperandError(loc + ": " + body);
            }
        }
        std::string canon = op + " " + checked[0];
        for (size_t a = 1; a < checked.size(); ++a) canon += "," + checked[a];
        canon += ";\n";
        vc.lines.push_back(std::move(canon));
    }

    if (vc.t_count + vc.n_cs + vc.n_ccz + vc.n_rot <= 0 && !vc.has_pauli_noise)
        throw StabilizerInputError();
    if (require_single_measurement) {
        if (vc.mmt_count != 1) {
            throw MeasurementInputError(
                "Task 2 requires exactly 1 measurement (found " + std::to_string(vc.mmt_count) + ")");
        }
    } else if (vc.mmt_count <= 0) {
        throw MeasurementInputError();
    }
    return vc;
}

void check_msi_not_overwriting_input(const std::string& input_path,
                                     bool from_text,
                                     bool from_lines,
                                     const std::string& out_path) {
    if (from_text || from_lines || input_path.empty()) return;
    std::error_code ec;
    if (std::filesystem::exists(out_path, ec) &&
        std::filesystem::equivalent(input_path, out_path, ec)) {
        throw std::runtime_error(
            "MSI output path '" + out_path +
            "' would overwrite the input circuit; pass --msi-name or --work-dir");
    }
}

}  // namespace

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
            auto lp = line.find('('), rp = find_matching_rparen(line, lp);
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

// Standard OpenQASM 2.0 (qelib1.inc) Clifford gates that the pipelines have no native line
// for: rewritten on load, exact up to a global phase:
//   x a    = h a; s a; s a; h a          y a    = h a; s a; s a; h a; s a; s a  (Z X = i Y)
//   z a    = s a; s a                    sdg a  = s a; s a; s a
//   sx a   = h a; s a; h a               sxdg a = h a; s a; s a; s a; h a
//   cz a,b = h b; cx a,b; h b            cy a,b = sdg b; cx a,b; s b            (S CX S^dag = CY)
//   swap a,b = cx a,b; cx b,a; cx a,b
// Runs on the raw input lines (original register names), before the gate whitelist; circuits
// without these gates are returned unchanged.
static std::vector<SourceStmt> expand_clifford_aliases(const std::vector<SourceStmt>& circuit_list,
                                                       const std::string& source_label) {
    auto sw = [](const std::string& a, const char* p) { return a.rfind(p, 0) == 0; };
    std::vector<SourceStmt> out;
    out.reserve(circuit_list.size());
    for (const auto& st : circuit_list) {
        const std::string& line = st.text;
        const int ln = st.line;
        const bool one = sw(line, "x ") || sw(line, "x\t") ||
                         sw(line, "y ") || sw(line, "y\t") ||
                         sw(line, "z ") || sw(line, "z\t") ||
                         sw(line, "sdg ") || sw(line, "sdg\t") ||
                         sw(line, "sx ") || sw(line, "sx\t") ||
                         sw(line, "sxdg ") || sw(line, "sxdg\t");
        const bool two = sw(line, "cz ") || sw(line, "cz\t") ||
                         sw(line, "cy ") || sw(line, "cy\t") ||
                         sw(line, "swap ") || sw(line, "swap\t");
        if (!one && !two) { out.push_back(st); continue; }
        std::string norm = line;
        for (char& c : norm) if (c == '\t') c = ' ';
        const auto ops = gate_operands(norm);
        const std::string body = trim_ws(std::string_view(line).substr(0, line.size() >= 2 ? line.size() - 2 : line.size()));
        if (one) {
            if (ops.size() != 1 || ops[0].empty())
                throw NonCliffordTGenInputError(fmt_loc(source_label, ln) + ": expected 1 operand in '" + body + "'");
            const std::string h = "h " + ops[0] + ";\n", sg = "s " + ops[0] + ";\n";
            if (sw(norm, "x ")) {
                out.push_back({h, ln}); out.push_back({sg, ln}); out.push_back({sg, ln}); out.push_back({h, ln});
            } else if (sw(norm, "y ")) {
                out.push_back({h, ln}); out.push_back({sg, ln}); out.push_back({sg, ln}); out.push_back({h, ln});
                out.push_back({sg, ln}); out.push_back({sg, ln});
            } else if (sw(norm, "z ")) {
                out.push_back({sg, ln}); out.push_back({sg, ln});
            } else if (sw(norm, "sx ")) {
                out.push_back({h, ln}); out.push_back({sg, ln}); out.push_back({h, ln});
            } else if (sw(norm, "sxdg ")) {
                out.push_back({h, ln}); out.push_back({sg, ln}); out.push_back({sg, ln}); out.push_back({sg, ln});
                out.push_back({h, ln});
            } else {  // sdg
                out.push_back({sg, ln}); out.push_back({sg, ln}); out.push_back({sg, ln});
            }
        } else {
            const char* gname = sw(norm, "cz ") ? "cz" : (sw(norm, "cy ") ? "cy" : "swap");
            if (ops.size() != 2 || ops[0].empty() || ops[1].empty())
                throw NonCliffordTGenInputError(fmt_loc(source_label, ln) + ": " + gname + " expects 2 operands in '" + body + "'");
            if (ops[0] == ops[1]) throw RepeatedOperandError(fmt_loc(source_label, ln) + ": " + body);
            if (sw(norm, "cz ")) {
                out.push_back({"h " + ops[1] + ";\n", ln});
                out.push_back({"cx " + ops[0] + "," + ops[1] + ";\n", ln});
                out.push_back({"h " + ops[1] + ";\n", ln});
            } else if (sw(norm, "cy ")) {
                const std::string sg = "s " + ops[1] + ";\n";
                out.push_back({sg, ln}); out.push_back({sg, ln}); out.push_back({sg, ln});
                out.push_back({"cx " + ops[0] + "," + ops[1] + ";\n", ln});
                out.push_back({sg, ln});
            } else {  // swap
                out.push_back({"cx " + ops[0] + "," + ops[1] + ";\n", ln});
                out.push_back({"cx " + ops[1] + "," + ops[0] + ";\n", ln});
                out.push_back({"cx " + ops[0] + "," + ops[1] + ";\n", ln});
            }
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

CompileConfig CompileConfig::from_globals() {
    CompileConfig c;
    c.group_mode = QuCirc::group_mode_default();
    c.prepass_mode = prepass_mode_default();
    c.free_gadgets = QuCirc::free_gadgets_default();
    c.rus_cap = 20;
    c.skip_t_opt = false;
    c.sim_direct_rz = QuCirc::sim_direct_rz_default();
    c.capture_schedule = false;
    c.rot = RotReduceConfig::from_globals();
    return c;
}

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

std::string QuCirc::source_label() const {
    if (from_text_) return "<text>";
    if (from_lines_) return "<lines>";
    return file_path_;
}

std::vector<std::pair<std::string, int>> QuCirc::get_circuit_statements() const {
    const std::string src = source_label();
    std::vector<SourceStmt> stmts;
    if (from_lines_) {
        stmts = expand_clifford_aliases(normalize_raw_statements(lines_, src), src);
    } else {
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

        std::vector<std::string> raw;
        std::string line;
        while (std::getline(in, line)) raw.push_back(std::move(line));
        stmts = expand_clifford_aliases(normalize_raw_statements(raw, src), src);
    }
    std::vector<std::pair<std::string, int>> out;
    out.reserve(stmts.size());
    for (auto& s : stmts) out.emplace_back(std::move(s.text), s.line);
    return out;
}

std::vector<std::string> QuCirc::get_circuit_data() const {
    auto pairs = get_circuit_statements();
    std::vector<std::string> out;
    out.reserve(pairs.size());
    for (auto& [text, _] : pairs) out.push_back(std::move(text));
    return out;
}

VerifyResult QuCirc::verify_input_circuit() const {
    auto pairs = get_circuit_statements();
    std::vector<SourceStmt> stmts;
    stmts.reserve(pairs.size());
    for (auto& [text, ln] : pairs) stmts.push_back({std::move(text), ln});
    auto vc = validate_and_canonicalize(stmts, source_label(), /*allow_rotations=*/true, /*require_single_measurement=*/false);

    // Rename registers to q_stab / c_stab.
    rename_registers(vc.lines, vc.qreg_name, vc.creg_name);
    if (!vc.has_reset && !vc.has_pauli_noise && !(sim_direct_rz_ && group_mode_ == 0)) {
        hoist_final_measurements(vc.lines);
    }

    auto expanded = expand_magic_gates(vc.lines);

    // rz/p/u1 at multiples of pi/4 were rewritten as Clifford+T: recount.
    if (vc.n_rot > 0) {
        vc.t_count = vc.n_rot = 0;
        for (const auto& line : expanded) {
            if (starts_with(line, "t ") || starts_with(line, "tdg ")) ++vc.t_count;
            else if (starts_with(line, "rz(")) ++vc.n_rot;
        }
        if (vc.t_count + vc.n_cs + vc.n_ccz + vc.n_rot <= 0 && !vc.has_pauli_noise)
            throw StabilizerInputError();
    }

    return {expanded, vc.q_count, vc.t_count, vc.mmt_count, vc.n_cs, vc.n_ccz, vc.n_rot,
            vc.has_reset, vc.has_pauli_noise};
}

MsiResult QuCirc::msi_circuit(const std::string& msi_file_loc,
                              const std::string& msi_file_name,
                              bool use_h_gadget) const {
    ++g_compile_count;                         // [review 2026-12-05, P1.2]
    auto [circuit_list, q_count, t_count, mmt_count, n_cs, n_ccz, n_rot, has_reset, has_pauli_noise] =
        verify_input_circuit();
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
    if (!skip_t_opt_ && !has_reset && !has_pauli_noise) optimize_t_count(circuit_list, t_count);

    // [2b P2, 2026-12-03] Free-group pass in the rotation frame (rot_reduce.h),
    // wrapped by the general cost-guarded prepass portfolio (circuit_prepass.h).
    GroupPassStats gstats;
    PrepassStats pstats;
    CompiledSchedule captured_sched;
    bool have_captured_sched = false;
    RotReduceConfig rcfg = use_explicit_cfg_ ? explicit_cfg_.rot : RotReduceConfig::from_globals();
    if (!use_explicit_cfg_) {
        if (complete_readouts_ >= 0) rcfg.complete_readouts = complete_readouts_;
        rcfg.no_t_merge = no_t_merge_;
        if (reorder_exact_k_ >= 0) rcfg.reorder_exact_k = reorder_exact_k_;
    }
    if (group_mode_ > 0) {
        gstats.mode = group_mode_;
        if (use_h_gadget) {
            gstats.skip = "--h-gadget";
        } else if (has_reset || has_pauli_noise) {
            gstats.skip = "streaming reset/pauli_noise";
        } else {
            gstats = run_prepass_and_free_group_pass(
                circuit_list, q_count, group_mode_, rcfg,
                prepass_mode_, &pstats,
                capture_schedule_ ? &captured_sched : nullptr);
            if (gstats.ran) {
                have_captured_sched = capture_schedule_;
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
    } else if (!use_h_gadget && prepass_mode_ != PrepassMode::Off && prepass_mode_ != PrepassMode::Auto) {
        // Explicit --prepass ssa|resynth|full without --free-groups: run directly.
        pstats.ran = 1;
        pstats.mode = prepass_mode_name(prepass_mode_);
        pstats.q_in = q_count;
        const bool has_multi = (n_cs + n_ccz > 0);
        if (prepass_mode_ == PrepassMode::Ssa || prepass_mode_ == PrepassMode::Full) {
            const SsaResult sr = apply_clean_ancilla_ssa(circuit_list, q_count, false, std::max(1024, 3 * q_count));
            if (sr.modified) {
                pstats.winner = "ssa";
                pstats.ssa_splits = sr.splits;
            }
        }
        if (prepass_mode_ == PrepassMode::Resynth || prepass_mode_ == PrepassMode::Full) {
            const ResynthResult rr = apply_pauli_frame_resynth(circuit_list, q_count, has_multi, q_count <= 32, 8);
            if (rr.modified) {
                pstats.winner = (pstats.winner == "ssa") ? "ssa+resynth" : "resynth";
                pstats.resynth_iters = rr.iters;
                pstats.resynth_subspace_subs = rr.subspace_subs;
                pstats.resynth_radical_clusters = rr.radical_clusters;
                pstats.resynth_clique_clusters = rr.clique_clusters;
                pstats.resynth_todd_clusters = rr.todd_clusters;
            }
        }
        pstats.q_out = q_count;
        t_count = n_cs = n_ccz = 0;
        for (const auto& line : circuit_list) {
            if (starts_with(line, "t ") || starts_with(line, "tdg ")) ++t_count;
            else if (starts_with(line, "cs ") || starts_with(line, "csdg ")) ++n_cs;
            else if (starts_with(line, "ccz ")) ++n_ccz;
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

    // [E2] Direct classical rotation injection: bypass 20-rung RUS ladders (and T/Tdg gadgets)
    // completely, keeping rz(theta) in-place for deterministic CompactTableau unitary evolution.
    if (sim_direct_rz_) {
        int direct_rot_count = 0;
        for (auto& line : circuit_list) {
            if (starts_with(line, "t ")) {
                line = "rz(0.78539816339744831) " + line.substr(2);
                ++direct_rot_count;
            } else if (starts_with(line, "tdg ")) {
                line = "rz(-0.78539816339744831) " + line.substr(4);
                ++direct_rot_count;
            } else if (starts_with(line, "rz(")) {
                ++direct_rot_count;
            }
        }
        t_count = 0;
        const int magic_q = 2 * n_cs + 3 * n_ccz;
        for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
            if (starts_with(circuit_list[i], "creg ")) {
                circuit_list.insert(circuit_list.begin() + i,
                    "qreg q_magic[" + std::to_string(magic_q) + "];\n");
                circuit_list.insert(circuit_list.begin() + i + 2,
                    "creg c_magic[" + std::to_string(magic_q) + "];\n");
                break;
            }
        }
        int k = 0;
        std::vector<int> tdg_indices;
        std::vector<MagicBlock> magic_blocks;
        for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
            const auto& line = circuit_list[i];
            GadgetKind kind;
            if (starts_with(line, "cs "))        kind = GadgetKind::CS;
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
            magic_blocks.push_back({kind, k, size});
            i += static_cast<int>(lines.size()) - 1;
            k += size;
        }
        int nr_mmts = mmt_count + magic_q;
        MsiResult res{circuit_list, q_count, magic_q, cx_count, hs_count, nr_mmts, tdg_indices,
                      magic_blocks, /*n_t=*/0, n_cs, n_ccz, /*virtual_blocks=*/{}, /*n_virtual_qubits=*/0,
                      /*n_rot=*/direct_rot_count, /*n_rus_qubits=*/0};
        res.n_rot_input = n_rot;
        res.group = gstats;
        res.prepass = pstats;
        if (gstats.ran) res.n_aux = gstats.n_aux;
        if (capture_schedule_) {
            if (have_captured_sched) {
                res.schedule = captured_sched;
            } else {
                CompiledSchedule sc;
                sc.schema = 1;
                sc.q_in = q_count;
                sc.q_out = q_count;
                sc.mode = group_mode_;
                sc.k_events = static_cast<int>(res.magic_blocks.size());
                sc.magic_in = res.t_count;
                sc.magic_out = res.t_count;
                sc.rot_in = res.n_rot_input;
                sc.rot_out = res.n_rot;
                sc.prepass_winner = pstats.winner;
                for (size_t idx_b = 0; idx_b < res.magic_blocks.size(); ++idx_b) {
                    ScheduleEventInfo info;
                    info.id = static_cast<int>(idx_b);
                    info.scheduled_pos = static_cast<int>(idx_b);
                    const auto& b = res.magic_blocks[idx_b];
                    info.kind = (b.kind == GadgetKind::CS || b.kind == GadgetKind::CSdg) ? "cs"
                              : (b.kind == GadgetKind::CCZ ? "ccz"
                              : (b.kind == GadgetKind::Rot ? "rz" : "t_class"));
                    info.block_size = b.size;
                    sc.events.push_back(std::move(info));
                }
                res.schedule = std::move(sc);
            }
            res.has_schedule = true;
        }
        if (!msi_file_loc.empty()) {
            std::string out_name = msi_file_name;
            if (out_name.size() < 5 || out_name.substr(out_name.size() - 5) != ".qasm")
                out_name += ".qasm";
            const std::string out_path = msi_file_loc + out_name;
            check_msi_not_overwriting_input(file_path_, from_text_, from_lines_, out_path);
            std::ofstream out(out_path);
            if (out.is_open()) {
                for (const auto& line : res.circuit_list) out << line;
            }
        }
        return res;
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
            const size_t rp = find_matching_rparen(line, line.find('('));
            if (rp == std::string::npos) throw NonCliffordTGenInputError();
            std::vector<std::string> data = gate_operands(line.substr(rp + 1));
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
    res.prepass = pstats;
    if (gstats.ran) res.n_aux = gstats.n_aux;
    if (capture_schedule_) {
        if (have_captured_sched) {
            res.schedule = captured_sched;
        } else {
            CompiledSchedule sc;
            sc.schema = 1;
            sc.q_in = q_count;
            sc.q_out = q_count;
            sc.mode = group_mode_;
            sc.k_events = static_cast<int>(res.magic_blocks.size());
            sc.magic_in = res.t_count;
            sc.magic_out = res.t_count;
            sc.rot_in = res.n_rot_input;
            sc.rot_out = res.n_rot;
            sc.prepass_winner = pstats.winner;
            for (size_t idx_b = 0; idx_b < res.magic_blocks.size(); ++idx_b) {
                ScheduleEventInfo info;
                info.id = static_cast<int>(idx_b);
                info.scheduled_pos = static_cast<int>(idx_b);
                const auto& b = res.magic_blocks[idx_b];
                info.kind = (b.kind == GadgetKind::CS || b.kind == GadgetKind::CSdg) ? "cs"
                          : (b.kind == GadgetKind::CCZ ? "ccz"
                          : (b.kind == GadgetKind::Rot ? "rz" : "t_class"));
                info.block_size = b.size;
                sc.events.push_back(std::move(info));
            }
            res.schedule = std::move(sc);
        }
        res.has_schedule = true;
    }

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
        const std::string out_path = msi_file_loc + out_name;
        check_msi_not_overwriting_input(file_path_, from_text_, from_lines_, out_path);

        std::ofstream out(out_path);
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
    auto pairs = get_circuit_statements();
    std::vector<SourceStmt> stmts;
    stmts.reserve(pairs.size());
    for (auto& [text, ln] : pairs) stmts.push_back({std::move(text), ln});
    auto vc = validate_and_canonicalize(stmts, source_label(), /*allow_rotations=*/false, /*require_single_measurement=*/true);

    const int n_gadgets = vc.t_count + vc.n_cs + vc.n_ccz;
    if (max_magic_ < 0 && !(virtual_qubits_ > 0 && virtual_qubits_ < n_gadgets))
        throw VirtualQubitError();

    rename_registers(vc.lines, vc.qreg_name, vc.creg_name);

    // Task 2 has a single readout; normalize its classical target bit to c_stab[0].
    for (auto& line : vc.lines) {
        if (!starts_with(line, "measure ")) continue;
        const auto arrow = line.find("->");
        if (arrow == std::string::npos) throw MeasurementInputError();
        auto tb = line.find_first_not_of(" \t", arrow + 2);
        const auto semi = line.find(';', arrow);
        if (tb == std::string::npos || semi == std::string::npos) throw MeasurementInputError();
        if (line.compare(tb, semi - tb, "c_stab[0]") != 0)
            line = line.substr(0, arrow) + "-> c_stab[0];\n";
    }
    hoist_final_measurements(vc.lines);

    return {expand_magic_gates(vc.lines), vc.q_count, vc.t_count, vc.mmt_count, vc.n_cs, vc.n_ccz};
}

MsiResult QuCircT2::msi_circuit(const std::string& msi_file_loc,
                                const std::string& msi_file_name,
                                bool use_h_gadget) const {
    ++g_compile_count;                         // [review 2026-12-05, P1.2]
    // (Task 2 rejects rotations: rz/p/u1 are not in its gate whitelist.)
    auto [circuit_list, q_count, t_count, mmt_count, n_cs, n_ccz, n_rot_unused, has_reset_unused, has_pn_unused] =
        verify_input_circuit();
    (void)has_reset_unused;
    (void)has_pn_unused;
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
        const std::string out_path = msi_file_loc + out_name;
        check_msi_not_overwriting_input(file_path_, from_text_, from_lines_, out_path);

        std::ofstream out(out_path);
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
