// gadgets.cpp — magic-state gadget library (see gadgets.h).

#include "gadgets.h"
#include "statevector.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <stdexcept>

int gadget_size(GadgetKind kind) {
    switch (kind) {
        case GadgetKind::T:
        case GadgetKind::Tdg:
            return 1;
        case GadgetKind::CS:
        case GadgetKind::CSdg:
            return 2;
        case GadgetKind::CCZ:
            return 3;
        case GadgetKind::Rot:
            return 1;
    }
    throw std::logic_error("gadget_size: unknown GadgetKind");
}

const char* gadget_name(GadgetKind kind) {
    switch (kind) {
        case GadgetKind::T:    return "t";
        case GadgetKind::Tdg:  return "tdg";
        case GadgetKind::CS:   return "cs";
        case GadgetKind::CSdg: return "csdg";
        case GadgetKind::CCZ:  return "ccz";
        case GadgetKind::Rot:  return "rz";
    }
    throw std::logic_error("gadget_name: unknown GadgetKind");
}

// Helpers: decompose a conditioned gate into primitive h / s / cx factors.
static void add_s(std::vector<CorrectionFactor>& v, std::vector<int> c, int a) {
    v.push_back({std::move(c), 's', a, -1});
}
static void add_z(std::vector<CorrectionFactor>& v, const std::vector<int>& c, int a) {
    add_s(v, c, a); add_s(v, c, a);                               // Z = S S
}
static void add_sdg(std::vector<CorrectionFactor>& v, const std::vector<int>& c, int a) {
    add_s(v, c, a); add_s(v, c, a); add_s(v, c, a);              // S† = S S S
}
static void add_cz(std::vector<CorrectionFactor>& v, const std::vector<int>& c, int a, int b) {
    v.push_back({c, 'h', b, -1});                                 // CZ = H_b CX_ab H_b
    v.push_back({c, 'c', a, b});
    v.push_back({c, 'h', b, -1});
}

std::vector<CorrectionFactor> gadget_corrections(GadgetKind kind) {
    std::vector<CorrectionFactor> v;
    switch (kind) {
        case GadgetKind::T:
            // f = (pi/4) x  =>  C_1 = S
            add_s(v, {0}, 0);
            return v;
        case GadgetKind::Tdg:
            // C_1 = S† = S S S (three S for bit-identity with PBC_cpp_opt)
            add_sdg(v, {0}, 0);
            return v;
        case GadgetKind::CS:
            // f = (pi/2) x0 x1:  C_s = [CZ01 S1†]^{s0} [CZ01 S0†]^{s1} [Z0 Z1]^{s0 s1}
            add_cz(v, {0}, 0, 1); add_sdg(v, {0}, 1);
            add_cz(v, {1}, 0, 1); add_sdg(v, {1}, 0);
            add_z(v, {0, 1}, 0);  add_z(v, {0, 1}, 1);
            return v;
        case GadgetKind::CSdg:
            // f = -(pi/2) x0 x1: C_s = [CZ01 S1]^{s0} [CZ01 S0]^{s1} [Z0 Z1]^{s0 s1}
            add_cz(v, {0}, 0, 1); add_s(v, {0}, 1);
            add_cz(v, {1}, 0, 1); add_s(v, {1}, 0);
            add_z(v, {0, 1}, 0);  add_z(v, {0, 1}, 1);
            return v;
        case GadgetKind::CCZ:
            // f = pi x0 x1 x2:
            // C_s = CZ12^{s0} CZ02^{s1} CZ01^{s2} Z2^{s0 s1} Z1^{s0 s2} Z0^{s1 s2}
            add_cz(v, {0}, 1, 2);
            add_cz(v, {1}, 0, 2);
            add_z(v, {0, 1}, 2);
            add_cz(v, {2}, 0, 1);
            add_z(v, {0, 2}, 1);
            add_z(v, {1, 2}, 0);
            return v;
        case GadgetKind::Rot:
            throw std::logic_error("gadget_corrections: Rot uses emit_rus_ladder");
    }
    throw std::logic_error("gadget_corrections: unknown GadgetKind");
}

std::vector<std::string> emit_gadget(GadgetKind kind,
                                     const std::vector<std::string>& data,
                                     const std::vector<std::string>& magic,
                                     const std::vector<std::string>& cbit) {
    const int k = gadget_size(kind);
    if (static_cast<int>(data.size()) != k || static_cast<int>(magic.size()) != k ||
        static_cast<int>(cbit.size()) != k)
        throw std::logic_error("emit_gadget: operand count does not match gadget size");

    std::vector<std::string> out;
    for (int j = 0; j < k; ++j)
        out.push_back("cx " + data[j] + "," + magic[j] + ";\n");

    const auto corr = gadget_corrections(kind);
    for (int j = 0; j < k; ++j) {
        out.push_back("measure " + magic[j] + " -> " + cbit[j] + ";\n");
        for (const auto& f : corr) {
            if (f.cond.empty())
                throw std::logic_error("emit_gadget: unconditioned correction factor");
            if (*std::max_element(f.cond.begin(), f.cond.end()) != j) continue;
            std::string line = "if(";
            for (size_t c = 0; c < f.cond.size(); ++c) {
                if (c) line += "&&";
                line += cbit[f.cond[c]] + "==1";
            }
            line += ") ";
            switch (f.op) {
                case 'h': line += "h " + data[f.a] + ";\n"; break;
                case 's': line += "s " + data[f.a] + ";\n"; break;
                case 'c': line += "cx " + data[f.a] + "," + data[f.b] + ";\n"; break;
                default: throw std::logic_error("emit_gadget: bad correction op");
            }
            out.push_back(line);
        }
    }
    return out;
}

// Multiply the amplitude of every basis state in which all `qubits` are 1 by `ph`.
static void phase_if_all_one(Statevector& sv, const std::vector<int>& qubits,
                             Statevector::Complex ph) {
    int mask = 0;
    for (int q : qubits) mask |= (1 << q);
    for (int i = 0; i < sv.dim(); ++i)
        if ((i & mask) == mask) sv.amps[i] *= ph;
}

void prepare_magic_block(Statevector& sv, const MagicBlock& b, int offset) {
    const int q0 = offset + b.first;
    if (b.size != gadget_size(b.kind))
        throw std::logic_error("prepare_magic_block: block size does not match kind");
    switch (b.kind) {
        case GadgetKind::T:
            sv.h(q0); sv.t(q0);       // |A>  = T|+>
            return;
        case GadgetKind::Tdg:
            sv.h(q0); sv.tdg(q0);     // |A†> = T†|+>
            return;
        case GadgetKind::CS:          // CS|++>
            sv.h(q0); sv.h(q0 + 1);
            phase_if_all_one(sv, {q0, q0 + 1}, Statevector::Complex(0, 1));
            return;
        case GadgetKind::CSdg:        // CS†|++>
            sv.h(q0); sv.h(q0 + 1);
            phase_if_all_one(sv, {q0, q0 + 1}, Statevector::Complex(0, -1));
            return;
        case GadgetKind::CCZ:         // CCZ|+++>
            sv.h(q0); sv.h(q0 + 1); sv.h(q0 + 2);
            phase_if_all_one(sv, {q0, q0 + 1, q0 + 2}, Statevector::Complex(-1, 0));
            return;
        case GadgetKind::Rot:         // P(angle)|+>
            sv.h(q0);
            phase_if_all_one(sv, {q0}, std::polar(1.0, b.angle));
            return;
    }
    throw std::logic_error("prepare_magic_block: unknown GadgetKind");
}

std::vector<MagicBlock> blocks_from_tdg(int t_count,
                                        const std::vector<int>& tdg_indices) {
    std::vector<MagicBlock> blocks;
    blocks.reserve(t_count);
    for (int i = 0; i < t_count; ++i) {
        bool tdg = std::find(tdg_indices.begin(), tdg_indices.end(), i) != tdg_indices.end();
        blocks.push_back({tdg ? GadgetKind::Tdg : GadgetKind::T, i, 1});
    }
    return blocks;
}

std::vector<std::string> parse_if_condition(const std::string& line,
                                            size_t* gate_pos) {
    if (line.rfind("if(", 0) != 0)
        throw std::runtime_error("parse_if_condition: not an if-line: " + line);
    auto close = line.find(") ");
    if (close == std::string::npos)
        throw std::runtime_error("parse_if_condition: missing ') ': " + line);
    if (gate_pos) *gate_pos = close + 2;

    std::vector<std::string> keys;
    size_t p = 3;
    while (p < close) {
        auto amp = line.find("&&", p);
        size_t end = (amp == std::string::npos || amp > close) ? close : amp;
        std::string term = line.substr(p, end - p);       // "c_magic[3]==1"
        auto eq = term.find("==1");
        if (eq == std::string::npos || eq + 3 != term.size())
            throw std::runtime_error("parse_if_condition: bad term '" + term + "'");
        keys.push_back(term.substr(0, eq));
        p = end + 2;
    }
    if (keys.empty())
        throw std::runtime_error("parse_if_condition: empty condition: " + line);
    return keys;
}

// ---------- [M5] repeat-until-success ladders ----------

std::vector<std::string> emit_rus_ladder(const std::string& data,
                                         const std::vector<std::string>& magic,
                                         const std::vector<std::string>& cbit,
                                         int final_s) {
    const size_t L = magic.size();
    if (L == 0 || cbit.size() != L)
        throw std::logic_error("emit_rus_ladder: bad rung lists");
    std::vector<std::string> out;
    for (size_t j = 0; j < L; ++j) {
        // Rung j runs iff rung j-1 ran AND failed.  A skipped conditional measurement
        // leaves its bit at 0 (OpenQASM semantics), so one condition bit suffices.
        std::string pre = j == 0 ? "" : "if(" + cbit[j - 1] + "==1) ";
        out.push_back(pre + "cx " + data + "," + magic[j] + ";\n");
        out.push_back(pre + "measure " + magic[j] + " -> " + cbit[j] + ";\n");
    }
    const std::string last = "if(" + cbit[L - 1] + "==1) ";
    if (final_s < 0)
        out.push_back(last + "rusfail " + data + ";\n");
    for (int k = 0; k < final_s; ++k)
        out.push_back(last + "s " + data + ";\n");
    return out;
}

int dyadic_angle(double theta, long long* a, double* reduced) {
    const double PI = 3.14159265358979323846;
    double r = std::fmod(theta, 2 * PI);
    if (r < 0) r += 2 * PI;
    if (reduced) *reduced = r;
    // [review 2026-12-05, bug 8] explicit bound (gadgets.h).  Same m as before: the loop ran
    // "m <= 62" but left after the first m with 2^m > 1e6, which is m = 20; and with m <= 20
    // the shift below cannot overflow (2LL << m was undefined for m >= 62).
    for (int m = 0; m <= DYADIC_MAX_M; ++m) {
        double x = r / PI * std::ldexp(1.0, m);           // = a if theta = pi a / 2^m
        double ax = std::nearbyint(x);
        if (std::abs(x - ax) <= 1e-9 * std::max(1.0, std::abs(x))) {
            long long ai = static_cast<long long>(ax) % (2LL << m);   // a mod 2^{m+1}
            if (m > 0 && ai % 2 == 0) continue;                       // not reduced yet
            if (a) *a = ai;
            return m;
        }
    }
    return -1;
}

namespace {
struct AngleParser {
    const std::string& s;
    size_t p = 0;
    void ws() { while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p; }
    [[noreturn]] void fail() { throw std::runtime_error("bad angle expression: '" + s + "'"); }
    double expr() {
        double v = term();
        for (ws(); p < s.size() && (s[p] == '+' || s[p] == '-'); ws()) {
            char op = s[p++];
            double w = term();
            v = op == '+' ? v + w : v - w;
        }
        return v;
    }
    double term() {
        double v = factor();
        for (ws(); p < s.size() && (s[p] == '*' || s[p] == '/'); ws()) {
            char op = s[p++];
            double w = factor();
            v = op == '*' ? v * w : v / w;
        }
        return v;
    }
    double factor() {
        ws();
        if (p >= s.size()) fail();
        if (s[p] == '-') { ++p; return -factor(); }
        if (s[p] == '+') { ++p; return factor(); }
        if (s[p] == '(') {
            ++p; double v = expr(); ws();
            if (p >= s.size() || s[p] != ')') fail();
            ++p; return v;
        }
        if (s.compare(p, 2, "pi") == 0) { p += 2; return 3.14159265358979323846; }
        // Reject non-numeric literals such as nan/inf and hexadecimal floats (0x...).
        if (!(std::isdigit(static_cast<unsigned char>(s[p])) || s[p] == '.')) fail();
        if (s[p] == '0' && p + 1 < s.size() && (s[p + 1] == 'x' || s[p + 1] == 'X')) fail();
        size_t used = 0;
        double v;
        try { v = std::stod(s.substr(p), &used); } catch (...) { fail(); }
        if (used == 0 || !std::isfinite(v)) fail();
        p += used;
        return v;
    }
};
}  // namespace

double parse_angle(const std::string& expr) {
    AngleParser ap{expr};
    double v = ap.expr();
    ap.ws();
    if (ap.p != expr.size() || !std::isfinite(v)) ap.fail();
    return v;
}
