// circuit_prepass.cpp — General-purpose cost-guarded pre-compilation portfolio for PBC-MinMem.
//
// Implements:
//   1. Clean-Ancilla SSA (apply_clean_ancilla_ssa): symbolic ANF + opaque product cache.
//   2. Iterated Pauli-Frame Subspace Pre-Closure (4.1) + Z_8 Phase-Poly Re-Synthesis (4.2A/B/C).
//   3. Heuristic + cost-guarded sequential portfolio driver (run_prepass_and_free_group_pass).

#include "circuit_prepass.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

const char* prepass_mode_name(PrepassMode m) {
    switch (m) {
        case PrepassMode::Off:     return "off";
        case PrepassMode::Auto:    return "auto";
        case PrepassMode::Ssa:     return "ssa";
        case PrepassMode::Resynth: return "resynth";
        case PrepassMode::Full:    return "full";
    }
    return "off";
}

PrepassMode parse_prepass_mode(const std::string& s) {
    std::string lo = s;
    for (char& c : lo) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (lo == "off" || lo == "0" || lo == "none") return PrepassMode::Off;
    if (lo == "auto" || lo == "1")                return PrepassMode::Auto;
    if (lo == "ssa" || lo == "2")                 return PrepassMode::Ssa;
    if (lo == "resynth" || lo == "3")             return PrepassMode::Resynth;
    if (lo == "full" || lo == "all" || lo == "4") return PrepassMode::Full;
    throw std::invalid_argument("--prepass must be auto, off, ssa, resynth, or full");
}

PrepassMode& prepass_mode_default() {
    static PrepassMode m = PrepassMode::Off;
    return m;
}

namespace {

// ============================================================================
// Common canonical OpenQASM 2.0 (q_stab / c_stab) parsing & emission helpers
// ============================================================================

inline bool sw(const std::string& s, const char* p) {
    return s.rfind(p, 0) == 0;
}

inline std::string Q(int i) {
    return "q_stab[" + std::to_string(i) + "]";
}

struct ParsedOp {
    std::string gate;       // "h","s","cx","t","tdg","cs","csdg","ccz","rz(<theta>)"
    std::vector<int> q;
};

struct ParsedCirc {
    bool ok = false;
    int q_count = 0;
    int c_count = 0;
    std::vector<std::string> headers;     // OPENQASM, include, qreg, creg
    int qreg_idx = -1;
    std::vector<ParsedOp> ops;
    std::vector<std::pair<int, int>> meas; // (q_idx, c_idx)
    int n_t = 0, n_cs = 0, n_ccz = 0, n_rot = 0;
};

bool parse_bracket_int(const std::string& s, size_t start, int& out, size_t& end_pos) {
    const size_t lb = s.find('[', start);
    if (lb == std::string::npos) return false;
    const size_t rb = s.find(']', lb + 1);
    if (rb == std::string::npos || rb == lb + 1) return false;
    int v = 0;
    for (size_t i = lb + 1; i < rb; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + (s[i] - '0');
    }
    out = v;
    end_pos = rb + 1;
    return true;
}

std::vector<int> extract_q_stab_indices(const std::string& line) {
    std::vector<int> out;
    size_t pos = 0;
    while ((pos = line.find("q_stab[", pos)) != std::string::npos) {
        int idx = 0;
        size_t endp = 0;
        if (!parse_bracket_int(line, pos, idx, endp)) return {};
        out.push_back(idx);
        pos = endp;
    }
    return out;
}

ParsedCirc parse_canonical_lines(const std::vector<std::string>& lines, int q_count_hint) {
    ParsedCirc pc;
    pc.q_count = q_count_hint;
    bool seen_meas = false;

    // Track measured qubits so trailing gates on UNMEASURED wires emitted by
    // optimize_t_count after measure statements do not disable the prepass.
    std::vector<char> measured_wire(static_cast<size_t>(std::max(1, q_count_hint)), 0);
    for (const auto& raw : lines) {
        std::string s = raw;
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (s.empty()) continue;

        if (sw(s, "OPENQASM") || sw(s, "include")) {
            pc.headers.push_back(raw);
            continue;
        }
        if (sw(s, "qreg q_stab[")) {
            int nq = 0; size_t ep = 0;
            if (!parse_bracket_int(s, 0, nq, ep)) return {};
            pc.q_count = nq;
            if (nq > static_cast<int>(measured_wire.size()))
                measured_wire.resize(static_cast<size_t>(nq), 0);
            pc.qreg_idx = static_cast<int>(pc.headers.size());
            pc.headers.push_back(raw);
            continue;
        }
        if (sw(s, "creg c_stab[")) {
            int nc = 0; size_t ep = 0;
            if (!parse_bracket_int(s, 0, nc, ep)) return {};
            pc.c_count = nc;
            pc.headers.push_back(raw);
            continue;
        }
        if (sw(s, "qreg ") || sw(s, "creg ") || sw(s, "if(") || sw(s, "barrier")) {
            // Already has auxiliary registers or conditioned ops -> not a raw canonical circuit.
            return {};
        }
        if (sw(s, "measure ")) {
            seen_meas = true;
            const size_t qp = s.find("q_stab[");
            const size_t cp = s.find("c_stab[");
            if (qp == std::string::npos || cp == std::string::npos) return {};
            int qi = 0, ci = 0; size_t e1 = 0, e2 = 0;
            if (!parse_bracket_int(s, qp, qi, e1) || !parse_bracket_int(s, cp, ci, e2)) return {};
            if (qi >= 0 && qi < static_cast<int>(measured_wire.size())) measured_wire[qi] = 1;
            pc.meas.push_back({qi, ci});
            continue;
        }

        const size_t sp = s.find(' ');
        if (sp == std::string::npos) return {};
        const std::string gate = s.substr(0, sp);
        auto qs = extract_q_stab_indices(s);
        if (seen_meas) {
            // Reject mid-circuit measurement (a gate acting on an already-measured wire),
            // but allow trailing operations on unmeasured wires.
            for (int qi : qs) {
                if (qi >= 0 && qi < static_cast<int>(measured_wire.size()) && measured_wire[qi])
                    return {};
            }
        }
        if (gate == "h" || gate == "s" || gate == "t" || gate == "tdg") {
            if (qs.size() != 1) return {};
            if (gate == "t" || gate == "tdg") ++pc.n_t;
        } else if (gate == "cx" || gate == "cs" || gate == "csdg") {
            if (qs.size() != 2) return {};
            if (gate == "cs" || gate == "csdg") ++pc.n_cs;
        } else if (gate == "ccz") {
            if (qs.size() != 3) return {};
            ++pc.n_ccz;
        } else if (sw(gate, "rz(") && gate.back() == ')') {
            if (qs.size() != 1) return {};
            ++pc.n_rot;
        } else {
            return {};  // unknown gate -> skip safely
        }
        pc.ops.push_back({gate, std::move(qs)});
    }

    if (pc.q_count <= 0 || pc.meas.empty()) return {};
    pc.ok = true;
    return pc;
}

std::vector<std::string> emit_canonical_lines(const ParsedCirc& pc,
                                              int new_q_count,
                                              const std::vector<ParsedOp>& ops,
                                              const std::vector<std::pair<int, int>>& meas) {
    std::vector<std::string> out;
    out.reserve(pc.headers.size() + ops.size() + meas.size() + 4);
    for (int i = 0; i < static_cast<int>(pc.headers.size()); ++i) {
        if (i == pc.qreg_idx) {
            out.push_back("qreg q_stab[" + std::to_string(new_q_count) + "];\n");
        } else {
            out.push_back(pc.headers[i]);
        }
    }
    for (const auto& op : ops) {
        std::string line = op.gate + " " + Q(op.q[0]);
        for (size_t k = 1; k < op.q.size(); ++k) line += "," + Q(op.q[k]);
        line += ";\n";
        out.push_back(std::move(line));
    }
    for (const auto& [qi, ci] : meas) {
        out.push_back("measure " + Q(qi) + " -> c_stab[" + std::to_string(ci) + "];\n");
    }
    return out;
}

// ============================================================================
// Component 1: Symbolic ANF Clean-Ancilla SSA
// ============================================================================

using Mono = std::vector<int>;   // sorted symbol IDs (empty = constant 1)
using Poly = std::vector<Mono>;  // sorted unique monomials (empty = constant 0)

Poly poly_zero() { return {}; }
Poly poly_one()  { return {Mono{}}; }
Poly poly_sym(int sid) { return {Mono{sid}}; }

Poly poly_xor(const Poly& a, const Poly& b) {
    Poly out;
    out.reserve(a.size() + b.size());
    std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(),
                                  std::back_inserter(out));
    return out;
}

bool poly_mul_exact(const Poly& a, const Poly& b, Poly& out, size_t max_terms = 64) {
    out.clear();
    if (a.empty() || b.empty()) return true;
    if (a.size() * b.size() > max_terms * 4) return false;

    std::vector<Mono> raw;
    raw.reserve(a.size() * b.size());
    for (const auto& m1 : a) {
        for (const auto& m2 : b) {
            Mono m;
            m.reserve(m1.size() + m2.size());
            std::set_union(m1.begin(), m1.end(), m2.begin(), m2.end(),
                           std::back_inserter(m));
            raw.push_back(std::move(m));
        }
    }
    std::sort(raw.begin(), raw.end());
    size_t i = 0;
    while (i < raw.size()) {
        size_t j = i + 1;
        while (j < raw.size() && raw[j] == raw[i]) ++j;
        if ((j - i) & 1) {
            out.push_back(std::move(raw[i]));
            if (out.size() > max_terms) return false;
        }
        i = j;
    }
    return true;
}

enum class VKind {
    X, CX, CCX, CZ, Diag, H, Other
};

struct VEvent {
    size_t s_idx = 0;
    size_t e_idx = 0;
    VKind kind = VKind::Other;
    std::vector<int> q;
};

std::vector<VEvent> collapse_virtual_events(const std::vector<ParsedOp>& ops) {
    std::vector<VEvent> evs;
    evs.reserve(ops.size());
    const size_t n = ops.size();
    size_t i = 0;
    while (i < n) {
        const auto& g = ops[i].gate;
        const auto& q = ops[i].q;
        // h a; s a; s a; h a -> X(a)
        if (g == "h" && i + 3 < n &&
            ops[i + 1].gate == "s" && ops[i + 1].q == q &&
            ops[i + 2].gate == "s" && ops[i + 2].q == q &&
            ops[i + 3].gate == "h" && ops[i + 3].q == q) {
            evs.push_back({i, i + 4, VKind::X, q});
            i += 4;
            continue;
        }
        // h b; cx a,b; h b -> CZ(a,b)
        if (g == "h" && i + 2 < n &&
            ops[i + 1].gate == "cx" && ops[i + 1].q[1] == q[0] &&
            ops[i + 2].gate == "h" && ops[i + 2].q == q) {
            evs.push_back({i, i + 3, VKind::CZ, ops[i + 1].q});
            i += 3;
            continue;
        }
        // h c; ccz a,b,c; h c -> CCX(a,b,c)
        if (g == "h" && i + 2 < n &&
            ops[i + 1].gate == "ccz" && ops[i + 2].gate == "h" && ops[i + 2].q == q) {
            const auto& cq = ops[i + 1].q;
            int tgt = q[0];
            int c0 = -1, c1 = -1;
            if (cq[2] == tgt)      { c0 = cq[0]; c1 = cq[1]; }
            else if (cq[1] == tgt) { c0 = cq[0]; c1 = cq[2]; }
            else if (cq[0] == tgt) { c0 = cq[1]; c1 = cq[2]; }
            if (c0 >= 0) {
                evs.push_back({i, i + 3, VKind::CCX, {c0, c1, tgt}});
                i += 3;
                continue;
            }
        }
        if (g == "cx") {
            evs.push_back({i, i + 1, VKind::CX, q});
        } else if (g == "h") {
            evs.push_back({i, i + 1, VKind::H, q});
        } else if (g == "s" || g == "t" || g == "tdg" ||
                   g == "cs" || g == "csdg" || g == "ccz" || sw(g, "rz(")) {
            evs.push_back({i, i + 1, VKind::Diag, q});
        } else {
            evs.push_back({i, i + 1, VKind::Other, q});
        }
        ++i;
    }
    return evs;
}

// ============================================================================
// Component 2: Bit-packed Arbitrary-n Hermitian Pauli & Clifford Frame + 4.1 + 4.2
// ============================================================================

using Bits = std::vector<uint64_t>;

inline int popc64(uint64_t w) { return __builtin_popcountll(w); }
inline bool getb(const Bits& v, int q) { return (v[q >> 6] >> (q & 63)) & 1ULL; }
inline void flipb(Bits& v, int q) { v[q >> 6] ^= (1ULL << (q & 63)); }
inline void setb(Bits& v, int q, bool b) { if (getb(v, q) != b) flipb(v, q); }
inline void xor_into(Bits& a, const Bits& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] ^= b[i];
}
inline bool is_zero_bits(const Bits& v) {
    for (uint64_t w : v) if (w) return false;
    return true;
}
inline int lsb_bit(const Bits& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i]) return static_cast<int>(i * 64 + __builtin_ctzll(v[i]));
    }
    return -1;
}
inline int popcnt_bits(const Bits& v) {
    int c = 0;
    for (uint64_t w : v) c += popc64(w);
    return c;
}

// Hermitian Pauli P = (-1)^s * i^{|x & z|} * X^x Z^z
struct HPauli {
    Bits x, z;
    uint8_t s = 0;

    static HPauli identity(int nw) {
        HPauli p;
        p.x.assign(nw, 0);
        p.z.assign(nw, 0);
        p.s = 0;
        return p;
    }
    bool is_id() const { return is_zero_bits(x) && is_zero_bits(z); }
};

inline bool anticomm_hp(const HPauli& a, const HPauli& b) {
    int t = 0;
    for (size_t i = 0; i < a.x.size(); ++i) {
        t ^= popc64((a.x[i] & b.z[i]) ^ (a.z[i] & b.x[i]));
    }
    return (t & 1) != 0;
}

inline HPauli mul_comm_hp(const HPauli& a, const HPauli& b) {
    HPauli c;
    const size_t nw = a.x.size();
    c.x.resize(nw);
    c.z.resize(nw);
    int xz1 = 0, xz2 = 0, z1x2 = 0, xzc = 0;
    for (size_t i = 0; i < nw; ++i) {
        c.x[i] = a.x[i] ^ b.x[i];
        c.z[i] = a.z[i] ^ b.z[i];
        xz1  += popc64(a.x[i] & a.z[i]);
        xz2  += popc64(b.x[i] & b.z[i]);
        z1x2 += popc64(a.z[i] & b.x[i]);
        xzc  += popc64(c.x[i] & c.z[i]);
    }
    const int e = ((xz1 + xz2 + 2 * z1x2 - xzc) & 3);
    c.s = static_cast<uint8_t>((a.s ^ b.s ^ ((e == 2) ? 1 : 0)) & 1);
    return c;
}

// Multiply commuting Hermitian Pauli `a` by pure Z^v (with x=0, s=0) in place!
inline void mul_pure_z_inplace(HPauli& a, const Bits& zv) {
    int xv = 0, xzv = 0;
    for (size_t i = 0; i < a.x.size(); ++i) {
        xv  += popc64(a.x[i] & zv[i]);
        xzv += popc64(a.x[i] & a.z[i] & zv[i]);
        a.z[i] ^= zv[i];
    }
    // Since a commutes with Z^v, xv is even.
    // i^{|x&z|} = i^{|x&(z^v)|} * (-1)^{(xv/2) + xzv}.
    const int h = (xv >> 1) + xzv;
    a.s = static_cast<uint8_t>((a.s ^ (h & 1)) & 1);
}

struct CliffFrame {
    int n = 0;
    int nw = 0;
    std::vector<HPauli> img_x;
    std::vector<HPauli> img_z;

    explicit CliffFrame(int n_) : n(n_), nw((n_ + 63) / 64),
        img_x(n_, HPauli::identity((n_ + 63) / 64)),
        img_z(n_, HPauli::identity((n_ + 63) / 64)) {
        for (int q = 0; q < n; ++q) {
            flipb(img_x[q].x, q);
            flipb(img_z[q].z, q);
        }
    }
    void h(int a) { std::swap(img_x[a], img_z[a]); }
    void s(int a) {
        // S^dag X_a S = -i X_a Z_a
        const HPauli& p1 = img_x[a];
        const HPauli& p2 = img_z[a];
        HPauli c;
        c.x.resize(nw);
        c.z.resize(nw);
        int xz1 = 0, xz2 = 0, z1x2 = 0, xzc = 0;
        for (int i = 0; i < nw; ++i) {
            c.x[i] = p1.x[i] ^ p2.x[i];
            c.z[i] = p1.z[i] ^ p2.z[i];
            xz1  += popc64(p1.x[i] & p1.z[i]);
            xz2  += popc64(p2.x[i] & p2.z[i]);
            z1x2 += popc64(p1.z[i] & p2.x[i]);
            xzc  += popc64(c.x[i] & c.z[i]);
        }
        const int e = ((xz1 + xz2 + 2 * z1x2 - xzc + 3) & 3);
        c.s = static_cast<uint8_t>((p1.s ^ p2.s ^ ((e == 2) ? 1 : 0)) & 1);
        img_x[a] = std::move(c);
    }
    void cx(int a, int b) {
        img_x[a] = mul_comm_hp(img_x[a], img_x[b]);
        img_z[b] = mul_comm_hp(img_z[a], img_z[b]);
    }
};

// Incremental RREF over F_2^n (pivoting on LSB, maintaining full RREF for instant kernel readout)
struct IncrementalRref {
    int n = 0;
    int nw = 0;
    std::vector<int> piv_of_col;  // col -> index in rows, or -1
    std::vector<int> piv_cols;
    std::vector<Bits> rows;

    explicit IncrementalRref(int n_) : n(n_), nw((n_ + 63) / 64), piv_of_col(n_, -1) {}

    bool add_row(Bits r) {
        if (static_cast<int>(rows.size()) == n) return false;
        for (size_t i = 0; i < piv_cols.size(); ++i) {
            if (getb(r, piv_cols[i])) xor_into(r, rows[i]);
        }
        const int col = lsb_bit(r);
        if (col < 0) return false;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (getb(rows[i], col)) xor_into(rows[i], r);
        }
        piv_of_col[col] = static_cast<int>(rows.size());
        piv_cols.push_back(col);
        rows.push_back(std::move(r));
        return true;
    }

    // Kernel basis in RREF: list of (free_col_pivot, v_mask).
    std::vector<std::pair<int, Bits>> kernel_basis() const {
        std::vector<std::pair<int, Bits>> ker;
        const int dim = n - static_cast<int>(rows.size());
        if (dim <= 0) return ker;
        ker.reserve(dim);
        for (int f = 0; f < n; ++f) {
            if (piv_of_col[f] >= 0) continue;
            Bits v(nw, 0);
            flipb(v, f);
            for (size_t i = 0; i < piv_cols.size(); ++i) {
                if (getb(rows[i], f)) flipb(v, piv_cols[i]);
            }
            ker.push_back({f, std::move(v)});
        }
        return ker;
    }
};

enum class ItemType { Magic, Cliff, Rot };

struct StreamItem {
    ItemType type = ItemType::Magic;
    std::string kind;          // "t","tdg","cs","csdg","ccz","s","sdg","z","cz","rz(<theta>)"
    std::vector<HPauli> axes;
};

inline bool axes_commute(const std::vector<HPauli>& a, const std::vector<HPauli>& b) {
    for (const auto& p : a) {
        for (const auto& q : b) {
            if (anticomm_hp(p, q)) return false;
        }
    }
    return true;
}

using UnsignedPauli = std::pair<Bits, Bits>;

std::vector<UnsignedPauli> sorted_unsigned_key(const std::vector<HPauli>& axes) {
    std::vector<UnsignedPauli> key;
    key.reserve(axes.size());
    for (const auto& p : axes) key.push_back({p.x, p.z});
    std::sort(key.begin(), key.end());
    return key;
}

// Pass 4.1: Generalized S_init-subspace pre-closure with incremental RREF!
struct SubspaceStats {
    int subspace_subs = 0;
    int dropped_trivial = 0;
    int merged_pairs = 0;
    int magic_out = 0;
    int rot_out = 0;
};

SubspaceStats run_subspace_preclosure(int n, std::vector<StreamItem>& stream) {
    SubspaceStats st;
    bool changed = true;
    int outer_guard = 0;
    while (changed && ++outer_guard <= 32) {
        changed = false;

        // Step 1: Prefix GF(2) subspace ker(X_{<= i}) canonicalization (incremental RREF!)
        IncrementalRref prefix_x(n);
        std::vector<StreamItem> next_stream;
        next_stream.reserve(stream.size());

        for (auto& it : stream) {
            // Copy prefix RREF and insert current item's X rows (<= 3 rows!).
            IncrementalRref cur_x = prefix_x;
            for (const auto& ax : it.axes) {
                if (!is_zero_bits(ax.x)) cur_x.add_row(ax.x);
            }
            const auto ker = cur_x.kernel_basis();

            if ((it.type == ItemType::Magic || it.type == ItemType::Rot) && !ker.empty()) {
                for (auto& ax : it.axes) {
                    for (const auto& [piv, v] : ker) {
                        if (getb(ax.z, piv)) {
                            mul_pure_z_inplace(ax, v);
                            ++st.subspace_subs;
                            changed = true;
                        }
                    }
                }
                // Check for +I axes (trivial identity -> delete!)
                bool has_plus_id = false;
                std::vector<int> minus_idx;
                for (int idx = 0; idx < static_cast<int>(it.axes.size()); ++idx) {
                    if (it.axes[idx].is_id()) {
                        if (it.axes[idx].s == 0) has_plus_id = true;
                        else minus_idx.push_back(idx);
                    }
                }
                if (has_plus_id) {
                    ++st.dropped_trivial;
                    changed = true;
                    continue;
                }
                if (!minus_idx.empty()) {
                    ++st.dropped_trivial;
                    changed = true;
                    if (it.type == ItemType::Rot || it.kind == "t" || it.kind == "tdg") {
                        // Rotation / T on -I is global phase -> delete!
                        continue;
                    }
                    std::vector<HPauli> rem;
                    for (int idx = 0; idx < static_cast<int>(it.axes.size()); ++idx) {
                        if (std::find(minus_idx.begin(), minus_idx.end(), idx) == minus_idx.end()) {
                            rem.push_back(it.axes[idx]);
                        }
                    }
                    if (it.kind == "ccz") {
                        if (rem.size() == 2) {
                            for (const auto& r : rem) if (!is_zero_bits(r.x)) prefix_x.add_row(r.x);
                            next_stream.push_back({ItemType::Cliff, "cz", std::move(rem)});
                        } else if (rem.size() == 1) {
                            if (!is_zero_bits(rem[0].x)) prefix_x.add_row(rem[0].x);
                            next_stream.push_back({ItemType::Cliff, "z", std::move(rem)});
                        }
                    } else if (it.kind == "cs" || it.kind == "csdg") {
                        if (rem.size() == 1) {
                            if (!is_zero_bits(rem[0].x)) prefix_x.add_row(rem[0].x);
                            next_stream.push_back({ItemType::Cliff, it.kind == "cs" ? "s" : "sdg", std::move(rem)});
                        }
                    }
                    continue;
                }
                // Also collapse duplicate axes inside a single CS/CCZ (e.g. CCZ(P, P, Q) = CZ(P, Q))!
                if (it.type == ItemType::Magic && (it.kind == "ccz" || it.kind == "cs" || it.kind == "csdg")) {
                    bool dup_handled = false;
                    for (size_t a = 0; a < it.axes.size() && !dup_handled; ++a) {
                        for (size_t b = a + 1; b < it.axes.size() && !dup_handled; ++b) {
                            if (it.axes[a].x == it.axes[b].x && it.axes[a].z == it.axes[b].z) {
                                dup_handled = true;
                                ++st.dropped_trivial;
                                changed = true;
                                if (it.axes[a].s != it.axes[b].s) {
                                    // x_a * (1 - x_a) = 0 -> identity!
                                } else if (it.kind == "cs" || it.kind == "csdg") {
                                    // CS(P, P) = S(P)
                                    if (!is_zero_bits(it.axes[a].x)) prefix_x.add_row(it.axes[a].x);
                                    next_stream.push_back({ItemType::Cliff, it.kind == "cs" ? "s" : "sdg", {it.axes[a]}});
                                } else {
                                    // CCZ(P, P, Q) = CZ(P, Q)
                                    const size_t c_idx = 3 - a - b;
                                    if (!is_zero_bits(it.axes[a].x)) prefix_x.add_row(it.axes[a].x);
                                    if (!is_zero_bits(it.axes[c_idx].x)) prefix_x.add_row(it.axes[c_idx].x);
                                    next_stream.push_back({ItemType::Cliff, "cz", {it.axes[a], it.axes[c_idx]}});
                                }
                            }
                        }
                    }
                    if (dup_handled) continue;
                }
            }

            for (const auto& ax : it.axes) {
                if (!is_zero_bits(ax.x)) prefix_x.add_row(ax.x);
            }
            next_stream.push_back(std::move(it));
        }
        stream = std::move(next_stream);

        // Step 2: Commuting identical-axis magic pair cancellation / Clifford collapse!
        // Window-bounded scan for large circuits so worst-case stays fast.
        size_t i = 0;
        while (i < stream.size()) {
            if (stream[i].type != ItemType::Magic) { ++i; continue; }
            const std::string& ki = stream[i].kind;
            const auto key_i = sorted_unsigned_key(stream[i].axes);
            bool merged = false;
            const size_t j_end = std::min(stream.size(), i + 512);
            for (size_t j = i + 1; j < j_end; ++j) {
                if (stream[j].type != ItemType::Magic) continue;
                const std::string& kj = stream[j].kind;
                const bool same_fam =
                    (ki == "ccz" && kj == "ccz") ||
                    ((ki == "cs" || ki == "csdg") && (kj == "cs" || kj == "csdg")) ||
                    ((ki == "t" || ki == "tdg") && (kj == "t" || kj == "tdg"));
                if (!same_fam) continue;
                if (sorted_unsigned_key(stream[j].axes) != key_i) continue;

                bool comm = true;
                for (size_t k = i + 1; k < j; ++k) {
                    if (!axes_commute(stream[j].axes, stream[k].axes)) { comm = false; break; }
                }
                if (!comm) continue;

                // Map unsigned key -> sign for i and j
                auto find_sign = [](const std::vector<HPauli>& axs, const UnsignedPauli& uk) -> uint8_t {
                    for (const auto& p : axs) {
                        if (p.x == uk.first && p.z == uk.second) return p.s;
                    }
                    return 0;
                };
                std::vector<StreamItem> repl;
                if (ki == "ccz") {
                    std::vector<UnsignedPauli> diffs, same;
                    for (const auto& uk : key_i) {
                        if (find_sign(stream[i].axes, uk) != find_sign(stream[j].axes, uk)) diffs.push_back(uk);
                        else same.push_back(uk);
                    }
                    auto mk = [&](const UnsignedPauli& uk) -> HPauli {
                        return {uk.first, uk.second, find_sign(stream[i].axes, uk)};
                    };
                    if (diffs.empty()) {
                        // exact cancellation
                    } else if (diffs.size() == 1) {
                        repl.push_back({ItemType::Cliff, "cz", {mk(same[0]), mk(same[1])}});
                    } else if (diffs.size() == 2) {
                        HPauli ca = mk(same[0]), da = mk(diffs[0]), db = mk(diffs[1]);
                        repl.push_back({ItemType::Cliff, "z", {ca}});
                        repl.push_back({ItemType::Cliff, "cz", {da, ca}});
                        repl.push_back({ItemType::Cliff, "cz", {db, ca}});
                    } else {
                        std::vector<HPauli> axs = {mk(key_i[0]), mk(key_i[1]), mk(key_i[2])};
                        for (const auto& a : axs) repl.push_back({ItemType::Cliff, "z", {a}});
                        for (int u = 0; u < 3; ++u)
                            for (int v = u + 1; v < 3; ++v)
                                repl.push_back({ItemType::Cliff, "cz", {axs[u], axs[v]}});
                    }
                } else if (ki == "cs" || ki == "csdg") {
                    bool all_same_s = true;
                    for (const auto& uk : key_i) {
                        if (find_sign(stream[i].axes, uk) != find_sign(stream[j].axes, uk)) {
                            all_same_s = false; break;
                        }
                    }
                    if (!all_same_s) continue;
                    if (ki == kj) {
                        repl.push_back({ItemType::Cliff, "cz", stream[i].axes});
                    }
                } else {
                    const uint8_t si = stream[i].axes[0].s;
                    const uint8_t sj = stream[j].axes[0].s;
                    const int eff_i = ((ki == "t") ^ (si == 1)) ? 1 : -1;
                    const int eff_j = ((kj == "t") ^ (sj == 1)) ? 1 : -1;
                    const int tot = eff_i + eff_j;
                    HPauli pos_ax = {key_i[0].first, key_i[0].second, 0};
                    if (tot == 2)       repl.push_back({ItemType::Cliff, "s", {pos_ax}});
                    else if (tot == -2) repl.push_back({ItemType::Cliff, "sdg", {pos_ax}});
                }
                ++st.merged_pairs;
                stream.erase(stream.begin() + static_cast<ptrdiff_t>(j));
                stream.erase(stream.begin() + static_cast<ptrdiff_t>(i));
                stream.insert(stream.begin() + static_cast<ptrdiff_t>(i), repl.begin(), repl.end());
                changed = true;
                merged = true;
                break;
            }
            if (!merged) ++i;
        }
    }

    st.magic_out = 0;
    st.rot_out = 0;
    for (const auto& it : stream) {
        if (it.type == ItemType::Magic) {
            st.magic_out += (it.kind == "ccz" ? 3 : (it.kind == "cs" || it.kind == "csdg") ? 2 : 1);
        } else if (it.type == ItemType::Rot) {
            ++st.rot_out;
        }
    }
    return st;
}

// ============================================================================
// Exact Z_8 Phase Polynomial on d <= 63 variables
// ============================================================================

struct Z8Poly {
    int d = 0;
    std::vector<int> l;                        // [0..d-1] mod 8
    std::map<std::pair<int, int>, int> q;      // (i < j) -> coeff mod 8
    std::map<std::tuple<int, int, int>, int> c; // (i < j < k) -> coeff mod 8

    explicit Z8Poly(int d_ = 0) : d(d_), l(d_, 0) {}

    void add_l(int i, int val) { l[i] = (l[i] + val) & 7; }

    void add_q(int i, int j, int val) {
        if (i == j) { add_l(i, val); return; }
        if (i > j) std::swap(i, j);
        auto key = std::make_pair(i, j);
        int v = (q[key] + val) & 7;
        if (v) q[key] = v;
        else q.erase(key);
    }

    void add_c(int i, int j, int k, int val) {
        if (i == j) { add_q(i, k, val); return; }
        if (i == k) { add_q(i, j, val); return; }
        if (j == k) { add_q(i, j, val); return; }
        if (i > j) std::swap(i, j);
        if (j > k) std::swap(j, k);
        if (i > j) std::swap(i, j);
        auto key = std::make_tuple(i, j, k);
        int v = (c[key] + val) & 7;
        if (v) c[key] = v;
        else c.erase(key);
    }

    void add_t_parity(uint64_t mask, int coeff, int sign) {
        const int eff = ((sign ? -coeff : coeff) & 7);
        if (eff == 0 || mask == 0) return;
        std::vector<int> bits;
        uint64_t m = mask;
        while (m) {
            bits.push_back(__builtin_ctzll(m));
            m &= m - 1;
        }
        const int sz = static_cast<int>(bits.size());
        for (int b : bits) add_l(b, eff);
        const int c2 = ((-2 * eff) & 7);
        if (c2) {
            for (int a = 0; a < sz; ++a)
                for (int b = a + 1; b < sz; ++b)
                    add_q(bits[a], bits[b], c2);
        }
        const int c3 = ((4 * eff) & 7);
        if (c3) {
            for (int a = 0; a < sz; ++a)
                for (int b = a + 1; b < sz; ++b)
                    for (int ci = b + 1; ci < sz; ++ci)
                        add_c(bits[a], bits[b], bits[ci], c3);
        }
    }

    void add_cs_parities(uint64_t m1, int s1, uint64_t m2, int s2, int coeff) {
        struct Term { uint64_t mask; int v; };
        auto expand_mod4 = [&](uint64_t mask, int s) {
            std::vector<int> bits;
            uint64_t m = mask;
            while (m) { bits.push_back(__builtin_ctzll(m)); m &= m - 1; }
            std::vector<Term> ts;
            if (s) ts.push_back({0ULL, 1});
            const int sg = s ? 3 : 1;
            for (int b : bits) ts.push_back({1ULL << b, sg});
            for (size_t a = 0; a < bits.size(); ++a)
                for (size_t b = a + 1; b < bits.size(); ++b)
                    ts.push_back({(1ULL << bits[a]) | (1ULL << bits[b]), 2});
            return ts;
        };
        const auto t1 = expand_mod4(m1, s1);
        const auto t2 = expand_mod4(m2, s2);
        for (const auto& a : t1) {
            for (const auto& b : t2) {
                const int val = (coeff * a.v * b.v) & 7;
                if (val == 0) continue;
                const uint64_t u = a.mask | b.mask;
                const int w = popc64(u);
                if (w == 0) continue;
                if (w == 1) {
                    add_l(__builtin_ctzll(u), val);
                } else if (w == 2) {
                    int i = __builtin_ctzll(u);
                    int j = __builtin_ctzll(u & (u - 1));
                    add_q(i, j, val);
                } else if (w == 3) {
                    uint64_t t = u;
                    int i = __builtin_ctzll(t); t &= t - 1;
                    int j = __builtin_ctzll(t); t &= t - 1;
                    int k = __builtin_ctzll(t);
                    add_c(i, j, k, val);
                }
            }
        }
    }

    void add_ccz_parities(uint64_t m1, int s1, uint64_t m2, int s2, uint64_t m3, int s3) {
        auto expand_mod2 = [&](uint64_t mask, int s) {
            std::vector<uint64_t> ts;
            if (s) ts.push_back(0ULL);
            uint64_t m = mask;
            while (m) {
                ts.push_back(1ULL << __builtin_ctzll(m));
                m &= m - 1;
            }
            return ts;
        };
        const auto t1 = expand_mod2(m1, s1);
        const auto t2 = expand_mod2(m2, s2);
        const auto t3 = expand_mod2(m3, s3);
        for (uint64_t u1 : t1) {
            for (uint64_t u2 : t2) {
                const uint64_t u12 = u1 | u2;
                for (uint64_t u3 : t3) {
                    const uint64_t u = u12 | u3;
                    const int w = popc64(u);
                    if (w == 0) continue;
                    if (w == 1) {
                        add_l(__builtin_ctzll(u), 4);
                    } else if (w == 2) {
                        int i = __builtin_ctzll(u);
                        int j = __builtin_ctzll(u & (u - 1));
                        add_q(i, j, 4);
                    } else if (w == 3) {
                        uint64_t t = u;
                        int i = __builtin_ctzll(t); t &= t - 1;
                        int j = __builtin_ctzll(t); t &= t - 1;
                        int k = __builtin_ctzll(t);
                        add_c(i, j, k, 4);
                    }
                }
            }
        }
    }

    int count_ccz() const {
        int cnt = 0;
        for (const auto& [k, v] : c) if ((v >> 2) & 1) ++cnt;
        return cnt;
    }
    int count_cs() const {
        int cnt = 0;
        for (const auto& [k, v] : q) if ((v >> 1) & 1) ++cnt;
        return cnt;
    }
    int count_t() const {
        int cnt = 0;
        for (int v : l) if (v & 1) ++cnt;
        return cnt;
    }
    int magic_cost() const {
        return 3 * count_ccz() + 2 * count_cs() + count_t();
    }
};

// ============================================================================
// Module 4.2A: Cubic-Radical GL(d, F_2) Compression
// ============================================================================

std::vector<std::pair<int, uint64_t>> gf2_nullspace_u64(int d, const std::vector<uint64_t>& rows) {
    std::map<int, uint64_t> pivots;
    for (uint64_t x : rows) {
        for (const auto& [pc, prow] : pivots) {
            if ((x >> pc) & 1ULL) x ^= prow;
        }
        if (x == 0) continue;
        const int col = __builtin_ctzll(x);
        for (auto& [pc, prow] : pivots) {
            if ((prow >> col) & 1ULL) prow ^= x;
        }
        pivots[col] = x;
    }
    std::vector<std::pair<int, uint64_t>> basis;
    for (int f = 0; f < d; ++f) {
        if (pivots.count(f)) continue;
        uint64_t v = (1ULL << f);
        for (const auto& [pc, prow] : pivots) {
            if ((prow >> f) & 1ULL) v |= (1ULL << pc);
        }
        basis.push_back({f, v});
    }
    return basis;
}

std::vector<uint64_t> gf2_invert_u64(int d, std::vector<uint64_t> M) {
    std::vector<uint64_t> Inv(d, 0);
    for (int i = 0; i < d; ++i) Inv[i] = (1ULL << i);
    for (int col = 0; col < d; ++col) {
        int piv = -1;
        for (int r = col; r < d; ++r) {
            if ((M[r] >> col) & 1ULL) { piv = r; break; }
        }
        if (piv < 0) return {};
        if (piv != col) {
            std::swap(M[col], M[piv]);
            std::swap(Inv[col], Inv[piv]);
        }
        for (int r = 0; r < d; ++r) {
            if (r != col && ((M[r] >> col) & 1ULL)) {
                M[r] ^= M[col];
                Inv[r] ^= Inv[col];
            }
        }
    }
    return Inv;
}

std::vector<std::pair<int, int>> synthesize_cnot_u64(int d, std::vector<uint64_t> M) {
    std::vector<std::pair<int, int>> ops;
    for (int col = 0; col < d; ++col) {
        int piv = -1;
        for (int r = col; r < d; ++r) {
            if ((M[r] >> col) & 1ULL) { piv = r; break; }
        }
        if (piv < 0) return {};
        if (piv != col) {
            M[col] ^= M[piv]; ops.push_back({piv, col});
            M[piv] ^= M[col]; ops.push_back({col, piv});
            M[col] ^= M[piv]; ops.push_back({piv, col});
        }
        for (int r = 0; r < d; ++r) {
            if (r != col && ((M[r] >> col) & 1ULL)) {
                M[r] ^= M[col];
                ops.push_back({col, r});
            }
        }
    }
    std::reverse(ops.begin(), ops.end());
    return ops;
}

Z8Poly transform_z8poly_linear(const Z8Poly& poly, const std::vector<uint64_t>& A_inv_rows) {
    Z8Poly Q(poly.d);
    for (int i = 0; i < poly.d; ++i) {
        if (poly.l[i]) Q.add_t_parity(A_inv_rows[i], poly.l[i], 0);
    }
    for (const auto& [ij, v] : poly.q) {
        if (v) Q.add_cs_parities(A_inv_rows[ij.first], 0, A_inv_rows[ij.second], 0, v);
    }
    for (const auto& [ijk, v] : poly.c) {
        if ((v >> 2) & 1) {
            Q.add_ccz_parities(A_inv_rows[std::get<0>(ijk)], 0,
                               A_inv_rows[std::get<1>(ijk)], 0,
                               A_inv_rows[std::get<2>(ijk)], 0);
        }
    }
    return Q;
}

struct RadicalResult {
    bool applied = false;
    std::vector<std::pair<int, int>> cnot_ops;
    Z8Poly Q;
    int dim_k3 = 0;
};

RadicalResult apply_cubic_radical_compression(const Z8Poly& poly) {
    RadicalResult res;
    res.Q = poly;
    if (poly.c.empty() || poly.d <= 1 || poly.d > 63) return res;

    std::map<std::pair<int, int>, uint64_t> pair_rows;
    for (const auto& [ijk, v] : poly.c) {
        if (!((v >> 2) & 1)) continue;
        const int i = std::get<0>(ijk);
        const int j = std::get<1>(ijk);
        const int k = std::get<2>(ijk);
        pair_rows[{j, k}] ^= (1ULL << i);
        pair_rows[{i, k}] ^= (1ULL << j);
        pair_rows[{i, j}] ^= (1ULL << k);
    }
    std::vector<uint64_t> rows;
    rows.reserve(pair_rows.size());
    for (const auto& [p, m] : pair_rows) if (m) rows.push_back(m);

    const auto ker = gf2_nullspace_u64(poly.d, rows);
    if (ker.empty()) return res;

    std::vector<char> is_piv(poly.d, 0);
    for (const auto& [piv, v] : ker) is_piv[piv] = 1;

    std::vector<uint64_t> cols_inv;
    cols_inv.reserve(poly.d);
    for (int i = 0; i < poly.d; ++i) if (!is_piv[i]) cols_inv.push_back(1ULL << i);
    for (const auto& [piv, v] : ker) cols_inv.push_back(v);

    std::vector<uint64_t> A_inv_rows(poly.d, 0);
    for (int col = 0; col < poly.d; ++col) {
        for (int row = 0; row < poly.d; ++row) {
            if ((cols_inv[col] >> row) & 1ULL) A_inv_rows[row] |= (1ULL << col);
        }
    }
    const auto A_rows = gf2_invert_u64(poly.d, A_inv_rows);
    if (A_rows.empty()) return res;

    Z8Poly Q = transform_z8poly_linear(poly, A_inv_rows);
    if (Q.count_ccz() < poly.count_ccz()) {
        res.applied = true;
        res.cnot_ops = synthesize_cnot_u64(poly.d, A_rows);
        res.Q = std::move(Q);
        res.dim_k3 = static_cast<int>(ker.size());
    }
    return res;
}

// ============================================================================
// Module 4.2B: Collective-Parity Clique & Complete-Multipartite Factorization
// ============================================================================

struct ParityGate {
    std::string kind;  // "t","tdg","cs","csdg","cz","s","sdg","z"
    std::vector<uint64_t> masks;
};

bool try_collective_parity_quadratic(const Z8Poly& poly,
                                     bool allow_multi_qubit_magic,
                                     std::vector<ParityGate>& out_gates) {
    out_gates.clear();
    if (!poly.c.empty() || poly.d < 4 || poly.d > 63) return false;

    const int d = poly.d;
    std::vector<uint64_t> adj(d, 0);
    std::vector<std::pair<int, int>> edges;
    for (const auto& [ij, v] : poly.q) {
        if ((v >> 1) & 1) {
            adj[ij.first]  |= (1ULL << ij.second);
            adj[ij.second] |= (1ULL << ij.first);
            edges.push_back(ij);
        }
    }
    if (static_cast<int>(edges.size()) <= d) return false;

    std::map<uint64_t, std::vector<int>> parts_map;
    for (int u = 0; u < d; ++u) parts_map[adj[u]].push_back(u);

    bool is_complete_multipartite = true;
    const uint64_t full_mask = (d == 64) ? ~0ULL : ((1ULL << d) - 1ULL);
    for (const auto& [am, part] : parts_map) {
        uint64_t pmask = 0;
        for (int u : part) pmask |= (1ULL << u);
        const uint64_t expected = full_mask ^ pmask;
        for (int u : part) {
            if (adj[u] != expected) { is_complete_multipartite = false; break; }
        }
        if (!is_complete_multipartite) break;
    }

    std::vector<std::pair<int, std::vector<int>>> cliques;
    std::vector<std::tuple<int, int, int>> extra_edges;

    std::vector<int> active;
    for (int u = 0; u < d; ++u) if (adj[u] != 0) active.push_back(u);
    if (static_cast<int>(active.size()) < 4) return false;

    if (is_complete_multipartite) {
        cliques.push_back({1, active});
        for (const auto& [am, part] : parts_map) {
            if (part.size() >= 2 && adj[part[0]] != 0) cliques.push_back({-1, part});
        }
    } else {
        if (!allow_multi_qubit_magic) return false;
        std::vector<std::pair<int, int>> missing;
        for (size_t a = 0; a < active.size(); ++a) {
            for (size_t b = a + 1; b < active.size(); ++b) {
                int u = active[a], v = active[b];
                if (!((adj[u] >> v) & 1ULL)) missing.push_back({u, v});
            }
        }
        if (static_cast<int>(active.size()) + 1 + 2 * static_cast<int>(missing.size()) <
            static_cast<int>(1.4 * edges.size())) {
            cliques.push_back({1, active});
            for (const auto& [u, v] : missing) extra_edges.push_back({-1, u, v});
        } else {
            return false;
        }
    }

    std::map<uint64_t, int> t_parities;
    Z8Poly rem = poly;

    for (const auto& [sg, verts] : cliques) {
        const int k = static_cast<int>(verts.size());
        uint64_t p_mask = 0;
        for (int u : verts) p_mask |= (1ULL << u);
        for (int u : verts) {
            const uint64_t pm = p_mask ^ (1ULL << u);
            t_parities[pm] = (t_parities[pm] + ((-sg) & 7)) & 7;
        }
        t_parities[p_mask] = (t_parities[p_mask] + ((sg * (k - 3)) & 7)) & 7;
    }
    for (int i = 0; i < d; ++i) {
        if (rem.l[i] & 1) {
            const uint64_t pm = (1ULL << i);
            t_parities[pm] = (t_parities[pm] + 1) & 7;
        }
    }

    int magic_cost_out = 0;
    for (const auto& [pm, val] : t_parities) {
        if (pm == 0 || !(val & 1)) continue;
        ++magic_cost_out;
        if (val == 1 || val == 5) {
            out_gates.push_back({"t", {pm}});
            rem.add_t_parity(pm, -1, 0);
        } else {
            out_gates.push_back({"tdg", {pm}});
            rem.add_t_parity(pm, 1, 0);
        }
    }
    for (const auto& [sg, u, v] : extra_edges) {
        magic_cost_out += 2;
        if (sg < 0) {
            out_gates.push_back({"csdg", {1ULL << u, 1ULL << v}});
            rem.add_cs_parities(1ULL << u, 0, 1ULL << v, 0, 2);
        } else {
            out_gates.push_back({"cs", {1ULL << u, 1ULL << v}});
            rem.add_cs_parities(1ULL << u, 0, 1ULL << v, 0, 6);
        }
    }

    // Strict soundness verification: residual MUST be 100% Clifford!
    if (!rem.c.empty()) return false;
    for (const auto& [ij, v] : rem.q) {
        if (v != 4) return false;
        out_gates.push_back({"cz", {1ULL << ij.first, 1ULL << ij.second}});
    }
    for (int i = 0; i < d; ++i) {
        const int v = rem.l[i];
        if (v & 1) return false;
        if (v == 2)      out_gates.push_back({"s",   {1ULL << i}});
        else if (v == 4) out_gates.push_back({"z",   {1ULL << i}});
        else if (v == 6) out_gates.push_back({"sdg", {1ULL << i}});
    }
    return magic_cost_out < poly.magic_cost();
}

// ============================================================================
// Module 4.2C: Exact Heyfron-Campbell TODD (Third-Order Duplicate & Destroy)
// ============================================================================

std::vector<uint64_t> initial_parity_columns(const Z8Poly& poly) {
    std::set<uint64_t> col_set;
    auto toggle = [&](uint64_t m) {
        if (m == 0) return;
        auto it = col_set.find(m);
        if (it != col_set.end()) col_set.erase(it);
        else col_set.insert(m);
    };
    for (const auto& [ijk, v] : poly.c) {
        if (!((v >> 2) & 1)) continue;
        uint64_t bi = 1ULL << std::get<0>(ijk);
        uint64_t bj = 1ULL << std::get<1>(ijk);
        uint64_t bk = 1ULL << std::get<2>(ijk);
        toggle(bi); toggle(bj); toggle(bk);
        toggle(bi | bj); toggle(bi | bk); toggle(bj | bk);
        toggle(bi | bj | bk);
    }
    for (const auto& [ij, v] : poly.q) {
        if (!((v >> 1) & 1)) continue;
        uint64_t bi = 1ULL << ij.first;
        uint64_t bj = 1ULL << ij.second;
        toggle(bi); toggle(bj); toggle(bi | bj);
    }
    for (int i = 0; i < poly.d; ++i) {
        if (poly.l[i] & 1) toggle(1ULL << i);
    }
    return std::vector<uint64_t>(col_set.begin(), col_set.end());
}

// Bit-vector of fixed max width up to 192 bits (3 uint64_t words -> supports up to 191 TODD columns).
struct TodVec {
    std::array<uint64_t, 3> w{{0, 0, 0}};
    bool operator==(const TodVec& o) const { return w == o.w; }
    bool operator<(const TodVec& o) const { return w < o.w; }
    bool is_zero() const { return (w[0] | w[1] | w[2]) == 0; }
    void set(int bit) { w[bit >> 6] |= (1ULL << (bit & 63)); }
    bool get(int bit) const { return ((w[bit >> 6] >> (bit & 63)) & 1ULL) != 0; }
    void xor_with(const TodVec& o) { w[0] ^= o.w[0]; w[1] ^= o.w[1]; w[2] ^= o.w[2]; }
    int lsb() const {
        if (w[0]) return __builtin_ctzll(w[0]);
        if (w[1]) return 64 + __builtin_ctzll(w[1]);
        if (w[2]) return 128 + __builtin_ctzll(w[2]);
        return -1;
    }
    int dot_parity(const TodVec& o) const {
        return (popc64(w[0] & o.w[0]) + popc64(w[1] & o.w[1]) + popc64(w[2] & o.w[2])) & 1;
    }
};

bool todd_find_nullvec(int n_vars,
                       const std::vector<TodVec>& eqs,
                       int fixed_one,
                       int fixed_zero,
                       TodVec& y_out) {
    TodVec fixed_mask, ones_mask;
    fixed_mask.set(fixed_one);
    ones_mask.set(fixed_one);
    fixed_mask.set(fixed_zero);

    std::vector<int> piv_idx(n_vars, -1);
    std::vector<int> piv_cols;
    std::vector<TodVec> piv_rows;
    std::vector<uint8_t> piv_rhs;
    piv_cols.reserve(n_vars);
    piv_rows.reserve(n_vars);
    piv_rhs.reserve(n_vars);

    for (const auto& r : eqs) {
        uint8_t rhs = static_cast<uint8_t>(r.dot_parity(ones_mask));
        TodVec m;
        for (int k = 0; k < 3; ++k) m.w[k] = r.w[k] & (~fixed_mask.w[k]);
        while (true) {
            const int col = m.lsb();
            if (col < 0) break;
            const int pi = piv_idx[col];
            if (pi >= 0) {
                m.xor_with(piv_rows[pi]);
                rhs ^= piv_rhs[pi];
            } else {
                piv_idx[col] = static_cast<int>(piv_rows.size());
                piv_cols.push_back(col);
                piv_rows.push_back(m);
                piv_rhs.push_back(rhs);
                break;
            }
        }
        if (m.is_zero() && rhs == 1) return false;
    }

    // Back-substitution in descending pivot column order
    std::vector<int> order(piv_cols.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return piv_cols[a] > piv_cols[b]; });

    y_out = ones_mask;
    for (int idx : order) {
        const int col = piv_cols[idx];
        const int val = (piv_rhs[idx] ^ piv_rows[idx].dot_parity(y_out)) & 1;
        if (val) y_out.set(col);
    }
    return true;
}

std::vector<uint64_t> todd_optimize(int d,
                                    std::vector<uint64_t> cols,
                                    int max_passes = 20,
                                    double time_budget_ms = 40.0) {
    const auto t0 = std::chrono::steady_clock::now();
    // Deduplicate mod 2
    {
        std::set<uint64_t> s;
        for (uint64_t c : cols) {
            if (c == 0) continue;
            auto it = s.find(c);
            if (it != s.end()) s.erase(it);
            else s.insert(c);
        }
        cols.assign(s.begin(), s.end());
    }
    if (d <= 0 || d > 24 || cols.size() <= 1 || cols.size() > 160) return cols;

    for (int pass = 0; pass < max_passes; ++pass) {
        const int t = static_cast<int>(cols.size());
        if (t <= 1) break;
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (elapsed_ms > time_budget_ms) break;

        std::vector<TodVec> row_bit(d);
        for (int m = 0; m < t; ++m) {
            uint64_t x = cols[m];
            while (x) {
                const int i = __builtin_ctzll(x);
                row_bit[i].set(m);
                x &= x - 1;
            }
        }
        std::vector<std::vector<TodVec>> pair_bit(d, std::vector<TodVec>(d));
        for (int i = 0; i < d; ++i) {
            for (int j = i + 1; j < d; ++j) {
                for (int w = 0; w < 3; ++w)
                    pair_bit[i][j].w[w] = pair_bit[j][i].w[w] = row_bit[i].w[w] & row_bit[j].w[w];
            }
        }
        TodVec full_t1;
        for (int m = 0; m <= t; ++m) full_t1.set(m);

        bool improved = false;
        for (int u = 0; u < t && !improved; ++u) {
            for (int v = u + 1; v < t && !improved; ++v) {
                const uint64_t z = cols[u] ^ cols[v];
                if (z == 0) continue;

                std::vector<TodVec> eqs;
                eqs.reserve(1 + d * d);
                eqs.push_back(full_t1);

                // Quadratic constraints
                for (int i = 0; i < d; ++i) {
                    const int zi = (z >> i) & 1ULL;
                    for (int j = i + 1; j < d; ++j) {
                        const int zj = (z >> j) & 1ULL;
                        if (zi || zj) {
                            TodVec r;
                            if (zi) r.xor_with(row_bit[j]);
                            if (zj) r.xor_with(row_bit[i]);
                            if (zi && zj) r.xor_with(full_t1);
                            if (!r.is_zero()) eqs.push_back(r);
                        }
                    }
                }
                // Cubic constraints
                for (int i = 0; i < d; ++i) {
                    const int zi = (z >> i) & 1ULL;
                    for (int j = i + 1; j < d; ++j) {
                        const int zj = (z >> j) & 1ULL;
                        for (int k = j + 1; k < d; ++k) {
                            const int zk = (z >> k) & 1ULL;
                            if (zi || zj || zk) {
                                TodVec r;
                                if (zi) r.xor_with(pair_bit[j][k]);
                                if (zj) r.xor_with(pair_bit[i][k]);
                                if (zk) r.xor_with(pair_bit[i][j]);
                                if (zi && zj) r.xor_with(row_bit[k]);
                                if (zi && zk) r.xor_with(row_bit[j]);
                                if (zj && zk) r.xor_with(row_bit[i]);
                                if (zi && zj && zk) r.xor_with(full_t1);
                                if (!r.is_zero()) eqs.push_back(r);
                            }
                        }
                    }
                }

                TodVec y;
                if (todd_find_nullvec(t + 1, eqs, u, v, y)) {
                    std::set<uint64_t> ns;
                    auto tog = [&](uint64_t cv) {
                        if (cv == 0) return;
                        auto it = ns.find(cv);
                        if (it != ns.end()) ns.erase(it);
                        else ns.insert(cv);
                    };
                    for (int m = 0; m < t; ++m) {
                        tog(cols[m] ^ (y.get(m) ? z : 0ULL));
                    }
                    if (y.get(t)) tog(z);
                    if (static_cast<int>(ns.size()) < t) {
                        cols.assign(ns.begin(), ns.end());
                        improved = true;
                    }
                }
                if ((v & 15) == 0) {
                    const double el = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    if (el > time_budget_ms) return cols;
                }
            }
        }
        if (!improved) break;
    }
    return cols;
}

bool resynthesize_poly_todd(const Z8Poly& poly,
                            int target_cost_strict_below,
                            std::vector<ParityGate>& out_gates) {
    out_gates.clear();
    if (poly.d <= 0 || poly.d > 24) return false;
    auto init_cols = initial_parity_columns(poly);
    if (init_cols.empty() || init_cols.size() > 160) return false;
    auto opt_cols = todd_optimize(poly.d, init_cols);
    if (static_cast<int>(opt_cols.size()) >= target_cost_strict_below) return false;

    Z8Poly rem = poly;
    for (uint64_t pm : opt_cols) {
        out_gates.push_back({"t", {pm}});
        rem.add_t_parity(pm, -1, 0);
    }
    // Verify residual is 100% Clifford!
    if (!rem.c.empty()) return false;
    for (const auto& [ij, v] : rem.q) {
        if (v != 4) return false;
        out_gates.push_back({"cz", {1ULL << ij.first, 1ULL << ij.second}});
    }
    for (int i = 0; i < poly.d; ++i) {
        const int v = rem.l[i];
        if (v & 1) return false;
        if (v == 2)      out_gates.push_back({"s",   {1ULL << i}});
        else if (v == 4) out_gates.push_back({"z",   {1ULL << i}});
        else if (v == 6) out_gates.push_back({"sdg", {1ULL << i}});
    }
    return true;
}

// ============================================================================
// Commuting Cluster Partitioning, Pauli Basis Extraction & Diagonalization
// ============================================================================

struct DiagResult {
    bool ok = false;
    std::vector<ParsedOp> ops_fwd;
    std::vector<int> targets;
    std::vector<uint8_t> signs;
};

DiagResult diagonalize_commuting_paulis(int n, const std::vector<HPauli>& paulis) {
    DiagResult res;
    std::vector<HPauli> ps = paulis;
    const int k = static_cast<int>(ps.size());
    std::vector<char> used(n, 0);

    auto apply_h = [&](int a) {
        res.ops_fwd.push_back({"h", {a}});
        for (auto& p : ps) {
            const bool xa = getb(p.x, a), za = getb(p.z, a);
            if (xa && za) p.s ^= 1;
            setb(p.x, a, za);
            setb(p.z, a, xa);
        }
    };
    auto apply_s = [&](int a) {
        res.ops_fwd.push_back({"s", {a}});
        for (auto& p : ps) {
            const bool xa = getb(p.x, a), za = getb(p.z, a);
            if (xa && za) p.s ^= 1;
            if (xa) flipb(p.z, a);
        }
    };
    auto apply_cx = [&](int a, int b) {
        res.ops_fwd.push_back({"cx", {a, b}});
        for (auto& p : ps) {
            const bool xa = getb(p.x, a), za = getb(p.z, a);
            const bool xb = getb(p.x, b), zb = getb(p.z, b);
            if (xa && zb && (za == xb)) p.s ^= 1;
            if (xa) flipb(p.x, b);
            if (zb) flipb(p.z, a);
        }
    };

    for (int r = 0; r < k; ++r) {
        int piv = -1;
        std::vector<int> supp;
        for (int q = 0; q < n; ++q) {
            if (used[q]) continue;
            if (getb(ps[r].x, q) || getb(ps[r].z, q)) {
                if (piv < 0) piv = q;
                supp.push_back(q);
            }
        }
        if (piv < 0) return {};

        for (int q : supp) {
            const bool xq = getb(ps[r].x, q), zq = getb(ps[r].z, q);
            if (xq && zq) { apply_s(q); apply_h(q); }
            else if (xq)  { apply_h(q); }
        }
        for (int q : supp) {
            if (q != piv) apply_cx(q, piv);
        }
        for (int u = 0; u < n; ++u) {
            if (used[u] && getb(ps[r].z, u)) {
                if (getb(ps[r].x, u)) return {};
                apply_cx(u, piv);
            }
        }
        if (!is_zero_bits(ps[r].x) || popcnt_bits(ps[r].z) != 1 || !getb(ps[r].z, piv)) {
            return {};
        }
        used[piv] = 1;
        res.targets.push_back(piv);
    }

    res.signs.resize(k);
    for (int r = 0; r < k; ++r) res.signs[r] = ps[r].s;
    res.ok = true;
    return res;
}

struct PauliBasis {
    int n = 0;
    int nw = 0;
    std::vector<HPauli> basis;       // independent basis Paulis (s = 0), size d <= 63
    std::vector<int> piv_cols;
    std::vector<Bits> piv_vecs;      // concatenated [x | z] of width 2*n
    std::vector<uint64_t> piv_masks; // coordinates over basis

    static Bits concat_xz(const HPauli& p, int n) {
        const int tot_w = (2 * n + 63) / 64;
        Bits v(tot_w, 0);
        for (int q = 0; q < n; ++q) {
            if (getb(p.x, q)) flipb(v, q);
            if (getb(p.z, q)) flipb(v, n + q);
        }
        return v;
    }

    bool build(int n_, const std::vector<HPauli>& all_p) {
        n = n_;
        nw = (n + 63) / 64;
        basis.clear();
        piv_cols.clear();
        piv_vecs.clear();
        piv_masks.clear();

        for (const auto& p : all_p) {
            if (p.is_id()) continue;
            Bits v = concat_xz(p, n);
            for (size_t i = 0; i < piv_cols.size(); ++i) {
                if (getb(v, piv_cols[i])) xor_into(v, piv_vecs[i]);
            }
            const int col = lsb_bit(v);
            if (col < 0) continue;
            if (basis.size() >= 63) return false;  // rank cap 63

            HPauli bp = p;
            bp.s = 0;
            const int b_idx = static_cast<int>(basis.size());
            basis.push_back(std::move(bp));

            // Re-reduce original vector with masks to keep full RREF!
            Bits vr = concat_xz(basis.back(), n);
            uint64_t bm = (1ULL << b_idx);
            for (size_t i = 0; i < piv_cols.size(); ++i) {
                if (getb(vr, piv_cols[i])) {
                    xor_into(vr, piv_vecs[i]);
                    bm ^= piv_masks[i];
                }
            }
            const int pcol = lsb_bit(vr);
            if (pcol < 0) return false;
            for (size_t i = 0; i < piv_vecs.size(); ++i) {
                if (getb(piv_vecs[i], pcol)) {
                    xor_into(piv_vecs[i], vr);
                    piv_masks[i] ^= bm;
                }
            }
            piv_cols.push_back(pcol);
            piv_vecs.push_back(std::move(vr));
            piv_masks.push_back(bm);
        }
        return true;
    }

    bool decode(const HPauli& p, uint64_t& bm_out, uint8_t& sign_out) const {
        Bits v = concat_xz(p, n);
        uint64_t bm = 0;
        for (size_t i = 0; i < piv_cols.size(); ++i) {
            if (getb(v, piv_cols[i])) {
                xor_into(v, piv_vecs[i]);
                bm ^= piv_masks[i];
            }
        }
        if (!is_zero_bits(v)) return false;
        HPauli prod = HPauli::identity(nw);
        for (size_t i = 0; i < basis.size(); ++i) {
            if ((bm >> i) & 1ULL) prod = mul_comm_hp(prod, basis[i]);
        }
        if (prod.x != p.x || prod.z != p.z) return false;
        bm_out = bm;
        sign_out = static_cast<uint8_t>(p.s ^ prod.s);
        return true;
    }
};

void emit_inv_cliff_ops(std::vector<ParsedOp>& out, const std::vector<ParsedOp>& fwd) {
    for (auto it = fwd.rbegin(); it != fwd.rend(); ++it) {
        if (it->gate == "s") {
            out.push_back({"s", it->q});
            out.push_back({"s", it->q});
            out.push_back({"s", it->q});
        } else {
            out.push_back(*it);
        }
    }
}

void emit_z8_native(std::vector<ParsedOp>& out, const Z8Poly& poly, const std::vector<int>& tgts) {
    for (const auto& [ijk, v] : poly.c) {
        if ((v >> 2) & 1) {
            out.push_back({"ccz", {tgts[std::get<0>(ijk)], tgts[std::get<1>(ijk)], tgts[std::get<2>(ijk)]}});
        }
    }
    for (const auto& [ij, v] : poly.q) {
        int a = tgts[ij.first], b = tgts[ij.second];
        if (v == 2)      out.push_back({"cs", {a, b}});
        else if (v == 6) out.push_back({"csdg", {a, b}});
        else if (v == 4) {
            out.push_back({"h", {b}});
            out.push_back({"cx", {a, b}});
            out.push_back({"h", {b}});
        }
    }
    for (int i = 0; i < poly.d; ++i) {
        const int q = tgts[i];
        const int v = poly.l[i] & 7;
        if (v == 1)      out.push_back({"t", {q}});
        else if (v == 2) out.push_back({"s", {q}});
        else if (v == 3) { out.push_back({"s", {q}}); out.push_back({"t", {q}}); }
        else if (v == 4) { out.push_back({"s", {q}}); out.push_back({"s", {q}}); }
        else if (v == 5) { out.push_back({"s", {q}}); out.push_back({"s", {q}}); out.push_back({"t", {q}}); }
        else if (v == 6) { out.push_back({"s", {q}}); out.push_back({"s", {q}}); out.push_back({"s", {q}}); }
        else if (v == 7) out.push_back({"tdg", {q}});
    }
}

void emit_parity_gates_ops(std::vector<ParsedOp>& out,
                           const std::vector<ParityGate>& gates,
                           const std::vector<int>& tgts) {
    for (const auto& g : gates) {
        if (g.masks.size() == 1) {
            std::vector<int> bits;
            uint64_t m = g.masks[0];
            while (m) { bits.push_back(tgts[__builtin_ctzll(m)]); m &= m - 1; }
            if (bits.empty()) continue;
            const int piv = bits.back();
            for (size_t i = 0; i + 1 < bits.size(); ++i) out.push_back({"cx", {bits[i], piv}});
            if (g.kind == "t" || g.kind == "tdg" || g.kind == "s") {
                out.push_back({g.kind, {piv}});
            } else if (g.kind == "z") {
                out.push_back({"s", {piv}});
                out.push_back({"s", {piv}});
            } else if (g.kind == "sdg") {
                out.push_back({"s", {piv}});
                out.push_back({"s", {piv}});
                out.push_back({"s", {piv}});
            }
            for (int i = static_cast<int>(bits.size()) - 2; i >= 0; --i) {
                out.push_back({"cx", {bits[i], piv}});
            }
        } else if (g.masks.size() == 2) {
            const int a = tgts[__builtin_ctzll(g.masks[0])];
            const int b = tgts[__builtin_ctzll(g.masks[1])];
            if (g.kind == "cz") {
                out.push_back({"h", {b}});
                out.push_back({"cx", {a, b}});
                out.push_back({"h", {b}});
            } else {
                out.push_back({g.kind, {a, b}});
            }
        }
    }
}

std::string negate_rz_gate(const std::string& rz_gate) {
    // rz(<theta>) -> rz(-<theta>) with clean double formatting
    const size_t lp = rz_gate.find('(');
    const size_t rp = rz_gate.rfind(')');
    if (lp == std::string::npos || rp == std::string::npos || rp <= lp + 1) return rz_gate;
    double theta = std::stod(rz_gate.substr(lp + 1, rp - lp - 1));
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", -theta);
    return "rz(" + std::string(buf) + ")";
}

// Re-emit a single cluster from its raw StreamItems (fallback when untouched / T-only preservation).
bool emit_raw_cluster_items(int n, const std::vector<StreamItem>& cl, std::vector<ParsedOp>& out) {
    for (const auto& it : cl) {
        if (it.axes.empty()) continue;
        // Deduplicate axes just in case (all should be independent for valid magic/cliff gates).
        DiagResult dg = diagonalize_commuting_paulis(n, it.axes);
        if (!dg.ok) return false;
        out.insert(out.end(), dg.ops_fwd.begin(), dg.ops_fwd.end());
        const auto& tg = dg.targets;
        const auto& sg = dg.signs;
        if (it.type == ItemType::Rot) {
            const std::string gname = sg[0] ? negate_rz_gate(it.kind) : it.kind;
            out.push_back({gname, {tg[0]}});
        } else if (it.kind == "t" || it.kind == "tdg") {
            const std::string gname = sg[0] ? (it.kind == "t" ? "tdg" : "t") : it.kind;
            out.push_back({gname, {tg[0]}});
        } else if (it.kind == "s" || it.kind == "sdg") {
            const bool is_s = (it.kind == "s") ^ (sg[0] == 1);
            out.push_back({"s", {tg[0]}});
            if (!is_s) { out.push_back({"s", {tg[0]}}); out.push_back({"s", {tg[0]}}); }
        } else if (it.kind == "z") {
            out.push_back({"s", {tg[0]}});
            out.push_back({"s", {tg[0]}});
        } else if (it.kind == "cz") {
            // CZ((-1)^s0 Z0, (-1)^s1 Z1) = Z0^{s1} Z1^{s0} CZ(0, 1)
            if (sg[1]) { out.push_back({"s", {tg[0]}}); out.push_back({"s", {tg[0]}}); }
            if (sg[0]) { out.push_back({"s", {tg[1]}}); out.push_back({"s", {tg[1]}}); }
            out.push_back({"h", {tg[1]}});
            out.push_back({"cx", {tg[0], tg[1]}});
            out.push_back({"h", {tg[1]}});
        } else if (it.kind == "cs" || it.kind == "csdg") {
            Z8Poly zp(2);
            zp.add_cs_parities(1ULL, sg[0], 2ULL, sg[1], it.kind == "cs" ? 2 : 6);
            emit_z8_native(out, zp, tg);
        } else if (it.kind == "ccz") {
            Z8Poly zp(3);
            zp.add_ccz_parities(1ULL, sg[0], 2ULL, sg[1], 4ULL, sg[2]);
            emit_z8_native(out, zp, tg);
        }
        emit_inv_cliff_ops(out, dg.ops_fwd);
    }
    return true;
}

struct OnePassResynthOut {
    bool ok = false;
    bool changed = false;
    bool pure_cliff = false;
    int magic_in = 0;
    int magic_out = 0;
    int subspace_subs = 0;
    int rad_clusters = 0;
    int clq_clusters = 0;
    int todd_clusters = 0;
    std::vector<std::string> lines;
};

OnePassResynthOut run_one_resynth_pass(const std::vector<std::string>& lines_in,
                                       int q_count,
                                       bool allow_multi_qubit_magic,
                                       bool enable_todd) {
    OnePassResynthOut out;
    ParsedCirc pc = parse_canonical_lines(lines_in, q_count);
    if (!pc.ok || pc.q_count > 128) return out;

    const int n = pc.q_count;
    CliffFrame cf(n);
    std::vector<StreamItem> stream;
    std::vector<ParsedOp> cliff_ops;
    cliff_ops.reserve(pc.ops.size());

    for (const auto& op : pc.ops) {
        if (op.gate == "h") {
            cf.h(op.q[0]); cliff_ops.push_back(op);
        } else if (op.gate == "s") {
            cf.s(op.q[0]); cliff_ops.push_back(op);
        } else if (op.gate == "cx") {
            cf.cx(op.q[0], op.q[1]); cliff_ops.push_back(op);
        } else if (op.gate == "t" || op.gate == "tdg") {
            stream.push_back({ItemType::Magic, op.gate, {cf.img_z[op.q[0]]}});
            out.magic_in += 1;
        } else if (op.gate == "cs" || op.gate == "csdg") {
            stream.push_back({ItemType::Magic, op.gate, {cf.img_z[op.q[0]], cf.img_z[op.q[1]]}});
            out.magic_in += 2;
        } else if (op.gate == "ccz") {
            stream.push_back({ItemType::Magic, op.gate,
                              {cf.img_z[op.q[0]], cf.img_z[op.q[1]], cf.img_z[op.q[2]]}});
            out.magic_in += 3;
        } else if (sw(op.gate, "rz(")) {
            stream.push_back({ItemType::Rot, op.gate, {cf.img_z[op.q[0]]}});
        } else {
            return out;
        }
    }

    // 4.1: Generalized S_init-subspace pre-closure
    const SubspaceStats st1 = run_subspace_preclosure(n, stream);
    out.subspace_subs = st1.subspace_subs;
    const bool sub_changed = (st1.subspace_subs > 0 || st1.dropped_trivial > 0 || st1.merged_pairs > 0);

    // Partition into maximal pairwise-commuting clusters (rotations stay singleton clusters).
    std::vector<std::vector<StreamItem>> clusters;
    for (auto& it : stream) {
        if (it.type == ItemType::Rot) {
            clusters.push_back({std::move(it)});
            continue;
        }
        if (clusters.empty() || clusters.back()[0].type == ItemType::Rot) {
            clusters.push_back({std::move(it)});
            continue;
        }
        bool comm = true;
        for (const auto& prev : clusters.back()) {
            if (!axes_commute(it.axes, prev.axes)) { comm = false; break; }
        }
        if (comm) {
            clusters.back().push_back(std::move(it));
        } else {
            clusters.push_back({std::move(it)});
        }
    }

    std::vector<ParsedOp> emitted_ops;
    emitted_ops.reserve(pc.ops.size() + 64);
    bool any_cluster_improved = false;
    int total_magic_out = 0;
    int total_rot_out = 0;

    for (const auto& cl : clusters) {
        if (cl[0].type == ItemType::Rot) {
            ++total_rot_out;
            if (!emit_raw_cluster_items(n, cl, emitted_ops)) return {};
            continue;
        }

        // Compute raw cluster magic cost (and raw T count for T-only circuits).
        int cl_raw_magic = 0;
        for (const auto& it : cl) {
            if (it.type == ItemType::Magic) {
                cl_raw_magic += (it.kind == "ccz" ? 3 : (it.kind == "cs" || it.kind == "csdg") ? 2 : 1);
            }
        }

        // Extract independent commuting Pauli basis (rank <= 63).
        std::vector<HPauli> all_p;
        for (const auto& it : cl) {
            for (const auto& ax : it.axes) all_p.push_back(ax);
        }
        PauliBasis pb;
        if (!pb.build(n, all_p)) {
            // Rank > 63: fall back to raw cluster emission cleanly!
            total_magic_out += cl_raw_magic;
            if (!emit_raw_cluster_items(n, cl, emitted_ops)) return {};
            continue;
        }
        const int d = static_cast<int>(pb.basis.size());
        if (d == 0) continue;

        DiagResult dg = diagonalize_commuting_paulis(n, pb.basis);
        if (!dg.ok) {
            total_magic_out += cl_raw_magic;
            if (!emit_raw_cluster_items(n, cl, emitted_ops)) return {};
            continue;
        }

        // Accumulate exact Z_8 phase polynomial over basis variables 0..d-1.
        Z8Poly poly(d);
        bool dec_ok = true;
        for (const auto& it : cl) {
            std::vector<std::pair<uint64_t, int>> dec;
            dec.reserve(it.axes.size());
            for (const auto& p : it.axes) {
                uint64_t bm = 0; uint8_t s_ex = 0;
                if (!pb.decode(p, bm, s_ex)) { dec_ok = false; break; }
                int dsg = 0;
                for (int i = 0; i < d; ++i) if ((bm >> i) & 1ULL) dsg ^= dg.signs[i];
                dec.push_back({bm, static_cast<int>(s_ex) ^ (dsg & 1)});
            }
            if (!dec_ok) break;
            if (it.kind == "t")         poly.add_t_parity(dec[0].first, 1, dec[0].second);
            else if (it.kind == "tdg")  poly.add_t_parity(dec[0].first, 7, dec[0].second);
            else if (it.kind == "s")    poly.add_t_parity(dec[0].first, 2, dec[0].second);
            else if (it.kind == "sdg")  poly.add_t_parity(dec[0].first, 6, dec[0].second);
            else if (it.kind == "z")    poly.add_t_parity(dec[0].first, 4, dec[0].second);
            else if (it.kind == "cs")   poly.add_cs_parities(dec[0].first, dec[0].second, dec[1].first, dec[1].second, 2);
            else if (it.kind == "csdg") poly.add_cs_parities(dec[0].first, dec[0].second, dec[1].first, dec[1].second, 6);
            else if (it.kind == "cz")   poly.add_cs_parities(dec[0].first, dec[0].second, dec[1].first, dec[1].second, 4);
            else if (it.kind == "ccz")  poly.add_ccz_parities(dec[0].first, dec[0].second,
                                                              dec[1].first, dec[1].second,
                                                              dec[2].first, dec[2].second);
        }
        if (!dec_ok) {
            total_magic_out += cl_raw_magic;
            if (!emit_raw_cluster_items(n, cl, emitted_ops)) return {};
            continue;
        }

        const int poly_cost = poly.magic_cost();

        // Case 0: Summed Z_8 polynomial cancelled completely to pure Clifford!
        if (poly_cost == 0) {
            if (cl_raw_magic > 0) any_cluster_improved = true;
            emitted_ops.insert(emitted_ops.end(), dg.ops_fwd.begin(), dg.ops_fwd.end());
            emit_z8_native(emitted_ops, poly, dg.targets);
            emit_inv_cliff_ops(emitted_ops, dg.ops_fwd);
            continue;
        }

        // Case 1 (T-only circuits): NEVER introduce CS/CCZ; only apply Z_8 cancel, 4.2B (T-only), or 4.2C TODD!
        if (!allow_multi_qubit_magic) {
            std::vector<ParityGate> best_pg;
            int best_t = cl_raw_magic;
            int chosen = 0;  // 0 = raw, 1 = clique, 2 = todd

            if (poly.c.empty()) {
                std::vector<ParityGate> clq;
                if (try_collective_parity_quadratic(poly, /*allow_multi=*/false, clq)) {
                    int tc = 0;
                    for (const auto& g : clq) if (g.kind == "t" || g.kind == "tdg") ++tc;
                    if (tc < best_t) { best_t = tc; best_pg = std::move(clq); chosen = 1; }
                }
            }
            if (enable_todd) {
                std::vector<ParityGate> td;
                if (resynthesize_poly_todd(poly, best_t, td)) {
                    int tc = 0;
                    for (const auto& g : td) if (g.kind == "t" || g.kind == "tdg") ++tc;
                    if (tc < best_t) { best_t = tc; best_pg = std::move(td); chosen = 2; }
                }
            }
            if (chosen != 0) {
                any_cluster_improved = true;
                if (chosen == 1) ++out.clq_clusters;
                else ++out.todd_clusters;
                total_magic_out += best_t;
                emitted_ops.insert(emitted_ops.end(), dg.ops_fwd.begin(), dg.ops_fwd.end());
                emit_parity_gates_ops(emitted_ops, best_pg, dg.targets);
                emit_inv_cliff_ops(emitted_ops, dg.ops_fwd);
            } else {
                total_magic_out += cl_raw_magic;
                if (!emit_raw_cluster_items(n, cl, emitted_ops)) return {};
            }
            continue;
        }

        // Case 2 (Circuits with native CS/CCZ): compare raw vs native-Z8 vs 4.2A Radical vs 4.2B Clique vs 4.2C TODD!
        RadicalResult rad = apply_cubic_radical_compression(poly);
        const Z8Poly& work = rad.applied ? rad.Q : poly;
        const int work_cost = work.magic_cost();

        std::vector<ParityGate> clq_gates;
        bool use_clq = false;
        int clq_cost = work_cost;
        if (work.c.empty() && try_collective_parity_quadratic(work, true, clq_gates)) {
            int cc = 0;
            for (const auto& g : clq_gates) {
                if (g.kind == "t" || g.kind == "tdg") cc += 1;
                else if (g.kind == "cs" || g.kind == "csdg") cc += 2;
            }
            if (cc < work_cost) { use_clq = true; clq_cost = cc; }
        }

        std::vector<ParityGate> todd_gates;
        bool use_todd = false;
        int todd_cost = use_clq ? clq_cost : work_cost;
        if (enable_todd && !use_clq && work_cost > 3) {
            if (resynthesize_poly_todd(work, work_cost, todd_gates)) {
                int tc = 0;
                for (const auto& g : todd_gates) if (g.kind == "t" || g.kind == "tdg") ++tc;
                if (tc < work_cost) { use_todd = true; todd_cost = tc; }
            }
        }

        const int best_work_cost = use_todd ? todd_cost : (use_clq ? clq_cost : work_cost);
        // Accept re-synthesis if it strictly beats raw cluster cost, OR if 4.2A compressed the
        // cubic radical without increasing total magic cost (needed for EA-scrambled MM# HSC where
        // 4.2A shrinks X-support so the next 4.1 pass cracks it!).
        const bool accept_resynth = (best_work_cost < cl_raw_magic) ||
                                    (rad.applied && best_work_cost <= cl_raw_magic);

        if (!accept_resynth) {
            total_magic_out += cl_raw_magic;
            if (!emit_raw_cluster_items(n, cl, emitted_ops)) return {};
            continue;
        }

        any_cluster_improved = true;
        if (rad.applied) ++out.rad_clusters;
        if (use_clq)     ++out.clq_clusters;
        if (use_todd)    ++out.todd_clusters;
        total_magic_out += best_work_cost;

        emitted_ops.insert(emitted_ops.end(), dg.ops_fwd.begin(), dg.ops_fwd.end());
        if (rad.applied) {
            for (const auto& [a, b] : rad.cnot_ops) {
                emitted_ops.push_back({"cx", {dg.targets[a], dg.targets[b]}});
            }
        }
        if (use_clq) {
            emit_parity_gates_ops(emitted_ops, clq_gates, dg.targets);
        } else if (use_todd) {
            emit_parity_gates_ops(emitted_ops, todd_gates, dg.targets);
        } else {
            emit_z8_native(emitted_ops, work, dg.targets);
        }
        if (rad.applied) {
            for (auto it = rad.cnot_ops.rbegin(); it != rad.cnot_ops.rend(); ++it) {
                emitted_ops.push_back({"cx", {dg.targets[it->first], dg.targets[it->second]}});
            }
        }
        emit_inv_cliff_ops(emitted_ops, dg.ops_fwd);
    }

    // Append original Clifford gates at the end (exact rotation-frame reconstruction!).
    emitted_ops.insert(emitted_ops.end(), cliff_ops.begin(), cliff_ops.end());

    out.ok = true;
    out.changed = sub_changed || any_cluster_improved;
    out.magic_out = total_magic_out;
    out.pure_cliff = (total_magic_out == 0 && total_rot_out == 0);
    if (out.changed) {
        out.lines = emit_canonical_lines(pc, n, emitted_ops, pc.meas);
    }
    return out;
}

// ============================================================================
// Cost-Guard Comparator for Portfolio Candidate Selection
// ============================================================================

bool candidate_beats_best(const GroupPassStats& cand,
                          const GroupPassStats& best,
                          int group_mode) {
    if (!cand.ran) return false;
    if (!best.ran) return true;

    // In modes >= 3, never accept a candidate whose predicted cut_after increases.
    if (group_mode >= 3 && cand.cut_after > best.cut_after) return false;

    // 1. Rotations always come first (RUS ladders are expensive).
    if (cand.rot_out != best.rot_out) return cand.rot_out < best.rot_out;

    // 2. Never accept more magic qubits than baseline.
    if (cand.magic_out > best.magic_out) return false;

    // 3. Strictly fewer magic qubits (with cut_after <= best.cut_after already guaranteed above).
    if (cand.magic_out < best.magic_out) return true;

    // 4. Equal magic_out and rot_out: prefer strictly smaller cut_after, then smaller area_after.
    if (group_mode >= 3) {
        if (cand.cut_after != best.cut_after) return cand.cut_after < best.cut_after;
        if (cand.area_after != best.area_after) return cand.area_after < best.area_after;
    }
    return false;
}

}  // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

SsaResult apply_clean_ancilla_ssa(std::vector<std::string>& lines,
                                  int& q_count,
                                  bool coarse,
                                  int max_new_wires) {
    SsaResult res;
    res.orig_wires = q_count;
    res.new_wires = q_count;

    ParsedCirc pc = parse_canonical_lines(lines, q_count);
    if (!pc.ok) return res;
    const int n = pc.q_count;
    res.orig_wires = n;
    res.new_wires = n;

    std::vector<char> is_meas(n, 0);
    for (const auto& [qi, ci] : pc.meas) {
        if (qi >= 0 && qi < n) is_meas[qi] = 1;
    }

    auto events = collapse_virtual_events(pc.ops);

    // Candidate clean ancillas: unread wires that NEVER receive a standalone H (preserves catalytic |psi_p>!).
    std::vector<char> cand_anc(n, 0);
    for (int q = 0; q < n; ++q) {
        if (!is_meas[q]) cand_anc[q] = 1;
    }
    for (const auto& ev : events) {
        if (ev.kind == VKind::H && !ev.q.empty()) {
            cand_anc[ev.q[0]] = 0;
        }
    }
    int n_cand = 0;
    for (int q = 0; q < n; ++q) if (cand_anc[q]) ++n_cand;
    res.cand_anc = n_cand;
    if (n_cand == 0) return res;

    // Symbolic ANF wire-value tracking + opaque product cache.
    int next_sym = n + 10;
    std::vector<Poly> val(n);
    for (int q = 0; q < n; ++q) {
        val[q] = cand_anc[q] ? poly_zero() : poly_sym(q);
    }
    std::map<std::pair<Poly, Poly>, Poly> prod_cache;
    auto mul_with_cache = [&](const Poly& pa, const Poly& pb) -> Poly {
        Poly pr;
        if (poly_mul_exact(pa, pb, pr, 64)) return pr;
        auto key = (pa <= pb) ? std::make_pair(pa, pb) : std::make_pair(pb, pa);
        auto it = prod_cache.find(key);
        if (it == prod_cache.end()) {
            Poly sym = poly_sym(next_sym++);
            prod_cache.emplace(std::move(key), sym);
            return sym;
        }
        return it->second;
    };

    std::vector<int> wire_map(n);
    for (int q = 0; q < n; ++q) wire_map[q] = q;
    int next_wire = n;
    std::vector<char> used_since_zero(n, 0);
    std::vector<char> needs_split(n, 0);
    std::vector<int> zero_h_epoch(n, -1);
    int h_epoch = 0;
    int splits_done = 0;

    std::vector<ParsedOp> new_ops;
    new_ops.reserve(pc.ops.size());

    for (const auto& ev : events) {
        // Check if any touched candidate ancilla needs a split before this event!
        for (int q : ev.q) {
            if (q >= 0 && q < n && cand_anc[q] && needs_split[q] && (next_wire - n) < max_new_wires) {
                if (!coarse || zero_h_epoch[q] != h_epoch) {
                    wire_map[q] = next_wire++;
                    ++splits_done;
                }
                needs_split[q] = 0;
                used_since_zero[q] = 0;
            }
        }

        // Re-emit original ops in [s_idx, e_idx) through wire_map
        for (size_t k = ev.s_idx; k < ev.e_idx; ++k) {
            ParsedOp mapped = pc.ops[k];
            for (int& q : mapped.q) q = wire_map[q];
            new_ops.push_back(std::move(mapped));
        }

        // Update symbolic state
        if (ev.kind == VKind::X) {
            int q = ev.q[0];
            val[q] = poly_xor(val[q], poly_one());
            if (cand_anc[q]) used_since_zero[q] = 1;
        } else if (ev.kind == VKind::CX) {
            int a = ev.q[0], b = ev.q[1];
            val[b] = poly_xor(val[b], val[a]);
            if (cand_anc[b]) used_since_zero[b] = 1;
        } else if (ev.kind == VKind::CCX) {
            int a = ev.q[0], b = ev.q[1], c = ev.q[2];
            Poly prod = mul_with_cache(val[a], val[b]);
            val[c] = poly_xor(val[c], prod);
            if (cand_anc[c]) used_since_zero[c] = 1;
        } else if (ev.kind == VKind::CZ || ev.kind == VKind::Diag) {
            // strictly diagonal -> computational basis unchanged
        } else if (ev.kind == VKind::H) {
            int q = ev.q[0];
            val[q] = poly_sym(next_sym++);
            ++h_epoch;
        } else {
            for (int q : ev.q) val[q] = poly_sym(next_sym++);
            ++h_epoch;
        }

        // Check clean return to |0>
        for (int q : ev.q) {
            if (q >= 0 && q < n && cand_anc[q] && used_since_zero[q] && val[q].empty()) {
                needs_split[q] = 1;
                used_since_zero[q] = 0;
                zero_h_epoch[q] = h_epoch;
            }
        }
    }

    if (splits_done == 0) return res;

    std::vector<std::pair<int, int>> new_meas;
    new_meas.reserve(pc.meas.size());
    for (const auto& [qi, ci] : pc.meas) new_meas.push_back({wire_map[qi], ci});

    lines = emit_canonical_lines(pc, next_wire, new_ops, new_meas);
    q_count = next_wire;
    res.modified = true;
    res.new_wires = next_wire;
    res.splits = splits_done;
    return res;
}

ResynthResult apply_pauli_frame_resynth(std::vector<std::string>& lines,
                                        int q_count,
                                        bool allow_multi_qubit_magic,
                                        bool enable_todd,
                                        int max_iters) {
    ResynthResult res;
    std::vector<std::string> cur = lines;
    std::vector<std::string> best_lines;
    ResynthResult best_res;
    bool have_best = false;

    for (int it = 0; it < max_iters; ++it) {
        OnePassResynthOut step = run_one_resynth_pass(cur, q_count, allow_multi_qubit_magic, enable_todd);
        if (!step.ok) break;
        if (it == 0) res.magic_in = step.magic_in;
        res.magic_out = step.magic_out;
        if (!step.changed) break;

        ++res.iters;
        res.subspace_subs += step.subspace_subs;
        res.radical_clusters += step.rad_clusters;
        res.clique_clusters += step.clq_clusters;
        res.todd_clusters += step.todd_clusters;
        cur = std::move(step.lines);
        if (step.pure_cliff) {
            res.pure_clifford = true;
            res.magic_out = 0;
            best_lines = std::move(cur);
            best_res = res;
            have_best = true;
            break;
        }
        // Snapshot the best circuit seen so far across iterations (strictly non-increasing magic).
        if (!have_best || res.magic_out < best_res.magic_out ||
            (res.magic_out == best_res.magic_out && step.subspace_subs > 0)) {
            best_lines = cur;
            best_res = res;
            have_best = true;
        }
        // Stop iterating if this step neither improved magic nor unlocked new subspace/radical structure.
        if (step.subspace_subs == 0 && step.rad_clusters == 0 && step.magic_out >= step.magic_in) {
            break;
        }
    }

    if (have_best && (best_res.pure_clifford || best_res.magic_out < best_res.magic_in || best_res.subspace_subs > 0)) {
        lines = std::move(best_lines);
        best_res.modified = true;
        return best_res;
    }
    return res;
}

GroupPassStats run_prepass_and_free_group_pass(std::vector<std::string>& lines,
                                               int& q_count,
                                               int group_mode,
                                               const RotReduceConfig& rcfg,
                                               PrepassMode prepass_mode,
                                               PrepassStats* pstats,
                                               CompiledSchedule* schedule_out) {
    PrepassStats ps;
    ps.mode = prepass_mode_name(prepass_mode);
    ps.q_in = q_count;
    ps.q_out = q_count;

    auto set_sched_winner = [&](const std::string& w) {
        if (schedule_out) schedule_out->prepass_winner = w;
    };

    // Bypass prepass when disabled, when group_mode < 2 in Auto mode, or when fault-injection test hooks are active.
    const bool test_hook_active = (identity_event_test_keep() || rot_test_mutation() || two_sided_test_shift());
    if (prepass_mode == PrepassMode::Off || test_hook_active ||
        (prepass_mode == PrepassMode::Auto && group_mode < 2)) {
        if (pstats) *pstats = ps;
        auto st = free_group_pass(lines, q_count, group_mode, rcfg, schedule_out);
        set_sched_winner(ps.winner);
        return st;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ps.ran = 1;

    // Quick O(L) structural probe of the canonical input circuit.
    const ParsedCirc probe = parse_canonical_lines(lines, q_count);
    if (!probe.ok) {
        if (pstats) *pstats = ps;
        auto st = free_group_pass(lines, q_count, group_mode, rcfg, schedule_out);
        set_sched_winner(ps.winner);
        return st;
    }

    const bool has_multi_magic = (probe.n_cs + probe.n_ccz > 0);
    const bool has_unread = (static_cast<int>(probe.meas.size()) < probe.q_count);
    const bool want_ssa = (prepass_mode == PrepassMode::Auto ||
                           prepass_mode == PrepassMode::Ssa ||
                           prepass_mode == PrepassMode::Full);
    const bool want_resynth = (prepass_mode == PrepassMode::Auto ||
                               prepass_mode == PrepassMode::Resynth ||
                               prepass_mode == PrepassMode::Full);

    // Heuristic eligibility for resynth in Auto mode (always tried in Resynth/Full):
    //   - Any circuit with native CS/CCZ (n <= 128), OR
    //   - T-only circuits with n_t >= 4 and n <= 48 (stays strictly Clifford+T).
    const bool resynth_eligible =
        (probe.q_count <= 128) &&
        (prepass_mode == PrepassMode::Resynth || prepass_mode == PrepassMode::Full ||
         has_multi_magic || (probe.n_t >= 4 && probe.q_count <= 48));

    // Fast two-stage screening: screen candidates at mode = min(group_mode, 2) so we do NOT
    // run expensive beam-search --reorder on rejected candidates, then run full group_mode
    // only on the winning candidate(s) with a final no-regression guard!
    const int screen_mode = std::min(group_mode, 2);

    // Keep an untouched copy of original lines for sequential candidate evaluation.
    const std::vector<std::string> orig_lines = lines;
    const int orig_q = q_count;

    // Step 0: Screen baseline at screen_mode first.
    std::vector<std::string> base_screen_lines = orig_lines;
    CompiledSchedule base_screen_sched;
    const GroupPassStats base_screen_st = free_group_pass(
        base_screen_lines, orig_q, screen_mode, rcfg,
        (schedule_out && group_mode == screen_mode) ? &base_screen_sched : nullptr);
    const int orig_magic_in = base_screen_st.ran ? base_screen_st.magic_in
                                                 : (probe.n_t + 2 * probe.n_cs + 3 * probe.n_ccz);
    const int orig_rot_in = base_screen_st.ran ? base_screen_st.rot_in : probe.n_rot;

    // Early exit: if baseline ALREADY collapsed everything to 0 magic + 0 rotations, we're optimal!
    if (base_screen_st.ran && base_screen_st.magic_out == 0 && base_screen_st.rot_out == 0) {
        if (group_mode == screen_mode) {
            lines = std::move(base_screen_lines);
            ps.prepass_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (pstats) *pstats = ps;
            if (schedule_out) { *schedule_out = std::move(base_screen_sched); set_sched_winner(ps.winner); }
            return base_screen_st;
        }
        GroupPassStats full_st = free_group_pass(lines, q_count, group_mode, rcfg, schedule_out);
        ps.prepass_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (pstats) *pstats = ps;
        set_sched_winner(ps.winner);
        return full_st;
    }

    auto make_pure_cliff_stats = [&](int cut_before, long area_before) {
        GroupPassStats s;
        s.ran = 1;
        s.mode = group_mode;
        s.magic_in = orig_magic_in;
        s.magic_out = 0;
        s.rot_in = orig_rot_in;
        s.rot_out = 0;
        s.cut_before = cut_before;
        s.cut_after = 0;
        s.area_before = area_before;
        s.area_after = 0;
        return s;
    };

    struct ScreenedCand {
        std::string tag;
        std::vector<std::string> raw_lines;    // pre-free_group_pass lines
        std::vector<std::string> screen_lines; // post-screen_mode lines
        int q = 0;
        bool pure_cliff = false;
        int splits = 0;
        ResynthResult rr{};
        GroupPassStats screen_st{};
        CompiledSchedule screen_sched{};
    };

    ScreenedCand best_scr;
    best_scr.tag = "baseline";
    best_scr.raw_lines = orig_lines;
    best_scr.screen_lines = std::move(base_screen_lines);
    best_scr.q = orig_q;
    best_scr.screen_st = base_screen_st;
    best_scr.screen_sched = std::move(base_screen_sched);

    std::vector<ScreenedCand> passing_screen;

    auto screen_beats = [](const GroupPassStats& a, int qa, const GroupPassStats& b, int qb) {
        if (!a.ran) return false;
        if (!b.ran) return true;
        if (a.rot_out != b.rot_out) return a.rot_out < b.rot_out;
        if (a.magic_out != b.magic_out) return a.magic_out < b.magic_out;
        return qa < qb;
    };

    auto screen_strictly_better_than_base = [&](const GroupPassStats& a) {
        if (!a.ran) return false;
        if (!base_screen_st.ran) return true;
        if (a.rot_out != base_screen_st.rot_out) return a.rot_out < base_screen_st.rot_out;
        return a.magic_out < base_screen_st.magic_out;
    };

    auto screen_candidate = [&](const std::string& tag,
                                const std::vector<std::string>& cand_raw,
                                int cand_q,
                                bool pure_cliff,
                                int splits,
                                const ResynthResult& rr) -> bool {
        ++ps.candidates_tried;
        std::vector<std::string> sl = cand_raw;
        CompiledSchedule csched;
        GroupPassStats cst = pure_cliff
            ? make_pure_cliff_stats(0, 0)
            : free_group_pass(sl, cand_q, screen_mode, rcfg,
                              (schedule_out && group_mode == screen_mode) ? &csched : nullptr);
        if (cst.ran) {
            cst.magic_in = orig_magic_in;
            cst.rot_in = orig_rot_in;
            if (schedule_out && group_mode == screen_mode) {
                csched.magic_in = orig_magic_in;
                csched.rot_in = orig_rot_in;
            }
        }
        if (screen_strictly_better_than_base(cst)) {
            ScreenedCand sc;
            sc.tag = tag;
            sc.raw_lines = cand_raw;
            sc.screen_lines = sl;
            sc.q = cand_q;
            sc.pure_cliff = pure_cliff;
            sc.splits = splits;
            sc.rr = rr;
            sc.screen_st = cst;
            sc.screen_sched = csched;
            passing_screen.push_back(std::move(sc));
        }
        if (screen_beats(cst, cand_q, best_scr.screen_st, best_scr.q)) {
            best_scr.tag = tag;
            best_scr.raw_lines = cand_raw;
            best_scr.screen_lines = std::move(sl);
            best_scr.q = cand_q;
            best_scr.pure_cliff = pure_cliff;
            best_scr.splits = splits;
            best_scr.rr = rr;
            best_scr.screen_st = cst;
            best_scr.screen_sched = std::move(csched);
            return true;
        }
        return false;
    };

    // Candidate 1: Clean-Ancilla SSA (fine, and coarse fallback if fine didn't beat baseline!)
    bool ssa_won = false;
    std::vector<std::string> ssa_raw_lines;
    int ssa_raw_q = orig_q;
    int ssa_raw_splits = 0;
    if (want_ssa && has_unread) {
        std::vector<std::string> cand = orig_lines;
        int cq = orig_q;
        const int max_new = std::max(1024, 3 * orig_q);
        const SsaResult sr = apply_clean_ancilla_ssa(cand, cq, /*coarse=*/false, max_new);
        if (sr.modified && sr.splits > 0) {
            ssa_raw_lines = cand;
            ssa_raw_q = cq;
            ssa_raw_splits = sr.splits;
            ResynthResult empty_rr;
            ssa_won = screen_candidate("ssa", cand, cq, false, sr.splits, empty_rr);
            if (!ssa_won) {
                std::vector<std::string> cand_c = orig_lines;
                int cqc = orig_q;
                const SsaResult src = apply_clean_ancilla_ssa(cand_c, cqc, /*coarse=*/true, max_new);
                if (src.modified && src.splits > 0 && src.splits != sr.splits) {
                    if (screen_candidate("ssa_coarse", cand_c, cqc, false, src.splits, empty_rr)) {
                        ssa_won = true;
                        ssa_raw_lines = std::move(cand_c);
                        ssa_raw_q = cqc;
                        ssa_raw_splits = src.splits;
                    }
                }
            }
        }
    }

    // Candidate 2: Iterated Pauli-Frame Subspace Pre-Closure (4.1) + Z_8 Phase-Poly Re-Synthesis (4.2)
    if (!(best_scr.screen_st.ran && best_scr.screen_st.magic_out == 0 && best_scr.screen_st.rot_out == 0) &&
        want_resynth && resynth_eligible) {
        std::vector<std::string> cand_r = orig_lines;
        const bool enable_todd = (probe.q_count <= 32);
        const ResynthResult rr = apply_pauli_frame_resynth(
            cand_r, orig_q, /*allow_multi=*/has_multi_magic, enable_todd, /*max_iters=*/8);
        if (rr.modified) {
            const bool res_won = screen_candidate("resynth", cand_r, orig_q, rr.pure_clifford, 0, rr);
            // Candidate 3: Sequential composition Resynth -> SSA
            if (!rr.pure_clifford && want_ssa && has_unread &&
                !(best_scr.screen_st.ran && best_scr.screen_st.magic_out == 0 && best_scr.screen_st.rot_out == 0) &&
                (res_won || prepass_mode == PrepassMode::Full)) {
                std::vector<std::string> cand_rs = cand_r;
                int cqs = orig_q;
                const SsaResult sr2 = apply_clean_ancilla_ssa(cand_rs, cqs, false, std::max(1024, 3 * orig_q));
                if (sr2.modified && sr2.splits > 0) {
                    screen_candidate("resynth+ssa", cand_rs, cqs, false, sr2.splits, rr);
                }
            }
        }

        // Candidate 4: Sequential composition SSA -> Resynth (when SSA won and wire count <= 128)
        if (ssa_won && ssa_raw_q <= 128 && !ssa_raw_lines.empty() &&
            !(best_scr.screen_st.ran && best_scr.screen_st.magic_out == 0 && best_scr.screen_st.rot_out == 0)) {
            std::vector<std::string> cand_sr = ssa_raw_lines;
            const ResynthResult rr2 = apply_pauli_frame_resynth(
                cand_sr, ssa_raw_q, /*allow_multi=*/has_multi_magic, /*enable_todd=*/(ssa_raw_q <= 32), 4);
            if (rr2.modified) {
                screen_candidate("ssa+resynth", cand_sr, ssa_raw_q, rr2.pure_clifford, ssa_raw_splits, rr2);
            }
        }
    }

    auto make_pure_cliff_sched = [&](int q_val, const std::string& winner_tag) {
        CompiledSchedule sc;
        sc.schema = 1;
        sc.q_in = orig_q;
        sc.q_out = q_val;
        sc.mode = group_mode;
        sc.k_events = 0;
        sc.magic_in = orig_magic_in;
        sc.magic_out = 0;
        sc.rot_in = orig_rot_in;
        sc.rot_out = 0;
        sc.prepass_winner = winner_tag;
        return sc;
    };

    // Stage 2: Final emission at requested `group_mode` + final cut-safety guard vs baseline!
    if (passing_screen.empty()) {
        GroupPassStats full_st = (group_mode == screen_mode)
            ? best_scr.screen_st
            : free_group_pass(lines, q_count, group_mode, rcfg, schedule_out);
        if (group_mode == screen_mode) {
            lines = std::move(best_scr.screen_lines);
            if (schedule_out) *schedule_out = std::move(best_scr.screen_sched);
        }
        ps.prepass_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (pstats) *pstats = ps;
        set_sched_winner(ps.winner);
        return full_st;
    }

    // Sort all screened candidates by (rot_out, magic_out, wire_count) ascending.
    std::stable_sort(passing_screen.begin(), passing_screen.end(),
                     [&](const ScreenedCand& a, const ScreenedCand& b) {
                         return screen_beats(a.screen_st, a.q, b.screen_st, b.q);
                     });

    // If the top candidate hits 0 magic + 0 rot, accept immediately without compiling baseline.
    const ScreenedCand& top0 = passing_screen[0];
    if (top0.pure_cliff || (top0.screen_st.ran && top0.screen_st.magic_out == 0 && top0.screen_st.rot_out == 0)) {
        std::vector<std::string> win_lines = top0.raw_lines;
        int win_q = top0.q;
        GroupPassStats win_st;
        CompiledSchedule win_sched;
        if (top0.pure_cliff) {
            win_st = make_pure_cliff_stats(0, 0);
            if (schedule_out) win_sched = make_pure_cliff_sched(win_q, top0.tag);
        } else if (group_mode == screen_mode) {
            win_lines = top0.screen_lines;
            win_st = top0.screen_st;
            if (schedule_out) win_sched = top0.screen_sched;
        } else {
            win_st = free_group_pass(win_lines, win_q, group_mode, rcfg,
                                     schedule_out ? &win_sched : nullptr);
            if (win_st.ran) {
                win_st.magic_in = orig_magic_in;
                win_st.rot_in = orig_rot_in;
                if (schedule_out) {
                    win_sched.magic_in = orig_magic_in;
                    win_sched.rot_in = orig_rot_in;
                }
            }
        }
        if (win_st.ran && win_st.magic_out == 0 && win_st.rot_out == 0) {
            win_st.cut_after = 0;
        }
        lines = std::move(win_lines);
        q_count = win_q;
        ps.winner = top0.tag;
        ps.q_out = win_q;
        ps.ssa_splits = top0.splits;
        ps.resynth_iters = top0.rr.iters;
        ps.resynth_subspace_subs = top0.rr.subspace_subs;
        ps.resynth_radical_clusters = top0.rr.radical_clusters;
        ps.resynth_clique_clusters = top0.rr.clique_clusters;
        ps.resynth_todd_clusters = top0.rr.todd_clusters;
        ps.prepass_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (pstats) *pstats = ps;
        if (schedule_out) {
            win_sched.prepass_winner = ps.winner;
            *schedule_out = std::move(win_sched);
        }
        return win_st;
    }

    // For mode >= 3, compute baseline at full group_mode once and test up to the
    // top 3 screened candidates in order so a rejected top candidate falls through
    // to runner-ups (e.g. resynth when SSA failed the cut guard).
    std::vector<std::string> base_full_lines;
    GroupPassStats base_full_st;
    CompiledSchedule base_full_sched;
    bool have_base_full = false;
    if (group_mode >= 3) {
        base_full_lines = orig_lines;
        base_full_st = free_group_pass(base_full_lines, orig_q, group_mode, rcfg,
                                       schedule_out ? &base_full_sched : nullptr);
        have_base_full = true;
    }

    const size_t max_try = std::min<size_t>(passing_screen.size(), 3);
    for (size_t idx = 0; idx < max_try; ++idx) {
        const ScreenedCand& sc = passing_screen[idx];
        std::vector<std::string> win_lines = sc.raw_lines;
        int win_q = sc.q;
        GroupPassStats win_st;
        CompiledSchedule win_sched;
        if (sc.pure_cliff) {
            win_st = make_pure_cliff_stats(0, 0);
            if (schedule_out) win_sched = make_pure_cliff_sched(win_q, sc.tag);
        } else if (group_mode == screen_mode) {
            win_lines = sc.screen_lines;
            win_st = sc.screen_st;
            if (schedule_out) win_sched = sc.screen_sched;
        } else {
            win_st = free_group_pass(win_lines, win_q, group_mode, rcfg,
                                     schedule_out ? &win_sched : nullptr);
            if (win_st.ran) {
                win_st.magic_in = orig_magic_in;
                win_st.rot_in = orig_rot_in;
                if (schedule_out) {
                    win_sched.magic_in = orig_magic_in;
                    win_sched.rot_in = orig_rot_in;
                }
            }
        }
        if (win_st.ran && win_st.magic_out == 0 && win_st.rot_out == 0) {
            win_st.cut_after = 0;
        }
        if (!have_base_full || candidate_beats_best(win_st, base_full_st, group_mode)) {
            lines = std::move(win_lines);
            q_count = win_q;
            ps.winner = sc.tag;
            ps.q_out = win_q;
            ps.ssa_splits = sc.splits;
            ps.resynth_iters = sc.rr.iters;
            ps.resynth_subspace_subs = sc.rr.subspace_subs;
            ps.resynth_radical_clusters = sc.rr.radical_clusters;
            ps.resynth_clique_clusters = sc.rr.clique_clusters;
            ps.resynth_todd_clusters = sc.rr.todd_clusters;
            ps.prepass_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (pstats) *pstats = ps;
            if (schedule_out) {
                win_sched.prepass_winner = ps.winner;
                *schedule_out = std::move(win_sched);
            }
            return win_st;
        }
    }

    // All tried candidates failed the final guard: return baseline.
    lines = std::move(base_full_lines);
    q_count = orig_q;
    ps.prepass_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (pstats) *pstats = ps;
    if (schedule_out) {
        base_full_sched.prepass_winner = ps.winner;
        *schedule_out = std::move(base_full_sched);
    }
    return base_full_st;
}

GroupPassStats run_prepass_and_free_group_pass(std::vector<std::string>& lines,
                                               int& q_count,
                                               int group_mode,
                                               int complete_mode,
                                               bool no_t_merge,
                                               PrepassMode prepass_mode,
                                               PrepassStats* pstats) {
    RotReduceConfig rcfg = RotReduceConfig::from_globals();
    if (complete_mode >= 0) rcfg.complete_readouts = complete_mode;
    rcfg.no_t_merge = no_t_merge;
    return run_prepass_and_free_group_pass(lines, q_count, group_mode, rcfg, prepass_mode, pstats, nullptr);
}
