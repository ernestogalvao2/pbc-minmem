// hybrid_cap.cpp — [cap, 2026-12-04] Task 2 with the live magic register as the budget.
// See hybrid_cap.h.  The model is a port of ../peakvirt_2026-12-04/peaklib.py (+ brainstorm
// cutlib.py: frame, Gamma; reorder.py: beam), checked against it by tests/test_hybrid_cap.cpp.

#include "hybrid_cap.h"

#include "nf_tree.h"
#include "qasm_parser.h"
#include "readout_only_m1.h"
#include "t_opt.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>

namespace cap {

// ---------------------------------------------------------------- Bits
int Bits::top() const {
    for (int k = static_cast<int>(w.size()) - 1; k >= 0; --k)
        if (w[k]) return k * 64 + 63 - __builtin_clzll(w[k]);
    return -1;
}

int Bits::popcount() const {
    int c = 0;
    for (auto v : w) c += __builtin_popcountll(v);
    return c;
}

namespace {

bool sw(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

// qubit indices q_stab[i] of a line, in order
std::vector<int> qubits_of(const std::string& line) {
    std::vector<int> qs;
    size_t pos = 0;
    while ((pos = line.find("q_stab[", pos)) != std::string::npos) {
        pos += 7;
        qs.push_back(std::stoi(line.substr(pos)));
    }
    return qs;
}

struct Pauli { Bits x, z; };

int parity_and(const Bits& a, const Bits& b) {
    int p = 0;
    for (size_t k = 0; k < a.w.size(); ++k) p ^= __builtin_popcountll(a.w[k] & b.w[k]) & 1;
    return p;
}

int sp(const Pauli& a, const Pauli& b) { return parity_and(a.x, b.z) ^ parity_and(a.z, b.x); }

void xor_pauli(Pauli& a, const Pauli& b) { a.x.x(b.x); a.z.x(b.z); }

bool subset_of(const Bits& a, const Bits& b) {      // a ⊆ b
    for (size_t k = 0; k < a.w.size(); ++k)
        if (a.w[k] & ~b.w[k]) return false;
    return true;
}

constexpr double CAP_PI = 3.14159265358979323846;

double parse_rz_angle(const std::string& line) {
    const auto lp = line.find('(');
    const auto rp = line.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos || rp <= lp + 1)
        throw std::runtime_error("--cap: malformed rz angle in line: " + line);
    return std::stod(line.substr(lp + 1, rp - lp - 1));
}

double wrap_angle_diff(double a, double b) {
    double d = std::fmod(a - b, 2.0 * CAP_PI);
    if (d > CAP_PI) d -= 2.0 * CAP_PI;
    if (d < -CAP_PI) d += 2.0 * CAP_PI;
    return d;
}

}  // namespace

GateQP gate_qp_of(double theta) {
    GateQP q;
    q.theta = theta;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const double as = std::fabs(s);
    q.w[0] = 0.5 * (1.0 - as + c);   // kind 'i': I
    q.w[1] = 0.5 * (1.0 - as - c);   // kind 'z': Z = S^2
    q.w[2] = as;                     // kind 's': S (sin >= 0) or S† = S^3 (sin < 0)
    q.s_reps = (s < 0.0) ? 3 : 1;
    const double m0 = std::fabs(q.w[0]) + std::fabs(q.w[1]);
    const double m1 = std::fabs(q.w[2]);
    q.l1 = m0 + m1;                  // exact |cos theta| + |sin theta|
    q.f0 = q.l1 * m0;                // type-0 edge factor: l1 * |cos theta|
    q.f1 = q.l1 * m1;                // type-1 edge factor: l1 * |sin theta|
    return q;
}

BlockQP block_qp_of(BlockKind kind, double theta) {
    BlockQP b;
    b.kind = kind;
    if (kind == BlockKind::T || kind == BlockKind::Tdg || kind == BlockKind::Rz) {
        const double th = (kind == BlockKind::T) ? (CAP_PI / 4.0)
                        : (kind == BlockKind::Tdg) ? (-CAP_PI / 4.0) : theta;
        const GateQP g = gate_qp_of(th);
        b.k = 1;
        b.theta = th;
        b.l1 = g.l1;
        b.types = {
            {0, 0, std::fabs(g.w[0]) + std::fabs(g.w[1]), g.f0},
            {1, 0, std::fabs(g.w[2]), g.f1},
        };
        const uint8_t s_a = (g.s_reps == 3) ? 1 : 0; // S† = Z * S
        b.terms = {
            {g.w[0], 0, 0,   0, 0},
            {g.w[1], 0, 1,   0, 0},
            {g.w[2], 1, s_a, 1, 0},
        };
        return b;
    }
    if (kind == BlockKind::CS || kind == BlockKind::CSdg) {
        // Exact symmetric minimal unitary Clifford QPD (l1 = 5/2; 7 terms, 4 types):
        //   U_CS = 1/2 [U(S0 S1) + U(S0† CZ) + U(S1† CZ)] + 1/4 I - 1/4 [U(Z0) + U(Z1) + U(Z0 Z1)].
        // All negative terms are pure Paulis Z^a (type 0, mass 1.0); types 1..3 each have mass 0.5.
        // Bits: a_mask bit u = Z_u, b_mask bit u = S_u, c_mask bit 0 = CZ(0,1).
        b.k = 2;
        b.l1 = 2.5;
        b.types = {
            {0, 0, 1.0, 2.5 * 1.0},  // type 0: Paulis {I, Z0, Z1, Z0 Z1}
            {3, 0, 0.5, 2.5 * 0.5},  // type 1: S0 S1
            {1, 1, 0.5, 2.5 * 0.5},  // type 2: S0† CZ
            {2, 1, 0.5, 2.5 * 0.5},  // type 3: S1† CZ
        };
        b.terms = {
            { 0.25, 0, 0, 0, 0},  // +1/4 I
            {-0.25, 0, 1, 0, 0},  // -1/4 Z0
            {-0.25, 0, 2, 0, 0},  // -1/4 Z1
            {-0.25, 0, 3, 0, 0},  // -1/4 Z0 Z1
            { 0.50, 1, 0, 3, 0},  // +1/2 S0 S1
            { 0.50, 2, 1, 1, 1},  // +1/2 S0† CZ  (Z0 S0 CZ)
            { 0.50, 3, 2, 2, 1},  // +1/2 S1† CZ  (Z1 S1 CZ)
        };
        if (kind == BlockKind::CSdg) {
            // Complex conjugation maps S_u -> S_u† = Z_u S_u, i.e., a_mask ^= b_mask.
            for (auto& tm : b.terms) tm.a_mask ^= tm.b_mask;
        }
        return b;
    }
    // BlockKind::CCZ: exact symmetric minimal unitary Clifford QPD (l1 = 11/4; 15 terms, 8 types):
    //   U_CCZ = 1/4 sum_{s != 0} U(D_s) + 1/8 I - 1/8 sum_{a != 0} U(Z^a).
    // Type 0 holds all 8 Paulis Z^a (mass 1.0); types 1..7 each hold one D_s (mass 0.25).
    // Bits: c_mask bit 0 = CZ(0,1), bit 1 = CZ(0,2), bit 2 = CZ(1,2).
    b.k = 3;
    b.l1 = 2.75;
    b.types = {
        {0, 0, 1.00, 2.75 * 1.00},  // type 0: Paulis Z^a (a in F_2^3)
        {0, 4, 0.25, 2.75 * 0.25},  // type 1: CZ(1,2)
        {0, 2, 0.25, 2.75 * 0.25},  // type 2: CZ(0,2)
        {0, 6, 0.25, 2.75 * 0.25},  // type 3: Z2 CZ(0,2) CZ(1,2)
        {0, 1, 0.25, 2.75 * 0.25},  // type 4: CZ(0,1)
        {0, 5, 0.25, 2.75 * 0.25},  // type 5: Z1 CZ(0,1) CZ(1,2)
        {0, 3, 0.25, 2.75 * 0.25},  // type 6: Z0 CZ(0,1) CZ(0,2)
        {0, 7, 0.25, 2.75 * 0.25},  // type 7: Z0 Z1 Z2 CZ(0,1) CZ(0,2) CZ(1,2)
    };
    b.terms = {
        { 0.125, 0, 0, 0, 0},  // +1/8 I
        {-0.125, 0, 1, 0, 0},  // -1/8 Z0
        {-0.125, 0, 2, 0, 0},  // -1/8 Z1
        {-0.125, 0, 3, 0, 0},  // -1/8 Z0 Z1
        {-0.125, 0, 4, 0, 0},  // -1/8 Z2
        {-0.125, 0, 5, 0, 0},  // -1/8 Z0 Z2
        {-0.125, 0, 6, 0, 0},  // -1/8 Z1 Z2
        {-0.125, 0, 7, 0, 0},  // -1/8 Z0 Z1 Z2
        { 0.250, 1, 0, 0, 4},  // +1/4 CZ(1,2)
        { 0.250, 2, 0, 0, 2},  // +1/4 CZ(0,2)
        { 0.250, 3, 4, 0, 6},  // +1/4 Z2 CZ(0,2) CZ(1,2)
        { 0.250, 4, 0, 0, 1},  // +1/4 CZ(0,1)
        { 0.250, 5, 2, 0, 5},  // +1/4 Z1 CZ(0,1) CZ(1,2)
        { 0.250, 6, 1, 0, 3},  // +1/4 Z0 CZ(0,1) CZ(0,2)
        { 0.250, 7, 7, 0, 7},  // +1/4 Z0 Z1 Z2 CZ(0,1) CZ(0,2) CZ(1,2)
    };
    return b;
}

template <typename IsRzFn>
static int max_residual_rz_in_plan(int total_rz, bool use_adapt, const AdaptiveTree& tree,
                                   const std::vector<int>& static_V, IsRzFn&& is_rz) {
    if (total_rz <= 0) return 0;
    if (!use_adapt) {
        int virt_rz = 0;
        for (int g : static_V) if (is_rz(g)) ++virt_rz;
        return std::max(0, total_rz - virt_rz);
    }
    if (tree.nodes.empty()) return total_rz;
    int max_rem = 0;
    std::function<void(int, int)> dfs = [&](int u, int virt_rz) {
        const auto& nd = tree.nodes[static_cast<size_t>(u)];
        if (nd.gate < 0) {
            max_rem = std::max(max_rem, std::max(0, total_rz - virt_rz));
            return;
        }
        const int next_v = virt_rz + (is_rz(nd.gate) ? 1 : 0);
        if (!nd.children.empty()) {
            for (int c : nd.children) if (c >= 0) dfs(c, next_v);
        } else {
            if (nd.child0 >= 0) dfs(nd.child0, next_v);
            if (nd.child1 >= 0) dfs(nd.child1, next_v);
        }
    };
    dfs(0, 0);
    return max_rem;
}

// ---------------------------------------------------------------- CapModel
CapModel::CapModel(const std::vector<std::string>& lines, int q_count) : n_(q_count) {
    const int n = n_;
    std::vector<Pauli> IX(n), IZ(n);
    for (int q = 0; q < n; ++q) {
        IX[q] = {Bits(n), Bits(n)};
        IZ[q] = {Bits(n), Bits(n)};
        IX[q].x.set(q);
        IZ[q].z.set(q);
    }
    std::vector<Pauli> flat_axes;
    std::vector<int> blk_of_env;
    for (const auto& line : lines) {
        if (sw(line, "OPENQASM") || sw(line, "include") || sw(line, "qreg") || sw(line, "creg") ||
            sw(line, "measure") || sw(line, "barrier") || line.empty() || line == "\n")
            continue;
        const auto qs = qubits_of(line);
        if (sw(line, "h ")) {
            std::swap(IX[qs.at(0)], IZ[qs.at(0)]);
        } else if (sw(line, "s ")) {
            xor_pauli(IX[qs.at(0)], IZ[qs.at(0)]);
        } else if (sw(line, "cx ")) {
            const int a = qs.at(0), b = qs.at(1);
            xor_pauli(IX[a], IX[b]);
            xor_pauli(IZ[b], IZ[a]);
        } else if (sw(line, "t ")) {
            const int bi = static_cast<int>(bqps_.size());
            blk_env_.push_back(static_cast<int>(flat_axes.size()));
            flat_axes.push_back(IZ[qs.at(0)]);
            blk_of_env.push_back(bi);
            bqps_.push_back(block_qp_of(BlockKind::T));
            qps_.push_back(gate_qp_of(CAP_PI / 4.0));
        } else if (sw(line, "tdg ")) {
            const int bi = static_cast<int>(bqps_.size());
            blk_env_.push_back(static_cast<int>(flat_axes.size()));
            flat_axes.push_back(IZ[qs.at(0)]);
            blk_of_env.push_back(bi);
            bqps_.push_back(block_qp_of(BlockKind::Tdg));
            qps_.push_back(gate_qp_of(-CAP_PI / 4.0));
        } else if (sw(line, "rz(")) {
            const double th = parse_rz_angle(line);
            const int bi = static_cast<int>(bqps_.size());
            blk_env_.push_back(static_cast<int>(flat_axes.size()));
            flat_axes.push_back(IZ[qs.at(0)]);
            blk_of_env.push_back(bi);
            bqps_.push_back(block_qp_of(BlockKind::Rz, th));
            qps_.push_back(gate_qp_of(th));
            has_non_t_ = true;
        } else if (sw(line, "cs ") || sw(line, "csdg ")) {
            const int bi = static_cast<int>(bqps_.size());
            blk_env_.push_back(static_cast<int>(flat_axes.size()));
            flat_axes.push_back(IZ[qs.at(0)]);
            flat_axes.push_back(IZ[qs.at(1)]);
            blk_of_env.push_back(bi);
            blk_of_env.push_back(bi);
            bqps_.push_back(block_qp_of(sw(line, "cs ") ? BlockKind::CS : BlockKind::CSdg));
            qps_.push_back(GateQP{});
            has_non_t_ = true;
            has_multi_ = true;
        } else if (sw(line, "ccz ")) {
            const int bi = static_cast<int>(bqps_.size());
            blk_env_.push_back(static_cast<int>(flat_axes.size()));
            flat_axes.push_back(IZ[qs.at(0)]);
            flat_axes.push_back(IZ[qs.at(1)]);
            flat_axes.push_back(IZ[qs.at(2)]);
            blk_of_env.push_back(bi);
            blk_of_env.push_back(bi);
            blk_of_env.push_back(bi);
            bqps_.push_back(block_qp_of(BlockKind::CCZ));
            qps_.push_back(GateQP{});
            has_non_t_ = true;
            has_multi_ = true;
        } else {
            throw std::runtime_error("--cap model: unexpected line: " + line);
        }
    }
    t_ = static_cast<int>(bqps_.size());
    E_ = static_cast<int>(flat_axes.size());
    const int B = t_;
    const int E = E_;
    for (const auto& a : flat_axes) { ax_.push_back(a.x); az_.push_back(a.z); }
    // readouts: every qubit (variant (iii)); O_q = IZ[q] at the end
    std::vector<Pauli> outs(IZ.begin(), IZ.end());

    anti_.assign(B, Bits(B));
    pred_.assign(B, Bits(B));
    for (int i = 0; i < B; ++i) {
        const int ei0 = blk_env_[i], ki = bqps_[i].k;
        for (int j = i + 1; j < B; ++j) {
            const int ej0 = blk_env_[j], kj = bqps_[j].k;
            bool ac = false;
            for (int u = 0; u < ki && !ac; ++u)
                for (int v = 0; v < kj && !ac; ++v)
                    if (sp(flat_axes[ei0 + u], flat_axes[ej0 + v])) ac = true;
            if (ac) {
                anti_[i].set(j); anti_[j].set(i);
                pred_[j].set(i);
            }
        }
    }

    // Gamma (register.tex Prop. prop:reg-gamma, extended to multi-axis blocks):
    // data Pauli + environment part (x bits [0, E), z bits [E, 2*E)).
    struct Gen { Pauli data; Bits env; };
    std::vector<Gen> gens;
    for (int q = 0; q < n; ++q) {               // Z_q -> Z_q X^{<Z_q, R_e>}
        Gen g{{Bits(n), Bits(n)}, Bits(2 * E)};
        g.data.z.set(q);
        for (int e = 0; e < E; ++e)
            if (ax_[e].get(q)) g.env.set(e);
        gens.push_back(std::move(g));
    }
    for (int e = 0; e < E; ++e) {               // Z_e -> R_e Z_e prod_{blk(l) > blk(e)} X_l^{<R_e, R_l>}
        Gen g{flat_axes[e], Bits(2 * E)};
        for (int l = e + 1; l < E; ++l)
            if (blk_of_env[l] > blk_of_env[e] && sp(flat_axes[e], flat_axes[l])) g.env.set(l);
        g.env.set(E + e);
        gens.push_back(std::move(g));
    }
    // keep the combinations whose data part commutes with every readout
    const int ng = static_cast<int>(gens.size());
    std::map<int, std::pair<Bits, Bits>> piv;   // pivot -> (row over n readouts, history over ng)
    std::vector<Bits> null;
    for (int i = 0; i < ng; ++i) {
        Bits row(n), hist(ng);
        hist.set(i);
        for (int k = 0; k < n; ++k)
            if (sp(gens[i].data, outs[k])) row.set(k);
        bool zero = true;
        while (row.any()) {
            const int p = row.top();
            auto it = piv.find(p);
            if (it != piv.end()) { row.x(it->second.first); hist.x(it->second.second); }
            else { piv.emplace(p, std::make_pair(row, hist)); zero = false; break; }
        }
        if (zero) null.push_back(hist);
    }
    std::map<int, Bits> ech;
    for (const auto& h : null) {
        Bits e(2 * E);
        for (int i = 0; i < ng; ++i)
            if (h.get(i)) e.x(gens[i].env);
        const Bits keep = e;
        while (e.any()) {
            const int p = e.top();
            auto it = ech.find(p);
            if (it != ech.end()) e.x(it->second);
            else { ech.emplace(p, e); G_.push_back(keep); break; }
        }
    }
    if (static_cast<int>(G_.size()) != E)
        throw std::runtime_error("--cap model: Gamma has " + std::to_string(G_.size()) +
                                 " generators for E = " + std::to_string(E));
}

bool CapModel::valid_order(const std::vector<int>& order) const {
    if (static_cast<int>(order.size()) != t_) return false;
    std::vector<int> pos(t_, -1);
    for (int i = 0; i < t_; ++i) {
        if (order[i] < 0 || order[i] >= t_ || pos[order[i]] >= 0) return false;
        pos[order[i]] = i;
    }
    for (int j = 0; j < t_; ++j)
        for (int i = 0; i < j; ++i)
            if (pred_[j].get(i) && pos[i] > pos[j]) return false;
    return true;
}

std::vector<Bits> CapModel::basis_env(const std::vector<int>& env_cols) const {
    const int E = E_;
    std::vector<int> pos(E, 0);
    for (int p = 0; p < static_cast<int>(env_cols.size()); ++p) pos[env_cols[p]] = p;
    std::vector<Bits> piv(2 * E);
    std::vector<uint8_t> has(2 * E, 0);
    for (const auto& g : G_) {
        Bits v(2 * E);
        for (int q = 0; q < E; ++q) {
            if (g.get(q)) v.set(2 * pos[q]);
            if (g.get(E + q)) v.set(2 * pos[q] + 1);
        }
        while (v.any()) {
            const int p = v.top();
            if (has[p]) v.x(piv[p]);
            else { piv[p] = std::move(v); has[p] = 1; break; }
        }
    }
    std::vector<Bits> out;
    out.reserve(E);
    for (int p = 0; p < 2 * E; ++p)
        if (has[p]) out.push_back(std::move(piv[p]));   // ascending top bit
    return out;
}

std::vector<int> CapModel::block_support_qubits(int j) const {
    std::vector<int> out;
    if (j < 0 || j >= t_) return out;
    const int e0 = blk_env_[j];
    const int kb = bqps_[j].k;
    for (int q = 0; q < n_; ++q) {
        bool hit = false;
        for (int u = 0; u < kb; ++u) {
            if (ax_[e0 + u].get(q) || az_[e0 + u].get(q)) { hit = true; break; }
        }
        if (hit) out.push_back(q);
    }
    return out;
}

int CapModel::block_weight(int j) const {
    return static_cast<int>(block_support_qubits(j).size());
}

std::vector<std::vector<int>> CapModel::profiles64(const std::vector<int>& V, const std::vector<int>& order,
                                                   const std::vector<uint64_t>& patterns, int ctrl) const {
    if (has_multi_) {
        std::vector<std::vector<uint8_t>> tpats(patterns.size(), std::vector<uint8_t>(V.size(), 0));
        for (size_t pi = 0; pi < patterns.size(); ++pi)
            for (size_t i = 0; i < V.size(); ++i)
                tpats[pi][i] = static_cast<uint8_t>((patterns[pi] >> i) & 1ULL);
        return profiles_blocks(V, order, tpats, ctrl);
    }
    const int v = static_cast<int>(V.size());
    const int m = static_cast<int>(order.size());
    if (v + m != t_) throw std::logic_error("CapModel::profiles64: V and order must partition the gates");
    if (v > 60) throw std::logic_error("CapModel::profiles64: too many virtual gadgets (>60)");
    std::vector<int> cols(V);
    cols.insert(cols.end(), order.begin(), order.end());
    const auto E = basis_env(cols);
    const int d = static_cast<int>(E.size());
    std::vector<int> bl(d);
    std::vector<uint64_t> X(d, 0), Z(d, 0);
    for (int i = 0; i < d; ++i) {
        bl[i] = E[i].top() + 1;
        for (int a = 0; a < v; ++a) {
            if (E[i].get(2 * a)) X[i] |= uint64_t(1) << a;
            if (E[i].get(2 * a + 1)) Z[i] |= uint64_t(1) << a;
        }
    }
    std::vector<std::vector<int>> P(patterns.size(), std::vector<int>(m + 1, 0));
    for (size_t pi = 0; pi < patterns.size(); ++pi) {
        const uint64_t b = patterns[pi];
        uint64_t piv[64] = {0};
        int rank = 0, idx = 0, d0 = 0, r0 = 0;
        for (int k = 0; k <= m; ++k) {
            const int lim = 2 * (v + k);
            while (idx < d && bl[idx] <= lim) {
                uint64_t cur = (ctrl == 1) ? X[idx] : (Z[idx] ^ (b & X[idx]));
                while (cur) {
                    const int p = 63 - __builtin_clzll(cur);
                    if (piv[p]) cur ^= piv[p];
                    else { piv[p] = cur; ++rank; break; }
                }
                ++idx;
            }
            if (k == 0) { d0 = idx; r0 = rank; }
            // S_b(A_k) = k - (d_k - rank_b(k)) + (d_0 - rank_b(0))
            P[pi][k] = k - (idx - rank) + (ctrl == 2 ? 0 : (d0 - r0));
        }
    }
    return P;
}

std::vector<std::vector<int>> CapModel::profiles(const std::vector<int>& V, const std::vector<int>& order,
                                                 const std::vector<uint32_t>& patterns, int ctrl) const {
    std::vector<uint64_t> p64(patterns.size());
    for (size_t i = 0; i < patterns.size(); ++i) p64[i] = patterns[i];
    return profiles64(V, order, p64, ctrl);
}

std::vector<std::vector<int>> CapModel::profiles_blocks(
    const std::vector<int>& V, const std::vector<int>& order,
    const std::vector<std::vector<uint8_t>>& patterns, int ctrl,
    std::vector<std::vector<int>>* mid_out) const {
    const int v = static_cast<int>(V.size());
    const int m = static_cast<int>(order.size());
    if (v + m != t_)
        throw std::logic_error("CapModel::profiles_blocks: V and order must partition the blocks");
    const int E = E_;
    // Split Z-then-X column ordering per block:
    // For remaining block i (width kb, starting bit b0 = 2 * pref_env[i]):
    //   z_bit[e0 + u] = b0 + u        (Z columns first -> pivots < b0 + kb count G_{A, E-is-Z}!)
    //   x_bit[e0 + u] = b0 + kb + u   (X columns second)
    // This yields BOTH exact S_tau(A_k) and exact S_mid,tau(A_k, E_{order[k]}) in ONE echelon pass.
    std::vector<int> z_bit(E, 0), x_bit(E, 0);
    std::vector<int> pref_env(m + 1, 0);
    int cur_p = 0;
    for (int i = 0; i < m; ++i) {
        const int bi = order[i];
        const int e0 = blk_env_[bi], kb = bqps_[bi].k;
        const int b0 = 2 * cur_p;
        for (int u = 0; u < kb; ++u) {
            z_bit[e0 + u] = b0 + u;
            x_bit[e0 + u] = b0 + kb + u;
        }
        cur_p += kb;
        pref_env[i + 1] = cur_p;
    }
    for (int i = 0; i < v; ++i) {
        const int bi = V[i];
        const int e0 = blk_env_[bi], kb = bqps_[bi].k;
        const int b0 = 2 * cur_p;
        for (int u = 0; u < kb; ++u) {
            z_bit[e0 + u] = b0 + u;
            x_bit[e0 + u] = b0 + kb + u;
        }
        cur_p += kb;
    }

    static constexpr int EDGES3[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    std::vector<std::vector<int>> out(patterns.size(), std::vector<int>(m + 1, 0));
    if (mid_out) mid_out->assign(patterns.size(), std::vector<int>(m, 0));
    if (E == 0 || patterns.empty()) return out;

    // Fast path for E <= 32 (2*E <= 64): every stabilizer row fits in a single uint64_t, zero mallocs per pattern.
    if (E <= 32) {
        uint64_t G0[32] = {0};
        for (int i = 0; i < E; ++i) {
            uint64_t row = 0;
            for (int e = 0; e < E; ++e) {
                if (G_[i].get(e))     row |= uint64_t{1} << x_bit[e];
                if (G_[i].get(E + e)) row |= uint64_t{1} << z_bit[e];
            }
            G0[i] = row;
        }
        // Precompute (st_vec, st_symp) for each virtual block i, type t, local qubit u
        struct St64 { uint64_t vec = 0, symp = 0; };
        std::vector<std::vector<St64>> st_tab(v);
        std::vector<int> st_stride(v, 0);
        for (int i = 0; i < v; ++i) {
            const int bi = V[i];
            const int e0 = blk_env_[bi], kb = bqps_[bi].k;
            const int nt = static_cast<int>(bqps_[bi].types.size());
            const int n_edges = (kb == 3) ? 3 : ((kb == 2) ? 1 : 0);
            st_stride[i] = kb;
            st_tab[i].resize(nt * kb);
            for (int ti = 0; ti < nt; ++ti) {
                const BlockType& ty = bqps_[bi].types[ti];
                for (int u = 0; u < kb; ++u) {
                    uint64_t vec = 0, symp = 0;
                    auto set_x = [&](int e) { vec |= uint64_t{1} << x_bit[e]; symp |= uint64_t{1} << z_bit[e]; };
                    auto set_z = [&](int e) { vec |= uint64_t{1} << z_bit[e]; symp |= uint64_t{1} << x_bit[e]; };
                    if (ctrl == 1) {
                        set_z(e0 + u);
                    } else {
                        set_x(e0 + u);
                        if ((ty.b_mask >> u) & 1) set_z(e0 + u);
                        for (int ei = 0; ei < n_edges; ++ei) {
                            if ((ty.c_mask >> ei) & 1) {
                                if (EDGES3[ei][0] == u) set_z(e0 + EDGES3[ei][1]);
                                else if (EDGES3[ei][1] == u) set_z(e0 + EDGES3[ei][0]);
                            }
                        }
                    }
                    st_tab[i][ti * kb + u] = {vec, symp};
                }
            }
        }
        uint64_t cur[32];
        uint64_t piv[64];
        for (size_t pi = 0; pi < patterns.size(); ++pi) {
            const auto& pat = patterns[pi];
            for (int gi = 0; gi < E; ++gi) cur[gi] = G0[gi];
            for (int i = 0; i < v; ++i) {
                const int kb = st_stride[i];
                const int base = static_cast<int>(pat.at(i)) * kb;
                for (int u = 0; u < kb; ++u) {
                    const St64 s = st_tab[i][base + u];
                    int first_ac = -1;
                    for (int gi = 0; gi < E; ++gi) {
                        if (__builtin_popcountll(cur[gi] & s.symp) & 1) {
                            if (first_ac < 0) first_ac = gi;
                            else cur[gi] ^= cur[first_ac];
                        }
                    }
                    if (first_ac >= 0) cur[first_ac] = s.vec;
                }
            }
            for (int p = 0; p < 2 * E; ++p) piv[p] = 0;
            for (int gi = 0; gi < E; ++gi) {
                uint64_t r = cur[gi];
                while (r) {
                    const int p = 63 - __builtin_clzll(r);
                    if (piv[p]) r ^= piv[p];
                    else { piv[p] = r; break; }
                }
            }
            int cnt = 0, p = 0;
            for (int k = 0; k < m; ++k) {
                const int b0 = 2 * pref_env[k];
                const int kb = pref_env[k + 1] - pref_env[k];
                while (p < b0) { if (piv[p]) ++cnt; ++p; }
                out[pi][k] = pref_env[k] - cnt;
                if (mid_out) {
                    while (p < b0 + kb) { if (piv[p]) ++cnt; ++p; }
                    (*mid_out)[pi][k] = (pref_env[k] + kb) - cnt;
                }
            }
            const int lim_m = 2 * pref_env[m];
            while (p < lim_m) { if (piv[p]) ++cnt; ++p; }
            out[pi][m] = pref_env[m] - cnt;
        }
        return out;
    }

    // General multi-word flat path for E > 32: preallocated contiguous buffers, zero mallocs per pattern.
    const int nw = (2 * E + 63) / 64;
    std::vector<uint64_t> G0(static_cast<size_t>(E) * nw, 0);
    for (int i = 0; i < E; ++i) {
        uint64_t* row = G0.data() + static_cast<size_t>(i) * nw;
        for (int e = 0; e < E; ++e) {
            if (G_[i].get(e))     { const int b = x_bit[e]; row[b >> 6] |= uint64_t{1} << (b & 63); }
            if (G_[i].get(E + e)) { const int b = z_bit[e]; row[b >> 6] |= uint64_t{1} << (b & 63); }
        }
    }
    // Precompute sparse support of each block stabilizer (at most 4 set bits each!)
    struct SparseSt {
        int n_vec = 0;
        int vec_bits[4] = {0, 0, 0, 0};
        int symp_bits[4] = {0, 0, 0, 0};
    };
    std::vector<std::vector<SparseSt>> st_tab(v);
    std::vector<int> st_stride(v, 0);
    for (int i = 0; i < v; ++i) {
        const int bi = V[i];
        const int e0 = blk_env_[bi], kb = bqps_[bi].k;
        const int nt = static_cast<int>(bqps_[bi].types.size());
        const int n_edges = (kb == 3) ? 3 : ((kb == 2) ? 1 : 0);
        st_stride[i] = kb;
        st_tab[i].resize(nt * kb);
        for (int ti = 0; ti < nt; ++ti) {
            const BlockType& ty = bqps_[bi].types[ti];
            for (int u = 0; u < kb; ++u) {
                SparseSt s;
                auto add_x = [&](int e) { s.vec_bits[s.n_vec] = x_bit[e]; s.symp_bits[s.n_vec] = z_bit[e]; ++s.n_vec; };
                auto add_z = [&](int e) { s.vec_bits[s.n_vec] = z_bit[e]; s.symp_bits[s.n_vec] = x_bit[e]; ++s.n_vec; };
                if (ctrl == 1) {
                    add_z(e0 + u);
                } else {
                    add_x(e0 + u);
                    if ((ty.b_mask >> u) & 1) add_z(e0 + u);
                    for (int ei = 0; ei < n_edges; ++ei) {
                        if ((ty.c_mask >> ei) & 1) {
                            if (EDGES3[ei][0] == u) add_z(e0 + EDGES3[ei][1]);
                            else if (EDGES3[ei][1] == u) add_z(e0 + EDGES3[ei][0]);
                        }
                    }
                }
                st_tab[i][ti * kb + u] = s;
            }
        }
    }
    std::vector<uint64_t> cur(static_cast<size_t>(E) * nw);
    std::vector<uint64_t> piv(static_cast<size_t>(2 * E) * nw);
    std::vector<uint8_t> has(2 * E);
    std::vector<uint64_t> tmp(nw);
    for (size_t pi = 0; pi < patterns.size(); ++pi) {
        const auto& pat = patterns[pi];
        std::copy(G0.begin(), G0.end(), cur.begin());
        for (int i = 0; i < v; ++i) {
            const int kb = st_stride[i];
            const int base = static_cast<int>(pat.at(i)) * kb;
            for (int u = 0; u < kb; ++u) {
                const SparseSt& s = st_tab[i][base + u];
                int first_ac = -1;
                for (int gi = 0; gi < E; ++gi) {
                    uint64_t* row = cur.data() + static_cast<size_t>(gi) * nw;
                    int par = 0;
                    for (int bi = 0; bi < s.n_vec; ++bi) {
                        const int b = s.symp_bits[bi];
                        par ^= static_cast<int>((row[b >> 6] >> (b & 63)) & 1);
                    }
                    if (par) {
                        if (first_ac < 0) first_ac = gi;
                        else {
                            const uint64_t* frow = cur.data() + static_cast<size_t>(first_ac) * nw;
                            for (int w = 0; w < nw; ++w) row[w] ^= frow[w];
                        }
                    }
                }
                if (first_ac >= 0) {
                    uint64_t* frow = cur.data() + static_cast<size_t>(first_ac) * nw;
                    std::fill(frow, frow + nw, uint64_t{0});
                    for (int bi = 0; bi < s.n_vec; ++bi) {
                        const int b = s.vec_bits[bi];
                        frow[b >> 6] |= uint64_t{1} << (b & 63);
                    }
                }
            }
        }
        std::fill(has.begin(), has.end(), 0);
        for (int gi = 0; gi < E; ++gi) {
            const uint64_t* row = cur.data() + static_cast<size_t>(gi) * nw;
            std::copy(row, row + nw, tmp.begin());
            while (true) {
                int p = -1;
                for (int w = nw - 1; w >= 0; --w) {
                    if (tmp[w]) { p = (w << 6) + 63 - __builtin_clzll(tmp[w]); break; }
                }
                if (p < 0) break;
                if (has[p]) {
                    const uint64_t* pr = piv.data() + static_cast<size_t>(p) * nw;
                    for (int w = 0; w < nw; ++w) tmp[w] ^= pr[w];
                } else {
                    uint64_t* pr = piv.data() + static_cast<size_t>(p) * nw;
                    std::copy(tmp.begin(), tmp.end(), pr);
                    has[p] = 1;
                    break;
                }
            }
        }
        int cnt = 0, p = 0;
        for (int k = 0; k < m; ++k) {
            const int b0 = 2 * pref_env[k];
            const int kb = pref_env[k + 1] - pref_env[k];
            while (p < b0) { if (has[p]) ++cnt; ++p; }
            out[pi][k] = pref_env[k] - cnt;
            if (mid_out) {
                while (p < b0 + kb) { if (has[p]) ++cnt; ++p; }
                (*mid_out)[pi][k] = (pref_env[k] + kb) - cnt;
            }
        }
        const int lim_m = 2 * pref_env[m];
        while (p < lim_m) { if (has[p]) ++cnt; ++p; }
        out[pi][m] = pref_env[m] - cnt;
    }
    return out;
}

std::vector<int> CapModel::plain_profile(const std::vector<int>& order,
                                         std::vector<int>* mid_out) const {
    if (!has_multi_) {
        if (mid_out) mid_out->clear();
        return profiles({}, order, {0u})[0];
    }
    std::vector<std::vector<int>> mids;
    const auto P = profiles_blocks({}, order, {{}}, 0, mid_out ? &mids : nullptr);
    if (mid_out) *mid_out = mids.empty() ? std::vector<int>{} : std::move(mids[0]);
    return P[0];
}

std::vector<int> CapModel::bound_profile(const std::vector<int>& V, const std::vector<int>& order,
                                         std::vector<int>* mid_out) const {
    const int m = static_cast<int>(order.size());
    std::vector<int> envV, envR;
    for (int bi : V)
        for (int u = 0; u < bqps_[bi].k; ++u) envV.push_back(blk_env_[bi] + u);
    std::vector<int> prefR(m + 1, 0);
    for (int i = 0; i < m; ++i) {
        const int bi = order[i];
        for (int u = 0; u < bqps_[bi].k; ++u) envR.push_back(blk_env_[bi] + u);
        prefR[i + 1] = static_cast<int>(envR.size());
    }
    const int eV = static_cast<int>(envV.size());
    if (!mid_out) {
        std::vector<int> c1(envV), c2(envR);
        c1.insert(c1.end(), envR.begin(), envR.end());
        c2.insert(c2.end(), envV.begin(), envV.end());
        const auto E1 = basis_env(c1), E2 = basis_env(c2);
        std::vector<int> out(m + 1);
        for (int k = 0; k <= m; ++k) {
            const int eA = prefR[k];
            int n1 = 0, n2 = 0;
            for (const auto& e : E1) if (e.top() + 1 <= 2 * (eV + eA)) ++n1;
            for (const auto& e : E2) if (e.top() + 1 <= 2 * eA) ++n2;
            out[k] = std::min((eV + eA) - n1, eA - n2);
        }
        return out;
    }
    // Split Z-then-X echelon for [V, order] and [order, V] gives sound upper bounds on BOTH S and S_mid!
    auto echelon_zx = [&](const std::vector<int>& first_blks, const std::vector<int>& second_blks) {
        const int E = E_;
        std::vector<int> z_bit(E, 0), x_bit(E, 0);
        int cur_p = 0;
        for (const auto* bl : {&first_blks, &second_blks}) {
            for (int bi : *bl) {
                const int e0 = blk_env_[bi], kb = bqps_[bi].k, b0 = 2 * cur_p;
                for (int u = 0; u < kb; ++u) {
                    z_bit[e0 + u] = b0 + u;
                    x_bit[e0 + u] = b0 + kb + u;
                }
                cur_p += kb;
            }
        }
        std::map<int, Bits> ech;
        for (int i = 0; i < E; ++i) {
            Bits v(2 * E);
            for (int e = 0; e < E; ++e) {
                if (G_[i].get(e))     v.set(x_bit[e]);
                if (G_[i].get(E + e)) v.set(z_bit[e]);
            }
            while (v.any()) {
                const int p = v.top();
                auto it = ech.find(p);
                if (it != ech.end()) v.x(it->second);
                else { ech.emplace(p, std::move(v)); break; }
            }
        }
        std::vector<uint8_t> has(2 * E, 0);
        for (const auto& kv : ech) has[kv.first] = 1;
        return has;
    };
    const auto h1 = echelon_zx(V, order);
    const auto h2 = echelon_zx(order, V);
    std::vector<int> out(m + 1, 0);
    mid_out->assign(m, 0);
    for (int k = 0; k <= m; ++k) {
        const int eA = prefR[k];
        int n1 = 0, n2 = 0;
        for (int p = 0; p < 2 * (eV + eA); ++p) n1 += h1[p];
        for (int p = 0; p < 2 * eA; ++p) n2 += h2[p];
        out[k] = std::min((eV + eA) - n1, eA - n2);
        if (k < m) {
            const int kb = prefR[k + 1] - prefR[k];
            int n1m = n1, n2m = n2;
            for (int p = 2 * (eV + eA); p < 2 * (eV + eA) + kb; ++p) n1m += h1[p];
            for (int p = 2 * eA; p < 2 * eA + kb; ++p) n2m += h2[p];
            (*mid_out)[k] = std::min((eV + eA + kb) - n1m, (eA + kb) - n2m);
        }
    }
    return out;
}

// S(E(D)) for a SET of blocks D, and the kernel K_D = elements of Gamma supported off E(D).
// Then S(E(D + blk)) = S(E(D)) + rank_at_block(K_D, blk) - k_blk.
int CapModel::set_entropy_kernel(const Bits& D_blocks, std::vector<Bits>* kernel) const {
    const int E = E_;
    Bits mask(2 * E);
    int e_done = 0;
    for (int bi = 0; bi < t_; ++bi) {
        if (!D_blocks.get(bi)) continue;
        const int e0 = blk_env_[bi], kb = bqps_[bi].k;
        for (int u = 0; u < kb; ++u) {
            mask.set(e0 + u);
            mask.set(E + e0 + u);
        }
        e_done += kb;
    }
    std::map<int, std::pair<Bits, Bits>> piv;
    kernel->clear();
    for (int i = 0; i < E; ++i) {
        Bits row = G_[i];
        for (size_t k = 0; k < row.w.size(); ++k) row.w[k] &= mask.w[k];
        Bits full = G_[i];
        bool zero = true;
        while (row.any()) {
            const int p = row.top();
            auto it = piv.find(p);
            if (it != piv.end()) { row.x(it->second.first); full.x(it->second.second); }
            else { piv.emplace(p, std::make_pair(row, full)); zero = false; break; }
        }
        if (zero) kernel->push_back(full);
    }
    return (E - static_cast<int>(kernel->size())) - e_done;
}

int CapModel::rank_at_block(const std::vector<Bits>& K, int blk) const {
    const int e0 = blk_env_[blk], kb = bqps_[blk].k, E = E_;
    if (kb == 1) {
        int seen = 0;
        for (const auto& k : K) {
            const int val = (k.get(e0) ? 1 : 0) | (k.get(E + e0) ? 2 : 0);
            if (val) seen |= 1 << val;
        }
        const int distinct = __builtin_popcount(seen);
        return distinct == 0 ? 0 : (distinct == 1 ? 1 : 2);
    }
    // GF(2) rank of 2*kb-bit vectors (kb <= 3 -> at most 6 bits!)
    uint32_t piv[6] = {0};
    int rk = 0;
    for (const auto& k : K) {
        uint32_t v = 0;
        for (int u = 0; u < kb; ++u) {
            if (k.get(e0 + u)) v |= 1u << (2 * u);
            if (k.get(E + e0 + u)) v |= 1u << (2 * u + 1);
        }
        while (v) {
            const int p = 31 - __builtin_clz(v);
            if (piv[p]) v ^= piv[p];
            else { piv[p] = v; ++rk; break; }
        }
        if (rk == 2 * kb) return rk;
    }
    return rk;
}

int CapModel::rank_x_at_block(const std::vector<Bits>& K, int blk) const {
    const int e0 = blk_env_[blk], kb = bqps_[blk].k;
    uint32_t piv[3] = {0, 0, 0};
    int rk = 0;
    for (const auto& k : K) {
        uint32_t v = 0;
        for (int u = 0; u < kb; ++u)
            if (k.get(e0 + u)) v |= 1u << u;
        while (v) {
            const int p = 31 - __builtin_clz(v);
            if (piv[p]) v ^= piv[p];
            else { piv[p] = v; ++rk; break; }
        }
        if (rk == kb) return rk;
    }
    return rk;
}

std::vector<int> CapModel::beam(int B, int* width, bool lower_physical) const {
    const int t = t_;
    struct St { Bits D; int mx; std::vector<int> order; };
    std::vector<St> front{St{Bits(t), 0, {}}};
    for (int step = 0; step < t; ++step) {
        std::map<Bits, int> seen;
        std::vector<St> nxt;
        std::vector<int> LE;
        std::vector<Bits> K;
        for (const auto& st : front) {
            const int SD = set_entropy_kernel(st.D, &K);
            for (int j = 0; j < t; ++j) {
                if (st.D.get(j) || !subset_of(pred_[j], st.D)) continue;
                int step_peak = SD;
                if (has_multi_) {
                    const int kb = bqps_[j].k;
                    step_peak = SD + kb;
                    if (lower_physical && kb >= 2)
                        step_peak = std::min(step_peak, SD + rank_x_at_block(K, j) + 1);
                }
                const int m2 = std::max(st.mx, step_peak);
                const int LEj = SD + rank_at_block(K, j) - bqps_[j].k;
                Bits E = st.D;
                E.set(j);
                auto it = seen.find(E);
                if (it == seen.end()) {
                    seen.emplace(E, static_cast<int>(nxt.size()));
                    std::vector<int> o = st.order;
                    o.push_back(j);
                    nxt.push_back(St{E, m2, std::move(o)});
                    LE.push_back(LEj);
                } else if (m2 < nxt[it->second].mx) {
                    nxt[it->second].mx = m2;
                    nxt[it->second].order = st.order;
                    nxt[it->second].order.push_back(j);
                }
            }
        }
        const bool last = (step == t - 1);
        std::vector<int> idx(nxt.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            const int ka = std::max(nxt[a].mx, last ? 0 : LE[a]);
            const int kb = std::max(nxt[b].mx, last ? 0 : LE[b]);
            if (ka != kb) return ka < kb;
            return LE[a] < LE[b];
        });
        std::vector<St> f2;
        for (int i = 0; i < static_cast<int>(idx.size()) && i < B; ++i) f2.push_back(nxt[idx[i]]);
        front = std::move(f2);
    }
    if (width) *width = front.empty() ? 0 : front[0].mx;
    return front.empty() ? std::vector<int>{} : front[0].order;
}

std::vector<int> CapModel::greedy(int* width, bool lower_physical) const {
    const int t = t_;
    Bits D(t);
    std::vector<int> order;
    std::vector<Bits> K;
    int mx = 0;
    while (static_cast<int>(order.size()) < t) {
        const int SD = set_entropy_kernel(D, &K);
        int best = -1, bestL = 0;
        for (int j = 0; j < t; ++j) {
            if (D.get(j) || !subset_of(pred_[j], D)) continue;
            const int L = SD + rank_at_block(K, j) - bqps_[j].k;
            if (best < 0 || L < bestL) { best = j; bestL = L; }
        }
        int step_peak = SD;
        if (has_multi_) {
            const int kb = bqps_[best].k;
            step_peak = SD + kb;
            if (lower_physical && kb >= 2)
                step_peak = std::min(step_peak, SD + rank_x_at_block(K, best) + 1);
        }
        mx = std::max(mx, step_peak);
        D.set(best);
        order.push_back(best);
    }
    if (width) *width = mx;
    return order;
}

std::vector<int> CapModel::best_order(int beam_width, bool lower_physical) const {
    if (t_ == 0) return {};
    int wg = 0, wb = 0;
    const auto og = greedy(&wg, lower_physical);
    const auto ob = beam(beam_width, &wb, lower_physical);
    auto area = [&](const std::vector<int>& p) {
        long s = 0;
        for (int x : p) s += x;
        return s;
    };
    std::vector<int> mg, mb;
    const auto pg = plain_profile(og, has_multi_ ? &mg : nullptr);
    const auto pb = plain_profile(ob, has_multi_ ? &mb : nullptr);
    const int rg = has_multi_ ? register_of_hybrid(*this, og, pg, mg, lower_physical) : register_of(pg);
    const int rb = has_multi_ ? register_of_hybrid(*this, ob, pb, mb, lower_physical) : register_of(pb);
    if (rb < rg || (rb == rg && area(pb) < area(pg))) return ob;
    return og;
}

// ---------------------------------------------------------------- selection
int register_of(const std::vector<int>& prof) {
    const int m = static_cast<int>(prof.size()) - 1;
    if (m <= 0) return 0;
    return *std::max_element(prof.begin(), prof.begin() + m) + 1;
}

int register_of(const CapModel& M, const std::vector<int>& order, const std::vector<int>& prof) {
    if (order.empty()) return 0;
    if (!M.has_multi_block()) return register_of(prof);
    int best = 0;
    for (size_t i = 0; i < order.size(); ++i)
        best = std::max(best, prof[i] + M.block_size(order[i]));
    return best;
}

int register_of_hybrid(const CapModel& M, const std::vector<int>& order,
                       const std::vector<int>& prof, const std::vector<int>& mid,
                       bool lower_physical) {
    if (order.empty()) return 0;
    if (!M.has_multi_block()) return register_of(prof);
    int best = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        const int kb = M.block_size(order[i]);
        int r = prof[i] + kb;
        if (lower_physical && kb >= 2 && i < mid.size())
            r = std::min(r, mid[i] + 1);
        best = std::max(best, r);
    }
    return best;
}

std::vector<int> rest(const std::vector<int>& order, const std::vector<int>& V) {
    std::set<int> s(V.begin(), V.end());
    std::vector<int> r;
    for (int j : order) if (!s.count(j)) r.push_back(j);
    return r;
}

Worst worst(const CapModel& M, const std::vector<int>& V, const std::vector<int>& rem,
            bool lower_physical) {
    const int v = static_cast<int>(V.size());
    Worst w;
    if (!M.has_multi_block()) {
        if (v > 30 || (1L << v) * std::max(M.t(), 1) > EXACT_BUDGET) {
            const auto pr = M.bound_profile(V, rem);
            w.reg = register_of(pr);
            for (int x : pr) w.area += x;
            w.exact = false;
            return w;
        }
        std::vector<uint32_t> pats(1u << v);
        for (uint32_t b = 0; b < pats.size(); ++b) pats[b] = b;
        const auto P = M.profiles(V, rem, pats);
        if (rem.empty()) return w;
        for (const auto& p : P) {
            w.reg = std::max(w.reg, register_of(p));
            long a = 0;
            for (int x : p) a += x;
            w.area = std::max(w.area, a);
        }
        return w;
    }
    // Multi-block exact enumeration (product of n_types(V[i])) up to budget, else sound bound_profile
    long n_pats = 1;
    bool overflow = false;
    const long budget = EXACT_BUDGET / 2;
    for (int bi : V) {
        const int nt = M.n_types(bi);
        if (n_pats > budget / std::max(nt * std::max(M.n_env(), 1), 1)) { overflow = true; break; }
        n_pats *= nt;
    }
    if (overflow || n_pats * std::max(M.n_env(), 1) > budget) {
        std::vector<int> mb;
        const auto pr = M.bound_profile(V, rem, lower_physical ? &mb : nullptr);
        w.reg = register_of_hybrid(M, rem, pr, mb, lower_physical);
        for (int x : pr) w.area += x;
        w.exact = false;
        return w;
    }
    std::vector<std::vector<uint8_t>> pats;
    pats.reserve(static_cast<size_t>(n_pats));
    std::vector<uint8_t> cur_pat(v, 0);
    for (long idx = 0; idx < n_pats; ++idx) {
        long tmp = idx;
        for (int i = 0; i < v; ++i) {
            const int nt = M.n_types(V[i]);
            cur_pat[i] = static_cast<uint8_t>(tmp % nt);
            tmp /= nt;
        }
        pats.push_back(cur_pat);
    }
    std::vector<std::vector<int>> mids;
    const auto P = M.profiles_blocks(V, rem, pats, 0, lower_physical ? &mids : nullptr);
    if (rem.empty()) return w;
    for (size_t pi = 0; pi < P.size(); ++pi) {
        w.reg = std::max(w.reg, lower_physical
            ? register_of_hybrid(M, rem, P[pi], mids[pi], true)
            : register_of(M, rem, P[pi]));
        long a = 0;
        for (int x : P[pi]) a += x;
        w.area = std::max(w.area, a);
    }
    return w;
}

namespace {

struct GateHwMetrics {
    double span = 0.0;
    double t2_risk = 1.0;
};

std::vector<GateHwMetrics> compute_gate_hw_metrics(const CapModel& M,
                                                   const hw::DeviceProfile* prof) {
    const int t = M.t();
    std::vector<GateHwMetrics> out(static_cast<size_t>(t));
    if (!prof || prof->n_qubits <= 0) {
        for (int j = 0; j < t; ++j) {
            const int w = M.block_weight(j);
            out[static_cast<size_t>(j)].span = static_cast<double>(std::max(0, w - 1));
            out[static_cast<size_t>(j)].t2_risk = 1.0;
        }
        return out;
    }
    const double mean_t2 = std::max(1.0, prof->mean_t2_us());
    const double e2q_base = std::max(1e-9, prof->default_err_2q);
    const double ero_base = std::max(1e-6, prof->default_err_ro);
    for (int j = 0; j < t; ++j) {
        const auto sup_all = M.block_support_qubits(j);
        std::vector<int> sup;
        sup.reserve(sup_all.size());
        for (int q : sup_all) if (q >= 0 && q < prof->n_qubits) sup.push_back(q);
        double ro_term = 0.0;
        double t2_sum = 0.0;
        for (int q : sup) {
            const auto& qs = prof->qubits[static_cast<size_t>(q)];
            ro_term += (qs.err_ro / ero_base) * 0.25;
            t2_sum += mean_t2 / std::max(1.0, qs.t2_us);
        }
        double mst_span = 0.0;
        if (sup.size() >= 2) {
            const size_t k = sup.size();
            std::vector<bool> used(k, false);
            std::vector<double> key(k, std::numeric_limits<double>::infinity());
            key[0] = 0.0;
            for (size_t step = 0; step < k; ++step) {
                int best_i = -1;
                double best_d = std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < k; ++i) {
                    if (!used[i] && key[i] < best_d) { best_d = key[i]; best_i = static_cast<int>(i); }
                }
                if (best_i < 0) break;
                used[static_cast<size_t>(best_i)] = true;
                mst_span += key[static_cast<size_t>(best_i)];
                for (size_t i = 0; i < k; ++i) {
                    if (used[i]) continue;
                    const double d = prof->edge_cost(sup[static_cast<size_t>(best_i)], sup[i]) / e2q_base;
                    if (d < key[i]) key[i] = d;
                }
            }
        }
        out[static_cast<size_t>(j)].span = mst_span + ro_term;
        out[static_cast<size_t>(j)].t2_risk = sup.empty() ? 1.0 : (t2_sum / static_cast<double>(sup.size()));
    }
    return out;
}

int dag_depth_of(const CapModel& M, const std::vector<int>& rem) {
    const int k = static_cast<int>(rem.size());
    if (k == 0) return 0;
    std::vector<int> dp(static_cast<size_t>(k), 1);
    int best = 1;
    for (int i = 0; i < k; ++i) {
        const int gi = rem[static_cast<size_t>(i)];
        for (int j = 0; j < i; ++j) {
            if (M.anti(rem[static_cast<size_t>(j)], gi)) {
                dp[static_cast<size_t>(i)] = std::max(dp[static_cast<size_t>(i)], dp[static_cast<size_t>(j)] + 1);
            }
        }
        best = std::max(best, dp[static_cast<size_t>(i)]);
    }
    return best;
}

double eval_hw_cost(const CapModel& M,
                    const std::vector<GateHwMetrics>& ghw,
                    const HwVirtCost& hc,
                    int cap, int reg, long area, double log_l1sq,
                    const std::vector<int>& rem) {
    double cx_hat = 0.0;
    double t2_sum = 0.0;
    for (int g : rem) {
        cx_hat += ghw[static_cast<size_t>(g)].span;
        t2_sum += ghw[static_cast<size_t>(g)].t2_risk;
    }
    const double avg_t2 = rem.empty() ? 1.0 : (t2_sum / static_cast<double>(rem.size()));
    const double age_hat = (static_cast<double>(area) / std::max(1.0, static_cast<double>(M.t()))) * avg_t2;
    const double fb_hat = (hc.w_fb != 0.0) ? static_cast<double>(dag_depth_of(M, rem)) : 0.0;
    double sens_hat = 0.0;
    if (hc.w_sens != 0.0 && !hc.gate_sensitivity.empty()) {
        for (int g : rem) {
            if (g >= 0 && g < static_cast<int>(hc.gate_sensitivity.size()))
                sens_hat += hc.gate_sensitivity[static_cast<size_t>(g)];
        }
    }
    const double excess = static_cast<double>(std::max(0, reg - cap));
    return hc.w_reg * excess + hc.w_var * log_l1sq + hc.w_cx * cx_hat +
           hc.w_age * age_hat + hc.w_fb * fb_hat + hc.w_sens * sens_hat;
}

double log_l1sq_of(const CapModel& M, const std::vector<int>& V) {
    double s = 0.0;
    for (int g : V) s += std::log(M.l1(g) * M.l1(g));
    return s;
}

}  // namespace

Selection select_robust(const CapModel& M, const std::vector<int>& order, int cap, int max_v,
                        bool angle_aware, bool lower_physical, const HwVirtCost* hw_cost) {
    const bool use_hw = (hw_cost != nullptr && hw_cost->enabled());
    const auto ghw = use_hw ? compute_gate_hw_metrics(M, hw_cost->profile)
                            : std::vector<GateHwMetrics>{};
    Selection s;
    while (true) {
        const auto rem = rest(order, s.V);
        const Worst w = worst(M, s.V, rem, lower_physical);
        s.exact = s.exact && w.exact;
        s.reg = w.reg;
        if (w.reg <= cap || static_cast<int>(s.V.size()) >= max_v) return s;
        int bj = -1;
        if (use_hw) {
            std::tuple<double, int, long, double> bk{0.0, 0, 0, 0.0};
            const double cur_ll = log_l1sq_of(M, s.V);
            for (int j : order) {
                if (std::find(s.V.begin(), s.V.end(), j) != s.V.end()) continue;
                auto V2 = s.V;
                V2.push_back(j);
                const auto rem2 = rest(order, V2);
                const Worst w2 = worst(M, V2, rem2, lower_physical);
                const double ll2 = cur_ll + std::log(M.l1(j) * M.l1(j));
                const double jc = eval_hw_cost(M, ghw, *hw_cost, cap, w2.reg, w2.area, ll2, rem2);
                const std::tuple<double, int, long, double> key{jc, w2.reg, w2.area, ll2};
                if (bj < 0 || key < bk) { bj = j; bk = key; }
            }
        } else if (!angle_aware) {
            std::pair<int, long> bk{0, 0};
            for (int j : order) {
                if (std::find(s.V.begin(), s.V.end(), j) != s.V.end()) continue;
                auto V2 = s.V;
                V2.push_back(j);
                const Worst w2 = worst(M, V2, rest(order, V2), lower_physical);
                const std::pair<int, long> key{w2.reg, w2.area};
                if (bj < 0 || key < bk) { bj = j; bk = key; }
            }
        } else {
            // Cost-weighted greedy for heterogeneous rz(theta) and CS/CCZ blocks:
            //   tier 0: reaches <= cap immediately (min log l1^2)
            //   tier 1: strictly reduces worst register (min log(l1^2) / delta_reg)
            //   tier 2: reduces worst area (min log(l1^2) / delta_area)
            //   tier 3: plateau fallback (min area, then min l1)
            std::tuple<int, double, int, long> bk{0, 0.0, 0, 0};
            for (int j : order) {
                if (std::find(s.V.begin(), s.V.end(), j) != s.V.end()) continue;
                auto V2 = s.V;
                V2.push_back(j);
                const Worst w2 = worst(M, V2, rest(order, V2), lower_physical);
                const double cost = std::max(1e-12, std::log(M.l1(j) * M.l1(j)));
                int tier = 3;
                double sc = cost;
                if (w2.reg <= cap) {
                    tier = 0;
                    sc = cost;
                } else if (w2.reg < w.reg) {
                    tier = 1;
                    sc = cost / static_cast<double>(w.reg - w2.reg);
                } else if (w2.area < w.area) {
                    tier = 2;
                    sc = cost / static_cast<double>(w.area - w2.area);
                }
                const std::tuple<int, double, int, long> key{tier, sc, w2.reg, w2.area};
                if (bj < 0 || key < bk) { bj = j; bk = key; }
            }
        }
        if (bj < 0) return s;
        s.V.push_back(bj);
    }
}

Selection select_robust_beam(const CapModel& M, const std::vector<int>& order, int cap, int max_v,
                             int beam_w, bool angle_aware, bool lower_physical,
                             const HwVirtCost* hw_cost) {
    if (beam_w <= 1) {
        return select_robust(M, order, cap, max_v, angle_aware, lower_physical, hw_cost);
    }
    const bool use_hw = (hw_cost != nullptr && hw_cost->enabled());
    const auto ghw = use_hw ? compute_gate_hw_metrics(M, hw_cost->profile)
                            : std::vector<GateHwMetrics>{};
    struct State {
        std::vector<int> V; // sorted
        int reg = 0;
        long area = 0;
        double ll = 0.0;
        double jc = 0.0;
        bool exact = true;
    };
    auto state_better = [&](const State& a, const State& b) {
        if (use_hw) {
            if (std::fabs(a.jc - b.jc) > 1e-12) return a.jc < b.jc;
            if (a.reg != b.reg) return a.reg < b.reg;
            if (a.area != b.area) return a.area < b.area;
            return a.ll < b.ll;
        }
        if (a.reg != b.reg) return a.reg < b.reg;
        if (angle_aware && std::fabs(a.ll - b.ll) > 1e-12 && (a.reg <= cap)) return a.ll < b.ll;
        if (a.area != b.area) return a.area < b.area;
        return a.ll < b.ll;
    };
    State init;
    {
        const Worst w0 = worst(M, {}, order, lower_physical);
        init.reg = w0.reg;
        init.area = w0.area;
        init.exact = w0.exact;
        if (use_hw) init.jc = eval_hw_cost(M, ghw, *hw_cost, cap, w0.reg, w0.area, 0.0, order);
    }
    if (init.reg <= cap || max_v <= 0) return {init.V, init.reg, init.exact};

    std::vector<State> front{init};
    State best_any = init;
    bool found_feas = false;
    State best_feas;

    for (int depth = 1; depth <= max_v && !front.empty(); ++depth) {
        std::map<std::vector<int>, State> next_map;
        for (const State& st : front) {
            std::vector<uint8_t> inV(M.t(), 0);
            for (int g : st.V) inV[g] = 1;
            for (int j : order) {
                if (inV[j]) continue;
                std::vector<int> V2 = st.V;
                V2.push_back(j);
                std::sort(V2.begin(), V2.end());
                if (next_map.count(V2)) continue;
                const auto rem2 = rest(order, V2);
                const Worst w2 = worst(M, V2, rem2, lower_physical);
                const double ll2 = st.ll + std::log(M.l1(j) * M.l1(j));
                const double jc2 = use_hw
                    ? eval_hw_cost(M, ghw, *hw_cost, cap, w2.reg, w2.area, ll2, rem2)
                    : 0.0;
                State ns{std::move(V2), w2.reg, w2.area, ll2, jc2, st.exact && w2.exact};
                if (state_better(ns, best_any)) best_any = ns;
                if (ns.reg <= cap) {
                    if (!found_feas || (use_hw ? state_better(ns, best_feas)
                                               : (ns.ll < best_feas.ll - 1e-12 ||
                                                  (std::fabs(ns.ll - best_feas.ll) <= 1e-12 &&
                                                   ns.area < best_feas.area)))) {
                        found_feas = true;
                        best_feas = ns;
                    }
                }
                next_map.emplace(ns.V, std::move(ns));
            }
        }
        if (found_feas) return {best_feas.V, best_feas.reg, best_feas.exact};
        front.clear();
        front.reserve(next_map.size());
        for (auto& kv : next_map) front.push_back(std::move(kv.second));
        std::sort(front.begin(), front.end(), state_better);
        if (static_cast<int>(front.size()) > beam_w) front.resize(static_cast<size_t>(beam_w));
    }
    return {best_any.V, best_any.reg, best_any.exact};
}

Selection select_identity(const CapModel& M, const std::vector<int>& order, int cap,
                          bool lower_physical) {
    Selection s;
    while (true) {
        const auto rem = rest(order, s.V);
        std::vector<std::vector<int>> mids;
        const auto p0 = M.has_multi_block()
            ? M.profiles_blocks(s.V, rem, {std::vector<uint8_t>(s.V.size(), 0)}, 0,
                                lower_physical ? &mids : nullptr)[0]
            : M.profiles(s.V, rem, {0u})[0];
        const int r0 = (M.has_multi_block() && lower_physical)
            ? register_of_hybrid(M, rem, p0, mids[0], true)
            : register_of(M, rem, p0);
        if (r0 <= cap) break;
        int bj = -1;
        std::pair<int, long> bk{0, 0};
        for (int j : order) {
            if (std::find(s.V.begin(), s.V.end(), j) != s.V.end()) continue;
            auto V2 = s.V;
            V2.push_back(j);
            const auto rem2 = rest(order, V2);
            std::vector<std::vector<int>> mids2;
            const auto p = M.has_multi_block()
                ? M.profiles_blocks(V2, rem2, {std::vector<uint8_t>(V2.size(), 0)}, 0,
                                    lower_physical ? &mids2 : nullptr)[0]
                : M.profiles(V2, rem2, {0u})[0];
            long a = 0;
            for (int x : p) a += x;
            const int r2 = (M.has_multi_block() && lower_physical)
                ? register_of_hybrid(M, rem2, p, mids2[0], true)
                : register_of(M, rem2, p);
            const std::pair<int, long> key{r2, a};
            if (bj < 0 || key < bk) { bj = j; bk = key; }
        }
        if (bj < 0) break;
        s.V.push_back(bj);
    }
    const Worst w = worst(M, s.V, rest(order, s.V), lower_physical);
    s.reg = w.reg;          // the TRUE worst register of this (non-robust) set
    s.exact = w.exact;
    return s;
}

// ---------- [Theorem thm:adaptive] adaptive decision tree & Bernstein/Bennett count ----------
int64_t adaptive_samples(double ew2, double w_max, double precision, double confidence,
                         bool use_bennett) {
    if (!(precision > 0.0) || !std::isfinite(precision))
        throw std::invalid_argument("precision must be finite and > 0");
    if (!(confidence > 0.0 && confidence < 1.0) || !std::isfinite(confidence))
        throw std::invalid_argument("confidence must be in (0, 1)");
    if (!(ew2 > 0.0) || !std::isfinite(ew2) || !(w_max >= 1.0) || !std::isfinite(w_max))
        throw std::invalid_argument("adaptive_samples: invalid ew2 or w_max");

    const double log_term = std::log(2.0 / (1.0 - confidence));
    const double b = w_max + 1.0;
    double raw = 0.0;
    if (!use_bennett) {
        // Theorem thm:adaptive(c) for p = (1 - E[xi])/2 (replacing eps by 2*eps):
        //   N >= (ew2 / (2 eps^2) + (w_max + 1) / (3 eps)) * ln(2 / (1 - conf))
        raw = (ew2 / (2.0 * precision * precision) + b / (3.0 * precision)) * log_term;
    } else {
        // Bennett's inequality (strictly tighter than Bernstein for all u > 0):
        //   Pr(|bar_xi - mu| >= 2 eps) <= 2 exp(-N * sigma^2 / b^2 * h(2 b eps / sigma^2))
        // where h(u) = (1 + u) ln(1 + u) - u.
        const double u = (2.0 * b * precision) / ew2;
        double hu = 0.0;
        if (u < 1e-4) {
            // Stable Taylor series: u^2/2 - u^3/6 + u^4/12 - u^5/20
            hu = u * u * (0.5 - u * (1.0 / 6.0 - u * (1.0 / 12.0 - u * 0.05)));
        } else {
            hu = (1.0 + u) * std::log1p(u) - u;
        }
        raw = (b * b / (ew2 * hu)) * log_term;
    }
    if (!std::isfinite(raw) || raw > static_cast<double>(HYBRID_MAX_SAMPLES))
        throw std::overflow_error("adaptive sample count exceeds HYBRID_MAX_SAMPLES (" +
                                  std::to_string(HYBRID_MAX_SAMPLES) + ")");
    const int64_t n = static_cast<int64_t>(std::ceil(raw));
    if (n > HYBRID_MAX_SAMPLES)
        throw std::overflow_error("adaptive sample count exceeds HYBRID_MAX_SAMPLES");
    return std::max<int64_t>(1, n);
}

namespace {

// Upper normal quantile z_{delta/2} = Phi^{-1}(1 - delta/2) with strict conservative
// IEEE-754 guarantee erfc(z / sqrt(2)) <= delta.
double normal_upper_quantile(double delta) {
    // Abramowitz & Stegun 26.2.23 initial guess for p = delta/2 in (0, 0.5)
    const double p = 0.5 * delta;
    const double t = std::sqrt(-2.0 * std::log(p));
    double z = t - (2.515517 + t * (0.802853 + t * 0.010328)) /
                       (1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308)));
    if (z < 0.0) z = 0.0;
    const double log_delta = std::log(delta);
    constexpr double SQRT_2_OVER_PI = 0.79788456080286535587989211986876;
    for (int it = 0; it < 6; ++it) {
        const double e = std::erfc(z * M_SQRT1_2);
        if (!(e > 0.0)) { z *= 0.99; continue; }
        const double h = std::log(e) - log_delta;
        const double dh = -(SQRT_2_OVER_PI * std::exp(-0.5 * z * z)) / e;
        if (!(dh < 0.0) || !std::isfinite(dh)) break;
        const double dz = h / dh;
        z -= dz;
        if (std::fabs(dz) <= 1e-14 * std::max(1.0, z)) break;
    }
    while (std::erfc(z * M_SQRT1_2) > delta)
        z = std::nextafter(z, std::numeric_limits<double>::infinity());
    return z;
}

template <typename GetBlockQP>
void finalize_tree_l1(AdaptiveTree& tree, GetBlockQP&& get_qp) {
    if (!tree.complete || tree.nodes.empty()) {
        tree.l1_total = 1.0;
        tree.l1_local = 0.0;
        return;
    }
    std::function<double(int)> dfs_l1 = [&](int id) -> double {
        AdaptiveNode& nd = tree.nodes[id];
        if (nd.gate < 0) {
            nd.sub_l1 = 1.0;
            return 1.0;
        }
        const BlockQP& bq = get_qp(nd.gate);
        double sum = 0.0;
        for (size_t ty = 0; ty < nd.children.size(); ++ty) {
            sum += bq.types[ty].mass * dfs_l1(nd.children[ty]);
        }
        nd.sub_l1 = sum;
        return sum;
    };
    tree.l1_total = dfs_l1(0);

    double loc = 0.0;
    std::function<void(int, double)> dfs_loc = [&](int id, double cur_c) {
        const AdaptiveNode& nd = tree.nodes[id];
        if (nd.gate < 0) {
            if (nd.leaf_reg == 0) loc += cur_c;
            return;
        }
        const BlockQP& bq = get_qp(nd.gate);
        for (size_t ty = 0; ty < nd.children.size(); ++ty) {
            dfs_loc(nd.children[ty], cur_c * bq.types[ty].mass);
        }
    };
    dfs_loc(0, 1.0);
    tree.l1_local = loc;
}

}  // namespace

int64_t binomial_zs_samples(double l1_norm, double precision, double confidence) {
    if (!(precision > 0.0) || !std::isfinite(precision))
        throw std::invalid_argument("precision must be finite and > 0");
    if (!(confidence > 0.0 && confidence < 1.0) || !std::isfinite(confidence))
        throw std::invalid_argument("confidence must be in (0, 1)");
    if (!(l1_norm > 0.0) || !std::isfinite(l1_norm))
        throw std::invalid_argument("binomial_zs_samples: invalid l1_norm");

    const double delta = 1.0 - confidence;
    const double z = normal_upper_quantile(delta);
    const double tau = precision / l1_norm;
    const double rt_n = (z + std::sqrt(z * z + 16.0 * tau)) / (4.0 * tau);
    const double raw = rt_n * rt_n;
    if (!std::isfinite(raw) || raw > static_cast<double>(HYBRID_MAX_SAMPLES))
        throw std::overflow_error("binomial_zs sample count exceeds HYBRID_MAX_SAMPLES (" +
                                  std::to_string(HYBRID_MAX_SAMPLES) + ")");
    const int64_t n = static_cast<int64_t>(std::ceil(raw));
    if (n > HYBRID_MAX_SAMPLES)
        throw std::overflow_error("binomial_zs sample count exceeds HYBRID_MAX_SAMPLES");
    return std::max<int64_t>(1, n);
}

AdaptiveTree select_adaptive(const CapModel& M, const std::vector<int>& order, int cap,
                             int max_depth, int max_leaves, bool excess_key,
                             bool angle_aware, bool lower_physical, const HwVirtCost* hw_cost) {
    AdaptiveTree tree;
    tree.complete = true;
    tree.ew2 = 0.0;
    tree.w_max = 1.0;
    const int dlim = std::min(max_depth, 48);
    const bool use_hw = (hw_cost != nullptr && hw_cost->enabled());
    const auto ghw = use_hw ? compute_gate_hw_metrics(M, hw_cost->profile)
                            : std::vector<GateHwMetrics>{};

    if (!M.has_multi_block()) {
        auto prof_stats = [&](const std::vector<int>& prof) -> std::pair<int, long> {
            const int r = register_of(prof);
            long a = 0;
            for (int x : prof) a += x;
            return {r, a};
        };
        std::map<std::vector<uint32_t>, std::tuple<int, int, int>> memo;

        std::function<int(std::vector<int>&, uint64_t, int, double, double)> build =
            [&](std::vector<int>& V, uint64_t b, int cur_reg, double cur_ew2, double cur_w) -> int {
            if (!tree.complete) return -1;
            const int id = static_cast<int>(tree.nodes.size());
            tree.nodes.push_back(AdaptiveNode{});
            const int depth = static_cast<int>(V.size());
            if (cur_reg <= cap || depth >= dlim || tree.leaves >= max_leaves) {
                tree.nodes[id].leaf_reg = cur_reg;
                ++tree.leaves;
                tree.max_depth = std::max(tree.max_depth, depth);
                tree.ew2 += cur_ew2;
                tree.w_max = std::max(tree.w_max, cur_w);
                tree.worst_reg = std::max(tree.worst_reg, cur_reg);
                if (cur_reg > cap) tree.complete = false;
                return id;
            }
            std::vector<uint32_t> mkey;
            mkey.reserve(static_cast<size_t>(depth));
            for (int d = 0; d < depth; ++d) {
                mkey.push_back((static_cast<uint32_t>(V[d]) << 1) | static_cast<uint32_t>((b >> d) & 1ULL));
            }
            std::sort(mkey.begin(), mkey.end());
            int best_j = -1, best_r0 = 0, best_r1 = 0;
            auto mit = memo.find(mkey);
            if (mit != memo.end()) {
                std::tie(best_j, best_r0, best_r1) = mit->second;
            } else {
                std::vector<uint8_t> inV(M.t(), 0);
                for (int g : V) inV[g] = 1;
                std::tuple<int, int, long, double> best_k{0, 0, 0, 0.0};
                std::tuple<int, double, int, long> best_ak{0, 0.0, 0, 0};
                std::tuple<double, int, long, double> best_hk{0.0, 0, 0, 0.0};
                std::vector<int> V2 = V;
                V2.push_back(0);
                const uint64_t b1 = b | (uint64_t(1) << depth);
                const double cur_ll = use_hw ? log_l1sq_of(M, V) : 0.0;
                for (int j : order) {
                    if (inV[j]) continue;
                    V2.back() = j;
                    const auto rem2 = rest(order, V2);
                    const auto P = M.profiles64(V2, rem2, {b, b1});
                    const auto [r0, a0] = prof_stats(P[0]);
                    const auto [r1, a1] = prof_stats(P[1]);
                    if (use_hw) {
                        const double f0 = M.f0(j), f1 = M.f1(j), l1sq = M.l1(j) * M.l1(j);
                        const double p0 = f0 / l1sq, p1 = f1 / l1sq;
                        const double ll2 = cur_ll + std::log(l1sq);
                        const double j0 = eval_hw_cost(M, ghw, *hw_cost, cap, r0, a0, ll2, rem2);
                        const double j1 = eval_hw_cost(M, ghw, *hw_cost, cap, r1, a1, ll2, rem2);
                        const std::tuple<double, int, long, double> hkey{
                            p0 * j0 + p1 * j1, std::max(r0, r1), a0 + a1, ll2};
                        if (best_j < 0 || hkey < best_hk) {
                            best_j = j; best_hk = hkey; best_r0 = r0; best_r1 = r1;
                        }
                    } else if (!angle_aware) {
                        const double tie = M.has_non_t() ? M.l1(j) : 0.0;
                        const std::tuple<int, int, long, double> key = excess_key
                            ? std::make_tuple(std::max(0, r0 - cap) + std::max(0, r1 - cap), std::max(r0, r1), a0 + a1, tie)
                            : std::make_tuple(std::max(r0, r1), r0 + r1, a0 + a1, tie);
                        if (best_j < 0 || key < best_k) {
                            best_j = j;
                            best_k = key;
                            best_r0 = r0;
                            best_r1 = r1;
                        }
                    } else {
                        const int ex0 = std::max(0, r0 - cap);
                        const int ex1 = std::max(0, r1 - cap);
                        const double f0 = M.f0(j), f1 = M.f1(j), l1sq = M.l1(j) * M.l1(j);
                        const double p0 = f0 / l1sq, p1 = f1 / l1sq;
                        const double cost = std::max(1e-12, std::log(l1sq));
                        const double exp_drop = static_cast<double>(cur_reg) - (p0 * r0 + p1 * r1);
                        int tier = 3;
                        double sc = cost * (1.0 + 1e-6 * (f0 * a0 + f1 * a1));
                        if (ex0 == 0 && ex1 == 0) {
                            tier = 0;
                            sc = l1sq;
                        } else if (ex0 == 0 || ex1 == 0) {
                            tier = 1;
                            sc = f0 * (1.0 + ex0) + f1 * (1.0 + ex1);
                        } else if (exp_drop > 1e-9) {
                            tier = 2;
                            sc = cost / exp_drop;
                        }
                        const std::tuple<int, double, int, long> akey{tier, sc, std::max(r0, r1), a0 + a1};
                        if (best_j < 0 || akey < best_ak) {
                            best_j = j;
                            best_ak = akey;
                            best_r0 = r0;
                            best_r1 = r1;
                        }
                    }
                }
                memo.emplace(std::move(mkey), std::make_tuple(best_j, best_r0, best_r1));
            }
            if (best_j < 0) {
                tree.nodes[id].leaf_reg = cur_reg;
                ++tree.leaves;
                tree.max_depth = std::max(tree.max_depth, depth);
                tree.ew2 += cur_ew2;
                tree.w_max = std::max(tree.w_max, cur_w);
                tree.worst_reg = std::max(tree.worst_reg, cur_reg);
                if (cur_reg > cap) tree.complete = false;
                return id;
            }
            const uint64_t b1 = b | (uint64_t(1) << depth);
            tree.nodes[id].gate = best_j;
            V.push_back(best_j);
            const int c0 = build(V, b, best_r0, cur_ew2 * M.f0(best_j), cur_w * M.l1(best_j));
            const int c1 = build(V, b1, best_r1, cur_ew2 * M.f1(best_j), cur_w * M.l1(best_j));
            V.pop_back();
            tree.nodes[id].child0 = c0;
            tree.nodes[id].child1 = c1;
            tree.nodes[id].children = {c0, c1};
            return id;
        };

        const int root_reg = M.t() ? register_of(M.plain_profile(order)) : 0;
        std::vector<int> V;
        build(V, 0ULL, root_reg, 1.0, 1.0);
        finalize_tree_l1(tree, [&](int g) -> const BlockQP& { return M.block_qp(g); });
        return tree;
    }

    // General multi-block adaptive decision tree (2 branches for T/Rz, 4 for CS/CSdg, 8 for CCZ)
    std::function<int(std::vector<int>&, std::vector<uint8_t>&, int, double, double)> build_mb =
        [&](std::vector<int>& V, std::vector<uint8_t>& pat, int cur_reg,
            double cur_ew2, double cur_w) -> int {
        if (!tree.complete) return -1;
        const int id = static_cast<int>(tree.nodes.size());
        tree.nodes.push_back(AdaptiveNode{});
        const int depth = static_cast<int>(V.size());
        if (cur_reg <= cap || depth >= dlim || tree.leaves >= max_leaves) {
            tree.nodes[id].leaf_reg = cur_reg;
            ++tree.leaves;
            tree.max_depth = std::max(tree.max_depth, depth);
            tree.ew2 += cur_ew2;
            tree.w_max = std::max(tree.w_max, cur_w);
            tree.worst_reg = std::max(tree.worst_reg, cur_reg);
            if (cur_reg > cap) tree.complete = false;
            return id;
        }
        std::vector<uint8_t> inV(M.t(), 0);
        for (int g : V) inV[g] = 1;
        int best_j = -1;
        std::vector<int> best_regs;
        std::tuple<int, double, int, long> best_ak{0, 0.0, 0, 0};
        std::tuple<int, int, long, double> best_k{0, 0, 0, 0.0};
        std::vector<int> V2 = V;
        V2.push_back(0);
        for (int j : order) {
            if (inV[j]) continue;
            V2.back() = j;
            const auto rem2 = rest(order, V2);
            const int nt = M.n_types(j);
            std::vector<std::vector<uint8_t>> cand_pats(nt, pat);
            for (int c = 0; c < nt; ++c) cand_pats[c].push_back(static_cast<uint8_t>(c));
            std::vector<std::vector<int>> mids;
            const auto P = M.profiles_blocks(V2, rem2, cand_pats, 0, lower_physical ? &mids : nullptr);
            std::vector<int> regs(nt, 0);
            int max_r = 0, sum_r = 0, sum_ex = 0, n_done = 0;
            long sum_a = 0;
            const double l1sq = M.l1(j) * M.l1(j);
            double exp_r = 0.0, exp_a = 0.0, w_ex = 0.0;
            for (int c = 0; c < nt; ++c) {
                regs[c] = lower_physical ? register_of_hybrid(M, rem2, P[c], mids[c], true)
                                         : register_of(M, rem2, P[c]);
                long ac = 0;
                for (int x : P[c]) ac += x;
                const int ex = std::max(0, regs[c] - cap);
                max_r = std::max(max_r, regs[c]);
                sum_r += regs[c];
                sum_ex += ex;
                sum_a += ac;
                if (ex == 0) ++n_done;
                const double fc = M.type_factor(j, c);
                exp_r += (fc / l1sq) * regs[c];
                exp_a += fc * static_cast<double>(ac);
                w_ex += fc * (1.0 + static_cast<double>(ex));
            }
            if (!angle_aware) {
                const std::tuple<int, int, long, double> key = excess_key
                    ? std::make_tuple(sum_ex, max_r, sum_a, M.l1(j))
                    : std::make_tuple(max_r, sum_r, sum_a, M.l1(j));
                if (best_j < 0 || key < best_k) {
                    best_j = j; best_k = key; best_regs = std::move(regs);
                }
            } else {
                const double cost = std::max(1e-12, std::log(l1sq));
                const double exp_drop = static_cast<double>(cur_reg) - exp_r;
                int tier = 3;
                double sc = cost * (1.0 + 1e-6 * exp_a);
                if (n_done == nt) {
                    tier = 0;
                    sc = l1sq;
                } else if (n_done > 0) {
                    tier = 1;
                    sc = w_ex;
                } else if (exp_drop > 1e-9) {
                    tier = 2;
                    sc = cost / exp_drop;
                }
                const std::tuple<int, double, int, long> akey{tier, sc, max_r, sum_a};
                if (best_j < 0 || akey < best_ak) {
                    best_j = j; best_ak = akey; best_regs = std::move(regs);
                }
            }
        }
        if (best_j < 0) {
            tree.nodes[id].leaf_reg = cur_reg;
            ++tree.leaves;
            tree.max_depth = std::max(tree.max_depth, depth);
            tree.ew2 += cur_ew2;
            tree.w_max = std::max(tree.w_max, cur_w);
            tree.worst_reg = std::max(tree.worst_reg, cur_reg);
            if (cur_reg > cap) tree.complete = false;
            return id;
        }
        tree.nodes[id].gate = best_j;
        const int nt = M.n_types(best_j);
        std::vector<int> ch(nt, -1);
        V.push_back(best_j);
        pat.push_back(0);
        for (int c = 0; c < nt; ++c) {
            pat.back() = static_cast<uint8_t>(c);
            ch[c] = build_mb(V, pat, best_regs[c],
                             cur_ew2 * M.type_factor(best_j, c), cur_w * M.l1(best_j));
        }
        V.pop_back();
        pat.pop_back();
        if (nt >= 2) { tree.nodes[id].child0 = ch[0]; tree.nodes[id].child1 = ch[1]; }
        tree.nodes[id].children = std::move(ch);
        return id;
    };

    std::vector<int> root_mid;
    const auto root_prof = M.t() ? M.plain_profile(order, lower_physical ? &root_mid : nullptr)
                                 : std::vector<int>{};
    const int root_reg = M.t() ? (lower_physical ? register_of_hybrid(M, order, root_prof, root_mid, true)
                                                 : register_of(M, order, root_prof))
                               : 0;
    std::vector<int> V;
    std::vector<uint8_t> pat;
    build_mb(V, pat, root_reg, 1.0, 1.0);
    finalize_tree_l1(tree, [&](int g) -> const BlockQP& { return M.block_qp(g); });
    return tree;
}

AdaptiveTree prune_static_tree(const CapModel& M, const std::vector<int>& order,
                               const std::vector<int>& V_rob, int cap,
                               bool lower_physical) {
    AdaptiveTree tree;
    tree.complete = true;
    tree.ew2 = 0.0;
    tree.w_max = 1.0;
    const int v_max = static_cast<int>(V_rob.size());

    if (!M.has_multi_block()) {
        // Precompute profile matrices for every prefix V_rob[0..d) once: O(v * 2^v) total
        std::vector<std::vector<int>> prefix_regs(v_max + 1);
        for (int d = 0; d <= v_max; ++d) {
            std::vector<int> Vp(V_rob.begin(), V_rob.begin() + d);
            std::vector<uint32_t> pats(1u << d);
            for (uint32_t b = 0; b < pats.size(); ++b) pats[b] = b;
            const auto P = M.profiles(Vp, rest(order, Vp), pats);
            prefix_regs[d].resize(pats.size());
            for (size_t i = 0; i < pats.size(); ++i) prefix_regs[d][i] = register_of(P[i]);
        }

        std::function<int(int, uint32_t, double, double)> build =
            [&](int d, uint32_t b, double cur_ew2, double cur_w) -> int {
            const int id = static_cast<int>(tree.nodes.size());
            tree.nodes.push_back(AdaptiveNode{});
            const int r = prefix_regs[d][b];
            if (r <= cap || d >= v_max) {
                tree.nodes[id].leaf_reg = r;
                ++tree.leaves;
                tree.max_depth = std::max(tree.max_depth, d);
                tree.ew2 += cur_ew2;
                tree.w_max = std::max(tree.w_max, cur_w);
                tree.worst_reg = std::max(tree.worst_reg, r);
                if (r > cap) tree.complete = false;
                return id;
            }
            const int g = V_rob[d];
            tree.nodes[id].gate = g;
            const int c0 = build(d + 1, b, cur_ew2 * M.f0(g), cur_w * M.l1(g));
            const int c1 = build(d + 1, b | (1u << d), cur_ew2 * M.f1(g), cur_w * M.l1(g));
            tree.nodes[id].child0 = c0;
            tree.nodes[id].child1 = c1;
            tree.nodes[id].children = {c0, c1};
            return id;
        };

        build(0, 0u, 1.0, 1.0);
        finalize_tree_l1(tree, [&](int g) -> const BlockQP& { return M.block_qp(g); });
        return tree;
    }

    // General multi-block pruning (on-demand evaluation stops early on easy branches)
    std::vector<std::vector<int>> rems(v_max + 1);
    for (int d = 0; d <= v_max; ++d) {
        std::vector<int> Vp(V_rob.begin(), V_rob.begin() + d);
        rems[d] = rest(order, Vp);
    }
    std::function<int(int, std::vector<uint8_t>&, double, double)> build_mb =
        [&](int d, std::vector<uint8_t>& pat, double cur_ew2, double cur_w) -> int {
        const int id = static_cast<int>(tree.nodes.size());
        tree.nodes.push_back(AdaptiveNode{});
        std::vector<int> Vp(V_rob.begin(), V_rob.begin() + d);
        std::vector<std::vector<int>> mids;
        const auto P = M.profiles_blocks(Vp, rems[d], {pat}, 0, lower_physical ? &mids : nullptr);
        const int r = lower_physical ? register_of_hybrid(M, rems[d], P[0], mids[0], true)
                                     : register_of(M, rems[d], P[0]);
        if (r <= cap || d >= v_max) {
            tree.nodes[id].leaf_reg = r;
            ++tree.leaves;
            tree.max_depth = std::max(tree.max_depth, d);
            tree.ew2 += cur_ew2;
            tree.w_max = std::max(tree.w_max, cur_w);
            tree.worst_reg = std::max(tree.worst_reg, r);
            if (r > cap) tree.complete = false;
            return id;
        }
        const int g = V_rob[d];
        const int nt = M.n_types(g);
        tree.nodes[id].gate = g;
        std::vector<int> ch(nt, -1);
        pat.push_back(0);
        for (int c = 0; c < nt; ++c) {
            pat.back() = static_cast<uint8_t>(c);
            ch[c] = build_mb(d + 1, pat, cur_ew2 * M.type_factor(g, c), cur_w * M.l1(g));
        }
        pat.pop_back();
        if (nt >= 2) { tree.nodes[id].child0 = ch[0]; tree.nodes[id].child1 = ch[1]; }
        tree.nodes[id].children = std::move(ch);
        return id;
    };
    std::vector<uint8_t> pat;
    build_mb(0, pat, 1.0, 1.0);
    finalize_tree_l1(tree, [&](int g) -> const BlockQP& { return M.block_qp(g); });
    return tree;
}

// ---------------------------------------------------------------- driver
namespace {

// ---- forced order: brainstorm resynth.py (pinned) ported.  Each remaining T gate becomes
// "basis change + CNOT fan-in, T or T†, undo" in the order pi \ V, followed by an identity pair
// h w; h w (the T-count optimizer would otherwise move T gates and undo the order), then the
// Clifford part of the sample, then the readouts.  Same output law: only commuting rotations
// are exchanged (valid inherited order).  Checked here: same signed axes and readouts.
struct Op { char g; int a; int b = -1; int c = -1; double angle = 0.0; };
// g in: 'h', 's', 'c' (cx a,b), 't', 'd' (tdg), 'r' (rz), '2' (cs a,b), '3' (csdg a,b), 'z' (ccz a,b,c)
struct SPauli { Bits x, z; int r = 0; };      // i^r X^x Z^z

SPauli smul(const SPauli& P, const SPauli& Q) {
    SPauli R{P.x, P.z, 0};
    R.x.x(Q.x);
    R.z.x(Q.z);
    int c = 0;
    for (size_t k = 0; k < P.z.w.size(); ++k) c += __builtin_popcountll(P.z.w[k] & Q.x.w[k]);
    R.r = (P.r + Q.r + 2 * c) % 4;
    return R;
}

void sp_conj_fwd(SPauli& P, const Op& op) {   // P -> U_op P U_op^dag
    if (op.g == 'h') {
        const bool xa = P.x.get(op.a), za = P.z.get(op.a);
        if (xa && za) P.r = (P.r + 2) & 3;
        if (xa != za) { P.x.flip(op.a); P.z.flip(op.a); }
    } else if (op.g == 's') {
        if (P.x.get(op.a)) { P.r = (P.r + 1) & 3; P.z.flip(op.a); }
    } else if (op.g == 'c') {
        if (P.x.get(op.a)) P.x.flip(op.b);
        if (P.z.get(op.b)) P.z.flip(op.a);
    }
}

bool is_magic_op(char g) { return g == 't' || g == 'd' || g == 'r' || g == '2' || g == '3' || g == 'z'; }

struct SBlock {
    char kind = 't';
    double angle = 0.0;
    std::vector<SPauli> axes;  // length 1 (t/d/r), 2 (cs/csdg), or 3 (ccz)
};

struct SFrame {
    std::vector<SBlock> blocks;
    std::vector<SPauli> outs;
};

SFrame signed_frame(int n, const std::vector<Op>& ops) {
    std::vector<SPauli> IX(n), IZ(n);
    for (int q = 0; q < n; ++q) {
        IX[q] = {Bits(n), Bits(n), 0}; IX[q].x.set(q);
        IZ[q] = {Bits(n), Bits(n), 0}; IZ[q].z.set(q);
    }
    SFrame F;
    for (const auto& op : ops) {
        if (op.g == 'h') std::swap(IX[op.a], IZ[op.a]);
        else if (op.g == 's') {                 // S† X S = -Y = i^3 X Z
            SPauli P = smul(IX[op.a], IZ[op.a]);
            P.r = (P.r + 3) % 4;
            IX[op.a] = P;
        } else if (op.g == 'c') {
            IX[op.a] = smul(IX[op.a], IX[op.b]);
            IZ[op.b] = smul(IZ[op.a], IZ[op.b]);
        } else if (op.g == 't' || op.g == 'd' || op.g == 'r') {
            F.blocks.push_back({op.g, op.angle, {IZ[op.a]}});
        } else if (op.g == '2' || op.g == '3') {
            F.blocks.push_back({op.g, 0.0, {IZ[op.a], IZ[op.b]}});
        } else if (op.g == 'z') {
            F.blocks.push_back({op.g, 0.0, {IZ[op.a], IZ[op.b], IZ[op.c]}});
        }
    }
    F.outs = IZ;
    return F;
}

std::vector<Op> rotation_block(int n, const SPauli& A, char kind, double angle) {
    std::vector<int> supp;
    for (int q = 0; q < n; ++q) if (A.x.get(q) || A.z.get(q)) supp.push_back(q);
    if (supp.empty()) throw std::logic_error("--cap resynth: identity axis");
    std::vector<Op> pre;
    for (int q : supp)
        if (A.x.get(q)) {
            if (A.z.get(q)) pre.push_back({'s', q, -1, -1, 0.0});
            pre.push_back({'h', q, -1, -1, 0.0});
        }
    const int w = supp[0];
    for (size_t i = 1; i < supp.size(); ++i) pre.push_back({'c', supp[i], w, -1, 0.0});
    auto probe = pre;
    probe.push_back({'t', w, -1, -1, CAP_PI / 4.0});
    const SPauli B = signed_frame(n, probe).blocks.at(0).axes.at(0);
    if (!(B.x == A.x && B.z == A.z)) throw std::logic_error("--cap resynth: rotation block axis");
    const int flip = ((B.r - A.r) % 4 + 4) % 4;
    if (flip != 0 && flip != 2) throw std::logic_error("--cap resynth: non-Hermitian axis");
    std::vector<Op> out = pre;
    if (kind == 'r') {
        out.push_back({'r', w, -1, -1, flip == 0 ? angle : -angle});
    } else {
        const char k = flip == 0 ? kind : (kind == 't' ? 'd' : 't');
        out.push_back({k, w, -1, -1, k == 't' ? CAP_PI / 4.0 : -CAP_PI / 4.0});
    }
    for (auto it = pre.rbegin(); it != pre.rend(); ++it) {
        if (it->g == 's') for (int r = 0; r < 3; ++r) out.push_back(*it);
        else out.push_back(*it);
    }
    return out;
}

// Simultaneous Clifford diagonalization of k in {2, 3} commuting independent Hermitian axes
// A_0..A_{k-1} to (+Z_{w_0}, ..., +Z_{w_{k-1}}), followed by either native CS/CSdg/CCZ or
// its exact ancilla-free diagonal 3-T / 7-T expansion (when lower = true), and uncomputation.
std::vector<Op> multi_block_resynth(int n, const SBlock& blk, std::vector<int>& wires_out,
                                    bool lower = false) {
    const int k = static_cast<int>(blk.axes.size());
    std::vector<SPauli> cur = blk.axes;
    std::vector<Op> pre;
    auto push_pre = [&](const Op& op) {
        pre.push_back(op);
        for (int u = 0; u < k; ++u) sp_conj_fwd(cur[u], op);
    };
    std::vector<uint8_t> locked(n, 0);
    wires_out.clear();
    wires_out.reserve(k);
    for (int u = 0; u < k; ++u) {
        std::vector<int> supp;
        for (int q = 0; q < n; ++q)
            if (!locked[q] && (cur[u].x.get(q) || cur[u].z.get(q))) supp.push_back(q);
        if (supp.empty()) throw std::logic_error("--cap resynth: dependent multi-block axes");
        const int wu = supp[0];
        for (int q : supp) {
            if (cur[u].x.get(q)) {
                if (cur[u].z.get(q)) push_pre({'s', q, -1, -1, 0.0});
                push_pre({'h', q, -1, -1, 0.0});
            }
        }
        for (size_t i = 1; i < supp.size(); ++i) push_pre({'c', supp[i], wu, -1, 0.0});
        // Clear any residual Z on already-locked wires w[0..u-1] without touching +Z_{w[j]}
        for (int j = 0; j < u; ++j) {
            const int wj = wires_out[j];
            if (cur[u].z.get(wj)) push_pre({'c', wj, wu, -1, 0.0});
        }
        if ((cur[u].r & 1) != 0 || cur[u].x.any() || cur[u].z.popcount() != 1 || !cur[u].z.get(wu))
            throw std::logic_error("--cap resynth: multi-block diagonalization failed");
        if (cur[u].r == 2) {
            // Apply X_{wu} = H S S H to flip -Z_{wu} -> +Z_{wu} (untouching locked wires)
            push_pre({'h', wu, -1, -1, 0.0});
            push_pre({'s', wu, -1, -1, 0.0});
            push_pre({'s', wu, -1, -1, 0.0});
            push_pre({'h', wu, -1, -1, 0.0});
        }
        locked[wu] = 1;
        wires_out.push_back(wu);
    }
    std::vector<Op> out = pre;
    if (!lower) {
        if (k == 2) out.push_back({blk.kind, wires_out[0], wires_out[1], -1, 0.0});
        else out.push_back({'z', wires_out[0], wires_out[1], wires_out[2], 0.0});
    } else if (k == 2) {
        // Exact ancilla-free diagonal 3-T expansion of CS / CSdg:
        //   CS(w0,w1)   = T(w0) T(w1) CX(w0,w1) T†(w1) CX(w0,w1)
        //   CSdg(w0,w1) = T†(w0) T†(w1) CX(w0,w1) T(w1) CX(w0,w1)
        const int w0 = wires_out[0], w1 = wires_out[1];
        const char k1 = (blk.kind == '2') ? 't' : 'd';
        const char k2 = (blk.kind == '2') ? 'd' : 't';
        const double a1 = (k1 == 't') ? CAP_PI / 4.0 : -CAP_PI / 4.0;
        const double a2 = (k2 == 't') ? CAP_PI / 4.0 : -CAP_PI / 4.0;
        out.push_back({k1, w0, -1, -1, a1});
        out.push_back({k1, w1, -1, -1, a1});
        out.push_back({'c', w0, w1, -1, 0.0});
        out.push_back({k2, w1, -1, -1, a2});
        out.push_back({'c', w0, w1, -1, 0.0});
    } else {
        // Exact ancilla-free diagonal 7-T expansion of CCZ(w0,w1,w2):
        //   T on Z0, Z1, Z2, Z0Z1Z2; T† on Z0Z1, Z0Z2, Z1Z2.
        const int w0 = wires_out[0], w1 = wires_out[1], w2 = wires_out[2];
        out.push_back({'t', w0, -1, -1,  CAP_PI / 4.0});
        out.push_back({'t', w1, -1, -1,  CAP_PI / 4.0});
        out.push_back({'t', w2, -1, -1,  CAP_PI / 4.0});
        out.push_back({'c', w0, w1, -1,  0.0});
        out.push_back({'d', w1, -1, -1, -CAP_PI / 4.0});
        out.push_back({'c', w0, w1, -1,  0.0});
        out.push_back({'c', w0, w2, -1,  0.0});
        out.push_back({'d', w2, -1, -1, -CAP_PI / 4.0});
        out.push_back({'c', w0, w2, -1,  0.0});
        out.push_back({'c', w1, w2, -1,  0.0});
        out.push_back({'d', w2, -1, -1, -CAP_PI / 4.0});
        out.push_back({'c', w0, w2, -1,  0.0});
        out.push_back({'t', w2, -1, -1,  CAP_PI / 4.0});
        out.push_back({'c', w0, w2, -1,  0.0});
        out.push_back({'c', w1, w2, -1,  0.0});
    }
    for (auto it = pre.rbegin(); it != pre.rend(); ++it) {
        if (it->g == 's') for (int r = 0; r < 3; ++r) out.push_back(*it);
        else out.push_back(*it);
    }
    return out;
}

// ops of a sample (magic blocks numbered in order of appearance); order = new order of its magic blocks.
// lower_mask (optional, length order.size()): if true for a k>=2 block, emits its exact diagonal 3-T/7-T form.
std::vector<Op> resynth_pinned(int n, const std::vector<Op>& ops, const std::vector<int>& order,
                               const std::vector<uint8_t>& lower_mask = {}) {
    const SFrame F = signed_frame(n, ops);
    std::vector<Op> out;
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const SBlock& sb = F.blocks.at(order[oi]);
        if (sb.axes.size() == 1) {
            const auto blk = rotation_block(n, sb.axes[0], sb.kind, sb.angle);
            out.insert(out.end(), blk.begin(), blk.end());
            int w = -1;
            for (const auto& op : blk) if (is_magic_op(op.g)) w = op.a;
            out.push_back({'h', w, -1, -1, 0.0});
            out.push_back({'h', w, -1, -1, 0.0});
        } else {
            const bool low = (oi < lower_mask.size() && lower_mask[oi] != 0);
            std::vector<int> ws;
            const auto blk = multi_block_resynth(n, sb, ws, low);
            out.insert(out.end(), blk.begin(), blk.end());
            for (int w : ws) {
                out.push_back({'h', w, -1, -1, 0.0});
                out.push_back({'h', w, -1, -1, 0.0});
            }
        }
    }
    for (const auto& op : ops) if (!is_magic_op(op.g)) out.push_back(op);
    // self-check: exact same signed blocks (or exact lowered T/T† phase-polynomial axes) and exact same readouts
    const SFrame G = signed_frame(n, out);
    auto check_t_axis = [](const SPauli& exp_ax, char exp_kind, const SBlock& GB) {
        if (GB.axes.size() != 1) throw std::logic_error("--cap resynth: lowered block arity");
        const SPauli& B = GB.axes[0];
        const bool same_ax = (exp_ax.x == B.x && exp_ax.z == B.z);
        const bool same = same_ax && (
            (exp_ax.r == B.r && exp_kind == GB.kind) ||
            (((exp_ax.r - B.r) % 4 + 4) % 4 == 2 && exp_kind != GB.kind));
        if (!same) throw std::logic_error("--cap resynth: lowered T axis/sign mismatch");
    };
    size_t gi = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        const SBlock& FB = F.blocks[order[i]];
        const bool low = (FB.axes.size() >= 2 && i < lower_mask.size() && lower_mask[i] != 0);
        if (!low) {
            if (gi >= G.blocks.size()) throw std::logic_error("--cap resynth: block count");
            const SBlock& GB = G.blocks[gi++];
            if (FB.axes.size() != GB.axes.size()) throw std::logic_error("--cap resynth: block arity");
            if (FB.axes.size() == 1) {
                const SPauli& A = FB.axes[0];
                const SPauli& B = GB.axes[0];
                const bool same_axis = A.x == B.x && A.z == B.z;
                bool same = false;
                if (same_axis) {
                    if (FB.kind == 'r') {
                        const int df = ((A.r - B.r) % 4 + 4) % 4;
                        if (df == 0) same = std::fabs(wrap_angle_diff(FB.angle, GB.angle)) < 1e-9;
                        else if (df == 2) same = std::fabs(wrap_angle_diff(-FB.angle, GB.angle)) < 1e-9;
                    } else {
                        same = (A.r == B.r && FB.kind == GB.kind) ||
                               (((A.r - B.r) % 4 + 4) % 4 == 2 && FB.kind != GB.kind);
                    }
                }
                if (!same) throw std::logic_error("--cap resynth: rotation " + std::to_string(i) + " changed");
            } else {
                if (FB.kind != GB.kind) throw std::logic_error("--cap resynth: multi-block kind changed");
                for (size_t u = 0; u < FB.axes.size(); ++u) {
                    if (!(FB.axes[u].x == GB.axes[u].x && FB.axes[u].z == GB.axes[u].z &&
                          FB.axes[u].r == GB.axes[u].r))
                        throw std::logic_error("--cap resynth: multi-block axis " + std::to_string(i) + " changed");
                }
            }
        } else if (FB.axes.size() == 2) {
            if (gi + 3 > G.blocks.size()) throw std::logic_error("--cap resynth: lowered CS count");
            const char k1 = (FB.kind == '2') ? 't' : 'd';
            const char k2 = (FB.kind == '2') ? 'd' : 't';
            check_t_axis(FB.axes[0], k1, G.blocks[gi++]);
            check_t_axis(FB.axes[1], k1, G.blocks[gi++]);
            check_t_axis(smul(FB.axes[0], FB.axes[1]), k2, G.blocks[gi++]);
        } else {
            if (gi + 7 > G.blocks.size()) throw std::logic_error("--cap resynth: lowered CCZ count");
            const SPauli a01 = smul(FB.axes[0], FB.axes[1]);
            const SPauli a02 = smul(FB.axes[0], FB.axes[2]);
            const SPauli a12 = smul(FB.axes[1], FB.axes[2]);
            const SPauli a012 = smul(a01, FB.axes[2]);
            check_t_axis(FB.axes[0], 't', G.blocks[gi++]);
            check_t_axis(FB.axes[1], 't', G.blocks[gi++]);
            check_t_axis(FB.axes[2], 't', G.blocks[gi++]);
            check_t_axis(a01,        'd', G.blocks[gi++]);
            check_t_axis(a02,        'd', G.blocks[gi++]);
            check_t_axis(a12,        'd', G.blocks[gi++]);
            check_t_axis(a012,       't', G.blocks[gi++]);
        }
    }
    if (gi != G.blocks.size()) throw std::logic_error("--cap resynth: trailing block count");
    for (int q = 0; q < n; ++q)
        if (!(F.outs[q].x == G.outs[q].x && F.outs[q].z == G.outs[q].z && F.outs[q].r == G.outs[q].r))
            throw std::logic_error("--cap resynth: readout changed");
    return out;
}

Op parse_op(const std::string& line) {
    const auto qs = qubits_of(line);
    if (sw(line, "h ")) return {'h', qs.at(0), -1, -1, 0.0};
    if (sw(line, "s ")) return {'s', qs.at(0), -1, -1, 0.0};
    if (sw(line, "cx ")) return {'c', qs.at(0), qs.at(1), -1, 0.0};
    if (sw(line, "tdg ")) return {'d', qs.at(0), -1, -1, -CAP_PI / 4.0};
    if (sw(line, "t ")) return {'t', qs.at(0), -1, -1, CAP_PI / 4.0};
    if (sw(line, "rz(")) return {'r', qs.at(0), -1, -1, parse_rz_angle(line)};
    if (sw(line, "cs ")) return {'2', qs.at(0), qs.at(1), -1, 0.0};
    if (sw(line, "csdg ")) return {'3', qs.at(0), qs.at(1), -1, 0.0};
    if (sw(line, "ccz ")) return {'z', qs.at(0), qs.at(1), qs.at(2), 0.0};
    throw std::runtime_error("--cap: unexpected gate line: " + line);
}

std::string op_line(const Op& op) {
    const std::string a = "q_stab[" + std::to_string(op.a) + "]";
    switch (op.g) {
        case 'h': return "h " + a + ";\n";
        case 's': return "s " + a + ";\n";
        case 'c': return "cx " + a + ",q_stab[" + std::to_string(op.b) + "];\n";
        case 't': return "t " + a + ";\n";
        case 'd': return "tdg " + a + ";\n";
        case '2': return "cs " + a + ",q_stab[" + std::to_string(op.b) + "];\n";
        case '3': return "csdg " + a + ",q_stab[" + std::to_string(op.b) + "];\n";
        case 'z': return "ccz " + a + ",q_stab[" + std::to_string(op.b) + "],q_stab[" +
                         std::to_string(op.c) + "];\n";
        default: {
            double r = std::fmod(op.angle, 2.0 * CAP_PI);
            if (r < 0.0) r += 2.0 * CAP_PI;
            char buf[64];
            std::snprintf(buf, sizeof buf, "%.17g", r);
            return "rz(" + std::string(buf) + ") " + a + ";\n";
        }
    }
}

// Exact single-Pauli backward propagation of Z_{readout} through a pure Clifford Op list
// (only 'h', 's', 'c' gates) on |0^n>.  Returns:
//   0 or 1  if C^dagger Z_{readout} C = (-1)^bit Z^z (deterministic outcome)
//   -1      if C^dagger Z_{readout} C has any X component (uniform 50/50 outcome).
int eval_clifford_readout_ops(int n, const std::vector<Op>& ops, int readout) {
    std::vector<uint8_t> x(n, 0), z(n, 0);
    z[readout] = 1;
    uint8_t sign = 0;
    for (int i = static_cast<int>(ops.size()) - 1; i >= 0; --i) {
        const Op& op = ops[i];
        if (op.g == 'h') {
            if (x[op.a] & z[op.a]) sign ^= 1;
            std::swap(x[op.a], z[op.a]);
        } else if (op.g == 's') {
            if (x[op.a]) {
                if (!z[op.a]) sign ^= 1;
                z[op.a] ^= 1;
            }
        } else if (op.g == 'c') {
            const uint8_t xa = x[op.a], za = z[op.a], xb = x[op.b], zb = z[op.b];
            sign ^= static_cast<uint8_t>(xa & zb & (xb ^ za ^ 1));
            x[op.b] ^= xa;
            z[op.a] ^= zb;
        }
    }
    for (int q = 0; q < n; ++q) {
        if (x[q]) return -1;
    }
    return static_cast<int>(sign);
}

// Emit the unitary diagonal Clifford for a virtualized BlockTerm onto wires qs[0..k-1]
void emit_block_term(std::vector<Op>& ops, const BlockTerm& tm, const int* qs, int k) {
    static constexpr int EDGES3[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int u = 0; u < k; ++u) {
        const int reps = (((tm.a_mask >> u) & 1) ? 2 : 0) + (((tm.b_mask >> u) & 1) ? 1 : 0);
        for (int r = 0; r < (reps & 3); ++r) ops.push_back({'s', qs[u], -1, -1, 0.0});
    }
    const int n_edges = (k == 3) ? 3 : ((k == 2) ? 1 : 0);
    for (int ei = 0; ei < n_edges; ++ei) {
        if ((tm.c_mask >> ei) & 1) {
            const int qa = qs[EDGES3[ei][0]], qb = qs[EDGES3[ei][1]];
            ops.push_back({'h', qb, -1, -1, 0.0});
            ops.push_back({'c', qa, qb, -1, 0.0});
            ops.push_back({'h', qb, -1, -1, 0.0});
        }
    }
}

// Exact rank-closure all-free deletion for diagonal blocks (T, T†, rz, CS, CS†, CCZ) with the true readout.
// A block is deleted iff ALL of its axes lie in the free closure (unitary deletion, preserves law exactly).
std::vector<std::string> delete_free_blocks(const std::vector<std::string>& lines, int q_count,
                                            int* n_deleted) {
    std::vector<Pauli> IX(q_count), IZ(q_count);
    for (int q = 0; q < q_count; ++q) {
        IX[q] = {Bits(q_count), Bits(q_count)};
        IZ[q] = {Bits(q_count), Bits(q_count)};
        IX[q].x.set(q);
        IZ[q].z.set(q);
    }
    struct Blk { std::vector<Pauli> axes; int line_idx; };
    std::vector<Blk> blks;
    int readout = -1;
    for (int li = 0; li < static_cast<int>(lines.size()); ++li) {
        const std::string& line = lines[li];
        if (sw(line, "OPENQASM") || sw(line, "include") || sw(line, "qreg") || sw(line, "creg") ||
            sw(line, "barrier") || line.empty() || line == "\n")
            continue;
        const auto qs = qubits_of(line);
        if (sw(line, "measure ")) { readout = qs.at(0); continue; }
        if (sw(line, "h ")) std::swap(IX[qs.at(0)], IZ[qs.at(0)]);
        else if (sw(line, "s ")) xor_pauli(IX[qs.at(0)], IZ[qs.at(0)]);
        else if (sw(line, "cx ")) {
            const int a = qs.at(0), b = qs.at(1);
            xor_pauli(IX[a], IX[b]);
            xor_pauli(IZ[b], IZ[a]);
        } else if (sw(line, "t ") || sw(line, "tdg ") || sw(line, "rz(")) {
            blks.push_back({{IZ[qs.at(0)]}, li});
        } else if (sw(line, "cs ") || sw(line, "csdg ")) {
            blks.push_back({{IZ[qs.at(0)], IZ[qs.at(1)]}, li});
        } else if (sw(line, "ccz ")) {
            blks.push_back({{IZ[qs.at(0)], IZ[qs.at(1)], IZ[qs.at(2)]}, li});
        }
    }
    if (readout < 0 || blks.empty()) { *n_deleted = 0; return lines; }
    const Pauli out_ax = IZ[readout];

    std::vector<int> alive(blks.size());
    for (size_t i = 0; i < alive.size(); ++i) alive[i] = static_cast<int>(i);
    while (!alive.empty()) {
        std::vector<const Pauli*> rdata;
        std::vector<int> blk_start(alive.size() + 1, 0);
        for (size_t bi = 0; bi < alive.size(); ++bi) {
            for (const auto& ax : blks[alive[bi]].axes) rdata.push_back(&ax);
            blk_start[bi + 1] = static_cast<int>(rdata.size());
        }
        rdata.push_back(&out_ax);
        const int nr = static_cast<int>(rdata.size());

        std::vector<Bits> ech(nr);
        std::vector<uint8_t> has_p(nr, 0);
        for (int q = 0; q < q_count; ++q) {
            Bits col(nr);
            for (int i = 0; i < nr; ++i)
                if (rdata[i]->x.get(q)) col.set(i);
            while (col.any()) {
                const int p = col.top();
                if (!has_p[p]) { ech[p] = std::move(col); has_p[p] = 1; break; }
                col.x(ech[p]);
            }
        }
        std::vector<int> next_alive;
        next_alive.reserve(alive.size());
        bool any_freed = false;
        for (size_t bi = 0; bi < alive.size(); ++bi) {
            bool all_free = true;
            for (int ai = blk_start[bi]; ai < blk_start[bi + 1]; ++ai) {
                const Pauli& ak = *rdata[ai];
                Bits col(nr);
                // Axes of strictly later blocks + true readout
                for (int i = blk_start[bi + 1]; i < nr; ++i)
                    if (sp(*rdata[i], ak)) col.set(i);
                while (col.any()) {
                    const int p = col.top();
                    if (!has_p[p]) break;
                    col.x(ech[p]);
                }
                if (col.any()) { all_free = false; break; }
            }
            if (all_free) any_freed = true;
            else next_alive.push_back(alive[bi]);
        }
        if (!any_freed) break;
        alive = std::move(next_alive);
    }
    std::vector<uint8_t> keep_blk(blks.size(), 0);
    for (int idx : alive) keep_blk[idx] = 1;
    std::set<int> drop_lines;
    for (size_t k = 0; k < blks.size(); ++k)
        if (!keep_blk[k]) drop_lines.insert(blks[k].line_idx);
    *n_deleted = static_cast<int>(drop_lines.size());
    std::vector<std::string> kept;
    kept.reserve(lines.size() - drop_lines.size());
    for (int li = 0; li < static_cast<int>(lines.size()); ++li)
        if (!drop_lines.count(li)) kept.push_back(lines[li]);
    return kept;
}


// free T/T† gadgets deleted with the true readout (as QuCircT2 --free-gadgets)
std::vector<std::string> delete_free(const std::vector<std::string>& lines, int q_count, int t_count,
                                     int* n_deleted) {
    MsiResult probe{};
    probe.q_count = q_count;
    probe.t_count = t_count;
    int k = 0;
    for (const auto& line : lines) {
        if (sw(line, "t ") || sw(line, "tdg ")) {
            const std::string ks = std::to_string(k);
            const int q = qubits_of(line).at(0);
            probe.circuit_list.push_back("cx q_stab[" + std::to_string(q) + "],q_magic[" + ks + "];\n");
            probe.circuit_list.push_back("measure q_magic[" + ks + "] -> c_magic[" + ks + "];\n");
            probe.magic_blocks.push_back({sw(line, "t ") ? GadgetKind::T : GadgetKind::Tdg, k, 1});
            if (sw(line, "tdg ")) probe.tdg_indices.push_back(k);
            ++k;
        } else {
            probe.circuit_list.push_back(line);
        }
    }
    probe.n_t = k;
    std::vector<int> removed;
    if (k > 0) remove_free_gadgets(probe, &removed);
    std::vector<char> gone(k, 0);
    for (int g : removed) gone[g] = 1;
    std::vector<std::string> kept;
    int j = 0;
    for (const auto& line : lines) {
        if (sw(line, "t ") || sw(line, "tdg "))
            if (gone[j++]) continue;
        kept.push_back(line);
    }
    *n_deleted = static_cast<int>(removed.size());
    return kept;
}

// ---------- [C10] Partial free-subgroup reduction + branch-tableau bound for --cap ----------

struct BlkClosureInfo {
    int op_idx = -1;
    char kind = 0;         // 't','d','r','2','3','z'
    int k = 1;
    int qs[3] = {-1, -1, -1};
    double angle = 0.0;
    std::vector<Pauli> axes;
    int cls = 0;           // 0 = unreduced, 1 = Clifford-reduced, 2 = Pauli-reduced, 3 = deleted
    std::vector<uint8_t> gensF;
    std::vector<Pauli> eff;
};

struct BlockClosureResult {
    std::vector<BlkClosureInfo> blks;
    std::vector<Pauli> IZ_end;   // final computational-basis Z_0..Z_{n-1} in rotation frame
    std::vector<int> U;          // indices into blks with cls == 0
    int n_deleted = 0;
    int n_reduced = 0;
};

int rank_masks_u8(const std::vector<uint8_t>& ms, std::vector<uint8_t>* gens_out = nullptr) {
    uint8_t ech[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (gens_out) gens_out->clear();
    int rk = 0;
    for (uint8_t m : ms) {
        uint8_t v = m;
        while (v) {
            int p = 31 - __builtin_clz(static_cast<unsigned>(v));
            if (ech[p]) v ^= ech[p];
            else {
                ech[p] = v;
                ++rk;
                if (gens_out) gens_out->push_back(m);
                break;
            }
        }
    }
    return rk;
}

// Exact iterated block-level free-subgroup closure (Theorem thm:reduce + Prop prop:restrict-cp)
// on individual diagonal blocks (t, tdg, rz, cs, csdg, ccz) with the true single readout.
// No T-group merging; exact unsigned Pauli arithmetic for arbitrary qubit count n.
BlockClosureResult analyze_block_closure(int n, const std::vector<Op>& ops, int readout) {
    BlockClosureResult res;
    std::vector<Pauli> IX(n), IZ(n);
    for (int q = 0; q < n; ++q) {
        IX[q] = {Bits(n), Bits(n)};
        IZ[q] = {Bits(n), Bits(n)};
        IX[q].x.set(q);
        IZ[q].z.set(q);
    }
    for (int oi = 0; oi < static_cast<int>(ops.size()); ++oi) {
        const Op& op = ops[oi];
        if (op.g == 'h') std::swap(IX[op.a], IZ[op.a]);
        else if (op.g == 's') xor_pauli(IX[op.a], IZ[op.a]);
        else if (op.g == 'c') {
            xor_pauli(IX[op.a], IX[op.b]);
            xor_pauli(IZ[op.b], IZ[op.a]);
        } else if (is_magic_op(op.g)) {
            BlkClosureInfo bi;
            bi.op_idx = oi;
            bi.kind = op.g;
            bi.angle = op.angle;
            bi.qs[0] = op.a;
            bi.qs[1] = op.b;
            bi.qs[2] = op.c;
            if (op.g == '2' || op.g == '3') bi.k = 2;
            else if (op.g == 'z') bi.k = 3;
            else bi.k = 1;
            bi.axes.reserve(bi.k);
            for (int w = 0; w < bi.k; ++w) bi.axes.push_back(IZ[bi.qs[w]]);
            bi.eff = bi.axes;
            res.blks.push_back(std::move(bi));
        }
    }
    res.IZ_end = std::move(IZ);
    if (readout < 0 || readout >= n || res.blks.empty()) return res;
    const Pauli& out_ax = res.IZ_end[readout];
    const int M = static_cast<int>(res.blks.size());

    auto free_sub = [&](int j) -> std::vector<uint8_t> {
        const auto& axes = res.blks[j].axes;
        const int k = res.blks[j].k;
        std::vector<Bits> piv_v(n);
        std::vector<uint8_t> piv_r(n, 0);
        std::vector<uint8_t> has_p(n, 0);
        std::vector<uint8_t> cons;
        auto add = [&](const Pauli& Y, uint8_t rhs) {
            Bits v = Y.x;
            while (v.any()) {
                const int p = v.top();
                if (!has_p[p]) {
                    piv_v[p] = std::move(v);
                    piv_r[p] = rhs;
                    has_p[p] = 1;
                    return;
                }
                v.x(piv_v[p]);
                rhs ^= piv_r[p];
            }
            if (rhs) cons.push_back(rhs);
        };
        auto rhs_of = [&](const Pauli& Y) -> uint8_t {
            uint8_t m = 0;
            for (int w = 0; w < k; ++w)
                if (sp(axes[w], Y)) m |= static_cast<uint8_t>(1u << w);
            return m;
        };
        for (int i = 0; i < j; ++i)
            for (const auto& Y : res.blks[i].eff) add(Y, 0);
        for (const auto& Y : axes) add(Y, 0);
        for (int i = j + 1; i < M; ++i)
            for (const auto& Y : res.blks[i].eff) add(Y, rhs_of(Y));
        add(out_ax, rhs_of(out_ax));

        std::vector<uint8_t> cb;
        rank_masks_u8(cons, &cb);
        std::vector<uint8_t> F;
        for (uint8_t s = 1; s < static_cast<uint8_t>(1u << k); ++s) {
            bool ok = true;
            for (uint8_t c : cb)
                if (__builtin_popcount(static_cast<unsigned>(s & c)) & 1) { ok = false; break; }
            if (ok) F.push_back(s);
        }
        return F;
    };

    bool changed = true;
    int sweeps = 0;
    while (changed) {
        changed = false;
        if (++sweeps > 4 * M + 4)
            throw std::logic_error("--cap partial closure did not converge");
        for (int j = 0; j < M; ++j) {
            if (res.blks[j].cls == 3) continue;
            const auto F = free_sub(j);
            std::vector<uint8_t> gf;
            const int rk = rank_masks_u8(F, &gf);
            const int k = res.blks[j].k;
            const int ncls = (rk == k) ? 3 : ((res.blks[j].kind == 'z' && rk == 2) ? 2 : (rk > 0 ? 1 : 0));
            if (ncls != res.blks[j].cls || gf != res.blks[j].gensF) {
                res.blks[j].cls = ncls;
                res.blks[j].gensF = gf;
                res.blks[j].eff.clear();
                if (ncls == 2) {
                    for (uint8_t gm : gf) {
                        Pauli ax{Bits(n), Bits(n)};
                        for (int w = 0; w < k; ++w)
                            if ((gm >> w) & 1) xor_pauli(ax, res.blks[j].axes[w]);
                        res.blks[j].eff.push_back(std::move(ax));
                    }
                } else if (ncls != 3) {
                    res.blks[j].eff = res.blks[j].axes;
                }
                changed = true;
            }
        }
    }
    for (int j = 0; j < M; ++j) {
        if (res.blks[j].cls == 0) res.U.push_back(j);
        else if (res.blks[j].cls == 3) ++res.n_deleted;
        else ++res.n_reduced;
    }
    return res;
}

void meas_pauli_unsigned(std::vector<Bits>& tx, std::vector<Bits>& tz,
                         const Bits& px, const Bits& pz) {
    int piv = -1;
    for (int i = 0; i < static_cast<int>(tx.size()); ++i) {
        if (parity_and(tx[i], pz) ^ parity_and(tz[i], px)) {
            if (piv < 0) {
                piv = i;
            } else {
                tx[i].x(tx[piv]);
                tz[i].x(tz[piv]);
            }
        }
    }
    if (piv >= 0) {
        tx[piv] = px;
        tz[piv] = pz;
    }
}

std::vector<Bits> gf2_nullspace_bits(const std::vector<Bits>& rows, int width) {
    std::vector<int> piv_idx(width, -1);
    std::vector<int> piv_bits;
    std::vector<Bits> piv_rows;
    piv_bits.reserve(width);
    piv_rows.reserve(width);
    for (const Bits& r0 : rows) {
        Bits r = r0;
        for (size_t i = 0; i < piv_bits.size(); ++i)
            if (r.get(piv_bits[i])) r.x(piv_rows[i]);
        const int p = r.top();
        if (p < 0) continue;
        for (size_t i = 0; i < piv_rows.size(); ++i)
            if (piv_rows[i].get(p)) piv_rows[i].x(r);
        piv_idx[p] = static_cast<int>(piv_rows.size());
        piv_bits.push_back(p);
        piv_rows.push_back(std::move(r));
    }
    std::vector<Bits> basis;
    basis.reserve(width - static_cast<int>(piv_rows.size()));
    for (int f = 0; f < width; ++f) {
        if (piv_idx[f] >= 0) continue;
        Bits v(width);
        v.set(f);
        for (size_t i = 0; i < piv_bits.size(); ++i)
            if (piv_rows[i].get(f)) v.set(piv_bits[i]);
        basis.push_back(std::move(v));
    }
    return basis;
}

void emit_type_clifford(std::vector<Op>& dst, BlockKind kind, uint8_t b_mask, uint8_t c_mask,
                        const int qs[3], int k) {
    BlockTerm tm{};
    tm.a_mask = 0;
    tm.b_mask = b_mask;
    tm.c_mask = c_mask;
    (void)kind;
    emit_block_term(dst, tm, qs, k);
}

void emit_lowered_block_inplace(std::vector<Op>& dst, const Op& op) {
    if (op.g == '2' || op.g == '3') {
        const int w0 = op.a, w1 = op.b;
        const char k1 = (op.g == '2') ? 't' : 'd';
        const char k2 = (op.g == '2') ? 'd' : 't';
        const double a1 = (k1 == 't') ? CAP_PI / 4.0 : -CAP_PI / 4.0;
        const double a2 = (k2 == 't') ? CAP_PI / 4.0 : -CAP_PI / 4.0;
        dst.push_back({k1, w0, -1, -1, a1});
        dst.push_back({k1, w1, -1, -1, a1});
        dst.push_back({'c', w0, w1, -1, 0.0});
        dst.push_back({k2, w1, -1, -1, a2});
        dst.push_back({'c', w0, w1, -1, 0.0});
    } else if (op.g == 'z') {
        const int w0 = op.a, w1 = op.b, w2 = op.c;
        dst.push_back({'t', w0, -1, -1,  CAP_PI / 4.0});
        dst.push_back({'t', w1, -1, -1,  CAP_PI / 4.0});
        dst.push_back({'t', w2, -1, -1,  CAP_PI / 4.0});
        dst.push_back({'c', w0, w1, -1,  0.0});
        dst.push_back({'d', w1, -1, -1, -CAP_PI / 4.0});
        dst.push_back({'c', w0, w1, -1,  0.0});
        dst.push_back({'c', w0, w2, -1,  0.0});
        dst.push_back({'d', w2, -1, -1, -CAP_PI / 4.0});
        dst.push_back({'c', w0, w2, -1,  0.0});
        dst.push_back({'c', w1, w2, -1,  0.0});
        dst.push_back({'d', w2, -1, -1, -CAP_PI / 4.0});
        dst.push_back({'c', w0, w2, -1,  0.0});
        dst.push_back({'t', w2, -1, -1,  CAP_PI / 4.0});
        dst.push_back({'c', w0, w2, -1,  0.0});
        dst.push_back({'c', w1, w2, -1,  0.0});
    } else {
        dst.push_back(op);
    }
}

// Exact Branch-Tableau Safe-Early-Readout Bound (Proposition prop:cap-partial(b)) for a circuit
// containing both unreduced magic blocks U and partially-reduced CS/CCZ blocks R (cls == 1, 2).
// Returns provably sound peak live register across all c_aux branches (and fills lower_mask_out
// for surviving U blocks when requested).
int eval_branch_tableau_bound(int n, const std::vector<Op>& ops, const BlockClosureResult& cr,
                              bool low_phys, std::vector<uint8_t>* lower_mask_out = nullptr) {
    const int nU = static_cast<int>(cr.U.size());
    if (lower_mask_out) lower_mask_out->assign(nU, 0);
    if (nU == 0) return 0;

    int E = 0;
    for (int j : cr.U) E += cr.blks[j].k;
    const int last_u_op = cr.blks[cr.U.back()].op_idx;

    std::vector<int> R_pre;
    for (int j = 0; j < static_cast<int>(cr.blks.size()); ++j)
        if (cr.blks[j].cls == 1 && cr.blks[j].op_idx < last_u_op) R_pre.push_back(j);

    // Sound cap on prefix branching blocks: > 6 prefix cls==1 blocks falls back to exact trivial E
    if (R_pre.size() > 6) return E;

    // Map op_idx -> block index, U index, R_pre index
    std::vector<int> blk_at_op(ops.size(), -1);
    for (int j = 0; j < static_cast<int>(cr.blks.size()); ++j) blk_at_op[cr.blks[j].op_idx] = j;
    std::vector<int> u_pos(cr.blks.size(), -1);
    for (int ui = 0; ui < nU; ++ui) u_pos[cr.U[ui]] = ui;
    std::vector<int> rpre_pos(cr.blks.size(), -1);
    for (size_t ri = 0; ri < R_pre.size(); ++ri) rpre_pos[R_pre[ri]] = static_cast<int>(ri);

    // Complement wires for branch y_r == 1 Clifford of each R_pre block (cls == 1)
    std::vector<std::array<int, 2>> r_wc(R_pre.size(), {-1, -1});
    for (size_t ri = 0; ri < R_pre.size(); ++ri) {
        const auto& b = cr.blks[R_pre[ri]];
        const uint8_t gm = b.gensF.at(0);
        const int drop = __builtin_ctz(static_cast<unsigned>(gm));
        int idx = 0;
        for (int w = 0; w < b.k; ++w)
            if (w != drop) r_wc[ri][idx++] = b.qs[w];
    }

    // Precompute branch-independent safe early readouts at each cut ui (local frame before U[ui])
    auto forward_pauli = [&](Pauli P, int upto_op) {
        for (int oi = 0; oi < upto_op; ++oi) {
            const Op& op = ops[oi];
            if (op.g == 'h') {
                const bool a = P.x.get(op.a), b = P.z.get(op.a);
                if (a != b) { P.x.flip(op.a); P.z.flip(op.a); }
            } else if (op.g == 's') {
                if (P.x.get(op.a)) P.z.flip(op.a);
            } else if (op.g == 'c') {
                if (P.x.get(op.a)) P.x.flip(op.b);
                if (P.z.get(op.b)) P.z.flip(op.a);
            }
        }
        return P;
    };

    std::vector<std::vector<Pauli>> safe_early(nU);
    // Note: free_group_pass only runs complete_readouts when events.size() >= 2.
    // Every non-deleted block is an event.
    const int n_events = static_cast<int>(cr.blks.size()) - cr.n_deleted;
    if (n_events >= 2) {
        for (int ui = 0; ui < nU; ++ui) {
            const int op_cut = cr.blks[cr.U[ui]].op_idx;
            std::vector<Bits> rows;
            for (const auto& b : cr.blks) {
                if (b.cls == 3 || b.op_idx < op_cut) continue;
                for (const auto& Y : b.eff) {
                    Bits r(n);
                    for (int q = 0; q < n; ++q)
                        if (sp(cr.IZ_end[q], Y)) r.set(q);
                    rows.push_back(std::move(r));
                }
            }
            const auto ker = gf2_nullspace_bits(rows, n);
            safe_early[ui].reserve(ker.size());
            for (const Bits& mask : ker) {
                Pauli P{Bits(n), Bits(n)};
                for (int q = 0; q < n; ++q)
                    if (mask.get(q)) xor_pauli(P, cr.IZ_end[q]);
                safe_early[ui].push_back(forward_pauli(std::move(P), op_cut));
            }
        }
    }

    std::vector<int> max_L(nU, 0), max_Smid(nU, 0);
    const int tot = n + E;
    const uint32_t n_branches = 1u << R_pre.size();

    for (uint32_t y_mask = 0; y_mask < n_branches; ++y_mask) {
        std::vector<Bits> tx(tot, Bits(tot)), tz(tot, Bits(tot));
        for (int q = 0; q < tot; ++q) tz[q].set(q);
        int cur_e = 0;

        for (int oi = 0; oi < static_cast<int>(ops.size()); ++oi) {
            const Op& op = ops[oi];
            const int j = blk_at_op[oi];
            if (j >= 0) {
                const auto& b = cr.blks[j];
                if (b.cls == 3) continue;
                if (b.cls == 1 || b.cls == 2) {
                    for (uint8_t gm : b.gensF) {
                        Bits px(tot), pz(tot);
                        for (int w = 0; w < b.k; ++w)
                            if ((gm >> w) & 1) pz.set(b.qs[w]);
                        meas_pauli_unsigned(tx, tz, px, pz);
                    }
                    const int ri = rpre_pos[j];
                    if (ri >= 0 && ((y_mask >> ri) & 1u)) {
                        if (b.kind == '2' || b.kind == '3') {
                            const int q = r_wc[ri][0];
                            for (int i = 0; i < tot; ++i)
                                if (tx[i].get(q)) tz[i].flip(q);
                        } else {
                            const int qa = r_wc[ri][0], qb = r_wc[ri][1];
                            for (int i = 0; i < tot; ++i) {
                                if (tx[i].get(qa)) tz[i].flip(qb);
                                if (tx[i].get(qb)) tz[i].flip(qa);
                            }
                        }
                    }
                } else {
                    const int ui = u_pos[j];
                    const int k = b.k;
                    // Snapshot and project safe early readouts on data qubits
                    auto txs = tx;
                    auto tzs = tz;
                    for (const Pauli& ep : safe_early[ui]) {
                        Bits px(tot), pz(tot);
                        for (int q = 0; q < n; ++q) {
                            if (ep.x.get(q)) px.set(q);
                            if (ep.z.get(q)) pz.set(q);
                        }
                        meas_pauli_unsigned(txs, tzs, px, pz);
                    }
                    // Compute Li = cur_e - dim(pure-env stabilizers supported on [n .. n+cur_e-1])
                    std::vector<Bits> dpiv(2 * n);
                    std::vector<uint8_t> dhas(2 * n, 0);
                    int pure_env = 0;
                    for (int i = 0; i < tot; ++i) {
                        // Skip untouched future env stabilizers Z_e (e >= n + cur_e)
                        if (!txs[i].any() && tzs[i].popcount() == 1 && tzs[i].top() >= n + cur_e)
                            continue;
                        Bits drow(2 * n);
                        for (int q = 0; q < n; ++q) {
                            if (txs[i].get(q)) drow.set(q);
                            if (tzs[i].get(q)) drow.set(n + q);
                        }
                        bool zero = true;
                        while (drow.any()) {
                            const int p = drow.top();
                            if (!dhas[p]) { dpiv[p] = std::move(drow); dhas[p] = 1; zero = false; break; }
                            drow.x(dpiv[p]);
                        }
                        if (zero) ++pure_env;
                    }
                    const int Li = cur_e - pure_env;
                    if (Li > max_L[ui]) max_L[ui] = Li;

                    if (low_phys && k >= 2) {
                        // Attach E_j to snapshot and compute S_mid = Li + rank_X(K_A|_Ej)
                        for (int w = 0; w < k; ++w) {
                            const int q = b.qs[w], e = n + cur_e + w;
                            for (int i = 0; i < tot; ++i) {
                                if (txs[i].get(q)) txs[i].flip(e);
                                if (tzs[i].get(e)) tzs[i].flip(q);
                            }
                        }
                        std::vector<Bits> apiv(2 * std::max(cur_e, 1));
                        std::vector<uint8_t> ahas(2 * std::max(cur_e, 1), 0);
                        std::vector<uint8_t> aex(2 * std::max(cur_e, 1), 0);
                        uint8_t xpiv[4] = {0, 0, 0, 0};
                        int rk_x = 0;
                        for (int i = 0; i < tot; ++i) {
                            if (!txs[i].any() && tzs[i].popcount() == 1 && tzs[i].top() >= n + cur_e + k)
                                continue;
                            uint8_t ex_j = 0;
                            for (int w = 0; w < k; ++w)
                                if (txs[i].get(n + cur_e + w)) ex_j |= static_cast<uint8_t>(1u << w);
                            if (cur_e > 0) {
                                Bits arow(2 * cur_e);
                                for (int e = 0; e < cur_e; ++e) {
                                    if (txs[i].get(n + e)) arow.set(e);
                                    if (tzs[i].get(n + e)) arow.set(cur_e + e);
                                }
                                bool zero = true;
                                while (arow.any()) {
                                    const int p = arow.top();
                                    if (!ahas[p]) {
                                        apiv[p] = std::move(arow);
                                        aex[p] = ex_j;
                                        ahas[p] = 1;
                                        zero = false;
                                        break;
                                    }
                                    arow.x(apiv[p]);
                                    ex_j ^= aex[p];
                                }
                                if (!zero) continue;
                            }
                            while (ex_j) {
                                const int p = 31 - __builtin_clz(static_cast<unsigned>(ex_j));
                                if (xpiv[p]) ex_j ^= xpiv[p];
                                else { xpiv[p] = ex_j; ++rk_x; break; }
                            }
                        }
                        const int Smid = Li + rk_x;
                        if (Smid > max_Smid[ui]) max_Smid[ui] = Smid;
                    }

                    // Advance running tableau by CNOT(qs[w] -> n + cur_e + w)
                    for (int w = 0; w < k; ++w) {
                        const int q = b.qs[w], e = n + cur_e + w;
                        for (int i = 0; i < tot; ++i) {
                            if (tx[i].get(q)) tx[i].flip(e);
                            if (tz[i].get(e)) tz[i].flip(q);
                        }
                    }
                    cur_e += k;
                }
            } else if (op.g == 'h') {
                const int q = op.a;
                for (int i = 0; i < tot; ++i)
                    if (tx[i].get(q) != tz[i].get(q)) { tx[i].flip(q); tz[i].flip(q); }
            } else if (op.g == 's') {
                const int q = op.a;
                for (int i = 0; i < tot; ++i)
                    if (tx[i].get(q)) tz[i].flip(q);
            } else if (op.g == 'c') {
                const int a = op.a, b = op.b;
                for (int i = 0; i < tot; ++i) {
                    if (tx[i].get(a)) tx[i].flip(b);
                    if (tz[i].get(b)) tz[i].flip(a);
                }
            }
        }
    }

    int peak = 0;
    for (int ui = 0; ui < nU; ++ui) {
        const int k = cr.blks[cr.U[ui]].k;
        const int nat = max_L[ui] + k;
        if (low_phys && k >= 2 && max_Smid[ui] + 1 < nat) {
            if (lower_mask_out) (*lower_mask_out)[ui] = 1;
            peak = std::max(peak, max_Smid[ui] + 1);
        } else {
            peak = std::max(peak, nat);
        }
    }
    return std::min(peak, E);
}

BlockKind block_kind_of_char(char g) {
    if (g == 't') return BlockKind::T;
    if (g == 'd') return BlockKind::Tdg;
    if (g == 'r') return BlockKind::Rz;
    if (g == '2') return BlockKind::CS;
    if (g == '3') return BlockKind::CSdg;
    return BlockKind::CCZ;
}

struct ReducedStateEval {
    int reg = 0;
    std::vector<int> rem_u;   // indices in 0..t_red-1 that are STILL cls==0 after cascade
};

struct ReducedPlanner {
    int n = 0;
    int readout = 0;
    bool low_phys = true;
    std::vector<Op> base_ops;              // ops with initial cls==3 deleted
    std::vector<int> u_op_idx;             // u_op_idx[g] = op index in base_ops of surviving block g
    std::vector<BlockQP> u_qp;             // QPD of each surviving block g in 0..t_red-1
    std::vector<int> op_to_u;              // op index in base_ops -> g in 0..t_red-1 (or -1)

    int t_red() const { return static_cast<int>(u_op_idx.size()); }

    ReducedStateEval eval_types(const std::vector<std::pair<int, uint8_t>>& v_types) const {
        std::vector<int> ty_of(t_red(), -1);
        for (const auto& [g, ty] : v_types) ty_of[g] = ty;

        std::vector<Op> sub_ops;
        sub_ops.reserve(base_ops.size() + v_types.size() * 8);
        // Track mapping from sub_ops index back to root u index
        std::vector<int> sub_op_to_u;
        sub_op_to_u.reserve(base_ops.size() + v_types.size() * 8);
        for (int oi = 0; oi < static_cast<int>(base_ops.size()); ++oi) {
            const int g = op_to_u[oi];
            if (g >= 0 && ty_of[g] >= 0) {
                const auto& bq = u_qp[g];
                const auto& bt = bq.types.at(ty_of[g]);
                const Op& op = base_ops[oi];
                const int qs[3] = {op.a, op.b, op.c};
                const size_t before = sub_ops.size();
                emit_type_clifford(sub_ops, bq.kind, bt.b_mask, bt.c_mask, qs, bq.k);
                sub_op_to_u.resize(sub_ops.size(), -1);
                (void)before;
            } else {
                sub_ops.push_back(base_ops[oi]);
                sub_op_to_u.push_back(g);
            }
        }
        const auto cr = analyze_block_closure(n, sub_ops, readout);
        ReducedStateEval out;
        out.reg = eval_branch_tableau_bound(n, sub_ops, cr, low_phys, nullptr);
        for (int bi = 0; bi < static_cast<int>(cr.blks.size()); ++bi) {
            if (cr.blks[bi].cls != 0 && cr.blks[bi].cls != 1) continue;
            const int g = sub_op_to_u[cr.blks[bi].op_idx];
            if (g >= 0) out.rem_u.push_back(g);
        }
        return out;
    }
};

AdaptiveTree select_adaptive_reduced(const ReducedPlanner& P, int cap, int max_depth, int max_leaves) {
    AdaptiveTree tree;
    tree.complete = true;
    int leaves_so_far = 0;

    auto build = [&](auto& self, std::vector<std::pair<int, uint8_t>>& v_types,
                     int depth, double path_w, double path_f) -> int {
        const auto st = P.eval_types(v_types);
        if (st.reg <= cap) {
            const int nid = static_cast<int>(tree.nodes.size());
            AdaptiveNode nd;
            nd.gate = -1;
            nd.leaf_reg = st.reg;
            tree.nodes.push_back(std::move(nd));
            ++leaves_so_far;
            ++tree.leaves;
            tree.max_depth = std::max(tree.max_depth, depth);
            tree.worst_reg = std::max(tree.worst_reg, st.reg);
            tree.ew2 += path_f;
            tree.w_max = std::max(tree.w_max, path_w);
            return nid;
        }
        if (depth >= max_depth || leaves_so_far >= max_leaves || st.rem_u.empty()) {
            tree.complete = false;
            const int nid = static_cast<int>(tree.nodes.size());
            AdaptiveNode nd;
            nd.gate = -1;
            nd.leaf_reg = st.reg;
            tree.nodes.push_back(std::move(nd));
            tree.worst_reg = std::max(tree.worst_reg, st.reg);
            return nid;
        }
        // Pick best surviving unreduced candidate g in st.rem_u
        int best_g = -1;
        std::tuple<int, double, double, double> best_sc{1, 1e30, 1e30, 1e30};
        for (int g : st.rem_u) {
            const auto& bq = P.u_qp[g];
            int n_over = 0;
            int max_cr = 0;
            double exp_ex = 0.0;
            for (size_t ty = 0; ty < bq.types.size(); ++ty) {
                v_types.push_back({g, static_cast<uint8_t>(ty)});
                const auto cst = P.eval_types(v_types);
                v_types.pop_back();
                if (cst.reg > cap) ++n_over;
                max_cr = std::max(max_cr, cst.reg);
                exp_ex += bq.types[ty].f_factor * std::max(0, cst.reg - cap);
            }
            const int tier = (n_over == 0) ? 0 : 1;
            const double cost = std::log(std::max(bq.l1 * bq.l1, 1.000001));
            const std::tuple<int, double, double, double> sc = (tier == 0)
                ? std::tuple<int, double, double, double>{0, cost, static_cast<double>(max_cr), 0.0}
                : std::tuple<int, double, double, double>{1, static_cast<double>(max_cr), exp_ex, cost};
            if (best_g < 0 || sc < best_sc) { best_g = g; best_sc = sc; }
        }
        const auto& bq = P.u_qp[best_g];
        const int M_g = static_cast<int>(bq.types.size());
        if (leaves_so_far - 1 + M_g > max_leaves) {
            tree.complete = false;
            return -1;
        }
        const int nid = static_cast<int>(tree.nodes.size());
        {
            AdaptiveNode nd;
            nd.gate = best_g;
            nd.children.assign(M_g, -1);
            nd.leaf_reg = st.reg;
            tree.nodes.push_back(std::move(nd));
        }
        for (int ty = 0; ty < M_g; ++ty) {
            v_types.push_back({best_g, static_cast<uint8_t>(ty)});
            const int cid = self(self, v_types, depth + 1,
                                 path_w * bq.l1, path_f * bq.types[ty].f_factor);
            v_types.pop_back();
            tree.nodes[nid].children[ty] = cid;
            if (ty == 0) tree.nodes[nid].child0 = cid;
            if (ty == 1) tree.nodes[nid].child1 = cid;
            if (!tree.complete) return nid;
        }
        return nid;
    };

    std::vector<std::pair<int, uint8_t>> v_types;
    build(build, v_types, 0, 1.0, 1.0);
    finalize_tree_l1(tree, [&](int g) -> const BlockQP& { return P.u_qp[g]; });
    return tree;
}

Selection select_robust_reduced(const ReducedPlanner& P, int cap, int max_v) {
    Selection s;
    auto worst_of = [&](const std::vector<int>& V, int& worst_out, double& sum_out, bool& exact_out) {
        long np = 1;
        for (int g : V) {
            const int m = static_cast<int>(P.u_qp[g].types.size());
            if (np > 2048 / std::max(m, 1)) { exact_out = false; worst_out = 1 << 20; sum_out = 1e30; return; }
            np *= m;
        }
        exact_out = true;
        worst_out = 0;
        sum_out = 0.0;
        std::vector<std::pair<int, uint8_t>> vt(V.size());
        for (long idx = 0; idx < np; ++idx) {
            long rem = idx;
            for (size_t i = 0; i < V.size(); ++i) {
                const int m = static_cast<int>(P.u_qp[V[i]].types.size());
                vt[i] = {V[i], static_cast<uint8_t>(rem % m)};
                rem /= m;
            }
            const auto st = P.eval_types(vt);
            worst_out = std::max(worst_out, st.reg);
            sum_out += st.reg;
        }
    };

    while (true) {
        int wr = 0;
        double sm = 0.0;
        bool ex = true;
        worst_of(s.V, wr, sm, ex);
        s.reg = wr;
        s.exact = ex;
        if (wr <= cap || static_cast<int>(s.V.size()) >= max_v || !ex) return s;
        int bj = -1;
        std::tuple<int, double, double> bk{1 << 30, 1e30, 1e30};
        for (int g = 0; g < P.t_red(); ++g) {
            if (std::find(s.V.begin(), s.V.end(), g) != s.V.end()) continue;
            auto V2 = s.V;
            V2.push_back(g);
            int wr2 = 0;
            double sm2 = 0.0;
            bool ex2 = true;
            worst_of(V2, wr2, sm2, ex2);
            if (!ex2) continue;
            const std::tuple<int, double, double> key{wr2, sm2, P.u_qp[g].l1};
            if (bj < 0 || key < bk) { bj = g; bk = key; }
        }
        if (bj < 0) return s;
        s.V.push_back(bj);
    }
}

// ---------- [Paper 1 Theorem 3.2] Joint commuting completion for Task 2 --cap ----------
int pauli_top_bit(const Pauli& p, int n) {
    const int zt = p.z.top();
    if (zt >= 0) return n + zt;
    return p.x.top();
}

std::vector<Pauli> symp_basis_cap(const std::vector<Pauli>& rows, int n) {
    std::vector<int> piv_idx(2 * n, -1);
    std::vector<Pauli> piv_rows;
    piv_rows.reserve(rows.size());
    for (const Pauli& r0 : rows) {
        Pauli r = r0;
        while (true) {
            const int p = pauli_top_bit(r, n);
            if (p < 0) break;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(piv_rows.size());
                piv_rows.push_back(std::move(r));
                break;
            }
            xor_pauli(r, piv_rows[idx]);
        }
    }
    return piv_rows;
}

std::vector<Pauli> commuting_subspace_cap(const std::vector<Pauli>& basis,
                                          const std::vector<Pauli>& constraints, int n) {
    (void)n;
    std::vector<Pauli> out = basis;
    for (const Pauli& a : constraints) {
        int piv = -1;
        for (int i = 0; i < static_cast<int>(out.size()); ++i) {
            if (sp(a, out[i])) { piv = i; break; }
        }
        if (piv < 0) continue;
        Pauli p = out[piv];
        out.erase(out.begin() + piv);
        for (Pauli& x : out) {
            if (sp(a, x)) xor_pauli(x, p);
        }
    }
    return out;
}

void enlarge_isotropic_cap(std::vector<Pauli>& chosen, const std::vector<Pauli>& space, int n) {
    std::vector<int> piv_idx(2 * n, -1);
    std::vector<Pauli> piv_rows;
    piv_rows.reserve(n);
    auto add_to_ech = [&](const Pauli& v0) -> bool {
        Pauli v = v0;
        while (true) {
            const int p = pauli_top_bit(v, n);
            if (p < 0) return false;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(piv_rows.size());
                piv_rows.push_back(std::move(v));
                return true;
            }
            xor_pauli(v, piv_rows[idx]);
        }
    };
    for (const Pauli& c : chosen) add_to_ech(c);

    std::vector<Pauli> W = commuting_subspace_cap(space, chosen, n);
    while (!W.empty()) {
        int pick = -1;
        for (int i = 0; i < static_cast<int>(W.size()); ++i) {
            Pauli v = W[i];
            bool indep = false;
            while (true) {
                const int p = pauli_top_bit(v, n);
                if (p < 0) break;
                const int idx = piv_idx[p];
                if (idx < 0) { indep = true; break; }
                xor_pauli(v, piv_rows[idx]);
            }
            if (indep) { pick = i; break; }
        }
        if (pick < 0) break;
        Pauli v = W[pick];
        chosen.push_back(v);
        add_to_ech(v);
        W = commuting_subspace_cap(W, {v}, n);
    }
}

std::vector<Pauli> joint_complete_paulis(int n,
                                         const std::vector<Pauli>& outs_orig,
                                         const std::vector<std::vector<Pauli>>& ev_axes) {
    const int K = static_cast<int>(ev_axes.size());
    std::vector<Pauli> units;
    units.reserve(2 * n);
    std::vector<Pauli> zeds;
    zeds.reserve(n);
    for (int q = 0; q < n; ++q) {
        Pauli px{Bits(n), Bits(n)}, pz{Bits(n), Bits(n)};
        px.x.set(q);
        pz.z.set(q);
        units.push_back(px);
        units.push_back(pz);
        zeds.push_back(std::move(pz));
    }

    std::vector<std::vector<Pauli>> Qperp(K + 1);
    Qperp[K] = commuting_subspace_cap(units, outs_orig, n);
    for (int k = K - 1; k >= 0; --k)
        Qperp[k] = commuting_subspace_cap(Qperp[k + 1], ev_axes[k], n);

    std::vector<Pauli> S = zeds;
    std::vector<Pauli> B;
    B.reserve(n);
    for (int k = 0; k <= K; ++k) {
        const std::vector<Pauli> Hk = commuting_subspace_cap(Qperp[k], S, n);
        enlarge_isotropic_cap(B, Hk, n);
        if (k < K) S = commuting_subspace_cap(S, ev_axes[k], n);
    }

    std::vector<Pauli> seed = outs_orig;
    seed.insert(seed.end(), B.begin(), B.end());
    std::vector<Pauli> B_full = symp_basis_cap(seed, n);
    enlarge_isotropic_cap(B_full, units, n);

    std::vector<int> piv_idx(2 * n, -1);
    std::vector<Pauli> piv_rows;
    piv_rows.reserve(n);
    auto add_check = [&](const Pauli& v0) -> bool {
        Pauli v = v0;
        while (true) {
            const int p = pauli_top_bit(v, n);
            if (p < 0) return false;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(piv_rows.size());
                piv_rows.push_back(std::move(v));
                return true;
            }
            xor_pauli(v, piv_rows[idx]);
        }
    };
    for (const Pauli& o : outs_orig) add_check(o);
    std::vector<Pauli> extra;
    extra.reserve(std::max(0, n - static_cast<int>(outs_orig.size())));
    for (const Pauli& b : B_full) {
        if (add_check(b)) extra.push_back(b);
    }
    return extra;
}

struct FrameBlocks {
    std::vector<Pauli> IX_end, IZ_end;
    std::vector<std::vector<Pauli>> blk_axes;
};

FrameBlocks extract_frame_and_blocks(int n, const std::vector<std::string>& lines) {
    FrameBlocks fb;
    fb.IX_end.resize(n);
    fb.IZ_end.resize(n);
    for (int q = 0; q < n; ++q) {
        fb.IX_end[q] = {Bits(n), Bits(n)};
        fb.IZ_end[q] = {Bits(n), Bits(n)};
        fb.IX_end[q].x.set(q);
        fb.IZ_end[q].z.set(q);
    }
    for (const auto& line : lines) {
        if (sw(line, "OPENQASM") || sw(line, "include") || sw(line, "qreg") || sw(line, "creg") ||
            sw(line, "measure") || sw(line, "barrier") || line.empty() || line == "\n")
            continue;
        const auto qs = qubits_of(line);
        if (sw(line, "h ")) {
            std::swap(fb.IX_end[qs.at(0)], fb.IZ_end[qs.at(0)]);
        } else if (sw(line, "s ")) {
            xor_pauli(fb.IX_end[qs.at(0)], fb.IZ_end[qs.at(0)]);
        } else if (sw(line, "cx ")) {
            const int a = qs.at(0), b = qs.at(1);
            xor_pauli(fb.IX_end[a], fb.IX_end[b]);
            xor_pauli(fb.IZ_end[b], fb.IZ_end[a]);
        } else if (sw(line, "t ") || sw(line, "tdg ") || sw(line, "rz(")) {
            fb.blk_axes.push_back({fb.IZ_end[qs.at(0)]});
        } else if (sw(line, "cs ") || sw(line, "csdg ")) {
            fb.blk_axes.push_back({fb.IZ_end[qs.at(0)], fb.IZ_end[qs.at(1)]});
        } else if (sw(line, "ccz ")) {
            fb.blk_axes.push_back({fb.IZ_end[qs.at(0)], fb.IZ_end[qs.at(1)], fb.IZ_end[qs.at(2)]});
        }
    }
    return fb;
}

// Synthesize a Clifford U_comp acting ONLY on unread wires (only h, s, cx gates) mapping
// the extra commuting output-frame Paulis to single-qubit Z operators on unread wires.
std::vector<std::string> synthesize_unread_completion_clifford(
    int n,
    const std::vector<int>& readouts,
    const std::vector<Pauli>& IX_end,
    const std::vector<Pauli>& IZ_end,
    const std::vector<Pauli>& extra_rot_frame) {
    std::vector<uint8_t> is_ro(n, 0);
    for (int r : readouts) {
        if (r < 0 || r >= n) throw std::logic_error("--cap joint: readout out of range");
        is_ro[r] = 1;
    }
    std::vector<int> unread;
    for (int q = 0; q < n; ++q)
        if (!is_ro[q]) unread.push_back(q);
    const int u = static_cast<int>(unread.size());
    if (u == 0) return {};
    if (static_cast<int>(extra_rot_frame.size()) != u)
        throw std::logic_error("--cap joint: unexpected completion rank");

    // Map each rotation-frame Pauli P to output frame Q = B P B^dag.
    std::vector<Pauli> Q;
    Q.reserve(u);
    for (const Pauli& P : extra_rot_frame) {
        Pauli q{Bits(n), Bits(n)};
        for (int w = 0; w < n; ++w) {
            if (sp(P, IZ_end[w])) q.x.set(w);
            if (sp(P, IX_end[w])) q.z.set(w);
        }
        for (int r : readouts) {
            if (q.x.get(r))
                throw std::logic_error("--cap joint: completion Pauli anticommutes with readout");
            if (q.z.get(r)) q.z.flip(r);   // multiply by measured Z_r
        }
        Q.push_back(std::move(q));
    }
    const std::vector<Pauli> Q_orig = Q;

    std::vector<Op> gates;
    auto apply_fwd = [&](const Op& op, Pauli& p) {
        if (op.g == 'h') {
            const bool xa = p.x.get(op.a), za = p.z.get(op.a);
            if (xa != za) { p.x.flip(op.a); p.z.flip(op.a); }
        } else if (op.g == 's') {
            if (p.x.get(op.a)) p.z.flip(op.a);
        } else if (op.g == 'c') {
            if (p.x.get(op.a)) p.x.flip(op.b);
            if (p.z.get(op.b)) p.z.flip(op.a);
        }
    };
    auto emit_gate = [&](const Op& op, int start_row) {
        if (is_ro[op.a] || (op.g == 'c' && is_ro[op.b]))
            throw std::logic_error("--cap joint: synthesized gate touched a readout wire");
        gates.push_back(op);
        for (int j = start_row; j < u; ++j) apply_fwd(op, Q[j]);
    };

    std::vector<int> rem = unread;
    for (int idx = 0; idx < u; ++idx) {
        int piv_row = -1, piv_w = -1;
        for (int r = idx; r < u && piv_row < 0; ++r) {
            for (int w : rem) {
                if (Q[r].x.get(w)) { piv_row = r; piv_w = w; break; }
            }
        }
        if (piv_row < 0) {
            for (int r = idx; r < u && piv_row < 0; ++r) {
                for (int w : rem) {
                    if (Q[r].z.get(w)) { piv_row = r; piv_w = w; break; }
                }
            }
            if (piv_row < 0)
                throw std::logic_error("--cap joint: completion Paulis linearly dependent on unread wires");
            emit_gate({'h', piv_w}, idx);
        }
        if (piv_row != idx) std::swap(Q[idx], Q[piv_row]);

        for (int v : rem) {
            if (v != piv_w && Q[idx].x.get(v)) emit_gate({'c', piv_w, v}, idx);
        }
        if (Q[idx].z.get(piv_w)) emit_gate({'s', piv_w}, idx);
        for (int v : rem) {
            if (v != piv_w && Q[idx].z.get(v)) {
                emit_gate({'h', v}, idx);
                emit_gate({'c', piv_w, v}, idx);
                emit_gate({'h', v}, idx);
            }
        }
        emit_gate({'h', piv_w}, idx);

        for (int j = idx + 1; j < u; ++j) {
            if (Q[j].x.get(piv_w))
                throw std::logic_error("--cap joint: completion Paulis failed to commute");
            if (Q[j].z.get(piv_w)) xor_pauli(Q[j], Q[idx]);
        }
        rem.erase(std::find(rem.begin(), rem.end(), piv_w));
    }

    // Mandatory forward-conjugation self-check on original output-frame Paulis.
    std::vector<Pauli> chk = Q_orig;
    std::vector<int> piv_idx(n, -1);
    std::vector<Bits> piv_rows;
    piv_rows.reserve(u);
    for (Pauli& p : chk) {
        for (const Op& op : gates) apply_fwd(op, p);
        if (p.x.any())
            throw std::logic_error("--cap joint: self-check found non-Z output after synthesis");
        for (int r : readouts)
            if (p.z.get(r))
                throw std::logic_error("--cap joint: self-check found support on readout wire");
        Bits zv = p.z;
        while (zv.any()) {
            const int bit = zv.top();
            if (piv_idx[bit] < 0) {
                piv_idx[bit] = static_cast<int>(piv_rows.size());
                piv_rows.push_back(std::move(zv));
                break;
            }
            zv.x(piv_rows[piv_idx[bit]]);
        }
    }
    if (static_cast<int>(piv_rows.size()) != u)
        throw std::logic_error("--cap joint: self-check rank mismatch after synthesis");

    std::vector<std::string> out_lines;
    out_lines.reserve(gates.size());
    for (const Op& op : gates) out_lines.push_back(op_line(op));
    return out_lines;
}

int eval_lstar_cut(int n,
                   const std::vector<Pauli>& outs_orig,
                   const std::vector<std::vector<Pauli>>& ev_axes,
                   const Bits& D) {
    const int K = static_cast<int>(ev_axes.size());
    std::vector<int> xpiv_idx(n, -1);
    std::vector<Bits> xpiv;
    xpiv.reserve(n);
    for (int e = 0; e < K; ++e) {
        if (!D.get(e)) continue;
        for (const Pauli& A : ev_axes[e]) {
            Bits rx = A.x;
            while (rx.any()) {
                const int p = rx.top();
                if (xpiv_idx[p] < 0) {
                    xpiv_idx[p] = static_cast<int>(xpiv.size());
                    xpiv.push_back(std::move(rx));
                    break;
                }
                rx.x(xpiv[xpiv_idx[p]]);
            }
        }
    }
    std::vector<int> qpiv_idx(n, -1);
    std::vector<Bits> qpiv_rx;
    std::vector<Pauli> qpiv_full;
    std::vector<Pauli> j_raw;
    auto feed_q = [&](const Pauli& q0) {
        Pauli full = q0;
        Bits rx = full.x;
        while (rx.any()) {
            const int p = rx.top();
            if (xpiv_idx[p] < 0) break;
            rx.x(xpiv[xpiv_idx[p]]);
        }
        while (true) {
            if (!rx.any()) {
                j_raw.push_back(std::move(full));
                break;
            }
            const int p = rx.top();
            if (qpiv_idx[p] < 0) {
                qpiv_idx[p] = static_cast<int>(qpiv_rx.size());
                qpiv_rx.push_back(std::move(rx));
                qpiv_full.push_back(std::move(full));
                break;
            }
            rx.x(qpiv_rx[qpiv_idx[p]]);
            xor_pauli(full, qpiv_full[qpiv_idx[p]]);
        }
    };
    for (const Pauli& o : outs_orig) feed_q(o);
    for (int e = 0; e < K; ++e) {
        if (D.get(e)) continue;
        for (const Pauli& A : ev_axes[e]) feed_q(A);
    }
    const std::vector<Pauli> j_basis = symp_basis_cap(j_raw, n);
    const int d = static_cast<int>(j_basis.size());
    if (d <= 1) return 0;
    std::vector<Bits> omega(d, Bits(d));
    for (int i = 0; i < d; ++i) {
        for (int j = i + 1; j < d; ++j) {
            if (sp(j_basis[i], j_basis[j])) {
                omega[i].set(j);
                omega[j].set(i);
            }
        }
    }
    std::vector<int> rpiv(d, -1);
    std::vector<Bits> rrows;
    rrows.reserve(d);
    for (Bits& row : omega) {
        while (row.any()) {
            const int p = row.top();
            if (rpiv[p] < 0) {
                rpiv[p] = static_cast<int>(rrows.size());
                rrows.push_back(std::move(row));
                break;
            }
            row.x(rrows[rpiv[p]]);
        }
    }
    return static_cast<int>(rrows.size()) / 2;
}

std::vector<int> lstar_order_cap(int n,
                                 const CapModel& M_ref,
                                 const std::vector<Pauli>& outs_orig,
                                 const std::vector<std::vector<Pauli>>& ev_axes,
                                 int beam_w) {
    const int K = M_ref.t();
    std::vector<Bits> pred(K, Bits(K));
    for (int f = 0; f < K; ++f)
        for (int e = 0; e < f; ++e)
            if (M_ref.anti(e, f)) pred[f].set(e);
    auto avail = [&](const Bits& D, int j) {
        if (D.get(j)) return false;
        for (size_t w = 0; w < pred[j].w.size(); ++w)
            if (pred[j].w[w] & ~D.w[w]) return false;
        return true;
    };
    struct PathNode { int parent; int ev; };
    std::vector<PathNode> nodes;
    nodes.reserve(static_cast<size_t>(K) * std::max(4, beam_w));
    struct Cand {
        Bits D;
        int node = -1;
        int mx = 0, cur = 0;
        long area = 0;
        int p_lex = 0, ev = -1, lex_rank = 0;
    };
    auto better = [](const Cand& a, const Cand& b) {
        if (a.mx != b.mx) return a.mx < b.mx;
        if (a.cur != b.cur) return a.cur < b.cur;
        if (a.area != b.area) return a.area < b.area;
        if (a.p_lex != b.p_lex) return a.p_lex < b.p_lex;
        return a.ev < b.ev;
    };
    std::map<Bits, int> cache;
    auto L_of = [&](const Bits& D) -> int {
        auto it = cache.find(D);
        if (it != cache.end()) return it->second;
        const int v = eval_lstar_cut(n, outs_orig, ev_axes, D);
        cache.emplace(D, v);
        return v;
    };
    Bits empty(K);
    const int L0 = L_of(empty);
    std::vector<Cand> front{{empty, -1, L0, L0, L0, 0, -1, 0}};
    std::vector<int> lex_idx;
    for (int step = 0; step < K; ++step) {
        std::map<Bits, Cand> nxt;
        for (const Cand& c : front) {
            for (int j = 0; j < K; ++j) {
                if (!avail(c.D, j)) continue;
                Bits D2 = c.D;
                D2.flip(j);
                const int cur_l = (step + 1 < K) ? L_of(D2) : 0;
                const int bk = M_ref.block_size(j);
                const int mx_l = std::max(c.mx, c.cur + bk);
                const long area_l = c.area + cur_l;
                Cand d{std::move(D2), c.node, mx_l, cur_l, area_l, c.lex_rank, j, 0};
                auto it = nxt.find(d.D);
                if (it == nxt.end()) nxt.emplace(d.D, std::move(d));
                else if (better(d, it->second)) it->second = std::move(d);
            }
        }
        front.clear();
        front.reserve(nxt.size());
        for (auto& kv : nxt) front.push_back(std::move(kv.second));
        if (static_cast<int>(front.size()) > beam_w) {
            std::nth_element(front.begin(), front.begin() + beam_w, front.end(), better);
            front.resize(beam_w);
        }
        std::sort(front.begin(), front.end(), better);
        const int nf = static_cast<int>(front.size());
        lex_idx.resize(nf);
        for (int i = 0; i < nf; ++i) {
            const int nid = static_cast<int>(nodes.size());
            nodes.push_back({front[i].node, front[i].ev});
            front[i].node = nid;
            lex_idx[i] = i;
        }
        std::sort(lex_idx.begin(), lex_idx.end(), [&](int a, int b) {
            if (front[a].p_lex != front[b].p_lex) return front[a].p_lex < front[b].p_lex;
            return front[a].ev < front[b].ev;
        });
        for (int r = 0; r < nf; ++r) front[lex_idx[r]].lex_rank = r;
    }
    std::vector<int> ord(K);
    int cur = front.at(0).node;
    for (int step = K - 1; step >= 0; --step) {
        ord[step] = nodes[cur].ev;
        cur = nodes[cur].parent;
    }
    return ord;
}

std::pair<int, long> eval_cap_order_score(const CapModel& M, const std::vector<int>& order, bool low_phys) {
    if (M.t() == 0) return {0, 0L};
    std::vector<int> mid;
    const auto prof = M.plain_profile(order, low_phys ? &mid : nullptr);
    const int reg = low_phys ? register_of_hybrid(M, order, prof, mid, true)
                             : register_of(M, order, prof);
    long area = 0;
    for (int x : prof) area += x;
    return {reg, area};
}

void maybe_apply_joint_completion(int n,
                                  const std::vector<int>& readouts,
                                  const CapOptions& opt,
                                  bool low_phys,
                                  std::vector<std::string>& body,
                                  CapModel& M,
                                  std::vector<int>& order,
                                  int& reg_base) {
    const auto base_sc = eval_cap_order_score(M, order, low_phys);
    reg_base = base_sc.first;
    if (opt.complete_readouts != 3 || readouts.empty() ||
        static_cast<int>(readouts.size()) >= n || M.t() < 1) {
        return;
    }

    const FrameBlocks fb = extract_frame_and_blocks(n, body);
    const int K = static_cast<int>(fb.blk_axes.size());
    if (K != M.t()) return;
    std::vector<Pauli> outs_orig;
    outs_orig.reserve(readouts.size());
    for (int r : readouts) outs_orig.push_back(fb.IZ_end[r]);

    std::pair<int, long> best_sc = base_sc;
    bool improved = false;
    std::vector<std::string> best_body;
    CapModel best_M = M;
    std::vector<int> best_order = order;

    auto try_order_once = [&](const std::vector<int>& cand_ord, std::vector<int>* reopt_ord_out) {
        if (!M.valid_order(cand_ord)) return;
        std::vector<std::vector<Pauli>> ord_axes(K);
        for (int step = 0; step < K; ++step) ord_axes[step] = fb.blk_axes[cand_ord[step]];
        const std::vector<Pauli> extra = joint_complete_paulis(n, outs_orig, ord_axes);
        const std::vector<std::string> u_comp =
            synthesize_unread_completion_clifford(n, readouts, fb.IX_end, fb.IZ_end, extra);
        std::vector<std::string> body_c = body;
        body_c.insert(body_c.end(), u_comp.begin(), u_comp.end());
        CapModel M_c(body_c, n);

        const auto sc_c = eval_cap_order_score(M_c, cand_ord, low_phys);
        if (sc_c < best_sc) {
            best_sc = sc_c;
            best_body = std::move(body_c);
            best_M = M_c;
            best_order = cand_ord;
            improved = true;
        } else if (reopt_ord_out) {
            // Still record candidate reoptimization on the completed model.
            (void)0;
        }
        if (reopt_ord_out) {
            std::vector<int> ro = M_c.best_order(opt.beam_width, low_phys);
            if (ro != cand_ord) {
                const auto sc_ro = eval_cap_order_score(M_c, ro, low_phys);
                if (sc_ro < best_sc) {
                    best_sc = sc_ro;
                    best_body = body;
                    best_body.insert(best_body.end(), u_comp.begin(), u_comp.end());
                    best_M = M_c;
                    best_order = ro;
                    improved = true;
                }
                *reopt_ord_out = std::move(ro);
            }
        }
    };

    std::vector<int> ro1, ro2;
    try_order_once(order, &ro1);
    if (!ro1.empty()) try_order_once(ro1, nullptr);

    std::vector<int> input_ord(K);
    for (int i = 0; i < K; ++i) input_ord[i] = i;
    if (input_ord != order) {
        try_order_once(input_ord, &ro2);
        if (!ro2.empty()) try_order_once(ro2, nullptr);
    }

    if (K <= 120 && n <= 96) {
        const int bw = (K <= 50) ? 16 : 6;
        const std::vector<int> ls_ord = lstar_order_cap(n, M, outs_orig, fb.blk_axes, bw);
        if (ls_ord != order && ls_ord != input_ord) {
            std::vector<int> ro3;
            try_order_once(ls_ord, &ro3);
            if (!ro3.empty()) try_order_once(ro3, nullptr);
        }
    }

    if (improved) {
        body = std::move(best_body);
        M = std::move(best_M);
        order = std::move(best_order);
        reg_base = best_sc.first;
    }
}

struct RusBudget {
    int max_ladders = 0;
    double sys_error_bound = 0.0;
    double stat_precision = 0.0;
    bool guarantee_valid = true;
};

static RusBudget compute_rus_budget(int max_ladders, int rus_cap,
                                    double lambda_abs, double requested_precision) {
    RusBudget b;
    b.max_ladders = std::max(0, max_ladders);
    b.stat_precision = requested_precision;
    if (b.max_ladders <= 0) return b;
    const double p_fail = rus_per_shot_failure_bound(b.max_ladders, rus_cap);
    b.sys_error_bound = std::max(0.0, lambda_abs) * p_fail;
    if (b.sys_error_bound >= requested_precision) {
        b.guarantee_valid = false;
        b.stat_precision = requested_precision;
    } else if (b.sys_error_bound > 0.0) {
        b.stat_precision = requested_precision - b.sys_error_bound;
        b.guarantee_valid = true;
    }
    return b;
}

}  // namespace

static CapResult hybrid_cap_impl(const std::string& file_loc, const std::string& circuit,
                                 const CapOptions& opt, bool plan_only_no_shots);

namespace {

inline uint64_t ro_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t ro_shot_seed(uint64_t base_seed, uint64_t stream_id, uint64_t shot_idx) {
    uint64_t h = ro_splitmix64(base_seed ^ (stream_id * 0x9e3779b97f4a7c15ULL));
    h = ro_splitmix64(h ^ (shot_idx + 0xbf58476d1ce4e5b9ULL));
    return ro_splitmix64(h ^ (base_seed * 0x94d049bb133111ebULL) ^ stream_id);
}

inline void copy_ro_telemetry(CapResult& dst, const CapResult& src) {
    dst.ro_used = src.ro_used;
    dst.ro_eligible = src.ro_eligible;
    dst.ro_method = src.ro_method;
    dst.ro_skip_reason = src.ro_skip_reason;
    dst.ro_fair_dropped = src.ro_fair_dropped;
    dst.ro_w_sim_max = src.ro_w_sim_max;
    dst.ro_leaves_total = src.ro_leaves_total;
    dst.ro_baseline_fallback = src.ro_baseline_fallback;
    dst.ro_exact_mean = src.ro_exact_mean;
    dst.ro_exact_mu_a_hex = src.ro_exact_mu_a_hex;
    dst.ro_exact_mu_b_hex = src.ro_exact_mu_b_hex;
    dst.ro_exact_mu_exp2 = src.ro_exact_mu_exp2;
    dst.ro_fourier_peak_entries = src.ro_fourier_peak_entries;
    dst.ro_fourier_support = src.ro_fourier_support;
}

int64_t ro_sample_count(double z_eff, const CapOptions& opt) {
    const double z_bound = std::max(1.0, z_eff);
    return opt.opt_sampling
        ? binomial_zs_samples(z_bound, opt.precision, opt.confidence)
        : hoeffding_samples(z_bound * z_bound, opt.precision, opt.confidence);
}

struct RoMemoNode {
    double lam = std::numeric_limits<double>::infinity();
    bool is_leaf = false;
    bool is_fair = false;
    int gate = -1;
    int leaves = 0;
    int fair_leaves = 0;
    int w_sim_max = 0;
    int max_depth = 0;
    std::shared_ptr<ReadoutOnlyM1Result> ro_res;
    std::array<std::shared_ptr<RoMemoNode>, 3> children;
};

struct RoFlatNode {
    bool is_leaf = false;
    bool is_fair = false;
    int gate = -1;
    double sub_l1 = 0.0;
    double p0 = 0.0;
    double p01 = 0.0;
    int leaf_id = -1;
    std::array<int, 3> children = {-1, -1, -1};
};

CapResult try_readout_only_m1_cap(const std::string& file_loc, const std::string& circuit,
                                  const CapOptions& opt,
                                  std::chrono::steady_clock::time_point wall0) {
    if (!(opt.precision > 0.0 && opt.precision < 1.0))
        throw std::invalid_argument("--cap: precision must lie strictly between 0 and 1");
    if (!(opt.confidence > 0.0 && opt.confidence < 1.0))
        throw std::invalid_argument("--cap: confidence must lie strictly between 0 and 1");

    CapOptions base_opt = opt;
    base_opt.readout_only_m1 = false;

    CapResult ro_meta;
    QuCirc qc_ro(file_loc, circuit);
    const PostGFProgram prog = extract_post_gf_program(qc_ro, /*skip_t_opt=*/false);
    if (!prog.eligible) {
        ro_meta.ro_eligible = false;
        ro_meta.ro_method = "skipped";
        ro_meta.ro_skip_reason = prog.skip_reason;
        CapResult out = hybrid_cap_impl(file_loc, circuit, base_opt, false);
        copy_ro_telemetry(out, ro_meta);
        return out;
    }

    ro_meta.ro_eligible = true;
    const uint64_t base_seed = opt.seed == 0
        ? static_cast<uint64_t>(std::random_device{}())
        : static_cast<uint64_t>(opt.seed);
    const unsigned eval_seed = static_cast<unsigned>(base_seed ? base_seed : 7ULL);

    const bool allow_exact_bypass =
        !opt.ro_force_sample &&
        !opt.backend &&
        !opt.ctrl_flip_z_sign &&
        !opt.ctrl_identity_select &&
        !opt.ctrl_reject_leaves;

    // Layer 1: Root B1+B2 fast path with full opt.ro_max_states.
    ReadoutOnlyM1Options root_opts;
    root_opts.max_states_l2 = opt.ro_max_states;
    root_opts.max_states_fourier = opt.ro_max_states;
    root_opts.branch_samples = 8;
    root_opts.eval_seed = eval_seed;
    root_opts.stop_on_exact_mean = allow_exact_bypass;
    auto ro_root = std::make_shared<ReadoutOnlyM1Result>(compile_readout_only_m1_prog(prog, root_opts));
    ro_meta.ro_fourier_peak_entries = ro_root->fourier_peak_entries;
    ro_meta.ro_fourier_support = ro_root->fourier_support;

    auto make_fair_result = [&](int fair_cnt, int leaves_cnt, int w_joint_root,
                                int t_after_gf) {
        CapResult res;
        res.ro_used = true;
        res.ro_eligible = true;
        res.ro_method = "fair";
        res.ro_fair_dropped = fair_cnt;
        res.ro_w_sim_max = 0;
        res.ro_leaves_total = leaves_cnt;
        res.ro_exact_mean = true;
        res.ro_exact_mu_a_hex = "0";
        res.ro_exact_mu_b_hex = "0";
        res.ro_exact_mu_exp2 = 0;
        res.ro_fourier_peak_entries = ro_root->fourier_peak_entries;
        res.ro_fourier_support = ro_root->fourier_support;
        res.t_in = prog.magic_in;
        res.t_opt = prog.magic_in;
        res.t_red = t_after_gf;
        res.reg_base = w_joint_root;
        res.probability = 0.5;
        res.nr_samples = 0;
        res.l1_norm = 0.0;
        res.worst_reg = 0;
        res.exact = true;
        res.live_max = 0;
        res.n_over_cap = 0;
        res.n_compiled = 0;
        res.rus_cap_used = opt.rus_cap;
        res.rus_max_ladders = 0;
        res.rus_sys_error_bound = 0.0;
        res.rus_stat_precision = opt.precision;
        res.rus_guarantee_valid = true;
        res.static_samples_ref_status = "not_computed";
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall0).count();
        res.plan_time_s = elapsed;
        res.total_time_s = elapsed;
        return res;
    };

    if (ro_root->method == "fair") {
        return make_fair_result(1, 1, ro_root->w_joint, prog.magic_out);
    }

    if (allow_exact_bypass && ro_root->has_exact_exp_o && ro_root->exact_mu.valid) {
        CapResult res;
        res.ro_used = true;
        res.ro_eligible = true;
        res.ro_method = (ro_root->method == "triv0") ? "triv0" : "exact_fourier";
        res.ro_fair_dropped = 0;
        res.ro_w_sim_max = 0;
        res.ro_leaves_total = 1;
        res.ro_exact_mean = true;
        res.ro_exact_mu_a_hex = ro_root->exact_mu.a_hex;
        res.ro_exact_mu_b_hex = ro_root->exact_mu.b_hex;
        res.ro_exact_mu_exp2 = ro_root->exact_mu.exp2;
        res.ro_fourier_peak_entries = ro_root->fourier_peak_entries;
        res.ro_fourier_support = ro_root->fourier_support;
        res.t_in = prog.magic_in;
        res.t_opt = prog.magic_in;
        res.t_red = prog.magic_out;
        res.reg_base = ro_root->w_joint;
        res.probability = ro_root->exact_prob1;
        res.nr_samples = 0;
        res.l1_norm = 0.0;
        res.worst_reg = 0;
        res.exact = true;
        res.live_max = 0;
        res.n_over_cap = 0;
        res.n_compiled = 0;
        res.rus_cap_used = opt.rus_cap;
        res.rus_max_ladders = 0;
        res.rus_sys_error_bound = 0.0;
        res.rus_stat_precision = opt.precision;
        res.rus_guarantee_valid = true;
        res.static_samples_ref_status = "not_computed";
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall0).count();
        res.plan_time_s = elapsed;
        res.total_time_s = elapsed;
        return res;
    }

    // Validate precision/confidence and sample count upfront for sampled paths.
    (void)ro_sample_count(1.0, opt);

    if (ro_root->method == "triv0" ||
        (ro_root->uses_custom_sampler() && ro_root->w_sim <= opt.cap)) {
        const int64_t N64 = ro_sample_count(1.0, opt);
        const int N = static_cast<int>(N64);
        const auto sampler = prepare_readout_only_m1_sampler(*ro_root);

        CapResult res;
        res.ro_used = true;
        res.ro_eligible = true;
        res.ro_method = ro_root->method;
        res.ro_fair_dropped = 0;
        res.ro_w_sim_max = ro_root->w_sim;
        res.ro_leaves_total = 1;
        res.ro_fourier_peak_entries = ro_root->fourier_peak_entries;
        res.ro_fourier_support = ro_root->fourier_support;
        res.t_in = prog.magic_in;
        res.t_opt = prog.magic_in;
        res.t_red = prog.magic_out;
        res.reg_base = ro_root->w_joint;
        res.worst_reg = ro_root->w_sim;
        res.exact = (ro_root->method != "jit_pair_contract" || ro_root->t_res_pc == 0);
        res.l1_norm = 1.0;
        res.nr_samples = N64;
        res.n_compiled = (ro_root->method == "triv0" ? 0 : 1);
        res.rus_cap_used = opt.rus_cap;
        res.rus_max_ladders = 0;
        res.rus_sys_error_bound = 0.0;
        res.rus_stat_precision = opt.precision;
        res.rus_guarantee_valid = true;
        res.plan_time_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall0).count();
        res.xi.resize(static_cast<size_t>(N), 1.0);

        const int n_thr = std::max(1, std::min(opt.num_threads, std::max(1, N)));
        std::vector<int64_t> thr_c1(static_cast<size_t>(n_thr), 0);
        std::vector<int> thr_max_ws(static_cast<size_t>(n_thr), 0);
        std::vector<int> thr_over(static_cast<size_t>(n_thr), 0);
        auto worker = [&](int tid) {
            const int64_t lo = (static_cast<int64_t>(tid) * N64) / n_thr;
            const int64_t hi = (static_cast<int64_t>(tid + 1) * N64) / n_thr;
            int64_t c1 = 0;
            int mx = 0;
            int ov = 0;
            for (int64_t s = lo; s < hi; ++s) {
                const auto sr = sample_readout_only_m1_shot(
                    sampler, ro_shot_seed(base_seed, 1ULL, static_cast<uint64_t>(s)), root_opts);
                if (sr.outcome) ++c1;
                res.xi[static_cast<size_t>(s)] = sr.outcome ? -1.0 : 1.0;
                if (sr.w_sim > mx) mx = sr.w_sim;
                if (sr.w_sim > opt.cap) ++ov;
            }
            thr_c1[static_cast<size_t>(tid)] = c1;
            thr_max_ws[static_cast<size_t>(tid)] = mx;
            thr_over[static_cast<size_t>(tid)] = ov;
        };
        if (n_thr == 1) {
            worker(0);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(n_thr));
            for (int tid = 0; tid < n_thr; ++tid) threads.emplace_back(worker, tid);
            for (auto& th : threads) th.join();
        }
        int64_t total_c1 = 0;
        int live_max = 0;
        int over_cap = 0;
        for (int tid = 0; tid < n_thr; ++tid) {
            total_c1 += thr_c1[static_cast<size_t>(tid)];
            live_max = std::max(live_max, thr_max_ws[static_cast<size_t>(tid)]);
            over_cap += thr_over[static_cast<size_t>(tid)];
        }
        res.probability = N64 > 0 ? static_cast<double>(total_c1) / static_cast<double>(N64) : 0.5;
        res.live_max = live_max;
        res.n_over_cap = over_cap;
        res.magic_min = live_max;
        res.magic_max = live_max;
        res.total_time_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall0).count();
        return res;
    }

    // Layer 2: B1 pre-discards + B2 adaptive-tree leaf stopping with FAIR_DROP.
    const PostGFProgram p_disc = strip_discards_prog(prog, ro_root->discards);
    const int n_root_disc = prog.magic_out - p_disc.magic_out;

    static constexpr double kTW[3] = {0.5, 0.5 * (1.0 - M_SQRT2), M_SQRT1_2};
    static constexpr double kTAbsW[3] = {0.5, 0.5 * (M_SQRT2 - 1.0), M_SQRT1_2};
    constexpr double kTreeTimeBudgetS = 8.0;
    constexpr int kCandLimit = 6;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration<double>(kTreeTimeBudgetS);
    bool timed_out = false;

    ReadoutOnlyM1Options node_opts;
    node_opts.max_states_l2 = std::min(opt.ro_max_states, 50000);
    node_opts.max_states_fourier = std::min(opt.ro_max_states, 50000);
    node_opts.block_max_candidates = 1500;
    node_opts.block_max_iters = 120;
    node_opts.adapt_block_max_depth = 1;
    node_opts.branch_samples = 4;
    node_opts.eval_seed = eval_seed;

    std::unordered_map<std::string, std::shared_ptr<ReadoutOnlyM1Result>> ro_cache;
    std::unordered_map<std::string, int> reg_cache;
    std::unordered_map<std::string, std::shared_ptr<RoMemoNode>> memo;

    if (p_disc.magic_out == prog.magic_out) {
        ro_cache.emplace(ro_prog_canonical_key(p_disc), ro_root);
    }

    auto get_reg = [&](const PostGFProgram& p, int bs) -> int {
        const std::string k = ro_prog_canonical_key(p);
        auto it = reg_cache.find(k);
        if (it != reg_cache.end()) return it->second;
        const int r = ro_eval_joint_reg(p, bs, eval_seed);
        reg_cache.emplace(k, r);
        return r;
    };

    auto get_ro = [&](const PostGFProgram& p) -> std::shared_ptr<ReadoutOnlyM1Result> {
        const std::string k = ro_prog_canonical_key(p);
        auto it = ro_cache.find(k);
        if (it != ro_cache.end()) return it->second;
        auto r = std::make_shared<ReadoutOnlyM1Result>(compile_readout_only_m1_prog(p, node_opts));
        ro_cache.emplace(k, r);
        return r;
    };

    auto pick_candidates = [&](const PostGFProgram& p) -> std::vector<int> {
        const int t = p.magic_out;
        if (t <= kCandLimit) {
            std::vector<int> all(static_cast<size_t>(t));
            std::iota(all.begin(), all.end(), 0);
            return all;
        }
        std::vector<std::pair<int, int>> scored;
        const int step = (t <= 16) ? 1 : std::max(1, t / 16);
        for (int u = 0; u < t; u += step) {
            if (std::chrono::steady_clock::now() > deadline) {
                timed_out = true;
                break;
            }
            const PostGFProgram b0 = virtualize_magic_event_branch(p, u, 0);
            const int r0 = get_reg(b0, 1);
            scored.emplace_back(r0, u);
        }
        std::sort(scored.begin(), scored.end());
        std::vector<int> out;
        out.reserve(std::min(static_cast<size_t>(kCandLimit), scored.size()));
        for (size_t i = 0; i < scored.size() && static_cast<int>(i) < kCandLimit; ++i) {
            out.push_back(scored[i].second);
        }
        return out;
    };

    std::function<std::shared_ptr<RoMemoNode>(const PostGFProgram&, int, int, int)> solve =
        [&](const PostGFProgram& p, int depth_left, int leaf_budget, int cur_depth)
        -> std::shared_ptr<RoMemoNode> {
        if (std::chrono::steady_clock::now() > deadline) {
            timed_out = true;
            return std::make_shared<RoMemoNode>();
        }
        const int tier = (cur_depth == 0) ? 0 : ((cur_depth == 1) ? 1 : 2);
        const std::string pkey = ro_prog_canonical_key(p);
        std::string mkey;
        mkey.reserve(pkey.size() + 16);
        mkey.append(pkey);
        mkey.push_back('#');
        mkey.append(std::to_string(depth_left));
        mkey.push_back('#');
        mkey.push_back(static_cast<char>('0' + tier));
        if (auto it = memo.find(mkey); it != memo.end()) return it->second;

        auto ro = get_ro(p);
        if (ro->method == "fair") {
            auto leaf = std::make_shared<RoMemoNode>();
            leaf->lam = 0.0;
            leaf->is_leaf = true;
            leaf->is_fair = true;
            leaf->leaves = 1;
            leaf->fair_leaves = 1;
            leaf->w_sim_max = 0;
            leaf->max_depth = 0;
            leaf->ro_res = ro;
            memo.emplace(mkey, leaf);
            return leaf;
        }
        if (ro->method == "triv0" || (ro->uses_custom_sampler() && ro->w_sim <= opt.cap)) {
            auto leaf = std::make_shared<RoMemoNode>();
            leaf->lam = 1.0;
            leaf->is_leaf = true;
            leaf->is_fair = false;
            leaf->leaves = 1;
            leaf->fair_leaves = 0;
            leaf->w_sim_max = ro->w_sim;
            leaf->max_depth = 0;
            leaf->ro_res = ro;
            memo.emplace(mkey, leaf);
            return leaf;
        }

        auto best = std::make_shared<RoMemoNode>();
        if (depth_left <= 0 || leaf_budget < 3 || p.magic_out == 0) {
            memo.emplace(mkey, best);
            return best;
        }

        std::vector<int> cands = pick_candidates(p);
        if (cur_depth >= 2 && cands.size() > 1) cands.resize(1);
        else if (cur_depth == 1 && cands.size() > 2) cands.resize(2);

        for (int u : cands) {
            if (std::chrono::steady_clock::now() > deadline) {
                timed_out = true;
                break;
            }
            const auto branches = virtualize_magic_event(p, u);
            std::array<std::shared_ptr<RoMemoNode>, 3> ch;
            double acc_lb = 0.0;
            int rem_leaves = leaf_budget;
            int tot_leaves = 0;
            int tot_fair = 0;
            int mx_ws = 0;
            int mx_d = 0;
            bool ok = true;
            for (int ty = 0; ty < 3; ++ty) {
                ch[ty] = solve(branches[ty], depth_left - 1, rem_leaves, cur_depth + 1);
                if (!std::isfinite(ch[ty]->lam)) {
                    ok = false;
                    break;
                }
                acc_lb += kTAbsW[ty] * ch[ty]->lam;
                rem_leaves -= ch[ty]->leaves;
                tot_leaves += ch[ty]->leaves;
                tot_fair += ch[ty]->fair_leaves;
                if (ch[ty]->lam > 0.0) mx_ws = std::max(mx_ws, ch[ty]->w_sim_max);
                mx_d = std::max(mx_d, ch[ty]->max_depth + 1);
                if (rem_leaves < 0 || acc_lb >= best->lam - 1e-12) {
                    ok = false;
                    break;
                }
            }
            if (ok && acc_lb < best->lam - 1e-12) {
                best = std::make_shared<RoMemoNode>();
                best->lam = acc_lb;
                best->is_leaf = false;
                best->is_fair = false;
                best->gate = u;
                best->leaves = tot_leaves;
                best->fair_leaves = tot_fair;
                best->w_sim_max = mx_ws;
                best->max_depth = mx_d;
                best->children = ch;
                if (best->lam == 0.0) break;
            }
        }
        memo.emplace(mkey, best);
        return best;
    };

    const auto root_node = solve(p_disc, opt.max_v, opt.max_leaves, 0);
    if (!std::isfinite(root_node->lam)) {
        ro_meta.ro_baseline_fallback = true;
        ro_meta.ro_method = timed_out ? "tree_timeout_fallback" : "tree_capped_fallback";
        ro_meta.ro_skip_reason = timed_out
            ? "RO adaptive tree hit time budget"
            : "RO adaptive tree hit max_v/max_leaves budget";
        CapResult out = hybrid_cap_impl(file_loc, circuit, base_opt, false);
        copy_ro_telemetry(out, ro_meta);
        return out;
    }

    const double z_eff = root_node->lam;
    if (z_eff == 0.0) {
        return make_fair_result(root_node->fair_leaves, root_node->leaves,
                                ro_root->w_joint, p_disc.magic_out);
    }

    // Strict no-regression guard: compare RO tree L1 against standard hybrid_cap plan.
    if (z_eff > 1.0 + 1e-12) {
        bool base_ok = false;
        double base_l1 = std::numeric_limits<double>::infinity();
        try {
            const CapResult base_plan = hybrid_cap_impl(file_loc, circuit, base_opt, true);
            base_ok = true;
            base_l1 = base_plan.l1_norm;
        } catch (const std::exception&) {
            base_ok = false;
        }
        if (base_ok && base_l1 < z_eff - 1e-12) {
            ro_meta.ro_baseline_fallback = true;
            ro_meta.ro_method = "baseline_l1_better";
            ro_meta.ro_fair_dropped = root_node->fair_leaves;
            ro_meta.ro_w_sim_max = root_node->w_sim_max;
            ro_meta.ro_leaves_total = root_node->leaves;
            CapResult out = hybrid_cap_impl(file_loc, circuit, base_opt, false);
            copy_ro_telemetry(out, ro_meta);
            return out;
        }
    }

    int64_t N64 = 0;
    try {
        N64 = ro_sample_count(z_eff, opt);
    } catch (const std::overflow_error&) {
        ro_meta.ro_baseline_fallback = true;
        ro_meta.ro_method = "sample_overflow_fallback";
        ro_meta.ro_fair_dropped = root_node->fair_leaves;
        ro_meta.ro_w_sim_max = root_node->w_sim_max;
        ro_meta.ro_leaves_total = root_node->leaves;
        CapResult out = hybrid_cap_impl(file_loc, circuit, base_opt, false);
        copy_ro_telemetry(out, ro_meta);
        return out;
    }

    // Flatten the chosen adaptive tree and prepare leaf samplers (deduplicating by canonical key).
    std::vector<RoFlatNode> flat;
    std::vector<std::shared_ptr<ReadoutOnlyM1Result>> leaf_results;
    std::vector<ReadoutOnlyCompiledLeafSampler> leaf_samplers;
    std::unordered_map<const ReadoutOnlyM1Result*, int> leaf_id_map;

    std::function<int(const std::shared_ptr<RoMemoNode>&)> flatten =
        [&](const std::shared_ptr<RoMemoNode>& nd) -> int {
        const int id = static_cast<int>(flat.size());
        flat.emplace_back();
        if (nd->is_leaf) {
            flat[static_cast<size_t>(id)].is_leaf = true;
            flat[static_cast<size_t>(id)].is_fair = nd->is_fair;
            flat[static_cast<size_t>(id)].sub_l1 = nd->is_fair ? 0.0 : 1.0;
            if (!nd->is_fair) {
                auto it = leaf_id_map.find(nd->ro_res.get());
                int lid = -1;
                if (it != leaf_id_map.end()) {
                    lid = it->second;
                } else {
                    lid = static_cast<int>(leaf_results.size());
                    leaf_id_map.emplace(nd->ro_res.get(), lid);
                    leaf_results.push_back(nd->ro_res);
                    leaf_samplers.push_back(prepare_readout_only_m1_sampler(*nd->ro_res));
                }
                flat[static_cast<size_t>(id)].leaf_id = lid;
            }
            return id;
        }
        flat[static_cast<size_t>(id)].gate = nd->gate;
        flat[static_cast<size_t>(id)].sub_l1 = nd->lam;
        std::array<int, 3> cids = {-1, -1, -1};
        for (int ty = 0; ty < 3; ++ty) {
            cids[ty] = flatten(nd->children[ty]);
        }
        flat[static_cast<size_t>(id)].children = cids;
        const double denom = nd->lam > 0.0 ? nd->lam : 1.0;
        const double w0 = kTAbsW[0] * flat[static_cast<size_t>(cids[0])].sub_l1 / denom;
        const double w1 = kTAbsW[1] * flat[static_cast<size_t>(cids[1])].sub_l1 / denom;
        flat[static_cast<size_t>(id)].p0 = w0;
        flat[static_cast<size_t>(id)].p01 = w0 + w1;
        return id;
    };
    (void)flatten(root_node);

    const int N = static_cast<int>(N64);
    CapResult res;
    res.ro_used = true;
    res.ro_eligible = true;
    res.ro_method = "ro_adaptive_tree";
    res.ro_fair_dropped = root_node->fair_leaves;
    res.ro_w_sim_max = root_node->w_sim_max;
    res.ro_leaves_total = root_node->leaves;
    res.ro_fourier_peak_entries = ro_root->fourier_peak_entries;
    res.ro_fourier_support = ro_root->fourier_support;
    res.t_in = prog.magic_in;
    res.t_opt = prog.magic_in;
    res.n_deleted = n_root_disc;
    res.t_red = p_disc.magic_out;
    res.reg_base = ro_root->w_joint;
    res.used_adaptive = true;
    res.adaptive_leaves = root_node->leaves;
    res.adaptive_max_depth = root_node->max_depth;
    res.adaptive_l1_total = z_eff;
    res.adaptive_ew2 = z_eff * z_eff;
    res.adaptive_w_max = std::max(1.0, z_eff);
    res.l1_norm = z_eff;
    res.nr_samples = N64;
    res.worst_reg = root_node->w_sim_max;
    res.exact = true;
    res.n_compiled = static_cast<int>(leaf_results.size());
    res.rus_cap_used = opt.rus_cap;
    res.rus_max_ladders = 0;
    res.rus_sys_error_bound = 0.0;
    res.rus_stat_precision = opt.precision;
    res.rus_guarantee_valid = true;
    res.plan_time_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wall0).count();
    res.xi.resize(static_cast<size_t>(N), 0.0);

    const int n_thr = std::max(1, std::min(opt.num_threads, std::max(1, N)));
    std::vector<long double> thr_sum(static_cast<size_t>(n_thr), 0.0L);
    std::vector<int> thr_max_ws(static_cast<size_t>(n_thr), 0);
    std::vector<int> thr_over(static_cast<size_t>(n_thr), 0);

    auto worker = [&](int tid) {
        const int64_t lo = (static_cast<int64_t>(tid) * N64) / n_thr;
        const int64_t hi = (static_cast<int64_t>(tid + 1) * N64) / n_thr;
        long double sum_xi = 0.0L;
        int mx = 0;
        int ov = 0;
        for (int64_t s = lo; s < hi; ++s) {
            const uint64_t tree_seed = ro_shot_seed(base_seed, 2ULL, static_cast<uint64_t>(s));
            std::mt19937_64 prng(tree_seed);
            int node = 0;
            int sg = 1;
            while (!flat[static_cast<size_t>(node)].is_leaf) {
                const auto& fn = flat[static_cast<size_t>(node)];
                const double u = std::generate_canonical<double, 53>(prng);
                int ty = 2;
                if (u < fn.p0 && flat[static_cast<size_t>(fn.children[0])].sub_l1 > 0.0) {
                    ty = 0;
                } else if (u < fn.p01 && flat[static_cast<size_t>(fn.children[1])].sub_l1 > 0.0) {
                    ty = 1;
                } else if (flat[static_cast<size_t>(fn.children[2])].sub_l1 <= 0.0) {
                    // Numerical boundary fallback: pick the first non-fair child.
                    for (int k = 0; k < 3; ++k) {
                        if (flat[static_cast<size_t>(fn.children[k])].sub_l1 > 0.0) {
                            ty = k;
                            break;
                        }
                    }
                }
                if (kTW[ty] < 0.0) sg = -sg;
                node = fn.children[ty];
            }
            const int lid = flat[static_cast<size_t>(node)].leaf_id;
            const auto sr = sample_readout_only_m1_shot(
                leaf_samplers[static_cast<size_t>(lid)],
                ro_shot_seed(base_seed, 3ULL, static_cast<uint64_t>(s)), node_opts);
            const double xi_val = static_cast<double>(sg) * z_eff * (sr.outcome ? -1.0 : 1.0);
            res.xi[static_cast<size_t>(s)] = xi_val;
            sum_xi += static_cast<long double>(xi_val);
            if (sr.w_sim > mx) mx = sr.w_sim;
            if (sr.w_sim > opt.cap) ++ov;
        }
        thr_sum[static_cast<size_t>(tid)] = sum_xi;
        thr_max_ws[static_cast<size_t>(tid)] = mx;
        thr_over[static_cast<size_t>(tid)] = ov;
    };

    if (n_thr == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_thr));
        for (int tid = 0; tid < n_thr; ++tid) threads.emplace_back(worker, tid);
        for (auto& th : threads) th.join();
    }
    long double total_sum = 0.0L;
    int live_max = 0;
    int over_cap = 0;
    for (int tid = 0; tid < n_thr; ++tid) {
        total_sum += thr_sum[static_cast<size_t>(tid)];
        live_max = std::max(live_max, thr_max_ws[static_cast<size_t>(tid)]);
        over_cap += thr_over[static_cast<size_t>(tid)];
    }
    const double mean_xi = N64 > 0 ? static_cast<double>(total_sum / static_cast<long double>(N64)) : 0.0;
    res.probability = 0.5 * (1.0 - mean_xi);
    res.live_max = live_max;
    res.n_over_cap = over_cap;
    res.magic_min = live_max;
    res.magic_max = live_max;
    res.total_time_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wall0).count();
    return res;
}

}  // namespace

CapResult hybrid_cap(const std::string& file_loc, const std::string& circuit, const CapOptions& opt) {
    if (opt.readout_only_m1) {
        if (opt.backend && (opt.string_shots || opt.num_threads != 1))
            throw std::invalid_argument("live backend requires one tableau worker");
        if (opt.cap < 0)
            throw std::invalid_argument("--cap: cap must be >= 0");
        const auto wall0 = std::chrono::steady_clock::now();
        return try_readout_only_m1_cap(file_loc, circuit, opt, wall0);
    }
    return hybrid_cap_impl(file_loc, circuit, opt, false);
}

static CapResult hybrid_cap_impl(const std::string& file_loc, const std::string& circuit,
                                 const CapOptions& opt, bool plan_only_no_shots) {
    if (opt.backend && (opt.string_shots || opt.num_threads != 1))
        throw std::invalid_argument("live backend requires one tableau worker");
    namespace fs = std::filesystem;
    if (opt.cap < 0)
        throw std::invalid_argument("--cap: cap must be >= 0");
    const auto wall0 = std::chrono::steady_clock::now();
    CapResult res;

    QuCirc qc(file_loc, circuit);
    const VerifyResult vr = qc.verify_input_circuit();
    if (vr.has_reset || vr.has_pauli_noise)
        throw std::invalid_argument("--cap: Task 2 does not support mid-circuit reset or stochastic Pauli noise gates");
    if (vr.mmt_count != 1)
        throw std::runtime_error("--cap: Task 2 needs exactly one readout measurement");
    const int n = vr.q_count;
    std::vector<std::string> lines = vr.circuit_list;
    int t = vr.t_count;
    res.t_in = vr.t_count + vr.n_rot + vr.n_cs + vr.n_ccz;
    res.n_rot_in = vr.n_rot;
    res.n_cs_in = vr.n_cs;
    res.n_ccz_in = vr.n_ccz;
    optimize_t_count(lines, t);
    // [rotation-frame same-axis merge] Merge commuting T/T† rotations on identical Pauli axes
    // across arbitrary Cliffords (including H); strictly unitary, zero auxiliary qubits.
    // Iterated to fixed point (each merge strictly decreases T-count, catching cascades from T+T=S).
    for (int iter = 0; iter < 16 && t >= 2; ++iter) {
        const GroupPassStats mstats = free_group_pass(lines, n, /*mode=*/1);
        if (!mstats.ran || (mstats.merged == 0 && mstats.identity_classes == 0)) break;
        t = 0;
        for (const auto& line : lines)
            if (sw(line, "t ") || sw(line, "tdg ")) ++t;
    }
    int n_rot_after_opt = 0, n_cs_after_opt = 0, n_ccz_after_opt = 0;
    for (const auto& line : lines) {
        if (sw(line, "rz(")) ++n_rot_after_opt;
        else if (sw(line, "cs ") || sw(line, "csdg ")) ++n_cs_after_opt;
        else if (sw(line, "ccz ")) ++n_ccz_after_opt;
    }
    res.t_opt = t + n_rot_after_opt + n_cs_after_opt + n_ccz_after_opt;

    // [C10] Exact block-level partial free-subgroup reduction (prop:restrict-cp) for CS/CCZ circuits
    if (opt.partial_reduce_blocks && !opt.ctrl_identity_select && (n_cs_after_opt > 0 || n_ccz_after_opt > 0)) {
        std::vector<Op> raw_ops;
        int readout_raw = -1;
        for (const auto& line : lines) {
            if (sw(line, "measure ")) { readout_raw = qubits_of(line).at(0); continue; }
            if (sw(line, "h ") || sw(line, "s ") || sw(line, "cx ") ||
                sw(line, "t ") || sw(line, "tdg ") || sw(line, "rz(") ||
                sw(line, "cs ") || sw(line, "csdg ") || sw(line, "ccz ")) {
                raw_ops.push_back(parse_op(line));
            } else if (!(sw(line, "OPENQASM") || sw(line, "include") || sw(line, "qreg") || sw(line, "creg") ||
                         sw(line, "barrier") || line.empty() || line == "\n")) {
                throw std::runtime_error("--cap: unexpected line after optimization: " + line);
            }
        }
        if (readout_raw < 0) throw std::runtime_error("--cap: readout not found");
        const auto cr0 = analyze_block_closure(n, raw_ops, readout_raw);
        if (cr0.n_reduced > 0) {
            res.n_deleted = cr0.n_deleted;
            res.n_blocks_reduced = cr0.n_reduced;
            // Drop all-free (cls == 3) blocks immediately; keep cls == 1,2 and cls == 0
            std::set<int> drop_op;
            for (const auto& b : cr0.blks) if (b.cls == 3) drop_op.insert(b.op_idx);
            std::vector<Op> base_ops;
            base_ops.reserve(raw_ops.size() - drop_op.size());
            for (int oi = 0; oi < static_cast<int>(raw_ops.size()); ++oi)
                if (!drop_op.count(oi)) base_ops.push_back(raw_ops[oi]);
            BlockClosureResult cr_base = analyze_block_closure(n, base_ops, readout_raw);
            const bool low_phys_r = opt.lower_physical_blocks && !opt.fork_order;
            const int reg_base_z = eval_branch_tableau_bound(n, base_ops, cr_base, low_phys_r, nullptr);
            int reg_base_chosen = reg_base_z;
            if (opt.complete_readouts == 3 && n >= 2 && !cr_base.U.empty()) {
                std::vector<std::string> base_lines;
                base_lines.reserve(base_ops.size());
                for (const auto& op : base_ops) base_lines.push_back(op_line(op));
                const FrameBlocks fb = extract_frame_and_blocks(n, base_lines);
                std::vector<std::vector<Pauli>> u_axes;
                u_axes.reserve(cr_base.blks.size());
                for (const auto& b : cr_base.blks) u_axes.push_back(b.eff);
                const std::vector<Pauli> extra =
                    joint_complete_paulis(n, {cr_base.IZ_end[readout_raw]}, u_axes);
                const std::vector<std::string> u_comp =
                    synthesize_unread_completion_clifford(n, {readout_raw}, fb.IX_end, fb.IZ_end, extra);
                if (!u_comp.empty()) {
                    std::vector<Op> cand_ops = base_ops;
                    for (const auto& ln : u_comp) cand_ops.push_back(parse_op(ln));
                    BlockClosureResult cr_cand = analyze_block_closure(n, cand_ops, readout_raw);
                    if (cr_cand.U.size() == cr_base.U.size() && cr_cand.n_reduced == cr_base.n_reduced) {
                        const int reg_cand = eval_branch_tableau_bound(n, cand_ops, cr_cand, low_phys_r, nullptr);
                        if (reg_cand < reg_base_z) {
                            base_ops = std::move(cand_ops);
                            cr_base = std::move(cr_cand);
                            reg_base_chosen = reg_cand;
                        }
                    }
                }
            }

            // Build ReducedPlanner over non-deleted blocks (U, plus cls==1 cascade catalysts when small)
            ReducedPlanner P;
            P.n = n;
            P.readout = readout_raw;
            P.low_phys = low_phys_r;
            P.base_ops = std::move(base_ops);
            P.op_to_u.assign(P.base_ops.size(), -1);
            const bool allow_catalyst = (cr_base.blks.size() <= 24);
            for (int bi = 0; bi < static_cast<int>(cr_base.blks.size()); ++bi) {
                const auto& b = cr_base.blks[bi];
                if (b.cls == 0) {
                    if (b.kind == 'r') ++res.n_rot_red;
                    else if (b.kind == '2' || b.kind == '3') ++res.n_cs_red;
                    else if (b.kind == 'z') ++res.n_ccz_red;
                }
                if (b.cls == 0 || (allow_catalyst && b.cls == 1)) {
                    const int g = static_cast<int>(P.u_op_idx.size());
                    P.u_op_idx.push_back(b.op_idx);
                    P.u_qp.push_back(block_qp_of(block_kind_of_char(b.kind), b.angle));
                    P.op_to_u[b.op_idx] = g;
                }
            }
            res.t_red = static_cast<int>(cr_base.U.size());
            res.reg_base = reg_base_chosen;

            // Validate precision & confidence upfront
            (void)hoeffding_samples(1.0, opt.precision, opt.confidence);

            auto static_l1sq_r = [&](const std::vector<int>& V) {
                double prod = 1.0;
                for (int g : V) prod *= P.u_qp[g].l1 * P.u_qp[g].l1;
                return prod;
            };

            AdaptiveTree chosen_tree;
            int64_t adapt_N = 0;
            bool use_adapt = false;
            if (opt.adaptive && !opt.ctrl_identity_select && res.reg_base > opt.cap) {
                AdaptiveTree tr = select_adaptive_reduced(P, opt.cap, std::min(opt.max_v, 30), opt.max_leaves);
                if (tr.complete && tr.worst_reg <= opt.cap) {
                    try {
                        adapt_N = opt.opt_sampling
                            ? binomial_zs_samples(tr.l1_total, opt.precision, opt.confidence)
                            : adaptive_samples(tr.ew2, tr.w_max,
                                               opt.precision, opt.confidence, opt.use_bennett);
                        use_adapt = true;
                        chosen_tree = std::move(tr);
                    } catch (const std::overflow_error&) {}
                }
            }

            Selection sel;
            sel.reg = res.reg_base;
            if (res.reg_base > opt.cap) {
                sel = select_robust_reduced(P, opt.cap, opt.max_v);
            }
            int64_t static_N = 0;
            bool static_valid = (sel.reg <= opt.cap);
            std::string static_status = static_valid ? "ok" : "infeasible";
            if (static_valid) {
                try {
                    const double l1sq_r = static_l1sq_r(sel.V);
                    static_N = opt.opt_sampling
                        ? binomial_zs_samples(std::sqrt(l1sq_r), opt.precision, opt.confidence)
                        : hoeffding_samples(l1sq_r, opt.precision, opt.confidence);
                } catch (const std::overflow_error&) {
                    if (!opt.adaptive) throw;
                    static_N = 0;
                    static_status = "overflow";
                }
            }
            res.static_samples_ref = static_N;
            res.static_samples_ref_status = static_status;
            if (use_adapt && !opt.ctrl_reject_leaves && static_valid && static_N > 0 && adapt_N >= static_N)
                use_adapt = false;
            if (!use_adapt && !static_valid)
                throw std::runtime_error("--cap " + std::to_string(opt.cap) + ": no virtual set found within search limits (max_v=" +
                                         std::to_string(opt.max_v) + ", max_leaves=" + std::to_string(opt.max_leaves) +
                                         ") keeping every sample's live register under the cap (model worst " +
                                         std::to_string(sel.reg) + ")");
            if (!use_adapt && static_N == 0) {
                const double l1sq_r = static_l1sq_r(sel.V);
                (void)(opt.opt_sampling
                           ? binomial_zs_samples(std::sqrt(l1sq_r), opt.precision, opt.confidence)
                           : hoeffding_samples(l1sq_r, opt.precision, opt.confidence));
            }

            int64_t plan_N = use_adapt ? adapt_N : static_N;
            const double plan_lambda_abs = use_adapt ? chosen_tree.l1_total : std::sqrt(static_l1sq_r(sel.V));
            const int max_ladders_r = max_residual_rz_in_plan(
                res.n_rot_red, use_adapt, chosen_tree, sel.V,
                [&](int g) { return g >= 0 && g < P.t_red() && P.u_qp[g].kind == BlockKind::Rz; });
            const RusBudget rb = compute_rus_budget(max_ladders_r, opt.rus_cap, plan_lambda_abs, opt.precision);
            res.rus_cap_used = opt.rus_cap;
            res.rus_max_ladders = rb.max_ladders;
            res.rus_sys_error_bound = rb.sys_error_bound;
            res.rus_stat_precision = rb.stat_precision;
            res.rus_guarantee_valid = rb.guarantee_valid;
            if (rb.guarantee_valid && rb.sys_error_bound > 0.0) {
                plan_N = use_adapt
                    ? (opt.opt_sampling
                           ? binomial_zs_samples(chosen_tree.l1_total, rb.stat_precision, opt.confidence)
                           : adaptive_samples(chosen_tree.ew2, chosen_tree.w_max,
                                              rb.stat_precision, opt.confidence, opt.use_bennett))
                    : (opt.opt_sampling
                           ? binomial_zs_samples(plan_lambda_abs, rb.stat_precision, opt.confidence)
                           : hoeffding_samples(plan_lambda_abs * plan_lambda_abs, rb.stat_precision, opt.confidence));
            }
            const int N = static_cast<int>(plan_N);
            res.nr_samples = N;
            res.used_adaptive = use_adapt;
            if (plan_only_no_shots) {
                res.worst_reg = use_adapt ? chosen_tree.worst_reg : sel.reg;
                res.l1_norm = use_adapt
                    ? (opt.opt_sampling ? chosen_tree.l1_total : std::sqrt(chosen_tree.ew2))
                    : std::sqrt(static_l1sq_r(sel.V));
                res.adaptive_l1_total = use_adapt ? chosen_tree.l1_total : res.l1_norm;
                res.plan_time_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - wall0).count();
                res.total_time_s = res.plan_time_s;
                return res;
            }

            std::mt19937 master(opt.seed == 0 ? std::random_device{}() : opt.seed);
            std::vector<std::discrete_distribution<int>> dists;
            dists.reserve(P.t_red());
            for (int g = 0; g < P.t_red(); ++g) {
                const auto& bq = P.u_qp[g];
                std::vector<double> probs(bq.terms.size());
                for (size_t i = 0; i < bq.terms.size(); ++i) probs[i] = std::fabs(bq.terms[i].w);
                dists.emplace_back(probs.begin(), probs.end());
            }
            auto ctrl_flip_r = [&](int g, int term_idx) -> bool {
                if (!opt.ctrl_flip_z_sign) return false;
                const BlockKind bk = P.u_qp[g].kind;
                if (bk == BlockKind::CS || bk == BlockKind::CSdg) return term_idx >= 4;
                if (bk == BlockKind::CCZ) return term_idx >= 8;
                return term_idx == 1;
            };

            std::vector<std::string> keys(N);
            std::vector<int> signs(N, 1);
            std::vector<double> weights(N, 1.0);
            std::vector<unsigned> seeds(N);

            if (!use_adapt) {
                res.V = sel.V;
                res.worst_reg = sel.reg;
                res.exact = sel.exact;
                res.l1_norm = std::sqrt(static_l1sq_r(sel.V));
                for (int s = 0; s < N; ++s) {
                    std::ostringstream ks;
                    int sg = 1;
                    for (size_t i = 0; i < sel.V.size(); ++i) {
                        const int g = sel.V[i];
                        const int tidx = dists[g](master);
                        double wt = P.u_qp[g].terms[tidx].w;
                        if (ctrl_flip_r(g, tidx)) wt = -wt;
                        if (wt < 0.0) sg = -sg;
                        if (i) ks << ',';
                        ks << g << ':' << tidx;
                    }
                    keys[s] = ks.str();
                    signs[s] = sg;
                    weights[s] = res.l1_norm;
                    seeds[s] = static_cast<unsigned>(master());
                }
            } else {
                res.worst_reg = chosen_tree.worst_reg;
                res.exact = true;
                res.adaptive_leaves = chosen_tree.leaves;
                res.adaptive_max_depth = chosen_tree.max_depth;
                res.adaptive_ew2 = chosen_tree.ew2;
                res.adaptive_l1_total = chosen_tree.l1_total;
                res.adaptive_l1_local = chosen_tree.l1_local;
                res.adaptive_w_max = chosen_tree.w_max;
                res.l1_norm = opt.opt_sampling ? chosen_tree.l1_total : std::sqrt(chosen_tree.ew2);
                std::vector<std::discrete_distribution<int>> node_dists;
                if (opt.opt_sampling) {
                    node_dists.resize(chosen_tree.nodes.size());
                    for (size_t nid = 0; nid < chosen_tree.nodes.size(); ++nid) {
                        const int g = chosen_tree.nodes[nid].gate;
                        if (g < 0) continue;
                        const auto& bq = P.u_qp[g];
                        std::vector<double> probs(bq.terms.size());
                        for (size_t i = 0; i < bq.terms.size(); ++i) {
                            const int cid = chosen_tree.nodes[nid].children.at(bq.terms[i].type_idx);
                            probs[i] = std::fabs(bq.terms[i].w) * chosen_tree.nodes[cid].sub_l1;
                        }
                        node_dists[nid] = std::discrete_distribution<int>(probs.begin(), probs.end());
                    }
                }
                std::vector<std::pair<int, int>> path;
                path.reserve(chosen_tree.max_depth);
                for (int s = 0; s < N; ++s) {
                    while (true) {
                        path.clear();
                        int node = 0, sg = 1, last_type = -1;
                        double w_path = opt.opt_sampling ? chosen_tree.l1_total : 1.0;
                        while (chosen_tree.nodes[node].gate >= 0) {
                            const int g = chosen_tree.nodes[node].gate;
                            const int tidx = opt.opt_sampling ? node_dists[node](master) : dists[g](master);
                            const BlockTerm& tm = P.u_qp[g].terms[tidx];
                            double wt = tm.w;
                            if (ctrl_flip_r(g, tidx)) wt = -wt;
                            if (wt < 0.0) sg = -sg;
                            if (!opt.opt_sampling) w_path *= P.u_qp[g].l1;
                            path.push_back({g, tidx});
                            last_type = tm.type_idx;
                            node = chosen_tree.nodes[node].children.at(tm.type_idx);
                        }
                        if (opt.ctrl_reject_leaves && !path.empty() && last_type > 0) continue;
                        std::sort(path.begin(), path.end());
                        std::ostringstream ks;
                        for (size_t i = 0; i < path.size(); ++i) {
                            if (i) ks << ',';
                            ks << path[i].first << ':' << path[i].second;
                        }
                        keys[s] = ks.str();
                        signs[s] = sg;
                        weights[s] = w_path;
                        seeds[s] = static_cast<unsigned>(master());
                        break;
                    }
                }
            }

            const std::vector<std::string> distinct = [&] {
                const std::set<std::string> d(keys.begin(), keys.end());
                return std::vector<std::string>(d.begin(), d.end());
            }();

            auto sample_ops_red = [&](const std::string& key, int* lowered_cnt, int* kept_m_out) {
                std::vector<int> term_of(P.t_red(), -1);
                if (!key.empty()) {
                    size_t pos = 0;
                    while (pos < key.size()) {
                        size_t comma = key.find(',', pos);
                        if (comma == std::string::npos) comma = key.size();
                        size_t colon = key.find(':', pos);
                        const int g = std::stoi(key.substr(pos, colon - pos));
                        const int tidx = std::stoi(key.substr(colon + 1, comma - colon - 1));
                        term_of[g] = tidx;
                        pos = comma + 1;
                    }
                }
                std::vector<Op> ops_s;
                ops_s.reserve(P.base_ops.size() + 32);
                for (int oi = 0; oi < static_cast<int>(P.base_ops.size()); ++oi) {
                    const int g = P.op_to_u[oi];
                    if (g >= 0 && term_of[g] >= 0) {
                        const auto& bq = P.u_qp[g];
                        const Op& op = P.base_ops[oi];
                        const int qs[3] = {op.a, op.b, op.c};
                        emit_block_term(ops_s, bq.terms.at(term_of[g]), qs, bq.k);
                    } else {
                        ops_s.push_back(P.base_ops[oi]);
                    }
                }
                int n_low = 0;
                if (P.low_phys) {
                    const auto cr_s = analyze_block_closure(n, ops_s, readout_raw);
                    std::vector<uint8_t> lmask;
                    if (!cr_s.U.empty()) {
                        (void)eval_branch_tableau_bound(n, ops_s, cr_s, true, &lmask);
                        std::set<int> lower_ops;
                        for (size_t ui = 0; ui < cr_s.U.size(); ++ui) {
                            if (lmask[ui]) {
                                lower_ops.insert(cr_s.blks[cr_s.U[ui]].op_idx);
                                ++n_low;
                            }
                        }
                        if (!lower_ops.empty()) {
                            std::vector<Op> ops_l;
                            ops_l.reserve(ops_s.size() + lower_ops.size() * 14);
                            for (int oi = 0; oi < static_cast<int>(ops_s.size()); ++oi) {
                                if (lower_ops.count(oi)) emit_lowered_block_inplace(ops_l, ops_s[oi]);
                                else ops_l.push_back(ops_s[oi]);
                            }
                            ops_s = std::move(ops_l);
                        }
                    }
                }
                if (lowered_cnt) *lowered_cnt = n_low;
                int kept_m = 0;
                for (const auto& op : ops_s) kept_m += is_magic_op(op.g);
                if (kept_m_out) *kept_m_out = kept_m;
                return ops_s;
            };
            auto ops_to_lines_red = [&](const std::vector<Op>& ops_s, int kept_m) {
                std::vector<std::string> out;
                out.reserve(ops_s.size() + 8);
                out.push_back("OPENQASM 2.0;\n");
                out.push_back("include \"qelib1.inc\";\n");
                out.push_back("qreg q_stab[" + std::to_string(n) + "];\n");
                out.push_back("creg c_stab[1];\n");
                for (const auto& op : ops_s) out.push_back(op_line(op));
                if (kept_m == 0) {
                    out.push_back("t q_stab[" + std::to_string(readout_raw) + "];\n");
                    out.push_back("tdg q_stab[" + std::to_string(readout_raw) + "];\n");
                }
                out.push_back("measure q_stab[" + std::to_string(readout_raw) + "] -> c_stab[0];\n");
                return out;
            };

            struct CompiledR {
                MsiResult msi;
                MbqcPattern pattern;
                MbqcPrefix prefix;
                int live = 0;
                int lowered = 0;
                int t_count = 0;
                int clifford_outcome = -2;  // -2 = general; -1 = uniform 50/50; 0/1 = deterministic
            };
            std::vector<CompiledR> compiled(distinct.size());
            const int n_distinct = static_cast<int>(distinct.size());
            const int n_comp_thr = std::max(1, std::min(opt.num_threads, std::max(1, n_distinct)));
            std::vector<PbcStateMbqc> probe_ws;
            probe_ws.reserve(n_comp_thr);
            for (int t = 0; t < n_comp_thr; ++t) probe_ws.emplace_back(0);

            run_in_blocks_indexed(n_distinct, n_comp_thr, [&](int tid, int i) {
                CompiledR& c = compiled[i];
                int kept_m = 0;
                const auto ops_s = sample_ops_red(distinct[i], &c.lowered, &kept_m);
                if (kept_m == 0 && !opt.string_shots) {
                    c.clifford_outcome = eval_clifford_readout_ops(n, ops_s, readout_raw);
                    c.live = 0;
                    c.t_count = 0;
                    return;
                }
                QuCirc sc = QuCirc::from_lines(ops_to_lines_red(ops_s, kept_m));
                sc.set_free_gadgets(false);
                sc.set_group_mode(3);          // --two-sided (exact free-subgroup reduction + early readouts)
                sc.set_complete_readouts(1);   // post-closure Z completion on unread qubits (thread-safe!)
                if (kept_m > 0) {
                    sc.set_skip_t_opt(true);   // [C10-C1] preserve exact lowered/block order certified by branch tableau
                    sc.set_no_t_merge(true);   // [C10-C1] match prop:cap-partial(b) single-block reduced schedule
                }
                sc.set_rus_cap(opt.rus_cap);
                c.msi = sc.msi_circuit("", "", false);
                c.t_count = c.msi.t_count;
                if (opt.string_shots) {
                    c.live = run_single_shot(c.msi, true, opt.greedy_order, 1u, SvMode::Compressed).live_peak;
                } else {
                    c.pattern = MbqcPattern::from_msi(c.msi);
                    c.msi = MsiResult{};       // release circuit_list strings once pattern is built
                    const bool use_pref = !(c.pattern.rus_mode && c.pattern.t_count > 64);
                    if (use_pref) c.prefix = build_mbqc_prefix(c.pattern);
                    c.live = run_single_shot_mbqc_fast(
                        c.pattern, c.prefix.valid ? &c.prefix : nullptr,
                        probe_ws[tid], true, opt.greedy_order, 1u, SvMode::Compressed).live_peak;
                }
            });

            std::map<std::string, int> index_of;
            int probe_over = 0;
            for (int i = 0; i < n_distinct; ++i) {
                const CompiledR& c = compiled[i];
                index_of[distinct[i]] = i;
                res.live_max = std::max(res.live_max, c.live);
                probe_over += c.live > opt.cap;
                res.n_blocks_lowered += c.lowered;
                if (i == 0) res.magic_min = res.magic_max = c.t_count;
                res.magic_min = std::min(res.magic_min, c.t_count);
                res.magic_max = std::max(res.magic_max, c.t_count);
            }
            res.n_compiled = n_distinct;

            std::vector<int> key_idx(N);
            for (int s = 0; s < N; ++s) key_idx[s] = index_of.at(keys[s]);

            res.xi.assign(N, 0.0);
            std::vector<int> shot_live(N, 0);
            std::vector<int> shot_rus_fail(N, 0);
            const int n_shot_thr = std::max(1, std::min(opt.num_threads, std::max(1, N)));
            std::vector<PbcStateMbqc> shot_ws;
            shot_ws.reserve(n_shot_thr);
            const ExecConfig ec = opt.use_exec_cfg ? opt.exec_cfg : ExecConfig::from_globals();
            for (int t = 0; t < n_shot_thr; ++t) {
                shot_ws.emplace_back(0);
                shot_ws.back().comp.pivot_policy = ec.pivot_policy;
                shot_ws.back().comp.pivot_max_age = ec.pivot_max_age;
                shot_ws.back().comp.pivot_age_weight = ec.pivot_age_weight;
                shot_ws.back().comp.pivot_horizon = ec.pivot_horizon;
            }
            if (opt.backend) {
                shot_ws.front().comp.backend = opt.backend;
                shot_ws.front().comp.backend_limit = std::min(opt.cap, std::min(63, opt.backend->max_live_qubits()));
            }
            res.plan_time_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall0).count();

            run_in_blocks_indexed(N, n_shot_thr, [&](int tid, int s) {
                const CompiledR& c = compiled[key_idx[s]];
                if (c.clifford_outcome != -2) {
                    int bit = c.clifford_outcome;
                    if (bit < 0) {
                        std::mt19937 rng(seeds[s]);
                        std::uniform_int_distribution<int> coin(0, 1);
                        bit = coin(rng);
                    }
                    res.xi[s] = signs[s] * weights[s] * (bit ? -1.0 : 1.0);
                    shot_live[s] = 0;
                    return;
                }
                const SingleShot r = opt.string_shots
                    ? run_single_shot(c.msi, false, opt.greedy_order, seeds[s], SvMode::Compressed)
                    : run_single_shot_mbqc_fast(c.pattern, c.prefix.valid ? &c.prefix : nullptr,
                                                shot_ws[tid], false, opt.greedy_order, seeds[s],
                                                SvMode::Compressed);
                const int bit = r.outcome.at(0) == '1';
                res.xi[s] = signs[s] * weights[s] * (bit ? -1.0 : 1.0);
                shot_live[s] = r.live_peak;
                shot_rus_fail[s] = r.rus_failures;
            });
            res.n_over_cap = (N == 0) ? probe_over : 0;
            for (int lv : shot_live) {
                res.live_max = std::max(res.live_max, lv);
                if (lv > opt.cap) ++res.n_over_cap;
            }
            for (int rf : shot_rus_fail) {
                res.rus_failures += rf;
                if (rf > 0) ++res.rus_failed_shots;
            }
            double p = 0.0;
            for (double x : res.xi) p += (1.0 - x) / (2.0 * N);
            res.probability = p;
            res.total_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
            return res;
        }
    }

    if (n_rot_after_opt == 0 && n_cs_after_opt == 0 && n_ccz_after_opt == 0) {
        lines = delete_free(lines, n, t, &res.n_deleted);
    } else {
        lines = delete_free_blocks(lines, n, &res.n_deleted);
    }

    // the gate body (h, s, cx, t, tdg, rz, cs, csdg, ccz) and the readout qubit
    std::vector<std::string> body;
    int readout = -1;
    int n_rot_red = 0, n_cs_red = 0, n_ccz_red = 0;
    for (const auto& line : lines) {
        if (sw(line, "measure ")) { readout = qubits_of(line).at(0); continue; }
        if (sw(line, "h ") || sw(line, "s ") || sw(line, "cx ") ||
            sw(line, "t ") || sw(line, "tdg ") || sw(line, "rz(") ||
            sw(line, "cs ") || sw(line, "csdg ") || sw(line, "ccz ")) {
            body.push_back(line);
            if (sw(line, "rz(")) ++n_rot_red;
            else if (sw(line, "cs ") || sw(line, "csdg ")) ++n_cs_red;
            else if (sw(line, "ccz ")) ++n_ccz_red;
        } else if (!(sw(line, "OPENQASM") || sw(line, "include") || sw(line, "qreg") || sw(line, "creg") ||
                     sw(line, "barrier")))
            throw std::runtime_error("--cap: unexpected line after optimization: " + line);
    }
    if (readout < 0) throw std::runtime_error("--cap: readout not found");
    res.n_rot_red = n_rot_red;
    res.n_cs_red = n_cs_red;
    res.n_ccz_red = n_ccz_red;

    // model with every qubit read (default: optimal joint completion, Paper 1 Thm 3.2), order pi, selection
    CapModel M(body, n);
    const bool low_phys = opt.lower_physical_blocks && M.has_multi_block() && !opt.fork_order;
    std::vector<int> order = M.best_order(opt.beam_width, low_phys);
    maybe_apply_joint_completion(n, {readout}, opt, low_phys, body, M, order, res.reg_base);
    res.t_red = M.t();

    auto static_l1sq = [&](const std::vector<int>& V) {
        double prod = 1.0;
        for (int g : V) prod *= M.l1(g) * M.l1(g);
        return prod;
    };

    // Validate precision & confidence upfront (before any heavy tree search or allocation)
    (void)hoeffding_samples(1.0, opt.precision, opt.confidence);

    // Optional adaptive decision-tree selection (Theorem thm:adaptive):
    const bool use_hw_opt = opt.hw_cost.enabled() || opt.over_cap_budget > 0;
    HwVirtCost eff_hw = opt.hw_cost;
    if (opt.over_cap_budget > 0 && eff_hw.w_cx == 0.0 && eff_hw.w_age == 0.0 && eff_hw.w_fb == 0.0) {
        eff_hw.w_cx = 0.15;
        eff_hw.w_age = 0.10;
        eff_hw.w_fb = 0.25;
    }
    const HwVirtCost* hw_ptr = use_hw_opt ? &eff_hw : nullptr;
    const auto ghw = use_hw_opt ? compute_gate_hw_metrics(M, eff_hw.profile)
                                : std::vector<GateHwMetrics>{};
    long base_area = 0;
    {
        const auto bp = M.t() ? M.plain_profile(order) : std::vector<int>{};
        for (int x : bp) base_area += x;
    }
    if (use_hw_opt) {
        res.hw_cost_before = eval_hw_cost(M, ghw, eff_hw, opt.cap, res.reg_base, base_area, 0.0, order);
        res.hw_cost_after = res.hw_cost_before;
    }

    AdaptiveTree chosen_tree;
    int64_t adapt_N = 0;
    bool use_adapt = false;
    int best_adapt_leaves = 0;
    double best_adapt_ew2 = 0.0;
    if (opt.adaptive && !opt.ctrl_identity_select && res.reg_base > opt.cap) {
        const int dlim = std::min(opt.max_v, 48);
        int leaf_cap = opt.max_leaves;
        std::vector<std::pair<bool, bool>> modes = {{false, false}, {true, false}};
        if (M.has_non_t()) modes.push_back({true, true});
        for (auto [ex_key, ang_key] : modes) {
            AdaptiveTree tr = select_adaptive(M, order, opt.cap, dlim, leaf_cap, ex_key, ang_key, low_phys, hw_ptr);
            if (!tr.complete || tr.worst_reg > opt.cap) continue;
            int64_t n_cand = 0;
            try {
                n_cand = opt.opt_sampling
                    ? binomial_zs_samples(tr.l1_total, opt.precision, opt.confidence)
                    : adaptive_samples(tr.ew2, tr.w_max,
                                       opt.precision, opt.confidence, opt.use_bennett);
            } catch (const std::overflow_error&) {
                continue;
            }
            if (!use_adapt || n_cand < adapt_N) {
                use_adapt = true;
                adapt_N = n_cand;
                chosen_tree = std::move(tr);
                best_adapt_leaves = chosen_tree.leaves;
                best_adapt_ew2 = chosen_tree.ew2;
                if (!M.has_non_t()) leaf_cap = std::min(leaf_cap, best_adapt_leaves);
            }
        }
    }

    // Build static robust selection (also try cost-aware / beam-guided / hw-aware greedy)
    Selection sel;
    sel.reg = res.reg_base;
    int rob_lim = opt.max_v;
    bool static_search_limited = false;
    if (res.reg_base > opt.cap) {
        if (use_adapt && !hw_ptr && best_adapt_ew2 >= 1.0) {
            if (!M.has_non_t()) {
                int lg = 0;
                while ((1 << (lg + 1)) <= best_adapt_leaves) ++lg;
                rob_lim = std::min(opt.max_v, lg + 1);
            } else {
                double min_l1sq = 1e9;
                for (int g = 0; g < M.t(); ++g) min_l1sq = std::min(min_l1sq, M.l1(g) * M.l1(g));
                if (min_l1sq > 1.0 + 1e-6) {
                    const int bound_v = static_cast<int>(std::floor(std::log(best_adapt_ew2) / std::log(min_l1sq))) + 1;
                    rob_lim = std::min(opt.max_v, std::max(1, bound_v));
                }
            }
            static_search_limited = (rob_lim < opt.max_v);
        }
        sel = opt.ctrl_identity_select ? select_identity(M, order, opt.cap, low_phys)
                                       : select_robust(M, order, opt.cap, rob_lim, false, low_phys, hw_ptr);
        if (!opt.ctrl_identity_select && M.has_non_t() && !hw_ptr) {
            Selection sel_ang = select_robust(M, order, opt.cap, rob_lim, true, low_phys, nullptr);
            const bool ang_ok = (sel_ang.reg <= opt.cap);
            const bool std_ok = (sel.reg <= opt.cap);
            if (ang_ok && (!std_ok || static_l1sq(sel_ang.V) < static_l1sq(sel.V) - 1e-12)) {
                sel = std::move(sel_ang);
            }
        }
        if (!opt.ctrl_identity_select && (opt.max_v > 16 || opt.robust_beam_width > 1 || hw_ptr != nullptr)) {
            Selection sel_b = select_robust_beam(
                M, order, opt.cap, rob_lim, std::max(1, opt.robust_beam_width),
                M.has_non_t(), low_phys, hw_ptr);
            const bool b_ok = (sel_b.reg <= opt.cap);
            const bool s_ok = (sel.reg <= opt.cap);
            if (b_ok) {
                if (!s_ok) {
                    sel = std::move(sel_b);
                } else if (hw_ptr) {
                    const auto rb = rest(order, sel_b.V);
                    const auto rs = rest(order, sel.V);
                    const auto wb = worst(M, sel_b.V, rb, low_phys);
                    const auto ws = worst(M, sel.V, rs, low_phys);
                    const double jb = eval_hw_cost(M, ghw, eff_hw, opt.cap, wb.reg, wb.area, log_l1sq_of(M, sel_b.V), rb);
                    const double js = eval_hw_cost(M, ghw, eff_hw, opt.cap, ws.reg, ws.area, log_l1sq_of(M, sel.V), rs);
                    if (jb < js - 1e-12) sel = std::move(sel_b);
                } else if (static_l1sq(sel_b.V) < static_l1sq(sel.V) - 1e-12) {
                    sel = std::move(sel_b);
                }
            } else if (!s_ok && sel_b.reg < sel.reg) {
                sel = std::move(sel_b);
            }
        }
    } else if (!opt.ctrl_identity_select && opt.over_cap_budget > 0) {
        // Noise-driven over-cap virtualization: trade bounded L1 multiplier for strictly lower J(V).
        double cur_j = res.hw_cost_before;
        double cur_l1 = 1.0;
        for (int step = 0; step < opt.over_cap_budget; ++step) {
            int bj = -1;
            double best_j = cur_j - 1e-9;
            int best_reg = sel.reg;
            bool best_ex = sel.exact;
            for (int j : order) {
                if (std::find(sel.V.begin(), sel.V.end(), j) != sel.V.end()) continue;
                const double cand_l1 = cur_l1 * M.l1(j);
                if (cand_l1 > opt.over_cap_max_l1 + 1e-12) continue;
                auto V2 = sel.V;
                V2.push_back(j);
                const auto rem2 = rest(order, V2);
                const Worst w2 = worst(M, V2, rem2, low_phys);
                const double jc = eval_hw_cost(M, ghw, eff_hw, opt.cap, w2.reg, w2.area,
                                               log_l1sq_of(M, V2), rem2);
                if (jc < best_j) {
                    best_j = jc;
                    bj = j;
                    best_reg = w2.reg;
                    best_ex = w2.exact;
                }
            }
            if (bj < 0) break;
            sel.V.push_back(bj);
            cur_l1 *= M.l1(bj);
            cur_j = best_j;
            sel.reg = best_reg;
            sel.exact = sel.exact && best_ex;
            ++res.over_cap_virtualized;
        }
        res.hw_cost_after = cur_j;
    }
    if (use_hw_opt && res.reg_base > opt.cap && !use_adapt) {
        const auto rem_s = rest(order, sel.V);
        const Worst ws = worst(M, sel.V, rem_s, low_phys);
        res.hw_cost_after = eval_hw_cost(M, ghw, eff_hw, opt.cap, ws.reg, ws.area,
                                         log_l1sq_of(M, sel.V), rem_s);
    }

    int64_t static_N = 0;
    bool static_valid = (opt.ctrl_identity_select || sel.reg <= opt.cap);
    std::string static_status = static_valid ? "ok" : (static_search_limited ? "search_limited" : "infeasible");
    if (static_valid) {
        const double l1sq_s = static_l1sq(sel.V);
        try {
            static_N = opt.opt_sampling
                ? binomial_zs_samples(std::sqrt(l1sq_s), opt.precision, opt.confidence)
                : hoeffding_samples(l1sq_s, opt.precision, opt.confidence);
        } catch (const std::overflow_error&) {
            if (!opt.adaptive) throw;
            static_N = 0;
            static_status = "overflow";
        }
    }
    res.static_samples_ref = static_N;
    res.static_samples_ref_status = static_status;
    res.static_samples_ref_max_v = (res.reg_base > opt.cap) ? rob_lim : 0;

    // Also try pruning the static robust tree if static succeeded within exact range
    if (opt.adaptive && !opt.ctrl_identity_select && res.reg_base > opt.cap &&
        sel.reg <= opt.cap) {
        bool can_prune = true;
        if (!M.has_multi_block()) can_prune = (static_cast<int>(sel.V.size()) <= 14);
        else {
            long np = 1;
            for (int g : sel.V) {
                if (np > 8192 / std::max(M.n_types(g), 1)) { can_prune = false; break; }
                np *= M.n_types(g);
            }
        }
        if (can_prune) {
            AdaptiveTree pt = prune_static_tree(M, order, sel.V, opt.cap, low_phys);
            if (pt.complete && pt.worst_reg <= opt.cap) {
                try {
                    const int64_t n_pt = opt.opt_sampling
                        ? binomial_zs_samples(pt.l1_total, opt.precision, opt.confidence)
                        : adaptive_samples(pt.ew2, pt.w_max,
                                           opt.precision, opt.confidence, opt.use_bennett);
                    if (!use_adapt || n_pt < adapt_N) {
                        use_adapt = true;
                        adapt_N = n_pt;
                        chosen_tree = std::move(pt);
                    }
                } catch (const std::overflow_error&) {}
            }
        }
    }
    if (use_adapt && static_valid && static_N > 0 && adapt_N >= static_N) {
        use_adapt = false;
    }

    if (!use_adapt && !static_valid)
        throw std::runtime_error("--cap " + std::to_string(opt.cap) + ": no virtual set found within search limits (max_v=" +
                                 std::to_string(opt.max_v) + ", max_leaves=" + std::to_string(opt.max_leaves) +
                                 ") keeping every sample's live register under the cap (model worst " +
                                 std::to_string(sel.reg) + ")");
    if (use_hw_opt && use_adapt) {
        const double log_l1sq_tree = 2.0 * std::log(std::max(1.0, chosen_tree.l1_total));
        // Evaluate worst-branch hardware cost proxy over remaining (non-root-virtualized) schedule.
        std::vector<int> root_v;
        if (!chosen_tree.nodes.empty() && chosen_tree.nodes[0].gate >= 0)
            root_v.push_back(chosen_tree.nodes[0].gate);
        const auto rem_t = rest(order, root_v);
        const Worst wt = worst(M, root_v, rem_t, low_phys);
        res.hw_cost_after = eval_hw_cost(M, ghw, eff_hw, opt.cap, chosen_tree.worst_reg,
                                         wt.area, log_l1sq_tree, rem_t);
    }
    if (!use_adapt && static_N == 0) {
        const double l1sq_s = static_l1sq(sel.V);
        (void)(opt.opt_sampling
                   ? binomial_zs_samples(std::sqrt(l1sq_s), opt.precision, opt.confidence)
                   : hoeffding_samples(l1sq_s, opt.precision, opt.confidence));
    }

    int64_t plan_N = use_adapt ? adapt_N : static_N;
    const double plan_lambda_abs = use_adapt ? chosen_tree.l1_total : std::sqrt(static_l1sq(sel.V));
    const int max_ladders_m = max_residual_rz_in_plan(
        res.n_rot_red, use_adapt, chosen_tree, sel.V,
        [&](int g) { return g >= 0 && g < M.t() && M.block_qp(g).kind == BlockKind::Rz; });
    const RusBudget rb = compute_rus_budget(max_ladders_m, opt.rus_cap, plan_lambda_abs, opt.precision);
    res.rus_cap_used = opt.rus_cap;
    res.rus_max_ladders = rb.max_ladders;
    res.rus_sys_error_bound = rb.sys_error_bound;
    res.rus_stat_precision = rb.stat_precision;
    res.rus_guarantee_valid = rb.guarantee_valid;
    if (rb.guarantee_valid && rb.sys_error_bound > 0.0) {
        plan_N = use_adapt
            ? (opt.opt_sampling
                   ? binomial_zs_samples(chosen_tree.l1_total, rb.stat_precision, opt.confidence)
                   : adaptive_samples(chosen_tree.ew2, chosen_tree.w_max,
                                      rb.stat_precision, opt.confidence, opt.use_bennett))
            : (opt.opt_sampling
                   ? binomial_zs_samples(plan_lambda_abs, rb.stat_precision, opt.confidence)
                   : hoeffding_samples(plan_lambda_abs * plan_lambda_abs, rb.stat_precision, opt.confidence));
    }
    const int N = static_cast<int>(plan_N);
    res.nr_samples = N;
    res.used_adaptive = use_adapt;
    if (plan_only_no_shots) {
        res.worst_reg = use_adapt ? chosen_tree.worst_reg : sel.reg;
        res.l1_norm = use_adapt
            ? (opt.opt_sampling ? chosen_tree.l1_total : std::sqrt(chosen_tree.ew2))
            : std::sqrt(static_l1sq(sel.V));
        res.adaptive_l1_total = use_adapt ? chosen_tree.l1_total : res.l1_norm;
        res.plan_time_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall0).count();
        res.total_time_s = res.plan_time_s;
        return res;
    }

    std::mt19937 master(opt.seed == 0 ? std::random_device{}() : opt.seed);
    std::vector<std::discrete_distribution<int>> dists;
    dists.reserve(M.t());
    for (int g = 0; g < M.t(); ++g) {
        const auto& bq = M.block_qp(g);
        std::vector<double> probs(bq.terms.size());
        for (size_t i = 0; i < bq.terms.size(); ++i) probs[i] = std::fabs(bq.terms[i].w);
        dists.emplace_back(probs.begin(), probs.end());
    }
    auto ctrl_flip_term = [&](int g, int term_idx) -> bool {
        if (!opt.ctrl_flip_z_sign) return false;
        const BlockKind bk = M.block_qp(g).kind;
        if (bk == BlockKind::CS || bk == BlockKind::CSdg) return term_idx >= 4;
        if (bk == BlockKind::CCZ) return term_idx >= 8;
        return term_idx == 1;
    };

    std::vector<std::string> keys(N);
    std::vector<int> signs(N, 1);
    std::vector<double> weights(N, 1.0);
    std::vector<unsigned> seeds(N);

    const int v = static_cast<int>(sel.V.size());
    if (!use_adapt) {
        res.V = sel.V;
        res.worst_reg = sel.reg;
        res.exact = sel.exact;
        const double l1sq = static_l1sq(sel.V);
        res.l1_norm = std::sqrt(l1sq);
        for (int s = 0; s < N; ++s) {
            std::ostringstream ks;
            int sg = 1;
            for (int i = 0; i < v; ++i) {
                const int g = sel.V[i];
                const int tidx = dists[g](master);
                double wt = M.block_qp(g).terms[tidx].w;
                if (ctrl_flip_term(g, tidx)) wt = -wt;
                if (wt < 0.0) sg = -sg;
                if (i) ks << ',';
                ks << g << ':' << tidx;
            }
            keys[s] = ks.str();
            signs[s] = sg;
            weights[s] = res.l1_norm;
            seeds[s] = static_cast<unsigned>(master());
        }
    } else {
        res.worst_reg = chosen_tree.worst_reg;
        res.exact = true;
        res.adaptive_leaves = chosen_tree.leaves;
        res.adaptive_max_depth = chosen_tree.max_depth;
        res.adaptive_ew2 = chosen_tree.ew2;
        res.adaptive_l1_total = chosen_tree.l1_total;
        res.adaptive_l1_local = chosen_tree.l1_local;
        res.adaptive_w_max = chosen_tree.w_max;
        res.l1_norm = opt.opt_sampling ? chosen_tree.l1_total : std::sqrt(chosen_tree.ew2);
        std::vector<std::discrete_distribution<int>> node_dists;
        if (opt.opt_sampling) {
            node_dists.resize(chosen_tree.nodes.size());
            for (size_t nid = 0; nid < chosen_tree.nodes.size(); ++nid) {
                const int g = chosen_tree.nodes[nid].gate;
                if (g < 0) continue;
                const auto& bq = M.block_qp(g);
                std::vector<double> probs(bq.terms.size());
                for (size_t i = 0; i < bq.terms.size(); ++i) {
                    const int cid = chosen_tree.nodes[nid].children.at(bq.terms[i].type_idx);
                    probs[i] = std::fabs(bq.terms[i].w) * chosen_tree.nodes[cid].sub_l1;
                }
                node_dists[nid] = std::discrete_distribution<int>(probs.begin(), probs.end());
            }
        }
        std::vector<std::pair<int, int>> path;
        path.reserve(chosen_tree.max_depth);
        for (int s = 0; s < N; ++s) {
            while (true) {
                path.clear();
                int node = 0;
                int sg = 1;
                double w_path = opt.opt_sampling ? chosen_tree.l1_total : 1.0;
                int last_type = -1;
                while (chosen_tree.nodes[node].gate >= 0) {
                    const int g = chosen_tree.nodes[node].gate;
                    const int tidx = opt.opt_sampling ? node_dists[node](master) : dists[g](master);
                    const BlockTerm& tm = M.block_qp(g).terms[tidx];
                    double wt = tm.w;
                    if (ctrl_flip_term(g, tidx)) wt = -wt;
                    if (wt < 0.0) sg = -sg;
                    if (!opt.opt_sampling) w_path *= M.l1(g);
                    path.push_back({g, tidx});
                    last_type = tm.type_idx;
                    node = chosen_tree.nodes[node].children.at(tm.type_idx);
                }
                // Control K1 (hybrid.tex): rejecting leaves conditions the distribution -> bias
                if (opt.ctrl_reject_leaves && !path.empty() && last_type > 0) continue;
                std::sort(path.begin(), path.end());
                std::ostringstream ks;
                for (size_t i = 0; i < path.size(); ++i) {
                    if (i) ks << ',';
                    ks << path[i].first << ':' << path[i].second;
                }
                keys[s] = ks.str();
                signs[s] = sg;
                weights[s] = w_path;
                seeds[s] = static_cast<unsigned>(master());
                break;
            }
        }
    }

    // compile every distinct sample circuit once
    const std::string dir = file_loc + "output/cap_samples/";
    fs::create_directories(dir);

    // record of the selection (reproducibility; read by the Python cross-checks)
    {
        std::ofstream f(dir + circuit + "_cap_body.qasm");
        f << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q_stab[" << n << "];\ncreg c_stab[" << n << "];\n";
        for (const auto& line : body) f << line;
        f << "measure q_stab[" << readout << "] -> c_stab[0];\n";
        int c = 1;
        for (int q = 0; q < n; ++q)
            if (q != readout) f << "measure q_stab[" << q << "] -> c_stab[" << c++ << "];\n";
        std::ofstream g(dir + circuit + "_cap_model.txt");
        g << "cap " << opt.cap << "\nt_red " << M.t() << "\nreg_base " << res.reg_base << "\norder";
        for (int j : order) g << " " << j;
        if (!use_adapt) {
            g << "\nV";
            for (int j : sel.V) g << " " << j;
            g << "\nworst " << sel.reg << " exact " << sel.exact << "\n";
            if (!M.has_multi_block() && v <= 16 && M.t() > 0) {
                std::vector<uint32_t> pats(1u << v);
                for (uint32_t b = 0; b < pats.size(); ++b) pats[b] = b;
                const auto P = M.profiles(sel.V, rest(order, sel.V), pats);
                for (uint32_t b = 0; b < pats.size(); ++b) g << "pattern " << b << " register " << register_of(P[b]) << "\n";
            }
        } else {
            g << "\nadaptive_leaves " << chosen_tree.leaves
              << " max_depth " << chosen_tree.max_depth
              << " worst " << chosen_tree.worst_reg << "\n";
        }
    }
    const std::vector<std::string> distinct = [&] {
        const std::set<std::string> d(keys.begin(), keys.end());
        return std::vector<std::string>(d.begin(), d.end());      // sorted, as std::set iterates
    }();
    const std::string name = circuit + "_cap_sample";
    // Pre-parse body once (avoids re-parsing every line for every distinct QPD key).
    std::vector<Op> body_ops;
    body_ops.reserve(body.size());
    for (const auto& line : body) body_ops.push_back(parse_op(line));

    // the sample circuit of a canonical "g:tidx,..." key, as Op list (and OpenQASM line helper)
    auto sample_ops = [&](const std::string& key, int* lowered_cnt = nullptr, int* kept_b_out = nullptr) {
        std::vector<int> term_of(M.t(), -1);
        if (!key.empty()) {
            size_t pos = 0;
            while (pos < key.size()) {
                size_t comma = key.find(',', pos);
                if (comma == std::string::npos) comma = key.size();
                size_t colon = key.find(':', pos);
                const int g = std::stoi(key.substr(pos, colon - pos));
                const int tidx = std::stoi(key.substr(colon + 1, comma - colon - 1));
                term_of[g] = tidx;
                pos = comma + 1;
            }
        }
        std::vector<Op> ops;
        ops.reserve(body_ops.size() + 32);
        int bj = 0;
        for (const Op& op : body_ops) {
            if (is_magic_op(op.g)) {
                const int gidx = bj++;
                const int tidx = term_of[gidx];
                if (tidx >= 0) {
                    const BlockQP& bq = M.block_qp(gidx);
                    const int qs[3] = {op.a, op.b, op.c};
                    emit_block_term(ops, bq.terms.at(tidx), qs, bq.k);
                    continue;
                }
            }
            ops.push_back(op);
        }
        int kept_b = 0;
        for (const auto& op : ops) kept_b += is_magic_op(op.g);
        int n_low = 0;
        if (!opt.fork_order && kept_b > 0) {
            std::vector<int> ren(M.t(), -1);
            int c = 0;
            for (int j = 0; j < M.t(); ++j) if (term_of[j] < 0) ren[j] = c++;
            std::vector<int> order2, rem_orig, V_orig;
            std::vector<uint8_t> pat_orig;
            for (int j : order) {
                if (term_of[j] < 0) {
                    order2.push_back(ren[j]);
                    rem_orig.push_back(j);
                } else {
                    V_orig.push_back(j);
                    pat_orig.push_back(static_cast<uint8_t>(M.block_qp(j).terms.at(term_of[j]).type_idx));
                }
            }
            std::vector<uint8_t> lower_mask;
            if (low_phys) {
                std::vector<std::vector<int>> mids;
                const auto profs = M.profiles_blocks(V_orig, rem_orig, {pat_orig}, 0, &mids);
                lower_mask.assign(rem_orig.size(), 0);
                for (size_t i = 0; i < rem_orig.size(); ++i) {
                    const int kb = M.block_size(rem_orig[i]);
                    if (kb >= 2 && mids[0][i] + 1 < profs[0][i] + kb) {
                        lower_mask[i] = 1;
                        ++n_low;
                    }
                }
            }
            ops = resynth_pinned(n, ops, order2, lower_mask);
        }
        if (lowered_cnt) *lowered_cnt = n_low;
        if (kept_b_out) *kept_b_out = kept_b;
        return ops;
    };
    auto ops_to_lines = [&](const std::vector<Op>& ops, int kept_b) {
        std::vector<std::string> out;
        out.reserve(ops.size() + static_cast<size_t>(n) + 8);
        out.push_back("OPENQASM 2.0;\n");
        out.push_back("include \"qelib1.inc\";\n");
        out.push_back("qreg q_stab[" + std::to_string(n) + "];\n");
        out.push_back("creg c_stab[" + std::to_string(n) + "];\n");
        for (const auto& op : ops) out.push_back(op_line(op));
        if (kept_b == 0) {
            out.push_back("t q_stab[" + std::to_string(readout) + "];\n");
            out.push_back("tdg q_stab[" + std::to_string(readout) + "];\n");
        }
        out.push_back("measure q_stab[" + std::to_string(readout) + "] -> c_stab[0];\n");
        int c = 1;
        for (int q = 0; q < n; ++q)
            if (q != readout)
                out.push_back("measure q_stab[" + std::to_string(q) + "] -> c_stab[" + std::to_string(c++) + "];\n");
        return out;
    };
    struct Compiled {
        MsiResult msi;
        MbqcPattern pattern;
        MbqcPrefix prefix;
        int live = 0;
        int lowered = 0;
        int t_count = 0;
        int clifford_outcome = -2;  // -2 = general; -1 = uniform 50/50; 0/1 = deterministic
    };
    std::vector<Compiled> compiled(distinct.size());
    const int n_distinct = static_cast<int>(distinct.size());
    const int n_comp_thr = std::max(1, std::min(opt.num_threads, std::max(1, n_distinct)));
    std::vector<PbcStateMbqc> probe_ws;
    probe_ws.reserve(n_comp_thr);
    for (int t = 0; t < n_comp_thr; ++t) probe_ws.emplace_back(0);

    run_in_blocks_indexed(n_distinct, n_comp_thr, [&](int tid, int i) {
        Compiled& c = compiled[i];
        int kept_b = 0;
        const auto ops = sample_ops(distinct[i], &c.lowered, &kept_b);
        if (kept_b == 0 && !opt.string_shots) {
            c.clifford_outcome = eval_clifford_readout_ops(n, ops, readout);
            c.live = 0;
            c.t_count = 0;
            return;
        }
        QuCirc sc = QuCirc::from_lines(ops_to_lines(ops, kept_b));
        sc.set_free_gadgets(false);
        sc.set_group_mode(opt.fork_order ? 4 : 3);   // forced order: --two-sided on the resynthesized sample
        // resynth_pinned wraps every gate in h; h; fences to block t_opt anyway; skipping t_opt
        // avoids pointless phase-poly/CNOT synthesis on thousands of distinct QPD sample circuits.
        if (!opt.fork_order && kept_b > 0) sc.set_skip_t_opt(true);
        sc.set_rus_cap(opt.rus_cap);
        c.msi = sc.msi_circuit("", "", false);
        c.t_count = c.msi.t_count;
        if (opt.string_shots) {
            c.live = run_single_shot(c.msi, true, opt.greedy_order, 1u, SvMode::Compressed).live_peak;
        } else {
            c.pattern = MbqcPattern::from_msi(c.msi);
            c.msi = MsiResult{};       // release circuit_list strings once pattern is built
            const bool use_pref = !(c.pattern.rus_mode && c.pattern.t_count > 64);
            if (use_pref) c.prefix = build_mbqc_prefix(c.pattern);
            c.live = run_single_shot_mbqc_fast(
                c.pattern, c.prefix.valid ? &c.prefix : nullptr,
                probe_ws[tid], true, opt.greedy_order, 1u, SvMode::Compressed).live_peak;
        }
    });
    {
        std::ofstream f(dir + name + ".qasm");       // the last one, kept for inspection
        if (n_distinct > 0) {
            int kept_last = 0;
            const auto ops_last = sample_ops(distinct.back(), nullptr, &kept_last);
            for (const auto& ln : ops_to_lines(ops_last, kept_last)) f << ln;
        }
    }
    std::map<std::string, int> index_of;
    int probe_over = 0;
    for (int i = 0; i < n_distinct; ++i) {
        const Compiled& c = compiled[i];
        index_of[distinct[i]] = i;
        res.live_max = std::max(res.live_max, c.live);
        probe_over += c.live > opt.cap;
        res.n_blocks_lowered += c.lowered;
        if (i == 0) res.magic_min = res.magic_max = c.t_count;
        res.magic_min = std::min(res.magic_min, c.t_count);
        res.magic_max = std::max(res.magic_max, c.t_count);
    }
    res.n_compiled = n_distinct;

    std::vector<int> key_idx(N);
    for (int s = 0; s < N; ++s) key_idx[s] = index_of.at(keys[s]);

    // one shot per sample
    res.xi.assign(N, 0.0);
    std::vector<int> shot_live(N, 0);
    std::vector<int> shot_rus_fail(N, 0);
    const int n_shot_thr = std::max(1, std::min(opt.num_threads, std::max(1, N)));
    std::vector<PbcStateMbqc> shot_ws;
    shot_ws.reserve(n_shot_thr);
    const ExecConfig ec = opt.use_exec_cfg ? opt.exec_cfg : ExecConfig::from_globals();
    for (int t = 0; t < n_shot_thr; ++t) {
        shot_ws.emplace_back(0);
        shot_ws.back().comp.pivot_policy = ec.pivot_policy;
        shot_ws.back().comp.pivot_max_age = ec.pivot_max_age;
        shot_ws.back().comp.pivot_age_weight = ec.pivot_age_weight;
        shot_ws.back().comp.pivot_horizon = ec.pivot_horizon;
    }
    if (opt.backend) {
        shot_ws.front().comp.backend = opt.backend;
        shot_ws.front().comp.backend_limit = std::min(opt.cap, std::min(63, opt.backend->max_live_qubits()));
    }
    res.plan_time_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wall0).count();

    // [review 2026-12-05, bug 7] run_in_blocks_indexed: same block partition; each worker reuses its workspace.
    run_in_blocks_indexed(N, n_shot_thr, [&](int tid, int s) {
        const Compiled& c = compiled[key_idx[s]];
        if (c.clifford_outcome != -2) {
            int bit = c.clifford_outcome;
            if (bit < 0) {
                std::mt19937 rng(seeds[s]);
                std::uniform_int_distribution<int> coin(0, 1);
                bit = coin(rng);
            }
            res.xi[s] = signs[s] * weights[s] * (bit ? -1.0 : 1.0);
            shot_live[s] = 0;
            return;
        }
        const SingleShot r = opt.string_shots
            ? run_single_shot(c.msi, false, opt.greedy_order, seeds[s], SvMode::Compressed)
            : run_single_shot_mbqc_fast(c.pattern, c.prefix.valid ? &c.prefix : nullptr,
                                        shot_ws[tid], false, opt.greedy_order, seeds[s],
                                        SvMode::Compressed);
        const int bit = r.outcome.at(0) == '1';
        res.xi[s] = signs[s] * weights[s] * (bit ? -1.0 : 1.0);
        shot_live[s] = r.live_peak;
        shot_rus_fail[s] = r.rus_failures;
    });
    res.n_over_cap = (N == 0) ? probe_over : 0;
    for (int lv : shot_live) {
        res.live_max = std::max(res.live_max, lv);
        if (lv > opt.cap) ++res.n_over_cap;
    }
    for (int rf : shot_rus_fail) {
        res.rus_failures += rf;
        if (rf > 0) ++res.rus_failed_shots;
    }
    double p = 0;
    for (double x : res.xi) p += (1.0 - x) / (2.0 * N);
    res.probability = p;
    res.total_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    return res;
}

// ---------- [Session 4] Multi-observable batch Task 2 ----------

namespace {

int eval_clifford_zmask_ops(int n, const std::vector<Op>& ops, const std::vector<int>& z_qubits) {
    if (z_qubits.empty()) return 0;
    std::vector<uint8_t> x(n, 0), z(n, 0);
    for (int q : z_qubits) {
        if (q >= 0 && q < n) z[q] ^= 1;
    }
    uint8_t sign = 0;
    for (int i = static_cast<int>(ops.size()) - 1; i >= 0; --i) {
        const Op& op = ops[i];
        if (op.g == 'h') {
            if (x[op.a] & z[op.a]) sign ^= 1;
            std::swap(x[op.a], z[op.a]);
        } else if (op.g == 's') {
            if (x[op.a]) {
                if (!z[op.a]) sign ^= 1;
                z[op.a] ^= 1;
            }
        } else if (op.g == 'c') {
            const uint8_t xa = x[op.a], za = z[op.a], xb = x[op.b], zb = z[op.b];
            sign ^= static_cast<uint8_t>(xa & zb & (xb ^ za ^ 1));
            x[op.b] ^= xa;
            z[op.a] ^= zb;
        }
    }
    for (int q = 0; q < n; ++q) {
        if (x[q]) return -1;
    }
    return static_cast<int>(sign);
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_number_tok(const std::string& tok, double& out) {
    if (tok.empty()) return false;
    char* end = nullptr;
    out = std::strtod(tok.c_str(), &end);
    return end == tok.c_str() + tok.size() && std::isfinite(out);
}

bool is_dense_pauli(const std::string& tok) {
    if (tok.empty()) return false;
    for (char c : tok) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (u != 'I' && u != 'X' && u != 'Y' && u != 'Z') return false;
    }
    return true;
}

}  // namespace

int eval_clifford_zmask_qasm(int n, const std::vector<std::string>& lines,
                             const std::vector<int>& z_qubits) {
    std::vector<Op> ops;
    ops.reserve(lines.size());
    for (const auto& line : lines) {
        if (sw(line, "h ") || sw(line, "s ") || sw(line, "cx ")) {
            ops.push_back(parse_op(line));
        }
    }
    return eval_clifford_zmask_ops(n, ops, z_qubits);
}

std::vector<PauliObservable> parse_observables_text(const std::string& text, int n_qubits) {
    if (n_qubits < 1) throw std::invalid_argument("parse_observables_text: n_qubits must be >= 1");
    std::vector<PauliObservable> obs;
    std::istringstream iss(text);
    std::string raw_line;
    int lineno = 0;
    while (std::getline(iss, raw_line)) {
        ++lineno;
        const auto hash = raw_line.find('#');
        const std::string line = trim_ws(hash == std::string::npos ? raw_line : raw_line.substr(0, hash));
        if (line.empty()) continue;

        std::istringstream ls(line);
        std::vector<std::string> toks;
        std::string tok;
        while (ls >> tok) toks.push_back(tok);
        if (toks.empty()) continue;

        PauliObservable o;
        o.label = line;
        size_t ti = 0;
        double c = 1.0;
        {
            char* endp = nullptr;
            const double raw_c = std::strtod(toks[0].c_str(), &endp);
            if (endp == toks[0].c_str() + toks[0].size()) {
                if (!std::isfinite(raw_c))
                    throw std::runtime_error("observable line " + std::to_string(lineno) +
                                             ": non-finite coefficient '" + toks[0] + "'");
                o.coeff = raw_c;
                ti = 1;
            } else if (is_number_tok(toks[0], c)) {
                o.coeff = c;
                ti = 1;
            }
        }
        if (ti >= toks.size())
            throw std::runtime_error("observable line " + std::to_string(lineno) + ": missing Pauli term");

        if (ti + 1 == toks.size() && is_dense_pauli(toks[ti])) {
            if (static_cast<int>(toks[ti].size()) != n_qubits) {
                throw std::runtime_error("observable line " + std::to_string(lineno) +
                                         ": dense Pauli string '" + toks[ti] + "' has length " +
                                         std::to_string(toks[ti].size()) + ", expected " +
                                         std::to_string(n_qubits));
            }
            for (int q = 0; q < n_qubits; ++q) {
                const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(toks[ti][q])));
                if (u != 'I') o.terms.push_back({q, u});
            }
        } else {
            std::map<int, char> seen;
            for (; ti < toks.size(); ++ti) {
                const std::string& tk = toks[ti];
                if (tk.size() < 2)
                    throw std::runtime_error("observable line " + std::to_string(lineno) +
                                             ": bad token '" + tk + "'");
                const char p = static_cast<char>(std::toupper(static_cast<unsigned char>(tk[0])));
                if (p != 'X' && p != 'Y' && p != 'Z' && p != 'I')
                    throw std::runtime_error("observable line " + std::to_string(lineno) +
                                             ": bad Pauli '" + tk + "'");
                int q = -1;
                const char* num_beg = tk.data() + 1;
                const char* num_end = tk.data() + tk.size();
                const auto parsed_q = std::from_chars(num_beg, num_end, q);
                if (parsed_q.ec != std::errc{} || parsed_q.ptr != num_end || q < 0 || q >= n_qubits)
                    throw std::runtime_error("observable line " + std::to_string(lineno) +
                                             ": invalid or out-of-range qubit index in '" + tk + "'");
                if (p != 'I') {
                    if (seen.count(q) && seen[q] != p)
                        throw std::runtime_error("observable line " + std::to_string(lineno) +
                                                 ": conflicting Paulis on qubit " + std::to_string(q));
                    seen[q] = p;
                }
            }
            for (const auto& [q, p] : seen) o.terms.push_back({q, p});
        }
        if (o.terms.empty())
            throw std::runtime_error("observable line " + std::to_string(lineno) + ": identity observable not supported");
        obs.push_back(std::move(o));
    }
    if (obs.empty()) throw std::runtime_error("no observables found");
    return obs;
}

std::vector<PauliObservable> load_observables_file(const std::string& path, int n_qubits) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open observables file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_observables_text(ss.str(), n_qubits);
}

BatchCapResult hybrid_cap_batch(const std::string& file_loc, const std::string& circuit,
                                const std::vector<PauliObservable>& observables,
                                const CapOptions& opt) {
    if (observables.empty())
        throw std::invalid_argument("hybrid_cap_batch: observables must be non-empty");
    if (opt.cap < 0)
        throw std::invalid_argument("--cap: cap must be >= 0");
    if (opt.backend && (opt.string_shots || opt.num_threads != 1))
        throw std::invalid_argument("live backend requires one tableau worker");

    const auto wall0 = std::chrono::steady_clock::now();
    BatchCapResult bres;

    // 1. Read and normalize QASM through QuCirc so aliases (x/z/sdg/cz), comments, and formatting match.
    QuCirc qraw(file_loc, circuit);
    const std::vector<std::string> raw_stmts = qraw.get_circuit_data();
    std::vector<std::string> norm_in;
    norm_in.reserve(raw_stmts.size() + 2);
    std::string qreg_name = "q";
    std::string creg_name = "c";
    bool saw_creg = false;
    for (const auto& raw_stmt : raw_stmts) {
        const std::string t = trim_ws(raw_stmt);
        if (sw(t, "measure ") || sw(t, "measure\t")) continue;
        if (sw(t, "qreg ")) {
            const auto br = t.find('[');
            if (br != std::string::npos) qreg_name = trim_ws(t.substr(5, br - 5));
        }
        if (sw(t, "creg ")) {
            saw_creg = true;
            const auto br = t.find('[');
            if (br != std::string::npos) creg_name = trim_ws(t.substr(5, br - 5));
        }
        norm_in.push_back(raw_stmt);
    }
    if (!saw_creg) norm_in.push_back("creg " + creg_name + "[1];\n");
    norm_in.push_back("measure " + qreg_name + "[0] -> " + creg_name + "[0];\n");

    QuCirc qc = QuCirc::from_lines(norm_in);
    const VerifyResult vr = qc.verify_input_circuit();
    const int n = vr.q_count;
    std::vector<std::string> lines;
    lines.reserve(vr.circuit_list.size());
    for (const auto& ln : vr.circuit_list) {
        if (!sw(ln, "measure ")) lines.push_back(ln);
    }

    int t = vr.t_count;
    optimize_t_count(lines, t);
    for (int iter = 0; iter < 16 && t >= 2; ++iter) {
        const GroupPassStats mstats = free_group_pass(lines, n, /*mode=*/1);
        if (!mstats.ran || (mstats.merged == 0 && mstats.identity_classes == 0)) break;
        t = 0;
        for (const auto& ln : lines)
            if (sw(ln, "t ") || sw(ln, "tdg ")) ++t;
    }

    std::vector<std::string> unitary_body;
    for (const auto& ln : lines) {
        if (sw(ln, "h ") || sw(ln, "s ") || sw(ln, "cx ") ||
            sw(ln, "t ") || sw(ln, "tdg ") || sw(ln, "rz(") ||
            sw(ln, "cs ") || sw(ln, "csdg ") || sw(ln, "ccz ")) {
            unitary_body.push_back(ln);
        }
    }

    // 2. Greedy qubit-wise commuting (QWC) grouping.
    struct QwcGroup {
        std::vector<char> basis; // 0 = unassigned, else 'X'|'Y'|'Z'
        std::vector<size_t> obs_idx;
    };
    std::vector<QwcGroup> groups;
    for (size_t oi = 0; oi < observables.size(); ++oi) {
        const auto& ob = observables[oi];
        for (const auto& [q, _] : ob.terms) {
            if (q < 0 || q >= n)
                throw std::runtime_error("hybrid_cap_batch: observable qubit out of range");
        }
        int placed = -1;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            bool compat = true;
            for (const auto& [q, p] : ob.terms) {
                const char cur = groups[gi].basis[static_cast<size_t>(q)];
                if (cur != 0 && cur != p) { compat = false; break; }
            }
            if (compat) {
                placed = static_cast<int>(gi);
                break;
            }
        }
        if (placed < 0) {
            groups.push_back({std::vector<char>(static_cast<size_t>(n), 0), {}});
            placed = static_cast<int>(groups.size()) - 1;
        }
        auto& grp = groups[static_cast<size_t>(placed)];
        for (const auto& [q, p] : ob.terms) grp.basis[static_cast<size_t>(q)] = p;
        grp.obs_idx.push_back(oi);
    }

    bres.n_groups = static_cast<int>(groups.size());
    bres.observables.resize(observables.size());
    (void)hoeffding_samples(1.0, opt.precision, opt.confidence);

    double total_weighted_var = 0.0;
    std::mt19937 master(opt.seed == 0 ? std::random_device{}() : opt.seed);

    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const auto& grp = groups[gi];
        std::vector<std::string> group_body = unitary_body;
        for (int q = 0; q < n; ++q) {
            const char b = grp.basis[static_cast<size_t>(q)];
            if (b == 'X') {
                group_body.push_back("h q_stab[" + std::to_string(q) + "];\n");
            } else if (b == 'Y') {
                group_body.push_back("s q_stab[" + std::to_string(q) + "];\n");
                group_body.push_back("s q_stab[" + std::to_string(q) + "];\n");
                group_body.push_back("s q_stab[" + std::to_string(q) + "];\n");
                group_body.push_back("h q_stab[" + std::to_string(q) + "];\n");
            }
        }

        CapModel M(group_body, n);
        const bool low_phys = opt.lower_physical_blocks && M.has_multi_block() && !opt.fork_order;
        std::vector<int> order = M.best_order(opt.beam_width, low_phys);
        std::vector<int> measured_qs;
        for (int q = 0; q < n; ++q)
            if (grp.basis[static_cast<size_t>(q)] != 0) measured_qs.push_back(q);
        int reg_base = 0;
        maybe_apply_joint_completion(n, measured_qs, opt, low_phys, group_body, M, order, reg_base);
        std::vector<int> base_mid;
        const auto base_prof = M.t() ? M.plain_profile(order, low_phys ? &base_mid : nullptr)
                                     : std::vector<int>{};

        auto static_l1sq = [&](const std::vector<int>& V) {
            double prod = 1.0;
            for (int g : V) prod *= M.l1(g) * M.l1(g);
            return prod;
        };

        const bool use_hw_opt = opt.hw_cost.enabled() || opt.over_cap_budget > 0;
        HwVirtCost eff_hw = opt.hw_cost;
        if (opt.over_cap_budget > 0 && eff_hw.w_cx == 0.0 && eff_hw.w_age == 0.0 && eff_hw.w_fb == 0.0) {
            eff_hw.w_cx = 0.15;
            eff_hw.w_age = 0.10;
            eff_hw.w_fb = 0.25;
        }
        const HwVirtCost* hw_ptr = use_hw_opt ? &eff_hw : nullptr;

        AdaptiveTree chosen_tree;
        int64_t adapt_N = 0;
        bool use_adapt = false;
        if (opt.adaptive && reg_base > opt.cap) {
            const int dlim = std::min(opt.max_v, 48);
            AdaptiveTree tr = select_adaptive(M, order, opt.cap, dlim, opt.max_leaves,
                                              true, M.has_non_t(), low_phys, hw_ptr);
            if (tr.complete && tr.worst_reg <= opt.cap) {
                try {
                    adapt_N = opt.opt_sampling
                        ? binomial_zs_samples(tr.l1_total, opt.precision, opt.confidence)
                        : adaptive_samples(tr.ew2, tr.w_max, opt.precision, opt.confidence, opt.use_bennett);
                    use_adapt = true;
                    chosen_tree = std::move(tr);
                } catch (const std::overflow_error&) {}
            }
        }

        Selection sel;
        sel.reg = reg_base;
        if (reg_base > opt.cap) {
            sel = select_robust_beam(M, order, opt.cap, opt.max_v,
                                     std::max(1, opt.robust_beam_width),
                                     M.has_non_t(), low_phys, hw_ptr);
        } else if (opt.over_cap_budget > 0) {
            const auto ghw = compute_gate_hw_metrics(M, eff_hw.profile);
            long b_area = 0;
            for (int x : base_prof) b_area += x;
            double cur_j = eval_hw_cost(M, ghw, eff_hw, opt.cap, reg_base, b_area, 0.0, order);
            double cur_l1 = 1.0;
            for (int step = 0; step < opt.over_cap_budget; ++step) {
                int bj = -1;
                double best_j = cur_j - 1e-9;
                for (int j : order) {
                    if (std::find(sel.V.begin(), sel.V.end(), j) != sel.V.end()) continue;
                    if (cur_l1 * M.l1(j) > opt.over_cap_max_l1 + 1e-12) continue;
                    auto V2 = sel.V; V2.push_back(j);
                    const auto rem2 = rest(order, V2);
                    const Worst w2 = worst(M, V2, rem2, low_phys);
                    const double jc = eval_hw_cost(M, ghw, eff_hw, opt.cap, w2.reg, w2.area,
                                                   log_l1sq_of(M, V2), rem2);
                    if (jc < best_j) { best_j = jc; bj = j; }
                }
                if (bj < 0) break;
                sel.V.push_back(bj);
                cur_l1 *= M.l1(bj);
                cur_j = best_j;
            }
        }

        int64_t static_N = 0;
        const bool static_ok = (sel.reg <= opt.cap);
        if (static_ok) {
            const double l1sq_s = static_l1sq(sel.V);
            try {
                static_N = opt.opt_sampling
                    ? binomial_zs_samples(std::sqrt(l1sq_s), opt.precision, opt.confidence)
                    : hoeffding_samples(l1sq_s, opt.precision, opt.confidence);
            } catch (const std::overflow_error&) {
                if (!opt.adaptive) throw;
            }
        }
        if (use_adapt && static_ok && static_N > 0 && adapt_N >= static_N) use_adapt = false;
        if (!use_adapt && !static_ok)
            throw std::runtime_error("hybrid_cap_batch: no virtual set found within search limits (max_v=" +
                                     std::to_string(opt.max_v) + ", max_leaves=" + std::to_string(opt.max_leaves) +
                                     ") fitting --cap " + std::to_string(opt.cap));
        if (!use_adapt && static_N == 0) {
            const double l1sq_s = static_l1sq(sel.V);
            (void)(opt.opt_sampling
                       ? binomial_zs_samples(std::sqrt(l1sq_s), opt.precision, opt.confidence)
                       : hoeffding_samples(l1sq_s, opt.precision, opt.confidence));
        }
        int64_t plan_N = use_adapt ? adapt_N : static_N;
        int grp_n_rot = 0;
        for (int g = 0; g < M.t(); ++g)
            if (M.block_qp(g).kind == BlockKind::Rz) ++grp_n_rot;
        const int max_ladders_b = max_residual_rz_in_plan(
            grp_n_rot, use_adapt, chosen_tree, sel.V,
            [&](int g) { return g >= 0 && g < M.t() && M.block_qp(g).kind == BlockKind::Rz; });
        const double grp_lambda_abs = use_adapt ? chosen_tree.l1_total : std::sqrt(static_l1sq(sel.V));
        const RusBudget rb = compute_rus_budget(max_ladders_b, opt.rus_cap, grp_lambda_abs, opt.precision);
        bres.rus_max_sys_error_bound = std::max(bres.rus_max_sys_error_bound, rb.sys_error_bound);
        if (!rb.guarantee_valid) bres.rus_guarantee_valid = false;
        if (rb.guarantee_valid && rb.sys_error_bound > 0.0) {
            plan_N = use_adapt
                ? (opt.opt_sampling
                       ? binomial_zs_samples(chosen_tree.l1_total, rb.stat_precision, opt.confidence)
                       : adaptive_samples(chosen_tree.ew2, chosen_tree.w_max,
                                          rb.stat_precision, opt.confidence, opt.use_bennett))
                : (opt.opt_sampling
                       ? binomial_zs_samples(grp_lambda_abs, rb.stat_precision, opt.confidence)
                       : hoeffding_samples(grp_lambda_abs * grp_lambda_abs, rb.stat_precision, opt.confidence));
        }
        const int N = static_cast<int>(plan_N);
        const double grp_l1 = use_adapt
            ? (opt.opt_sampling ? chosen_tree.l1_total : std::sqrt(chosen_tree.ew2))
            : std::sqrt(static_l1sq(sel.V));
        bres.max_l1_norm = std::max(bres.max_l1_norm, grp_l1);
        bres.total_shots += N;

        std::vector<std::discrete_distribution<int>> dists;
        dists.reserve(M.t());
        for (int g = 0; g < M.t(); ++g) {
            const auto& bq = M.block_qp(g);
            std::vector<double> probs(bq.terms.size());
            for (size_t i = 0; i < bq.terms.size(); ++i) probs[i] = std::fabs(bq.terms[i].w);
            dists.emplace_back(probs.begin(), probs.end());
        }

        std::vector<std::string> keys(N);
        std::vector<int> signs(N, 1);
        std::vector<double> weights(N, 1.0);
        std::vector<unsigned> seeds(N);
        if (!use_adapt) {
            for (int s = 0; s < N; ++s) {
                std::ostringstream ks;
                int sg = 1;
                for (size_t i = 0; i < sel.V.size(); ++i) {
                    const int g = sel.V[i];
                    const int tidx = dists[g](master);
                    if (M.block_qp(g).terms[tidx].w < 0.0) sg = -sg;
                    if (i) ks << ',';
                    ks << g << ':' << tidx;
                }
                keys[s] = ks.str();
                signs[s] = sg;
                weights[s] = grp_l1;
                seeds[s] = static_cast<unsigned>(master());
            }
        } else {
            std::vector<std::discrete_distribution<int>> node_dists;
            if (opt.opt_sampling) {
                node_dists.resize(chosen_tree.nodes.size());
                for (size_t nid = 0; nid < chosen_tree.nodes.size(); ++nid) {
                    const int g = chosen_tree.nodes[nid].gate;
                    if (g < 0) continue;
                    const auto& bq = M.block_qp(g);
                    std::vector<double> probs(bq.terms.size());
                    for (size_t i = 0; i < bq.terms.size(); ++i) {
                        const int cid = chosen_tree.nodes[nid].children.at(bq.terms[i].type_idx);
                        probs[i] = std::fabs(bq.terms[i].w) * chosen_tree.nodes[cid].sub_l1;
                    }
                    node_dists[nid] = std::discrete_distribution<int>(probs.begin(), probs.end());
                }
            }
            std::vector<std::pair<int, int>> path;
            for (int s = 0; s < N; ++s) {
                path.clear();
                int node = 0, sg = 1;
                double w_path = opt.opt_sampling ? chosen_tree.l1_total : 1.0;
                while (chosen_tree.nodes[node].gate >= 0) {
                    const int g = chosen_tree.nodes[node].gate;
                    const int tidx = opt.opt_sampling ? node_dists[node](master) : dists[g](master);
                    const BlockTerm& tm = M.block_qp(g).terms[tidx];
                    if (tm.w < 0.0) sg = -sg;
                    if (!opt.opt_sampling) w_path *= M.l1(g);
                    path.push_back({g, tidx});
                    node = chosen_tree.nodes[node].children.at(tm.type_idx);
                }
                std::sort(path.begin(), path.end());
                std::ostringstream ks;
                for (size_t i = 0; i < path.size(); ++i) {
                    if (i) ks << ',';
                    ks << path[i].first << ':' << path[i].second;
                }
                keys[s] = ks.str();
                signs[s] = sg;
                weights[s] = w_path;
                seeds[s] = static_cast<unsigned>(master());
            }
        }

        // Pre-parse group_body once and compile each distinct sample circuit once (measuring all n qubits).
        std::vector<Op> body_ops;
        body_ops.reserve(group_body.size());
        for (const auto& ln : group_body) body_ops.push_back(parse_op(ln));

        std::vector<std::vector<int>> grp_zqs(grp.obs_idx.size());
        for (size_t k = 0; k < grp.obs_idx.size(); ++k) {
            for (const auto& [q, _] : observables[grp.obs_idx[k]].terms) grp_zqs[k].push_back(q);
        }

        const std::vector<std::string> distinct = [&] {
            const std::set<std::string> d(keys.begin(), keys.end());
            return std::vector<std::string>(d.begin(), d.end());
        }();
        const int n_distinct = static_cast<int>(distinct.size());
        bres.n_compiled += n_distinct;

        struct BCompiled {
            MbqcPattern pattern;
            MbqcPrefix prefix;
            int live = 0;
            bool is_cliff = false;
            std::vector<double> exact_vals; // +1, -1, or 0 for each obs in grp
        };
        std::vector<BCompiled> compiled(static_cast<size_t>(n_distinct));
        const int n_comp_thr = std::max(1, std::min(opt.num_threads, std::max(1, n_distinct)));
        std::vector<PbcStateMbqc> probe_ws;
        probe_ws.reserve(static_cast<size_t>(n_comp_thr));
        for (int th = 0; th < n_comp_thr; ++th) probe_ws.emplace_back(0);

        run_in_blocks_indexed(n_distinct, n_comp_thr, [&](int tid, int i) {
            BCompiled& c = compiled[static_cast<size_t>(i)];
            const std::string& key = distinct[static_cast<size_t>(i)];
            std::vector<int> term_of(M.t(), -1);
            if (!key.empty()) {
                size_t pos = 0;
                while (pos < key.size()) {
                    size_t comma = key.find(',', pos);
                    if (comma == std::string::npos) comma = key.size();
                    size_t colon = key.find(':', pos);
                    const int g = std::stoi(key.substr(pos, colon - pos));
                    const int tidx = std::stoi(key.substr(colon + 1, comma - colon - 1));
                    term_of[g] = tidx;
                    pos = comma + 1;
                }
            }
            std::vector<Op> ops;
            ops.reserve(body_ops.size() + 32);
            int bj = 0;
            for (const Op& op : body_ops) {
                if (is_magic_op(op.g)) {
                    const int gidx = bj++;
                    const int tidx = term_of[gidx];
                    if (tidx >= 0) {
                        const BlockQP& bq = M.block_qp(gidx);
                        const int qs[3] = {op.a, op.b, op.c};
                        emit_block_term(ops, bq.terms.at(tidx), qs, bq.k);
                        continue;
                    }
                }
                ops.push_back(op);
            }
            int kept_b = 0;
            for (const auto& op : ops) kept_b += is_magic_op(op.g);
            if (kept_b == 0) {
                c.is_cliff = true;
                c.live = 0;
                c.exact_vals.resize(grp.obs_idx.size());
                for (size_t k = 0; k < grp.obs_idx.size(); ++k) {
                    const int ev = eval_clifford_zmask_ops(n, ops, grp_zqs[k]);
                    c.exact_vals[k] = (ev < 0) ? 0.0 : (ev == 0 ? 1.0 : -1.0);
                }
                return;
            }
            if (!opt.fork_order) {
                std::vector<int> ren(M.t(), -1);
                int cc = 0;
                for (int j = 0; j < M.t(); ++j) if (term_of[j] < 0) ren[j] = cc++;
                std::vector<int> order2, rem_orig, V_orig;
                std::vector<uint8_t> pat_orig;
                for (int j : order) {
                    if (term_of[j] < 0) {
                        order2.push_back(ren[j]);
                        rem_orig.push_back(j);
                    } else {
                        V_orig.push_back(j);
                        pat_orig.push_back(static_cast<uint8_t>(M.block_qp(j).terms.at(term_of[j]).type_idx));
                    }
                }
                std::vector<uint8_t> lower_mask;
                if (low_phys) {
                    std::vector<std::vector<int>> mids;
                    const auto profs = M.profiles_blocks(V_orig, rem_orig, {pat_orig}, 0, &mids);
                    lower_mask.assign(rem_orig.size(), 0);
                    for (size_t ri = 0; ri < rem_orig.size(); ++ri) {
                        const int kb = M.block_size(rem_orig[ri]);
                        if (kb >= 2 && mids[0][ri] + 1 < profs[0][ri] + kb) lower_mask[ri] = 1;
                    }
                }
                ops = resynth_pinned(n, ops, order2, lower_mask);
            }
            std::vector<std::string> out;
            out.reserve(ops.size() + static_cast<size_t>(n) + 8);
            out.push_back("OPENQASM 2.0;\n");
            out.push_back("include \"qelib1.inc\";\n");
            out.push_back("qreg q_stab[" + std::to_string(n) + "];\n");
            out.push_back("creg c_stab[" + std::to_string(n) + "];\n");
            for (const auto& op : ops) out.push_back(op_line(op));
            for (int q = 0; q < n; ++q) {
                out.push_back("measure q_stab[" + std::to_string(q) + "] -> c_stab[" +
                              std::to_string(q) + "];\n");
            }
            QuCirc sc = QuCirc::from_lines(out);
            sc.set_free_gadgets(false);
            sc.set_group_mode(opt.fork_order ? 4 : 3);
            if (!opt.fork_order) sc.set_skip_t_opt(true);
            sc.set_rus_cap(opt.rus_cap);
            MsiResult msi = sc.msi_circuit("", "", false);
            c.pattern = MbqcPattern::from_msi(msi);
            if (!(c.pattern.rus_mode && c.pattern.t_count > 64)) {
                c.prefix = build_mbqc_prefix(c.pattern);
            }
            c.live = run_single_shot_mbqc_fast(
                c.pattern, c.prefix.valid ? &c.prefix : nullptr,
                probe_ws[tid], true, opt.greedy_order, 1u, SvMode::Compressed).live_peak;
        });

        std::map<std::string, int> index_of;
        for (int i = 0; i < n_distinct; ++i) {
            index_of[distinct[static_cast<size_t>(i)]] = i;
            bres.live_max = std::max(bres.live_max, compiled[static_cast<size_t>(i)].live);
        }
        std::vector<int> key_idx(N);
        for (int s = 0; s < N; ++s) key_idx[s] = index_of.at(keys[s]);

        const int n_shot_thr = std::max(1, std::min(opt.num_threads, std::max(1, N)));
        std::vector<PbcStateMbqc> shot_ws;
        shot_ws.reserve(static_cast<size_t>(n_shot_thr));
        const ExecConfig ec = opt.use_exec_cfg ? opt.exec_cfg : ExecConfig::from_globals();
        for (int th = 0; th < n_shot_thr; ++th) {
            shot_ws.emplace_back(0);
            shot_ws.back().comp.pivot_policy = ec.pivot_policy;
            shot_ws.back().comp.pivot_max_age = ec.pivot_max_age;
            shot_ws.back().comp.pivot_age_weight = ec.pivot_age_weight;
            shot_ws.back().comp.pivot_horizon = ec.pivot_horizon;
        }
        if (opt.backend) {
            shot_ws.front().comp.backend = opt.backend;
            shot_ws.front().comp.backend_limit = std::min(opt.cap, std::min(63, opt.backend->max_live_qubits()));
        }

        const size_t n_obs_g = grp.obs_idx.size();
        std::vector<double> obs_sum(n_obs_g, 0.0), obs_sum2(n_obs_g, 0.0);
        std::vector<double> grp_wsum(static_cast<size_t>(N), 0.0);
        std::vector<int> shot_live(static_cast<size_t>(N), 0);
        std::vector<int> shot_rus_fail(static_cast<size_t>(N), 0);
        std::vector<std::vector<double>> per_shot_vals(
            n_obs_g, std::vector<double>(static_cast<size_t>(N), 0.0));

        run_in_blocks_indexed(N, n_shot_thr, [&](int tid, int s) {
            const BCompiled& c = compiled[static_cast<size_t>(key_idx[s])];
            const double sw_fac = static_cast<double>(signs[s]) * weights[s];
            if (c.is_cliff) {
                shot_live[static_cast<size_t>(s)] = 0;
                double wtot = 0.0;
                std::mt19937 coin_rng(seeds[s] ^ 0x9e3779b9u);
                for (size_t k = 0; k < n_obs_g; ++k) {
                    double ev = c.exact_vals[k];
                    // When using the binary Zubkov-Serov binomial sample count (--opt-sampling),
                    // randomize 0-expectation Clifford terms to +/-1 so every shot lies in {-Lambda, +Lambda}.
                    if (opt.opt_sampling && ev == 0.0) {
                        ev = (coin_rng() & 1u) ? 1.0 : -1.0;
                    }
                    const double v = sw_fac * ev;
                    per_shot_vals[k][static_cast<size_t>(s)] = v;
                    wtot += observables[grp.obs_idx[k]].coeff * v;
                }
                grp_wsum[static_cast<size_t>(s)] = wtot;
                return;
            }
            const SingleShot r = run_single_shot_mbqc_fast(
                c.pattern, c.prefix.valid ? &c.prefix : nullptr,
                shot_ws[tid], false, opt.greedy_order, seeds[s], SvMode::Compressed);
            if (static_cast<int>(r.outcome.size()) != n)
                throw std::runtime_error("hybrid_cap_batch: unexpected outcome length " +
                                         std::to_string(r.outcome.size()) + " != " + std::to_string(n));
            shot_live[static_cast<size_t>(s)] = r.live_peak;
            shot_rus_fail[static_cast<size_t>(s)] = r.rus_failures;
            double wtot = 0.0;
            for (size_t k = 0; k < n_obs_g; ++k) {
                int par = 0;
                for (int q : grp_zqs[k]) par ^= (r.outcome[static_cast<size_t>(q)] == '1');
                const double v = sw_fac * (par ? -1.0 : 1.0);
                per_shot_vals[k][static_cast<size_t>(s)] = v;
                wtot += observables[grp.obs_idx[k]].coeff * v;
            }
            grp_wsum[static_cast<size_t>(s)] = wtot;
        });

        for (int lv : shot_live) {
            bres.live_max = std::max(bres.live_max, lv);
            if (lv > opt.cap) ++bres.n_over_cap;
        }
        for (int rf : shot_rus_fail) {
            bres.rus_failures += rf;
            if (rf > 0) ++bres.rus_failed_shots;
        }
        const double dN = static_cast<double>(N);
        for (size_t k = 0; k < n_obs_g; ++k) {
            for (int s = 0; s < N; ++s) {
                const double v = per_shot_vals[k][static_cast<size_t>(s)];
                obs_sum[k] += v;
                obs_sum2[k] += v * v;
            }
            const double mean = obs_sum[k] / dN;
            const double var = (N > 1) ? std::max(0.0, (obs_sum2[k] - dN * mean * mean) / (dN - 1.0)) : 0.0;
            const size_t oi = grp.obs_idx[k];
            bres.observables[oi] = {
                observables[oi].label, observables[oi].coeff, mean,
                std::sqrt(var / dN), static_cast<int>(gi), N
            };
        }
        double gw_sum = 0.0, gw_sum2 = 0.0;
        for (int s = 0; s < N; ++s) {
            const double w = grp_wsum[static_cast<size_t>(s)];
            gw_sum += w;
            gw_sum2 += w * w;
        }
        const double g_mean = gw_sum / dN;
        const double g_var = (N > 1) ? std::max(0.0, (gw_sum2 - dN * g_mean * g_mean) / (dN - 1.0)) : 0.0;
        bres.weighted_sum += g_mean;
        total_weighted_var += g_var / dN;
    }

    bres.weighted_stderr = std::sqrt(std::max(0.0, total_weighted_var));
    bres.total_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    return bres;
}

}  // namespace cap
