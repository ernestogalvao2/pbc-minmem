// rot_reduce.cpp — [2b P2, 2026-12-03] free-group pass in the rotation frame.  See rot_reduce.h;
// Python reference: ../T5_retest_2026-12-03/emit.py (same grouping, closure and emission).
// [two-sided, 2026-12-03] mode 3 adds the early readout measurements; Python model:
// ../twosided_2026-12-03/combined.py (variant cstat).
// [rotations, 2026-12-04] rz(theta) lines are one-axis entries (deleted if free, else kept);
// see rot_reduce.h and NOTES.md "Rotations in the free-group pass".
#include "rot_reduce.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Bits = std::vector<uint64_t>;

struct SP {          // i^r X^x Z^z on n qubits (Hermitian when r = |x&z| mod 2)
    Bits x, z;
    int r = 0;
};

inline bool getb(const Bits& v, int q) { return (v[q >> 6] >> (q & 63)) & 1ULL; }
inline void flipb(Bits& v, int q) { v[q >> 6] ^= 1ULL << (q & 63); }
inline void setb(Bits& v, int q, bool b) { if (getb(v, q) != b) flipb(v, q); }
inline int popc(uint64_t w) { return __builtin_popcountll(w); }
inline int popc32(uint32_t w) { return __builtin_popcount(w); }
// [review 2026-12-05, P1.1] Subsets of a group's generators (coordinates of an axis, elements
// of the free subgroup) are 64-bit masks; they were 32-bit with at most 12 generators.
using Mask = uint64_t;
inline int popcm(Mask w) { return __builtin_popcountll(w); }
inline int top_of(Mask m) { return 63 - __builtin_clzll(m); }          // m != 0

SP unit_pauli(int nw) { SP p; p.x.assign(nw, 0); p.z.assign(nw, 0); return p; }

SP smul(const SP& a, const SP& b) {
    SP c;
    c.x.resize(a.x.size()); c.z.resize(a.z.size());
    int t = 0;
    for (size_t i = 0; i < a.x.size(); ++i) {
        c.x[i] = a.x[i] ^ b.x[i];
        c.z[i] = a.z[i] ^ b.z[i];
        t += popc(a.z[i] & b.x[i]);
    }
    c.r = (a.r + b.r + 2 * t) & 3;
    return c;
}
int symp(const SP& a, const SP& b) {
    int t = 0;
    for (size_t i = 0; i < a.x.size(); ++i) t += popc((a.x[i] & b.z[i]) ^ (a.z[i] & b.x[i]));
    return t & 1;
}
bool is_identity(const SP& a) {
    for (size_t i = 0; i < a.x.size(); ++i) if (a.x[i] | a.z[i]) return false;
    return true;
}
int xz_overlap(const SP& a) {
    int t = 0;
    for (size_t i = 0; i < a.x.size(); ++i) t += popc(a.x[i] & a.z[i]);
    return t;
}
int top_bit(const Bits& v) {
    for (int i = static_cast<int>(v.size()) - 1; i >= 0; --i)
        if (v[i]) return i * 64 + 63 - __builtin_clzll(v[i]);
    return -1;
}
void xor_into(Bits& a, const Bits& b) { for (size_t i = 0; i < a.size(); ++i) a[i] ^= b[i]; }
Bits cat(const SP& p) { Bits v(p.x); v.insert(v.end(), p.z.begin(), p.z.end()); return v; }

// GF(2) echelon form of unsigned Paulis with coordinates over the generators added so far.
struct Basis {
    std::map<int, std::pair<Bits, Mask>> piv;
    int k = 0;
    Mask reduce(Bits& v) const {
        Mask c = 0;
        while (true) {
            int p = top_bit(v);
            if (p < 0) return c;
            auto it = piv.find(p);
            if (it == piv.end()) return c;
            xor_into(v, it->second.first);
            c ^= it->second.second;
        }
    }
    bool add(const Bits& v0) {
        Bits v = v0;
        Mask c = reduce(v);
        int p = top_bit(v);
        if (p < 0) return false;
        piv[p] = {v, c ^ (Mask(1) << k)};
        ++k;
        return true;
    }
    int rank_with(const Bits& v0) const {
        Bits v = v0;
        reduce(v);
        return k + (top_bit(v) >= 0 ? 1 : 0);
    }
};

int rank_masks(const std::vector<Mask>& ms, std::vector<Mask>* basis_out = nullptr) {
    std::map<int, Mask> piv;
    int r = 0;
    for (Mask m0 : ms) {
        Mask m = m0;
        while (m) {
            int p = top_of(m);
            auto it = piv.find(p);
            if (it == piv.end()) { piv[p] = m; ++r; if (basis_out) basis_out->push_back(m0); break; }
            m ^= it->second;
        }
    }
    return r;
}

struct Op { int line; std::string g; std::vector<int> q; };
struct Gate { int op; std::string kind; std::vector<int> wires; std::vector<SP> axes; };
struct Entry {
    bool tgroup = false;
    std::vector<int> gates;          // members (T-group) or the one block
    std::vector<SP> gens;            // signed generators of the axis group
    Basis basis;                     // T-group: echelon form of the member axes
    std::vector<Mask> coord;         // T-group: coordinates of the members
};
struct State {
    int cls = 0;                     // 0 keep, 1 non-Pauli restriction, 2 Pauli, 3 deleted
    // [review 2026-12-05, P1.1] F: the free subgroup.  A block (CS/CCZ, rotation: at most 3
    // generators) keeps the list of its nonzero elements, in increasing order, as before; a
    // T-group keeps the canonical basis kernel_masks() returns (it used to be the list of all
    // 2^rank - 1 elements, which is what limited a group to 12 generators).  gensF: a basis.
    std::vector<Mask> F, gensF;
    std::vector<SP> eff;             // effective axes
};

std::vector<int> stab_operands(const std::string& l) {
    std::vector<int> out;
    size_t pos = 0;
    while ((pos = l.find("q_stab[", pos)) != std::string::npos) {
        pos += 7;
        out.push_back(std::stoi(l.substr(pos)));
    }
    return out;
}
bool sw(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }
std::string Q(int i) { return "q_stab[" + std::to_string(i) + "]"; }

int phase_of(const std::string& kind, int x) {      // units of pi/4, bit w = wire w
    if (kind == "t") return x & 1;
    if (kind == "tdg") return 7 * (x & 1);
    if (kind == "cs") return x == 3 ? 2 : 0;
    if (kind == "csdg") return x == 3 ? 6 : 0;
    if (kind == "ccz") return x == 7 ? 4 : 0;
    throw std::logic_error("phase_of: " + kind);
}

void tpow(std::vector<std::string>& out, int q, int c, const std::string& cond) {
    static const std::vector<std::vector<const char*>> seq = {
        {}, {"t"}, {"s"}, {"s", "t"}, {"s", "s"}, {"s", "s", "t"}, {"s", "s", "s"}, {"tdg"}};
    c = ((c % 8) + 8) % 8;
    for (const char* g : seq[c]) out.push_back(cond + g + " " + Q(q) + ";\n");
}

std::string cond_of(const std::vector<int>& bits) {
    if (bits.empty()) return "";
    std::string c = "if(";
    for (size_t i = 0; i < bits.size(); ++i)
        c += (i ? "&&" : "") + std::string("c_aux[") + std::to_string(bits[i]) + "]==1";
    return c + ") ";
}

// Moebius coefficients of f: {0,1}^r -> Z_mod (indexed by the bitmask of y).
std::vector<int> moebius(const std::vector<int>& f, int r, int mod) {
    std::vector<int> out(1u << r, 0);
    for (uint32_t S = 0; S < (1u << r); ++S) {
        int c = 0;
        for (uint32_t T = S;; T = (T - 1) & S) {
            c += ((popc32(S) - popc32(T)) & 1 ? -1 : 1) * f[T];
            if (T == 0) break;
        }
        out[S] = ((c % mod) + mod) % mod;
    }
    return out;
}

// ---------------------------------------------------------------- [reorder, 2026-12-04]
// GF(2) on bit vectors of any width.  kernel_of: basis of {v : parity(row & v) = 0 for every row}.
// [P2.2, 2026-12-05] Flat pivot tables (replaces std::map node allocations).
std::vector<Bits> kernel_of(const std::vector<Bits>& rows, int width) {
    const int ww = (width + 63) / 64;
    std::vector<int> piv_idx(width, -1);            // pivot bit -> index in piv_rows
    std::vector<int> piv_bits;
    std::vector<Bits> piv_rows;
    piv_bits.reserve(width);
    piv_rows.reserve(width);
    for (const Bits& r0 : rows) {
        Bits r = r0;
        for (size_t i = 0; i < piv_bits.size(); ++i)
            if (getb(r, piv_bits[i])) xor_into(r, piv_rows[i]);
        const int p = top_bit(r);
        if (p < 0) continue;
        for (size_t i = 0; i < piv_rows.size(); ++i)
            if (getb(piv_rows[i], p)) xor_into(piv_rows[i], r);
        piv_idx[p] = static_cast<int>(piv_rows.size());
        piv_bits.push_back(p);
        piv_rows.push_back(std::move(r));
    }
    std::vector<Bits> out;
    out.reserve(width - static_cast<int>(piv_rows.size()));
    for (int f = 0; f < width; ++f) {
        if (piv_idx[f] >= 0) continue;
        Bits v(ww, 0);
        flipb(v, f);
        for (size_t i = 0; i < piv_bits.size(); ++i)
            if (getb(piv_rows[i], f)) flipb(v, piv_bits[i]);
        out.push_back(std::move(v));
    }
    return out;
}
int rank_of(const std::vector<Bits>& vs) {
    if (vs.empty()) return 0;
    const int width = static_cast<int>(vs[0].size()) * 64;
    std::vector<int> piv_idx(width, -1);
    std::vector<Bits> piv_rows;
    piv_rows.reserve(vs.size());
    for (const Bits& v0 : vs) {
        Bits v = v0;
        while (true) {
            const int p = top_bit(v);
            if (p < 0) break;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(piv_rows.size());
                piv_rows.push_back(std::move(v));
                break;
            }
            xor_into(v, piv_rows[idx]);
        }
    }
    return static_cast<int>(piv_rows.size());
}

// ---------- [Paper 1 Theorem 3.2 / Appendix B.1] Joint commuting readout completion ----------
// Symplectic GF(2) helpers over n-qubit SP vectors (ignoring phases; r is set Hermitian at output).
inline void sp_xor(SP& a, const SP& b) {
    xor_into(a.x, b.x);
    xor_into(a.z, b.z);
}

inline int sp_top_bit(const SP& p, int n) {
    const int zt = top_bit(p.z);
    if (zt >= 0) return n + zt;
    return top_bit(p.x);
}

std::vector<SP> symp_basis(const std::vector<SP>& rows, int n) {
    std::vector<int> piv_idx(2 * n, -1);
    std::vector<SP> piv_rows;
    piv_rows.reserve(rows.size());
    for (const SP& r0 : rows) {
        SP r = r0;
        r.r = 0;
        while (true) {
            const int p = sp_top_bit(r, n);
            if (p < 0) break;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(piv_rows.size());
                piv_rows.push_back(std::move(r));
                break;
            }
            sp_xor(r, piv_rows[idx]);
        }
    }
    return piv_rows;
}

// Intersect span(space) with the symplectic orthogonal of tests.
std::vector<SP> commuting_subspace(const std::vector<SP>& space,
                                   const std::vector<SP>& tests, int n) {
    std::vector<SP> out = symp_basis(space, n);
    for (const SP& a : tests) {
        int piv = -1;
        for (int i = 0; i < static_cast<int>(out.size()); ++i) {
            if (symp(a, out[i])) { piv = i; break; }
        }
        if (piv < 0) continue;
        SP p = out[piv];
        out.erase(out.begin() + piv);
        for (SP& x : out) {
            if (symp(a, x)) sp_xor(x, p);
        }
    }
    return out;
}

// Extend an isotropic basis `chosen` to a maximal isotropic subspace inside `chosen + space`.
void enlarge_isotropic(std::vector<SP>& chosen, const std::vector<SP>& space, int n) {
    std::vector<int> piv_idx(2 * n, -1);
    std::vector<SP> piv_rows;
    piv_rows.reserve(n);
    auto add_to_echelon = [&](const SP& v0) -> bool {
        SP v = v0;
        v.r = 0;
        while (true) {
            const int p = sp_top_bit(v, n);
            if (p < 0) return false;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(piv_rows.size());
                piv_rows.push_back(std::move(v));
                return true;
            }
            sp_xor(v, piv_rows[idx]);
        }
    };
    for (const SP& c : chosen) add_to_echelon(c);

    std::vector<SP> W = commuting_subspace(space, chosen, n);
    while (!W.empty()) {
        int pick = -1;
        for (int i = 0; i < static_cast<int>(W.size()); ++i) {
            SP v = W[i];
            v.r = 0;
            bool indep = false;
            while (true) {
                const int p = sp_top_bit(v, n);
                if (p < 0) break;
                const int idx = piv_idx[p];
                if (idx < 0) { indep = true; break; }
                sp_xor(v, piv_rows[idx]);
            }
            if (indep) { pick = i; break; }
        }
        if (pick < 0) break;
        SP v = W[pick];
        v.r = 0;
        chosen.push_back(v);
        add_to_echelon(v);
        W = commuting_subspace(W, {v}, n);
    }
}

// Compute a single commuting completion (n - |outs_orig| Hermitian Paulis) attaining
// L_*(D_k) = (1/2) rank Omega(J_{D_k}) simultaneously at every cut of the given event order.
std::vector<SP> joint_complete_for_order(int n,
                                         const std::vector<SP>& outs_orig,
                                         const std::vector<std::vector<SP>>& ev_axes) {
    const int nw = (n + 63) / 64;
    const int K = static_cast<int>(ev_axes.size());
    std::vector<SP> units;
    units.reserve(2 * n);
    std::vector<SP> zeds;
    zeds.reserve(n);
    for (int q = 0; q < n; ++q) {
        SP px = unit_pauli(nw); flipb(px.x, q);
        SP pz = unit_pauli(nw); flipb(pz.z, q);
        units.push_back(px);
        units.push_back(pz);
        zeds.push_back(std::move(pz));
    }

    // Backward pass: Qperp[k] = O^perp ∩ ⋂_{j >= k} A_j^perp
    std::vector<std::vector<SP>> Qperp(K + 1);
    Qperp[K] = commuting_subspace(units, outs_orig, n);
    for (int k = K - 1; k >= 0; --k)
        Qperp[k] = commuting_subspace(Qperp[k + 1], ev_axes[k], n);

    // Forward pass: grow a single isotropic subgroup B across H_k = Qperp[k] ∩ S_k^perp
    // (equivalently S_k = <Z_1..Z_n> ∩ ⋂_{j < k} A_j^perp, wait: H_k = P_k ∩ Q_k^perp = S_k^perp ∩ Qperp[k]).
    std::vector<SP> S = zeds;
    std::vector<SP> B;
    B.reserve(n);
    for (int k = 0; k <= K; ++k) {
        const std::vector<SP> Hk = commuting_subspace(Qperp[k], S, n);
        enlarge_isotropic(B, Hk, n);
        if (k < K) S = commuting_subspace(S, ev_axes[k], n);
    }

    // Adjoin O and extend to a maximal commuting group B_full of dimension n.
    std::vector<SP> seed = outs_orig;
    seed.insert(seed.end(), B.begin(), B.end());
    std::vector<SP> B_full = symp_basis(seed, n);
    enlarge_isotropic(B_full, units, n);

    // Extract exactly n - |outs_orig| generators independent modulo span(outs_orig).
    std::vector<int> piv_idx(2 * n, -1);
    std::vector<SP> piv_rows;
    piv_rows.reserve(n);
    auto add_check = [&](const SP& v0) -> bool {
        SP v = v0;
        v.r = 0;
        while (true) {
            const int p = sp_top_bit(v, n);
            if (p < 0) return false;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(piv_rows.size());
                piv_rows.push_back(std::move(v));
                return true;
            }
            sp_xor(v, piv_rows[idx]);
        }
    };
    for (const SP& o : outs_orig) add_check(o);
    std::vector<SP> extra;
    extra.reserve(static_cast<size_t>(std::max(0, n - static_cast<int>(outs_orig.size()))));
    for (SP b : B_full) {
        if (add_check(b)) {
            b.r = xz_overlap(b) & 1;   // Hermitian phase i^{|x & z|}
            extra.push_back(std::move(b));
        }
    }
    return extra;
}

// The register after the early readouts, as a function of the SET D of magic gates already done
// (rotation frame, |0^n> input, readouts O_1..O_m):  S_D = Z-type Paulis commuting with every
// axis in D (input stabilizers left), C_D = readout products commuting with every axis not in D
// (early readouts available),  L(D) = n - rank <S_D ∩ C_D^perp, C_D>.  For T circuits this is
// the nullity of report Prop. 15 after the clean-up (checked in ../brainstorm_2026-12-04/,
// 17,736 cuts) and the entanglement entropy of the PBC's stabilizer state across the cut.
struct CutFn {
    int n = 0, m = 0, K = 0, nw = 0;
    std::vector<std::vector<Bits>> xr, om;          // per event: X parts (n bits), readout rows (m bits)
    std::vector<SP> outs;
    std::map<Bits, int> cache;
    int L(const Bits& D) {
        auto it = cache.find(D);
        if (it != cache.end()) return it->second;
        std::vector<Bits> xrows, frows;
        for (int e = 0; e < K; ++e) {
            if (getb(D, e)) xrows.insert(xrows.end(), xr[e].begin(), xr[e].end());
            else frows.insert(frows.end(), om[e].begin(), om[e].end());
        }
        const std::vector<Bits> Sk = kernel_of(xrows, n), Ck = kernel_of(frows, m);
        std::vector<SP> Cp;
        Cp.reserve(Ck.size());
        for (const Bits& c : Ck) {
            SP z = unit_pauli(nw);
            for (int k = 0; k < m; ++k)
                if (getb(c, k)) { xor_into(z.x, outs[k].x); xor_into(z.z, outs[k].z); }
            Cp.push_back(std::move(z));
        }
        const int cw = (static_cast<int>(Cp.size()) + 63) / 64;
        std::vector<Bits> rows, all;
        rows.reserve(Sk.size());
        all.reserve(Sk.size() + Cp.size());
        for (const Bits& a : Sk) {
            Bits row(std::max(cw, 1), 0);
            for (size_t j = 0; j < Cp.size(); ++j) {
                int t = 0;
                for (int w = 0; w < nw; ++w) t += popc(a[w] & Cp[j].x[w]);
                if (t & 1) flipb(row, static_cast<int>(j));
            }
            rows.push_back(std::move(row));
            Bits v(2 * nw, 0);
            std::copy(a.begin(), a.end(), v.begin() + nw);   // Z^a as [x | z]
            all.push_back(std::move(v));
        }
        for (const SP& z : Cp) all.push_back(cat(z));
        const int s = static_cast<int>(Sk.size()), c = static_cast<int>(Ck.size());
        const int rho = rank_of(rows), inter = s + c - rank_of(all);
        const int val = n - (s - rho + c - inter);
        cache[D] = val;
        return val;
    }
};

// [Paper 1 Theorem 3.2 / Appendix B.3] Direct order-independent partial-readout cut cost:
//   L_*(D) = (1/2) rank Omega(J_D),   J_D = P_D ∩ Q_D,
//   P_D = S_0 + span{R_j : j in D} = {(x, z) : x in span{x(R_j) : j in D}},
//   Q_D = O   + span{R_j : j not in D}.
// Lets --reorder --complete-readouts joint score candidate prefix sets directly without committing
// to a fixed completion basis during search.
struct LStarCut {
    int n = 0, K = 0, nw = 0;
    std::vector<SP> outs;
    std::vector<std::vector<SP>> ev_axes;
    std::map<Bits, int> cache;

    int L(const Bits& D) {
        auto it = cache.find(D);
        if (it != cache.end()) return it->second;

        // 1. Echelon basis of X_D = span{A.x : e in D, A in ev_axes[e]}.
        std::vector<int> xpiv_idx(n, -1);
        std::vector<Bits> xpiv;
        xpiv.reserve(n);
        for (int e = 0; e < K; ++e) {
            if (!getb(D, e)) continue;
            for (const SP& A : ev_axes[e]) {
                Bits rx = A.x;
                while (true) {
                    const int p = top_bit(rx);
                    if (p < 0) break;
                    const int idx = xpiv_idx[p];
                    if (idx < 0) {
                        xpiv_idx[p] = static_cast<int>(xpiv.size());
                        xpiv.push_back(std::move(rx));
                        break;
                    }
                    xor_into(rx, xpiv[idx]);
                }
            }
        }

        // 2. Intersect Q_D = span(outs ∪ future axes) with P_D = {q : q.x in X_D}.
        std::vector<int> qpiv_idx(n, -1);
        std::vector<Bits> qpiv_rx;
        std::vector<SP> qpiv_full;
        std::vector<SP> j_raw;
        auto feed_q = [&](const SP& q0) {
            SP full = q0;
            full.r = 0;
            Bits rx = full.x;
            // Reduce rx modulo X_D (does not alter full).
            while (true) {
                const int p = top_bit(rx);
                if (p < 0) break;
                const int idx = xpiv_idx[p];
                if (idx < 0) break;
                xor_into(rx, xpiv[idx]);
            }
            // Reduce (rx, full) modulo existing Q pivots.
            while (true) {
                const int p = top_bit(rx);
                if (p < 0) {
                    j_raw.push_back(std::move(full));
                    break;
                }
                if (xpiv_idx[p] >= 0) {
                    xor_into(rx, xpiv[xpiv_idx[p]]);
                    continue;
                }
                const int idx = qpiv_idx[p];
                if (idx < 0) {
                    qpiv_idx[p] = static_cast<int>(qpiv_rx.size());
                    qpiv_rx.push_back(std::move(rx));
                    qpiv_full.push_back(std::move(full));
                    break;
                }
                xor_into(rx, qpiv_rx[idx]);
                sp_xor(full, qpiv_full[idx]);
            }
        };
        for (const SP& o : outs) feed_q(o);
        for (int e = 0; e < K; ++e) {
            if (getb(D, e)) continue;
            for (const SP& A : ev_axes[e]) feed_q(A);
        }

        // 3. Deduplicate J_D and compute (1/2) rank Omega(J_D) over GF(2).
        const std::vector<SP> j_basis = symp_basis(j_raw, n);
        const int d = static_cast<int>(j_basis.size());
        if (d <= 1) {
            cache[D] = 0;
            return 0;
        }
        const int dw = (d + 63) / 64;
        std::vector<Bits> omega(d, Bits(dw, 0));
        for (int i = 0; i < d; ++i) {
            for (int j = i + 1; j < d; ++j) {
                if (symp(j_basis[i], j_basis[j])) {
                    flipb(omega[i], j);
                    flipb(omega[j], i);
                }
            }
        }
        const int rk = rank_of(omega);
        const int val = rk / 2;
        cache[D] = val;
        return val;
    }
};

// [P2.2, 2026-12-05] Exact Gamma-kernel cut-entropy evaluator (note Prop. 5.9 / hybrid_cap CapModel)
// for full-readout circuits (m == n), supporting both single-axis events and multi-axis
// commuting-group / multi-qubit-block events.
// Computes K_D once per frontier state D in O(E^3/64), then
//   L(D U {j}) = S(D) + rank_j(K_D) - len(j)
// in O(len(j) * E) bit ops per candidate j.
struct GammaCut {
    int K = 0;                                      // number of events
    int E = 0;                                      // total atomic axes across all events
    int tw = 0;                                     // words for 2*E bits
    std::vector<int> ev_start;                      // event e -> first atomic axis index
    std::vector<int> ev_len;                        // event e -> number of atomic axes
    std::vector<Bits> G;                            // E stabilizer generators on 2*E bits [x | z]
    bool valid = false;

    static GammaCut build_grouped(int n, const std::vector<std::vector<SP>>& event_axes,
                                  const std::vector<SP>& outs) {
        GammaCut gc;
        const int K = static_cast<int>(event_axes.size());
        if (static_cast<int>(outs.size()) != n || K == 0) return gc;
        gc.K = K;
        gc.ev_start.resize(K);
        gc.ev_len.resize(K);
        std::vector<SP> axes;
        int total_e = 0;
        for (int e = 0; e < K; ++e) {
            gc.ev_start[e] = total_e;
            gc.ev_len[e] = static_cast<int>(event_axes[e].size());
            if (gc.ev_len[e] == 0) return gc;
            total_e += gc.ev_len[e];
        }
        axes.reserve(total_e);
        for (int e = 0; e < K; ++e)
            for (const SP& a : event_axes[e]) axes.push_back(a);

        const int E = total_e;
        const int nw = (n + 63) / 64;
        const int tw = (2 * E + 63) / 64;
        gc.E = E;
        gc.tw = tw;

        struct Gen { SP data; Bits env; };
        std::vector<Gen> gens;
        gens.reserve(n + E);
        for (int q = 0; q < n; ++q) {
            Gen g{unit_pauli(nw), Bits(tw, 0)};
            setb(g.data.z, q, true);
            for (int j = 0; j < E; ++j)
                if (getb(axes[j].x, q)) flipb(g.env, j);
            gens.push_back(std::move(g));
        }
        for (int j = 0; j < E; ++j) {
            Gen g{axes[j], Bits(tw, 0)};
            for (int l = j + 1; l < E; ++l)
                if (symp(axes[j], axes[l])) flipb(g.env, l);
            flipb(g.env, E + j);
            gens.push_back(std::move(g));
        }
        const int ng = static_cast<int>(gens.size());
        const int ngw = (ng + 63) / 64;
        std::vector<int> piv_idx(n, -1);
        std::vector<Bits> piv_row, piv_hist, null;
        piv_row.reserve(n);
        piv_hist.reserve(n);
        for (int i = 0; i < ng; ++i) {
            Bits row(nw, 0), hist(ngw, 0);
            flipb(hist, i);
            for (int k = 0; k < n; ++k)
                if (symp(gens[i].data, outs[k])) flipb(row, k);
            bool zero = true;
            while (true) {
                const int p = top_bit(row);
                if (p < 0) break;
                const int idx = piv_idx[p];
                if (idx >= 0) { xor_into(row, piv_row[idx]); xor_into(hist, piv_hist[idx]); }
                else {
                    piv_idx[p] = static_cast<int>(piv_row.size());
                    piv_row.push_back(std::move(row));
                    piv_hist.push_back(std::move(hist));
                    zero = false;
                    break;
                }
            }
            if (zero) null.push_back(std::move(hist));
        }
        std::vector<int> ech_idx(2 * E, -1);
        std::vector<Bits> ech_rows;
        ech_rows.reserve(E);
        for (const Bits& h : null) {
            Bits e(tw, 0);
            for (int i = 0; i < ng; ++i)
                if (getb(h, i)) xor_into(e, gens[i].env);
            Bits keep = e;
            while (true) {
                const int p = top_bit(e);
                if (p < 0) break;
                const int idx = ech_idx[p];
                if (idx >= 0) xor_into(e, ech_rows[idx]);
                else {
                    ech_idx[p] = static_cast<int>(ech_rows.size());
                    ech_rows.push_back(std::move(e));
                    gc.G.push_back(std::move(keep));
                    break;
                }
            }
        }
        gc.valid = (static_cast<int>(gc.G.size()) == E);
        return gc;
    }

    static GammaCut build(int n, const std::vector<SP>& axes, const std::vector<SP>& outs) {
        std::vector<std::vector<SP>> grouped(axes.size());
        for (size_t i = 0; i < axes.size(); ++i) grouped[i] = {axes[i]};
        return build_grouped(n, grouped, outs);
    }

    int set_entropy_kernel(const Bits& D, std::vector<Bits>& kernel) const {
        Bits mask(tw, 0);
        int d_cnt = 0;
        for (int e = 0; e < K; ++e) {
            if (!getb(D, e)) continue;
            const int a0 = ev_start[e], len = ev_len[e];
            for (int u = 0; u < len; ++u) {
                flipb(mask, a0 + u);
                flipb(mask, E + a0 + u);
            }
            d_cnt += len;
        }
        std::vector<int> piv_idx(2 * E, -1);
        std::vector<Bits> piv_row, piv_full;
        piv_row.reserve(E);
        piv_full.reserve(E);
        kernel.clear();
        for (int i = 0; i < E; ++i) {
            Bits row = G[i];
            for (int w = 0; w < tw; ++w) row[w] &= mask[w];
            Bits full = G[i];
            bool zero = true;
            while (true) {
                const int p = top_bit(row);
                if (p < 0) break;
                const int idx = piv_idx[p];
                if (idx >= 0) { xor_into(row, piv_row[idx]); xor_into(full, piv_full[idx]); }
                else {
                    piv_idx[p] = static_cast<int>(piv_row.size());
                    piv_row.push_back(std::move(row));
                    piv_full.push_back(std::move(full));
                    zero = false;
                    break;
                }
            }
            if (zero) kernel.push_back(std::move(full));
        }
        return (E - static_cast<int>(kernel.size())) - d_cnt;
    }

    // Delta L(D U {j}) - L(D) = rank(ker|_{axes(j)}) - len(j).
    int delta_at(const std::vector<Bits>& ker, int j) const {
        const int a0 = ev_start[j];
        const int len = ev_len[j];
        if (len == 1) {
            int seen = 0;
            for (const Bits& k : ker) {
                const int val = (getb(k, a0) ? 1 : 0) | (getb(k, E + a0) ? 2 : 0);
                if (val) {
                    seen |= 1 << val;
                    if (__builtin_popcount(seen) >= 2) return 1;  // rank 2 - 1
                }
            }
            return (seen ? 1 : 0) - 1;
        }
        const int cols = 2 * len;
        if (cols <= 64) {
            uint64_t piv[64] = {0};
            int rank = 0;
            for (const Bits& k : ker) {
                uint64_t row = 0;
                for (int u = 0; u < len; ++u) {
                    if (getb(k, a0 + u))     row |= uint64_t(1) << u;
                    if (getb(k, E + a0 + u)) row |= uint64_t(1) << (len + u);
                }
                while (row) {
                    const int p = 63 - __builtin_clzll(row);
                    if (piv[p]) row ^= piv[p];
                    else {
                        piv[p] = row;
                        if (++rank == cols) return rank - len;
                        break;
                    }
                }
            }
            return rank - len;
        }
        // Fallback for very wide groups (> 32 axes)
        const int rw = (cols + 63) / 64;
        std::vector<int> piv_idx(cols, -1);
        std::vector<Bits> piv_rows;
        piv_rows.reserve(cols);
        for (const Bits& k : ker) {
            Bits row(rw, 0);
            for (int u = 0; u < len; ++u) {
                if (getb(k, a0 + u))     flipb(row, u);
                if (getb(k, E + a0 + u)) flipb(row, len + u);
            }
            while (true) {
                const int p = top_bit(row);
                if (p < 0) break;
                const int idx = piv_idx[p];
                if (idx >= 0) xor_into(row, piv_rows[idx]);
                else {
                    piv_idx[p] = static_cast<int>(piv_rows.size());
                    piv_rows.push_back(std::move(row));
                    if (static_cast<int>(piv_rows.size()) == cols) return cols - len;
                    break;
                }
            }
        }
        return static_cast<int>(piv_rows.size()) - len;
    }

    int L(const Bits& D) const {
        std::vector<Bits> ker;
        return set_entropy_kernel(D, ker);
    }
};

// [P2.2, 2026-12-05] Commuting qubit-reuse schedule projected to a pred-valid event order
// (solves note Open Question 2: seeding --reorder with a qubit-reuse order closes the 3-regular
// QAOA gap and matches native qubit reuse up to +1 on Clifford+T circuits).
std::vector<int> qubit_reuse_event_order(int n, const std::vector<Op>& ops,
                                         const std::vector<int>& ev_ops,
                                         const std::vector<Bits>& pred) {
    const int K = static_cast<int>(ev_ops.size());
    if (K <= 1 || n <= 0) {
        std::vector<int> id(K);
        for (int i = 0; i < K; ++i) id[i] = i;
        return id;
    }
    std::map<int, int> op_to_ev;
    for (int e = 0; e < K; ++e) op_to_ev[ev_ops[e]] = e;

    auto is_diag1 = [](const std::string& g) {
        return g == "s" || g == "t" || g == "tdg" || g == "rz";
    };
    struct FOp {
        std::string g;
        std::vector<int> q;
        int ev = -1;
    };
    std::vector<FOp> fops;
    fops.reserve(ops.size());
    for (size_t i = 0; i < ops.size(); ) {
        if (i + 2 < ops.size()) {
            const Op &a = ops[i], &b = ops[i + 1], &c = ops[i + 2];
            if (a.g == "h" && b.g == "cx" && c.g == "h" && a.q[0] == b.q[1] && c.q[0] == b.q[1]) {
                fops.push_back({"cz", b.q, -1});
                i += 3;
                continue;
            }
            if (a.g == "cx" && c.g == "cx" && a.q == c.q && is_diag1(b.g) && b.q[0] == a.q[1]) {
                auto it = op_to_ev.find(static_cast<int>(i + 1));
                fops.push_back({"zz", a.q, it == op_to_ev.end() ? -1 : it->second});
                i += 3;
                continue;
            }
        }
        auto it = op_to_ev.find(static_cast<int>(i));
        fops.push_back({ops[i].g, ops[i].q, it == op_to_ev.end() ? -1 : it->second});
        ++i;
    }

    const int G = static_cast<int>(fops.size());
    const int gw = (G + 63) / 64;
    auto type_on = [](const FOp& o, int idx) -> char {
        if (o.g == "s" || o.g == "t" || o.g == "tdg" || o.g == "rz" ||
            o.g == "cz" || o.g == "zz" || o.g == "cs" || o.g == "csdg" || o.g == "ccz")
            return 'Z';
        if (o.g == "cx") return idx == 0 ? 'Z' : 'X';
        return 'G';
    };

    std::vector<Bits> fpred(G, Bits(gw, 0));
    std::vector<std::vector<int>> succ(G);
    std::vector<int> total_on(n, 0);
    std::vector<std::vector<int>> gates_of(n);
    std::vector<char> cur_ty(n, 0);
    std::vector<std::vector<int>> cur_mem(n), prev_mem(n);
    for (int j = 0; j < G; ++j) {
        const auto& qs = fops[j].q;
        for (size_t idx = 0; idx < qs.size(); ++idx) {
            const int q = qs[idx];
            ++total_on[q];
            gates_of[q].push_back(j);
            const char ty = type_on(fops[j], static_cast<int>(idx));
            if (cur_ty[q] == ty && ty != 'G') {
                for (int p : prev_mem[q])
                    if (!getb(fpred[j], p)) { flipb(fpred[j], p); succ[p].push_back(j); }
                cur_mem[q].push_back(j);
            } else {
                if (cur_ty[q] != 0) {
                    prev_mem[q] = cur_mem[q];
                    for (int p : prev_mem[q])
                        if (!getb(fpred[j], p)) { flipb(fpred[j], p); succ[p].push_back(j); }
                }
                cur_ty[q] = ty;
                cur_mem[q] = {j};
            }
        }
    }
    std::vector<int> used;
    for (int q = 0; q < n; ++q) if (total_on[q] > 0) used.push_back(q);
    std::vector<std::vector<int>> first_on(n);
    for (int q : used) {
        for (int j : gates_of[q]) {
            bool has_q_pred = false;
            for (int p : gates_of[q]) {
                if (p >= j) break;
                if (getb(fpred[j], p)) { has_q_pred = true; break; }
            }
            if (!has_q_pred) first_on[q].push_back(j);
        }
    }

    auto ready = [&](const Bits& done, int j) {
        if (getb(done, j)) return false;
        for (int w = 0; w < gw; ++w) if (fpred[j][w] & ~done[w]) return false;
        return true;
    };
    auto absorb = [&](Bits& done, std::vector<int>& cnt, std::vector<int>& ev_seq,
                      std::vector<int>& work) {
        while (!work.empty()) {
            const int j = work.back();
            work.pop_back();
            if (!ready(done, j)) continue;
            bool all_started = true;
            for (int q : fops[j].q) if (cnt[q] == 0) { all_started = false; break; }
            if (!all_started) continue;
            flipb(done, j);
            if (fops[j].ev >= 0) ev_seq.push_back(fops[j].ev);
            for (int q : fops[j].q) ++cnt[q];
            for (int s : succ[j]) work.push_back(s);
        }
    };
    auto live_wires = [&](const std::vector<int>& cnt) {
        int lv = 0;
        for (int q : used) if (cnt[q] > 0 && cnt[q] < total_on[q]) ++lv;
        return lv;
    };

    struct RState {
        Bits done;
        std::vector<int> cnt;
        std::vector<int> ev_seq;
        int peak = 0, live = 0, n_done = 0;
    };
    const int B_REUSE = 16;
    std::vector<RState> front;
    front.push_back({Bits(gw, 0), std::vector<int>(n, 0), {}, 0, 0, 0});
    std::vector<int> best_ev_seq;
    int best_peak = n + 1;

    while (!front.empty()) {
        std::map<Bits, RState> nxt;
        for (const RState& st : front) {
            if (st.n_done == G) {
                if (st.peak < best_peak) { best_peak = st.peak; best_ev_seq = st.ev_seq; }
                continue;
            }
            const int lv = st.live;
            std::set<int> seen_j;
            for (int q : used) {
                if (st.cnt[q] != 0) continue;
                for (int j : first_on[q]) {
                    if (!seen_j.insert(j).second || !ready(st.done, j)) continue;
                    int added = 0;
                    for (int r : fops[j].q) if (st.cnt[r] == 0) ++added;
                    const int pk = std::max(st.peak, lv + added);
                    if (pk >= best_peak) continue;
                    RState ns = st;
                    flipb(ns.done, j);
                    if (fops[j].ev >= 0) ns.ev_seq.push_back(fops[j].ev);
                    std::vector<int> work = succ[j];
                    for (int r : fops[j].q) {
                        if (ns.cnt[r] == 0)
                            work.insert(work.end(), gates_of[r].begin(), gates_of[r].end());
                        ++ns.cnt[r];
                    }
                    absorb(ns.done, ns.cnt, ns.ev_seq, work);
                    ns.peak = pk;
                    ns.live = live_wires(ns.cnt);
                    int nd = 0;
                    for (uint64_t w : ns.done) nd += popc(w);
                    ns.n_done = nd;
                    if (ns.n_done == G) {
                        if (ns.peak < best_peak) { best_peak = ns.peak; best_ev_seq = ns.ev_seq; }
                        continue;
                    }
                    auto it = nxt.find(ns.done);
                    if (it == nxt.end() || ns.peak < it->second.peak ||
                        (ns.peak == it->second.peak && ns.live < it->second.live))
                        nxt[ns.done] = std::move(ns);
                }
            }
        }
        front.clear();
        for (auto& kv : nxt) front.push_back(std::move(kv.second));
        std::sort(front.begin(), front.end(), [](const RState& a, const RState& b) {
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.live != b.live) return a.live < b.live;
            return a.n_done > b.n_done;
        });
        if (static_cast<int>(front.size()) > B_REUSE) front.resize(B_REUSE);
    }

    // Priority of each event from the qubit-reuse schedule (unseen events keep circuit order).
    std::vector<int> prio(K, K);
    for (size_t i = 0; i < best_ev_seq.size(); ++i)
        if (best_ev_seq[i] >= 0 && best_ev_seq[i] < K && prio[best_ev_seq[i]] == K)
            prio[best_ev_seq[i]] = static_cast<int>(i);

    // Kahn topological sort respecting `pred` with priority = qubit-reuse order.
    std::vector<int> indeg(K, 0);
    std::vector<std::vector<int>> esucc(K);
    for (int f = 0; f < K; ++f)
        for (int e = 0; e < K; ++e)
            if (getb(pred[f], e)) { ++indeg[f]; esucc[e].push_back(f); }
    using P = std::pair<int, int>;   // (prio, event_id)
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    for (int e = 0; e < K; ++e) if (indeg[e] == 0) pq.push({prio[e], e});
    std::vector<int> order;
    order.reserve(K);
    while (!pq.empty()) {
        const int e = pq.top().second;
        pq.pop();
        order.push_back(e);
        for (int f : esucc[e]) if (--indeg[f] == 0) pq.push({prio[f], f});
    }
    return order;
}

}  // namespace

int& reorder_test_violate() { static int on = 0; return on; }

int& rot_test_mutation() { static int m = 0; return m; }
int& identity_event_test_keep() { static int on = 0; return on; }   // [bug 10] control

// ---------------------------------------------------------------- [review 2026-12-05, P1.1]
int& group_rank_cap() { static int cap = 63; return cap; }

std::vector<uint64_t> kernel_masks(const std::vector<uint64_t>& rows, int width) {
    std::map<int, uint64_t> piv;                    // pivot (top bit) -> fully reduced row
    for (uint64_t r : rows) {
        for (const auto& [p, b] : piv) if ((r >> p) & 1) r ^= b;
        if (!r) continue;
        const int p = 63 - __builtin_clzll(r);
        for (auto& [p2, b2] : piv) if ((b2 >> p) & 1) b2 ^= r;
        piv[p] = r;
    }
    std::vector<uint64_t> out;
    for (int f = 0; f < width; ++f) {
        if (piv.count(f)) continue;
        uint64_t v = uint64_t(1) << f;
        for (const auto& [p, b] : piv) if ((b >> f) & 1) v |= uint64_t(1) << p;
        out.push_back(v);
    }
    return out;
}

uint64_t coset_min(uint64_t x, const std::vector<uint64_t>& gens) {
    std::map<int, uint64_t, std::greater<int>> ech;   // top bit -> vector with that top bit
    for (uint64_t m : gens) {
        while (m) {
            const int p = 63 - __builtin_clzll(m);
            auto it = ech.find(p);
            if (it == ech.end()) { ech[p] = m; break; }
            m ^= it->second;
        }
    }
    // from the highest pivot down: a pivot bit that is set is cleared (the vector changes lower
    // bits only).  The result has no pivot bit, and that element of the coset is the smallest.
    for (const auto& [p, b] : ech) if ((x >> p) & 1) x ^= b;
    return x;
}

int& two_sided_test_shift() { static int shift = 0; return shift; }

int& complete_readouts_mode() { static int m = 0; return m; }
bool& min_area_mode() { static bool m = false; return m; }

namespace {
ReorderAudit* g_active_audit = nullptr;
long g_active_dp_limit = 250000;
}  // namespace

void set_active_reorder_audit(ReorderAudit* audit, long dp_prefix_limit) {
    g_active_audit = audit;
    g_active_dp_limit = dp_prefix_limit;
}

const char* reorder_opt_name(ReorderOpt o) {
    switch (o) {
        case ReorderOpt::Width:         return "width";
        case ReorderOpt::Area:          return "area";
        case ReorderOpt::MaxAge:        return "max-age";
        case ReorderOpt::Cx:            return "cx";
        case ReorderOpt::FeedbackDepth: return "feedback-depth";
    }
    return "width";
}

ReorderOpt parse_reorder_opt(const std::string& s) {
    if (s == "width") return ReorderOpt::Width;
    if (s == "area") return ReorderOpt::Area;
    if (s == "max-age" || s == "max_age" || s == "age") return ReorderOpt::MaxAge;
    if (s == "cx" || s == "cnot") return ReorderOpt::Cx;
    if (s == "feedback-depth" || s == "feedback_depth" || s == "fb-depth" || s == "depth")
        return ReorderOpt::FeedbackDepth;
    throw std::invalid_argument(
        "--opt must be width, area, max-age, cx, or feedback-depth");
}

int& target_width_budget() { static int w = -1; return w; }
ReorderOpt& reorder_opt_mode() { static ReorderOpt o = ReorderOpt::Width; return o; }
int& reorder_exact_k_default() { static int k = 0; return k; }

RotReduceConfig RotReduceConfig::from_globals() {
    RotReduceConfig cfg;
    cfg.complete_readouts = complete_readouts_mode();
    cfg.min_area = min_area_mode();
    cfg.target_width = target_width_budget();
    cfg.reorder_opt = reorder_opt_mode();
    cfg.group_rank_cap = ::group_rank_cap();
    cfg.reorder_exact_k = reorder_exact_k_default();
    cfg.no_t_merge = false;
    cfg.iter_free_merge = iter_free_merge_mode();
    return cfg;
}

std::string compiled_schedule_to_json(const CompiledSchedule& sched) {
    auto esc = [](const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:   out.push_back(static_cast<char>(c)); break;
            }
        }
        return out;
    };
    std::ostringstream js;
    js << "{"
       << "\"schema\":" << sched.schema
       << ",\"q_in\":" << sched.q_in
       << ",\"q_out\":" << sched.q_out
       << ",\"mode\":" << sched.mode
       << ",\"k_events\":" << sched.k_events
       << ",\"magic_in\":" << sched.magic_in
       << ",\"magic_out\":" << sched.magic_out
       << ",\"rot_in\":" << sched.rot_in
       << ",\"rot_out\":" << sched.rot_out
       << ",\"n_aux\":" << sched.n_aux
       << ",\"n_early\":" << sched.n_early
       << ",\"n_completed\":" << sched.n_completed
       << ",\"cut_before\":" << sched.cut_before
       << ",\"cut_after\":" << sched.cut_after
       << ",\"peak_before\":" << sched.peak_before
       << ",\"peak_after\":" << sched.peak_after
       << ",\"area_before\":" << sched.area_before
       << ",\"area_after\":" << sched.area_after
       << ",\"fb_rounds_before\":" << sched.fb_rounds_before
       << ",\"fb_rounds_after\":" << sched.fb_rounds_after
       << ",\"moved\":" << sched.moved
       << ",\"exact_dp_used\":" << (sched.exact_dp_used ? "true" : "false")
       << ",\"prepass_winner\":\"" << esc(sched.prepass_winner) << "\""
       << ",\"events\":[";
    for (size_t i = 0; i < sched.events.size(); ++i) {
        const auto& ev = sched.events[i];
        if (i) js << ",";
        js << "{"
           << "\"id\":" << ev.id
           << ",\"scheduled_pos\":" << ev.scheduled_pos
           << ",\"kind\":\"" << esc(ev.kind) << "\""
           << ",\"block_size\":" << ev.block_size
           << ",\"l_before\":" << ev.l_before
           << ",\"l_after\":" << ev.l_after
           << ",\"peak_step\":" << ev.peak_step
           << ",\"early_readouts\":" << ev.early_readouts
           << ",\"preds\":[";
        for (size_t j = 0; j < ev.preds.size(); ++j) {
            if (j) js << ",";
            js << ev.preds[j];
        }
        js << "]}";
    }
    js << "]}\n";
    return js.str();
}

int& complete_readouts_test_bad() { static int b = 0; return b; }

int& iter_free_merge_mode() { static int m = 1; return m; }

namespace {

inline bool same_unsigned(const SP& a, const SP& b) {
    return a.x == b.x && a.z == b.z;
}

inline int rel_sign(const SP& a, const SP& b) {
    // Assumes same_unsigned(a, b) and Hermitian a, b
    return ((a.r - b.r) & 3) == 2 ? -1 : 1;
}

double parse_rz_angle(const std::string& line) {
    const size_t p0 = line.find('(');
    const size_t p1 = line.find(')');
    if (p0 == std::string::npos || p1 == std::string::npos || p1 <= p0 + 1)
        throw std::logic_error("parse_rz_angle: bad line " + line);
    return std::stod(line.substr(p0 + 1, p1 - p0 - 1));
}

std::string fmt_rz_line(int q, double theta) {
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    constexpr double PI = 3.1415926535897932384626433832795;
    double t = std::fmod(theta, TWO_PI);
    if (t > PI) t -= TWO_PI;
    if (t <= -PI) t += TWO_PI;
    std::ostringstream ss;
    ss << "rz(" << std::setprecision(17) << t << ") " << Q(q) << ";\n";
    return ss.str();
}

struct FlatXBasis {
    int n = 0, nw = 0;
    std::vector<int> piv_idx;
    std::vector<Bits> rows;
    void init(int n_) { n = n_; nw = (n + 63) / 64; piv_idx.assign(n, -1); rows.clear(); rows.reserve(n); }
    void add(const Bits& v0) {
        Bits v = v0;
        while (true) {
            const int p = top_bit(v);
            if (p < 0) return;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(rows.size());
                rows.push_back(std::move(v));
                return;
            }
            xor_into(v, rows[idx]);
        }
    }
};

struct FlatSPBasis {
    int n = 0, nw = 0;
    std::vector<int> piv_idx;
    std::vector<SP> rows;
    void init(int n_) { n = n_; nw = (n + 63) / 64; piv_idx.assign(2 * n, -1); rows.clear(); rows.reserve(2 * n); }
    void add(const SP& s0) {
        SP s = s0;
        s.r = 0;
        while (true) {
            const int p = sp_top_bit(s, n);
            if (p < 0) return;
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = static_cast<int>(rows.size());
                rows.push_back(std::move(s));
                return;
            }
            sp_xor(s, rows[idx]);
        }
    }
};

int rank_masks_flat(const std::vector<Mask>& ms, std::vector<Mask>* basis_out = nullptr) {
    int piv_idx[64];
    for (int i = 0; i < 64; ++i) piv_idx[i] = -1;
    Mask piv_val[64];
    int n_piv = 0;
    for (Mask m0 : ms) {
        Mask m = m0;
        while (m) {
            const int p = top_of(m);
            const int idx = piv_idx[p];
            if (idx < 0) {
                piv_idx[p] = n_piv;
                piv_val[n_piv++] = m;
                if (basis_out) basis_out->push_back(m0);
                break;
            }
            m ^= piv_val[idx];
        }
    }
    return n_piv;
}

bool is_clifford_diag_table(const std::vector<int>& f, int k,
                            std::vector<int>& lin_out,
                            std::vector<std::tuple<int, int, int>>& quad_out) {
    const int base = f[0];
    auto g = [&](int x) { return ((f[x] - base) % 8 + 8) % 8; };
    lin_out.assign(k, 0);
    quad_out.clear();
    for (int a = 0; a < k; ++a) {
        const int va = g(1 << a);
        if (va & 1) return false;
        lin_out[a] = (va / 2) % 4;
    }
    for (int a = 0; a < k; ++a) {
        for (int b = a + 1; b < k; ++b) {
            const int d = ((g((1 << a) | (1 << b)) - g(1 << a) - g(1 << b)) % 8 + 8) % 8;
            if (d != 0 && d != 4) return false;
            if (d == 4) quad_out.emplace_back(a, b, 1);
        }
    }
    for (int x = 0; x < (1 << k); ++x) {
        int pred = 0;
        for (int a = 0; a < k; ++a) if ((x >> a) & 1) pred += 2 * lin_out[a];
        for (auto [a, b, c] : quad_out) if (((x >> a) & 1) && ((x >> b) & 1)) pred += 4 * c;
        if ((pred & 7) != g(x)) return false;
    }
    return true;
}

} // namespace

static GroupPassStats free_group_pass_once(std::vector<std::string>& lines, int q_count, int mode,
                                           const RotReduceConfig& cfg, bool aux_free_only,
                                           CompiledSchedule* schedule_out = nullptr) {
    const int complete_mode = cfg.complete_readouts;
    const bool no_t_merge = cfg.no_t_merge;
    GroupPassStats st;
    st.mode = mode;
    const int n = q_count;
    const int nw = (n + 63) / 64;

    // ---------------------------------------------------------------- parse
    std::vector<Op> ops;
    std::vector<int> measured;
    std::set<int> measured_set;
    for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
        const std::string& l = lines[i];
        if (sw(l, "OPENQASM") || sw(l, "include") || sw(l, "qreg ") || sw(l, "creg ") ||
            sw(l, "barrier"))
            continue;
        if (sw(l, "measure ")) {
            if (l.find("c_stab[") == std::string::npos) { st.skip = "non-output measurement"; return st; }
            const int mq = stab_operands(l).at(0);
            if (measured_set.insert(mq).second) measured.push_back(mq);
            continue;
        }
        // [rotations, 2026-12-04] "rz(<angle>) q_stab[w];": one-axis gate, line kept verbatim
        std::string g = sw(l, "rz(") ? "rz" : l.substr(0, l.find(' '));
        static const std::set<std::string> ok = {"h", "s", "cx", "t", "tdg", "cs", "csdg", "ccz", "rz"};
        if (!ok.count(g)) { st.skip = "unsupported line: " + l.substr(0, l.find_last_not_of("\r\n") + 1); return st; }
        if (g == "rz" && stab_operands(l).size() != 1) { st.skip = "malformed rotation line"; return st; }
        ops.push_back({i, g, stab_operands(l)});
        // a gate after a readout is fine unless it acts on a measured qubit (then the readouts
        // are not equivalent to measurements at the end)
        for (int q : ops.back().q)
            if (measured_set.count(q)) { st.skip = "gate on an already measured qubit"; return st; }
    }

    // ---------------------------------------------------------------- rotation frame (signed)
    std::vector<SP> IX(n), IZ(n);
    for (int q = 0; q < n; ++q) {
        IX[q] = unit_pauli(nw); setb(IX[q].x, q, true);
        IZ[q] = unit_pauli(nw); setb(IZ[q].z, q, true);
    }
    std::vector<Gate> gates;
    for (int i = 0; i < static_cast<int>(ops.size()); ++i) {
        const Op& o = ops[i];
        if (o.g == "h") std::swap(IX[o.q[0]], IZ[o.q[0]]);
        else if (o.g == "s") {               // S^dag X S = -Y = i^3 X Z
            const int q = o.q[0];
            IX[q] = smul(IX[q], IZ[q]);
            IX[q].r = (IX[q].r + 3) & 3;
        } else if (o.g == "cx") {
            const int a = o.q[0], b = o.q[1];
            IX[a] = smul(IX[a], IX[b]);
            IZ[b] = smul(IZ[a], IZ[b]);
        } else {
            Gate G{i, o.g, o.q, {}};
            for (int w : o.q) G.axes.push_back(IZ[w]);
            gates.push_back(std::move(G));
        }
    }
    std::vector<SP> outs;
    for (int q : measured) outs.push_back(IZ[q]);
    for (const auto& G : gates) {
        if (G.kind == "rz") ++st.rot_in;               // [rotations] counted apart
        else st.magic_in += static_cast<int>(G.wires.size());
    }
    if (gates.empty()) { st.skip = "no magic gate"; return st; }

    // ---------------------------------------------------------------- groups
    // [review 2026-12-05, P1.1] largest rank of a T-group: group_rank_cap(), default 63 (the
    // full Mask width; polynomial kernel_masks / coset_min eliminate the old 2^12 cap).
    const int KMAX = std::max(1, std::min(cfg.group_rank_cap, 63));
    std::vector<Entry> E;
    for (int j = 0; j < static_cast<int>(gates.size()); ++j) {
        const Gate& G = gates[j];
        // [rotations] an rz is its own entry (never in a T-group, never merged); a T gate moves
        // back past it only if their axes commute (the loop below, and the B4 rule)
        if (G.wires.size() > 1 || G.kind == "rz") {
            Entry e;
            e.gates = {j};
            e.gens = G.axes;
            E.push_back(std::move(e));
            continue;
        }
        const SP& R = G.axes[0];
        const Bits Rv = cat(R);
        int target = -1;
        if (!no_t_merge) {
            for (int k = static_cast<int>(E.size()) - 1; k >= 0; --k) {
                bool comm = true;
                for (const SP& A : E[k].gens) if (symp(A, R)) { comm = false; break; }
                if (!comm) break;
                // [B4, 2026-12-03] The emission below moves a merged member to its class head's
                // line, and measures M = R_j R_h there. So R must also commute with every magic gate
                // that lies in the CIRCUIT between this group's first gate and j: a gate that joined
                // an EARLIER group can sit there and is not covered by the check above (random grid
                // circuits hit this). An earlier group spans a longer range, so stop here as well.
                for (int x = E[k].gates.front() + 1; x < j && comm; ++x)
                    for (const SP& A : gates[x].axes) if (symp(A, R)) { comm = false; break; }
                if (!comm) break;
                if (E[k].tgroup && E[k].basis.rank_with(Rv) <= KMAX) target = k;
            }
        }
        if (target < 0) {
            Entry e;
            e.tgroup = true;
            E.push_back(std::move(e));
            target = static_cast<int>(E.size()) - 1;
        }
        Entry& e = E[target];
        e.gates.push_back(j);
        if (e.basis.add(Rv)) e.gens.push_back(R);
    }
    for (auto& e : E) {
        if (!e.tgroup) continue;
        ++st.groups;
        st.max_group = std::max(st.max_group, static_cast<int>(e.gates.size()));
        st.max_rank = std::max(st.max_rank, e.basis.k);          // [review 2026-12-05, P1.1]
        for (int j : e.gates) {
            Bits v = cat(gates[j].axes[0]);
            e.coord.push_back(e.basis.reduce(v));
            if (top_bit(v) >= 0) throw std::logic_error("free_group_pass: member outside its group");
        }
    }

    // ---------------------------------------------------------------- closure
    const int N = static_cast<int>(E.size());
    std::vector<State> S(N);
    auto elem = [&](const Entry& e, Mask s) {
        SP P = unit_pauli(nw);
        for (size_t w = 0; w < e.gens.size(); ++w) if ((s >> w) & 1) P = smul(P, e.gens[w]);
        return P;
    };
    auto set_state = [&](int j, const std::vector<Mask>& F) {
        const Entry& e = E[j];
        const int k = static_cast<int>(e.gens.size());
        std::vector<Mask> gensF;
        const int rk = rank_masks(F, &gensF);
        int cls;
        if (rk == k) cls = 3;
        else if (!e.tgroup && gates[e.gates[0]].kind == "ccz" && rk == 2) cls = 2;
        else cls = rk > 0 ? 1 : 0;
        State s;
        s.cls = cls;
        s.F = F;
        s.gensF = gensF;
        if (cls == 2) {
            for (Mask g : gensF) s.eff.push_back(elem(e, g));
        } else if (cls != 3) {
            if (e.tgroup && rk > 0) {
                std::vector<Mask> kept;
                kept.reserve(e.gates.size());
                for (size_t t = 0; t < e.gates.size(); ++t) {
                    if (coset_min(e.coord[t], gensF) != 0) kept.push_back(e.coord[t]);
                }
                std::vector<Mask> basis;
                rank_masks(kept, &basis);
                for (Mask g : basis) s.eff.push_back(elem(e, g));
            } else {
                s.eff = e.gens;
            }
        }
        if (rot_test_mutation() == 2 && gates[e.gates[0]].kind == "rz") s.eff.clear();   // test control
        S[j] = std::move(s);
    };
    for (int j = 0; j < N; ++j) set_state(j, {});

    if (mode >= 2) {
        int total_rank = 0;
        for (int j = 0; j < N; ++j) total_rank += static_cast<int>(E[j].gens.size());
        const int max_sweeps = std::max(4 * N + 4, 2 + total_rank);
        // Flat-pivot incremental closure: O(N * n^2 / 64) per sweep using backward suffix basis Q_suff[j]
        // and forward prefix basis X_pref instead of rebuilding a std::map per gate.
        std::vector<int> piv_idx(n, -1);
        std::vector<Bits> piv_v;
        std::vector<Mask> piv_r;
        piv_v.reserve(n);
        piv_r.reserve(n);
        std::vector<Mask> cons, cb;
        std::vector<std::vector<SP>> Q_suff(N);
        FlatXBasis X_pref;
        FlatSPBasis Q_run;
        auto free_subgroup_fast = [&](int j, const FlatXBasis& xp, const std::vector<SP>& qs) {
            const Entry& e = E[j];
            const int k = static_cast<int>(e.gens.size());
            std::fill(piv_idx.begin(), piv_idx.end(), -1);
            piv_v.clear();
            piv_r.clear();
            cons.clear();
            for (const Bits& xv : xp.rows) {
                const int p = top_bit(xv);
                piv_idx[p] = static_cast<int>(piv_v.size());
                piv_v.push_back(xv);
                piv_r.push_back(0);
            }
            auto add_x = [&](const Bits& x0, Mask rhs) {
                Bits v = x0;
                while (true) {
                    const int p = top_bit(v);
                    if (p < 0) { if (rhs) cons.push_back(rhs); return; }
                    const int idx = piv_idx[p];
                    if (idx < 0) {
                        piv_idx[p] = static_cast<int>(piv_v.size());
                        piv_v.push_back(std::move(v));
                        piv_r.push_back(rhs);
                        return;
                    }
                    xor_into(v, piv_v[idx]);
                    rhs ^= piv_r[idx];
                }
            };
            for (const SP& g : (e.tgroup ? S[j].eff : e.gens)) add_x(g.x, 0);
            for (const SP& Y : qs) {
                Mask m = 0;
                for (int w = 0; w < k; ++w) if (symp(e.gens[w], Y)) m |= Mask(1) << w;
                add_x(Y.x, m);
            }
            cb.clear();
            rank_masks_flat(cons, &cb);
            // [review 2026-12-05, P1.1] F = {s : parity(s & c) = 0 for every constraint c}.  For a
            // T-group: its canonical basis, by Gaussian elimination (O(k^2)); the loop over all
            // 2^k subsets is kept for the blocks only (k <= 3), whose emission uses that order.
            if (e.tgroup) return kernel_masks(cb, k);
            std::vector<Mask> F;
            for (Mask s = 1; s < (Mask(1) << k); ++s) {
                bool good = true;
                for (Mask c : cb) if (popcm(s & c) & 1) { good = false; break; }
                if (good) F.push_back(s);
            }
            return F;
        };
        bool changed = true;
        while (changed) {
            changed = false;
            if (++st.sweeps > max_sweeps) throw std::logic_error("free_group_pass: closure does not converge");
            // Backward pass: Q_suff[j] = GF(2) basis of outs union S[j+1..N-1].eff
            Q_run.init(n);
            for (const SP& O : outs) Q_run.add(O);
            for (int j = N - 1; j >= 0; --j) {
                Q_suff[j] = Q_run.rows;
                for (const SP& Y : S[j].eff) Q_run.add(Y);
            }
            // Forward pass: X_pref accumulates S[0..j-1].eff
            X_pref.init(n);
            for (int j = 0; j < N; ++j) {
                if (S[j].cls != 3) {
                    auto F = free_subgroup_fast(j, X_pref, Q_suff[j]);
                    if (F != S[j].F) {
                        if (F.size() < S[j].F.size())
                            throw std::logic_error("free_group_pass: free subgroup shrank");
                        set_state(j, F);
                        changed = true;
                    }
                }
                for (const SP& Y : S[j].eff) X_pref.add(Y.x);
            }
        }
    }
    if (rot_test_mutation() == 1)                      // test control: a kept rotation "free"
        for (int j = 0; j < N; ++j)
            if (!E[j].tgroup && gates[E[j].gates[0]].kind == "rz" && S[j].cls == 0) {
                S[j].cls = 3;
                S[j].eff.clear();
                break;
            }

    // ---------------------------------------------------------------- emission
    auto forward = [&](const SP& P0, int upto_op) {   // C P C^dag, C = Cliffords of ops[0, upto)
        SP P = P0;
        for (int i = 0; i < upto_op; ++i) {
            const Op& o = ops[i];
            if (o.g == "h") {
                const int q = o.q[0];
                const bool a = getb(P.x, q), b = getb(P.z, q);
                if (a && b) P.r = (P.r + 2) & 3;
                setb(P.x, q, b); setb(P.z, q, a);
            } else if (o.g == "s") {
                const int q = o.q[0];
                if (getb(P.x, q)) { P.r = (P.r + 1) & 3; flipb(P.z, q); }
            } else if (o.g == "cx") {
                const int c = o.q[0], t = o.q[1];
                if (getb(P.x, c)) flipb(P.x, t);
                if (getb(P.z, t)) flipb(P.z, c);
            }
        }
        return P;
    };
    std::map<int, std::vector<std::string>> replace;   // line index -> replacement
    std::set<int> remove;
    int n_aux = 0;
    // [two-sided, 2026-12-03] every magic gate that stays in the circuit (class head with its
    // merged members, or block), with the axes its emitted lines are generated by.
    // [reorder, 2026-12-04] prec: the Paulis that decide whether two events may be exchanged
    // (all axes of a block, not only the effective ones: a reduced CCZ's Pauli correction is
    // a function of all its axes and need not commute with a gate that commutes with F).
    // [P2.2, 2026-12-05] members / is_tclass / is_rz kept for compact rotation-frame emission.
    struct Event {
        int op;
        int line;
        std::vector<SP> axes;
        std::vector<SP> prec;
        std::vector<int> members;
        bool is_tclass = false;
        bool is_rz = false;
        int block_size = 1;
    };
    std::vector<Event> events;
    // Lines measuring M; the basis changes that undo the pre-rotation go to `post`, so that the
    // caller can put the conditioned lines right after the measure line (the MBQC pattern only
    // attaches the if-lines that immediately follow a measurement).
    auto measure_pauli = [&](std::vector<std::string>& out, std::vector<std::string>& post_out,
                             const SP& M, int& bit) {
        const int aux = n + n_aux;
        bit = n_aux++;
        std::vector<std::string> pre, post, cxs;
        for (int q = 0; q < n; ++q) {
            const bool a = getb(M.x, q), b = getb(M.z, q);
            if (a && !b) { pre.push_back("h " + Q(q) + ";\n"); post.push_back("h " + Q(q) + ";\n"); }
            else if (a && b) {
                for (int i = 0; i < 3; ++i) pre.push_back("s " + Q(q) + ";\n");
                pre.push_back("h " + Q(q) + ";\n");
                post.push_back("h " + Q(q) + ";\n");
                post.push_back("s " + Q(q) + ";\n");
            }
            if (a || b) cxs.push_back("cx " + Q(q) + "," + Q(aux) + ";\n");
        }
        out.insert(out.end(), pre.begin(), pre.end());
        out.insert(out.end(), cxs.begin(), cxs.end());
        out.push_back("measure " + Q(aux) + " -> c_aux[" + std::to_string(bit) + "];\n");
        post_out = std::move(post);
        const int k = ((M.r - xz_overlap(M)) % 4 + 4) % 4;
        if (k != 0 && k != 2) throw std::logic_error("free_group_pass: non-Hermitian Pauli");
        return k == 0 ? 1 : -1;
    };

    for (int j = 0; j < N; ++j) {
        const Entry& e = E[j];
        const State& s = S[j];
        if (!e.tgroup) {                                   // CS / CS† / CCZ block, or rotation
            const Gate& G = gates[e.gates[0]];
            const int line = ops[G.op].line;
            const bool rot = G.kind == "rz";
            if (rot && s.cls != 0 && s.cls != 3) throw std::logic_error("free_group_pass: rotation partly reduced");
            if (s.cls == 3) { remove.insert(line); ++(rot ? st.rot_deleted : st.blocks_deleted); continue; }
            if (aux_free_only) continue;
            int bsize = 0;
            if (s.cls == 0) {
                if (rot) bsize = 1;
                else if (G.kind == "cs" || G.kind == "csdg") bsize = 2;
                else if (G.kind == "ccz") bsize = 3;
                else bsize = 1;
            }
            events.push_back({G.op, line, s.eff, G.axes, {e.gates[0]}, false, rot, bsize});
            if (s.cls == 0) continue;
            ++st.blocks_reduced;
            if (s.cls == 2) ++st.blocks_pauli;
            const int k = static_cast<int>(G.wires.size());
            const int r = static_cast<int>(s.gensF.size());
            // Order: the unconditioned part of the restriction (diagonal on the wires, so it
            // commutes with the parity measurements), the measurements, then every conditioned
            // line directly after the last measure line (MBQC attaches only those).
            std::vector<std::string> out, meas_part, uncond;
            std::vector<int> bits;
            for (Mask gm : s.gensF) {
                const int aux = n + n_aux;
                bits.push_back(n_aux++);
                for (int w = 0; w < k; ++w)
                    if ((gm >> w) & 1) meas_part.push_back("cx " + Q(G.wires[w]) + "," + Q(aux) + ";\n");
                meas_part.push_back("measure " + Q(aux) + " -> c_aux[" + std::to_string(bits.back()) + "];\n");
            }
            // complement wires Wc: x -> (y, x_Wc) bijective
            std::vector<int> Wc;
            std::vector<std::vector<int>> table;          // table[y][xp] = x
            for (uint32_t cm = 0; cm < (1u << k); ++cm) {
                if (popc32(cm) != k - r) continue;
                std::vector<int> wc;
                for (int w = 0; w < k; ++w) if ((cm >> w) & 1) wc.push_back(w);
                std::vector<std::vector<int>> tb(1u << r, std::vector<int>(1u << (k - r), -1));
                bool good = true;
                for (int x = 0; x < (1 << k) && good; ++x) {
                    int y = 0, xp = 0;
                    for (int i = 0; i < r; ++i) if (popcm(static_cast<Mask>(x) & s.gensF[i]) & 1) y |= 1 << i;
                    for (size_t a = 0; a < wc.size(); ++a) if ((x >> wc[a]) & 1) xp |= 1 << a;
                    if (tb[y][xp] >= 0) good = false; else tb[y][xp] = x;
                }
                if (good) { Wc = wc; table = tb; break; }
            }
            if (table.empty()) throw std::logic_error("free_group_pass: no complement");
            const int kc = static_cast<int>(Wc.size());
            std::vector<std::vector<int>> L(kc, std::vector<int>(1u << r));
            std::map<std::pair<int, int>, std::vector<int>> Qd;
            for (int a = 0; a < kc; ++a) for (int b = a + 1; b < kc; ++b) Qd[{a, b}] = std::vector<int>(1u << r);
            for (int y = 0; y < (1 << r); ++y) {
                const int base = phase_of(G.kind, table[y][0]);
                auto g = [&](int xp) { return ((phase_of(G.kind, table[y][xp]) - base) % 8 + 8) % 8; };
                for (int a = 0; a < kc; ++a) {
                    if (g(1 << a) % 2) throw std::logic_error("free_group_pass: restriction not Clifford");
                    L[a][y] = (g(1 << a) / 2) % 4;
                }
                for (auto& [ab, v] : Qd) {
                    const int d = ((g((1 << ab.first) | (1 << ab.second)) - g(1 << ab.first) -
                                    g(1 << ab.second)) % 8 + 8) % 8;
                    if (d != 0 && d != 4) throw std::logic_error("free_group_pass: restriction not Clifford");
                    v[y] = d / 4;
                }
                for (int xp = 0; xp < (1 << kc); ++xp) {
                    int pred = 0;
                    for (int a = 0; a < kc; ++a) if ((xp >> a) & 1) pred += 2 * L[a][y];
                    for (auto& [ab, v] : Qd)
                        if (((xp >> ab.first) & 1) && ((xp >> ab.second) & 1)) pred += 4 * v[y];
                    if (pred % 8 != g(xp)) throw std::logic_error("free_group_pass: restriction not of Clifford form");
                }
            }
            auto cond_S = [&](uint32_t Sm) {
                std::vector<int> bs;
                for (int i = 0; i < r; ++i) if ((Sm >> i) & 1) bs.push_back(bits[i]);
                return cond_of(bs);
            };
            for (int a = 0; a < kc; ++a) {
                const auto mo = moebius(L[a], r, 4);
                for (uint32_t Sm = 0; Sm < mo.size(); ++Sm)
                    for (int c = 0; c < mo[Sm]; ++c)
                        (Sm ? out : uncond).push_back(cond_S(Sm) + "s " + Q(G.wires[Wc[a]]) + ";\n");
            }
            for (auto& [ab, v] : Qd) {
                const auto mo = moebius(v, r, 2);
                const int wa = G.wires[Wc[ab.first]], wb = G.wires[Wc[ab.second]];
                for (uint32_t Sm = 0; Sm < mo.size(); ++Sm)
                    if (mo[Sm]) {
                        const std::string c = cond_S(Sm);
                        auto& dst = Sm ? out : uncond;
                        dst.push_back(c + "h " + Q(wb) + ";\n");
                        dst.push_back(c + "cx " + Q(wa) + "," + Q(wb) + ";\n");
                        dst.push_back(c + "h " + Q(wb) + ";\n");
                    }
            }
            std::vector<std::string> all = std::move(uncond);
            all.insert(all.end(), meas_part.begin(), meas_part.end());
            all.insert(all.end(), out.begin(), out.end());
            replace[line] = std::move(all);
            continue;
        }
        // T-group
        if (s.cls == 3) {
            for (int g : e.gates) remove.insert(ops[gates[g].op].line);
            st.deleted_t += static_cast<int>(e.gates.size());
            continue;
        }
        // [review 2026-12-05, P1.1] Classes modulo F: the representative of a member is the
        // smallest element of its coset, as before, now found by reduction with an echelon
        // basis of F (coset_min) instead of a minimum over all 2^rank elements of F.
        std::map<Mask, std::vector<int>> classes;         // canonical coordinate -> members
        for (size_t t = 0; t < e.gates.size(); ++t) {
            const Mask rep = coset_min(e.coord[t], s.gensF);
            if (aux_free_only) {
                if (rep == 0) classes[0].push_back(e.gates[t]);
                else classes[e.coord[t]].push_back(e.gates[t]);
            } else {
                classes[rep].push_back(e.gates[t]);
            }
        }
        for (auto& [rep, js] : classes) {
            std::sort(js.begin(), js.end(), [&](int a, int b) { return gates[a].op < gates[b].op; });
            if (rep == 0) {
                for (int g : js) remove.insert(ops[gates[g].op].line);
                st.deleted_t += static_cast<int>(js.size());
                continue;
            }
            const Gate& G0 = gates[js[0]];
            const int p0 = G0.op, w0 = G0.wires[0];
            const SP A0 = forward(G0.axes[0], p0);
            for (int i = 0; i < nw; ++i) {
                const uint64_t ez = (w0 >> 6) == i ? (1ULL << (w0 & 63)) : 0;
                if (A0.x[i] != 0 || A0.z[i] != ez || A0.r != 0)
                    throw std::logic_error("free_group_pass: frame mismatch");
            }
            // (the event of this class is recorded after the loop, [bug 10] below)
            // C(b) = c_0 + sum_i c_i eps_i (-1)^{b_i}: the b = 0 part on w0 first (diagonal on w0;
            // every measured M has Z or I on w0, so it commutes), then for each measured member
            // its measurement immediately followed by the conditioned S power, then the post
            // basis changes (they do not touch w0).
            int C = G0.kind == "t" ? 1 : -1;
            std::vector<std::string> meas_lines;
            for (size_t i = 1; i < js.size(); ++i) {
                const Gate& Gj = gates[js[i]];
                const int cj = Gj.kind == "t" ? 1 : -1;
                const SP M = smul(forward(Gj.axes[0], p0), A0);
                remove.insert(ops[Gj.op].line);
                ++st.merged;
                if (is_identity(M)) {                     // same axis: plain merge
                    if (M.r != 0 && M.r != 2) throw std::logic_error("free_group_pass: bad sign");
                    C += cj * (M.r == 0 ? 1 : -1);
                    continue;
                }
                if (getb(M.x, w0)) throw std::logic_error("free_group_pass: measured Pauli has X on the target wire");
                int bit = -1;
                std::vector<std::string> post;
                const int eps = measure_pauli(meas_lines, post, M, bit);
                C += cj * eps;
                tpow(meas_lines, w0, -2 * cj * eps, cond_of({bit}));
                meas_lines.insert(meas_lines.end(), post.begin(), post.end());
            }
            std::vector<std::string> out;
            tpow(out, w0, C, "");
            out.insert(out.end(), meas_lines.begin(), meas_lines.end());
            // [review 2026-12-05, bug 10] A class whose members all lie on one axis (no
            // measured member) and whose phases add to 0 mod 8 (e.g. T and T† that the T-count
            // optimizer could not bring together) emits no line at all.  Its event used to be
            // recorded all the same, before C was known: the axes of a gate that no longer
            // exists then held back every early readout anticommuting with them, entered the
            // cut function, and added precedences to --reorder.  It is recorded now only if
            // something is emitted.  (A class left as a pure Clifford, C even and nonzero,
            // keeps its event: S and Z on the axis do constrain what follows.)
            const bool emits_nothing = out.empty();
            if (emits_nothing) ++st.identity_classes;
            if (!emits_nothing || identity_event_test_keep()) {
                const int bsize = ((C & 1) != 0) ? 1 : 0;
                Event ev{p0, ops[p0].line, {}, {}, js, true, false, bsize};
                for (int g : js) ev.axes.push_back(gates[g].axes[0]);
                ev.prec = ev.axes;
                events.push_back(std::move(ev));
            }
            replace[ops[p0].line] = std::move(out);
        }
    }

    if (aux_free_only) {
        if (mode >= 2) {
            // Exact same-axis continuous rz(theta) + T/Tdg merging with pi/4 snapping (aux-free).
            constexpr double PI = 3.1415926535897932384626433832795;
            constexpr double PI4 = PI * 0.25;
            constexpr double TWO_PI = PI * 2.0;
            std::vector<int> live_1q;
            for (int j = 0; j < static_cast<int>(gates.size()); ++j) {
                const int ln = ops[gates[j].op].line;
                if (remove.count(ln) || replace.count(ln)) continue;
                if (gates[j].wires.size() == 1) live_1q.push_back(j);
            }
            std::vector<int> kept_idx;
            std::vector<double> kept_ang;
            std::vector<uint8_t> gate_dead(gates.size(), 0);
            auto angle_of_gate = [&](int gi) -> double {
                const auto& G = gates[gi];
                if (G.kind == "t") return PI4;
                if (G.kind == "tdg") return -PI4;
                return parse_rz_angle(lines[ops[G.op].line]);
            };
            for (size_t idx = 0; idx < live_1q.size(); ++idx) {
                const int gj = live_1q[idx];
                const Gate& G = gates[gj];
                const SP& R = G.axes[0];
                const bool g_is_t = (G.kind == "t" || G.kind == "tdg");
                int target = -1;
                if (G.kind == "rz" || (g_is_t && !no_t_merge)) {
                    for (int k = static_cast<int>(kept_idx.size()) - 1; k >= 0; --k) {
                        const int ga = kept_idx[k];
                        if (gate_dead[ga]) continue;
                        if (!same_unsigned(gates[ga].axes[0], R)) continue;
                        const bool ga_is_t = (gates[ga].kind == "t" || gates[ga].kind == "tdg");
                        if (no_t_merge && ga_is_t) continue;
                        if (gates[ga].kind != "rz" && G.kind != "rz") continue;
                        bool blocked = false;
                        for (int x = ga + 1; x < gj && !blocked; ++x) {
                            const int ln_x = ops[gates[x].op].line;
                            if (remove.count(ln_x) || gate_dead[x]) continue;
                            for (const SP& A : gates[x].axes)
                                if (symp(A, R)) { blocked = true; break; }
                        }
                        if (!blocked) { target = k; break; }
                    }
                }
                if (target < 0) {
                    kept_idx.push_back(gj);
                    kept_ang.push_back(angle_of_gate(gj));
                } else {
                    const int ga = kept_idx[target];
                    const int eta = rel_sign(R, gates[ga].axes[0]);
                    double sum = kept_ang[target] + eta * angle_of_gate(gj);
                    sum = std::fmod(sum, TWO_PI);
                    if (sum > PI) sum -= TWO_PI;
                    if (sum <= -PI) sum += TWO_PI;
                    kept_ang[target] = sum;
                    remove.insert(ops[G.op].line);
                    if (G.kind == "rz") ++st.rot_deleted;
                    gate_dead[gj] = 1;
                    ++st.merged;
                }
            }
            for (size_t k = 0; k < kept_idx.size(); ++k) {
                const int ga = kept_idx[k];
                const double theta = kept_ang[k];
                const double orig_theta = angle_of_gate(ga);
                if (std::abs(theta - orig_theta) < 1e-15) continue;
                const int ln = ops[gates[ga].op].line;
                const int w0 = gates[ga].wires[0];
                const double kf = std::round(theta / PI4);
                if (std::abs(theta - kf * PI4) < 1e-12) {
                    const int ki = static_cast<int>(kf);
                    std::vector<std::string> out;
                    tpow(out, w0, ki, "");
                    replace[ln] = std::move(out);
                    if (gates[ga].kind == "rz") ++st.rot_deleted;
                } else {
                    replace[ln] = {fmt_rz_line(w0, theta)};
                    if (gates[ga].kind != "rz") --st.rot_deleted;
                }
            }

            // Exact same-span commuting CS/CSdg/CCZ block merging (aux-free).
            // Two CS/CSdg blocks sharing the same 2D unsigned Pauli span, or two CCZ blocks
            // sharing the same 3D unsigned Pauli span (even under an arbitrary GL(k, F_2) basis
            // change and Pauli sign flips), multiply to a diagonal Clifford up to global phase.
            std::vector<int> live_blk;
            for (int j = 0; j < static_cast<int>(gates.size()); ++j) {
                const int ln = ops[gates[j].op].line;
                if (remove.count(ln) || replace.count(ln)) continue;
                if (gates[j].wires.size() == 2 || gates[j].wires.size() == 3)
                    live_blk.push_back(j);
            }
            std::vector<uint8_t> blk_used(gates.size(), 0);
            for (size_t b = 0; b < live_blk.size(); ++b) {
                const int g0 = live_blk[b];
                if (blk_used[g0]) continue;
                const Gate& G0 = gates[g0];
                const int k = static_cast<int>(G0.wires.size());
                // Precompute all 2^k signed products P_tab[s] = prod_{v : (s>>v)&1} G0.axes[v].
                // Since G0.axes pairwise commute and are Hermitian, every P_tab[s] is Hermitian.
                SP P_tab[8];
                P_tab[0] = unit_pauli(nw);
                for (int s = 1; s < (1 << k); ++s) {
                    const int lsb = __builtin_ctz(s);
                    P_tab[s] = smul(P_tab[s ^ (1 << lsb)], G0.axes[lsb]);
                }
                for (size_t b2 = b + 1; b2 < live_blk.size(); ++b2) {
                    const int g1 = live_blk[b2];
                    if (blk_used[g1]) continue;
                    const Gate& G1 = gates[g1];
                    if (static_cast<int>(G1.wires.size()) != k) continue;
                    int mask[3] = {0, 0, 0};
                    int eta[3] = {1, 1, 1};
                    bool matched = true;
                    for (int u = 0; u < k; ++u) {
                        int found = 0;
                        for (int s = 1; s < (1 << k); ++s) {
                            if (same_unsigned(G1.axes[u], P_tab[s])) {
                                found = s;
                                break;
                            }
                        }
                        if (found == 0) { matched = false; break; }
                        mask[u] = found;
                        eta[u] = rel_sign(G1.axes[u], P_tab[found]);
                    }
                    if (!matched) continue;
                    // Verify mask[0..k-1] form a basis of F_2^k (same k-dimensional span).
                    if (k == 2) {
                        if (mask[0] == mask[1]) continue;
                    } else {
                        if (mask[0] == mask[1] || mask[0] == mask[2] || mask[1] == mask[2] ||
                            (mask[0] ^ mask[1] ^ mask[2]) == 0)
                            continue;
                    }
                    bool blocked = false;
                    for (int x = g0 + 1; x < g1 && !blocked; ++x) {
                        const int ln_x = ops[gates[x].op].line;
                        if (remove.count(ln_x) || blk_used[x]) continue;
                        for (const SP& A : gates[x].axes) {
                            for (const SP& B : G0.axes) {
                                if (symp(A, B)) { blocked = true; break; }
                            }
                            if (blocked) break;
                        }
                    }
                    if (blocked) continue;
                    std::vector<int> f(1 << k, 0);
                    for (int x = 0; x < (1 << k); ++x) {
                        int y = 0;
                        for (int u = 0; u < k; ++u) {
                            int bit_v = popc32(static_cast<uint32_t>(x & mask[u])) & 1;
                            if (eta[u] < 0) bit_v ^= 1;
                            y |= (bit_v << u);
                        }
                        f[x] = (phase_of(G0.kind, x) + phase_of(G1.kind, y)) & 7;
                    }
                    std::vector<int> lin;
                    std::vector<std::tuple<int, int, int>> quad;
                    if (!is_clifford_diag_table(f, k, lin, quad)) continue;
                    std::vector<std::string> out;
                    for (int a = 0; a < k; ++a) {
                        for (int c = 0; c < lin[a]; ++c)
                            out.push_back("s " + Q(G0.wires[a]) + ";\n");
                    }
                    for (auto [a, c, _] : quad) {
                        const int wa = G0.wires[a], wb = G0.wires[c];
                        out.push_back("h " + Q(wb) + ";\n");
                        out.push_back("cx " + Q(wa) + "," + Q(wb) + ";\n");
                        out.push_back("h " + Q(wb) + ";\n");
                    }
                    replace[ops[G0.op].line] = std::move(out);
                    remove.insert(ops[G1.op].line);
                    blk_used[g0] = blk_used[g1] = 1;
                    st.blocks_deleted += 2;
                    break;
                }
            }
        }
        std::vector<std::string> res;
        res.reserve(lines.size());
        for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
            if (replace.count(i)) { res.insert(res.end(), replace[i].begin(), replace[i].end()); continue; }
            if (remove.count(i)) continue;
            res.push_back(lines[i]);
        }
        for (const auto& l : res) {
            if (sw(l, "t ") || sw(l, "tdg ")) st.magic_out += 1;
            else if (sw(l, "cs ") || sw(l, "csdg ")) st.magic_out += 2;
            else if (sw(l, "ccz ")) st.magic_out += 3;
            else if (sw(l, "rz(")) ++st.rot_out;
        }
        if (st.rot_out != st.rot_in - st.rot_deleted)
            throw std::logic_error("free_group_pass: rotation count mismatch");
        lines = std::move(res);
        st.n_aux = 0;
        st.ran = 1;
        return st;
    }

    // ---------------------------------------------------------------- early readouts
    // [two-sided, 2026-12-03] mode 3.  Between two magic gates, measure every product z of
    // readout operators that commutes with the axes of all magic gates still to come (and has
    // not been measured yet).  Such a z commutes with every later line: the gates are functions
    // of these axes, the auxiliary measurements and the conditioned Cliffords are generated by
    // them, the readouts commute with each other.  So measuring it now does not change the
    // output law, and the readouts themselves are still measured at the end.  In the PBC each
    // of these measurements that is a quantum one removes a qubit from the live register: the
    // register is then bounded by the gates already done AND by those still to come.
    // The measurements are inserted into the circuit AFTER deletion and reduction, so only the
    // channels left matter (report Proposition "early readouts" = the insertion lemma with
    // a = 0).  Paulis that are not readout products would also be allowed when some qubits are
    // not read out; readout products only is a choice (with few readouts the closure already
    // removes nearly all magic).  See NOTES.md "Two-sided schedule".
    std::map<int, std::vector<std::string>> before;   // line index -> lines to insert before it
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) { return a.op < b.op; });

    // ---------------------------------------------------------------- partial-readout stabilizer completion
    // [Avenue 2] When m < n and complete_readouts_mode() > 0, complete the readout group with a
    // commuting stabilizer basis on the n - m unread qubits AFTER free-group closure (so closure
    // still deletes all causally irrelevant magic gates). By monotonicity, L^comp(D) <= L(D) at
    // every cut D, and since m_comp == n, GammaCut also activates for --reorder. Final circuit
    // measure lines remain strictly the m true readouts.
    const int eff_complete = (complete_mode >= 0) ? complete_mode : cfg.complete_readouts;
    const std::vector<SP> outs_orig = outs;
    bool did_joint_completion = false;
    std::vector<SP> extra_joint_in;
    if (mode >= 3 && eff_complete > 0 && !outs.empty() &&
        static_cast<int>(measured_set.size()) < n && events.size() >= 2) {
        std::vector<int> unread;
        for (int q = 0; q < n; ++q)
            if (!measured_set.count(q)) unread.push_back(q);
        const int cmode = eff_complete;
        const int ucnt = static_cast<int>(unread.size());

        auto compute_xyz_extra = [&]() -> std::vector<SP> {
            std::vector<SP> extra;
            extra.reserve(ucnt);
            for (int q : unread) extra.push_back(IZ[q]);
            if (ucnt > 0) {
                // Coordinate descent over local Pauli basis U_q in {Z_q, X_q, Y_q} per unread qubit
                const int K = static_cast<int>(events.size());
                const int kw = (K + 63) / 64;
                std::vector<std::vector<SP>> ev_axes_c(K);
                for (int e = 0; e < K; ++e) ev_axes_c[e] = events[e].prec;
                auto eval_comp = [&](const std::vector<SP>& ex) -> std::pair<int, long> {
                    std::vector<SP> full_o = outs_orig;
                    full_o.insert(full_o.end(), ex.begin(), ex.end());
                    {
                        GammaCut gc = GammaCut::build_grouped(n, ev_axes_c, full_o);
                        if (gc.valid) {
                            Bits D(kw, 0);
                            int mx = gc.L(D);
                            long area = mx;
                            for (int e = 0; e + 1 < K; ++e) {
                                flipb(D, e);
                                const int lv = gc.L(D);
                                mx = std::max(mx, lv);
                                area += lv;
                            }
                            return {mx, area};
                        }
                    }
                    const int mm = static_cast<int>(full_o.size());
                    const int mmw = (mm + 63) / 64;
                    CutFn cf;
                    cf.n = n; cf.m = mm; cf.K = K; cf.nw = nw; cf.outs = std::move(full_o);
                    cf.xr.resize(K); cf.om.resize(K);
                    for (int e = 0; e < K; ++e)
                        for (const SP& A : events[e].prec) {
                            cf.xr[e].push_back(A.x);
                            Bits r(mmw, 0);
                            for (int k = 0; k < mm; ++k) if (symp(cf.outs[k], A)) flipb(r, k);
                            cf.om[e].push_back(std::move(r));
                        }
                    Bits D(kw, 0);
                    int mx = cf.L(D);
                    long area = mx;
                    for (int e = 0; e + 1 < K; ++e) {
                        flipb(D, e);
                        const int lv = cf.L(D);
                        mx = std::max(mx, lv);
                        area += lv;
                    }
                    return {mx, area};
                };
                // Precompute Z, X, Y candidates for each unread qubit
                std::vector<std::array<SP, 3>> cands(ucnt);
                for (int i = 0; i < ucnt; ++i) {
                    const int q = unread[i];
                    cands[i][0] = IZ[q];
                    cands[i][1] = IX[q];
                    SP iy = smul(IX[q], IZ[q]);
                    iy.r = (iy.r + 1) & 3;
                    cands[i][2] = std::move(iy);
                }
                auto best_sc = eval_comp(extra);
                for (int rnd = 0; rnd < 2; ++rnd) {
                    bool changed = false;
                    for (int i = 0; i < ucnt; ++i) {
                        SP keep = extra[i];
                        for (int b = 0; b < 3; ++b) {
                            extra[i] = cands[i][b];
                            const auto sc = eval_comp(extra);
                            if (sc < best_sc) {
                                best_sc = sc;
                                keep = cands[i][b];
                                changed = true;
                            }
                        }
                        extra[i] = std::move(keep);
                    }
                    if (!changed) break;
                }
            }
            return extra;
        };

        std::vector<SP> extra;
        if (cmode == 3) {
            // [Paper 1 Theorem 3.2] Polynomial-time joint commuting completion on unread qubits.
            const int K = static_cast<int>(events.size());
            std::vector<std::vector<SP>> ev_axes_in(K);
            for (int e = 0; e < K; ++e) ev_axes_in[e] = events[e].prec;
            extra_joint_in = joint_complete_for_order(n, outs_orig, ev_axes_in);
            extra = extra_joint_in;
            did_joint_completion = true;
        } else if (cmode >= 2) {
            extra = compute_xyz_extra();
        } else {
            extra.reserve(ucnt);
            for (int q : unread) extra.push_back(IZ[q]);
        }
        outs.insert(outs.end(), extra.begin(), extra.end());
        st.n_completed = static_cast<int>(extra.size());
        if (complete_readouts_test_bad() && !measured.empty()) {
            // Planted-error control: add X on a MEASURED qubit (anticommutes with true readout Z)
            outs.push_back(IX[measured[0]]);
        }
    }

    // ---------------------------------------------------------------- reorder (mode 4)
    // [reorder, 2026-12-04] --reorder.  Only gates whose Paulis all commute may be exchanged
    // (their channels then commute), so any order that keeps every anticommuting pair in circuit
    // order gives the same output law.  The register after the early readouts depends only on
    // the SET of gates done (CutFn::L), so the best order is a bottleneck path through the
    // down-sets of that partial order: beam search, minimising max L over the cuts before each
    // gate, then the current L, then the sum.  The new order is kept only if its max L is
    // smaller than that of the circuit order.  Emission: below, "rebuild".
    // [P2.2, 2026-12-05] Accelerated via GammaCut (exact O(K) incremental cut-rank per step on
    // full-readout single-axis circuits), greedy candidate, and commuting qubit-reuse seeding.
    bool reordered = false;
    if (mode == 4 && !outs.empty() && events.size() >= 2) {
        const int K = static_cast<int>(events.size());
        const int kw = (K + 63) / 64;
        std::vector<Bits> pred(K, Bits(kw, 0));       // e must come before f
        std::vector<Bits> succ_mask(K, Bits(kw, 0));  // f must come after e
        for (int f = 0; f < K; ++f)
            for (int e = 0; e < f; ++e) {
                bool anti = false;
                for (const SP& A : events[e].prec) {
                    for (const SP& B : events[f].prec) if (symp(A, B)) { anti = true; break; }
                    if (anti) break;
                }
                if (anti) { flipb(pred[f], e); flipb(succ_mask[e], f); }
            }
        std::vector<Bits> ev_supp(K, Bits(nw, 0));
        for (int e = 0; e < K; ++e) {
            for (const SP& A : events[e].prec) {
                for (int w = 0; w < nw; ++w) ev_supp[e][w] |= (A.x[w] | A.z[w]);
            }
        }
        auto ev_overlap = [&](int a, int b) -> bool {
            for (int w = 0; w < nw; ++w)
                if (ev_supp[a][w] & ev_supp[b][w]) return true;
            return false;
        };
        auto available = [&](const Bits& D, int j) {
            if (getb(D, j)) return false;
            for (int w = 0; w < kw; ++w) if (pred[j][w] & ~D[w]) return false;
            return true;
        };
        const int peak_budget = cfg.target_width;
        // target_width W is in peak-live units (max L + 1); convert to max-L budget.
        const int cut_budget = (peak_budget >= 0) ? std::max(0, peak_budget - 1) : -1;
        const ReorderOpt opt_m = cfg.reorder_opt;
        const bool default_obj = (cut_budget < 0 && opt_m == ReorderOpt::Width);
        (void)succ_mask;
        (void)ev_overlap;

        std::vector<int> circuit_order(K);
        for (int e = 0; e < K; ++e) circuit_order[e] = e;
        const Bits empty(kw, 0);

        struct OrderMetrics {
            int mx = 0;
            long area = 0;
            long max_age_est = 0;
            long cx_est = 0;
            int fb_rounds = 0;
        };
        int no_budget_mx_cap = std::numeric_limits<int>::max();
        auto excess_of = [&](int mx) -> int {
            if (cut_budget >= 0) return std::max(0, mx - cut_budget);
            return (no_budget_mx_cap < std::numeric_limits<int>::max())
                ? std::max(0, mx - no_budget_mx_cap) : 0;
        };
        auto secondary_of = [&](const OrderMetrics& m) -> long {
            switch (opt_m) {
                case ReorderOpt::Width:         return m.mx;
                case ReorderOpt::Area:          return m.area;
                case ReorderOpt::MaxAge:        return m.max_age_est;
                case ReorderOpt::Cx:            return m.cx_est;
                case ReorderOpt::FeedbackDepth: return m.fb_rounds;
            }
            return m.mx;
        };
        auto better_metrics = [&](const OrderMetrics& a, const OrderMetrics& b) -> bool {
            if (default_obj) {
                if (a.mx != b.mx) return a.mx < b.mx;
                return cfg.min_area && a.area < b.area;
            }
            const int ea = excess_of(a.mx), eb = excess_of(b.mx);
            if (ea != eb) return ea < eb;
            const long sa = secondary_of(a), sb = secondary_of(b);
            if (sa != sb) return sa < sb;
            if (a.mx != b.mx) return a.mx < b.mx;
            return a.area < b.area;
        };
        auto compute_aux_metrics = [&](const std::vector<int>& ord, OrderMetrics& m) {
            std::vector<int> first_q(n, -1), last_q(n, -1);
            Bits prev_supp(nw, 0);
            Bits layer_supp(nw, 0);
            Bits layer_evs(kw, 0);
            int rounds = ord.empty() ? 0 : 1;
            long cx_est = 0;
            for (int step = 0; step < K; ++step) {
                const int e = ord[step];
                const Bits& sup = ev_supp[e];
                for (int w = 0; w < nw; ++w) {
                    cx_est += popc(sup[w] & ~prev_supp[w]);
                    uint64_t s = sup[w];
                    while (s) {
                        const int q = (w << 6) + __builtin_ctzll(s);
                        s &= s - 1ULL;
                        if (q < n) {
                            if (first_q[q] < 0) first_q[q] = step;
                            last_q[q] = step;
                        }
                    }
                }
                prev_supp = sup;
                bool conflict = false;
                for (int w = 0; w < nw && !conflict; ++w)
                    if (sup[w] & layer_supp[w]) conflict = true;
                for (int w = 0; w < kw && !conflict; ++w)
                    if (pred[e][w] & layer_evs[w]) conflict = true;
                if (conflict) {
                    ++rounds;
                    layer_supp.assign(nw, 0);
                    layer_evs.assign(kw, 0);
                }
                for (int w = 0; w < nw; ++w) layer_supp[w] |= sup[w];
                flipb(layer_evs, e);
            }
            long max_span = 0;
            for (int q = 0; q < n; ++q) {
                if (first_q[q] >= 0) {
                    max_span = std::max(max_span, static_cast<long>(last_q[q] - first_q[q] + 1));
                }
            }
            m.max_age_est = max_span;
            m.cx_est = cx_est;
            m.fb_rounds = rounds;
        };

        struct OrderEval {
            std::vector<int> order;
            OrderMetrics m;
            OrderMetrics m0;
            int mx = 0;
            long area = 0;
            int mx0 = 0;
            long area0 = 0;
        };

        int min_b_all = events[0].block_size, max_b_all = events[0].block_size;
        for (const Event& ev : events) {
            min_b_all = std::min(min_b_all, ev.block_size);
            max_b_all = std::max(max_b_all, ev.block_size);
        }
        (void)min_b_all;
        const bool block_aware = (max_b_all > 1);

        auto eval_order_with_outs = [&](const std::vector<SP>& outs_cand,
                                        const std::vector<int>& ord,
                                        OrderMetrics& out_m) {
            const int m = static_cast<int>(outs_cand.size());
            const int mw = (m + 63) / 64;
            CutFn cf;
            GammaCut gc;
            bool use_gc = false;
            if (m == n) {
                std::vector<std::vector<SP>> ev_axes(K);
                for (int e = 0; e < K; ++e) ev_axes[e] = events[e].prec;
                gc = GammaCut::build_grouped(n, ev_axes, outs_cand);
                use_gc = gc.valid;
            }
            if (!use_gc) {
                cf.n = n; cf.m = m; cf.K = K; cf.nw = nw; cf.outs = outs_cand;
                cf.xr.resize(K); cf.om.resize(K);
                for (int e = 0; e < K; ++e)
                    for (const SP& A : events[e].prec) {
                        cf.xr[e].push_back(A.x);
                        Bits r(mw, 0);
                        for (int k = 0; k < m; ++k) if (symp(outs_cand[k], A)) flipb(r, k);
                        cf.om[e].push_back(std::move(r));
                    }
            }
            Bits D(kw, 0);
            if (!block_aware) {
                const int l0 = use_gc ? gc.L(D) : cf.L(D);
                out_m.mx = l0;
                out_m.area = l0;
                for (int step = 0; step + 1 < K; ++step) {
                    flipb(D, ord[step]);
                    const int cur = use_gc ? gc.L(D) : cf.L(D);
                    out_m.mx = std::max(out_m.mx, cur);
                    out_m.area += cur;
                }
            } else {
                int pk = 0;
                out_m.area = 0;
                for (int step = 0; step < K; ++step) {
                    const int cur = use_gc ? gc.L(D) : cf.L(D);
                    if (step == 0) out_m.area += cur;
                    const int e = ord[step];
                    pk = std::max(pk, events[e].block_size > 0 ? cur + events[e].block_size : cur);
                    flipb(D, e);
                    if (step + 1 < K) out_m.area += (use_gc ? gc.L(D) : cf.L(D));
                }
                out_m.mx = std::max(0, pk - 1);
            }
            compute_aux_metrics(ord, out_m);
        };

        auto find_best_order = [&](const std::vector<SP>& outs_cand) -> OrderEval {
            const int m = static_cast<int>(outs_cand.size());
            const int mw = (m + 63) / 64;
            CutFn cf;
            cf.n = n; cf.m = m; cf.K = K; cf.nw = nw; cf.outs = outs_cand;
            cf.xr.resize(K); cf.om.resize(K);
            std::vector<std::vector<SP>> ev_axes;
            if (m == n) ev_axes.resize(K);
            for (int e = 0; e < K; ++e) {
                if (m == n) ev_axes[e] = events[e].prec;
                for (const SP& A : events[e].prec) {
                    cf.xr[e].push_back(A.x);
                    Bits r(mw, 0);
                    for (int k = 0; k < m; ++k) if (symp(outs_cand[k], A)) flipb(r, k);
                    cf.om[e].push_back(std::move(r));
                }
            }
            GammaCut gc;
            if (m == n) gc = GammaCut::build_grouped(n, ev_axes, outs_cand);
            const bool use_gc = gc.valid;
            auto eval_L = [&](const Bits& D) -> int {
                return use_gc ? gc.L(D) : cf.L(D);
            };
            auto eval_order = [&](const std::vector<int>& ord, OrderMetrics& out_m) {
                Bits D(kw, 0);
                if (!block_aware) {
                    const int l0 = eval_L(D);
                    out_m.mx = l0;
                    out_m.area = l0;
                    if (use_gc) {
                        for (int step = 0; step + 1 < K; ++step) {
                            flipb(D, ord[step]);
                            const int cur = gc.L(D);
                            out_m.mx = std::max(out_m.mx, cur);
                            out_m.area += cur;
                        }
                    } else {
                        for (int step = 0; step + 1 < K; ++step) {
                            flipb(D, ord[step]);
                            const int cur = cf.L(D);
                            out_m.mx = std::max(out_m.mx, cur);
                            out_m.area += cur;
                        }
                    }
                } else {
                    int pk = 0;
                    out_m.area = 0;
                    for (int step = 0; step < K; ++step) {
                        const int cur = use_gc ? gc.L(D) : cf.L(D);
                        if (step == 0) out_m.area += cur;
                        const int e = ord[step];
                        pk = std::max(pk, events[e].block_size > 0 ? cur + events[e].block_size : cur);
                        flipb(D, e);
                        if (step + 1 < K) out_m.area += (use_gc ? gc.L(D) : cf.L(D));
                    }
                    out_m.mx = std::max(0, pk - 1);
                }
                compute_aux_metrics(ord, out_m);
            };

            OrderEval res;
            eval_order(circuit_order, res.m0);
            no_budget_mx_cap = res.m0.mx;
            res.mx0 = res.m0.mx;
            res.area0 = res.m0.area;

            // Slim beam search: parent-pointer arena + exact inductive lex_rank (zero std::vector<int>
            // order copies; 100% bit-identical tie-breaking to lexicographic order comparison).
            struct PathNode { int parent; int ev; };
            std::vector<PathNode> path_nodes;
            path_nodes.reserve(static_cast<size_t>(K) * 32);
            struct Cand {
                Bits D;
                int node = -1;
                int mx = 0, cur = 0;
                long area = 0;
                int p_lex = 0, ev = -1;
                int lex_rank = 0;
            };
            auto better = [&](const Cand& a, const Cand& b) {
                if (default_obj) {
                    if (a.mx != b.mx) return a.mx < b.mx;
                    if (a.cur != b.cur) return a.cur < b.cur;
                    if (a.area != b.area) return a.area < b.area;
                    if (a.p_lex != b.p_lex) return a.p_lex < b.p_lex;
                    return a.ev < b.ev;
                }
                const int ea = excess_of(a.mx), eb = excess_of(b.mx);
                if (ea != eb) return ea < eb;
                if (opt_m == ReorderOpt::Area) {
                    if (a.area != b.area) return a.area < b.area;
                    if (a.cur != b.cur) return a.cur < b.cur;
                } else {
                    if (a.cur != b.cur) return a.cur < b.cur;
                    if (a.area != b.area) return a.area < b.area;
                }
                if (a.mx != b.mx) return a.mx < b.mx;
                if (a.p_lex != b.p_lex) return a.p_lex < b.p_lex;
                return a.ev < b.ev;
            };
            const int B = use_gc
                ? (K <= 400 ? 30 : std::max(4, static_cast<int>(30.0 * 400 * 400 / (1.0 * K * K))))
                : (K <= 200 ? 30 : std::max(2, static_cast<int>(30.0 * 200 * 200 / (1.0 * K * K))));
            const int L0 = eval_L(empty);
            std::vector<Cand> front{{empty, -1, block_aware ? 0 : L0, L0, L0, 0, -1, 0}};
            std::vector<Bits> ker;
            std::vector<int> lex_idx;
            for (int step = 0; step < K; ++step) {
                std::map<Bits, Cand> nxt;
                for (const Cand& c : front) {
                    int SD = 0;
                    if (use_gc && step + 1 < K) SD = gc.set_entropy_kernel(c.D, ker);
                    for (int j = 0; j < K; ++j) {
                        if (!available(c.D, j)) continue;
                        Bits D2 = c.D;
                        flipb(D2, j);
                        int cur_l = 0;
                        if (step + 1 < K) {
                            cur_l = use_gc ? (SD + gc.delta_at(ker, j)) : cf.L(D2);
                        }
                        const int mx_l = block_aware
                            ? std::max(c.mx, events[j].block_size > 0 ? std::max(0, c.cur + events[j].block_size - 1) : c.cur)
                            : std::max(c.mx, cur_l);
                        const long area_l = c.area + cur_l;
                        Cand d{std::move(D2), c.node, mx_l, cur_l, area_l, c.lex_rank, j, 0};
                        auto it = nxt.find(d.D);
                        if (it == nxt.end()) {
                            nxt.emplace(d.D, std::move(d));
                        } else if (better(d, it->second)) {
                            it->second = std::move(d);
                        }
                    }
                }
                front.clear();
                front.reserve(nxt.size());
                for (auto& kv : nxt) front.push_back(std::move(kv.second));
                if (static_cast<int>(front.size()) > B) {
                    std::nth_element(front.begin(), front.begin() + B, front.end(), better);
                    front.resize(B);
                }
                std::sort(front.begin(), front.end(), better);
                // Commit winning paths into arena and assign exact lexicographic ranks among survivors.
                const int nf = static_cast<int>(front.size());
                lex_idx.resize(nf);
                for (int i = 0; i < nf; ++i) {
                    const int nid = static_cast<int>(path_nodes.size());
                    path_nodes.push_back({front[i].node, front[i].ev});
                    front[i].node = nid;
                    lex_idx[i] = i;
                }
                std::sort(lex_idx.begin(), lex_idx.end(), [&](int a, int b) {
                    if (front[a].p_lex != front[b].p_lex) return front[a].p_lex < front[b].p_lex;
                    return front[a].ev < front[b].ev;
                });
                for (int r = 0; r < nf; ++r) front[lex_idx[r]].lex_rank = r;
            }

            // Candidate 1: beam search winner (reconstruct order from path_nodes arena)
            res.order.resize(K);
            {
                int cur_node = front.at(0).node;
                for (int step = K - 1; step >= 0; --step) {
                    res.order[step] = path_nodes[cur_node].ev;
                    cur_node = path_nodes[cur_node].parent;
                }
            }
            eval_order(res.order, res.m);
            res.mx = res.m.mx;
            res.area = res.m.area;
            int audit_greedy_mx = -1;
            int audit_qreuse_mx = -1;

            auto consider_cand = [&](std::vector<int>&& cord, int* out_mx = nullptr) {
                if (static_cast<int>(cord.size()) != K) return;
                OrderMetrics cm;
                eval_order(cord, cm);
                if (out_mx) *out_mx = cm.mx;
                const bool take = default_obj
                    ? (cm.mx < res.m.mx || (cm.mx == res.m.mx && cm.area < res.m.area))
                    : better_metrics(cm, res.m);
                if (take) {
                    res.order = std::move(cord);
                    res.m = cm;
                    res.mx = cm.mx;
                    res.area = cm.area;
                }
            };

            // Candidate 2: greedy cut-width order (fast fallback / tie-breaker)
            {
                Bits D(kw, 0);
                std::vector<int> gord;
                gord.reserve(K);
                for (int step = 0; step < K; ++step) {
                    int SD = 0;
                    if (use_gc && step + 1 < K) SD = gc.set_entropy_kernel(D, ker);
                    int best_j = -1, best_l = 0;
                    for (int j = 0; j < K; ++j) {
                        if (!available(D, j)) continue;
                        int lj = 0;
                        if (step + 1 < K) {
                            if (use_gc) lj = SD + gc.delta_at(ker, j);
                            else { Bits D2 = D; flipb(D2, j); lj = cf.L(D2); }
                        }
                        if (best_j < 0 || lj < best_l) { best_j = j; best_l = lj; }
                    }
                    flipb(D, best_j);
                    gord.push_back(best_j);
                }
                consider_cand(std::move(gord), &audit_greedy_mx);
            }

            // Candidate 3: commuting qubit-reuse seeded order (note Open Question 2)
            if (n <= 128 && ops.size() <= 4000) {
                std::vector<int> ev_ops(K);
                for (int e = 0; e < K; ++e) ev_ops[e] = events[e].op;
                auto rord = qubit_reuse_event_order(n, ops, ev_ops, pred);
                consider_cand(std::move(rord), &audit_qreuse_mx);
            }

            auto eval_order_peak = [&](const std::vector<int>& ord) -> int {
                Bits D(kw, 0);
                int pk = 0;
                for (int step = 0; step < K; ++step) {
                    const int cur = eval_L(D);
                    const int e = ord[step];
                    if (events[e].block_size > 0) pk = std::max(pk, cur + events[e].block_size);
                    else pk = std::max(pk, cur);
                    flipb(D, e);
                }
                return pk;
            };

            if (g_active_audit) {
                ReorderAudit& au = *g_active_audit;
                au.n_qubits = n;
                au.k_events = K;
                au.beam_width = B;
                au.input_peak = eval_order_peak(circuit_order);
                // Reconstruct beam_only order from arena to compute exact block-aware peak.
                std::vector<int> beam_ord(K);
                {
                    int cn = front.at(0).node;
                    for (int step = K - 1; step >= 0; --step) {
                        beam_ord[step] = path_nodes[cn].ev;
                        cn = path_nodes[cn].parent;
                    }
                }
                au.beam_only_peak = eval_order_peak(beam_ord);
                au.greedy_only_peak = -1;
                au.qreuse_only_peak = -1;
                // Re-evaluate greedy and qreuse exact peaks if they were computed.
                if (audit_greedy_mx >= 0) {
                    Bits Dg(kw, 0);
                    std::vector<int> gord2;
                    gord2.reserve(K);
                    for (int step = 0; step < K; ++step) {
                        int SD = 0;
                        if (use_gc && step + 1 < K) SD = gc.set_entropy_kernel(Dg, ker);
                        int best_j = -1, best_l = 0;
                        for (int j = 0; j < K; ++j) {
                            if (!available(Dg, j)) continue;
                            int lj = 0;
                            if (step + 1 < K) {
                                if (use_gc) lj = SD + gc.delta_at(ker, j);
                                else { Bits D2 = Dg; flipb(D2, j); lj = cf.L(D2); }
                            }
                            if (best_j < 0 || lj < best_l) { best_j = j; best_l = lj; }
                        }
                        flipb(Dg, best_j);
                        gord2.push_back(best_j);
                    }
                    au.greedy_only_peak = eval_order_peak(gord2);
                }
                if (audit_qreuse_mx >= 0 && n <= 128 && ops.size() <= 4000) {
                    std::vector<int> ev_ops(K);
                    for (int e = 0; e < K; ++e) ev_ops[e] = events[e].op;
                    auto rord2 = qubit_reuse_event_order(n, ops, ev_ops, pred);
                    if (static_cast<int>(rord2.size()) == K)
                        au.qreuse_only_peak = eval_order_peak(rord2);
                }
                au.combined_peak = std::min(eval_order_peak(res.order), au.input_peak);
                // Exact bottleneck DP over legal downsets D of the identical post-reduction DAG `pred`,
                // maximizing L(D) + block_size(j) across each transition D -> D U {j}.
                const auto dp_t0 = std::chrono::steady_clock::now();
                std::map<Bits, int> cur_layer;
                cur_layer.emplace(empty, 0);
                long total_states = 1;
                bool ok = true;
                for (int step = 0; step < K && ok; ++step) {
                    std::map<Bits, int> nxt_layer;
                    for (const auto& [D, best_prev] : cur_layer) {
                        const int l_D = eval_L(D);
                        for (int j = 0; j < K; ++j) {
                            if (!available(D, j)) continue;
                            Bits D2 = D;
                            flipb(D2, j);
                            const int step_pk = l_D + events[j].block_size;
                            const int val = std::max(best_prev, step_pk);
                            auto it = nxt_layer.find(D2);
                            if (it == nxt_layer.end()) {
                                nxt_layer.emplace(std::move(D2), val);
                            } else if (val < it->second) {
                                it->second = val;
                            }
                        }
                        if (static_cast<long>(nxt_layer.size()) + total_states > g_active_dp_limit) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                    total_states += static_cast<long>(nxt_layer.size());
                    cur_layer = std::move(nxt_layer);
                }
                const auto dp_t1 = std::chrono::steady_clock::now();
                au.dp_ms = std::chrono::duration<double, std::milli>(dp_t1 - dp_t0).count();
                au.dp_prefixes = total_states;
                au.dp_solved = ok && cur_layer.size() == 1;
                if (au.dp_solved) {
                    au.dp_peak = cur_layer.begin()->second;
                }
            }

            // Candidate 4: layer-packing order (disjoint-support commuting layers)
            if (!default_obj && (opt_m == ReorderOpt::FeedbackDepth || cut_budget >= 0)) {
                Bits D(kw, 0);
                std::vector<int> lord;
                lord.reserve(K);
                Bits layer_supp(nw, 0);
                Bits layer_evs(kw, 0);
                while (static_cast<int>(lord.size()) < K) {
                    int SD = 0;
                    if (use_gc && static_cast<int>(lord.size()) + 1 < K)
                        SD = gc.set_entropy_kernel(D, ker);
                    int best_j = -1, best_l = 0;
                    for (int j = 0; j < K; ++j) {
                        if (!available(D, j)) continue;
                        bool conflict = false;
                        for (int w = 0; w < nw && !conflict; ++w)
                            if (ev_supp[j][w] & layer_supp[w]) conflict = true;
                        for (int w = 0; w < kw && !conflict; ++w)
                            if (pred[j][w] & layer_evs[w]) conflict = true;
                        if (conflict) continue;
                        int lj = 0;
                        if (static_cast<int>(lord.size()) + 1 < K) {
                            if (use_gc) lj = SD + gc.delta_at(ker, j);
                            else { Bits D2 = D; flipb(D2, j); lj = cf.L(D2); }
                        }
                        if (best_j < 0 || lj < best_l) { best_j = j; best_l = lj; }
                    }
                    if (best_j < 0) {
                        layer_supp.assign(nw, 0);
                        layer_evs.assign(kw, 0);
                        continue;
                    }
                    flipb(D, best_j);
                    for (int w = 0; w < nw; ++w) layer_supp[w] |= ev_supp[best_j][w];
                    flipb(layer_evs, best_j);
                    lord.push_back(best_j);
                }
                consider_cand(std::move(lord));
            }

            // Candidate 5: locality-first greedy order (CX / MaxAge span minimization)
            if (!default_obj && (opt_m == ReorderOpt::Cx || opt_m == ReorderOpt::MaxAge || cut_budget >= 0)) {
                Bits D(kw, 0);
                std::vector<int> loc_ord;
                loc_ord.reserve(K);
                Bits prev_supp(nw, 0);
                Bits open_q(nw, 0);
                std::vector<int> rem_cnt(n, 0);
                for (int e = 0; e < K; ++e) {
                    for (int w = 0; w < nw; ++w) {
                        uint64_t s = ev_supp[e][w];
                        while (s) {
                            const int q = (w << 6) + __builtin_ctzll(s);
                            s &= s - 1ULL;
                            if (q < n) ++rem_cnt[q];
                        }
                    }
                }
                for (int step = 0; step < K; ++step) {
                    int SD = 0;
                    if (use_gc && step + 1 < K) SD = gc.set_entropy_kernel(D, ker);
                    int best_j = -1, best_fin = -1, best_ov = -1, best_new = 1e9, best_l = 1e9;
                    for (int j = 0; j < K; ++j) {
                        if (!available(D, j)) continue;
                        int ov = 0, nw_q = 0, fin = 0;
                        for (int w = 0; w < nw; ++w) {
                            const uint64_t s = ev_supp[j][w];
                            ov += popc(s & prev_supp[w]);
                            nw_q += popc(s & ~open_q[w]);
                            if (opt_m == ReorderOpt::MaxAge) {
                                uint64_t tmp = s;
                                while (tmp) {
                                    const int q = (w << 6) + __builtin_ctzll(tmp);
                                    tmp &= tmp - 1ULL;
                                    if (q < n && rem_cnt[q] == 1) ++fin;
                                }
                            }
                        }
                        int lj = 0;
                        if (step + 1 < K) {
                            if (use_gc) lj = SD + gc.delta_at(ker, j);
                            else { Bits D2 = D; flipb(D2, j); lj = cf.L(D2); }
                        }
                        const bool within = (cut_budget < 0 || lj <= cut_budget);
                        bool pick = (best_j < 0);
                        if (!pick) {
                            const bool best_within = (cut_budget < 0 || best_l <= cut_budget);
                            if (within != best_within) {
                                pick = within;
                            } else if (opt_m == ReorderOpt::MaxAge) {
                                if (fin != best_fin) pick = fin > best_fin;
                                else if (ov != best_ov) pick = ov > best_ov;
                                else if (nw_q != best_new) pick = nw_q < best_new;
                                else pick = lj < best_l;
                            } else {
                                if (ov != best_ov) pick = ov > best_ov;
                                else if (nw_q != best_new) pick = nw_q < best_new;
                                else pick = lj < best_l;
                            }
                        }
                        if (pick) {
                            best_j = j; best_fin = fin; best_ov = ov; best_new = nw_q; best_l = lj;
                        }
                    }
                    flipb(D, best_j);
                    prev_supp = ev_supp[best_j];
                    for (int w = 0; w < nw; ++w) {
                        const uint64_t s = ev_supp[best_j][w];
                        open_q[w] |= s;
                        uint64_t tmp = s;
                        while (tmp) {
                            const int q = (w << 6) + __builtin_ctzll(tmp);
                            tmp &= tmp - 1ULL;
                            if (q < n) --rem_cnt[q];
                        }
                    }
                    loc_ord.push_back(best_j);
                }
                consider_cand(std::move(loc_ord));
            }

            // Candidate 6 (opt-in): exact bitmask DP over valid DAG prefixes when K <= reorder_exact_k.
            const int exact_k_cap = std::min(cfg.reorder_exact_k, 20);
            if (exact_k_cap > 0 && K <= exact_k_cap && !did_joint_completion) {
                constexpr long kExactDpLimit = 250000;
                struct DpState {
                    int mx = 0;
                    int cur = 0;
                    long area = 0;
                    int last_ev = -1;
                };
                std::vector<std::map<Bits, DpState>> layers(K + 1);
                layers[0].emplace(empty, DpState{block_aware ? 0 : L0, L0, L0, -1});
                long total_states = 1;
                bool dp_ok = true;
                for (int step = 0; step < K && dp_ok; ++step) {
                    auto& cur_l = layers[step];
                    auto& nxt_l = layers[step + 1];
                    for (const auto& [D, st_d] : cur_l) {
                        int SD = 0;
                        if (use_gc && step + 1 < K) SD = gc.set_entropy_kernel(D, ker);
                        for (int j = 0; j < K; ++j) {
                            if (!available(D, j)) continue;
                            Bits D2 = D;
                            flipb(D2, j);
                            int cur_next = 0;
                            if (step + 1 < K) {
                                cur_next = use_gc ? (SD + gc.delta_at(ker, j)) : cf.L(D2);
                            }
                            const int mx_next = block_aware
                                ? std::max(st_d.mx, events[j].block_size > 0
                                                        ? std::max(0, st_d.cur + events[j].block_size - 1)
                                                        : st_d.cur)
                                : std::max(st_d.mx, cur_next);
                            const long area_next = st_d.area + cur_next;
                            auto it = nxt_l.find(D2);
                            if (it == nxt_l.end()) {
                                nxt_l.emplace(std::move(D2), DpState{mx_next, cur_next, area_next, j});
                            } else if (mx_next < it->second.mx ||
                                       (mx_next == it->second.mx && area_next < it->second.area)) {
                                it->second = DpState{mx_next, cur_next, area_next, j};
                            }
                        }
                        if (static_cast<long>(nxt_l.size()) + total_states > kExactDpLimit) {
                            dp_ok = false;
                            break;
                        }
                    }
                    total_states += static_cast<long>(nxt_l.size());
                }
                if (dp_ok && layers[K].size() == 1) {
                    std::vector<int> dp_ord(K);
                    Bits cur_mask = layers[K].begin()->first;
                    for (int step = K; step >= 1; --step) {
                        const int ev_j = layers[step].at(cur_mask).last_ev;
                        dp_ord[step - 1] = ev_j;
                        flipb(cur_mask, ev_j);
                    }
                    consider_cand(std::move(dp_ord));
                    st.exact_dp_used = true;
                }
            }
            return res;
        };

        std::vector<int> order = circuit_order;
        if (did_joint_completion) {
            // Try ordering under input-order joint completion AND under local xyz completion,
            // then re-complete each candidate order with Theorem 3.2's optimal joint basis.
            // In joint mode, run ReorderAudit over L_*(D) after all joint candidates are evaluated.
            ReorderAudit* saved_joint_audit = g_active_audit;
            g_active_audit = nullptr;
            const std::vector<SP> outs_j_in = outs;
            const OrderEval best_j = find_best_order(outs_j_in);
            st.cut_before = st.cut_after = best_j.mx0;
            st.area_before = st.area_after = best_j.area0;
            st.fb_rounds_before = st.fb_rounds_after = best_j.m0.fb_rounds;

            std::vector<SP> best_extra = extra_joint_in;
            OrderMetrics best_m = best_j.m0;

            auto try_candidate = [&](const std::vector<int>& cand_ord) {
                std::vector<std::vector<SP>> cand_axes(K);
                for (int step = 0; step < K; ++step) cand_axes[step] = events[cand_ord[step]].prec;
                std::vector<SP> cand_extra = joint_complete_for_order(n, outs_orig, cand_axes);
                std::vector<SP> cand_outs = outs_orig;
                cand_outs.insert(cand_outs.end(), cand_extra.begin(), cand_extra.end());
                OrderMetrics cm;
                eval_order_with_outs(cand_outs, cand_ord, cm);
                const bool strictly_better = default_obj
                    ? ((cm.mx < best_m.mx) || (cfg.min_area && cm.mx == best_m.mx && cm.area < best_m.area) ||
                       (reordered && cm.mx == best_m.mx && cm.area < best_m.area))
                    : better_metrics(cm, best_m);
                if (strictly_better) {
                    order = cand_ord;
                    best_extra = std::move(cand_extra);
                    best_m = cm;
                    st.cut_after = best_m.mx;
                    st.area_after = best_m.area;
                    st.fb_rounds_after = best_m.fb_rounds;
                    reordered = true;
                }
            };

            try_candidate(best_j.order);
            std::vector<int> ls_ord_audit;
            std::vector<int> gord_audit;
            int ls_beam_width = 0;
            if (K <= 160 && n <= 128) {
                // Direct L_*(D)-scored beam search + greedy order (Paper 1 Appendix B.3).
                LStarCut lsc;
                lsc.n = n; lsc.K = K; lsc.nw = nw; lsc.outs = outs_orig;
                lsc.ev_axes.resize(K);
                for (int e = 0; e < K; ++e) lsc.ev_axes[e] = events[e].prec;

                struct PathNode { int parent; int ev; };
                std::vector<PathNode> path_nodes;
                path_nodes.reserve(static_cast<size_t>(K) * 24);
                struct Cand {
                    Bits D;
                    int node = -1;
                    int mx = 0, cur = 0;
                    long area = 0;
                    int p_lex = 0, ev = -1;
                    int lex_rank = 0;
                };
                auto better_ls = [&](const Cand& a, const Cand& b) {
                    if (default_obj) {
                        if (a.mx != b.mx) return a.mx < b.mx;
                        if (a.cur != b.cur) return a.cur < b.cur;
                        if (a.area != b.area) return a.area < b.area;
                        if (a.p_lex != b.p_lex) return a.p_lex < b.p_lex;
                        return a.ev < b.ev;
                    }
                    const int ea = excess_of(a.mx), eb = excess_of(b.mx);
                    if (ea != eb) return ea < eb;
                    if (opt_m == ReorderOpt::Area) {
                        if (a.area != b.area) return a.area < b.area;
                        if (a.cur != b.cur) return a.cur < b.cur;
                    } else {
                        if (a.cur != b.cur) return a.cur < b.cur;
                        if (a.area != b.area) return a.area < b.area;
                    }
                    if (a.mx != b.mx) return a.mx < b.mx;
                    if (a.p_lex != b.p_lex) return a.p_lex < b.p_lex;
                    return a.ev < b.ev;
                };
                const int B_ls = (K <= 60) ? 20 : 8;
                ls_beam_width = B_ls;
                const int L0 = lsc.L(empty);
                std::vector<Cand> front{{empty, -1, block_aware ? 0 : L0, L0, L0, 0, -1, 0}};
                std::vector<int> lex_idx;
                for (int step = 0; step < K; ++step) {
                    std::map<Bits, Cand> nxt;
                    for (const Cand& c : front) {
                        for (int j = 0; j < K; ++j) {
                            if (!available(c.D, j)) continue;
                            Bits D2 = c.D;
                            flipb(D2, j);
                            const int cur_l = (step + 1 < K) ? lsc.L(D2) : 0;
                            const int mx_l = block_aware
                                ? std::max(c.mx, events[j].block_size > 0 ? std::max(0, c.cur + events[j].block_size - 1) : c.cur)
                                : std::max(c.mx, cur_l);
                            const long area_l = c.area + cur_l;
                            Cand d{std::move(D2), c.node, mx_l, cur_l, area_l, c.lex_rank, j, 0};
                            auto it = nxt.find(d.D);
                            if (it == nxt.end()) nxt.emplace(d.D, std::move(d));
                            else if (better_ls(d, it->second)) it->second = std::move(d);
                        }
                    }
                    front.clear();
                    front.reserve(nxt.size());
                    for (auto& kv : nxt) front.push_back(std::move(kv.second));
                    if (static_cast<int>(front.size()) > B_ls) {
                        std::nth_element(front.begin(), front.begin() + B_ls, front.end(), better_ls);
                        front.resize(B_ls);
                    }
                    std::sort(front.begin(), front.end(), better_ls);
                    const int nf = static_cast<int>(front.size());
                    lex_idx.resize(nf);
                    for (int i = 0; i < nf; ++i) {
                        const int nid = static_cast<int>(path_nodes.size());
                        path_nodes.push_back({front[i].node, front[i].ev});
                        front[i].node = nid;
                        lex_idx[i] = i;
                    }
                    std::sort(lex_idx.begin(), lex_idx.end(), [&](int a, int b) {
                        if (front[a].p_lex != front[b].p_lex) return front[a].p_lex < front[b].p_lex;
                        return front[a].ev < front[b].ev;
                    });
                    for (int r = 0; r < nf; ++r) front[lex_idx[r]].lex_rank = r;
                }
                std::vector<int> ls_ord(K);
                int cur_node = front.at(0).node;
                for (int step = K - 1; step >= 0; --step) {
                    ls_ord[step] = path_nodes[cur_node].ev;
                    cur_node = path_nodes[cur_node].parent;
                }
                ls_ord_audit = ls_ord;
                try_candidate(ls_ord);

                // Greedy L_*(D) fallback order.
                Bits D(kw, 0);
                std::vector<int> gord;
                gord.reserve(K);
                for (int step = 0; step < K; ++step) {
                    int best_j = -1, best_l = 0;
                    for (int j = 0; j < K; ++j) {
                        if (!available(D, j)) continue;
                        int lj = 0;
                        if (step + 1 < K) {
                            Bits D2 = D;
                            flipb(D2, j);
                            lj = lsc.L(D2);
                        }
                        if (best_j < 0 || lj < best_l) { best_j = j; best_l = lj; }
                    }
                    flipb(D, best_j);
                    gord.push_back(best_j);
                }
                gord_audit = gord;
                try_candidate(gord);

                // Opt-in exact DP over L_*(D) for joint completion when K <= reorder_exact_k.
                const int exact_k_cap = std::min(cfg.reorder_exact_k, 20);
                if (exact_k_cap > 0 && K <= exact_k_cap) {
                    constexpr long kExactDpLimit = 250000;
                    struct DpLsState {
                        int mx = 0;
                        int cur = 0;
                        long area = 0;
                        int last_ev = -1;
                    };
                    std::vector<std::map<Bits, DpLsState>> layers(K + 1);
                    layers[0].emplace(empty, DpLsState{block_aware ? 0 : L0, L0, L0, -1});
                    long total_states = 1;
                    bool dp_ok = true;
                    for (int step = 0; step < K && dp_ok; ++step) {
                        auto& cur_l = layers[step];
                        auto& nxt_l = layers[step + 1];
                        for (const auto& [D, st_d] : cur_l) {
                            for (int j = 0; j < K; ++j) {
                                if (!available(D, j)) continue;
                                Bits D2 = D;
                                flipb(D2, j);
                                const int cur_next = (step + 1 < K) ? lsc.L(D2) : 0;
                                const int mx_next = block_aware
                                    ? std::max(st_d.mx, events[j].block_size > 0
                                                            ? std::max(0, st_d.cur + events[j].block_size - 1)
                                                            : st_d.cur)
                                    : std::max(st_d.mx, cur_next);
                                const long area_next = st_d.area + cur_next;
                                auto it = nxt_l.find(D2);
                                if (it == nxt_l.end()) {
                                    nxt_l.emplace(std::move(D2), DpLsState{mx_next, cur_next, area_next, j});
                                } else if (mx_next < it->second.mx ||
                                           (mx_next == it->second.mx && area_next < it->second.area)) {
                                    it->second = DpLsState{mx_next, cur_next, area_next, j};
                                }
                            }
                            if (static_cast<long>(nxt_l.size()) + total_states > kExactDpLimit) {
                                dp_ok = false;
                                break;
                            }
                        }
                        total_states += static_cast<long>(nxt_l.size());
                    }
                    if (dp_ok && layers[K].size() == 1) {
                        std::vector<int> dp_ls_ord(K);
                        Bits cur_mask = layers[K].begin()->first;
                        for (int step = K; step >= 1; --step) {
                            const int ev_j = layers[step].at(cur_mask).last_ev;
                            dp_ls_ord[step - 1] = ev_j;
                            flipb(cur_mask, ev_j);
                        }
                        try_candidate(dp_ls_ord);
                        st.exact_dp_used = true;
                    }
                }
            }

            if (reordered) {
                outs = outs_orig;
                outs.insert(outs.end(), best_extra.begin(), best_extra.end());
                st.n_completed = static_cast<int>(best_extra.size());
                if (complete_readouts_test_bad() && !measured.empty())
                    outs.push_back(IX[measured[0]]);
            }

            g_active_audit = saved_joint_audit;
            if (g_active_audit) {
                // Exact DP over L_*(D) (joint-completion-optimal cut function) + exact block peaks.
                LStarCut lsc_au;
                lsc_au.n = n; lsc_au.K = K; lsc_au.nw = nw; lsc_au.outs = outs_orig;
                lsc_au.ev_axes.resize(K);
                for (int e = 0; e < K; ++e) lsc_au.ev_axes[e] = events[e].prec;
                auto eval_lstar_peak = [&](const std::vector<int>& ord) -> int {
                    Bits D(kw, 0);
                    int pk = 0;
                    for (int step = 0; step < K; ++step) {
                        const int cur = lsc_au.L(D);
                        const int e = ord[step];
                        pk = std::max(pk, cur + events[e].block_size);
                        flipb(D, e);
                    }
                    return pk;
                };
                ReorderAudit& au = *g_active_audit;
                au.n_qubits = n;
                au.k_events = K;
                au.beam_width = ls_beam_width > 0 ? ls_beam_width : 30;
                au.input_peak = eval_lstar_peak(circuit_order);
                au.beam_only_peak = !ls_ord_audit.empty() ? eval_lstar_peak(ls_ord_audit)
                                                          : eval_lstar_peak(best_j.order);
                au.greedy_only_peak = !gord_audit.empty() ? eval_lstar_peak(gord_audit) : -1;
                au.qreuse_only_peak = -1;
                if (n <= 128 && ops.size() <= 4000) {
                    std::vector<int> ev_ops(K);
                    for (int e = 0; e < K; ++e) ev_ops[e] = events[e].op;
                    auto rord_au = qubit_reuse_event_order(n, ops, ev_ops, pred);
                    if (static_cast<int>(rord_au.size()) == K)
                        au.qreuse_only_peak = eval_lstar_peak(rord_au);
                }
                au.combined_peak = eval_lstar_peak(order);
                const auto dp_t0 = std::chrono::steady_clock::now();
                std::map<Bits, int> cur_layer;
                cur_layer.emplace(empty, 0);
                long total_states = 1;
                bool ok = true;
                for (int step = 0; step < K && ok; ++step) {
                    std::map<Bits, int> nxt_layer;
                    for (const auto& [D, best_prev] : cur_layer) {
                        const int l_D = lsc_au.L(D);
                        for (int j = 0; j < K; ++j) {
                            if (!available(D, j)) continue;
                            Bits D2 = D;
                            flipb(D2, j);
                            const int val = std::max(best_prev, l_D + events[j].block_size);
                            auto it = nxt_layer.find(D2);
                            if (it == nxt_layer.end()) nxt_layer.emplace(std::move(D2), val);
                            else if (val < it->second) it->second = val;
                        }
                        if (static_cast<long>(nxt_layer.size()) + total_states > g_active_dp_limit) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                    total_states += static_cast<long>(nxt_layer.size());
                    cur_layer = std::move(nxt_layer);
                }
                const auto dp_t1 = std::chrono::steady_clock::now();
                au.dp_ms = std::chrono::duration<double, std::milli>(dp_t1 - dp_t0).count();
                au.dp_prefixes = total_states;
                au.dp_solved = ok && cur_layer.size() == 1;
                if (au.dp_solved) au.dp_peak = cur_layer.begin()->second;
            }
        } else {
            const OrderEval best = find_best_order(outs);
            st.cut_before = st.cut_after = best.mx0;
            st.area_before = st.area_after = best.area0;
            st.fb_rounds_before = st.fb_rounds_after = best.m0.fb_rounds;
            no_budget_mx_cap = best.m0.mx;
            if (better_metrics(best.m, best.m0) &&
                (cut_budget >= 0 || best.m.mx <= best.m0.mx)) {
                order = best.order;
                st.cut_after = best.m.mx;
                st.area_after = best.m.area;
                st.fb_rounds_after = best.m.fb_rounds;
                reordered = true;
            }
        }
        // In joint mode without --target-width, refuse any secondary-objective widening above input peak.
        if (did_joint_completion && reordered && cut_budget < 0 && st.cut_after > st.cut_before) {
            order = circuit_order;
            st.cut_after = st.cut_before;
            st.area_after = st.area_before;
            st.fb_rounds_after = st.fb_rounds_before;
            reordered = false;
        }
        if (peak_budget >= 0 && st.cut_after + 1 > peak_budget) {
            std::cerr << "WARNING: --target-width " << peak_budget
                      << " is not reachable by reordering; best predicted peak is "
                      << (st.cut_after + 1) << "\n";
        }
        // Verify the selected order is a valid linear extension of pred before emitting.
        {
            std::vector<int> pos_of(K, -1);
            for (int step = 0; step < K; ++step) {
                const int e = order[step];
                if (e < 0 || e >= K || pos_of[e] >= 0)
                    throw std::logic_error("free_group_pass: selected order is not a permutation");
                pos_of[e] = step;
            }
            for (int f = 0; f < K; ++f) {
                for (int e = 0; e < K; ++e) {
                    if (getb(pred[f], e) && pos_of[e] > pos_of[f])
                        throw std::logic_error("free_group_pass: selected order violates precedence");
                }
            }
        }
        if (reorder_test_violate()) {      // test control: move the first f that must follow
            bool done = false;             // some e to just before e (an invalid order)
            for (int f = 0; f < K && !done; ++f)
                for (int e = 0; e < f && !done; ++e)
                    if (getb(pred[f], e)) {
                        order.erase(std::find(order.begin(), order.end(), f));
                        order.insert(std::find(order.begin(), order.end(), e), f);
                        done = reordered = true;
                    }
        }
        for (int i = 0; i < K; ++i) st.moved += order[i] != i;
        std::vector<Event> ev2;
        for (int i : order) ev2.push_back(events[i]);
        events = std::move(ev2);
        // Save reorder metadata for optional schedule export.
        if (schedule_out) {
            schedule_out->events.clear();
            schedule_out->events.resize(K);
            for (int step = 0; step < K; ++step) {
                const int orig_e = order[step];
                schedule_out->events[step].id = orig_e;
                schedule_out->events[step].scheduled_pos = step;
                for (int pe = 0; pe < K; ++pe) {
                    if (getb(pred[orig_e], pe)) schedule_out->events[step].preds.push_back(pe);
                }
            }
        }
    } else if (mode >= 3 && !outs.empty() && events.size() == 1) {
        st.cut_before = st.cut_after = std::max(0, events[0].block_size - 1);
        const int peak_budget = cfg.target_width;
        if (peak_budget >= 0 && st.cut_after + 1 > peak_budget) {
            std::cerr << "WARNING: --target-width " << peak_budget
                      << " is not reachable by reordering; best predicted peak is "
                      << (st.cut_after + 1) << "\n";
        }
    }

    // [P2.2, 2026-12-05] Decide whether to emit a reordered circuit directly in the rotation
    // frame (eliminating ~10k+ Clifford rewind lines on large grids and structured circuits).
    bool use_rot_frame = false;
    auto is_cliff = [&](int i) { return ops[i].g == "h" || ops[i].g == "s" || ops[i].g == "cx"; };
    if (reordered) {
        bool all_single_or_tclass = true;
        for (const Event& ev : events)
            if (!ev.is_tclass && !ev.is_rz) { all_single_or_tclass = false; break; }
        if (all_single_or_tclass) {
            // Estimate Clifford lines of naive go(to) vs direct rotation-frame emission.
            long go_lines = 0;
            int fr = 0;
            for (const Event& ev : events) {
                if (ev.op >= fr) {
                    for (int i = fr; i < ev.op; ++i) go_lines += is_cliff(i);
                } else {
                    for (int i = fr - 1; i >= ev.op; --i)
                        if (is_cliff(i)) go_lines += (ops[i].g == "s" ? 3 : 1);
                }
                fr = ev.op;
            }
            for (int i = fr; i < static_cast<int>(ops.size()); ++i) go_lines += is_cliff(i);
            long rot_lines = 0;
            for (int i = 0; i < static_cast<int>(ops.size()); ++i) rot_lines += is_cliff(i);
            for (const Event& ev : events) {
                const SP& R0 = gates[ev.members[0]].axes[0];
                int wt = 0, nx = 0, ny = 0;
                for (int q = 0; q < n; ++q) {
                    const bool a = getb(R0.x, q), b = getb(R0.z, q);
                    if (a || b) ++wt;
                    if (a && !b) ++nx;
                    else if (a && b) ++ny;
                }
                rot_lines += 2L * std::max(0, wt - 1) + 2L * nx + 6L * ny;
            }
            if (rot_lines < go_lines) use_rot_frame = true;
        }
    }

    std::vector<std::vector<SP>> early_rot(events.size());
    std::vector<int> early_counts(events.size(), 0);
    if (mode >= 3 && !outs.empty() && events.size() >= 2) {
        const int K = static_cast<int>(events.size());
        const int m = static_cast<int>(outs.size());
        const int mw = (m + 63) / 64;
        // row of an axis A: bit k = 1 iff A anticommutes with readout k
        std::vector<std::vector<Bits>> rows(K);
        for (int e = 0; e < K; ++e)
            for (const SP& A : events[e].axes) {
                Bits r(mw, 0);
                for (int k = 0; k < m; ++k) if (symp(outs[k], A)) flipb(r, k);
                rows[e].push_back(std::move(r));
            }
        std::map<int, Bits> done;                      // echelon form of what was measured
        // pos = number of magic gates already done; the future is events[pos..K).  pos = K
        // (after the last magic gate) is left to the readouts themselves.
        const int shift = two_sided_test_shift();      // 0 except in the tests' control
        // [review 2026-12-05, P1.3] The reduced echelon form of the future rows, rows[p..K),
        // for every p.
        std::vector<std::map<int, Bits>> forms;        // distinct reduced forms, last = p = 0
        std::vector<int> form_of(K + 1, 0);            // index into forms for rows[p..K)
        {
            std::map<int, Bits> cur;                   // reduced form of rows[p..K), p = K: empty
            forms.push_back(cur);
            for (int p = K - 1; p >= 0; --p) {
                bool grew = false;
                for (const Bits& r0 : rows[p]) {
                    Bits r = r0;
                    for (const auto& [q, row] : cur) if (getb(r, q)) xor_into(r, row);
                    const int np = top_bit(r);
                    if (np < 0) continue;
                    for (auto& [q, row] : cur) if (getb(row, np)) xor_into(row, r);
                    cur[np] = std::move(r);
                    grew = true;
                }
                if (grew) forms.push_back(cur);
                form_of[p] = static_cast<int>(forms.size()) - 1;
            }
        }
        int last_form = -1;
        for (int pos = 0; pos < K; ++pos) {
            const int fi = form_of[std::min(pos + shift, K)];
            if (fi == last_form) continue;
            last_form = fi;
            const std::map<int, Bits>& piv = forms[fi];    // reduced echelon form of the future rows
            std::vector<std::string> ins;
            for (int f = 0; f < m; ++f) {              // one null vector per free column
                if (piv.count(f)) continue;
                Bits c(mw, 0);
                flipb(c, f);
                for (const auto& [p2, r2] : piv) if (getb(r2, f)) flipb(c, p2);
                Bits v = c;                            // new modulo what was measured?
                while (true) {
                    const int p = top_bit(v);
                    if (p < 0) break;
                    auto it = done.find(p);
                    if (it == done.end()) break;
                    xor_into(v, it->second);
                }
                const int pv = top_bit(v);
                if (pv < 0) continue;
                done[pv] = v;
                SP z = unit_pauli(nw);
                for (int k = 0; k < m; ++k) if (getb(c, k)) z = smul(z, outs[k]);
                if (use_rot_frame) {
                    early_rot[pos].push_back(std::move(z));
                } else {
                    int bit = -1;
                    std::vector<std::string> post;
                    measure_pauli(ins, post, forward(z, events[pos].op), bit);
                    ins.insert(ins.end(), post.begin(), post.end());
                }
                ++early_counts[pos];
                ++st.n_early;
            }
            if (!use_rot_frame && !ins.empty()) {
                // written in the frame of events[pos].op (forward() above): just before that line
                before[events[pos].line] = std::move(ins);
            }
        }
    }

    // ---------------------------------------------------------------- rebuild
    std::vector<std::string> res;
    if (reordered && use_rot_frame) {
        // [P2.2, 2026-12-05] Direct rotation-frame emission:
        // Every reordered event and its early readouts are emitted directly at the front in the
        // rotation frame (O(wt(R_0)) Cliffords per event instead of rewinding the full circuit
        // Clifford prefix back and forth), then the original unconditioned Cliffords are emitted
        // ONCE in forward order, followed by the final readouts.
        auto conj_op = [](SP& P, char g, int a, int b) {
            if (g == 'h') {
                const bool x = getb(P.x, a), z = getb(P.z, a);
                if (x && z) P.r = (P.r + 2) & 3;
                setb(P.x, a, z); setb(P.z, a, x);
            } else if (g == 's') {
                if (getb(P.x, a)) { P.r = (P.r + 1) & 3; flipb(P.z, a); }
            } else if (g == 'c') {
                if (getb(P.x, a)) flipb(P.x, b);
                if (getb(P.z, b)) flipb(P.z, a);
            }
        };
        struct COp { char g; int a, b; };
        auto build_diag = [&](const SP& R0, int& piv_out, std::vector<COp>& vops) {
            vops.clear();
            std::vector<int> supp;
            for (int q = 0; q < n; ++q) {
                const bool a = getb(R0.x, q), b = getb(R0.z, q);
                if (!a && !b) continue;
                supp.push_back(q);
                if (a && !b) {
                    vops.push_back({'h', q, -1});
                } else if (a && b) {
                    vops.push_back({'s', q, -1});
                    vops.push_back({'s', q, -1});
                    vops.push_back({'s', q, -1});
                    vops.push_back({'h', q, -1});
                }
            }
            if (supp.empty()) throw std::logic_error("free_group_pass: identity axis in rotation frame");
            piv_out = supp[0];
            for (size_t i = 1; i < supp.size(); ++i)
                vops.push_back({'c', supp[i], piv_out});
        };
        auto emit_vops = [&](std::vector<std::string>& dst, const std::vector<COp>& vops, bool inv,
                             int& ccount) {
            if (!inv) {
                for (const COp& op : vops) {
                    if (op.g == 'h') dst.push_back("h " + Q(op.a) + ";\n");
                    else if (op.g == 's') dst.push_back("s " + Q(op.a) + ";\n");
                    else dst.push_back("cx " + Q(op.a) + "," + Q(op.b) + ";\n");
                    ++ccount;
                }
            } else {
                // Compress consecutive s^3 -> s when inverting (s^3)^{-1} = s.
                for (int i = static_cast<int>(vops.size()) - 1; i >= 0; ) {
                    const COp& op = vops[i];
                    if (op.g == 's') {
                        int run = 0;
                        while (i >= 0 && vops[i].g == 's' && vops[i].a == op.a) { ++run; --i; }
                        const int inv_s = (4 - (run & 3)) & 3;
                        for (int k = 0; k < inv_s; ++k) { dst.push_back("s " + Q(op.a) + ";\n"); ++ccount; }
                    } else if (op.g == 'h') {
                        dst.push_back("h " + Q(op.a) + ";\n"); ++ccount; --i;
                    } else {
                        dst.push_back("cx " + Q(op.a) + "," + Q(op.b) + ";\n"); ++ccount; --i;
                    }
                }
            }
        };

        n_aux = 0;
        std::vector<std::string> body;
        int n_cliff = 0, emitted_cliff = 0;
        for (int i = 0; i < static_cast<int>(ops.size()); ++i) n_cliff += is_cliff(i);

        for (size_t pos = 0; pos < events.size(); ++pos) {
            // Early readouts at this cut, directly in rotation frame.
            for (const SP& z : early_rot[pos]) {
                int bit = -1;
                std::vector<std::string> post;
                measure_pauli(body, post, z, bit);
                body.insert(body.end(), post.begin(), post.end());
            }
            const Event& ev = events[pos];
            const Gate& G0 = gates[ev.members[0]];
            const SP& R0 = G0.axes[0];
            int piv = -1;
            std::vector<COp> vops;
            build_diag(R0, piv, vops);
            SP VR0 = R0;
            for (const COp& op : vops) conj_op(VR0, op.g, op.a, op.b);
            for (int i = 0; i < nw; ++i) {
                const uint64_t ez = (piv >> 6) == i ? (1ULL << (piv & 63)) : 0;
                if (VR0.x[i] != 0 || VR0.z[i] != ez || (VR0.r != 0 && VR0.r != 2))
                    throw std::logic_error("free_group_pass: rotation-frame diagonalization mismatch");
            }
            const int eps0 = (VR0.r == 0) ? 1 : -1;
            emit_vops(body, vops, false, emitted_cliff);
            if (ev.is_rz) {
                // Replace wire in original "rz(<angle>) q_stab[w];\n" with piv.
                const std::string& orig = lines[ev.line];
                const auto sp_pos = orig.find(' ');
                const std::string rz_line = orig.substr(0, sp_pos + 1) + Q(piv) + ";\n";
                if (eps0 < 0) {
                    // X Z X = -Z: conjugate rz(theta) by X = H S^2 H.
                    body.push_back("h " + Q(piv) + ";\n");
                    body.push_back("s " + Q(piv) + ";\n");
                    body.push_back("s " + Q(piv) + ";\n");
                    body.push_back("h " + Q(piv) + ";\n");
                    body.push_back(rz_line);
                    body.push_back("h " + Q(piv) + ";\n");
                    body.push_back("s " + Q(piv) + ";\n");
                    body.push_back("s " + Q(piv) + ";\n");
                    body.push_back("h " + Q(piv) + ";\n");
                    emitted_cliff += 8;
                } else {
                    body.push_back(rz_line);
                }
            } else {
                // T-group class (1 or more merged members).
                int C = G0.kind == "t" ? 1 : -1;
                std::vector<std::string> meas_lines;
                for (size_t i = 1; i < ev.members.size(); ++i) {
                    const Gate& Gj = gates[ev.members[i]];
                    const int cj = Gj.kind == "t" ? 1 : -1;
                    SP VRj = Gj.axes[0];
                    for (const COp& op : vops) conj_op(VRj, op.g, op.a, op.b);
                    const SP M = smul(VRj, VR0);
                    if (is_identity(M)) {
                        if (M.r != 0 && M.r != 2) throw std::logic_error("free_group_pass: bad sign");
                        C += cj * (M.r == 0 ? 1 : -1);
                        continue;
                    }
                    if (getb(M.x, piv))
                        throw std::logic_error("free_group_pass: measured Pauli has X on pivot wire");
                    int bit = -1;
                    std::vector<std::string> post;
                    const int eps = measure_pauli(meas_lines, post, M, bit);
                    C += cj * eps;
                    tpow(meas_lines, piv, -2 * eps0 * cj * eps, cond_of({bit}));
                    meas_lines.insert(meas_lines.end(), post.begin(), post.end());
                }
                tpow(body, piv, eps0 * C, "");
                body.insert(body.end(), meas_lines.begin(), meas_lines.end());
            }
            emit_vops(body, vops, true, emitted_cliff);
        }
        // Emit original unconditioned Cliffords ONCE at the end.
        for (int i = 0; i < static_cast<int>(ops.size()); ++i)
            if (is_cliff(i)) { body.push_back(lines[ops[i].line]); ++emitted_cliff; }

        std::vector<std::string> meas;
        for (const auto& l : lines) {
            if (sw(l, "measure ")) { meas.push_back(l); continue; }
            if (!(sw(l, "OPENQASM") || sw(l, "include") || sw(l, "qreg ") || sw(l, "creg "))) continue;
            if (sw(l, "qreg q_stab[")) { res.push_back("qreg q_stab[" + std::to_string(n + n_aux) + "];\n"); continue; }
            res.push_back(l);
            if (sw(l, "creg c_stab[") && n_aux > 0) res.push_back("creg c_aux[" + std::to_string(n_aux) + "];\n");
        }
        res.insert(res.end(), body.begin(), body.end());
        res.insert(res.end(), meas.begin(), meas.end());
        st.frame_lines = emitted_cliff - n_cliff;
    } else if (reordered) {
        // Fallback frame-walk emission (e.g., circuits with CS/CCZ blocks or tiny circuits where
        // walking the original Clifford list is shorter than rotation-frame diagonalization).
        // Peephole-cancels adjacent self-inverse pairs (H H, CX CX) and S^4 across reversals.
        std::vector<std::string> meas;
        for (const auto& l : lines) {
            if (sw(l, "measure ")) { meas.push_back(l); continue; }
            if (!(sw(l, "OPENQASM") || sw(l, "include") || sw(l, "qreg ") || sw(l, "creg "))) continue;
            if (sw(l, "qreg q_stab[")) { res.push_back("qreg q_stab[" + std::to_string(n + n_aux) + "];\n"); continue; }
            res.push_back(l);
            if (sw(l, "creg c_stab[") && n_aux > 0) res.push_back("creg c_aux[" + std::to_string(n_aux) + "];\n");
        }
        int frame = 0, n_cliff = 0, emitted = 0;
        for (int i = 0; i < static_cast<int>(ops.size()); ++i) n_cliff += is_cliff(i);
        auto push_cliff = [&](const std::string& cl) {
            if (!res.empty() && (sw(cl, "h ") || sw(cl, "cx ")) && res.back() == cl) {
                res.pop_back();
                --emitted;
                return;
            }
            if (sw(cl, "s ") && res.size() >= 3 &&
                res[res.size() - 1] == cl && res[res.size() - 2] == cl && res[res.size() - 3] == cl) {
                res.resize(res.size() - 3);
                emitted -= 3;
                return;
            }
            res.push_back(cl);
            ++emitted;
        };
        auto go = [&](int to) {
            if (to >= frame) {
                for (int i = frame; i < to; ++i)
                    if (is_cliff(i)) push_cliff(lines[ops[i].line]);
            } else {
                for (int i = frame - 1; i >= to; --i)
                    if (is_cliff(i))
                        for (int k = 0; k < (ops[i].g == "s" ? 3 : 1); ++k) push_cliff(lines[ops[i].line]);
            }
            frame = to;
        };
        for (const Event& ev : events) {
            go(ev.op);
            if (before.count(ev.line)) res.insert(res.end(), before[ev.line].begin(), before[ev.line].end());
            if (replace.count(ev.line)) res.insert(res.end(), replace[ev.line].begin(), replace[ev.line].end());
            else res.push_back(lines[ev.line]);
        }
        go(static_cast<int>(ops.size()));
        res.insert(res.end(), meas.begin(), meas.end());
        st.frame_lines = emitted - n_cliff;
    }
    for (int i = 0; i < static_cast<int>(lines.size()) && !reordered; ++i) {
        if (before.count(i)) res.insert(res.end(), before[i].begin(), before[i].end());
        if (replace.count(i)) { res.insert(res.end(), replace[i].begin(), replace[i].end()); continue; }
        if (remove.count(i)) continue;
        const std::string& l = lines[i];
        if (sw(l, "qreg q_stab[")) { res.push_back("qreg q_stab[" + std::to_string(n + n_aux) + "];\n"); continue; }
        res.push_back(l);
        if (sw(l, "creg c_stab[") && n_aux > 0) res.push_back("creg c_aux[" + std::to_string(n_aux) + "];\n");
    }
    for (const auto& l : res) {
        if (sw(l, "t ") || sw(l, "tdg ")) st.magic_out += 1;
        else if (sw(l, "cs ") || sw(l, "csdg ")) st.magic_out += 2;
        else if (sw(l, "ccz ")) st.magic_out += 3;
        else if (sw(l, "rz(")) ++st.rot_out;           // [rotations]
    }
    if (st.rot_out != st.rot_in - st.rot_deleted)
        throw std::logic_error("free_group_pass: rotation count mismatch");
    lines = std::move(res);
    if (g_active_audit) {
        g_active_audit->n_qubits = n;
        g_active_audit->t_in = st.magic_in;
        g_active_audit->magic_out = st.magic_out;
        g_active_audit->pass_cut_after = st.cut_after;
        if (events.size() < 2) {
            const int pk = events.empty() ? 0 : events[0].block_size;
            g_active_audit->k_events = static_cast<int>(events.size());
            g_active_audit->dp_solved = true;
            g_active_audit->dp_prefixes = events.empty() ? 1 : 2;
            g_active_audit->beam_width = 0;
            g_active_audit->input_peak = g_active_audit->dp_peak =
                g_active_audit->beam_only_peak = g_active_audit->greedy_only_peak =
                g_active_audit->qreuse_only_peak = g_active_audit->combined_peak = pk;
        }
    }
    st.n_aux = n_aux;
    st.ran = 1;

    if (schedule_out && !aux_free_only) {
        const int K = static_cast<int>(events.size());
        CompiledSchedule& sc = *schedule_out;
        sc.schema = 1;
        sc.q_in = n;
        sc.q_out = n + n_aux;
        sc.mode = mode;
        sc.k_events = K;
        sc.magic_in = st.magic_in;
        sc.magic_out = st.magic_out;
        sc.rot_in = st.rot_in;
        sc.rot_out = st.rot_out;
        sc.n_aux = st.n_aux;
        sc.n_early = st.n_early;
        sc.n_completed = st.n_completed;
        sc.cut_before = st.cut_before;
        sc.cut_after = st.cut_after;
        sc.area_before = st.area_before;
        sc.area_after = st.area_after;
        sc.fb_rounds_before = st.fb_rounds_before;
        sc.fb_rounds_after = st.fb_rounds_after;
        sc.moved = st.moved;
        sc.exact_dp_used = st.exact_dp_used;
        if (static_cast<int>(sc.events.size()) != K) {
            sc.events.assign(K, ScheduleEventInfo{});
            for (int step = 0; step < K; ++step) {
                sc.events[step].id = step;
                sc.events[step].scheduled_pos = step;
            }
            if (K <= 2048) {
                for (int f = 0; f < K; ++f) {
                    for (int e = 0; e < f; ++e) {
                        bool anti = false;
                        for (const SP& A : events[e].prec)
                            for (const SP& B : events[f].prec)
                                if (symp(A, B)) { anti = true; break; }
                        if (anti) sc.events[f].preds.push_back(e);
                    }
                }
            }
        }
        // Compute exact L(D) profile along the emitted schedule order.
        int max_pk = 0;
        if (K > 0) {
            const int m = static_cast<int>(outs.size());
            const int mw = (m + 63) / 64;
            const int kw = (K + 63) / 64;
            CutFn cf;
            GammaCut gc;
            bool use_gc = false;
            if (m == n && m > 0) {
                std::vector<std::vector<SP>> ev_axes(K);
                for (int e = 0; e < K; ++e) ev_axes[e] = events[e].prec;
                gc = GammaCut::build_grouped(n, ev_axes, outs);
                use_gc = gc.valid;
            }
            if (!use_gc && m > 0) {
                cf.n = n; cf.m = m; cf.K = K; cf.nw = nw; cf.outs = outs;
                cf.xr.resize(K); cf.om.resize(K);
                for (int e = 0; e < K; ++e) {
                    for (const SP& A : events[e].prec) {
                        cf.xr[e].push_back(A.x);
                        Bits r(mw, 0);
                        for (int k = 0; k < m; ++k) if (symp(outs[k], A)) flipb(r, k);
                        cf.om[e].push_back(std::move(r));
                    }
                }
            }
            Bits D(kw, 0);
            for (int step = 0; step < K; ++step) {
                auto& info = sc.events[step];
                const Event& ev = events[step];
                if (ev.is_rz) info.kind = "rz";
                else if (ev.is_tclass) info.kind = "t_class";
                else if (ev.block_size == 2) info.kind = "cs";
                else if (ev.block_size == 3) info.kind = "ccz";
                else info.kind = "block";
                info.block_size = ev.block_size;
                info.early_readouts = early_counts[step];
                info.l_before = (m > 0) ? (use_gc ? gc.L(D) : cf.L(D)) : 0;
                info.peak_step = (ev.block_size > 0) ? (info.l_before + ev.block_size) : info.l_before;
                max_pk = std::max(max_pk, info.peak_step);
                flipb(D, step);
                info.l_after = (m > 0 && step + 1 < K) ? (use_gc ? gc.L(D) : cf.L(D)) : 0;
            }
        }
        sc.peak_after = max_pk;
        sc.peak_before = (K == 0) ? 0 : (st.cut_before + 1);
    }
    return st;
}

GroupPassStats free_group_pass(std::vector<std::string>& lines, int q_count, int mode,
                               const RotReduceConfig& cfg,
                               CompiledSchedule* schedule_out) {
    auto fill_empty_sched = [&](const GroupPassStats& s) {
        if (!schedule_out) return;
        CompiledSchedule sc;
        sc.schema = 1;
        sc.q_in = q_count;
        sc.q_out = q_count + s.n_aux;
        sc.mode = mode;
        sc.k_events = 0;
        sc.magic_in = s.magic_in;
        sc.magic_out = 0;
        sc.rot_in = s.rot_in;
        sc.rot_out = 0;
        sc.n_aux = s.n_aux;
        sc.n_early = s.n_early;
        sc.n_completed = s.n_completed;
        sc.exact_dp_used = s.exact_dp_used;
        *schedule_out = std::move(sc);
    };

    if (cfg.iter_free_merge == 0 || mode <= 0 ||
        identity_event_test_keep() || rot_test_mutation() || two_sided_test_shift()) {
        return free_group_pass_once(lines, q_count, mode, cfg, false, schedule_out);
    }

    // Probe sweep 1 (aux-free single-axis merge + free deletion).
    std::vector<std::string> cand = lines;
    const GroupPassStats s1 = free_group_pass_once(cand, q_count, mode, cfg, true);
    if (!s1.ran || (s1.magic_out == s1.magic_in && s1.rot_out == s1.rot_in)) {
        return free_group_pass_once(lines, q_count, mode, cfg, false, schedule_out);
    }

    // Probe sweep 2: only enter iterated cascade if a second aux-free sweep unlocks further reduction.
    std::vector<std::string> cand2 = cand;
    const GroupPassStats s2 = free_group_pass_once(cand2, q_count, mode, cfg, true);
    if (!s2.ran || (s2.magic_out == s2.magic_in && s2.rot_out == s2.rot_in)) {
        // Reuse sweep-1 deletions/merges instead of discarding them and re-running the same closure.
        if (s1.magic_out == 0 && s1.rot_out == 0) {
            if (g_active_audit != nullptr) {
                g_active_audit->n_qubits = q_count;
                g_active_audit->t_in = s1.magic_in;
                g_active_audit->magic_out = 0;
                g_active_audit->pass_cut_after = 0;
                g_active_audit->k_events = 0;
                g_active_audit->dp_solved = true;
                g_active_audit->dp_prefixes = 1;
                g_active_audit->beam_width = 0;
                g_active_audit->input_peak = g_active_audit->dp_peak =
                    g_active_audit->beam_only_peak = g_active_audit->greedy_only_peak =
                    g_active_audit->qreuse_only_peak = g_active_audit->combined_peak = 0;
            }
            lines = std::move(cand);
            GroupPassStats r = s1;
            r.ran = 1;
            r.cut_before = 0;
            r.cut_after = 0;
            fill_empty_sched(r);
            return r;
        }
        auto r = free_group_pass_once(cand, q_count, mode, cfg, false, schedule_out);
        if (g_active_audit != nullptr) g_active_audit->t_in = s1.magic_in;
        r.ran = 1;
        r.magic_in = s1.magic_in;
        r.rot_in = s1.rot_in;
        r.merged += s1.merged;
        r.deleted_t += s1.deleted_t;
        r.identity_classes += s1.identity_classes;
        r.blocks_deleted += s1.blocks_deleted;
        r.rot_deleted += s1.rot_deleted;
        r.sweeps += s1.sweeps;
        r.max_group = std::max(r.max_group, s1.max_group);
        r.max_rank = std::max(r.max_rank, s1.max_rank);
        if (schedule_out) {
            schedule_out->magic_in = r.magic_in;
            schedule_out->rot_in = r.rot_in;
        }
        lines = std::move(cand);
        return r;
    }
    cand = std::move(cand2);

    int pre_merged = s1.merged + s2.merged;
    int pre_deleted_t = s1.deleted_t + s2.deleted_t;
    int pre_id_cls = s1.identity_classes + s2.identity_classes;
    int pre_blocks_del = s1.blocks_deleted + s2.blocks_deleted;
    int pre_rot_del = s1.rot_deleted + s2.rot_deleted;
    int pre_sweeps = s1.sweeps + s2.sweeps;
    int pre_max_group = std::max(s1.max_group, s2.max_group);
    int pre_max_rank = std::max(s1.max_rank, s2.max_rank);
    int last_magic = s2.magic_out;
    int last_rot = s2.rot_out;

    constexpr int max_iter = 64;
    for (int it = 2; it < max_iter && (last_magic > 0 || last_rot > 0); ++it) {
        std::vector<std::string> next = cand;
        const GroupPassStats sk = free_group_pass_once(next, q_count, mode, cfg, true);
        if (!sk.ran || (sk.magic_out == sk.magic_in && sk.rot_out == sk.rot_in)) break;
        cand = std::move(next);
        pre_merged += sk.merged;
        pre_deleted_t += sk.deleted_t;
        pre_id_cls += sk.identity_classes;
        pre_blocks_del += sk.blocks_deleted;
        pre_rot_del += sk.rot_deleted;
        pre_sweeps += sk.sweeps;
        pre_max_group = std::max(pre_max_group, sk.max_group);
        pre_max_rank = std::max(pre_max_rank, sk.max_rank);
        last_magic = sk.magic_out;
        last_rot = sk.rot_out;
    }

    ReorderAudit* saved_audit = g_active_audit;
    const long saved_dp_limit = g_active_dp_limit;
    g_active_audit = nullptr;

    std::vector<std::string> cand_final = cand;
    GroupPassStats st_casc;
    CompiledSchedule casc_sched;
    if (last_magic == 0 && last_rot == 0) {
        st_casc.ran = 1;
        st_casc.mode = mode;
        st_casc.magic_in = s1.magic_in;
        st_casc.magic_out = 0;
        st_casc.rot_in = s1.rot_in;
        st_casc.rot_out = 0;
        st_casc.groups = s1.groups;
        st_casc.max_group = pre_max_group;
        st_casc.max_rank = pre_max_rank;
        st_casc.merged = pre_merged;
        st_casc.deleted_t = pre_deleted_t;
        st_casc.identity_classes = pre_id_cls;
        st_casc.blocks_deleted = pre_blocks_del;
        st_casc.rot_deleted = pre_rot_del;
        st_casc.sweeps = pre_sweeps;
        st_casc.cut_before = 0;
        st_casc.cut_after = 0;
    } else {
        st_casc = free_group_pass_once(cand_final, q_count, mode, cfg, false,
                                       schedule_out ? &casc_sched : nullptr);
        st_casc.magic_in = s1.magic_in;
        st_casc.rot_in = s1.rot_in;
        st_casc.merged += pre_merged;
        st_casc.deleted_t += pre_deleted_t;
        st_casc.identity_classes += pre_id_cls;
        st_casc.blocks_deleted += pre_blocks_del;
        st_casc.rot_deleted += pre_rot_del;
        st_casc.sweeps += pre_sweeps;
        st_casc.max_group = std::max(st_casc.max_group, pre_max_group);
        st_casc.max_rank = std::max(st_casc.max_rank, pre_max_rank);
        if (schedule_out) {
            casc_sched.magic_in = st_casc.magic_in;
            casc_sched.rot_in = st_casc.rot_in;
        }
    }

    bool use_casc = true;
    auto strictly_better_counts = [](const GroupPassStats& a, const GroupPassStats& b) {
        return a.rot_out < b.rot_out || (a.rot_out == b.rot_out && a.magic_out < b.magic_out);
    };
    auto worse_cost = [](const GroupPassStats& a, const GroupPassStats& b, int m) {
        return a.rot_out > b.rot_out ||
               (a.rot_out == b.rot_out && a.magic_out > b.magic_out) ||
               (a.rot_out == b.rot_out && a.magic_out == b.magic_out && m >= 3 && a.cut_after > b.cut_after);
    };
    if (cfg.iter_free_merge == 1 && !(st_casc.magic_out == 0 && st_casc.rot_out == 0)) {
        std::vector<std::string> ref2_lines = lines;
        const GroupPassStats st_ref2 = free_group_pass_once(ref2_lines, q_count, std::min(mode, 2), cfg, false);
        const bool need_full = !(st_ref2.ran && strictly_better_counts(st_casc, st_ref2));
        if (need_full) {
            std::vector<std::string> ref_lines = lines;
            const GroupPassStats st_ref = free_group_pass_once(ref_lines, q_count, mode, cfg, false);
            if (st_ref.ran && worse_cost(st_casc, st_ref, mode)) {
                use_casc = false;
                g_active_audit = saved_audit;
                g_active_dp_limit = saved_dp_limit;
                return free_group_pass_once(lines, q_count, mode, cfg, false, schedule_out);
            }
        }
    }

    if (use_casc && saved_audit != nullptr) {
        g_active_audit = saved_audit;
        g_active_dp_limit = saved_dp_limit;
        if (last_magic == 0 && last_rot == 0) {
            saved_audit->n_qubits = q_count;
            saved_audit->t_in = s1.magic_in;
            saved_audit->magic_out = 0;
            saved_audit->pass_cut_after = 0;
            saved_audit->k_events = 0;
            saved_audit->dp_solved = true;
            saved_audit->dp_prefixes = 1;
            saved_audit->beam_width = 0;
            saved_audit->input_peak = saved_audit->dp_peak =
                saved_audit->beam_only_peak = saved_audit->greedy_only_peak =
                saved_audit->qreuse_only_peak = saved_audit->combined_peak = 0;
        } else {
            std::vector<std::string> cand_audit = cand;
            (void)free_group_pass_once(cand_audit, q_count, mode, cfg, false);
            saved_audit->t_in = s1.magic_in;
        }
    } else {
        g_active_audit = saved_audit;
        g_active_dp_limit = saved_dp_limit;
    }

    lines = std::move(cand_final);
    if (schedule_out) {
        if (last_magic == 0 && last_rot == 0) fill_empty_sched(st_casc);
        else *schedule_out = std::move(casc_sched);
    }
    return st_casc;
}

GroupPassStats free_group_pass(std::vector<std::string>& lines, int q_count, int mode,
                               int complete_mode, bool no_t_merge) {
    RotReduceConfig cfg = RotReduceConfig::from_globals();
    if (complete_mode >= 0) cfg.complete_readouts = complete_mode;
    cfg.no_t_merge = no_t_merge;
    return free_group_pass(lines, q_count, mode, cfg, nullptr);
}

ReorderAudit audit_reorder_post_reduction(const std::vector<std::string>& lines_in,
                                          int q_count,
                                          int complete_mode,
                                          long dp_prefix_limit) {
    ReorderAudit au;
    au.n_qubits = q_count;
    std::vector<std::string> copy = lines_in;
    set_active_reorder_audit(&au, dp_prefix_limit);
    (void)free_group_pass(copy, q_count, 4, complete_mode);
    set_active_reorder_audit(nullptr);
    return au;
}
