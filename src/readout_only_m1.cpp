// readout_only_m1.cpp — Opt-in single-readout (m=1) readout-only compiler and exact sampler.
#include "readout_only_m1.h"

#include "t_opt.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;

// ===========================================================================
// 1. Exact arbitrary-precision signed integer (BigInt)
// ===========================================================================
struct BigInt {
    bool neg = false;
    std::vector<uint64_t> limbs; // little-endian base 2^64; canonical: no trailing 0; 0 has neg=false

    BigInt() = default;
    static BigInt from_i64(int64_t v) {
        BigInt r;
        if (v == 0) return r;
        if (v < 0) {
            r.neg = true;
            uint64_t mag = static_cast<uint64_t>(-(v + 1)) + 1ULL;
            r.limbs.push_back(mag);
        } else {
            r.limbs.push_back(static_cast<uint64_t>(v));
        }
        return r;
    }
    static BigInt pow2(int exp2) {
        BigInt r;
        if (exp2 < 0) return r;
        const size_t w = static_cast<size_t>(exp2 >> 6);
        const int b = exp2 & 63;
        r.limbs.assign(w + 1, 0ULL);
        r.limbs[w] = 1ULL << b;
        return r;
    }

    bool is_zero() const { return limbs.empty(); }
    void trim() {
        while (!limbs.empty() && limbs.back() == 0ULL) limbs.pop_back();
        if (limbs.empty()) neg = false;
    }

    static int cmp_abs(const BigInt& a, const BigInt& b) {
        if (a.limbs.size() != b.limbs.size())
            return a.limbs.size() < b.limbs.size() ? -1 : 1;
        for (size_t i = a.limbs.size(); i-- > 0;) {
            if (a.limbs[i] != b.limbs[i])
                return a.limbs[i] < b.limbs[i] ? -1 : 1;
        }
        return 0;
    }
    static int cmp(const BigInt& a, const BigInt& b) {
        if (a.is_zero() && b.is_zero()) return 0;
        if (a.neg != b.neg) return a.neg ? -1 : 1;
        const int c = cmp_abs(a, b);
        return a.neg ? -c : c;
    }
    bool operator==(const BigInt& o) const { return neg == o.neg && limbs == o.limbs; }
    bool operator!=(const BigInt& o) const { return !(*this == o); }
    bool operator<(const BigInt& o) const { return cmp(*this, o) < 0; }
    bool operator<=(const BigInt& o) const { return cmp(*this, o) <= 0; }

    static void add_abs_into(std::vector<uint64_t>& dst, const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        const size_t n = std::max(a.size(), b.size());
        dst.resize(n);
        unsigned __int128 carry = 0;
        for (size_t i = 0; i < n; ++i) {
            const unsigned __int128 sum =
                carry + (i < a.size() ? a[i] : 0ULL) + (i < b.size() ? b[i] : 0ULL);
            dst[i] = static_cast<uint64_t>(sum);
            carry = sum >> 64;
        }
        if (carry) dst.push_back(static_cast<uint64_t>(carry));
    }
    // Requires |a| >= |b|.
    static void sub_abs_into(std::vector<uint64_t>& dst, const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        const size_t n = a.size();
        dst.resize(n);
        __int128 borrow = 0;
        for (size_t i = 0; i < n; ++i) {
            __int128 cur = static_cast<__int128>(a[i]) - (i < b.size() ? static_cast<__int128>(b[i]) : 0) - borrow;
            if (cur < 0) {
                cur += (static_cast<__int128>(1) << 64);
                borrow = 1;
            } else {
                borrow = 0;
            }
            dst[i] = static_cast<uint64_t>(cur);
        }
    }

    BigInt& add_signed(const BigInt& b, bool b_neg_override) {
        if (b.is_zero()) return *this;
        if (is_zero()) {
            limbs = b.limbs;
            neg = b_neg_override;
            return *this;
        }
        if (neg == b_neg_override) {
            std::vector<uint64_t> tmp;
            add_abs_into(tmp, limbs, b.limbs);
            limbs = std::move(tmp);
        } else {
            const int c = cmp_abs(*this, b);
            if (c == 0) {
                limbs.clear();
                neg = false;
                return *this;
            }
            std::vector<uint64_t> tmp;
            if (c > 0) {
                sub_abs_into(tmp, limbs, b.limbs);
            } else {
                sub_abs_into(tmp, b.limbs, limbs);
                neg = b_neg_override;
            }
            limbs = std::move(tmp);
        }
        trim();
        return *this;
    }

    BigInt& operator+=(const BigInt& b) { return add_signed(b, b.neg); }
    BigInt& operator-=(const BigInt& b) { return add_signed(b, !b.neg); }

    BigInt abs() const {
        BigInt r = *this;
        r.neg = false;
        return r;
    }

    BigInt operator-() const {
        BigInt r = *this;
        if (!r.is_zero()) r.neg = !r.neg;
        return r;
    }

    static BigInt add(const BigInt& a, const BigInt& b) {
        BigInt r = a;
        r += b;
        return r;
    }
    static BigInt sub(const BigInt& a, const BigInt& b) {
        BigInt r = a;
        r -= b;
        return r;
    }

    static BigInt mul_u64(const BigInt& a, uint64_t m, bool res_neg) {
        BigInt r;
        if (a.is_zero() || m == 0) return r;
        if (m == 1) {
            r.limbs = a.limbs;
            r.neg = res_neg;
            return r;
        }
        r.limbs.resize(a.limbs.size());
        unsigned __int128 carry = 0;
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            const unsigned __int128 prod = static_cast<unsigned __int128>(a.limbs[i]) * m + carry;
            r.limbs[i] = static_cast<uint64_t>(prod);
            carry = prod >> 64;
        }
        if (carry) r.limbs.push_back(static_cast<uint64_t>(carry));
        r.neg = res_neg;
        r.trim();
        return r;
    }

    BigInt mul_small(int64_t s) const {
        if (is_zero() || s == 0) return BigInt();
        const bool sneg = s < 0;
        const uint64_t mag = sneg ? (static_cast<uint64_t>(-(s + 1)) + 1ULL) : static_cast<uint64_t>(s);
        return mul_u64(*this, mag, neg != sneg);
    }

    // *this += b * s
    void add_scaled(const BigInt& b, int64_t s) {
        if (b.is_zero() || s == 0) return;
        if (s == 1) { add_signed(b, b.neg); return; }
        if (s == -1) { add_signed(b, !b.neg); return; }
        const BigInt term = b.mul_small(s);
        *this += term;
    }

    static BigInt mul(const BigInt& a, const BigInt& b) {
        BigInt r;
        if (a.is_zero() || b.is_zero()) return r;
        if (a.limbs.size() == 1) return mul_u64(b, a.limbs[0], a.neg != b.neg);
        if (b.limbs.size() == 1) return mul_u64(a, b.limbs[0], a.neg != b.neg);
        r.limbs.assign(a.limbs.size() + b.limbs.size(), 0ULL);
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            unsigned __int128 carry = 0;
            for (size_t j = 0; j < b.limbs.size(); ++j) {
                const unsigned __int128 cur =
                    static_cast<unsigned __int128>(a.limbs[i]) * b.limbs[j] + r.limbs[i + j] + carry;
                r.limbs[i + j] = static_cast<uint64_t>(cur);
                carry = cur >> 64;
            }
            size_t k = i + b.limbs.size();
            while (carry) {
                const unsigned __int128 cur = static_cast<unsigned __int128>(r.limbs[k]) + carry;
                r.limbs[k] = static_cast<uint64_t>(cur);
                carry = cur >> 64;
                ++k;
            }
        }
        r.neg = (a.neg != b.neg);
        r.trim();
        return r;
    }

    BigInt shl(int k) const {
        if (is_zero() || k <= 0) return *this;
        const size_t ws = static_cast<size_t>(k >> 6);
        const int bs = k & 63;
        BigInt r;
        r.neg = neg;
        r.limbs.assign(ws + limbs.size() + (bs ? 1 : 0), 0ULL);
        if (bs == 0) {
            for (size_t i = 0; i < limbs.size(); ++i) r.limbs[i + ws] = limbs[i];
        } else {
            uint64_t carry = 0;
            for (size_t i = 0; i < limbs.size(); ++i) {
                r.limbs[i + ws] = (limbs[i] << bs) | carry;
                carry = limbs[i] >> (64 - bs);
            }
            r.limbs[limbs.size() + ws] = carry;
        }
        r.trim();
        return r;
    }

    BigInt shr(int k) const {
        if (is_zero() || k <= 0) return *this;
        const size_t ws = static_cast<size_t>(k >> 6);
        if (ws >= limbs.size()) return BigInt();
        const int bs = k & 63;
        BigInt r;
        r.neg = neg;
        const size_t out_n = limbs.size() - ws;
        r.limbs.resize(out_n);
        if (bs == 0) {
            for (size_t i = 0; i < out_n; ++i) r.limbs[i] = limbs[i + ws];
        } else {
            for (size_t i = 0; i < out_n; ++i) {
                uint64_t lo = limbs[i + ws] >> bs;
                uint64_t hi = (i + ws + 1 < limbs.size()) ? (limbs[i + ws + 1] << (64 - bs)) : 0ULL;
                r.limbs[i] = lo | hi;
            }
        }
        r.trim();
        return r;
    }

    int ctz() const {
        if (is_zero()) return 0;
        for (size_t i = 0; i < limbs.size(); ++i) {
            if (limbs[i] != 0ULL) return static_cast<int>(i * 64) + __builtin_ctzll(limbs[i]);
        }
        return 0;
    }

    int bit_length() const {
        if (is_zero()) return 0;
        return static_cast<int>((limbs.size() - 1) * 64) + (64 - __builtin_clzll(limbs.back()));
    }

    double to_double_ldexp(int exp2) const {
        if (is_zero()) return 0.0;
        const int bl = bit_length();
        const int shift = std::max(0, bl - 60);
        const BigInt top = shr(shift);
        const double mant = static_cast<double>(top.limbs.empty() ? 0ULL : top.limbs[0]);
        const int eff_exp = shift + exp2;
        if (eff_exp < -1070) return 0.0;
        if (eff_exp > 1000) return neg ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
        const double val = std::ldexp(mant, eff_exp);
        return neg ? -val : val;
    }

    std::string to_hex() const {
        if (is_zero()) return "0";
        std::ostringstream ss;
        ss << std::hex;
        ss << limbs.back();
        for (size_t i = limbs.size() - 1; i-- > 0;) {
            ss << std::setw(16) << std::setfill('0') << limbs[i];
        }
        return ss.str();
    }

    static BigInt from_hex(const std::string& hex) {
        BigInt r;
        if (hex.empty() || hex == "0") return r;
        size_t pos = hex.size();
        while (pos > 0) {
            const size_t start = pos > 16 ? pos - 16 : 0;
            const uint64_t limb = std::stoull(hex.substr(start, pos - start), nullptr, 16);
            r.limbs.push_back(limb);
            pos = start;
        }
        r.trim();
        return r;
    }

    static BigInt sample_uniform_pow2(int exp2, std::mt19937_64& rng) {
        BigInt r;
        if (exp2 <= 0) return r;
        const size_t nw = static_cast<size_t>((exp2 + 63) >> 6);
        r.limbs.resize(nw);
        for (size_t i = 0; i < nw; ++i) r.limbs[i] = rng();
        const int rem = exp2 & 63;
        if (rem != 0) r.limbs.back() &= ((1ULL << rem) - 1ULL);
        r.trim();
        return r;
    }
};

// ===========================================================================
// 2. Small-buffer BitVec (inline up to 256 bits, arbitrary width fallback)
// ===========================================================================
struct BitVec {
    static constexpr size_t kInline = 4;
    size_t nw = 0;
    std::array<uint64_t, kInline> inl{};
    std::vector<uint64_t> heap;

    BitVec() = default;
    explicit BitVec(size_t n_words) : nw(n_words) {
        if (nw > kInline) heap.assign(nw, 0ULL);
        else inl.fill(0ULL);
    }

    uint64_t* data() { return nw > kInline ? heap.data() : inl.data(); }
    const uint64_t* data() const { return nw > kInline ? heap.data() : inl.data(); }
    uint64_t& operator[](size_t i) { return data()[i]; }
    uint64_t operator[](size_t i) const { return data()[i]; }

    void clear_bits() {
        uint64_t* d = data();
        for (size_t i = 0; i < nw; ++i) d[i] = 0ULL;
    }
    bool is_zero() const {
        const uint64_t* d = data();
        for (size_t i = 0; i < nw; ++i) if (d[i]) return false;
        return true;
    }
    bool get(int b) const { return (data()[b >> 6] >> (b & 63)) & 1ULL; }
    void set(int b) { data()[b >> 6] |= (1ULL << (b & 63)); }
    void flip(int b) { data()[b >> 6] ^= (1ULL << (b & 63)); }
    void assign_bit(int b, bool v) {
        if (v) set(b);
        else data()[b >> 6] &= ~(1ULL << (b & 63));
    }

    void xor_with(const BitVec& o) {
        uint64_t* d = data();
        const uint64_t* od = o.data();
        for (size_t i = 0; i < nw; ++i) d[i] ^= od[i];
    }
    static BitVec bit_xor(const BitVec& a, const BitVec& b) {
        BitVec r = a;
        r.xor_with(b);
        return r;
    }
    static int dot_parity(const BitVec& a, const BitVec& b) {
        const uint64_t* ad = a.data();
        const uint64_t* bd = b.data();
        int t = 0;
        const size_t m = std::min(a.nw, b.nw);
        for (size_t i = 0; i < m; ++i) t += __builtin_popcountll(ad[i] & bd[i]);
        return t & 1;
    }
    int popcount() const {
        const uint64_t* d = data();
        int t = 0;
        for (size_t i = 0; i < nw; ++i) t += __builtin_popcountll(d[i]);
        return t;
    }
    int top_bit() const {
        const uint64_t* d = data();
        for (size_t i = nw; i-- > 0;) {
            if (d[i]) return static_cast<int>(i * 64) + (63 - __builtin_clzll(d[i]));
        }
        return -1;
    }

    bool operator==(const BitVec& o) const {
        if (nw != o.nw) return false;
        const uint64_t* ad = data();
        const uint64_t* bd = o.data();
        for (size_t i = 0; i < nw; ++i) if (ad[i] != bd[i]) return false;
        return true;
    }
    bool operator!=(const BitVec& o) const { return !(*this == o); }
    bool operator<(const BitVec& o) const {
        if (nw != o.nw) return nw < o.nw;
        const uint64_t* ad = data();
        const uint64_t* bd = o.data();
        for (size_t i = nw; i-- > 0;) {
            if (ad[i] != bd[i]) return ad[i] < bd[i];
        }
        return false;
    }

    static inline uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    size_t hash() const {
        const uint64_t* d = data();
        uint64_t h = splitmix64(static_cast<uint64_t>(nw));
        for (size_t i = 0; i < nw; ++i) h = splitmix64(h ^ splitmix64(d[i] + i * 0x517cc1b727220a95ULL));
        return static_cast<size_t>(h);
    }
    std::vector<int> set_bits() const {
        std::vector<int> out;
        const uint64_t* d = data();
        for (size_t i = 0; i < nw; ++i) {
            uint64_t w = d[i];
            while (w) {
                const int b = __builtin_ctzll(w);
                out.push_back(static_cast<int>(i * 64) + b);
                w &= (w - 1ULL);
            }
        }
        return out;
    }
};

struct BitVecHash {
    size_t operator()(const BitVec& v) const { return v.hash(); }
};

// ===========================================================================
// 3. Pauli helpers (unsigned canonical key = (x, z))
// ===========================================================================
inline size_t words_for_bits(int nb) { return static_cast<size_t>((nb + 63) >> 6); }

struct SP {
    BitVec x, z;
    int r = 0; // i^r X^x Z^z
};

inline SP make_sp(int nw) {
    SP p;
    p.x = BitVec(static_cast<size_t>(nw));
    p.z = BitVec(static_cast<size_t>(nw));
    p.r = 0;
    return p;
}

inline SP to_sp(const ReadoutOnlyPauli& p, int nw) {
    SP s = make_sp(nw);
    const size_t mx = std::min(static_cast<size_t>(nw), p.x.size());
    const size_t mz = std::min(static_cast<size_t>(nw), p.z.size());
    for (size_t i = 0; i < mx; ++i) s.x[i] = p.x[i];
    for (size_t i = 0; i < mz; ++i) s.z[i] = p.z[i];
    s.r = p.r & 3;
    return s;
}

inline ReadoutOnlyPauli from_sp(const SP& s) {
    ReadoutOnlyPauli p;
    p.x.assign(s.x.data(), s.x.data() + s.x.nw);
    p.z.assign(s.z.data(), s.z.data() + s.z.nw);
    p.r = s.r & 3;
    return p;
}

inline int xz_overlap(const SP& a) {
    int t = 0;
    for (size_t i = 0; i < a.x.nw; ++i) t += __builtin_popcountll(a.x[i] & a.z[i]);
    return t;
}

inline SP smul(const SP& a, const SP& b, int extra_i = 0) {
    SP c;
    c.x = BitVec(a.x.nw);
    c.z = BitVec(a.z.nw);
    int t = 0;
    for (size_t i = 0; i < a.x.nw; ++i) {
        c.x[i] = a.x[i] ^ b.x[i];
        c.z[i] = a.z[i] ^ b.z[i];
        t += __builtin_popcountll(a.z[i] & b.x[i]);
    }
    c.r = (a.r + b.r + 2 * t + extra_i) & 3;
    return c;
}

inline int symp(const SP& a, const SP& b) {
    int t = 0;
    for (size_t i = 0; i < a.x.nw; ++i)
        t += __builtin_popcountll((a.x[i] & b.z[i]) ^ (a.z[i] & b.x[i]));
    return t & 1;
}

inline SP negate_sp(const SP& a) {
    SP c = a;
    c.r = (c.r + 2) & 3;
    return c;
}

inline SP conj_by_spow(const SP& ax, int s_pow, const SP& q) {
    s_pow &= 3;
    if (s_pow == 0 || !symp(ax, q)) return q;
    if (s_pow == 2) return negate_sp(q);
    if (s_pow == 1) return smul(ax, q, 1);
    return smul(negate_sp(ax), q, 1);
}

inline BitVec cat_sp(const SP& p, int n) {
    BitVec v(words_for_bits(2 * n));
    for (size_t i = 0; i < p.x.nw; ++i) {
        if (p.x[i]) v[i] |= p.x[i];
    }
    for (int q = 0; q < n; ++q) {
        if (p.z.get(q)) v.set(n + q);
    }
    return v;
}

inline SP uncat_hermitian(const BitVec& v, int n, int nw) {
    SP p = make_sp(nw);
    for (int q = 0; q < n; ++q) {
        if (v.get(q)) p.x.set(q);
        if (v.get(n + q)) p.z.set(q);
    }
    p.r = xz_overlap(p) & 3;
    return p;
}

struct CanonKey {
    BitVec x, z;
    bool operator==(const CanonKey& o) const { return x == o.x && z == o.z; }
    bool operator<(const CanonKey& o) const {
        if (x != o.x) return x < o.x;
        return z < o.z;
    }
};

struct CanonKeyHash {
    size_t operator()(const CanonKey& k) const {
        return static_cast<size_t>(BitVec::splitmix64(k.x.hash() ^ (k.z.hash() * 0x9e3779b97f4a7c15ULL)));
    }
};

struct PairKey {
    CanonKey a, b;
    bool operator==(const PairKey& o) const { return a == o.a && b == o.b; }
};

struct PairKeyHash {
    size_t operator()(const PairKey& k) const {
        const size_t ha = CanonKeyHash{}(k.a);
        const size_t hb = CanonKeyHash{}(k.b);
        return static_cast<size_t>(BitVec::splitmix64(ha ^ (hb * 0xbf58476d1ce4e5b9ULL)));
    }
};

inline std::pair<CanonKey, int> canon_sign(const SP& p) {
    const int ov = xz_overlap(p);
    const int sgn = (((p.r - ov) >> 1) & 1) ? -1 : 1;
    return {{p.x, p.z}, sgn};
}

inline SP unpack_canon(const CanonKey& k) {
    SP p;
    p.x = k.x;
    p.z = k.z;
    p.r = xz_overlap(p) & 3;
    return p;
}

// ===========================================================================
// 4. GF(2) linear algebra over BitVec
// ===========================================================================
struct XSpan {
    std::vector<int> piv_bits;
    std::vector<BitVec> piv_rows;
    std::unordered_map<int, size_t> piv_idx;

    void add(const BitVec& v0) {
        BitVec v = v0;
        while (true) {
            const int p = v.top_bit();
            if (p < 0) return;
            auto it = piv_idx.find(p);
            if (it == piv_idx.end()) {
                piv_idx[p] = piv_rows.size();
                piv_bits.push_back(p);
                piv_rows.push_back(std::move(v));
                return;
            }
            v.xor_with(piv_rows[it->second]);
        }
    }

    bool contains(const BitVec& v0) const {
        if (v0.is_zero()) return true;
        BitVec v = v0;
        while (true) {
            const int p = v.top_bit();
            if (p < 0) return true;
            auto it = piv_idx.find(p);
            if (it == piv_idx.end()) return false;
            v.xor_with(piv_rows[it->second]);
        }
    }
};

std::map<int, BitVec> echelon_bv(const std::vector<BitVec>& rows) {
    std::map<int, BitVec> piv;
    for (const BitVec& r0 : rows) {
        BitVec r = r0;
        while (true) {
            const int p = r.top_bit();
            if (p < 0) break;
            auto it = piv.find(p);
            if (it == piv.end()) {
                piv[p] = std::move(r);
                break;
            }
            r.xor_with(it->second);
        }
    }
    return piv;
}

std::vector<BitVec> nullspace_bv(const std::vector<BitVec>& rows, int width) {
    const size_t nw = words_for_bits(width);
    std::map<int, BitVec> piv;
    for (const BitVec& r0 : rows) {
        BitVec r = r0;
        while (true) {
            const int p = r.top_bit();
            if (p < 0) break;
            auto it = piv.find(p);
            if (it == piv.end()) {
                piv[p] = std::move(r);
                break;
            }
            r.xor_with(it->second);
        }
    }
    // Phase 2: full back-elimination from highest pivot down to lowest (true RREF).
    for (auto jit = piv.rbegin(); jit != piv.rend(); ++jit) {
        const int j = jit->first;
        const BitVec& r = jit->second;
        for (auto kit = piv.find(j); ++kit != piv.end();) {
            if (kit->second.get(j)) kit->second.xor_with(r);
        }
    }
    std::vector<BitVec> out;
    for (int f = 0; f < width; ++f) {
        if (piv.count(f)) continue;
        BitVec v(nw);
        v.set(f);
        for (const auto& [p, r] : piv) {
            if (r.get(f)) v.set(p);
        }
        out.push_back(std::move(v));
    }
    return out;
}

BitVec linear_form_bv(const BitVec& form, const std::vector<BitVec>& basis) {
    BitVec out(words_for_bits(std::max(1, static_cast<int>(basis.size()))));
    for (size_t i = 0; i < basis.size(); ++i) {
        if (BitVec::dot_parity(form, basis[i])) out.set(static_cast<int>(i));
    }
    return out;
}

BitVec combine_bv(const BitVec& mask, const std::vector<BitVec>& basis) {
    BitVec out(basis.empty() ? 1 : basis[0].nw);
    for (size_t i = 0; i < basis.size(); ++i) {
        if (mask.get(static_cast<int>(i))) out.xor_with(basis[i]);
    }
    return out;
}

// Symmetric-square monomial indices matching affine.product_row / _affine_prod_row:
// linear/diagonal columns are [0, d), strict off-diagonal pairs (i < j) are [d, d*(d+1)/2).
inline int pair_idx_strict(int i, int j, int d) {
    if (i > j) std::swap(i, j);
    return i * d - (i * (i + 3)) / 2 + j - 1;
}

BitVec product_row_bv(const BitVec& a, const BitVec& b, int d) {
    const int n_cols = d * (d + 1) / 2;
    BitVec out(words_for_bits(std::max(1, n_cols)));
    const auto sa = a.set_bits();
    const auto sb = b.set_bits();
    for (int i : sa) {
        for (int j : sb) {
            out.flip(i == j ? i : (d + pair_idx_strict(i, j, d)));
        }
    }
    return out;
}

// Affine quadratic product row (col 0 = const, 1..d = linear, 1+d.. = strict quadratic i<j).
BitVec affine_prod_row_bv(const BitVec& c_lin, int c_const,
                          const BitVec& h_lin, int h_const, int d) {
    const int n_cols = 1 + d + d * (d - 1) / 2;
    BitVec out(words_for_bits(std::max(1, n_cols)));
    if (c_const & h_const) out.flip(0);
    const auto sc = c_lin.set_bits();
    const auto sh = h_lin.set_bits();
    if (h_const) {
        for (int i : sc) out.flip(1 + i);
    }
    if (c_const) {
        for (int j : sh) out.flip(1 + j);
    }
    const int q_base = 1 + d;
    for (int i : sc) {
        for (int j : sh) {
            if (i == j) out.flip(1 + i); // x_i^2 = x_i in GF(2)
            else out.flip(q_base + pair_idx_strict(i, j, d));
        }
    }
    return out;
}

std::vector<BitVec> commuting_subspace_bv(const std::vector<BitVec>& space,
                                          const std::vector<BitVec>& tests, int n) {
    auto piv_map = echelon_bv(space);
    std::vector<BitVec> out;
    out.reserve(piv_map.size());
    for (auto& kv : piv_map) out.push_back(std::move(kv.second));
    auto omega = [&](const BitVec& a, const BitVec& b) -> int {
        int t = 0;
        for (int q = 0; q < n; ++q) {
            t ^= ((a.get(q) && b.get(n + q)) != (a.get(n + q) && b.get(q))) ? 1 : 0;
        }
        return t & 1;
    };
    for (const BitVec& a : tests) {
        int piv = -1;
        for (int i = 0; i < static_cast<int>(out.size()); ++i) {
            if (omega(a, out[i])) { piv = i; break; }
        }
        if (piv < 0) continue;
        BitVec p = out[piv];
        out.erase(out.begin() + piv);
        for (BitVec& x : out) {
            if (omega(a, x)) x.xor_with(p);
        }
    }
    return out;
}

void enlarge_isotropic_bv(std::vector<BitVec>& chosen, const std::vector<BitVec>& space, int n) {
    while (true) {
        auto piv = echelon_bv(chosen);
        auto rem = commuting_subspace_bv(space, chosen, n);
        bool added = false;
        for (const BitVec& v : rem) {
            BitVec tv = v;
            while (true) {
                const int p = tv.top_bit();
                if (p < 0) break;
                auto it = piv.find(p);
                if (it == piv.end()) {
                    chosen.push_back(v);
                    added = true;
                    break;
                }
                tv.xor_with(it->second);
            }
            if (added) break;
        }
        if (!added) return;
    }
}

// ===========================================================================
// 5. Stage 1: Parsing post-`--free-groups` QASM into faithful PostGFProgram
// ===========================================================================
inline bool starts_with_c(const std::string& s, const char* p) {
    return s.rfind(p, 0) == 0;
}

std::vector<std::pair<std::string, int>> parse_reg_args(const std::string& s) {
    std::vector<std::pair<std::string, int>> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t lb = s.find('[', pos);
        if (lb == std::string::npos) break;
        size_t rb = s.find(']', lb + 1);
        if (rb == std::string::npos) break;
        size_t start = lb;
        while (start > pos) {
            const char c = s[start - 1];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_') {
                --start;
            } else {
                break;
            }
        }
        out.emplace_back(s.substr(start, lb - start),
                         std::stoi(s.substr(lb + 1, rb - lb - 1)));
        pos = rb + 1;
    }
    return out;
}

std::string trim_line(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

// ===========================================================================
// 6. Stage 2: AuxKernelProblem (L1_aux, L1b_aux, L1c_aux)
// ===========================================================================
struct AuxKernelProblem {
    int n = 0;
    int t = 0;
    int n_aux = 0;
    int n_vars = 1; // bit 0 = const 1, 1..t = c_u, 1+t+2k = f_k, 1+t+2k+1 = g_k
    std::vector<BitVec> K;
    std::vector<BitVec> H_magic;
    std::vector<int> c_bits;
    std::vector<std::pair<int, BitVec>> quad_constraints;
    bool empty_affine = false;
};

AuxKernelProblem build_aux_kernel_problem(const PostGFProgram& prog) {
    AuxKernelProblem prob;
    prob.n = prog.n;
    prob.t = prog.magic_out;
    prob.n_aux = prog.n_aux;
    prob.n_vars = 1 + prob.t + 2 * prob.n_aux;
    const int nw = static_cast<int>(words_for_bits(prob.n));
    const size_t var_w = words_for_bits(prob.n_vars);

    const SP O0 = to_sp(prog.O, nw);
    std::vector<BitVec> Q_forms(2 * prob.n, BitVec(var_w));
    for (int q = 0; q < prob.n; ++q) {
        if (O0.x.get(q)) Q_forms[q].set(0);
        if (O0.z.get(q)) Q_forms[prob.n + q].set(0);
    }

    auto symp_form = [&](const SP& p) -> BitVec {
        BitVec f(var_w);
        for (int q = 0; q < prob.n; ++q) {
            if (p.z.get(q)) f.xor_with(Q_forms[q]);
            if (p.x.get(q)) f.xor_with(Q_forms[prob.n + q]);
        }
        return f;
    };
    auto xor_pauli = [&](const SP& p, int var_bit) {
        for (int q = 0; q < prob.n; ++q) {
            if (p.x.get(q)) Q_forms[q].flip(var_bit);
            if (p.z.get(q)) Q_forms[prob.n + q].flip(var_bit);
        }
    };

    std::vector<BitVec> eqs;
    prob.H_magic.assign(prob.t, BitVec(var_w));
    prob.c_bits.assign(prob.t, 0);

    int u = prob.t - 1;
    int aux_i = prob.n_aux - 1;
    for (size_t idx = prog.events.size(); idx-- > 0;) {
        const auto& ev = prog.events[idx];
        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
            const SP rv = to_sp(ev.p1, nw);
            BitVec hu = symp_form(rv);
            const int cb = 1 + u;
            prob.H_magic[u] = hu;
            prob.c_bits[u] = cb;
            prob.quad_constraints.emplace_back(cb, std::move(hu));
            xor_pauli(rv, cb);
            --u;
        } else {
            const SP mv = to_sp(ev.p1, nw);
            const SP av = to_sp(ev.p2, nw);
            BitVec em = symp_form(mv);
            if (!em.is_zero()) eqs.push_back(std::move(em));
            BitVec ak = symp_form(av);
            const int fb = 1 + prob.t + 2 * aux_i;
            const int gb = fb + 1;
            prob.quad_constraints.emplace_back(fb, ak);
            prob.quad_constraints.emplace_back(gb, std::move(ak));
            xor_pauli(mv, fb);
            xor_pauli(av, gb);
            --aux_i;
        }
    }
    for (int q = 0; q < prob.n; ++q) {
        if (!Q_forms[q].is_zero()) eqs.push_back(Q_forms[q]);
    }
    prob.K = nullspace_bv(eqs, prob.n_vars);
    bool has_one = false;
    for (const auto& v : prob.K) if (v.get(0)) { has_one = true; break; }
    prob.empty_affine = !has_one;
    return prob;
}

std::pair<std::vector<BitVec>, bool> reduce_aux_kernel(const AuxKernelProblem& prob, int max_d) {
    if (prob.empty_affine) return {{}, true};
    std::vector<BitVec> B = prob.K;
    while (true) {
        const int d = static_cast<int>(B.size());
        if (d > max_d) return {B, false};
        if (d == 0) return {B, true};
        std::vector<BitVec> eq;
        const size_t nw_c = words_for_bits(std::max(1, d));
        const size_t nw_q = words_for_bits(std::max(1, d * (d + 1) / 2));
        for (const auto& [cb, gf] : prob.quad_constraints) {
            BitVec cb_form(words_for_bits(prob.n_vars));
            cb_form.set(cb);
            BitVec c = linear_form_bv(cb_form, B);
            if (c.is_zero()) continue;
            BitVec g = linear_form_bv(gf, B);
            BitVec row = product_row_bv(c, g, d);
            for (size_t w = 0; w < std::min(nw_c, nw_q); ++w) row[w] ^= c[w];
            if (!row.is_zero()) eq.push_back(std::move(row));
        }
        auto piv = echelon_bv(eq);
        if (piv.empty()) break;
        std::vector<BitVec> constraints;
        for (const auto& [k, r] : piv) {
            if (k < d) constraints.push_back(r);
        }
        if (constraints.empty()) break;
        auto ns = nullspace_bv(constraints, d);
        std::vector<BitVec> new_B;
        new_B.reserve(ns.size());
        for (const auto& v : ns) new_B.push_back(combine_bv(v, B));
        B = std::move(new_B);
        bool has_one = false;
        for (const auto& v : B) if (v.get(0)) { has_one = true; break; }
        if (!has_one) return {{}, true};
    }
    return {B, true};
}

struct AffineSpace {
    bool feasible = false;
    BitVec x0;
    std::vector<BitVec> V;
};

AffineSpace rref_solve_affine(const BitVec& x0,
                              const std::vector<BitVec>& V,
                              const std::vector<std::pair<BitVec, int>>& extra_eqs) {
    AffineSpace out;
    const int d = static_cast<int>(V.size());
    if (d == 0) {
        for (const auto& [form, rhs] : extra_eqs) {
            if (BitVec::dot_parity(x0, form) != (rhs & 1)) return out;
        }
        out.feasible = true;
        out.x0 = x0;
        return out;
    }
    const size_t nw_aug = words_for_bits(1 + d);
    std::map<int, BitVec> piv;
    for (const auto& [form, rhs] : extra_eqs) {
        const int c0 = BitVec::dot_parity(x0, form);
        const BitVec lin = linear_form_bv(form, V);
        BitVec row(nw_aug);
        if (c0 ^ (rhs & 1)) row.set(0);
        for (int i : lin.set_bits()) row.set(1 + i);
        // Phase 1: insert into echelon (pivots 1..d; bit 0 is RHS).
        while (true) {
            const int p = row.top_bit();
            if (p < 0) break;
            if (p == 0) return out; // inconsistent 0 = 1
            auto it = piv.find(p);
            if (it == piv.end()) {
                piv[p] = std::move(row);
                break;
            }
            row.xor_with(it->second);
        }
    }
    // Phase 2: full back-elimination from highest pivot down to lowest (true RREF).
    for (auto jit = piv.rbegin(); jit != piv.rend(); ++jit) {
        const int j = jit->first;
        const BitVec& r = jit->second;
        for (auto kit = piv.find(j); ++kit != piv.end();) {
            if (kit->second.get(j)) kit->second.xor_with(r);
        }
    }
    BitVec y0(words_for_bits(d));
    for (const auto& [j, r] : piv) {
        if (r.get(0)) y0.set(j - 1);
    }
    out.feasible = true;
    out.x0 = BitVec::bit_xor(x0, combine_bv(y0, V));
    for (int f = 0; f < d; ++f) {
        if (piv.count(f + 1)) continue;
        BitVec nv(words_for_bits(d));
        nv.set(f);
        for (const auto& [j, r] : piv) {
            if (r.get(f + 1)) nv.set(j - 1);
        }
        out.V.push_back(combine_bv(nv, V));
    }
    return out;
}

AffineSpace affine_quad_reduce_aux(const AuxKernelProblem& prob,
                                   const BitVec& x0,
                                   const std::vector<BitVec>& V,
                                   int max_iters = 32) {
    BitVec cur_x0 = x0;
    std::vector<BitVec> cur_V = V;
    const size_t var_w = words_for_bits(prob.n_vars);

    for (int it = 0; it < max_iters; ++it) {
        const int d = static_cast<int>(cur_V.size());
        if (d == 0) {
            for (const auto& [cb, gf] : prob.quad_constraints) {
                if (cur_x0.get(cb) && !BitVec::dot_parity(cur_x0, gf)) return {};
            }
            return {true, cur_x0, {}};
        }
        std::vector<std::pair<BitVec, int>> unit_eqs;
        std::vector<BitVec> eq;
        for (const auto& [cb, gf] : prob.quad_constraints) {
            BitVec c_form(var_w);
            c_form.set(cb);
            const int c_const = cur_x0.get(cb) ? 1 : 0;
            const BitVec c_lin = linear_form_bv(c_form, cur_V);
            const int h_const = BitVec::dot_parity(cur_x0, gf) ^ 1;
            const BitVec h_lin = linear_form_bv(gf, cur_V);
            if (c_lin.is_zero()) {
                if (c_const == 1) {
                    if (h_lin.is_zero()) {
                        if (h_const == 1) return {};
                    } else {
                        unit_eqs.emplace_back(gf, 1);
                    }
                }
                continue;
            }
            if (h_lin.is_zero()) {
                if (h_const == 1) unit_eqs.emplace_back(c_form, 0);
                continue;
            }
            BitVec r = affine_prod_row_bv(c_lin, c_const, h_lin, h_const, d);
            if (!r.is_zero()) eq.push_back(std::move(r));
        }
        if (!unit_eqs.empty()) {
            auto ns = rref_solve_affine(cur_x0, cur_V, unit_eqs);
            if (!ns.feasible) return {};
            cur_x0 = std::move(ns.x0);
            cur_V = std::move(ns.V);
            continue;
        }
        if (eq.empty()) return {true, cur_x0, cur_V};
        auto piv = echelon_bv(eq);
        if (piv.count(0)) return {};
        std::map<int, BitVec> lpiv;
        for (const auto& [k, r] : piv) {
            if (k >= 1 && k <= d) lpiv[k] = r;
        }
        if (lpiv.empty()) return {true, cur_x0, cur_V};
        // Full back-elimination among linear pivots.
        std::vector<int> keys;
        keys.reserve(lpiv.size());
        for (const auto& kv : lpiv) keys.push_back(kv.first);
        for (auto kit = keys.rbegin(); kit != keys.rend(); ++kit) {
            const int j = *kit;
            const BitVec& r = lpiv[j];
            for (int k : keys) {
                if (k != j && lpiv[k].get(j)) lpiv[k].xor_with(r);
            }
        }
        if (lpiv.count(0)) return {};
        BitVec y0(words_for_bits(d));
        for (const auto& [j, r] : lpiv) {
            if (r.get(0)) y0.set(j - 1);
        }
        cur_x0 = BitVec::bit_xor(cur_x0, combine_bv(y0, cur_V));
        std::vector<BitVec> new_V;
        for (int f = 0; f < d; ++f) {
            if (lpiv.count(f + 1)) continue;
            BitVec nv(words_for_bits(d));
            nv.set(f);
            for (const auto& [j, r] : lpiv) {
                if (r.get(f + 1)) nv.set(j - 1);
            }
            new_V.push_back(combine_bv(nv, cur_V));
        }
        cur_V = std::move(new_V);
    }
    return {true, cur_x0, cur_V};
}

bool affine_quad_feasible_aux(const AuxKernelProblem& prob,
                              const BitVec& x0,
                              const std::vector<BitVec>& V,
                              const std::vector<std::pair<BitVec, int>>& extra_eqs) {
    auto s = rref_solve_affine(x0, V, extra_eqs);
    if (!s.feasible) return false;
    auto r = affine_quad_reduce_aux(prob, s.x0, s.V);
    return r.feasible;
}

std::vector<std::vector<int>> union_find_classes(const std::vector<int>& active,
                                                 const std::vector<std::pair<int, int>>& eq_pairs) {
    std::unordered_map<int, int> parent;
    for (int x : active) parent[x] = x;
    std::function<int(int)> find = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (const auto& [a, b] : eq_pairs) {
        int ra = find(a), rb = find(b);
        if (ra != rb) {
            if (ra > rb) std::swap(ra, rb);
            parent[rb] = ra;
        }
    }
    std::map<int, std::vector<int>> groups;
    for (int x : active) groups[find(x)].push_back(x);
    std::vector<std::vector<int>> out;
    for (auto& kv : groups) {
        if (kv.second.size() >= 2) {
            std::sort(kv.second.begin(), kv.second.end());
            out.push_back(std::move(kv.second));
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a[0] < b[0]; });
    return out;
}

struct L1cAuxResult {
    std::string status = "EXACT"; // "FAIR_COIN" | "CAPPED" | "EXACT"
    int dim_k = 0;
    int dim_k_red = 0;
    bool is_k0_kernel = false;
    std::vector<uint8_t> fh0, fh1, fc0, fc1, ff0, ff1, fg0, fg1;
    std::vector<int> discards;
    std::vector<std::vector<int>> classes;
};

L1cAuxResult detect_pairs_l1c_aux(const AuxKernelProblem& prob,
                                  int max_d,
                                  bool probe_vars,
                                  bool probe_pairs,
                                  int pair_probe_budget) {
    L1cAuxResult res;
    res.dim_k = static_cast<int>(prob.K.size());
    const int t = prob.t;
    const int n_aux = prob.n_aux;
    res.fh0.assign(t, 0); res.fh1.assign(t, 0);
    res.fc0.assign(t, 0); res.fc1.assign(t, 0);
    res.ff0.assign(n_aux, 0); res.ff1.assign(n_aux, 0);
    res.fg0.assign(n_aux, 0); res.fg1.assign(n_aux, 0);

    if (t == 0) {
        res.status = "FAIR_COIN";
        res.is_k0_kernel = true;
        return res;
    }
    auto mark_fair = [&]() {
        res.status = "FAIR_COIN";
        res.is_k0_kernel = true;
        res.discards.resize(t);
        std::iota(res.discards.begin(), res.discards.end(), 0);
        res.fh0.assign(t, 1); res.fc0.assign(t, 1);
        res.ff0.assign(n_aux, 1); res.fg0.assign(n_aux, 1);
        return res;
    };
    if (prob.empty_affine) return mark_fair();

    auto [K_red, ok] = reduce_aux_kernel(prob, max_d);
    if (!ok) {
        res.status = "CAPPED";
        res.dim_k_red = static_cast<int>(K_red.size());
        return res;
    }
    res.dim_k_red = static_cast<int>(K_red.size());

    const size_t var_w = words_for_bits(prob.n_vars);
    BitVec one_form(var_w);
    one_form.set(0);
    BitVec zero_x0(var_w);
    auto v1 = rref_solve_affine(zero_x0, K_red, {{one_form, 1}});
    if (!v1.feasible) return mark_fair();
    v1 = affine_quad_reduce_aux(prob, v1.x0, v1.V);
    if (!v1.feasible) return mark_fair();

    const auto& x0 = v1.x0;
    const auto& V = v1.V;

    for (int j = 0; j < t; ++j) {
        const BitVec& hf = prob.H_magic[j];
        BitVec cf(var_w);
        cf.set(prob.c_bits[j]);
        if (linear_form_bv(hf, V).is_zero()) {
            if (!BitVec::dot_parity(x0, hf)) { res.fh0[j] = 1; res.fc0[j] = 1; }
            else { res.fh1[j] = 1; }
        }
        if (linear_form_bv(cf, V).is_zero()) {
            if (!BitVec::dot_parity(x0, cf)) res.fc0[j] = 1;
            else { res.fc1[j] = 1; res.fh1[j] = 1; }
        }
    }
    for (int k = 0; k < n_aux; ++k) {
        BitVec ff(var_w), gf(var_w);
        ff.set(1 + t + 2 * k);
        gf.set(1 + t + 2 * k + 1);
        if (linear_form_bv(ff, V).is_zero()) {
            if (BitVec::dot_parity(x0, ff)) res.ff1[k] = 1; else res.ff0[k] = 1;
        }
        if (linear_form_bv(gf, V).is_zero()) {
            if (BitVec::dot_parity(x0, gf)) res.fg1[k] = 1; else res.fg0[k] = 1;
        }
    }

    if (probe_vars) {
        for (int j = 0; j < t; ++j) {
            if (!res.fh0[j] && !res.fh1[j]) {
                if (!affine_quad_feasible_aux(prob, x0, V, {{prob.H_magic[j], 1}})) {
                    res.fh0[j] = 1; res.fc0[j] = 1;
                } else if (!affine_quad_feasible_aux(prob, x0, V, {{prob.H_magic[j], 0}})) {
                    res.fh1[j] = 1;
                }
            }
            if (!res.fc0[j] && !res.fc1[j]) {
                BitVec cf(var_w);
                cf.set(prob.c_bits[j]);
                if (!affine_quad_feasible_aux(prob, x0, V, {{cf, 1}})) {
                    res.fc0[j] = 1;
                } else if (!affine_quad_feasible_aux(prob, x0, V, {{cf, 0}})) {
                    res.fc1[j] = 1; res.fh1[j] = 1;
                }
            }
        }
        for (int k = 0; k < n_aux; ++k) {
            BitVec ff(var_w), gf(var_w);
            ff.set(1 + t + 2 * k);
            gf.set(1 + t + 2 * k + 1);
            if (!res.ff0[k] && !res.ff1[k]) {
                if (!affine_quad_feasible_aux(prob, x0, V, {{ff, 1}})) res.ff0[k] = 1;
                else if (!affine_quad_feasible_aux(prob, x0, V, {{ff, 0}})) res.ff1[k] = 1;
            }
            if (!res.fg0[k] && !res.fg1[k]) {
                if (!affine_quad_feasible_aux(prob, x0, V, {{gf, 1}})) res.fg0[k] = 1;
                else if (!affine_quad_feasible_aux(prob, x0, V, {{gf, 0}})) res.fg1[k] = 1;
            }
        }
    }

    std::vector<int> active;
    for (int j = 0; j < t; ++j) {
        if (res.fh0[j]) res.discards.push_back(j);
        else active.push_back(j);
    }

    struct BuckKey {
        BitVec lin;
        int cst = 0;
        bool operator==(const BuckKey& o) const { return cst == o.cst && lin == o.lin; }
    };
    struct BuckHash {
        size_t operator()(const BuckKey& b) const {
            return static_cast<size_t>(BitVec::splitmix64(b.lin.hash() ^ static_cast<uint64_t>(b.cst)));
        }
    };
    std::unordered_map<BuckKey, std::vector<int>, BuckHash> buckets;
    for (int j : active) {
        buckets[{linear_form_bv(prob.H_magic[j], V), BitVec::dot_parity(x0, prob.H_magic[j])}].push_back(j);
    }
    std::vector<std::pair<int, int>> eq_pairs;
    std::vector<int> reps;
    for (auto& kv : buckets) {
        auto& g = kv.second;
        std::sort(g.begin(), g.end());
        reps.push_back(g[0]);
        for (size_t i = 1; i < g.size(); ++i) eq_pairs.emplace_back(g[0], g[i]);
    }
    std::sort(reps.begin(), reps.end());

    if (probe_pairs && reps.size() >= 2 && !V.empty()) {
        std::unordered_map<int, int> par;
        for (int r : reps) par[r] = r;
        auto find = [&](int x) {
            while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
            return x;
        };
        int probed = 0;
        for (size_t i = 0; i < reps.size() && probed < pair_probe_budget; ++i) {
            const int ri = reps[i];
            if (find(ri) != ri) continue;
            for (size_t j = i + 1; j < reps.size() && probed < pair_probe_budget; ++j) {
                const int rj = reps[j];
                if (find(rj) != rj || find(ri) == find(rj)) continue;
                ++probed;
                BitVec diff = BitVec::bit_xor(prob.H_magic[ri], prob.H_magic[rj]);
                if (!affine_quad_feasible_aux(prob, x0, V, {{diff, 1}})) {
                    eq_pairs.emplace_back(ri, rj);
                    par[rj] = ri;
                }
            }
        }
    }

    res.classes = union_find_classes(active, eq_pairs);
    bool all_det = true;
    for (int j = 0; j < t; ++j) {
        if (!res.fh0[j] && !res.fh1[j]) { all_det = false; break; }
    }
    res.is_k0_kernel = all_det;
    return res;
}

std::vector<XSpan> prefix_x_spans_aux(const PostGFProgram& prog,
                                      const std::vector<uint8_t>& fc0,
                                      const std::vector<uint8_t>& ff0,
                                      const std::vector<uint8_t>& fg0) {
    const int nw = static_cast<int>(words_for_bits(prog.n));
    std::vector<XSpan> spans;
    spans.reserve(prog.events.size() + 1);
    XSpan cur;
    int u = 0;
    int aux_i = 0;
    for (const auto& ev : prog.events) {
        spans.push_back(cur);
        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
            if (u >= static_cast<int>(fc0.size()) || !fc0[u]) {
                cur.add(to_sp(ev.p1, nw).x);
            }
            ++u;
        } else {
            if (aux_i >= static_cast<int>(ff0.size()) || !ff0[aux_i]) {
                cur.add(to_sp(ev.p1, nw).x);
            }
            if (aux_i >= static_cast<int>(fg0.size()) || !fg0[aux_i]) {
                cur.add(to_sp(ev.p2, nw).x);
            }
            ++aux_i;
        }
    }
    spans.push_back(cur);
    return spans;
}

std::pair<std::vector<std::pair<CanonKey, int>>, int> aux_transitions_canon(
    const SP& a, const SP& M_s, const SP& t_ax, int s_pow,
    bool f0, bool f1, bool g0, bool g1) {
    if (symp(a, M_s)) return {{}, 0};
    if (!symp(a, t_ax)) {
        if (f1 || g1) return {{}, 0};
        auto [pk, sg] = canon_sign(a);
        return {{{pk, sg}}, 0};
    }
    std::unordered_map<CanonKey, int, CanonKeyHash> acc;
    auto push = [&](const SP& bp, int sw) {
        auto [pk, sg] = canon_sign(bp);
        acc[pk] += sw * sg;
    };
    if (!f1 && !g1) push(a, 1);
    if (!f0 && !g1) push(smul(M_s, a), 1);
    if (!f1 && !g0) push(conj_by_spow(t_ax, s_pow, a), 1);
    if (!f0 && !g0) push(smul(M_s, conj_by_spow(t_ax, s_pow, a)), -1);
    std::vector<std::pair<CanonKey, int>> out;
    out.reserve(acc.size());
    for (auto& kv : acc) {
        if (kv.second != 0) out.emplace_back(kv.first, kv.second);
    }
    return {out, 1};
}

// ===========================================================================
// 7. Stage 3-4: Two-pass adjoint L2_fast_aux (no use_z_quotient, capped)
// ===========================================================================
struct L2AuxResult {
    std::string status = "EXACT"; // "FAIR_COIN" | "UNKNOWN" | "EXACT"
    bool is_k0 = false;
    int max_states = 0;
    std::vector<int> discards;
    std::vector<std::vector<int>> classes;
    std::vector<int> forced_h1_exact;
};

L2AuxResult detect_pairs_l2_fast_aux(const PostGFProgram& prog,
                                     const L1cAuxResult* l1c,
                                     int max_states,
                                     bool use_x_span) {
    L2AuxResult res;
    const int n = prog.n;
    const int nw = static_cast<int>(words_for_bits(n));
    const int t = prog.magic_out;
    const int L = static_cast<int>(prog.events.size());

    auto mark_fair = [&](int ms) {
        res.status = "FAIR_COIN";
        res.is_k0 = true;
        res.max_states = ms;
        res.discards.resize(t);
        std::iota(res.discards.begin(), res.discards.end(), 0);
        return res;
    };

    if (t == 0) return mark_fair(1);

    std::vector<uint8_t> fh0(t, 0), fh1(t, 0), fc0(t, 0), fc1(t, 0);
    std::vector<uint8_t> ff0(prog.n_aux, 0), ff1(prog.n_aux, 0);
    std::vector<uint8_t> fg0(prog.n_aux, 0), fg1(prog.n_aux, 0);
    std::vector<std::vector<int>> known_classes;

    if (l1c) {
        if (l1c->status == "FAIR_COIN") return mark_fair(0);
        if (l1c->status == "EXACT") {
            fh0 = l1c->fh0; fh1 = l1c->fh1; fc0 = l1c->fc0; fc1 = l1c->fc1;
            ff0 = l1c->ff0; ff1 = l1c->ff1; fg0 = l1c->fg0; fg1 = l1c->fg1;
            known_classes = l1c->classes;
        }
    }

    const std::vector<XSpan> spans = use_x_span ? prefix_x_spans_aux(prog, fc0, ff0, fg0) : std::vector<XSpan>{};
    const SP start = to_sp(prog.O, nw);
    if (use_x_span && !spans[L].contains(start.x)) return mark_fair(0);

    const auto [s_key, s_sgn] = canon_sign(start);
    (void)s_sgn; // s_sgn^2 = +1

    std::vector<std::vector<BigInt>> alphas(L + 1);
    std::vector<std::vector<PairKey>> state_keys(L + 1);
    alphas[L].push_back(BigInt::from_i64(1));
    state_keys[L].push_back({s_key, s_key});

    std::vector<std::vector<uint32_t>> edge_src(L), edge_dst(L);
    std::vector<std::vector<int64_t>> edge_w(L);
    std::vector<std::vector<uint8_t>> edge_h(L);
    std::vector<int> ev_magic_idx(L, -1);

    int max_s = 1;
    int u = t - 1;
    int aux_i = prog.n_aux - 1;

    for (int ev_idx = L - 1; ev_idx >= 0; --ev_idx) {
        const auto& ev = prog.events[ev_idx];
        const XSpan* span_j = use_x_span ? &spans[ev_idx] : nullptr;
        const auto& prev_alpha = alphas[ev_idx + 1];
        const auto& prev_keys = state_keys[ev_idx + 1];

        std::unordered_map<PairKey, uint32_t, PairKeyHash> out_idx;
        std::vector<BigInt> out_alpha;
        std::vector<PairKey> out_keys;
        auto& es = edge_src[ev_idx];
        auto& ed = edge_dst[ev_idx];
        auto& ew = edge_w[ev_idx];
        auto& eh = edge_h[ev_idx];

        auto get_or_add = [&](const PairKey& kk, uint32_t& d_i) -> bool {
            auto it = out_idx.find(kk);
            if (it != out_idx.end()) { d_i = it->second; return true; }
            if (static_cast<int>(out_alpha.size()) >= max_states) return false;
            d_i = static_cast<uint32_t>(out_alpha.size());
            out_idx.emplace(kk, d_i);
            out_keys.push_back(kk);
            out_alpha.emplace_back();
            return true;
        };

        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
            ev_magic_idx[ev_idx] = u;
            const SP r = to_sp(ev.p1, nw);
            const bool j_h0 = fh0[u] != 0, j_h1 = fh1[u] != 0;
            const bool j_c0 = fc0[u] != 0, j_c1 = fc1[u] != 0;

            std::unordered_map<CanonKey, std::pair<int, std::vector<std::pair<CanonKey, int>>>, CanonKeyHash> cache_m;
            auto step_m = [&](const CanonKey& pk) -> const std::pair<int, std::vector<std::pair<CanonKey, int>>>& {
                auto it = cache_m.find(pk);
                if (it != cache_m.end()) return it->second;
                const SP a = unpack_canon(pk);
                const int h = symp(a, r);
                std::vector<std::pair<CanonKey, int>> lst;
                if ((j_h0 && h == 1) || (j_h1 && h == 0)) {
                    return cache_m.emplace(pk, std::make_pair(h, std::move(lst))).first->second;
                }
                if (h == 0) {
                    if (!j_c1 && (!span_j || span_j->contains(a.x))) lst.emplace_back(pk, 1);
                    return cache_m.emplace(pk, std::make_pair(0, std::move(lst))).first->second;
                }
                if (!j_c1) {
                    if (!span_j || span_j->contains(a.x)) {
                        auto [bpk, bsg] = canon_sign(a);
                        lst.emplace_back(bpk, bsg);
                    }
                }
                if (!j_c0) {
                    const SP bp = smul(r, a, 1);
                    if (!span_j || span_j->contains(bp.x)) {
                        auto [bpk, bsg] = canon_sign(bp);
                        lst.emplace_back(bpk, bsg);
                    }
                }
                return cache_m.emplace(pk, std::make_pair(1, std::move(lst))).first->second;
            };

            struct PrepM { uint32_t s_i; int h; };
            std::vector<PrepM> prepared;
            prepared.reserve(prev_keys.size());
            bool step_has_h1 = false;
            for (uint32_t s_i = 0; s_i < prev_keys.size(); ++s_i) {
                const auto& [ka, kb] = prev_keys[s_i];
                const auto& [ha, La] = step_m(ka);
                if (La.empty()) continue;
                if (ka == kb) {
                    if (ha == 1) step_has_h1 = true;
                    prepared.push_back({s_i, ha});
                } else {
                    const auto& [hb, Lb] = step_m(kb);
                    if (ha != hb || Lb.empty()) continue;
                    if (ha == 1) step_has_h1 = true;
                    prepared.push_back({s_i, ha});
                }
            }

            for (const auto& pm : prepared) {
                const auto& [ka, kb] = prev_keys[pm.s_i];
                const BigInt& w0 = prev_alpha[pm.s_i];
                const int64_t mul_sc = (step_has_h1 && pm.h == 0) ? 2 : 1;
                const auto& La = cache_m.at(ka).second;
                if (ka == kb) {
                    for (size_t i1 = 0; i1 < La.size(); ++i1) {
                        const auto& [x, sx] = La[i1];
                        for (size_t i2 = i1; i2 < La.size(); ++i2) {
                            const auto& [y, sy] = La[i2];
                            PairKey kk = (y < x) ? PairKey{y, x} : PairKey{x, y};
                            uint32_t d_i = 0;
                            if (!get_or_add(kk, d_i)) {
                                res.status = "UNKNOWN";
                                res.max_states = max_s;
                                return res;
                            }
                            const int64_t w = static_cast<int64_t>(sx) * sy * mul_sc;
                            out_alpha[d_i].add_scaled(w0, w);
                            es.push_back(pm.s_i); ed.push_back(d_i);
                            ew.push_back(w); eh.push_back(static_cast<uint8_t>(pm.h));
                        }
                    }
                } else {
                    const auto& Lb = cache_m.at(kb).second;
                    for (const auto& [x, sx] : La) {
                        for (const auto& [y, sy] : Lb) {
                            PairKey kk;
                            int64_t w;
                            if (x < y) { kk = {x, y}; w = static_cast<int64_t>(sx) * sy * mul_sc; }
                            else if (x == y) { kk = {x, y}; w = 2LL * sx * sy * mul_sc; }
                            else { kk = {y, x}; w = static_cast<int64_t>(sx) * sy * mul_sc; }
                            uint32_t d_i = 0;
                            if (!get_or_add(kk, d_i)) {
                                res.status = "UNKNOWN";
                                res.max_states = max_s;
                                return res;
                            }
                            out_alpha[d_i].add_scaled(w0, w);
                            es.push_back(pm.s_i); ed.push_back(d_i);
                            ew.push_back(w); eh.push_back(static_cast<uint8_t>(pm.h));
                        }
                    }
                }
            }
            --u;
        } else {
            const SP M_s = to_sp(ev.p1, nw);
            const SP t_ax = to_sp(ev.p2, nw);
            const bool af0 = ff0[aux_i] != 0, af1 = ff1[aux_i] != 0;
            const bool ag0 = fg0[aux_i] != 0, ag1 = fg1[aux_i] != 0;

            std::unordered_map<CanonKey, std::pair<std::vector<std::pair<CanonKey, int>>, int>, CanonKeyHash> cache_a;
            auto step_a = [&](const CanonKey& pk) -> const std::pair<std::vector<std::pair<CanonKey, int>>, int>& {
                auto it = cache_a.find(pk);
                if (it != cache_a.end()) return it->second;
                auto [tr, dp] = aux_transitions_canon(unpack_canon(pk), M_s, t_ax, ev.s_pow, af0, af1, ag0, ag1);
                if (span_j) {
                    std::vector<std::pair<CanonKey, int>> filt;
                    for (auto& kv : tr) {
                        if (span_j->contains(kv.first.x)) filt.push_back(std::move(kv));
                    }
                    tr = std::move(filt);
                }
                return cache_a.emplace(pk, std::make_pair(std::move(tr), dp)).first->second;
            };

            struct PrepA { uint32_t s_i; int dp; };
            std::vector<PrepA> prepared;
            prepared.reserve(prev_keys.size());
            int max_dp = 0;
            for (uint32_t s_i = 0; s_i < prev_keys.size(); ++s_i) {
                const auto& [ka, kb] = prev_keys[s_i];
                const auto& [La, dpa] = step_a(ka);
                if (La.empty()) continue;
                int dp = 2 * dpa;
                if (!(ka == kb)) {
                    const auto& [Rb, dpb] = step_a(kb);
                    if (Rb.empty()) continue;
                    dp = dpa + dpb;
                }
                if (dp > max_dp) max_dp = dp;
                prepared.push_back({s_i, dp});
            }

            for (const auto& pa : prepared) {
                const auto& [ka, kb] = prev_keys[pa.s_i];
                const BigInt& w0 = prev_alpha[pa.s_i];
                const int64_t mul_sc = 1LL << (max_dp - pa.dp);
                const auto& La = cache_a.at(ka).first;
                if (ka == kb) {
                    for (size_t i1 = 0; i1 < La.size(); ++i1) {
                        const auto& [x, sx] = La[i1];
                        for (size_t i2 = i1; i2 < La.size(); ++i2) {
                            const auto& [y, sy] = La[i2];
                            PairKey kk = (y < x) ? PairKey{y, x} : PairKey{x, y};
                            uint32_t d_i = 0;
                            if (!get_or_add(kk, d_i)) {
                                res.status = "UNKNOWN";
                                res.max_states = max_s;
                                return res;
                            }
                            const int64_t w = ((i2 > i1 && x == y) ? 2LL : 1LL) * sx * sy * mul_sc;
                            out_alpha[d_i].add_scaled(w0, w);
                            es.push_back(pa.s_i); ed.push_back(d_i);
                            ew.push_back(w); eh.push_back(0);
                        }
                    }
                } else {
                    const auto& Ra = cache_a.at(kb).first;
                    for (const auto& [x, sx] : La) {
                        for (const auto& [y, sy] : Ra) {
                            PairKey kk;
                            int64_t w;
                            if (x < y) { kk = {x, y}; w = static_cast<int64_t>(sx) * sy * mul_sc; }
                            else if (x == y) { kk = {x, y}; w = 2LL * sx * sy * mul_sc; }
                            else { kk = {y, x}; w = static_cast<int64_t>(sx) * sy * mul_sc; }
                            uint32_t d_i = 0;
                            if (!get_or_add(kk, d_i)) {
                                res.status = "UNKNOWN";
                                res.max_states = max_s;
                                return res;
                            }
                            out_alpha[d_i].add_scaled(w0, w);
                            es.push_back(pa.s_i); ed.push_back(d_i);
                            ew.push_back(w); eh.push_back(0);
                        }
                    }
                }
            }
            --aux_i;
        }

        if (static_cast<int>(out_alpha.size()) > max_s) max_s = static_cast<int>(out_alpha.size());
        if (out_alpha.empty()) return mark_fair(max_s);
        alphas[ev_idx] = std::move(out_alpha);
        state_keys[ev_idx] = std::move(out_keys);
    }

    // Pass 2: forward adjoint propagation (ev_idx = 0 -> L-1) for exact m0 and m1[u].
    std::vector<std::vector<BigInt>> betas(L + 1);
    betas[0].reserve(state_keys[0].size());
    BigInt total_m0;
    for (size_t i = 0; i < state_keys[0].size(); ++i) {
        const auto& [ka, kb] = state_keys[0][i];
        const int64_t bv = (!ka.x.is_zero() || !kb.x.is_zero()) ? 0 : ((ka == kb) ? 1 : 2);
        betas[0].push_back(BigInt::from_i64(bv));
        if (bv) total_m0.add_scaled(alphas[0][i], bv);
    }
    if (total_m0.is_zero()) return mark_fair(max_s);
    if (total_m0.neg) throw std::logic_error("readout_only_m1: negative L2 norm");

    std::vector<BigInt> total_m1(t);
    std::vector<int> magic_ev_pos(t, -1);
    for (int ev_idx = 0; ev_idx < L; ++ev_idx) {
        const auto& aj1 = alphas[ev_idx + 1];
        const auto& bj = betas[ev_idx];
        auto& bj1 = betas[ev_idx + 1];
        bj1.assign(aj1.size(), BigInt());
        const auto& es = edge_src[ev_idx];
        const auto& ed = edge_dst[ev_idx];
        const auto& ew = edge_w[ev_idx];
        const auto& eh = edge_h[ev_idx];
        const int mu_idx = ev_magic_idx[ev_idx];
        if (mu_idx >= 0) {
            magic_ev_pos[mu_idx] = ev_idx;
            BigInt m1u;
            for (size_t idx = 0; idx < es.size(); ++idx) {
                const BigInt bw = bj[ed[idx]].mul_small(ew[idx]);
                bj1[es[idx]] += bw;
                if (eh[idx]) m1u += BigInt::mul(bw, aj1[es[idx]]);
            }
            if (m1u.neg) throw std::logic_error("readout_only_m1: negative L2 m1");
            total_m1[mu_idx] = std::move(m1u);
        } else {
            for (size_t idx = 0; idx < es.size(); ++idx) {
                bj1[es[idx]].add_scaled(bj[ed[idx]], ew[idx]);
            }
        }
    }

    std::vector<uint8_t> disc_set(t, 0);
    std::vector<int> active;
    for (int k = 0; k < t; ++k) {
        if (total_m1[k].is_zero()) {
            res.discards.push_back(k);
            disc_set[k] = 1;
        } else {
            active.push_back(k);
        }
    }

    std::vector<std::pair<int, int>> eq_pairs;
    std::vector<uint8_t> has_rep(t, 0);
    for (const auto& cls : known_classes) {
        std::vector<int> ac;
        for (int x : cls) if (!disc_set[x]) ac.push_back(x);
        for (size_t i = 1; i < ac.size(); ++i) {
            if (total_m1[ac[i]] == total_m1[ac[0]]) {
                eq_pairs.emplace_back(ac[0], ac[i]);
                has_rep[ac[i]] = 1;
            }
        }
    }

    // Pass 3: bucketed m2 evaluation only on active representatives sharing exact m1[k].
    std::map<BigInt, std::vector<int>> buckets;
    for (int k : active) {
        if (!has_rep[k]) buckets[total_m1[k]].push_back(k);
    }

    for (auto& [m1_val, group] : buckets) {
        if (group.size() < 2) continue;
        std::vector<int> rem = group;
        std::sort(rem.rbegin(), rem.rend());
        const BigInt two_m1 = m1_val.shl(1);
        while (rem.size() >= 2) {
            const int k_top = rem[0];
            std::vector<int> rest(rem.begin() + 1, rem.end());
            std::unordered_map<int, int> rest_ev_map;
            for (int x : rest) rest_ev_map[magic_ev_pos[x]] = x;
            const int min_ev = magic_ev_pos[rest.back()];
            const int top_ev = magic_ev_pos[k_top];

            std::vector<BigInt> u_vec(alphas[top_ev].size());
            const auto& ak1 = alphas[top_ev + 1];
            const auto& es_t = edge_src[top_ev];
            const auto& ed_t = edge_dst[top_ev];
            const auto& ew_t = edge_w[top_ev];
            const auto& eh_t = edge_h[top_ev];
            for (size_t idx = 0; idx < es_t.size(); ++idx) {
                if (eh_t[idx]) u_vec[ed_t[idx]].add_scaled(ak1[es_t[idx]], ew_t[idx]);
            }

            std::unordered_set<int> matched;
            for (int ev_idx = top_ev - 1; ev_idx >= min_ev; --ev_idx) {
                const auto& es_j = edge_src[ev_idx];
                const auto& ed_j = edge_dst[ev_idx];
                const auto& ew_j = edge_w[ev_idx];
                const auto& eh_j = edge_h[ev_idx];
                auto it = rest_ev_map.find(ev_idx);
                if (it != rest_ev_map.end()) {
                    const int j_u = it->second;
                    const auto& bj = betas[ev_idx];
                    BigInt m2kj;
                    for (size_t idx = 0; idx < es_j.size(); ++idx) {
                        if (eh_j[idx] && !u_vec[es_j[idx]].is_zero()) {
                            const BigInt bw = bj[ed_j[idx]].mul_small(ew_j[idx]);
                            m2kj += BigInt::mul(bw, u_vec[es_j[idx]]);
                        }
                    }
                    const BigInt two_m2 = m2kj.shl(1);
                    if (two_m1 == two_m2) {
                        eq_pairs.emplace_back(j_u, k_top);
                        matched.insert(j_u);
                    }
                }
                if (ev_idx > min_ev) {
                    std::vector<BigInt> unxt(alphas[ev_idx].size());
                    for (size_t idx = 0; idx < es_j.size(); ++idx) {
                        if (!u_vec[es_j[idx]].is_zero()) {
                            unxt[ed_j[idx]].add_scaled(u_vec[es_j[idx]], ew_j[idx]);
                        }
                    }
                    u_vec = std::move(unxt);
                }
            }
            std::vector<int> nxt_rem;
            for (int x : rest) if (!matched.count(x)) nxt_rem.push_back(x);
            rem = std::move(nxt_rem);
        }
    }

    res.classes = union_find_classes(active, eq_pairs);
    res.max_states = max_s;
    res.status = "EXACT";
    bool all_k0 = true;
    for (int k = 0; k < t; ++k) {
        if (total_m1[k] == total_m0) res.forced_h1_exact.push_back(k);
        else if (!total_m1[k].is_zero()) all_k0 = false;
    }
    res.is_k0 = all_k0;
    return res;
}

// ===========================================================================
// 8. Stage 5: Peeled sparse adjoint Fourier + exact dyadic mix1/mix2
// ===========================================================================
struct SparseFourier {
    int t = 0;
    int aux_pow2 = 0;
    std::unordered_map<BitVec, BigInt, BitVecHash> coeffs;
    std::string status = "EXACT"; // "EXACT" | "CAPPED" | "FAIR_COIN"
    int peak_paulis = 0;
    int peak_entries = 0;
};

void normalize_sparse_fourier(SparseFourier& sf) {
    if (sf.coeffs.empty() || sf.aux_pow2 <= 0) return;
    int min_tz = sf.aux_pow2;
    for (const auto& [_, w] : sf.coeffs) {
        const int tz = w.ctz();
        if (tz < min_tz) {
            min_tz = tz;
            if (min_tz == 0) return;
        }
    }
    if (min_tz > 0) {
        for (auto& kv : sf.coeffs) kv.second = kv.second.shr(min_tz);
        sf.aux_pow2 -= min_tz;
    }
}

SparseFourier extract_sparse_fourier(const PostGFProgram& prog,
                                     int max_states,
                                     const std::vector<uint8_t>& fh0,
                                     const std::vector<uint8_t>& fh1,
                                     const std::vector<uint8_t>& fc0,
                                     const std::vector<uint8_t>& fc1,
                                     const std::vector<uint8_t>& ff0,
                                     const std::vector<uint8_t>& ff1,
                                     const std::vector<uint8_t>& fg0,
                                     const std::vector<uint8_t>& fg1,
                                     const std::vector<std::vector<int>>& pair_classes,
                                     bool use_x_span,
                                     bool drop_aux_buggy) {
    SparseFourier sf;
    const int n = prog.n;
    const int nw = static_cast<int>(words_for_bits(n));
    const int t = prog.magic_out;
    const int L = static_cast<int>(prog.events.size());
    const size_t mask_w = words_for_bits(std::max(1, t));
    sf.t = t;

    std::vector<int> pair_ref(t, -1);
    for (const auto& cls : pair_classes) {
        std::vector<int> sc;
        for (int x : cls) if (x >= static_cast<int>(fh0.size()) || !fh0[x]) sc.push_back(x);
        if (sc.size() >= 2) {
            std::sort(sc.begin(), sc.end());
            const int top_u = sc.back();
            for (size_t i = 0; i + 1 < sc.size(); ++i) pair_ref[sc[i]] = top_u;
        }
    }

    const std::vector<XSpan> spans = use_x_span ? prefix_x_spans_aux(prog, fc0, ff0, fg0) : std::vector<XSpan>{};
    const SP start = to_sp(prog.O, nw);
    if (use_x_span && !spans[L].contains(start.x)) {
        sf.status = "FAIR_COIN";
        return sf;
    }

    const auto [s_key, s_sgn] = canon_sign(start);
    using SMap = std::unordered_map<BitVec, BigInt, BitVecHash>;
    std::unordered_map<CanonKey, SMap, CanonKeyHash> states;
    states[s_key].emplace(BitVec(mask_w), BigInt::from_i64(s_sgn));
    sf.peak_paulis = 1;
    sf.peak_entries = 1;

    int u = t - 1;
    int aux_i = prog.n_aux - 1;
    for (int ev_idx = L - 1; ev_idx >= 0; --ev_idx) {
        const auto& ev = prog.events[ev_idx];
        const XSpan* span_j = use_x_span ? &spans[ev_idx] : nullptr;
        std::unordered_map<CanonKey, SMap, CanonKeyHash> new_states;
        int new_entries = 0;

        auto accum = [&](const CanonKey& dst_pk, const BitVec& nsm, const BigInt& w, int64_t fac) -> bool {
            auto& dst = new_states[dst_pk];
            auto it = dst.find(nsm);
            if (it == dst.end()) {
                BigInt nv = w.mul_small(fac);
                if (!nv.is_zero()) {
                    dst.emplace(nsm, std::move(nv));
                    ++new_entries;
                    if (new_entries > max_states) return false;
                }
            } else {
                it->second.add_scaled(w, fac);
                if (it->second.is_zero()) {
                    dst.erase(it);
                    --new_entries;
                    if (dst.empty()) new_states.erase(dst_pk);
                }
            }
            return true;
        };

        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
            const SP r = to_sp(ev.p1, nw);
            const bool j_h0 = u < static_cast<int>(fh0.size()) && fh0[u];
            const bool j_h1 = u < static_cast<int>(fh1.size()) && fh1[u];
            const bool j_c0 = u < static_cast<int>(fc0.size()) && fc0[u];
            const bool j_c1 = u < static_cast<int>(fc1.size()) && fc1[u];
            const int ref_u = pair_ref[u];

            for (const auto& [pk, smap] : states) {
                if (smap.empty()) continue;
                const SP a = unpack_canon(pk);
                const int h = symp(a, r);
                if ((j_h0 && h == 1) || (j_h1 && h == 0)) continue;
                if (h == 0) {
                    if (j_c1) continue;
                    if (span_j && !span_j->contains(a.x)) continue;
                    for (const auto& [sm, w] : smap) {
                        if (ref_u >= 0 && sm.get(ref_u)) continue;
                        if (!accum(pk, sm, w, 1)) {
                            sf.status = "CAPPED";
                            sf.coeffs.clear();
                            sf.peak_paulis = std::max(sf.peak_paulis, static_cast<int>(new_states.size()));
                            sf.peak_entries = std::max(sf.peak_entries, new_entries);
                            return sf;
                        }
                    }
                } else {
                    std::vector<std::pair<CanonKey, int>> trs;
                    if (!j_c1 && (!span_j || span_j->contains(a.x))) {
                        auto [bpk, bsg] = canon_sign(a);
                        trs.emplace_back(bpk, bsg);
                    }
                    if (!j_c0) {
                        const SP bp = smul(r, a, 1);
                        if (!span_j || span_j->contains(bp.x)) {
                            auto [bpk, bsg] = canon_sign(bp);
                            trs.emplace_back(bpk, bsg);
                        }
                    }
                    for (const auto& [bpk, bsw] : trs) {
                        for (const auto& [sm, w] : smap) {
                            if (ref_u >= 0 && !sm.get(ref_u)) continue;
                            BitVec nsm = sm;
                            nsm.set(u);
                            if (!accum(bpk, nsm, w, bsw)) {
                                sf.status = "CAPPED";
                                sf.coeffs.clear();
                                sf.peak_paulis = std::max(sf.peak_paulis, static_cast<int>(new_states.size()));
                                sf.peak_entries = std::max(sf.peak_entries, new_entries);
                                return sf;
                            }
                        }
                    }
                }
            }
            --u;
        } else {
            if (drop_aux_buggy) {
                --aux_i;
                continue;
            }
            const SP M_s = to_sp(ev.p1, nw);
            const SP t_ax = to_sp(ev.p2, nw);
            const bool af0 = aux_i < static_cast<int>(ff0.size()) && ff0[aux_i];
            const bool af1 = aux_i < static_cast<int>(ff1.size()) && ff1[aux_i];
            const bool ag0 = aux_i < static_cast<int>(fg0.size()) && fg0[aux_i];
            const bool ag1 = aux_i < static_cast<int>(fg1.size()) && fg1[aux_i];

            struct Prep {
                const SMap* smap;
                std::vector<std::pair<CanonKey, int>> trs;
                int dp;
            };
            std::vector<Prep> prepared;
            prepared.reserve(states.size());
            int max_dp = 0;
            for (const auto& [pk, smap] : states) {
                if (smap.empty()) continue;
                auto [tr, dp] = aux_transitions_canon(unpack_canon(pk), M_s, t_ax, ev.s_pow, af0, af1, ag0, ag1);
                if (span_j) {
                    std::vector<std::pair<CanonKey, int>> filt;
                    for (auto& kv : tr) {
                        if (span_j->contains(kv.first.x)) filt.push_back(std::move(kv));
                    }
                    tr = std::move(filt);
                }
                if (tr.empty()) continue;
                if (dp > max_dp) max_dp = dp;
                prepared.push_back({&smap, std::move(tr), dp});
            }
            sf.aux_pow2 += max_dp;
            for (const auto& p : prepared) {
                const int64_t mul_sc = 1LL << (max_dp - p.dp);
                for (const auto& [bpk, bw] : p.trs) {
                    const int64_t fac = static_cast<int64_t>(bw) * mul_sc;
                    for (const auto& [sm, w] : *p.smap) {
                        if (!accum(bpk, sm, w, fac)) {
                            sf.status = "CAPPED";
                            sf.coeffs.clear();
                            sf.peak_paulis = std::max(sf.peak_paulis, static_cast<int>(new_states.size()));
                            sf.peak_entries = std::max(sf.peak_entries, new_entries);
                            return sf;
                        }
                    }
                }
            }
            --aux_i;
        }

        states = std::move(new_states);
        if (static_cast<int>(states.size()) > sf.peak_paulis) sf.peak_paulis = static_cast<int>(states.size());
        if (new_entries > sf.peak_entries) sf.peak_entries = new_entries;
        if (states.empty()) {
            sf.status = "FAIR_COIN";
            return sf;
        }
    }

    for (const auto& [pk, smap] : states) {
        if (!pk.x.is_zero()) continue;
        for (const auto& [sm, w] : smap) {
            sf.coeffs[sm] += w;
        }
    }
    for (auto it = sf.coeffs.begin(); it != sf.coeffs.end();) {
        if (it->second.is_zero()) it = sf.coeffs.erase(it);
        else ++it;
    }
    normalize_sparse_fourier(sf);
    sf.status = sf.coeffs.empty() ? "FAIR_COIN" : "EXACT";
    return sf;
}

std::string bigint_signed_hex(const BigInt& v) {
    if (v.is_zero()) return "0";
    return (v.neg ? "-" : "") + v.to_hex();
}

void eval_sparse_fourier_exact_mu(const SparseFourier& sf,
                                  BigInt& out_a,
                                  BigInt& out_b,
                                  int& out_exp2) {
    out_a = BigInt();
    out_b = BigInt();
    out_exp2 = 0;
    if (sf.status == "FAIR_COIN" || sf.coeffs.empty()) return;
    int exp2 = 0;
    for (const auto& [sm, w] : sf.coeffs) {
        if (w.is_zero()) continue;
        const int k = sm.popcount();
        const int d_term = sf.aux_pow2 + ((k + 1) >> 1);
        if (d_term > exp2) exp2 = d_term;
    }
    for (const auto& [sm, w] : sf.coeffs) {
        if (w.is_zero()) continue;
        const int k = sm.popcount();
        const int shift = exp2 - sf.aux_pow2 - ((k + 1) >> 1);
        const BigInt term = w.shl(shift);
        if (k & 1) out_b += term;
        else out_a += term;
    }
    if (out_a.is_zero() && out_b.is_zero()) {
        out_exp2 = 0;
        return;
    }
    int shift = exp2;
    if (!out_a.is_zero()) shift = std::min(shift, out_a.ctz());
    if (!out_b.is_zero()) shift = std::min(shift, out_b.ctz());
    if (shift > 0) {
        out_a = out_a.shr(shift);
        out_b = out_b.shr(shift);
        exp2 -= shift;
    }
    out_exp2 = exp2;
}

void set_exact_mu_from_bigints(ReadoutOnlyM1Result& res, BigInt a, BigInt b, int exp2) {
    if (a.is_zero() && b.is_zero()) {
        exp2 = 0;
    } else {
        if (exp2 < 0) {
            a = a.shl(-exp2);
            b = b.shl(-exp2);
            exp2 = 0;
        }
        int shift = exp2;
        if (!a.is_zero()) shift = std::min(shift, a.ctz());
        if (!b.is_zero()) shift = std::min(shift, b.ctz());
        if (shift > 0) {
            a = a.shr(shift);
            b = b.shr(shift);
            exp2 -= shift;
        }
    }
    res.exact_mu.valid = true;
    res.exact_mu.a_hex = bigint_signed_hex(a);
    res.exact_mu.b_hex = bigint_signed_hex(b);
    res.exact_mu.exp2 = exp2;
    res.has_exact_exp_o = true;
    if (a.is_zero() && b.is_zero()) {
        res.exact_exp_o = 0.0;
        res.exact_prob1 = 0.5;
        return;
    }
    res.exact_exp_o = a.to_double_ldexp(-exp2) + b.to_double_ldexp(-exp2) * M_SQRT2;
    const BigInt one_minus_a = BigInt::sub(BigInt::from_i64(1).shl(exp2), a);
    double p1 = one_minus_a.to_double_ldexp(-(exp2 + 1)) - b.to_double_ldexp(-(exp2 + 1)) * M_SQRT2;
    if (p1 < 0.0 && p1 > -1e-14) p1 = 0.0;
    if (p1 > 1.0 && p1 < 1.0 + 1e-14) p1 = 1.0;
    res.exact_prob1 = p1;
}

// ===========================================================================
// 9. Stage 6: Faithful PostGFHybridFrame + compress_pair_spans + JIT + Q_k^perp
// ===========================================================================
struct PostGFHybridFrame {
    int n_data = 0;
    int n_wires = 0;
    int nw = 0;
    bool stab_only = false;
    std::vector<SP> X, Z;
    std::vector<int> stab_wires;
    std::vector<int> magic_wires;
    std::vector<std::complex<double>> psi_live; // LSB: pos 0 = bit 0 of index
    int peak_live = 0;

    // Offline structural replay only. Encode branch-dependent Clifford
    // controls even on unreachable branches to obtain an upper bound.
    int width_controls = -1;
    bool include_fresh = true;
    int correction(int actual) {
        if (width_controls < 0) return actual;
        const int out = width_controls & 1;
        width_controls >>= 1;
        return out;
    }

    PostGFHybridFrame() = default;
    PostGFHybridFrame(int n, bool stabilizer_only)
        : n_data(n), n_wires(n), nw(static_cast<int>(words_for_bits(std::max(1, n)))),
          stab_only(stabilizer_only) {
        X.resize(n);
        Z.resize(n);
        stab_wires.resize(n);
        for (int i = 0; i < n; ++i) {
            X[i] = make_sp(nw); X[i].x.set(i);
            Z[i] = make_sp(nw); Z[i].z.set(i);
            stab_wires[i] = i;
        }
        if (!stab_only) psi_live = {std::complex<double>(1.0, 0.0)};
    }

    void ensure_word_capacity(int new_n_wires) {
        const int new_nw = static_cast<int>(words_for_bits(std::max(1, new_n_wires)));
        if (new_nw <= nw) return;
        for (auto& p : X) {
            BitVec nx(new_nw), nz(new_nw);
            for (size_t i = 0; i < p.x.nw; ++i) { nx[i] = p.x[i]; nz[i] = p.z[i]; }
            p.x = std::move(nx); p.z = std::move(nz);
        }
        for (auto& p : Z) {
            BitVec nx(new_nw), nz(new_nw);
            for (size_t i = 0; i < p.x.nw; ++i) { nx[i] = p.x[i]; nz[i] = p.z[i]; }
            p.x = std::move(nx); p.z = std::move(nz);
        }
        nw = new_nw;
    }

    int add_wire(bool is_magic, int init_t_bit = 0) {
        const int w = n_wires++;
        ensure_word_capacity(n_wires);
        SP xw = make_sp(nw); xw.x.set(w);
        SP zw = make_sp(nw); zw.z.set(w);
        X.push_back(std::move(xw));
        Z.push_back(std::move(zw));
        if (is_magic) {
            magic_wires.push_back(w);
            if (!stab_only) {
                const std::complex<double> c0(kInvSqrt2, 0.0);
                const std::complex<double> c1((init_t_bit ? -0.5 : 0.5), (init_t_bit ? -0.5 : 0.5));
                const size_t old_d = psi_live.size();
                std::vector<std::complex<double>> nxt(old_d * 2);
                for (size_t i = 0; i < old_d; ++i) {
                    nxt[i] = psi_live[i] * c0;
                    nxt[i + old_d] = psi_live[i] * c1;
                }
                psi_live = std::move(nxt);
            }
            if (static_cast<int>(magic_wires.size()) > peak_live) {
                peak_live = static_cast<int>(magic_wires.size());
            }
        } else {
            stab_wires.push_back(w);
        }
        return w;
    }

    SP eval_phys(const SP& g_data) const {
        SP out = make_sp(nw);
        out.r = ((g_data.r - xz_overlap(g_data)) & 3);
        for (int i = 0; i < n_data; ++i) {
            const bool xb = g_data.x.get(i);
            const bool zb = g_data.z.get(i);
            if (xb && zb) out = smul(out, smul(X[i], Z[i], 1));
            else if (xb) out = smul(out, X[i]);
            else if (zb) out = smul(out, Z[i]);
        }
        return out;
    }

    static void right_apply_1q_sp(SP& p, char gate, int w) {
        const bool xb = p.x.get(w);
        const bool zb = p.z.get(w);
        if (!xb && !zb) return;
        if (gate == 'h') {
            if (xb && zb) p.r = (p.r + 2) & 3;
            p.x.assign_bit(w, zb);
            p.z.assign_bit(w, xb);
        } else if (gate == 's') {
            if (xb) { p.r = (p.r + 3) & 3; p.z.flip(w); }
        } else if (gate == 'd') { // sdg
            if (xb) { p.r = (p.r + 1) & 3; p.z.flip(w); }
        } else if (gate == 'x') {
            if (zb) p.r = (p.r + 2) & 3;
        } else if (gate == 'z') {
            if (xb) p.r = (p.r + 2) & 3;
        }
    }

    void right_apply_1q(char gate, int w) {
        for (int idx = 0; idx < n_wires; ++idx) {
            right_apply_1q_sp(X[idx], gate, w);
            right_apply_1q_sp(Z[idx], gate, w);
        }
    }

    void right_apply_cx(int c, int t) {
        for (int idx = 0; idx < n_wires; ++idx) {
            if (X[idx].x.get(c)) X[idx].x.flip(t);
            if (X[idx].z.get(t)) X[idx].z.flip(c);
            if (Z[idx].x.get(c)) Z[idx].x.flip(t);
            if (Z[idx].z.get(t)) Z[idx].z.flip(c);
        }
    }

    SP conj_by_W(const SP& A, const SP& zw, const SP& q, int s) const {
        const int cz = symp(A, zw);
        const int cq = symp(A, q);
        if (!cz && !cq) return A;
        if (cz && cq) return negate_sp(A);
        SP prod = smul(smul(zw, q), A);
        const int flip = cz ? s : (s ^ 1);
        return flip ? negate_sp(prod) : prod;
    }

    void apply_W_to_frame(int w, const SP& q, int s) {
        SP zw = make_sp(nw);
        zw.z.set(w);
        for (int idx = 0; idx < n_wires; ++idx) {
            X[idx] = conj_by_W(X[idx], zw, q, s);
            Z[idx] = conj_by_W(Z[idx], zw, q, s);
        }
    }

    void left_apply_cnot_pauli_to_target(const SP& r_data, int target_w) {
        const SP phi_r = eval_phys(r_data);
        const SP phi_xt = X[target_w];
        std::vector<uint8_t> ax(n_data), az(n_data);
        for (int i = 0; i < n_data; ++i) {
            ax[i] = static_cast<uint8_t>(r_data.z.get(i));
            az[i] = static_cast<uint8_t>(r_data.x.get(i));
        }
        for (int i = 0; i < n_data; ++i) {
            if (ax[i]) X[i] = smul(X[i], phi_xt);
            if (az[i]) Z[i] = smul(Z[i], phi_xt);
        }
        Z[target_w] = smul(phi_r, Z[target_w]);
    }

    void left_apply_s_pauli(const SP& r_data) {
        const SP phi_r = eval_phys(r_data);
        std::vector<uint8_t> ax(n_data), az(n_data);
        for (int i = 0; i < n_data; ++i) {
            ax[i] = static_cast<uint8_t>(r_data.z.get(i));
            az[i] = static_cast<uint8_t>(r_data.x.get(i));
        }
        for (int i = 0; i < n_data; ++i) {
            if (ax[i]) X[i] = smul(phi_r, X[i], 1);
            if (az[i]) Z[i] = smul(phi_r, Z[i], 1);
        }
    }

    std::pair<int, int> add_bell_pair(int b, int y) {
        const int wi = add_wire(false);
        const int wj = add_wire(false);
        if (y) right_apply_1q('x', wi);
        SP g2 = make_sp(nw);
        g2.x.set(wi); g2.x.set(wj);
        if (!y) { g2.z.set(wj); g2.r = 1; }
        apply_W_to_frame(wj, g2, b);
        return {wi, wj};
    }

    void sv_apply_1q(char gate, int pos) {
        const size_t dim = psi_live.size();
        const size_t step = 1ULL << pos;
        for (size_t base = 0; base < dim; base += 2 * step) {
            for (size_t i = 0; i < step; ++i) {
                auto& a = psi_live[base + i];
                auto& b = psi_live[base + i + step];
                if (gate == 'h') {
                    const auto na = (a + b) * kInvSqrt2;
                    const auto nb = (a - b) * kInvSqrt2;
                    a = na; b = nb;
                } else if (gate == 'd') { // sdg: |1> -> -i|1>
                    b = std::complex<double>(b.imag(), -b.real());
                } else if (gate == 's') { // s: |1> -> +i|1>
                    b = std::complex<double>(-b.imag(), b.real());
                } else if (gate == 'x') {
                    std::swap(a, b);
                }
            }
        }
    }

    void sv_apply_cx(int cpos, int tpos) {
        const size_t dim = psi_live.size();
        const size_t cm = 1ULL << cpos;
        const size_t tm = 1ULL << tpos;
        for (size_t idx = 0; idx < dim; ++idx) {
            if ((idx & cm) && !(idx & tm)) {
                std::swap(psi_live[idx], psi_live[idx | tm]);
            }
        }
    }

    // Returns (outcome, kind: 0=det, 1=anti, 2=quantum).
    std::pair<int, int> measure_internal(const SP& q_pull, int forced, std::mt19937_64* rng) {
        for (int w : stab_wires) {
            if (q_pull.x.get(w)) {
                int s = forced;
                if (s < 0) s = rng ? static_cast<int>((*rng)() & 1ULL) : 0;
                apply_W_to_frame(w, q_pull, s);
                return {s, 1};
            }
        }
        BitVec stab_mask(nw);
        for (int w : stab_wires) stab_mask.set(w);
        BitVec mx = q_pull.x, mz = q_pull.z;
        for (size_t i = 0; i < static_cast<size_t>(nw); ++i) {
            mx[i] &= ~stab_mask[i];
            mz[i] &= ~stab_mask[i];
        }
        const int mp = q_pull.r & 3;
        if (mx.is_zero() && mz.is_zero()) {
            return {mp >> 1, 0};
        }

        std::vector<int> support;
        std::unordered_map<int, int> pos_map;
        for (size_t i = 0; i < magic_wires.size(); ++i) {
            const int w = magic_wires[i];
            pos_map[w] = static_cast<int>(i);
            if (mx.get(w) || mz.get(w)) support.push_back(w);
        }
        auto apply_g = [&](char gate, int w) {
            char inv = gate;
            if (gate == 'd') inv = 's';
            else if (gate == 's') inv = 'd';
            right_apply_1q(inv, w);
            if (!stab_only) sv_apply_1q(gate, pos_map[w]);
        };
        for (int w : support) {
            const bool xb = mx.get(w), zb = mz.get(w);
            if (xb && zb) { apply_g('d', w); apply_g('h', w); }
            else if (xb) { apply_g('h', w); }
        }
        int ov = 0;
        for (size_t i = 0; i < static_cast<size_t>(nw); ++i) ov += __builtin_popcountll(mx[i] & mz[i]);
        const int sign_bit = ((mp - ov) >> 1) & 1;
        const int target_w = support[0];
        for (size_t i = 1; i < support.size(); ++i) {
            right_apply_cx(support[i], target_w);
            if (!stab_only) sv_apply_cx(pos_map[support[i]], pos_map[target_w]);
        }
        if (sign_bit) apply_g('x', target_w);

        int s = forced;
        if (stab_only) {
            if (s < 0) s = rng ? static_cast<int>((*rng)() & 1ULL) : 0;
        } else {
            const int tp = pos_map[target_w];
            const size_t dim = psi_live.size();
            const size_t tbit = 1ULL << tp;
            double p0_raw = 0.0, p1_raw = 0.0;
            for (size_t idx = 0; idx < dim; ++idx) {
                const double mag2 = std::norm(psi_live[idx]);
                if (idx & tbit) p1_raw += mag2;
                else p0_raw += mag2;
            }
            const double norm = p0_raw + p1_raw;
            const double p0 = norm > 0.0 ? p0_raw / norm : 0.5;
            if (s < 0) {
                if (rng) {
                    const double u = std::generate_canonical<double, 53>(*rng);
                    s = (u < p0) ? 0 : 1;
                } else {
                    s = (p0 >= 0.5) ? 0 : 1;
                }
            }
            const double sel_raw = s ? p1_raw : p0_raw;
            const double inv_n = sel_raw > 1e-30 ? (1.0 / std::sqrt(sel_raw)) : 0.0;
            std::vector<std::complex<double>> nxt;
            nxt.reserve(dim / 2);
            const size_t lo_mask = tbit - 1ULL;
            for (size_t out_i = 0; out_i < dim / 2; ++out_i) {
                const size_t lo = out_i & lo_mask;
                const size_t hi = (out_i >> tp) << (tp + 1);
                const size_t src_i = hi | lo | (s ? tbit : 0ULL);
                nxt.push_back(psi_live[src_i] * inv_n);
            }
            psi_live = std::move(nxt);
        }
        if (s == 1) right_apply_1q('x', target_w);
        magic_wires.erase(magic_wires.begin() + pos_map[target_w]);
        stab_wires.push_back(target_w);
        return {s, 2};
    }

    std::pair<int, int> measure_data(const SP& g_data, int forced, std::mt19937_64* rng) {
        return measure_internal(eval_phys(g_data), forced, rng);
    }

    int inject_magic(const SP& r_data, int a_bit, std::mt19937_64* rng) {
        const int wm = add_wire(true, a_bit);
        left_apply_cnot_pauli_to_target(r_data, wm);
        const SP z_wm = Z[wm];
        auto [s, _] = measure_internal(z_wm, -1, rng);
        if ((include_fresh ? correction(s) : s) == 1) left_apply_s_pauli(r_data);
        return s;
    }

    int inject_bell_wire(const SP& r_data, int bw, std::mt19937_64* rng) {
        left_apply_cnot_pauli_to_target(r_data, bw);
        const SP z_bw = Z[bw];
        auto [s, _] = measure_internal(z_bw, -1, rng);
        if (correction(s) == 1) left_apply_s_pauli(r_data);
        return s;
    }

    void apply_aux_meas(const SP& M_s, const SP& t_ax, int s_pow, std::mt19937_64* rng) {
        auto [b, _] = measure_data(M_s, -1, rng);
        if (((s_pow & 1) ? correction(b) : b) == 1 && (s_pow & 3) != 0) {
            if ((s_pow & 3) == 1) left_apply_s_pauli(t_ax);
            else if ((s_pow & 3) == 2) { left_apply_s_pauli(t_ax); left_apply_s_pauli(t_ax); }
            else left_apply_s_pauli(negate_sp(t_ax));
        }
    }

    // Exact Born probability tuple (kind: 0=det, 1=anti, 2=quantum; p0, p1).
    std::tuple<int, double, double> born_probs(const SP& q_pull) {
        for (int w : stab_wires) {
            if (q_pull.x.get(w)) return {1, 0.5, 0.5};
        }
        BitVec stab_mask(nw);
        for (int w : stab_wires) stab_mask.set(w);
        BitVec mx = q_pull.x, mz = q_pull.z;
        for (size_t i = 0; i < static_cast<size_t>(nw); ++i) {
            mx[i] &= ~stab_mask[i];
            mz[i] &= ~stab_mask[i];
        }
        const int mp = q_pull.r & 3;
        if (mx.is_zero() && mz.is_zero()) {
            return mp == 0 ? std::make_tuple(0, 1.0, 0.0) : std::make_tuple(0, 0.0, 1.0);
        }
        // Compute <psi_live | P | psi_live> directly in O(2^n_m) without materializing 2^n_m x 2^n_m matrix.
        size_t xmask = 0, zmask = 0;
        int ov = 0;
        for (size_t i = 0; i < magic_wires.size(); ++i) {
            const int w = magic_wires[i];
            const bool xb = mx.get(w), zb = mz.get(w);
            if (xb) xmask |= (1ULL << i);
            if (zb) zmask |= (1ULL << i);
            if (xb && zb) ++ov;
        }
        const int sgn_bit = ((mp - ov) >> 1) & 1;
        const std::complex<double> i_pow = ((ov & 3) == 0) ? std::complex<double>(1, 0)
            : ((ov & 3) == 1) ? std::complex<double>(0, 1)
            : ((ov & 3) == 2) ? std::complex<double>(-1, 0)
            : std::complex<double>(0, -1);
        const std::complex<double> pre = sgn_bit ? -i_pow : i_pow;
        double exp_val = 0.0;
        const size_t dim = psi_live.size();
        for (size_t idx = 0; idx < dim; ++idx) {
            const int zpar = __builtin_popcountll(idx & zmask) & 1;
            const std::complex<double> amp = pre * (zpar ? -1.0 : 1.0) * psi_live[idx];
            exp_val += std::real(std::conj(psi_live[idx ^ xmask]) * amp);
        }
        const double p0 = std::max(0.0, std::min(1.0, 0.5 * (1.0 + exp_val)));
        return {2, p0, 1.0 - p0};
    }
};

std::vector<BitVec> event_constraint_vecs(const ReadoutOnlyEvent& ev, int n, int nw) {
    if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
        return {cat_sp(to_sp(ev.p1, nw), n)};
    }
    return {cat_sp(to_sp(ev.p1, nw), n), cat_sp(to_sp(ev.p2, nw), n)};
}

std::vector<ReadoutOnlyPauli> joint_complete_for_prog(const PostGFProgram& prog) {
    const int n = prog.n;
    const int nw = static_cast<int>(words_for_bits(n));
    const int L = static_cast<int>(prog.events.size());
    std::vector<BitVec> units;
    units.reserve(2 * n);
    for (int i = 0; i < 2 * n; ++i) {
        BitVec u(words_for_bits(2 * n)); u.set(i);
        units.push_back(std::move(u));
    }
    std::vector<BitVec> z0;
    z0.reserve(n);
    for (int i = 0; i < n; ++i) {
        BitVec z(words_for_bits(2 * n)); z.set(n + i);
        z0.push_back(std::move(z));
    }
    std::vector<std::vector<BitVec>> ev_vecs(L);
    for (int k = 0; k < L; ++k) ev_vecs[k] = event_constraint_vecs(prog.events[k], n, nw);
    const std::vector<BitVec> O_vecs = {cat_sp(to_sp(prog.O, nw), n)};

    std::vector<std::vector<BitVec>> Qperp(L + 1);
    Qperp[L] = commuting_subspace_bv(units, O_vecs, n);
    for (int k = L - 1; k >= 0; --k) Qperp[k] = commuting_subspace_bv(Qperp[k + 1], ev_vecs[k], n);

    std::vector<BitVec> S = z0;
    std::vector<BitVec> B_vecs;
    for (int k = 0; k <= L; ++k) {
        auto Hk = commuting_subspace_bv(Qperp[k], S, n);
        enlarge_isotropic_bv(B_vecs, Hk, n);
        if (k < L) S = commuting_subspace_bv(S, ev_vecs[k], n);
    }
    std::vector<BitVec> seed_rows = O_vecs;
    seed_rows.insert(seed_rows.end(), B_vecs.begin(), B_vecs.end());
    std::vector<BitVec> B_full;
    for (auto& kv : echelon_bv(seed_rows)) B_full.push_back(std::move(kv.second));
    enlarge_isotropic_bv(B_full, units, n);

    std::vector<ReadoutOnlyPauli> out;
    out.reserve(B_full.size());
    for (const auto& v : B_full) out.push_back(from_sp(uncat_hermitian(v, n, nw)));
    return out;
}

std::vector<std::vector<ReadoutOnlyPauli>> early_readouts_for_prog(
    const PostGFProgram& prog,
    const std::vector<ReadoutOnlyPauli>& B) {
    const int n = prog.n;
    const int nw = static_cast<int>(words_for_bits(n));
    const int L = static_cast<int>(prog.events.size());
    std::vector<BitVec> B_vecs;
    B_vecs.reserve(B.size());
    for (const auto& b : B) B_vecs.push_back(cat_sp(to_sp(b, nw), n));

    std::vector<std::vector<BitVec>> suffix(L + 1);
    std::vector<BitVec> cur;
    for (int k = L - 1; k >= 0; --k) {
        auto evv = event_constraint_vecs(prog.events[k], n, nw);
        cur.insert(cur.end(), evv.begin(), evv.end());
        auto ech = echelon_bv(cur);
        cur.clear();
        for (auto& kv : ech) cur.push_back(std::move(kv.second));
        suffix[k] = cur;
    }

    std::map<int, BitVec> measured_piv;
    std::vector<std::vector<ReadoutOnlyPauli>> sched(L + 1);
    for (int k = 0; k <= L; ++k) {
        auto C = commuting_subspace_bv(B_vecs, suffix[k], n);
        for (const auto& v : C) {
            BitVec tv = v;
            while (true) {
                const int p = tv.top_bit();
                if (p < 0) break;
                auto it = measured_piv.find(p);
                if (it == measured_piv.end()) {
                    measured_piv[p] = v;
                    sched[k].push_back(from_sp(uncat_hermitian(v, n, nw)));
                    break;
                }
                tv.xor_with(it->second);
            }
        }
    }
    return sched;
}

std::vector<std::vector<ReadoutOnlyPauli>> precompute_q_perp_prog(const PostGFProgram& prog) {
    const int n = prog.n;
    const int nw = static_cast<int>(words_for_bits(n));
    const int L = static_cast<int>(prog.events.size());
    std::vector<BitVec> units;
    units.reserve(2 * n);
    for (int i = 0; i < 2 * n; ++i) {
        BitVec u(words_for_bits(2 * n)); u.set(i);
        units.push_back(std::move(u));
    }
    const std::vector<BitVec> O_vecs = {cat_sp(to_sp(prog.O, nw), n)};
    std::vector<std::vector<BitVec>> raw(L + 1);
    raw[L] = commuting_subspace_bv(units, O_vecs, n);
    for (int k = L - 1; k >= 0; --k) {
        raw[k] = commuting_subspace_bv(raw[k + 1], event_constraint_vecs(prog.events[k], n, nw), n);
    }
    std::vector<std::vector<ReadoutOnlyPauli>> out(L + 1);
    for (int k = 0; k <= L; ++k) {
        out[k].reserve(raw[k].size());
        for (const auto& v : raw[k]) out[k].push_back(from_sp(uncat_hermitian(v, n, nw)));
    }
    return out;
}

bool find_retiring_op_pg(const PostGFHybridFrame& fr,
                         const std::vector<ReadoutOnlyPauli>& qp_k,
                         SP& out_op) {
    if (fr.magic_wires.empty() || qp_k.empty()) return false;
    const int d = static_cast<int>(qp_k.size());
    std::vector<SP> pulled(d);
    for (int i = 0; i < d; ++i) pulled[i] = fr.eval_phys(to_sp(qp_k[i], fr.nw));

    std::map<int, BitVec> rows_map;
    const size_t dw = words_for_bits(d);
    for (int i = 0; i < d; ++i) {
        for (int w : fr.stab_wires) {
            if (pulled[i].x.get(w)) {
                auto& row = rows_map[w];
                if (row.nw == 0) row = BitVec(dw);
                row.set(i);
            }
        }
    }
    std::vector<BitVec> rows;
    rows.reserve(rows_map.size());
    for (auto& kv : rows_map) rows.push_back(std::move(kv.second));
    auto ns = nullspace_bv(rows, d);
    if (ns.empty()) return false;

    BitVec stab_mask(fr.nw);
    for (int w : fr.stab_wires) stab_mask.set(w);
    const int data_nw = static_cast<int>(words_for_bits(std::max(1, fr.n_data)));

    for (const auto& mask : ns) {
        BitVec mx(fr.nw), mz(fr.nw);
        const auto idxs = mask.set_bits();
        for (int i : idxs) {
            mx.xor_with(pulled[i].x);
            mz.xor_with(pulled[i].z);
        }
        bool any_m = false;
        for (size_t w = 0; w < static_cast<size_t>(fr.nw); ++w) {
            if (((mx[w] | mz[w]) & ~stab_mask[w]) != 0ULL) { any_m = true; break; }
        }
        if (!any_m) continue;
        SP op = make_sp(data_nw);
        for (int i : idxs) {
            const SP qi = to_sp(qp_k[i], data_nw);
            op.x.xor_with(qi.x);
            op.z.xor_with(qi.z);
        }
        op.r = xz_overlap(op) & 3;
        out_op = std::move(op);
        return true;
    }
    return false;
}

int retire_adaptive_pg(PostGFHybridFrame& fr,
                       const std::vector<ReadoutOnlyPauli>& qp_k,
                       std::mt19937_64* rng) {
    int retired = 0;
    const int limit = static_cast<int>(qp_k.size()) + 4;
    SP op;
    while (!fr.magic_wires.empty() && retired < limit) {
        if (!find_retiring_op_pg(fr, qp_k, op)) break;
        auto [_, kind] = fr.measure_data(op, -1, rng);
        (void)_;
        if (kind != 2) throw std::logic_error("readout_only_m1: expected quantum retirement");
        ++retired;
    }
    return retired;
}

std::vector<std::pair<int, int>> pairs_from_classes(const std::vector<std::vector<int>>& classes) {
    std::vector<std::pair<int, int>> out;
    for (const auto& cls : classes) {
        std::vector<int> sc = cls;
        std::sort(sc.begin(), sc.end());
        for (size_t i = 0; i + 1 < sc.size(); i += 2) out.emplace_back(sc[i], sc[i + 1]);
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool events_commute(const ReadoutOnlyEvent& a, const ReadoutOnlyEvent& b, int nw) {
    auto p_of = [&](const ReadoutOnlyEvent& e) {
        std::vector<SP> v = {to_sp(e.p1, nw)};
        if (e.kind == ReadoutOnlyEvent::Kind::AuxMeas) v.push_back(to_sp(e.p2, nw));
        return v;
    };
    const auto pa = p_of(a), pb = p_of(b);
    for (const auto& x : pa) for (const auto& y : pb) if (symp(x, y)) return false;
    return true;
}

void compress_pair_spans_prog(const PostGFProgram& prog,
                              const std::vector<int>& discards,
                              const std::vector<std::pair<int, int>>& pairs,
                              int max_passes,
                              PostGFProgram& out_prog,
                              std::vector<int>& out_discards,
                              std::vector<std::pair<int, int>>& out_pairs) {
    const int nw = static_cast<int>(words_for_bits(std::max(1, prog.n)));
    auto events = prog.events;
    const int L = static_cast<int>(events.size());
    std::vector<int> orig_magic_id(L, -1);
    std::vector<int> u_pos;
    int u = 0;
    for (int i = 0; i < L; ++i) {
        if (events[i].kind == ReadoutOnlyEvent::Kind::Magic) {
            orig_magic_id[i] = u++;
            u_pos.push_back(i);
        }
    }
    const int t = u;
    std::vector<std::pair<int, int>> pair_ev;
    for (const auto& [i, j] : pairs) {
        pair_ev.emplace_back(u_pos[std::min(i, j)], u_pos[std::max(i, j)]);
    }
    std::vector<uint8_t> disc_ev(L, 0);
    for (int d : discards) disc_ev[u_pos[d]] = 1;

    auto total_span = [&]() {
        int s = 0;
        for (const auto& [a, b] : pair_ev) s += (b - a);
        return s;
    };
    auto swap_ev = [&](int pos) {
        std::swap(events[pos], events[pos + 1]);
        std::swap(orig_magic_id[pos], orig_magic_id[pos + 1]);
        std::swap(disc_ev[pos], disc_ev[pos + 1]);
        for (auto& [a, b] : pair_ev) {
            int na = (a == pos) ? (pos + 1) : ((a == pos + 1) ? pos : a);
            int nb = (b == pos) ? (pos + 1) : ((b == pos + 1) ? pos : b);
            if (na > nb) std::swap(na, nb);
            a = na; b = nb;
        }
    };

    for (int pass = 0; pass < max_passes; ++pass) {
        bool improved = false;
        std::vector<size_t> order(pair_ev.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) {
            return (pair_ev[x].second - pair_ev[x].first) < (pair_ev[y].second - pair_ev[y].first);
        });
        for (size_t p_idx : order) {
            while (true) {
                const auto [a, b] = pair_ev[p_idx];
                if (b <= a + 1 || !events_commute(events[b - 1], events[b], nw)) break;
                const int sb = total_span();
                swap_ev(b - 1);
                const int sa = total_span();
                if (sa <= sb) {
                    if (sa < sb) improved = true;
                } else {
                    swap_ev(b - 1);
                    break;
                }
            }
            while (true) {
                const auto [a, b] = pair_ev[p_idx];
                if (b <= a + 1 || !events_commute(events[a], events[a + 1], nw)) break;
                const int sb = total_span();
                swap_ev(a);
                const int sa = total_span();
                if (sa <= sb) {
                    if (sa < sb) improved = true;
                } else {
                    swap_ev(a);
                    break;
                }
            }
        }
        if (!improved) break;
    }

    std::vector<int> old_to_new(t, -1);
    int new_u = 0;
    for (int i = 0; i < L; ++i) {
        if (events[i].kind == ReadoutOnlyEvent::Kind::Magic) {
            old_to_new[orig_magic_id[i]] = new_u++;
        }
    }
    out_prog = prog;
    out_prog.events = std::move(events);
    out_discards.clear();
    for (int i = 0; i < L; ++i) if (disc_ev[i]) out_discards.push_back(old_to_new[orig_magic_id[i]]);
    std::sort(out_discards.begin(), out_discards.end());
    out_pairs.clear();
    for (const auto& [a, b] : pair_ev) {
        int na = old_to_new[orig_magic_id[a]];
        int nb = old_to_new[orig_magic_id[b]];
        if (na > nb) std::swap(na, nb);
        out_pairs.emplace_back(na, nb);
    }
    std::sort(out_pairs.begin(), out_pairs.end());
}

struct ShotOut {
    int outcome = 0;
    int peak_live = 0;
    int w_sim = 0;
    int w_phys_held = 0;
};

ShotOut run_post_gf_shot(const PostGFProgram& prog,
                         const std::vector<int>& discards,
                         const std::vector<std::pair<int, int>>& pairs,
                         bool adaptive_early,
                         const std::vector<std::vector<ReadoutOnlyPauli>>* early_cache,
                         const std::vector<std::vector<ReadoutOnlyPauli>>* q_perp_cache,
                         bool upfront_bell,
                         bool stab_only,
                         uint64_t a_bits,
                         const std::vector<int>* bell_y,
                         std::mt19937_64* rng,
                         int width_controls = -1,
                         bool include_fresh = true) {
    const int nw = static_cast<int>(words_for_bits(std::max(1, prog.n)));
    const int t = prog.magic_out;
    std::vector<uint8_t> disc_set(t, 0);
    for (int d : discards) disc_set[d] = 1;
    std::vector<int> pair_first(t, -1), pair_second(t, -1), pair_partner(t, -1);
    for (size_t p_idx = 0; p_idx < pairs.size(); ++p_idx) {
        const int i = std::min(pairs[p_idx].first, pairs[p_idx].second);
        const int j = std::max(pairs[p_idx].first, pairs[p_idx].second);
        pair_first[i] = static_cast<int>(p_idx);
        pair_partner[i] = j;
        pair_second[j] = static_cast<int>(p_idx);
    }

    PostGFHybridFrame fr(prog.n, stab_only);
    if (width_controls >= 0 && !stab_only) throw std::logic_error("structural replay only");
    fr.width_controls = width_controls;
    fr.include_fresh = include_fresh;
    std::vector<std::pair<int, int>> bell_wires(pairs.size(), {-1, -1});
    int open_bell_held = 0;
    int phys_held_peak = 0;
    auto rec_phys = [&](int extra) {
        const int cur = static_cast<int>(fr.magic_wires.size()) + open_bell_held + extra;
        if (cur > phys_held_peak) phys_held_peak = cur;
    };

    if (upfront_bell) {
        for (size_t p_idx = 0; p_idx < pairs.size(); ++p_idx) {
            const int i = pairs[p_idx].first, j = pairs[p_idx].second;
            const int b = (i < 64 && j < 64) ? (((a_bits >> i) & 1ULL) ^ ((a_bits >> j) & 1ULL)) : 0;
            const int y = bell_y ? (*bell_y)[p_idx] : (rng ? static_cast<int>((*rng)() & 1ULL) : 0);
            bell_wires[p_idx] = fr.add_bell_pair(b, y);
        }
    }

    int u = 0;
    for (size_t step = 0; step < prog.events.size(); ++step) {
        if (adaptive_early && q_perp_cache) {
            retire_adaptive_pg(fr, (*q_perp_cache)[step], rng);
            rec_phys(0);
        } else if (!adaptive_early && early_cache) {
            for (const auto& op : (*early_cache)[step]) {
                fr.measure_data(to_sp(op, nw), -1, rng);
                rec_phys(0);
            }
        }
        const auto& ev = prog.events[step];
        if (ev.kind == ReadoutOnlyEvent::Kind::AuxMeas) {
            fr.apply_aux_meas(to_sp(ev.p1, nw), to_sp(ev.p2, nw), ev.s_pow, rng);
            rec_phys(0);
        } else {
            const SP R_u = to_sp(ev.p1, nw);
            if (disc_set[u]) {
                fr.measure_data(R_u, -1, rng);
                rec_phys(0);
            } else if (pair_first[u] >= 0) {
                const int p_idx = pair_first[u];
                if (!upfront_bell) {
                    const int j = pair_partner[u];
                    const int b = (u < 64 && j < 64) ? (((a_bits >> u) & 1ULL) ^ ((a_bits >> j) & 1ULL)) : 0;
                    const int y = bell_y ? (*bell_y)[p_idx] : (rng ? static_cast<int>((*rng)() & 1ULL) : 0);
                    bell_wires[p_idx] = fr.add_bell_pair(b, y);
                }
                fr.inject_bell_wire(R_u, bell_wires[p_idx].first, rng);
                if (!upfront_bell) ++open_bell_held;
                rec_phys(0);
            } else if (pair_second[u] >= 0) {
                const int p_idx = pair_second[u];
                fr.inject_bell_wire(R_u, bell_wires[p_idx].second, rng);
                if (!upfront_bell) --open_bell_held;
                rec_phys(0);
            } else {
                const int ab = (u < 64) ? static_cast<int>((a_bits >> u) & 1ULL) : 0;
                rec_phys(1);
                fr.inject_magic(R_u, ab, rng);
                rec_phys(0);
            }
            ++u;
        }
    }
    const size_t L = prog.events.size();
    if (adaptive_early && q_perp_cache) {
        retire_adaptive_pg(fr, (*q_perp_cache)[L], rng);
        rec_phys(0);
    } else if (!adaptive_early && early_cache) {
        for (const auto& op : (*early_cache)[L]) {
            fr.measure_data(to_sp(op, nw), -1, rng);
            rec_phys(0);
        }
    }
    const int o = fr.measure_data(to_sp(prog.O, nw), -1, rng).first;
    const int w_sim = std::max(pairs.empty() ? 0 : 2, fr.peak_live);
    return {o, fr.peak_live, w_sim, phys_held_peak};
}

struct WidthEval {
    int t_res = 0;
    int w_sim = 0;
    int w_phys_held = 0;
    double w_sim_mean = 0.0;
};

// Conservative upper bound for a fixed JIT plan's simulated peak.
// Controls: 3*p (Bell axis + both pair injection corrections) + u (fresh
// injection corrections when include_fresh=true) + a (odd aux corrections).
int bound_jit(const PostGFProgram& prog, const std::vector<int>& disc,
              const std::vector<std::pair<int, int>>& pairs,
              const std::vector<std::vector<ReadoutOnlyPauli>>& qp,
              bool include_fresh = true, int limit = 8) {
    const int p = static_cast<int>(pairs.size());
    const int residual = prog.magic_out - static_cast<int>(disc.size()) - 2 * p;
    int best = p ? 2 : 0;
    if (residual <= best) return best;
    int bits = 3 * p + (include_fresh ? residual : 0);
    for (const auto& ev : prog.events) {
        if (ev.kind == ReadoutOnlyEvent::Kind::AuxMeas) bits += (ev.s_pow & 1);
    }
    if (bits > limit || bits > 20) return residual;
    std::vector<int> y(p);
    for (int word = 0; word < (1 << bits); ++word) {
        for (int k = 0; k < p; ++k) y[k] = (word >> k) & 1;
        const auto trial = run_post_gf_shot(prog, disc, pairs, true, nullptr, &qp, false,
                                            true, 0ULL, &y, nullptr, word >> p, include_fresh);
        best = std::max(best, trial.w_sim);
        if (best == residual) break;
    }
    return best;
}

WidthEval eval_jit_width(const PostGFProgram& prog,
                         const std::vector<int>& discards,
                         const std::vector<std::pair<int, int>>& pairs,
                         const std::vector<std::vector<ReadoutOnlyPauli>>& q_perp,
                         int branch_samples,
                         unsigned seed) {
    WidthEval out;
    const int t = prog.magic_out;
    out.t_res = t - static_cast<int>(discards.size()) - 2 * static_cast<int>(pairs.size());
    if (out.t_res == 0) {
        out.w_sim = pairs.empty() ? 0 : 2;
        out.w_sim_mean = static_cast<double>(out.w_sim);
        if (!pairs.empty()) {
            std::vector<int> u_pos;
            for (int i = 0; i < static_cast<int>(prog.events.size()); ++i) {
                if (prog.events[i].kind == ReadoutOnlyEvent::Kind::Magic) u_pos.push_back(i);
            }
            std::vector<std::pair<int, int>> marks;
            for (const auto& [a, b] : pairs) {
                marks.emplace_back(u_pos[std::min(a, b)], 1);
                marks.emplace_back(u_pos[std::max(a, b)], -1);
            }
            std::sort(marks.begin(), marks.end(), [](const auto& x, const auto& y) {
                if (x.first != y.first) return x.first < y.first;
                return x.second > y.second;
            });
            int cur = 0, mx = 0;
            for (const auto& [_, d] : marks) { cur += d; if (cur > mx) mx = cur; }
            out.w_phys_held = mx;
        }
        return out;
    }

    const int p_count = static_cast<int>(pairs.size());
    const bool enum_y = (p_count <= 3 && prog.n_aux == 0);
    const int n_runs = enum_y ? (1 << p_count) : std::max(1, branch_samples);
    std::mt19937_64 y_rng(seed);
    int w_max = 0, wh_max = 0;
    double sum_w = 0.0;
    for (int idx = 0; idx < n_runs; ++idx) {
        std::vector<int> y_vec(p_count, 0);
        for (int k = 0; k < p_count; ++k) {
            y_vec[k] = enum_y ? ((idx >> k) & 1) : static_cast<int>(y_rng() & 1ULL);
        }
        std::mt19937_64 srng(static_cast<uint64_t>(seed) + 1000ULL + idx);
        const auto s = run_post_gf_shot(prog, discards, pairs, true, nullptr, &q_perp,
                                        false, true, 0ULL, &y_vec, &srng);
        w_max = std::max(w_max, s.w_sim);
        wh_max = std::max(wh_max, s.w_phys_held);
        sum_w += static_cast<double>(s.w_sim);
    }
    out.w_sim = w_max;
    out.w_phys_held = wh_max;
    out.w_sim_mean = sum_w / static_cast<double>(n_runs);
    return out;
}

// ===========================================================================
// 10. Exact dyadic mix1/mix2 plan construction & zero-overhead sampling
// ===========================================================================
ReadoutOnlyMixPlan build_mix_plan_from_fourier(const SparseFourier& sf,
                                               bool& out_c1_le_1,
                                               bool& out_c2_le_1,
                                               double& out_c1,
                                               double& out_c2) {
    ReadoutOnlyMixPlan plan;
    if (sf.status == "FAIR_COIN" || sf.coeffs.empty()) {
        out_c1 = 0.0; out_c2 = 0.0;
        out_c1_le_1 = true; out_c2_le_1 = true;
        plan.kind = ReadoutOnlyMixPlan::Kind::Fair;
        plan.fair_prob_approx = 1.0;
        return plan;
    }

    BigInt c1_sum;
    int max_half = 0;
    for (const auto& [sm, w] : sf.coeffs) {
        c1_sum += w.abs();
        const int half = sm.popcount() >> 1;
        if (half > max_half) max_half = half;
    }
    const int c2_exp = sf.aux_pow2 + max_half;
    BigInt c2_sum;
    for (const auto& [sm, w] : sf.coeffs) {
        const int shift = max_half - (sm.popcount() >> 1);
        c2_sum += w.abs().shl(shift);
    }
    const BigInt one_c1 = BigInt::pow2(sf.aux_pow2);
    const BigInt one_c2 = BigInt::pow2(c2_exp);
    out_c1 = c1_sum.to_double_ldexp(-sf.aux_pow2);
    out_c2 = c2_sum.to_double_ldexp(-c2_exp);
    out_c1_le_1 = (c1_sum <= one_c1);
    out_c2_le_1 = (c2_sum <= one_c2);

    if (!out_c1_le_1 && !out_c2_le_1) return plan;

    std::vector<std::pair<BitVec, BigInt>> sorted_terms(sf.coeffs.begin(), sf.coeffs.end());
    std::sort(sorted_terms.begin(), sorted_terms.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    if (out_c1_le_1) {
        plan.kind = ReadoutOnlyMixPlan::Kind::Mix1;
        for (const auto& [sm, w] : sorted_terms) {
            ReadoutOnlyMixTerm term;
            term.ports = sm.set_bits();
            term.sign = w.neg ? 1 : 0;
            const BigInt aw = w.abs();
            term.prob_num_hex = aw.to_hex();
            term.prob_exp2 = sf.aux_pow2;
            term.prob_approx = aw.to_double_ldexp(-sf.aux_pow2);
            plan.terms.push_back(std::move(term));
        }
        const BigInt rem = BigInt::sub(one_c1, c1_sum);
        plan.fair_num_hex = rem.to_hex();
        plan.fair_exp2 = sf.aux_pow2;
        plan.fair_prob_approx = rem.to_double_ldexp(-sf.aux_pow2);
    } else {
        plan.kind = ReadoutOnlyMixPlan::Kind::Mix2;
        for (const auto& [sm, w] : sorted_terms) {
            ReadoutOnlyMixTerm term;
            term.ports = sm.set_bits();
            for (size_t i = 0; i + 1 < term.ports.size(); i += 2) {
                term.pairs.emplace_back(term.ports[i], term.ports[i + 1]);
            }
            if (term.ports.size() & 1) term.single = term.ports.back();
            term.sign = w.neg ? 1 : 0;
            const int pe = sf.aux_pow2 + static_cast<int>(term.ports.size() >> 1);
            const BigInt aw = w.abs();
            term.prob_num_hex = aw.to_hex();
            term.prob_exp2 = pe;
            term.prob_approx = aw.to_double_ldexp(-pe);
            plan.terms.push_back(std::move(term));
        }
        const BigInt rem = BigInt::sub(one_c2, c2_sum);
        plan.fair_num_hex = rem.to_hex();
        plan.fair_exp2 = c2_exp;
        plan.fair_prob_approx = rem.to_double_ldexp(-c2_exp);
    }
    return plan;
}

// ===========================================================================
// 10b. Exact Dyadic arithmetic, greedy block_mix2 (SWITCH + TRI), adapt_block2
// ===========================================================================
struct Dyadic {
    BigInt num;
    int exp2 = 0; // value = num * 2^{-exp2}; canonical: zero -> exp2=0, else num odd

    void normalize() {
        if (num.is_zero()) {
            exp2 = 0;
            return;
        }
        const int tz = num.ctz();
        if (tz > 0) {
            num = num.shr(tz);
            exp2 -= tz;
        }
    }

    static Dyadic zero() { return Dyadic{}; }
    static Dyadic from_bigint(BigInt v, int e) {
        Dyadic d;
        d.num = std::move(v);
        d.exp2 = e;
        d.normalize();
        return d;
    }
    static Dyadic from_i64(int64_t v, int e = 0) {
        return from_bigint(BigInt::from_i64(v), e);
    }

    bool is_zero() const { return num.is_zero(); }
    bool is_neg() const { return num.neg; }
    Dyadic abs() const {
        Dyadic d = *this;
        d.num.neg = false;
        return d;
    }
    Dyadic negated() const {
        Dyadic d = *this;
        if (!d.num.is_zero()) d.num.neg = !d.num.neg;
        return d;
    }
    Dyadic div_pow2(int k) const {
        if (is_zero()) return *this;
        Dyadic d = *this;
        d.exp2 += k;
        return d;
    }
    Dyadic mul_pow2(int k) const {
        if (is_zero()) return *this;
        Dyadic d = *this;
        d.exp2 -= k;
        return d;
    }
    static Dyadic add(const Dyadic& a, const Dyadic& b) {
        if (a.is_zero()) return b;
        if (b.is_zero()) return a;
        const int e = std::max(a.exp2, b.exp2);
        BigInt s = a.num.shl(e - a.exp2);
        s += b.num.shl(e - b.exp2);
        return from_bigint(std::move(s), e);
    }
    static Dyadic sub(const Dyadic& a, const Dyadic& b) {
        if (b.is_zero()) return a;
        if (a.is_zero()) return b.negated();
        const int e = std::max(a.exp2, b.exp2);
        BigInt s = a.num.shl(e - a.exp2);
        s -= b.num.shl(e - b.exp2);
        return from_bigint(std::move(s), e);
    }
    static int cmp_abs(const Dyadic& a, const Dyadic& b) {
        if (a.is_zero() && b.is_zero()) return 0;
        if (a.is_zero()) return -1;
        if (b.is_zero()) return 1;
        const int e = std::max(a.exp2, b.exp2);
        return BigInt::cmp_abs(a.num.shl(e - a.exp2), b.num.shl(e - b.exp2));
    }
    static int cmp(const Dyadic& a, const Dyadic& b) {
        if (a.is_zero() && b.is_zero()) return 0;
        if (a.is_zero()) return b.is_neg() ? 1 : -1;
        if (b.is_zero()) return a.is_neg() ? -1 : 1;
        if (a.is_neg() != b.is_neg()) return a.is_neg() ? -1 : 1;
        const int c = cmp_abs(a, b);
        return a.is_neg() ? -c : c;
    }
    bool le_one() const {
        if (is_zero() || is_neg()) return true;
        if (exp2 <= 0) {
            return num.shl(-exp2) <= BigInt::from_i64(1);
        }
        return num <= BigInt::pow2(exp2);
    }
    double to_double() const { return num.to_double_ldexp(-exp2); }
};

inline bool bv_is_subset(const BitVec& a, const BitVec& b) {
    const size_t nw = a.nw;
    for (size_t i = 0; i < nw; ++i) {
        if ((a[i] & b[i]) != a[i]) return false;
    }
    return true;
}

inline BitVec bv_or(const BitVec& a, const BitVec& b) {
    BitVec r(a.nw);
    for (size_t i = 0; i < a.nw; ++i) r[i] = a[i] | b[i];
    return r;
}

inline int delta_odd(int a, int b) {
    return ((a & 1) && (b & 1)) ? 1 : 0;
}

struct BlockTerm {
    BitVec mask;
    int sgn = 1;  // +1 or -1
    int exp2 = 0; // magnitude = 2^{-exp2}
};

struct BlockCand {
    ReadoutOnlyBlockItem::Kind kind = ReadoutOnlyBlockItem::Kind::Mono;
    BitVec B;
    BitVec A;
    BitVec S1;
    BitVec S2;
    int tri_i = -1;
    int tri_j = -1;
    int sgn1 = 1;
    int sgn2 = 1;
    int sgn3 = 1;
    std::vector<BlockTerm> terms; // sorted by mask
};

BlockCand make_switch_cand(const BitVec& B, BitVec S1, BitVec S2, int s1, int s2) {
    if (S2 < S1) {
        std::swap(S1, S2);
        std::swap(s1, s2);
    }
    s1 = s1 >= 0 ? 1 : -1;
    s2 = s2 >= 0 ? 1 : -1;
    const int nb = B.popcount();
    const int d1 = delta_odd(nb, S1.popcount());
    const int d2 = delta_odd(nb, S2.popcount());
    BlockCand c;
    c.kind = ReadoutOnlyBlockItem::Kind::Switch;
    c.B = B;
    c.S1 = S1;
    c.S2 = S2;
    c.sgn1 = s1;
    c.sgn2 = s2;
    c.terms = {
        {S1, s1, 1},
        {S2, s2, 1},
        {bv_or(S1, B), s1, 1 + d1},
        {bv_or(S2, B), -s2, 1 + d2},
    };
    std::sort(c.terms.begin(), c.terms.end(), [](const BlockTerm& x, const BlockTerm& y) {
        return x.mask < y.mask;
    });
    return c;
}

BlockCand make_tri_cand(const BitVec& A, int i, int j, const BitVec& B, int s1, int s2, int s3) {
    if (j < i) {
        std::swap(i, j);
        std::swap(s1, s2);
    }
    s1 = s1 >= 0 ? 1 : -1;
    s2 = s2 >= 0 ? 1 : -1;
    s3 = s3 >= 0 ? 1 : -1;
    BitVec mi = A; mi.set(i);
    BitVec mj = A; mj.set(j);
    BitVec m3 = bv_or(A, B); m3.set(i); m3.set(j);
    BlockCand c;
    c.kind = ReadoutOnlyBlockItem::Kind::Tri;
    c.A = A;
    c.B = B;
    c.tri_i = i;
    c.tri_j = j;
    c.sgn1 = s1;
    c.sgn2 = s2;
    c.sgn3 = s3;
    c.terms = {
        {mi, s1, 1},
        {mj, s2, 1},
        {m3, s3, 2},
    };
    std::sort(c.terms.begin(), c.terms.end(), [](const BlockTerm& x, const BlockTerm& y) {
        return x.mask < y.mask;
    });
    return c;
}

struct BlockCandKey {
    int kind = 0;
    std::vector<std::tuple<BitVec, int, int>> terms;
    bool operator==(const BlockCandKey& o) const {
        return kind == o.kind && terms == o.terms;
    }
};

struct BlockCandKeyHash {
    size_t operator()(const BlockCandKey& k) const {
        size_t h = BitVec::splitmix64(static_cast<uint64_t>(k.kind) * 0x9e3779b97f4a7c15ULL);
        for (const auto& [m, s, e] : k.terms) {
            h = BitVec::splitmix64(h ^ m.hash() ^ (static_cast<uint64_t>(s + 2) << 16) ^
                                   (static_cast<uint64_t>(e) << 24));
        }
        return h;
    }
};

BlockCandKey cand_canon_key(const BlockCand& c) {
    BlockCandKey k;
    k.kind = static_cast<int>(c.kind);
    const int flip = (!c.terms.empty() && c.terms[0].sgn < 0) ? -1 : 1;
    k.terms.reserve(c.terms.size());
    for (const auto& t : c.terms) {
        k.terms.emplace_back(t.mask, t.sgn * flip, t.exp2);
    }
    return k;
}

double marginal_gain_dir(const BlockCand& c,
                         const std::unordered_map<BitVec, Dyadic, BitVecHash>& w,
                         int dir) {
    double dot = 0.0;
    for (const auto& t : c.terms) {
        const double mag = std::ldexp(1.0, -t.exp2);
        auto it = w.find(t.mask);
        if (it == w.end() || it->second.is_zero()) {
            dot -= mag;
        } else {
            const int w_sgn = it->second.is_neg() ? -1 : 1;
            dot += (w_sgn == t.sgn * dir) ? mag : -mag;
        }
    }
    return dot - 1.0;
}

std::pair<Dyadic, Dyadic> best_1d_step_dyadic(
    const std::unordered_map<BitVec, Dyadic, BitVecHash>& w,
    const BlockCand& c) {
    Dyadic base_cost = Dyadic::zero();
    std::vector<Dyadic> w_vals;
    w_vals.reserve(c.terms.size());
    for (const auto& t : c.terms) {
        auto it = w.find(t.mask);
        const Dyadic wm = (it != w.end()) ? it->second : Dyadic::zero();
        w_vals.push_back(wm);
        base_cost = Dyadic::add(base_cost, wm.abs());
    }
    std::vector<Dyadic> bps;
    bps.reserve(c.terms.size());
    for (size_t idx = 0; idx < c.terms.size(); ++idx) {
        if (w_vals[idx].is_zero()) continue;
        Dyadic a = w_vals[idx].mul_pow2(c.terms[idx].exp2);
        if (c.terms[idx].sgn < 0) a = a.negated();
        if (!a.is_zero()) bps.push_back(std::move(a));
    }
    Dyadic best_a = Dyadic::zero();
    Dyadic best_save = Dyadic::zero();
    for (size_t bi = 0; bi < bps.size(); ++bi) {
        const Dyadic& a = bps[bi];
        bool dup = false;
        for (size_t bj = 0; bj < bi; ++bj) {
            if (Dyadic::cmp(a, bps[bj]) == 0) { dup = true; break; }
        }
        if (dup) continue;
        Dyadic new_cost = a.abs();
        for (size_t idx = 0; idx < c.terms.size(); ++idx) {
            Dyadic av = a.div_pow2(c.terms[idx].exp2);
            if (c.terms[idx].sgn < 0) av = av.negated();
            new_cost = Dyadic::add(new_cost, Dyadic::sub(w_vals[idx], av).abs());
        }
        const Dyadic save = Dyadic::sub(base_cost, new_cost);
        if (Dyadic::cmp(save, best_save) > 0) {
            best_save = save;
            best_a = a;
        }
    }
    return {best_a, best_save};
}

std::vector<BlockCand> generate_switch_candidates(
    const std::unordered_map<BitVec, Dyadic, BitVecHash>& w,
    int max_cands) {
    std::vector<BitVec> supp_list;
    supp_list.reserve(w.size());
    for (const auto& [m, v] : w) {
        if (!v.is_zero()) supp_list.push_back(m);
    }
    if (supp_list.size() < 2 || max_cands <= 0) return {};
    std::sort(supp_list.begin(), supp_list.end());
    const size_t n_s = supp_list.size();
    const int max_b_weight = (n_s <= 400) ? 999 : 3;

    std::unordered_map<BitVec, std::vector<BitVec>, BitVecHash> buckets;
    if (n_s > 450) {
        std::vector<BitVec> by_mag = supp_list;
        std::sort(by_mag.begin(), by_mag.end(), [&](const BitVec& a, const BitVec& b) {
            return Dyadic::cmp_abs(w.at(a), w.at(b)) > 0;
        });
        const size_t top_n = std::min<size_t>(350, by_mag.size());
        std::vector<BitVec> top_list(by_mag.begin(), by_mag.begin() + static_cast<ptrdiff_t>(top_n));
        std::unordered_set<BitVec, BitVecHash> scan_set(top_list.begin(), top_list.end());
        std::sort(top_list.begin(), top_list.end());
        for (size_t i = 0; i < top_list.size(); ++i) {
            for (size_t j = i + 1; j < top_list.size(); ++j) {
                if (bv_is_subset(top_list[i], top_list[j])) {
                    buckets[BitVec::bit_xor(top_list[j], top_list[i])].push_back(top_list[i]);
                } else if (bv_is_subset(top_list[j], top_list[i])) {
                    buckets[BitVec::bit_xor(top_list[i], top_list[j])].push_back(top_list[j]);
                }
            }
        }
        // Also scan all |B| == 1 pairs across the full support.
        const size_t nw = supp_list[0].nw;
        for (const auto& m : supp_list) {
            for (int p : m.set_bits()) {
                BitVec sub = m;
                sub.flip(p);
                auto it = w.find(sub);
                if (it != w.end() && !it->second.is_zero() && !scan_set.count(sub)) {
                    BitVec b1(nw);
                    b1.set(p);
                    buckets[b1].push_back(sub);
                }
            }
        }
    } else {
        for (size_t i = 0; i < n_s; ++i) {
            for (size_t j = i + 1; j < n_s; ++j) {
                if (bv_is_subset(supp_list[i], supp_list[j])) {
                    BitVec B = BitVec::bit_xor(supp_list[j], supp_list[i]);
                    if (B.popcount() <= max_b_weight) buckets[B].push_back(supp_list[i]);
                } else if (bv_is_subset(supp_list[j], supp_list[i])) {
                    BitVec B = BitVec::bit_xor(supp_list[i], supp_list[j]);
                    if (B.popcount() <= max_b_weight) buckets[B].push_back(supp_list[j]);
                }
            }
        }
    }

    std::vector<std::pair<BitVec, std::vector<BitVec>>> b_sorted(buckets.begin(), buckets.end());
    std::sort(b_sorted.begin(), b_sorted.end(), [](const auto& a, const auto& b) {
        if (a.second.size() != b.second.size()) return a.second.size() > b.second.size();
        return a.first < b.first;
    });

    std::vector<BlockCand> out;
    std::unordered_set<BlockCandKey, BlockCandKeyHash> seen;
    constexpr size_t kMaxPairsBucket = 80;
    for (auto& [B_sb, bases] : b_sorted) {
        const BitVec& B = B_sb;
        std::sort(bases.begin(), bases.end());
        bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
        if (bases.size() > kMaxPairsBucket) {
            std::sort(bases.begin(), bases.end(), [&](const BitVec& s1, const BitVec& s2) {
                const double m1 = w.at(s1).abs().to_double() + w.at(bv_or(s1, B)).abs().to_double();
                const double m2 = w.at(s2).abs().to_double() + w.at(bv_or(s2, B)).abs().to_double();
                return m1 > m2;
            });
            bases.resize(kMaxPairsBucket);
        }
        std::vector<std::pair<BitVec, int>> same_s, opp_s;
        for (const auto& s : bases) {
            auto it1 = w.find(s);
            auto it2 = w.find(bv_or(s, B));
            if (it1 == w.end() || it2 == w.end() || it1->second.is_zero() || it2->second.is_zero()) continue;
            const int sg1 = it1->second.is_neg() ? -1 : 1;
            const int sg2 = it2->second.is_neg() ? -1 : 1;
            if (sg1 == sg2) same_s.emplace_back(s, sg1);
            else opp_s.emplace_back(s, sg1);
        }
        for (const auto& [S1, s1] : same_s) {
            for (const auto& [S2, s2] : opp_s) {
                if (S1 == S2) continue;
                BlockCand cand = make_switch_cand(B, S1, S2, s1, s2);
                const double gp = marginal_gain_dir(cand, w, 1);
                const double gn = marginal_gain_dir(cand, w, -1);
                if (std::max(gp, gn) <= -0.99) continue;
                BlockCandKey ck = cand_canon_key(cand);
                if (seen.insert(ck).second) {
                    out.push_back(std::move(cand));
                    if (static_cast<int>(out.size()) >= max_cands) return out;
                }
            }
        }
    }
    return out;
}

std::vector<BlockCand> generate_tri_candidates(
    const std::unordered_map<BitVec, Dyadic, BitVecHash>& w,
    int max_cands) {
    std::vector<BitVec> supp_list;
    supp_list.reserve(w.size());
    for (const auto& [m, v] : w) {
        if (!v.is_zero()) supp_list.push_back(m);
    }
    if (supp_list.size() < 3 || max_cands <= 0) return {};
    std::sort(supp_list.begin(), supp_list.end());

    std::unordered_map<BitVec, std::vector<std::pair<int, int>>, BitVecHash> by_A;
    for (const auto& m : supp_list) {
        if ((m.popcount() & 1) == 1) {
            const int sg = w.at(m).is_neg() ? -1 : 1;
            for (int i : m.set_bits()) {
                BitVec A = m;
                A.flip(i);
                by_A[A].emplace_back(i, sg);
            }
        }
    }

    std::vector<BlockCand> out;
    std::unordered_set<BlockCandKey, BlockCandKeyHash> seen;
    for (auto& [A, items] : by_A) {
        if (items.size() < 2) continue;
        std::sort(items.begin(), items.end());
        const int a_wt = A.popcount();
        std::vector<BitVec> supers;
        for (const auto& m : supp_list) {
            if (m.popcount() >= a_wt + 2 && bv_is_subset(A, m)) supers.push_back(m);
        }
        if (supers.empty()) continue;
        for (size_t ai = 0; ai < items.size(); ++ai) {
            const int i = items[ai].first, s1 = items[ai].second;
            for (size_t bi = ai + 1; bi < items.size(); ++bi) {
                const int j = items[bi].first, s2 = items[bi].second;
                BitVec base = A;
                base.set(i);
                base.set(j);
                for (const auto& m3 : supers) {
                    if (!bv_is_subset(base, m3)) continue;
                    const BitVec B = BitVec::bit_xor(m3, base);
                    const int s3 = w.at(m3).is_neg() ? -1 : 1;
                    BlockCand cand = make_tri_cand(A, i, j, B, s1, s2, s3);
                    BlockCandKey ck = cand_canon_key(cand);
                    if (seen.insert(ck).second) {
                        out.push_back(std::move(cand));
                        if (static_cast<int>(out.size()) >= max_cands) return out;
                    }
                }
            }
        }
    }
    return out;
}

struct BlockMixResult {
    Dyadic c_block;
    bool c_le_1 = false;
    int n_switch = 0;
    int n_tri = 0;
    ReadoutOnlyMixPlan plan;
};

BlockMixResult run_greedy_block_mix2(const SparseFourier& sf, int max_cands, int max_iters) {
    BlockMixResult out;
    if (sf.status == "FAIR_COIN" || sf.coeffs.empty()) {
        out.c_block = Dyadic::zero();
        out.c_le_1 = true;
        out.plan.kind = ReadoutOnlyMixPlan::Kind::Fair;
        out.plan.fair_num_hex = "1";
        out.plan.fair_exp2 = 0;
        out.plan.fair_prob_approx = 1.0;
        return out;
    }

    std::unordered_map<BitVec, Dyadic, BitVecHash> target;
    target.reserve(sf.coeffs.size() * 2 + 1);
    for (const auto& [sm, c] : sf.coeffs) {
        if (c.is_zero()) continue;
        target[sm] = Dyadic::from_bigint(c, sf.aux_pow2 + (sm.popcount() >> 1));
    }
    auto w = target;

    std::vector<BlockCand> cands;
    {
        auto tc = generate_tri_candidates(target, std::max(1, max_cands / 2));
        cands.insert(cands.end(), std::make_move_iterator(tc.begin()), std::make_move_iterator(tc.end()));
        auto sc = generate_switch_candidates(target, max_cands);
        cands.insert(cands.end(), std::make_move_iterator(sc.begin()), std::make_move_iterator(sc.end()));
    }

    std::vector<std::pair<Dyadic, BlockCand>> chosen;
    for (int iter = 0; iter < max_iters && !w.empty(); ++iter) {
        std::vector<std::pair<double, size_t>> prom;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const double gp = marginal_gain_dir(cands[ci], w, 1);
            const double gn = marginal_gain_dir(cands[ci], w, -1);
            const double gm = std::max(gp, gn);
            if (gm > 1e-9) prom.emplace_back(gm, ci);
        }
        if (prom.empty()) break;
        std::sort(prom.begin(), prom.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        const size_t limit = std::min<size_t>(64, prom.size());
        Dyadic best_save = Dyadic::zero();
        Dyadic best_alpha = Dyadic::zero();
        size_t best_ci = 0;
        bool found = false;
        for (size_t k = 0; k < limit; ++k) {
            const size_t ci = prom[k].second;
            auto [a, sv] = best_1d_step_dyadic(w, cands[ci]);
            if (Dyadic::cmp(sv, best_save) > 0) {
                best_save = sv;
                best_alpha = a;
                best_ci = ci;
                found = true;
            }
        }
        if (!found || best_save.is_zero()) break;

        BlockCand blk = cands[best_ci];
        if (best_alpha.is_neg()) {
            best_alpha = best_alpha.negated();
            blk.sgn1 = -blk.sgn1;
            blk.sgn2 = -blk.sgn2;
            blk.sgn3 = -blk.sgn3;
            for (auto& t : blk.terms) t.sgn = -t.sgn;
        }
        for (const auto& t : blk.terms) {
            Dyadic av = best_alpha.div_pow2(t.exp2);
            if (t.sgn < 0) av = av.negated();
            auto it = w.find(t.mask);
            const Dyadic prev = (it != w.end()) ? it->second : Dyadic::zero();
            const Dyadic nv = Dyadic::sub(prev, av);
            if (nv.is_zero()) w.erase(t.mask);
            else w[t.mask] = nv;
        }
        chosen.emplace_back(std::move(best_alpha), std::move(blk));
    }

    // Absorb remaining residual into MONO items.
    std::vector<BitVec> rem_keys;
    rem_keys.reserve(w.size());
    for (const auto& [m, v] : w) {
        if (!v.is_zero()) rem_keys.push_back(m);
    }
    std::sort(rem_keys.begin(), rem_keys.end());
    for (const auto& m : rem_keys) {
        const Dyadic& v = w.at(m);
        BlockCand mono;
        mono.kind = ReadoutOnlyBlockItem::Kind::Mono;
        mono.S1 = m;
        mono.sgn1 = v.is_neg() ? -1 : 1;
        mono.terms = {{m, mono.sgn1, 0}};
        chosen.emplace_back(v.abs(), std::move(mono));
    }

    // Exact reconstruction check (zero dyadic drift).
    std::unordered_map<BitVec, Dyadic, BitVecHash> recon;
    Dyadic c_sum = Dyadic::zero();
    for (const auto& [a, blk] : chosen) {
        c_sum = Dyadic::add(c_sum, a);
        if (blk.kind == ReadoutOnlyBlockItem::Kind::Switch) ++out.n_switch;
        else if (blk.kind == ReadoutOnlyBlockItem::Kind::Tri) ++out.n_tri;
        for (const auto& t : blk.terms) {
            Dyadic av = a.div_pow2(t.exp2);
            if (t.sgn < 0) av = av.negated();
            auto it = recon.find(t.mask);
            const Dyadic prev = (it != recon.end()) ? it->second : Dyadic::zero();
            const Dyadic nv = Dyadic::add(prev, av);
            if (nv.is_zero()) recon.erase(t.mask);
            else recon[t.mask] = nv;
        }
    }
    for (const auto& [m, v] : target) {
        auto it = recon.find(m);
        if (it == recon.end() || Dyadic::cmp(it->second, v) != 0) {
            throw std::logic_error("readout_only_m1: exact block_mix2 reconstruction failed");
        }
    }
    for (const auto& [m, v] : recon) {
        if (!v.is_zero() && target.find(m) == target.end()) {
            throw std::logic_error("readout_only_m1: unexpected ghost term in block_mix2");
        }
    }

    out.c_block = c_sum;
    out.c_le_1 = c_sum.le_one();
    if (!out.c_le_1) return out;

    out.plan.kind = ReadoutOnlyMixPlan::Kind::BlockMix2;
    out.plan.block_items.reserve(chosen.size());
    for (const auto& [a, blk] : chosen) {
        ReadoutOnlyBlockItem it;
        it.kind = blk.kind;
        it.sgn1 = blk.sgn1;
        it.sgn2 = blk.sgn2;
        it.sgn3 = blk.sgn3;
        if (blk.kind == ReadoutOnlyBlockItem::Kind::Mono) {
            it.s1 = blk.S1.set_bits();
        } else if (blk.kind == ReadoutOnlyBlockItem::Kind::Switch) {
            it.b_ports = blk.B.set_bits();
            it.s1 = blk.S1.set_bits();
            it.s2 = blk.S2.set_bits();
        } else {
            it.a_ports = blk.A.set_bits();
            it.b_ports = blk.B.set_bits();
            it.tri_i = blk.tri_i;
            it.tri_j = blk.tri_j;
        }
        // Store exact non-negative dyadic probability (ensure prob_exp2 >= 0).
        if (a.exp2 >= 0) {
            it.prob_num_hex = a.num.to_hex();
            it.prob_exp2 = a.exp2;
        } else {
            it.prob_num_hex = a.num.shl(-a.exp2).to_hex();
            it.prob_exp2 = 0;
        }
        it.prob_approx = a.to_double();
        out.plan.block_items.push_back(std::move(it));
    }
    const Dyadic rem = Dyadic::sub(Dyadic::from_i64(1), c_sum);
    if (rem.exp2 >= 0) {
        out.plan.fair_num_hex = rem.num.to_hex();
        out.plan.fair_exp2 = rem.exp2;
    } else {
        out.plan.fair_num_hex = rem.num.shl(-rem.exp2).to_hex();
        out.plan.fair_exp2 = 0;
    }
    out.plan.fair_prob_approx = rem.to_double();
    return out;
}

double sf_c_mix2_double(const SparseFourier& sf) {
    if (sf.coeffs.empty()) return 0.0;
    int max_half = 0;
    for (const auto& [sm, _] : sf.coeffs) {
        max_half = std::max(max_half, sm.popcount() >> 1);
    }
    BigInt sum;
    for (const auto& [sm, w] : sf.coeffs) {
        sum += w.abs().shl(max_half - (sm.popcount() >> 1));
    }
    return sum.to_double_ldexp(-(sf.aux_pow2 + max_half));
}

std::vector<int> sf_active_ports(const SparseFourier& sf) {
    if (sf.coeffs.empty()) return {};
    BitVec u(sf.coeffs.begin()->first.nw);
    for (const auto& [sm, w] : sf.coeffs) {
        if (!w.is_zero()) u = bv_or(u, sm);
    }
    return u.set_bits();
}

void sf_bell_pair_candidates(const SparseFourier& sf,
                             const std::vector<int>& act,
                             std::vector<std::pair<int, int>>& all_in,
                             std::vector<std::pair<int, int>>& some_in) {
    all_in.clear();
    some_in.clear();
    if (sf.coeffs.empty() || act.size() < 2) return;
    std::vector<BitVec> keys;
    keys.reserve(sf.coeffs.size());
    for (const auto& [sm, w] : sf.coeffs) {
        if (!w.is_zero()) keys.push_back(sm);
    }
    if (keys.empty()) return;
    const size_t n_k = keys.size();
    const size_t sw = words_for_bits(static_cast<int>(n_k));
    BitVec all_mask(sw);
    for (size_t i = 0; i < n_k; ++i) all_mask.set(static_cast<int>(i));

    std::unordered_map<BitVec, std::vector<int>, BitVecHash> groups;
    for (int j : act) {
        BitVec sig(sw);
        for (size_t i = 0; i < n_k; ++i) {
            if (keys[i].get(j)) sig.set(static_cast<int>(i));
        }
        groups[sig].push_back(j);
    }
    for (auto& [sig, ports] : groups) {
        if (ports.size() < 2) continue;
        std::sort(ports.begin(), ports.end());
        const bool is_all = (sig == all_mask);
        for (size_t k = 0; k + 1 < ports.size(); k += 2) {
            if (is_all) all_in.emplace_back(ports[k], ports[k + 1]);
            else some_in.emplace_back(ports[k], ports[k + 1]);
        }
    }
    std::sort(all_in.begin(), all_in.end());
    std::sort(some_in.begin(), some_in.end());
}

void sf_split_p(const SparseFourier& sf, int j, SparseFourier& d0, SparseFourier& d1) {
    d0 = SparseFourier{}; d0.t = sf.t; d0.aux_pow2 = sf.aux_pow2;
    d1 = SparseFourier{}; d1.t = sf.t; d1.aux_pow2 = sf.aux_pow2;
    if (sf.coeffs.empty()) return;
    std::unordered_map<BitVec, std::pair<BigInt, BigInt>, BitVecHash> bases;
    for (const auto& [sm, w] : sf.coeffs) {
        if (w.is_zero()) continue;
        BitVec b = sm;
        const bool has_j = b.get(j);
        if (has_j) b.flip(j);
        auto& pr = bases[b];
        if (has_j) pr.second += w;
        else pr.first += w;
    }
    for (const auto& [b, pr] : bases) {
        const BigInt v0 = BigInt::add(pr.first, pr.second);
        const BigInt v1 = BigInt::sub(pr.first, pr.second);
        if (!v0.is_zero()) d0.coeffs[b] = v0;
        if (!v1.is_zero()) d1.coeffs[b] = v1;
    }
    normalize_sparse_fourier(d0);
    normalize_sparse_fourier(d1);
    d0.status = d0.coeffs.empty() ? "FAIR_COIN" : "EXACT";
    d1.status = d1.coeffs.empty() ? "FAIR_COIN" : "EXACT";
}

bool sf_split_bell(const SparseFourier& sf, int i, int j, SparseFourier& d0, SparseFourier& d1) {
    d0 = SparseFourier{}; d0.t = sf.t; d0.aux_pow2 = sf.aux_pow2 + 1;
    d1 = SparseFourier{}; d1.t = sf.t; d1.aux_pow2 = sf.aux_pow2 + 1;
    if (sf.coeffs.empty()) return true;
    bool has_neither = false;
    std::unordered_map<BitVec, std::pair<BigInt, BigInt>, BitVecHash> bases;
    for (const auto& [sm, w] : sf.coeffs) {
        if (w.is_zero()) continue;
        const bool si = sm.get(i);
        BitVec b = sm;
        b.assign_bit(i, false);
        b.assign_bit(j, false);
        auto& pr = bases[b];
        if (si) pr.second += w;
        else { has_neither = true; pr.first += w; }
    }
    if (!has_neither) {
        for (const auto& [b, pr] : bases) {
            if (!pr.second.is_zero()) d0.coeffs[b] = pr.second;
        }
        normalize_sparse_fourier(d0);
        d0.status = d0.coeffs.empty() ? "FAIR_COIN" : "EXACT";
        return true;
    }
    for (const auto& [b, pr] : bases) {
        const BigInt two_ne = pr.first.shl(1);
        const BigInt v0 = BigInt::add(two_ne, pr.second);
        const BigInt v1 = BigInt::sub(two_ne, pr.second);
        if (!v0.is_zero()) d0.coeffs[b] = v0;
        if (!v1.is_zero()) d1.coeffs[b] = v1;
    }
    normalize_sparse_fourier(d0);
    normalize_sparse_fourier(d1);
    d0.status = d0.coeffs.empty() ? "FAIR_COIN" : "EXACT";
    d1.status = d1.coeffs.empty() ? "FAIR_COIN" : "EXACT";
    return false;
}

std::shared_ptr<ReadoutOnlyAdaptNode> build_adapt_block2_rec(
    const SparseFourier& sf,
    int depth_left,
    int top_k,
    int max_cands,
    int max_iters,
    int peel_left = 16) {
    if (sf.status == "FAIR_COIN" || sf.coeffs.empty()) {
        auto nd = std::make_shared<ReadoutOnlyAdaptNode>();
        nd->kind = ReadoutOnlyAdaptNode::Kind::Fair;
        return nd;
    }
    bool c1_ok = false, c2_ok = false;
    double c1 = 0.0, c2 = 0.0;
    ReadoutOnlyMixPlan leaf = build_mix_plan_from_fourier(sf, c1_ok, c2_ok, c1, c2);
    if (c1_ok || c2_ok) {
        auto nd = std::make_shared<ReadoutOnlyAdaptNode>();
        nd->kind = (leaf.kind == ReadoutOnlyMixPlan::Kind::Mix1)
            ? ReadoutOnlyAdaptNode::Kind::Mix1
            : ReadoutOnlyAdaptNode::Kind::Mix2;
        nd->leaf_plan = std::move(leaf);
        return nd;
    }
    const BlockMixResult bmr = run_greedy_block_mix2(sf, max_cands, max_iters);
    if (bmr.c_le_1) {
        auto nd = std::make_shared<ReadoutOnlyAdaptNode>();
        nd->kind = ReadoutOnlyAdaptNode::Kind::BlockMix2;
        nd->leaf_plan = bmr.plan;
        return nd;
    }
    if (depth_left <= 0 && peel_left <= 0) return nullptr;

    const std::vector<int> act = sf_active_ports(sf);
    if (act.size() < 2) return nullptr;

    std::vector<std::pair<int, int>> all_in, some_in;
    sf_bell_pair_candidates(sf, act, all_in, some_in);

    // 1. Lossless all_in Bell-pair peeling (does not consume split depth).
    if (!all_in.empty() && peel_left > 0) {
        const auto [i, j] = all_in[0];
        SparseFourier d0, d1;
        (void)sf_split_bell(sf, i, j, d0, d1);
        auto sub = build_adapt_block2_rec(d0, depth_left, top_k, max_cands, max_iters, peel_left - 1);
        if (sub) {
            auto nd = std::make_shared<ReadoutOnlyAdaptNode>();
            nd->kind = ReadoutOnlyAdaptNode::Kind::SplitBellXor;
            nd->p0 = i;
            nd->p1 = j;
            nd->b0 = std::move(sub);
            return nd;
        }
        return nullptr;
    }
    if (depth_left <= 0) return nullptr;

    const int sub_top_k = std::max(2, top_k / 2);
    const int sub_cands = std::max(500, max_cands / 2);

    // 2. Adaptive split_bell on `some_in` pairs.
    if (!some_in.empty()) {
        struct CandB { double score; int i, j; SparseFourier d0, d1; };
        std::vector<CandB> cbs;
        cbs.reserve(some_in.size());
        for (const auto& [i, j] : some_in) {
            SparseFourier d0, d1;
            (void)sf_split_bell(sf, i, j, d0, d1);
            cbs.push_back({std::max(sf_c_mix2_double(d0), sf_c_mix2_double(d1)), i, j, std::move(d0), std::move(d1)});
        }
        std::sort(cbs.begin(), cbs.end(), [](const CandB& a, const CandB& b) { return a.score < b.score; });
        const size_t lim = std::min(static_cast<size_t>(top_k), cbs.size());
        for (size_t k = 0; k < lim; ++k) {
            auto b0 = build_adapt_block2_rec(cbs[k].d0, depth_left - 1, sub_top_k, sub_cands, max_iters, peel_left);
            if (!b0) continue;
            auto b1 = build_adapt_block2_rec(cbs[k].d1, depth_left - 1, sub_top_k, sub_cands, max_iters, peel_left);
            if (!b1) continue;
            auto nd = std::make_shared<ReadoutOnlyAdaptNode>();
            nd->kind = ReadoutOnlyAdaptNode::Kind::SplitBell;
            nd->p0 = cbs[k].i;
            nd->p1 = cbs[k].j;
            nd->b0 = std::move(b0);
            nd->b1 = std::move(b1);
            return nd;
        }
    }

    // 3. Adaptive split_p on active ports.
    {
        struct CandP { double score; int j; SparseFourier d0, d1; };
        std::vector<CandP> cps;
        cps.reserve(act.size());
        for (int j : act) {
            SparseFourier d0, d1;
            sf_split_p(sf, j, d0, d1);
            cps.push_back({std::max(sf_c_mix2_double(d0), sf_c_mix2_double(d1)), j, std::move(d0), std::move(d1)});
        }
        std::sort(cps.begin(), cps.end(), [](const CandP& a, const CandP& b) { return a.score < b.score; });
        const size_t lim = std::min(static_cast<size_t>(top_k), cps.size());
        for (size_t k = 0; k < lim; ++k) {
            auto b0 = build_adapt_block2_rec(cps[k].d0, depth_left - 1, sub_top_k, sub_cands, max_iters, peel_left);
            if (!b0) continue;
            auto b1 = build_adapt_block2_rec(cps[k].d1, depth_left - 1, sub_top_k, sub_cands, max_iters, peel_left);
            if (!b1) continue;
            auto nd = std::make_shared<ReadoutOnlyAdaptNode>();
            nd->kind = ReadoutOnlyAdaptNode::Kind::SplitP;
            nd->p0 = cps[k].j;
            nd->b0 = std::move(b0);
            nd->b1 = std::move(b1);
            return nd;
        }
    }
    return nullptr;
}

int adapt_node_max_w_sim(const ReadoutOnlyAdaptNode* nd) {
    if (!nd) return 0;
    switch (nd->kind) {
        case ReadoutOnlyAdaptNode::Kind::Fair: return 0;
        case ReadoutOnlyAdaptNode::Kind::Mix1: {
            for (const auto& tm : nd->leaf_plan.terms) {
                if (!tm.ports.empty()) return 1;
            }
            return 0;
        }
        case ReadoutOnlyAdaptNode::Kind::Mix2: {
            int ws = 0;
            for (const auto& tm : nd->leaf_plan.terms) {
                if (!tm.pairs.empty()) ws = std::max(ws, 2);
                else if (tm.single >= 0) ws = std::max(ws, 1);
            }
            return ws;
        }
        case ReadoutOnlyAdaptNode::Kind::BlockMix2: {
            int ws = 0;
            for (const auto& it : nd->leaf_plan.block_items) {
                if (it.kind == ReadoutOnlyBlockItem::Kind::Switch ||
                    it.kind == ReadoutOnlyBlockItem::Kind::Tri) ws = std::max(ws, 2);
                else if (it.s1.size() >= 2) ws = std::max(ws, 2);
                else if (it.s1.size() == 1) ws = std::max(ws, 1);
            }
            return ws;
        }
        case ReadoutOnlyAdaptNode::Kind::SplitBellXor:
            return std::max(2, adapt_node_max_w_sim(nd->b0.get()));
        case ReadoutOnlyAdaptNode::Kind::SplitBell:
            return std::max({2, adapt_node_max_w_sim(nd->b0.get()), adapt_node_max_w_sim(nd->b1.get())});
        case ReadoutOnlyAdaptNode::Kind::SplitP:
            return std::max({1, adapt_node_max_w_sim(nd->b0.get()), adapt_node_max_w_sim(nd->b1.get())});
    }
    return 0;
}

struct CompiledMixSampler {
    ReadoutOnlyMixPlan::Kind kind = ReadoutOnlyMixPlan::Kind::None;
    int max_exp = 0;
    std::vector<BigInt> cum_weights;
    std::vector<const ReadoutOnlyMixTerm*> terms;
    std::vector<const ReadoutOnlyBlockItem*> block_items;
    std::shared_ptr<CompiledMixSampler> adapt_b0;
    std::shared_ptr<CompiledMixSampler> adapt_b1;
    ReadoutOnlyAdaptNode::Kind adapt_kind = ReadoutOnlyAdaptNode::Kind::Fair;
    int adapt_p0 = -1;
    int adapt_p1 = -1;
};

CompiledMixSampler compile_mix_sampler(const ReadoutOnlyMixPlan& plan);

std::shared_ptr<CompiledMixSampler> compile_adapt_sampler(const ReadoutOnlyAdaptNode* nd) {
    auto cs = std::make_shared<CompiledMixSampler>();
    if (!nd) {
        cs->adapt_kind = ReadoutOnlyAdaptNode::Kind::Fair;
        cs->kind = ReadoutOnlyMixPlan::Kind::Fair;
        return cs;
    }
    cs->adapt_kind = nd->kind;
    cs->adapt_p0 = nd->p0;
    cs->adapt_p1 = nd->p1;
    if (nd->kind == ReadoutOnlyAdaptNode::Kind::Fair) {
        cs->kind = ReadoutOnlyMixPlan::Kind::Fair;
    } else if (nd->kind == ReadoutOnlyAdaptNode::Kind::Mix1 ||
               nd->kind == ReadoutOnlyAdaptNode::Kind::Mix2 ||
               nd->kind == ReadoutOnlyAdaptNode::Kind::BlockMix2) {
        *cs = compile_mix_sampler(nd->leaf_plan);
        cs->adapt_kind = nd->kind;
    } else if (nd->kind == ReadoutOnlyAdaptNode::Kind::SplitBellXor) {
        cs->kind = ReadoutOnlyMixPlan::Kind::AdaptBlock2;
        cs->adapt_b0 = compile_adapt_sampler(nd->b0.get());
    } else {
        cs->kind = ReadoutOnlyMixPlan::Kind::AdaptBlock2;
        cs->adapt_b0 = compile_adapt_sampler(nd->b0.get());
        cs->adapt_b1 = compile_adapt_sampler(nd->b1.get());
    }
    return cs;
}

CompiledMixSampler compile_mix_sampler(const ReadoutOnlyMixPlan& plan) {
    CompiledMixSampler cs;
    cs.kind = plan.kind;
    if (plan.kind == ReadoutOnlyMixPlan::Kind::AdaptBlock2) {
        if (plan.adapt_root) {
            cs.adapt_kind = plan.adapt_root->kind;
            cs.adapt_p0 = plan.adapt_root->p0;
            cs.adapt_p1 = plan.adapt_root->p1;
            if (plan.adapt_root->kind == ReadoutOnlyAdaptNode::Kind::SplitBellXor) {
                cs.adapt_b0 = compile_adapt_sampler(plan.adapt_root->b0.get());
            } else if (plan.adapt_root->kind == ReadoutOnlyAdaptNode::Kind::SplitBell ||
                       plan.adapt_root->kind == ReadoutOnlyAdaptNode::Kind::SplitP) {
                cs.adapt_b0 = compile_adapt_sampler(plan.adapt_root->b0.get());
                cs.adapt_b1 = compile_adapt_sampler(plan.adapt_root->b1.get());
            } else if (plan.adapt_root->kind != ReadoutOnlyAdaptNode::Kind::Fair) {
                auto tmp = compile_adapt_sampler(plan.adapt_root.get());
                cs = *tmp;
                cs.kind = ReadoutOnlyMixPlan::Kind::AdaptBlock2;
            }
        }
        return cs;
    }
    if (plan.kind == ReadoutOnlyMixPlan::Kind::BlockMix2) {
        cs.max_exp = plan.fair_exp2;
        for (const auto& it : plan.block_items) {
            if (it.prob_exp2 > cs.max_exp) cs.max_exp = it.prob_exp2;
        }
        cs.cum_weights.reserve(plan.block_items.size());
        cs.block_items.reserve(plan.block_items.size());
        BigInt acc;
        for (const auto& it : plan.block_items) {
            const BigInt w = BigInt::from_hex(it.prob_num_hex).shl(cs.max_exp - it.prob_exp2);
            acc += w;
            cs.cum_weights.push_back(acc);
            cs.block_items.push_back(&it);
        }
        return cs;
    }
    if (plan.kind != ReadoutOnlyMixPlan::Kind::Mix1 && plan.kind != ReadoutOnlyMixPlan::Kind::Mix2) {
        return cs;
    }
    cs.max_exp = plan.fair_exp2;
    for (const auto& t : plan.terms) {
        if (t.prob_exp2 > cs.max_exp) cs.max_exp = t.prob_exp2;
    }
    cs.cum_weights.reserve(plan.terms.size());
    cs.terms.reserve(plan.terms.size());
    BigInt acc;
    for (const auto& t : plan.terms) {
        const BigInt w = BigInt::from_hex(t.prob_num_hex).shl(cs.max_exp - t.prob_exp2);
        acc += w;
        cs.cum_weights.push_back(acc);
        cs.terms.push_back(&t);
    }
    return cs;
}

int sample_p_bit(uint64_t a_bits, int port, std::mt19937_64& rng) {
    const double u = std::generate_canonical<double, 53>(rng);
    if (u < kInvSqrt2) return (port < 64) ? static_cast<int>((a_bits >> port) & 1ULL) : 0;
    return static_cast<int>(rng() & 1ULL);
}

int sample_e_ports(const std::vector<int>& ports,
                   uint64_t a_bits,
                   std::mt19937_64& rng,
                   int& ws,
                   int& wr) {
    if (ports.empty()) return 0;
    int out = 0;
    for (size_t k = 0; k + 1 < ports.size(); k += 2) {
        const int i = ports[k], j = ports[k + 1];
        const int bi = (i < 64) ? static_cast<int>((a_bits >> i) & 1ULL) : 0;
        const int bj = (j < 64) ? static_cast<int>((a_bits >> j) & 1ULL) : 0;
        out ^= (bi ^ bj);
        ws = std::max(ws, 2);
        wr = std::max(wr, 1);
    }
    if (ports.size() & 1) {
        out ^= sample_p_bit(a_bits, ports.back(), rng);
        ws = std::max(ws, 1);
    }
    return out;
}

int sample_block_item_shot(const ReadoutOnlyBlockItem& it,
                           uint64_t a_bits,
                           std::mt19937_64& rng,
                           int* out_w_sim,
                           int* out_w_ret) {
    int ws = 0, wr = 0;
    int bit = 0;
    if (it.kind == ReadoutOnlyBlockItem::Kind::Mono) {
        bit = (it.sgn1 < 0 ? 1 : 0) ^ sample_e_ports(it.s1, a_bits, rng, ws, wr);
    } else if (it.kind == ReadoutOnlyBlockItem::Kind::Switch) {
        const int b_bit = sample_e_ports(it.b_ports, a_bits, rng, ws, wr);
        if (b_bit == 0) {
            bit = (it.sgn1 < 0 ? 1 : 0) ^ sample_e_ports(it.s1, a_bits, rng, ws, wr);
        } else {
            bit = (it.sgn2 < 0 ? 1 : 0) ^ sample_e_ports(it.s2, a_bits, rng, ws, wr);
        }
    } else {
        const int bA = sample_e_ports(it.a_ports, a_bits, rng, ws, wr);
        const int bB = sample_e_ports(it.b_ports, a_bits, rng, ws, wr);
        const int s1 = it.sgn1;
        const int s2 = it.sgn2;
        const int s3 = it.sgn3 * (bB ? -1 : 1);
        const int zi = (s2 * s3 < 0) ? 1 : 0;
        const int zj = (s1 * s3 < 0) ? 1 : 0;
        const int sg = s1 * s2 * s3;
        const int ai = ((it.tri_i < 64) ? static_cast<int>((a_bits >> it.tri_i) & 1ULL) : 0) ^ zi;
        const int aj = ((it.tri_j < 64) ? static_cast<int>((a_bits >> it.tri_j) & 1ULL) : 0) ^ zj;
        const double px0 = ai ? -kInvSqrt2 : kInvSqrt2;
        const double px1 = aj ? -kInvSqrt2 : kInvSqrt2;
        const double pxx = px0 * px1;
        const double p_pp = 0.25 * (1.0 + pxx + px0 + px1);
        const double p_pm = 0.25 * (1.0 + pxx - px0 - px1);
        const double p_mp = 0.25 * (1.0 - pxx + pxx);
        const double u = std::generate_canonical<double, 53>(rng);
        int t_bit = 1;
        if (u < p_pp) t_bit = 0;
        else if (u < p_pp + p_pm) t_bit = 1;
        else if (u < p_pp + p_pm + p_mp) t_bit = 0;
        ws = std::max(ws, 2);
        wr = std::max(wr, 1);
        bit = bA ^ (sg < 0 ? 1 : 0) ^ t_bit;
    }
    if (out_w_sim) *out_w_sim = ws;
    if (out_w_ret) *out_w_ret = wr;
    return bit;
}

int sample_compiled_mix_shot(const CompiledMixSampler& cs,
                             uint64_t a_bits,
                             std::mt19937_64& rng,
                             int* out_w_sim,
                             int* out_w_ret) {
    if (cs.kind == ReadoutOnlyMixPlan::Kind::AdaptBlock2) {
        if (cs.adapt_kind == ReadoutOnlyAdaptNode::Kind::SplitBellXor) {
            const int bi = (cs.adapt_p0 < 64) ? static_cast<int>((a_bits >> cs.adapt_p0) & 1ULL) : 0;
            const int bj = (cs.adapt_p1 < 64) ? static_cast<int>((a_bits >> cs.adapt_p1) & 1ULL) : 0;
            int ws = 0, wr = 0;
            const int sb = sample_compiled_mix_shot(*cs.adapt_b0, a_bits, rng, &ws, &wr);
            if (out_w_sim) *out_w_sim = std::max(2, ws);
            if (out_w_ret) *out_w_ret = std::max(1, wr);
            return (bi ^ bj) ^ sb;
        }
        if (cs.adapt_kind == ReadoutOnlyAdaptNode::Kind::SplitBell) {
            const int bi = (cs.adapt_p0 < 64) ? static_cast<int>((a_bits >> cs.adapt_p0) & 1ULL) : 0;
            const int bj = (cs.adapt_p1 < 64) ? static_cast<int>((a_bits >> cs.adapt_p1) & 1ULL) : 0;
            int ws = 0, wr = 0;
            const int sb = ((bi ^ bj) == 0)
                ? sample_compiled_mix_shot(*cs.adapt_b0, a_bits, rng, &ws, &wr)
                : sample_compiled_mix_shot(*cs.adapt_b1, a_bits, rng, &ws, &wr);
            if (out_w_sim) *out_w_sim = std::max(2, ws);
            if (out_w_ret) *out_w_ret = std::max(1, wr);
            return sb;
        }
        if (cs.adapt_kind == ReadoutOnlyAdaptNode::Kind::SplitP) {
            const int bp = sample_p_bit(a_bits, cs.adapt_p0, rng);
            int ws = 0, wr = 0;
            const int sb = (bp == 0)
                ? sample_compiled_mix_shot(*cs.adapt_b0, a_bits, rng, &ws, &wr)
                : sample_compiled_mix_shot(*cs.adapt_b1, a_bits, rng, &ws, &wr);
            if (out_w_sim) *out_w_sim = std::max(1, ws);
            if (out_w_ret) *out_w_ret = wr;
            return sb;
        }
        if (cs.adapt_kind == ReadoutOnlyAdaptNode::Kind::Fair) {
            if (out_w_sim) *out_w_sim = 0;
            if (out_w_ret) *out_w_ret = 0;
            return static_cast<int>(rng() & 1ULL);
        }
    }
    if (cs.kind == ReadoutOnlyMixPlan::Kind::BlockMix2 ||
        (cs.kind == ReadoutOnlyMixPlan::Kind::AdaptBlock2 &&
         cs.adapt_kind == ReadoutOnlyAdaptNode::Kind::BlockMix2)) {
        if (cs.block_items.empty()) {
            if (out_w_sim) *out_w_sim = 0;
            if (out_w_ret) *out_w_ret = 0;
            return static_cast<int>(rng() & 1ULL);
        }
        const BigInt draw = BigInt::sample_uniform_pow2(cs.max_exp, rng);
        const auto it = std::upper_bound(cs.cum_weights.begin(), cs.cum_weights.end(), draw);
        if (it == cs.cum_weights.end()) {
            if (out_w_sim) *out_w_sim = 0;
            if (out_w_ret) *out_w_ret = 0;
            return static_cast<int>(rng() & 1ULL);
        }
        const ReadoutOnlyBlockItem& bi = *cs.block_items[static_cast<size_t>(it - cs.cum_weights.begin())];
        return sample_block_item_shot(bi, a_bits, rng, out_w_sim, out_w_ret);
    }
    if (cs.kind == ReadoutOnlyMixPlan::Kind::Fair || cs.terms.empty()) {
        if (out_w_sim) *out_w_sim = 0;
        if (out_w_ret) *out_w_ret = 0;
        return static_cast<int>(rng() & 1ULL);
    }
    const BigInt draw = BigInt::sample_uniform_pow2(cs.max_exp, rng);
    const auto it = std::upper_bound(cs.cum_weights.begin(), cs.cum_weights.end(), draw);
    if (it == cs.cum_weights.end()) {
        if (out_w_sim) *out_w_sim = 0;
        if (out_w_ret) *out_w_ret = 0;
        return static_cast<int>(rng() & 1ULL);
    }
    const ReadoutOnlyMixTerm& term = *cs.terms[static_cast<size_t>(it - cs.cum_weights.begin())];
    int out = term.sign;
    if (cs.kind == ReadoutOnlyMixPlan::Kind::Mix1 ||
        (cs.kind == ReadoutOnlyMixPlan::Kind::AdaptBlock2 &&
         cs.adapt_kind == ReadoutOnlyAdaptNode::Kind::Mix1)) {
        if (term.ports.empty()) {
            if (out_w_sim) *out_w_sim = 0;
            if (out_w_ret) *out_w_ret = 0;
            return out;
        }
        for (int p : term.ports) out ^= sample_p_bit(a_bits, p, rng);
        if (out_w_sim) *out_w_sim = 1;
        if (out_w_ret) *out_w_ret = 0;
        return out;
    }
    int ws = 0;
    for (const auto& [i, j] : term.pairs) {
        const int bi = (i < 64) ? static_cast<int>((a_bits >> i) & 1ULL) : 0;
        const int bj = (j < 64) ? static_cast<int>((a_bits >> j) & 1ULL) : 0;
        out ^= (bi ^ bj);
        ws = 2;
    }
    if (term.single >= 0) {
        out ^= sample_p_bit(a_bits, term.single, rng);
        ws = std::max(ws, 1);
    }
    if (out_w_sim) *out_w_sim = ws;
    if (out_w_ret) *out_w_ret = std::max(0, ws - 1);
    return out;
}

double eval_e_ports_mu(const std::vector<int>& ports, uint64_t a_bits) {
    if (ports.empty()) return 1.0;
    int par = 0;
    for (int p : ports) {
        if (p < 64) par ^= static_cast<int>((a_bits >> p) & 1ULL);
    }
    const double sgn = par ? -1.0 : 1.0;
    return (ports.size() & 1) ? (sgn * kInvSqrt2) : sgn;
}

double eval_block_item_mu(const ReadoutOnlyBlockItem& it, uint64_t a_bits) {
    if (it.kind == ReadoutOnlyBlockItem::Kind::Mono) {
        return (it.sgn1 < 0 ? -1.0 : 1.0) * eval_e_ports_mu(it.s1, a_bits);
    }
    if (it.kind == ReadoutOnlyBlockItem::Kind::Switch) {
        const double eb = eval_e_ports_mu(it.b_ports, a_bits);
        const double e1 = (it.sgn1 < 0 ? -1.0 : 1.0) * eval_e_ports_mu(it.s1, a_bits);
        const double e2 = (it.sgn2 < 0 ? -1.0 : 1.0) * eval_e_ports_mu(it.s2, a_bits);
        return 0.5 * (1.0 + eb) * e1 + 0.5 * (1.0 - eb) * e2;
    }
    const double ea = eval_e_ports_mu(it.a_ports, a_bits);
    const double eb = eval_e_ports_mu(it.b_ports, a_bits);
    const int bi = (it.tri_i < 64) ? static_cast<int>((a_bits >> it.tri_i) & 1ULL) : 0;
    const int bj = (it.tri_j < 64) ? static_cast<int>((a_bits >> it.tri_j) & 1ULL) : 0;
    const double ei = (bi ? -1.0 : 1.0) * kInvSqrt2;
    const double ej = (bj ? -1.0 : 1.0) * kInvSqrt2;
    const double eij = (bi ^ bj) ? -1.0 : 1.0;
    return ea * (0.5 * it.sgn1 * ei + 0.5 * it.sgn2 * ej + 0.25 * it.sgn3 * eij * eb);
}

double eval_adapt_node_mu(const ReadoutOnlyAdaptNode* nd, uint64_t a_bits) {
    if (!nd) return 0.0;
    switch (nd->kind) {
        case ReadoutOnlyAdaptNode::Kind::Fair: return 0.0;
        case ReadoutOnlyAdaptNode::Kind::Mix1:
        case ReadoutOnlyAdaptNode::Kind::Mix2:
        case ReadoutOnlyAdaptNode::Kind::BlockMix2:
            return eval_mix_plan_mu_for_test(nd->leaf_plan, a_bits);
        case ReadoutOnlyAdaptNode::Kind::SplitBellXor: {
            const int bi = (nd->p0 < 64) ? static_cast<int>((a_bits >> nd->p0) & 1ULL) : 0;
            const int bj = (nd->p1 < 64) ? static_cast<int>((a_bits >> nd->p1) & 1ULL) : 0;
            return ((bi ^ bj) ? -1.0 : 1.0) * eval_adapt_node_mu(nd->b0.get(), a_bits);
        }
        case ReadoutOnlyAdaptNode::Kind::SplitBell: {
            const int bi = (nd->p0 < 64) ? static_cast<int>((a_bits >> nd->p0) & 1ULL) : 0;
            const int bj = (nd->p1 < 64) ? static_cast<int>((a_bits >> nd->p1) & 1ULL) : 0;
            return ((bi ^ bj) == 0)
                ? eval_adapt_node_mu(nd->b0.get(), a_bits)
                : eval_adapt_node_mu(nd->b1.get(), a_bits);
        }
        case ReadoutOnlyAdaptNode::Kind::SplitP: {
            const int bp = (nd->p0 < 64) ? static_cast<int>((a_bits >> nd->p0) & 1ULL) : 0;
            const double pj = (bp ? -1.0 : 1.0) * kInvSqrt2;
            return 0.5 * (1.0 + pj) * eval_adapt_node_mu(nd->b0.get(), a_bits)
                 + 0.5 * (1.0 - pj) * eval_adapt_node_mu(nd->b1.get(), a_bits);
        }
    }
    return 0.0;
}

} // namespace

// ===========================================================================
// Public API implementations
// ===========================================================================

PostGFProgram compress_spectators_prog(const PostGFProgram& prog) {
    if (prog.n <= 1) return prog;
    std::vector<const ReadoutOnlyPauli*> all_p;
    all_p.reserve(prog.events.size() * 2 + 1);
    for (const auto& ev : prog.events) {
        all_p.push_back(&ev.p1);
        if (ev.kind == ReadoutOnlyEvent::Kind::AuxMeas) all_p.push_back(&ev.p2);
    }
    all_p.push_back(&prog.O);

    const int n = prog.n;
    const int m = static_cast<int>(all_p.size());
    if (m == 0) return prog;

    // Build column matrix: cols[q] is a BitVec of length m holding bit q of every Pauli's X part.
    const size_t mw = words_for_bits(m);
    std::vector<BitVec> cols(static_cast<size_t>(n), BitVec(mw));
    for (int r = 0; r < m; ++r) {
        const auto& xv = all_p[static_cast<size_t>(r)]->x;
        for (size_t wi = 0; wi < xv.size(); ++wi) {
            uint64_t w = xv[wi];
            while (w) {
                const int b = __builtin_ctzll(w);
                const int q = static_cast<int>(wi * 64) + b;
                if (q < n) cols[static_cast<size_t>(q)].set(r);
                w &= (w - 1ULL);
            }
        }
    }

    // Column-basis F2 RREF: records exact |0^n>-fixing SWAP and CNOT(ctrl=rank -> targ=q) ops.
    struct ColOp { bool is_swap; int a, b; };
    std::vector<ColOp> ops;
    int rank = 0;
    for (int r = 0; r < m && rank < n; ++r) {
        int piv = -1;
        for (int q = rank; q < n; ++q) {
            if (cols[static_cast<size_t>(q)].get(r)) { piv = q; break; }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            std::swap(cols[static_cast<size_t>(piv)], cols[static_cast<size_t>(rank)]);
            ops.push_back({true, piv, rank});
        }
        for (int q = 0; q < n; ++q) {
            if (q != rank && cols[static_cast<size_t>(q)].get(r)) {
                cols[static_cast<size_t>(q)].xor_with(cols[static_cast<size_t>(rank)]);
                ops.push_back({false, rank, q});
            }
        }
        ++rank;
    }

    if (rank == n && ops.empty()) return prog;

    const int new_n = std::max(1, rank);
    const size_t src_nw = words_for_bits(n);
    const size_t dst_nw = words_for_bits(new_n);
    const uint64_t last_mask = (new_n & 63) == 0 ? ~0ULL : ((1ULL << (new_n & 63)) - 1ULL);

    auto tx = [&](const ReadoutOnlyPauli& p) -> ReadoutOnlyPauli {
        BitVec xv(src_nw), zv(src_nw);
        for (size_t i = 0; i < std::min(src_nw, p.x.size()); ++i) xv[i] = p.x[i];
        for (size_t i = 0; i < std::min(src_nw, p.z.size()); ++i) zv[i] = p.z[i];
        for (const auto& op : ops) {
            if (op.is_swap) {
                const bool bx1 = xv.get(op.a), bx2 = xv.get(op.b);
                if (bx1 != bx2) { xv.flip(op.a); xv.flip(op.b); }
                const bool bz1 = zv.get(op.a), bz2 = zv.get(op.b);
                if (bz1 != bz2) { zv.flip(op.a); zv.flip(op.b); }
            } else {
                // CNOT(ctrl=op.a -> targ=op.b): X_a -> X_a X_b, Z_b -> Z_a Z_b (r unchanged).
                if (xv.get(op.a)) xv.flip(op.b);
                if (zv.get(op.b)) zv.flip(op.a);
            }
        }
        // Verify dropped spectator qubits have zero X bits.
        for (int q = new_n; q < n; ++q) {
            if (xv.get(q)) {
                throw std::logic_error("compress_spectators_prog: nonzero spectator X bit");
            }
        }
        ReadoutOnlyPauli out;
        out.x.assign(xv.data(), xv.data() + dst_nw);
        out.z.assign(zv.data(), zv.data() + dst_nw);
        out.x.back() &= last_mask;
        out.z.back() &= last_mask;
        out.r = p.r & 3;
        return out;
    };

    PostGFProgram out = prog;
    out.n = new_n;
    for (auto& ev : out.events) {
        ev.p1 = tx(ev.p1);
        if (ev.kind == ReadoutOnlyEvent::Kind::AuxMeas) ev.p2 = tx(ev.p2);
    }
    out.O = tx(prog.O);
    return out;
}

PostGFProgram extract_post_gf_program(const QuCirc& qc, bool skip_t_opt) {
    PostGFProgram prog;
    VerifyResult vr;
    try {
        vr = qc.verify_input_circuit();
    } catch (const std::exception& e) {
        prog.skip_reason = e.what();
        return prog;
    }

    auto lines = std::move(vr.circuit_list);
    int n = vr.q_count;
    int t_count = vr.t_count;

    // Require m == 1 before running free_group_pass.
    int m_cnt = 0;
    for (const auto& l : lines) {
        if (starts_with_c(l, "measure ") && l.find("c_stab[") != std::string::npos) ++m_cnt;
    }
    if (m_cnt != 1) {
        prog.skip_reason = "requires single readout (m=1), got m=" + std::to_string(m_cnt);
        return prog;
    }

    if (!skip_t_opt) optimize_t_count(lines, t_count);
    const GroupPassStats gs = free_group_pass(lines, n, /*mode=*/2, /*complete_mode=*/0, /*no_t_merge=*/false);
    if (!gs.ran) {
        prog.skip_reason = "free_group_pass skipped: " + gs.skip;
        return prog;
    }
    prog.n = n;
    prog.magic_in = gs.magic_in;
    prog.n_groups = gs.groups;
    prog.merged = gs.merged;
    prog.deleted_t = gs.deleted_t;
    prog.identity_classes = gs.identity_classes;
    prog.sweeps = gs.sweeps;

    const int nw = static_cast<int>(words_for_bits(std::max(1, n)));
    std::vector<SP> IX(n), IZ(n);
    for (int q = 0; q < n; ++q) {
        IX[q] = make_sp(nw); IX[q].x.set(q);
        IZ[q] = make_sp(nw); IZ[q].z.set(q);
    }

    std::unordered_map<int, SP> M_acc;
    std::unordered_set<int> aux_measured;
    bool got_o = false;

    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string l = trim_line(lines[i]);
        if (l.empty() || starts_with_c(l, "OPENQASM") || starts_with_c(l, "include") ||
            starts_with_c(l, "qreg ") || starts_with_c(l, "creg ") || starts_with_c(l, "barrier")) {
            continue;
        }
        if (starts_with_c(l, "cs ") || starts_with_c(l, "csdg ") ||
            starts_with_c(l, "ccz ") || starts_with_c(l, "rz(")) {
            prog.skip_reason = "surviving non-T magic gate: " + l;
            return prog;
        }
        if (starts_with_c(l, "if(")) {
            prog.skip_reason = "unexpected standalone conditional line: " + l;
            return prog;
        }
        if (starts_with_c(l, "h ")) {
            const auto args = parse_reg_args(l);
            if (args.size() != 1 || args[0].first != "q_stab" || args[0].second >= n) {
                prog.skip_reason = "unexpected h operand: " + l;
                return prog;
            }
            std::swap(IX[args[0].second], IZ[args[0].second]);
        } else if (starts_with_c(l, "s ")) {
            const auto args = parse_reg_args(l);
            if (args.size() != 1 || args[0].first != "q_stab" || args[0].second >= n) {
                prog.skip_reason = "unexpected s operand: " + l;
                return prog;
            }
            const int q = args[0].second;
            IX[q] = smul(IX[q], IZ[q]);
            IX[q].r = (IX[q].r + 3) & 3;
        } else if (starts_with_c(l, "cx ")) {
            const auto args = parse_reg_args(l);
            if (args.size() != 2 || args[0].first != "q_stab" || args[1].first != "q_stab") {
                prog.skip_reason = "unexpected cx operands: " + l;
                return prog;
            }
            const int a = args[0].second, b = args[1].second;
            if (a < n && b < n) {
                IX[a] = smul(IX[a], IX[b]);
                IZ[b] = smul(IZ[a], IZ[b]);
            } else if (a < n && b >= n) {
                const int aux_idx = b - n;
                auto it = M_acc.find(aux_idx);
                if (it == M_acc.end()) M_acc.emplace(aux_idx, IZ[a]);
                else it->second = smul(it->second, IZ[a]);
            } else {
                prog.skip_reason = "unsupported aux cx pattern: " + l;
                return prog;
            }
        } else if (starts_with_c(l, "t ")) {
            const auto args = parse_reg_args(l);
            if (args.size() != 1 || args[0].first != "q_stab" || args[0].second >= n) {
                prog.skip_reason = "unexpected t operand: " + l;
                return prog;
            }
            ReadoutOnlyEvent ev;
            ev.kind = ReadoutOnlyEvent::Kind::Magic;
            ev.p1 = from_sp(IZ[args[0].second]);
            prog.events.push_back(std::move(ev));
        } else if (starts_with_c(l, "tdg ")) {
            const auto args = parse_reg_args(l);
            if (args.size() != 1 || args[0].first != "q_stab" || args[0].second >= n) {
                prog.skip_reason = "unexpected tdg operand: " + l;
                return prog;
            }
            ReadoutOnlyEvent ev;
            ev.kind = ReadoutOnlyEvent::Kind::Magic;
            ev.p1 = from_sp(negate_sp(IZ[args[0].second]));
            prog.events.push_back(std::move(ev));
        } else if (starts_with_c(l, "measure ")) {
            const auto args = parse_reg_args(l);
            if (args.size() != 2 || args[0].first != "q_stab") {
                prog.skip_reason = "malformed measure line: " + l;
                return prog;
            }
            if (args[1].first == "c_stab") {
                if (args[0].second >= n || got_o) {
                    prog.skip_reason = "unexpected c_stab measurement: " + l;
                    return prog;
                }
                prog.O = from_sp(IZ[args[0].second]);
                got_o = true;
            } else if (args[1].first == "c_aux") {
                const int aux_q = args[0].second - n;
                const int cbit = args[1].second;
                if (aux_q < 0 || aux_measured.count(cbit)) {
                    prog.skip_reason = "unexpected c_aux measurement: " + l;
                    return prog;
                }
                aux_measured.insert(cbit);
                auto it = M_acc.find(aux_q);
                if (it == M_acc.end()) {
                    prog.skip_reason = "c_aux measurement without accumulated Pauli: " + l;
                    return prog;
                }
                int target_w = -1;
                int s_pow = 0;
                const std::string expected_prefix = "if(c_aux[" + std::to_string(cbit) + "]==1) ";
                while (i + 1 < lines.size()) {
                    const std::string nxt = trim_line(lines[i + 1]);
                    if (!starts_with_c(nxt, "if(")) break;
                    if (!starts_with_c(nxt, expected_prefix.c_str()) || nxt.find("&&") != std::string::npos) {
                        prog.skip_reason = "unsupported multi-bit or out-of-order conditional: " + nxt;
                        return prog;
                    }
                    const std::string body = trim_line(nxt.substr(expected_prefix.size()));
                    const auto bargs = parse_reg_args(body);
                    if (bargs.size() != 1 || bargs[0].first != "q_stab" || bargs[0].second >= n) {
                        prog.skip_reason = "unsupported conditional body: " + nxt;
                        return prog;
                    }
                    const int w0 = bargs[0].second;
                    if (target_w >= 0 && target_w != w0) {
                        prog.skip_reason = "multiple target wires in c_aux conditional: " + nxt;
                        return prog;
                    }
                    target_w = w0;
                    if (starts_with_c(body, "s ")) s_pow = (s_pow + 1) & 3;
                    else if (starts_with_c(body, "sdg ")) s_pow = (s_pow + 3) & 3;
                    else if (starts_with_c(body, "z ")) s_pow = (s_pow + 2) & 3;
                    else {
                        prog.skip_reason = "unsupported conditional gate: " + nxt;
                        return prog;
                    }
                    ++i;
                }
                if (target_w < 0) {
                    // Pure dephasing aux measurement (s_pow == 0).
                    ReadoutOnlyEvent ev;
                    ev.kind = ReadoutOnlyEvent::Kind::AuxMeas;
                    ev.p1 = from_sp(it->second);
                    ev.p2 = from_sp(make_sp(nw));
                    ev.s_pow = 0;
                    prog.events.push_back(std::move(ev));
                } else {
                    ReadoutOnlyEvent ev;
                    ev.kind = ReadoutOnlyEvent::Kind::AuxMeas;
                    ev.p1 = from_sp(it->second);
                    ev.p2 = from_sp(IZ[target_w]);
                    ev.s_pow = s_pow;
                    prog.events.push_back(std::move(ev));
                }
                M_acc.erase(it);
            } else {
                prog.skip_reason = "unknown classical register in measure: " + l;
                return prog;
            }
        } else {
            prog.skip_reason = "unsupported gate in post-free-groups stream: " + l;
            return prog;
        }
    }

    if (!got_o) {
        prog.skip_reason = "missing c_stab[0] measurement";
        return prog;
    }
    int mo = 0, na = 0;
    for (const auto& ev : prog.events) {
        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) ++mo;
        else ++na;
    }
    prog.magic_out = mo;
    prog.n_aux = na;
    prog.eligible = true;
    return prog;
}

ReadoutOnlyM1Result compile_readout_only_m1(const PostGFProgram& prog,
                                            const ReadoutOnlyM1Options& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    ReadoutOnlyM1Result res;
    res.prog = prog;
    if (!prog.eligible) {
        res.eligible = false;
        res.skip_reason = prog.skip_reason;
        res.method = "skipped";
        res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
    res.eligible = true;
    const PostGFProgram work_prog =
        (opts.compress_spectators && prog.n > 1) ? compress_spectators_prog(prog) : prog;
    res.d_x = work_prog.n;
    const int n = work_prog.n;
    const int nw = static_cast<int>(words_for_bits(std::max(1, n)));
    const int t = work_prog.magic_out;

    // Stage 1 trivial check: t_out == 0 (evaluate any remaining aux_meas faithfully via sparse adjoint).
    if (t == 0) {
        res.w_joint = 0; res.w_pc = 0; res.w_pc_phys = 0;
        res.w_sim = 0; res.w_ret = 0; res.w_phys_held = 0;
        res.l1c_status = "TRIV_0";
        res.l2_status = "TRIV_0";
        if (work_prog.n_aux == 0) {
            res.method = "triv0";
            res.fourier_status = "TRIV_0";
            const SP O0 = to_sp(work_prog.O, nw);
            const int64_t mu_i = !O0.x.is_zero() ? 0 : (((O0.r & 3) == 0) ? 1 : -1);
            set_exact_mu_from_bigints(res, BigInt::from_i64(mu_i), BigInt(), 0);
            res.mix_plan.kind = (mu_i == 0) ? ReadoutOnlyMixPlan::Kind::Fair : ReadoutOnlyMixPlan::Kind::Mix1;
        } else {
            const SparseFourier sf = extract_sparse_fourier(
                work_prog, opts.max_states_fourier,
                {}, {}, {}, {}, {}, {}, {}, {}, {}, opts.use_x_span, opts.drop_aux_buggy_test);
            res.fourier_status = sf.status;
            res.fourier_peak_paulis = sf.peak_paulis;
            res.fourier_peak_entries = sf.peak_entries;
            res.fourier_support = static_cast<int>(sf.coeffs.size());
            res.fourier_aux_pow2 = sf.aux_pow2;
            res.fourier_capped = (sf.status == "CAPPED");
            if (sf.status == "FAIR_COIN") {
                res.method = "fair";
                res.has_c_mix = true; res.c_mix1 = 0.0; res.c_mix2 = 0.0;
                res.c_mix1_le_1 = true; res.c_mix2_le_1 = true;
                set_exact_mu_from_bigints(res, BigInt(), BigInt(), 0);
                res.mix_plan.kind = ReadoutOnlyMixPlan::Kind::Fair;
                res.mix_plan.fair_prob_approx = 1.0;
            } else if (sf.status == "EXACT") {
                BigInt mu_a, mu_b;
                int mu_exp2 = 0;
                eval_sparse_fourier_exact_mu(sf, mu_a, mu_b, mu_exp2);
                set_exact_mu_from_bigints(res, std::move(mu_a), std::move(mu_b), mu_exp2);
                if (opts.stop_on_exact_mean) {
                    res.method = "exact_fourier";
                    res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    return res;
                }
                res.has_c_mix = true;
                res.mix_plan = build_mix_plan_from_fourier(
                    sf, res.c_mix1_le_1, res.c_mix2_le_1, res.c_mix1, res.c_mix2);
                res.method = "stoch_k0";
            } else {
                res.method = "fallback";
            }
        }
        res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    // Baseline W_joint (on faithful PostGFProgram with joint completion).
    const auto B0 = joint_complete_for_prog(work_prog);
    const auto ec0 = early_readouts_for_prog(work_prog, B0);
    {
        std::mt19937_64 brng(opts.eval_seed);
        int w_max = 0;
        const int runs = work_prog.n_aux > 0 ? std::max(1, opts.branch_samples) : 1;
        for (int r = 0; r < runs; ++r) {
            const auto s = run_post_gf_shot(work_prog, {}, {}, false, &ec0, nullptr,
                                            false, true, 0ULL, nullptr, &brng);
            w_max = std::max(w_max, s.w_sim);
        }
        res.w_joint = w_max;
    }

    // Stage 2: L1_aux -> L1b_aux -> L1c_aux.
    const AuxKernelProblem aprob = build_aux_kernel_problem(work_prog);
    const L1cAuxResult l1c = detect_pairs_l1c_aux(aprob, opts.max_d_red, true, true, opts.pair_probe_budget);
    res.l1c_status = l1c.status;
    res.dim_k = l1c.dim_k;
    res.dim_k_red = l1c.dim_k_red;

    if (l1c.status == "FAIR_COIN") {
        res.method = "fair";
        res.w_pc = 0; res.w_pc_phys = 0;
        res.w_sim = 0; res.w_ret = 0; res.w_phys_held = 0;
        res.n_discards = t;
        res.discards = l1c.discards;
        res.has_c_mix = true; res.c_mix1 = 0.0; res.c_mix2 = 0.0;
        res.c_mix1_le_1 = true; res.c_mix2_le_1 = true;
        set_exact_mu_from_bigints(res, BigInt(), BigInt(), 0);
        res.mix_plan.kind = ReadoutOnlyMixPlan::Kind::Fair;
        res.mix_plan.fair_prob_approx = 1.0;
        res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    // Stage 3-4: Two-pass adjoint L2_fast_aux (no use_z_quotient).
    const L2AuxResult l2 = detect_pairs_l2_fast_aux(
        work_prog, opts.use_l1c_prune ? &l1c : nullptr, opts.max_states_l2, opts.use_x_span);
    res.l2_status = l2.status;
    res.l2_max_states = l2.max_states;
    res.l2_capped = (l2.status == "UNKNOWN");

    if (l2.status == "FAIR_COIN") {
        res.method = "fair";
        res.w_pc = 0; res.w_pc_phys = 0;
        res.w_sim = 0; res.w_ret = 0; res.w_phys_held = 0;
        res.n_discards = t;
        res.discards = l2.discards;
        res.has_c_mix = true; res.c_mix1 = 0.0; res.c_mix2 = 0.0;
        res.c_mix1_le_1 = true; res.c_mix2_le_1 = true;
        set_exact_mu_from_bigints(res, BigInt(), BigInt(), 0);
        res.mix_plan.kind = ReadoutOnlyMixPlan::Kind::Fair;
        res.mix_plan.fair_prob_approx = 1.0;
        res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    // Combine sound constraints for peeling.
    std::vector<uint8_t> fh0(t, 0), fh1(t, 0), fc0(t, 0), fc1(t, 0);
    std::vector<uint8_t> ff0(prog.n_aux, 0), ff1(prog.n_aux, 0);
    std::vector<uint8_t> fg0(prog.n_aux, 0), fg1(prog.n_aux, 0);
    if (opts.use_l1c_prune && l1c.status == "EXACT") {
        fh0 = l1c.fh0; fh1 = l1c.fh1; fc0 = l1c.fc0; fc1 = l1c.fc1;
        ff0 = l1c.ff0; ff1 = l1c.ff1; fg0 = l1c.fg0; fg1 = l1c.fg1;
    }
    if (l2.status == "EXACT") {
        res.discards = l2.discards;
        res.pair_classes = l2.classes;
        for (int k : l2.discards) { fh0[k] = 1; fc0[k] = 1; }
        for (int k : l2.forced_h1_exact) fh1[k] = 1;
    } else if (opts.use_l1c_prune && l1c.status == "EXACT") {
        res.discards = l1c.discards;
        res.pair_classes = l1c.classes;
    }
    res.n_discards = static_cast<int>(res.discards.size());
    const auto cand_pairs = pairs_from_classes(res.pair_classes);
    res.n_pairs_cand = static_cast<int>(cand_pairs.size());

    // Stage 5: Peeled sparse adjoint Fourier -> exact dyadic stoch_k0 / mix2 / block_mix2 / adapt_block2.
    if (opts.allow_mix) {
        const SparseFourier sf = extract_sparse_fourier(
            work_prog, opts.max_states_fourier,
            fh0, fh1, fc0, fc1, ff0, ff1, fg0, fg1,
            res.pair_classes, opts.use_x_span, opts.drop_aux_buggy_test);
        res.fourier_status = sf.status;
        res.fourier_peak_paulis = sf.peak_paulis;
        res.fourier_peak_entries = sf.peak_entries;
        res.fourier_support = static_cast<int>(sf.coeffs.size());
        res.fourier_aux_pow2 = sf.aux_pow2;
        res.fourier_capped = (sf.status == "CAPPED");

        if (sf.status == "FAIR_COIN") {
            res.method = "fair";
            res.w_pc = 0; res.w_pc_phys = 0;
            res.w_sim = 0; res.w_ret = 0; res.w_phys_held = 0;
            res.has_c_mix = true; res.c_mix1 = 0.0; res.c_mix2 = 0.0;
            res.c_mix1_le_1 = true; res.c_mix2_le_1 = true;
            set_exact_mu_from_bigints(res, BigInt(), BigInt(), 0);
            res.mix_plan.kind = ReadoutOnlyMixPlan::Kind::Fair;
            res.mix_plan.fair_prob_approx = 1.0;
            res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        if (sf.status == "EXACT") {
            BigInt mu_a, mu_b;
            int mu_exp2 = 0;
            eval_sparse_fourier_exact_mu(sf, mu_a, mu_b, mu_exp2);
            set_exact_mu_from_bigints(res, std::move(mu_a), std::move(mu_b), mu_exp2);
            if (opts.stop_on_exact_mean) {
                res.method = "exact_fourier";
                res.w_sim = 0;
                res.w_ret = 0;
                res.w_phys_held = 0;
                res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return res;
            }
            res.has_c_mix = true;
            res.mix_plan = build_mix_plan_from_fourier(
                sf, res.c_mix1_le_1, res.c_mix2_le_1, res.c_mix1, res.c_mix2);
            if (res.mix_plan.kind == ReadoutOnlyMixPlan::Kind::Mix1) {
                bool any_nz = false;
                for (const auto& tm : res.mix_plan.terms) {
                    if (!tm.ports.empty()) { any_nz = true; break; }
                }
                res.method = "stoch_k0";
                res.w_sim = any_nz ? 1 : 0;
                res.w_ret = 0;
                res.w_phys_held = res.w_sim;
                res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return res;
            }
            if (res.mix_plan.kind == ReadoutOnlyMixPlan::Kind::Mix2) {
                int ws = 0;
                for (const auto& tm : res.mix_plan.terms) {
                    if (!tm.pairs.empty()) ws = std::max(ws, 2);
                    else if (tm.single >= 0) ws = std::max(ws, 1);
                }
                res.method = "mix2";
                res.w_sim = ws;
                res.w_ret = std::max(0, ws - 1);
                res.w_phys_held = ws;
                res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return res;
            }
            // Stage 5b: exact dyadic greedy block_mix2 (SWITCH + TRI, zero LP).
            if (opts.allow_block_mix2) {
                const BlockMixResult bmr =
                    run_greedy_block_mix2(sf, opts.block_max_candidates, opts.block_max_iters);
                res.c_block = bmr.c_block.to_double();
                res.c_block_le_1 = bmr.c_le_1;
                res.n_block_switch = bmr.n_switch;
                res.n_block_tri = bmr.n_tri;
                if (bmr.c_le_1) {
                    int ws = 0;
                    for (const auto& it : bmr.plan.block_items) {
                        if (it.kind == ReadoutOnlyBlockItem::Kind::Switch ||
                            it.kind == ReadoutOnlyBlockItem::Kind::Tri) ws = std::max(ws, 2);
                        else if (it.s1.size() >= 2) ws = std::max(ws, 2);
                        else if (it.s1.size() == 1) ws = std::max(ws, 1);
                    }
                    res.method = "block_mix2";
                    res.mix_plan = bmr.plan;
                    res.w_sim = ws;
                    res.w_ret = std::max(0, ws - 1);
                    res.w_phys_held = ws;
                    res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    return res;
                }
                // Stage 5c: shallow adaptive block_mix2 (only on supp <= 400 when C_block > 1).
                if (opts.allow_adapt_block2 && sf.coeffs.size() <= 400 && opts.adapt_block_max_depth > 0) {
                    auto root = build_adapt_block2_rec(
                        sf, opts.adapt_block_max_depth, opts.adapt_block_top_k,
                        std::min(opts.block_max_candidates, 1500),
                        std::min(opts.block_max_iters, 120));
                    if (root) {
                        const int ws = adapt_node_max_w_sim(root.get());
                        res.method = "adapt_block2";
                        res.mix_plan = ReadoutOnlyMixPlan{};
                        res.mix_plan.kind = ReadoutOnlyMixPlan::Kind::AdaptBlock2;
                        res.mix_plan.adapt_root = std::move(root);
                        res.w_sim = ws;
                        res.w_ret = std::max(0, ws - 1);
                        res.w_phys_held = ws;
                        res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        return res;
                    }
                }
            }
        }
    }

    // Stage 6: Fallback compress_pair_spans_prog + JIT Bell + adaptive Q_k^perp.
    if (opts.allow_jit_fallback && (!res.discards.empty() || !cand_pairs.empty())) {
        for (const auto& [a, b] : cand_pairs) res.span_before += (b - a);
        PostGFProgram prog_cm;
        std::vector<int> disc_cm;
        std::vector<std::pair<int, int>> pairs_cm;
        compress_pair_spans_prog(work_prog, res.discards, cand_pairs, opts.max_compress_passes,
                                 prog_cm, disc_cm, pairs_cm);
        for (const auto& [a, b] : pairs_cm) res.span_after += (b - a);
        const auto qpc = precompute_q_perp_prog(prog_cm);

        auto score = [](const WidthEval& w) {
            return std::make_tuple(w.w_sim, w.w_sim_mean, w.w_phys_held, w.t_res);
        };
        const WidthEval d_res = eval_jit_width(prog_cm, disc_cm, {}, qpc, opts.branch_samples, opts.eval_seed);
        const WidthEval a_res = eval_jit_width(prog_cm, disc_cm, pairs_cm, qpc, opts.branch_samples, opts.eval_seed);

        std::vector<std::pair<int, int>> ordered = pairs_cm;
        std::sort(ordered.begin(), ordered.end(), [](const auto& x, const auto& y) {
            const int sx = x.second - x.first, sy = y.second - y.first;
            if (sx != sy) return sx < sy;
            return x.first < y.first;
        });

        std::vector<std::pair<int, int>> chosen;
        WidthEval cur = d_res;
        for (const auto& pr : ordered) {
            auto trial = chosen;
            trial.push_back(pr);
            const WidthEval tr = eval_jit_width(prog_cm, disc_cm, trial, qpc, opts.branch_samples, opts.eval_seed);
            if (score(tr) <= score(cur)) {
                chosen = std::move(trial);
                cur = tr;
            }
        }
        if (score(a_res) < score(cur)) {
            chosen = ordered;
            cur = a_res;
        }
        // Keep sampled probes for ranking; certify the selected candidate conservatively.
        if (cur.w_sim <= res.w_joint && cur.w_sim <= opts.max_live_sv_qubits) {
            cur.w_sim = std::max(cur.w_sim, bound_jit(prog_cm, disc_cm, chosen, qpc, true));
        }
        res.w_pc = cur.w_sim;
        res.w_pc_phys = cur.w_phys_held;
        res.t_res_pc = cur.t_res;
        res.n_pairs_chosen = static_cast<int>(chosen.size());
        res.chosen_pairs = chosen;

        const bool improves = (cur.w_sim < res.w_joint) ||
                              (cur.w_sim == res.w_joint && cur.w_phys_held < res.w_joint);
        if (improves && cur.w_sim <= opts.max_live_sv_qubits) {
            res.method = "jit_pair_contract";
            res.w_sim = cur.w_sim;
            res.w_ret = std::max(0, cur.w_sim - 1);
            res.w_phys_held = cur.w_phys_held;
            res.jit_prog = std::move(prog_cm);
            res.jit_discards = std::move(disc_cm);
            res.jit_pairs = std::move(chosen);
            res.jit_q_perp = std::move(qpc);
            res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }

    res.method = "fallback";
    res.w_sim = res.w_joint;
    res.w_ret = std::max(0, res.w_joint - 1);
    res.w_phys_held = res.w_joint;
    res.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

ReadoutOnlyM1Result compile_readout_only_m1_qasm(const QuCirc& qc,
                                                 const ReadoutOnlyM1Options& opts) {
    const PostGFProgram prog = extract_post_gf_program(qc, false);
    return compile_readout_only_m1(prog, opts);
}

ReadoutOnlySampleResult sample_readout_only_m1(const ReadoutOnlyM1Result& res,
                                               int shots,
                                               unsigned seed,
                                               const ReadoutOnlyM1Options& opts) {
    if (!res.uses_custom_sampler()) {
        throw std::invalid_argument("sample_readout_only_m1 called on non-custom method: " + res.method);
    }
    const auto t0 = std::chrono::steady_clock::now();
    ReadoutOnlySampleResult out;
    out.shots = shots;
    std::mt19937_64 rng(seed ? static_cast<uint64_t>(seed) : 12345ULL);

    if (res.method == "triv0") {
        if (res.exact_exp_o == 1.0) out.count0 = shots;
        else if (res.exact_exp_o == -1.0) out.count1 = shots;
        else {
            for (int s = 0; s < shots; ++s) {
                if (rng() & 1ULL) ++out.count1; else ++out.count0;
            }
        }
    } else if (res.method == "fair") {
        for (int s = 0; s < shots; ++s) {
            if (rng() & 1ULL) ++out.count1; else ++out.count0;
        }
    } else if (res.method == "stoch_k0" || res.method == "mix2" ||
               res.method == "block_mix2" || res.method == "adapt_block2") {
        const CompiledMixSampler cs = compile_mix_sampler(res.mix_plan);
        for (int s = 0; s < shots; ++s) {
            int ws = 0, wr = 0;
            const int bit = sample_compiled_mix_shot(cs, 0ULL, rng, &ws, &wr);
            if (bit) ++out.count1; else ++out.count0;
            if (ws > out.w_sim_observed) out.w_sim_observed = ws;
            if (wr > out.w_ret_observed) out.w_ret_observed = wr;
            if (ws > out.w_phys_held_observed) out.w_phys_held_observed = ws;
        }
        out.live_probe = out.w_sim_observed;
        out.sv_max_live = out.w_sim_observed;
    } else if (res.method == "jit_pair_contract") {
        if (res.w_sim > opts.max_live_sv_qubits) {
            throw std::runtime_error("jit_pair_contract live width exceeds max_live_sv_qubits=" +
                                     std::to_string(opts.max_live_sv_qubits));
        }
        for (int s = 0; s < shots; ++s) {
            const auto so = run_post_gf_shot(res.jit_prog, res.jit_discards, res.jit_pairs,
                                             true, nullptr, &res.jit_q_perp,
                                             false, false, 0ULL, nullptr, &rng);
            if (so.outcome) ++out.count1; else ++out.count0;
            if (s == 0) out.live_probe = so.peak_live;
            if (so.peak_live > out.sv_max_live) out.sv_max_live = so.peak_live;
            if (so.w_sim > out.w_sim_observed) out.w_sim_observed = so.w_sim;
            if (so.w_sim > 0 && so.w_sim - 1 > out.w_ret_observed) out.w_ret_observed = so.w_sim - 1;
            if (so.w_phys_held > out.w_phys_held_observed) out.w_phys_held_observed = so.w_phys_held;
        }
    }

    out.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

ReadoutOnlyDenseTestDiag run_readout_only_diagnostics_for_test(const PostGFProgram& prog,
                                                               const ReadoutOnlyM1Options& opts) {
    ReadoutOnlyDenseTestDiag d;
    const int t = prog.magic_out;
    const AuxKernelProblem aprob = build_aux_kernel_problem(prog);
    const L1cAuxResult l1c = detect_pairs_l1c_aux(aprob, opts.max_d_red, true, true, opts.pair_probe_budget);
    d.l1c_status = l1c.status;
    d.l1c_discards = l1c.discards;
    d.l1c_classes = l1c.classes;

    const L2AuxResult l2 = detect_pairs_l2_fast_aux(
        prog, opts.use_l1c_prune ? &l1c : nullptr, opts.max_states_l2, opts.use_x_span);
    d.l2_status = l2.status;
    d.l2_is_k0 = l2.is_k0;
    d.l2_discards = l2.discards;
    d.l2_classes = l2.classes;

    std::vector<uint8_t> fh0(t, 0), fh1(t, 0), fc0(t, 0), fc1(t, 0);
    std::vector<uint8_t> ff0(prog.n_aux, 0), ff1(prog.n_aux, 0);
    std::vector<uint8_t> fg0(prog.n_aux, 0), fg1(prog.n_aux, 0);
    std::vector<std::vector<int>> pcs;
    if (!opts.drop_aux_buggy_test && opts.use_l1c_prune && l1c.status == "EXACT") {
        fh0 = l1c.fh0; fh1 = l1c.fh1; fc0 = l1c.fc0; fc1 = l1c.fc1;
        ff0 = l1c.ff0; ff1 = l1c.ff1; fg0 = l1c.fg0; fg1 = l1c.fg1;
        pcs = l1c.classes;
    }
    if (!opts.drop_aux_buggy_test && l2.status == "EXACT") {
        pcs = l2.classes;
        for (int k : l2.discards) { fh0[k] = 1; fc0[k] = 1; }
        for (int k : l2.forced_h1_exact) fh1[k] = 1;
    }
    const SparseFourier sf = extract_sparse_fourier(
        prog, opts.max_states_fourier,
        fh0, fh1, fc0, fc1, ff0, ff1, fg0, fg1,
        pcs, opts.use_x_span && !opts.drop_aux_buggy_test, opts.drop_aux_buggy_test);
    d.fourier_status = sf.status;
    d.fourier_aux_pow2 = sf.aux_pow2;
    if (sf.status == "EXACT" || sf.status == "FAIR_COIN") {
        build_mix_plan_from_fourier(sf, d.c_mix1_le_1, d.c_mix2_le_1, d.c_mix1, d.c_mix2);
        if (t <= 16) {
            d.hat_mu_dense.assign(1ULL << t, 0.0);
            for (const auto& [sm, w] : sf.coeffs) {
                uint64_t idx = 0;
                for (int b : sm.set_bits()) idx |= (1ULL << b);
                const int k = sm.popcount();
                const double val = w.to_double_ldexp(-(sf.aux_pow2 + (k >> 1)));
                d.hat_mu_dense[idx] = (k & 1) ? (val * kInvSqrt2) : val;
            }
        }
    }
    return d;
}

double eval_mix_plan_mu_for_test(const ReadoutOnlyMixPlan& plan, uint64_t a_bits) {
    if (plan.kind == ReadoutOnlyMixPlan::Kind::Fair || plan.kind == ReadoutOnlyMixPlan::Kind::None) return 0.0;
    if (plan.kind == ReadoutOnlyMixPlan::Kind::AdaptBlock2) {
        return eval_adapt_node_mu(plan.adapt_root.get(), a_bits);
    }
    if (plan.kind == ReadoutOnlyMixPlan::Kind::BlockMix2) {
        double acc = 0.0;
        for (const auto& it : plan.block_items) {
            const double prob = BigInt::from_hex(it.prob_num_hex).to_double_ldexp(-it.prob_exp2);
            acc += prob * eval_block_item_mu(it, a_bits);
        }
        return acc;
    }
    double acc = 0.0;
    for (const auto& term : plan.terms) {
        const double sgn = term.sign ? -1.0 : 1.0;
        const double prob = BigInt::from_hex(term.prob_num_hex).to_double_ldexp(-term.prob_exp2);
        if (plan.kind == ReadoutOnlyMixPlan::Kind::Mix1) {
            int par = 0;
            for (int p : term.ports) par ^= static_cast<int>((a_bits >> p) & 1ULL);
            double vis = 1.0;
            for (size_t i = 0; i < term.ports.size(); ++i) vis *= kInvSqrt2;
            acc += prob * sgn * vis * (par ? -1.0 : 1.0);
        } else {
            int par = 0;
            for (const auto& [i, j] : term.pairs) {
                par ^= static_cast<int>(((a_bits >> i) & 1ULL) ^ ((a_bits >> j) & 1ULL));
            }
            double vis = 1.0;
            if (term.single >= 0) {
                par ^= static_cast<int>((a_bits >> term.single) & 1ULL);
                vis = kInvSqrt2;
            }
            acc += prob * sgn * vis * (par ? -1.0 : 1.0);
        }
    }
    return acc;
}

int sample_mix_plan_shot_for_test(const ReadoutOnlyMixPlan& plan, uint64_t a_bits,
                                  uint64_t rng_seed, int* out_w_sim, int* out_w_ret) {
    const CompiledMixSampler cs = compile_mix_sampler(plan);
    std::mt19937_64 rng(rng_seed);
    return sample_compiled_mix_shot(cs, a_bits, rng, out_w_sim, out_w_ret);
}

double eval_jit_contract_prob0_for_test(const ReadoutOnlyM1Result& res, uint64_t a_bits) {
    if (res.method != "jit_pair_contract") {
        throw std::invalid_argument("eval_jit_contract_prob0_for_test requires method == jit_pair_contract");
    }
    const PostGFProgram& prog = res.jit_prog;
    const int n = prog.n;
    const int nw = static_cast<int>(words_for_bits(std::max(1, n)));
    const int L = static_cast<int>(prog.events.size());
    const int t = prog.magic_out;
    std::vector<uint8_t> disc_set(t, 0);
    for (int d : res.jit_discards) disc_set[d] = 1;
    std::vector<int> pair_first(t, -1), pair_second(t, -1), pair_partner(t, -1);
    for (size_t p_idx = 0; p_idx < res.jit_pairs.size(); ++p_idx) {
        const int i = std::min(res.jit_pairs[p_idx].first, res.jit_pairs[p_idx].second);
        const int j = std::max(res.jit_pairs[p_idx].first, res.jit_pairs[p_idx].second);
        pair_first[i] = static_cast<int>(p_idx);
        pair_partner[i] = j;
        pair_second[j] = static_cast<int>(p_idx);
    }

    double p0_total = 0.0;
    using Cont = std::function<void(PostGFHybridFrame, double)>;

    auto branch_op = [&](PostGFHybridFrame& fr, const SP& op, double w, const Cont& cont) {
        const SP qp = fr.eval_phys(op);
        const auto [kind, p0, p1] = fr.born_probs(qp);
        (void)kind;
        if (p0 > 1e-15) {
            PostGFHybridFrame f2 = fr;
            f2.measure_internal(qp, 0, nullptr);
            cont(std::move(f2), w * p0);
        }
        if (p1 > 1e-15) {
            PostGFHybridFrame f2 = fr;
            f2.measure_internal(qp, 1, nullptr);
            cont(std::move(f2), w * p1);
        }
    };

    std::function<void(int, int, PostGFHybridFrame, std::vector<std::pair<int, int>>, double)> advance;

    std::function<void(int, int, PostGFHybridFrame, double, const Cont&)> run_retire =
        [&](int step, int depth, PostGFHybridFrame fr, double w, const Cont& cont) {
        const auto& qp_k = res.jit_q_perp[step];
        SP op;
        if (depth >= static_cast<int>(qp_k.size()) + 4 || fr.magic_wires.empty() || !find_retiring_op_pg(fr, qp_k, op)) {
            cont(std::move(fr), w);
            return;
        }
        branch_op(fr, op, w, [&](PostGFHybridFrame f2, double w2) {
            run_retire(step, depth + 1, std::move(f2), w2, cont);
        });
    };

    advance = [&](int step, int u, PostGFHybridFrame fr, std::vector<std::pair<int, int>> bw, double w) {
        if (step == L) {
            run_retire(L, 0, std::move(fr), w, [&](PostGFHybridFrame fe, double we) {
                const SP qp = fe.eval_phys(to_sp(prog.O, nw));
                const auto [kind, p0, p1] = fe.born_probs(qp);
                (void)kind; (void)p1;
                p0_total += we * p0;
            });
            return;
        }
        const auto& ev = prog.events[step];
        run_retire(step, 0, std::move(fr), w, [&](PostGFHybridFrame fe, double we) {
            if (ev.kind == ReadoutOnlyEvent::Kind::AuxMeas) {
                const SP qp = fe.eval_phys(to_sp(ev.p1, nw));
                const auto [kind, p0, p1] = fe.born_probs(qp);
                (void)kind;
                if (p0 > 1e-15) {
                    PostGFHybridFrame f2 = fe;
                    f2.measure_internal(qp, 0, nullptr);
                    advance(step + 1, u, std::move(f2), bw, we * p0);
                }
                if (p1 > 1e-15) {
                    PostGFHybridFrame f2 = fe;
                    f2.measure_internal(qp, 1, nullptr);
                    const SP t_ax = to_sp(ev.p2, nw);
                    if ((ev.s_pow & 3) == 1) f2.left_apply_s_pauli(t_ax);
                    else if ((ev.s_pow & 3) == 2) { f2.left_apply_s_pauli(t_ax); f2.left_apply_s_pauli(t_ax); }
                    else if ((ev.s_pow & 3) == 3) f2.left_apply_s_pauli(negate_sp(t_ax));
                    advance(step + 1, u, std::move(f2), bw, we * p1);
                }
            } else {
                const SP R_u = to_sp(ev.p1, nw);
                if (disc_set[u]) {
                    branch_op(fe, R_u, we, [&](PostGFHybridFrame f2, double w2) {
                        advance(step + 1, u + 1, std::move(f2), bw, w2);
                    });
                } else if (pair_first[u] >= 0) {
                    const int p_idx = pair_first[u];
                    const int j = pair_partner[u];
                    const int b = static_cast<int>(((a_bits >> u) & 1ULL) ^ ((a_bits >> j) & 1ULL));
                    for (int y = 0; y < 2; ++y) {
                        PostGFHybridFrame fy = fe;
                        auto nbw = bw;
                        nbw[p_idx] = fy.add_bell_pair(b, y);
                        fy.left_apply_cnot_pauli_to_target(R_u, nbw[p_idx].first);
                        const SP qp = fy.Z[nbw[p_idx].first];
                        const auto [kind, p0, p1] = fy.born_probs(qp);
                        (void)kind;
                        if (p0 > 1e-15) {
                            PostGFHybridFrame f2 = fy;
                            f2.measure_internal(qp, 0, nullptr);
                            advance(step + 1, u + 1, std::move(f2), nbw, 0.5 * we * p0);
                        }
                        if (p1 > 1e-15) {
                            PostGFHybridFrame f2 = fy;
                            f2.measure_internal(qp, 1, nullptr);
                            f2.left_apply_s_pauli(R_u);
                            advance(step + 1, u + 1, std::move(f2), nbw, 0.5 * we * p1);
                        }
                    }
                } else if (pair_second[u] >= 0) {
                    const int p_idx = pair_second[u];
                    fe.left_apply_cnot_pauli_to_target(R_u, bw[p_idx].second);
                    const SP qp = fe.Z[bw[p_idx].second];
                    const auto [kind, p0, p1] = fe.born_probs(qp);
                    (void)kind;
                    if (p0 > 1e-15) {
                        PostGFHybridFrame f2 = fe;
                        f2.measure_internal(qp, 0, nullptr);
                        advance(step + 1, u + 1, std::move(f2), bw, we * p0);
                    }
                    if (p1 > 1e-15) {
                        PostGFHybridFrame f2 = fe;
                        f2.measure_internal(qp, 1, nullptr);
                        f2.left_apply_s_pauli(R_u);
                        advance(step + 1, u + 1, std::move(f2), bw, we * p1);
                    }
                } else {
                    const int wm = fe.add_wire(true, static_cast<int>((a_bits >> u) & 1ULL));
                    fe.left_apply_cnot_pauli_to_target(R_u, wm);
                    const SP qp = fe.Z[wm];
                    const auto [kind, p0, p1] = fe.born_probs(qp);
                    (void)kind;
                    if (p0 > 1e-15) {
                        PostGFHybridFrame f2 = fe;
                        f2.measure_internal(qp, 0, nullptr);
                        advance(step + 1, u + 1, std::move(f2), bw, we * p0);
                    }
                    if (p1 > 1e-15) {
                        PostGFHybridFrame f2 = fe;
                        f2.measure_internal(qp, 1, nullptr);
                        f2.left_apply_s_pauli(R_u);
                        advance(step + 1, u + 1, std::move(f2), bw, we * p1);
                    }
                }
            }
        });
    };

    advance(0, 0, PostGFHybridFrame(n, false),
            std::vector<std::pair<int, int>>(res.jit_pairs.size(), {-1, -1}), 1.0);
    return p0_total;
}

PostGFProgram strip_discards_prog(const PostGFProgram& prog, const std::vector<int>& discards) {
    if (discards.empty() || prog.magic_out == 0) return prog;
    std::vector<uint8_t> rem(static_cast<size_t>(std::max(0, prog.magic_out)), 0);
    for (int d : discards) {
        if (d >= 0 && d < prog.magic_out) rem[static_cast<size_t>(d)] = 1;
    }
    PostGFProgram out = prog;
    out.events.clear();
    out.events.reserve(prog.events.size());
    int u = 0;
    int kept_magic = 0;
    for (const auto& ev : prog.events) {
        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
            if (u < prog.magic_out && !rem[static_cast<size_t>(u)]) {
                out.events.push_back(ev);
                ++kept_magic;
            }
            ++u;
        } else {
            out.events.push_back(ev);
        }
    }
    out.magic_out = kept_magic;
    return out;
}

PostGFProgram virtualize_magic_event_branch(const PostGFProgram& prog, int magic_idx, int branch_ty) {
    if (magic_idx < 0 || magic_idx >= prog.magic_out) {
        throw std::out_of_range("virtualize_magic_event: magic_idx out of range");
    }
    // Exact T-gate quasiprobability channel:
    //   branch 0: I (w = +0.5,             spow = 0)
    //   branch 1: Z (w = -(sqrt(2)-1)/2,   spow = 2)
    //   branch 2: S (w = +sqrt(2)/2,       spow = 1)
    static constexpr int kBranchSpow[3] = {0, 2, 1};
    if (branch_ty < 0 || branch_ty > 2) {
        throw std::invalid_argument("virtualize_magic_event: branch_ty must be 0, 1, or 2");
    }
    const int sp = kBranchSpow[branch_ty];
    const int nw = static_cast<int>(words_for_bits(std::max(1, prog.n)));

    PostGFProgram out = prog;
    out.events.clear();
    out.events.reserve(prog.events.size() > 0 ? prog.events.size() - 1 : 0);

    bool found = false;
    SP R_v = make_sp(nw);
    int u = 0;
    for (const auto& ev : prog.events) {
        if (ev.kind == ReadoutOnlyEvent::Kind::Magic) {
            if (u == magic_idx) {
                R_v = to_sp(ev.p1, nw);
                found = true;
            } else if (found && sp != 0) {
                ReadoutOnlyEvent nev = ev;
                nev.p1 = from_sp(conj_by_spow(R_v, sp, to_sp(ev.p1, nw)));
                out.events.push_back(std::move(nev));
            } else {
                out.events.push_back(ev);
            }
            ++u;
        } else {
            if (found && sp != 0) {
                ReadoutOnlyEvent nev = ev;
                nev.p1 = from_sp(conj_by_spow(R_v, sp, to_sp(ev.p1, nw)));
                nev.p2 = from_sp(conj_by_spow(R_v, sp, to_sp(ev.p2, nw)));
                out.events.push_back(std::move(nev));
            } else {
                out.events.push_back(ev);
            }
        }
    }
    if (!found) {
        throw std::out_of_range("virtualize_magic_event: magic_idx not found in event stream");
    }
    if (sp != 0) {
        out.O = from_sp(conj_by_spow(R_v, sp, to_sp(prog.O, nw)));
    }
    out.magic_out = prog.magic_out - 1;
    return out;
}

std::array<PostGFProgram, 3> virtualize_magic_event(const PostGFProgram& prog, int magic_idx) {
    return {
        virtualize_magic_event_branch(prog, magic_idx, 0),
        virtualize_magic_event_branch(prog, magic_idx, 1),
        virtualize_magic_event_branch(prog, magic_idx, 2),
    };
}

int ro_eval_joint_reg(const PostGFProgram& prog, int branch_samples, unsigned seed) {
    if (prog.magic_out == 0) return 0;
    const auto B0 = joint_complete_for_prog(prog);
    const auto ec0 = early_readouts_for_prog(prog, B0);
    std::mt19937_64 brng(seed);
    int w_max = 0;
    const int runs = prog.n_aux > 0 ? std::max(1, branch_samples) : 1;
    for (int r = 0; r < runs; ++r) {
        const auto s = run_post_gf_shot(prog, {}, {}, false, &ec0, nullptr,
                                        false, true, 0ULL, nullptr, &brng);
        if (s.w_sim > w_max) w_max = s.w_sim;
    }
    return w_max;
}

std::string ro_prog_canonical_key(const PostGFProgram& prog) {
    auto append_u32 = [](std::string& s, uint32_t v) {
        s.append(reinterpret_cast<const char*>(&v), sizeof(v));
    };
    auto append_u64 = [](std::string& s, uint64_t v) {
        s.append(reinterpret_cast<const char*>(&v), sizeof(v));
    };
    auto append_pauli = [&](std::string& s, const ReadoutOnlyPauli& p) {
        append_u32(s, static_cast<uint32_t>(p.r & 3));
        append_u32(s, static_cast<uint32_t>(p.x.size()));
        for (uint64_t w : p.x) append_u64(s, w);
        append_u32(s, static_cast<uint32_t>(p.z.size()));
        for (uint64_t w : p.z) append_u64(s, w);
    };
    std::string key;
    key.reserve(64 + prog.events.size() * 32);
    append_u32(key, static_cast<uint32_t>(prog.n));
    append_u32(key, static_cast<uint32_t>(prog.events.size()));
    for (const auto& ev : prog.events) {
        key.push_back(ev.kind == ReadoutOnlyEvent::Kind::Magic ? 'M' : 'A');
        append_pauli(key, ev.p1);
        if (ev.kind == ReadoutOnlyEvent::Kind::AuxMeas) {
            append_pauli(key, ev.p2);
            key.push_back(static_cast<char>(ev.s_pow & 3));
        }
    }
    append_pauli(key, prog.O);
    return key;
}

ReadoutOnlyCompiledLeafSampler prepare_readout_only_m1_sampler(const ReadoutOnlyM1Result& compiled) {
    ReadoutOnlyCompiledLeafSampler s;
    s.res = &compiled;
    if (compiled.method == "stoch_k0" || compiled.method == "mix2" ||
        compiled.method == "block_mix2" || compiled.method == "adapt_block2") {
        s.mix_cache = std::make_shared<CompiledMixSampler>(compile_mix_sampler(compiled.mix_plan));
    }
    return s;
}

ReadoutOnlyShotResult sample_readout_only_m1_shot(const ReadoutOnlyCompiledLeafSampler& sampler,
                                                  uint64_t seed,
                                                  const ReadoutOnlyM1Options& opts) {
    if (!sampler.res || !sampler.res->uses_custom_sampler()) {
        throw std::invalid_argument("sample_readout_only_m1_shot called on non-custom method");
    }
    const ReadoutOnlyM1Result& res = *sampler.res;
    std::mt19937_64 rng(BitVec::splitmix64(seed ^ 0x9e3779b97f4a7c15ULL));
    ReadoutOnlyShotResult out;
    if (res.method == "triv0") {
        if (res.exact_exp_o == 1.0) out.outcome = 0;
        else if (res.exact_exp_o == -1.0) out.outcome = 1;
        else out.outcome = static_cast<int>(rng() & 1ULL);
        return out;
    }
    if (res.method == "fair") {
        out.outcome = static_cast<int>(rng() & 1ULL);
        return out;
    }
    if (res.method == "stoch_k0" || res.method == "mix2" ||
        res.method == "block_mix2" || res.method == "adapt_block2") {
        const auto* cs = static_cast<const CompiledMixSampler*>(sampler.mix_cache.get());
        if (!cs) {
            throw std::invalid_argument("sample_readout_only_m1_shot: missing compiled mix cache");
        }
        int ws = 0, wr = 0;
        out.outcome = sample_compiled_mix_shot(*cs, 0ULL, rng, &ws, &wr);
        out.w_sim = ws;
        out.w_ret = wr;
        out.w_phys_held = ws;
        return out;
    }
    if (res.method == "jit_pair_contract") {
        if (res.w_sim > opts.max_live_sv_qubits) {
            throw std::runtime_error("jit_pair_contract live width exceeds max_live_sv_qubits=" +
                                     std::to_string(opts.max_live_sv_qubits));
        }
        const auto so = run_post_gf_shot(res.jit_prog, res.jit_discards, res.jit_pairs,
                                         true, nullptr, &res.jit_q_perp,
                                         false, false, 0ULL, nullptr, &rng);
        out.outcome = so.outcome;
        out.w_sim = so.w_sim;
        out.w_ret = so.w_sim > 0 ? so.w_sim - 1 : 0;
        out.w_phys_held = so.w_phys_held;
        return out;
    }
    throw std::invalid_argument("sample_readout_only_m1_shot: unsupported method " + res.method);
}

int bound_jit_for_test(const PostGFProgram& prog, const std::vector<int>& disc,
                       const std::vector<std::pair<int, int>>& pairs,
                       bool include_fresh, int limit) {
    const auto qp = precompute_q_perp_prog(prog);
    return bound_jit(prog, disc, pairs, qp, include_fresh, limit);
}

int eval_jit_probe_width_for_test(const PostGFProgram& prog, const std::vector<int>& disc,
                                  const std::vector<std::pair<int, int>>& pairs,
                                  int branch_samples, unsigned seed) {
    const auto qp = precompute_q_perp_prog(prog);
    return eval_jit_width(prog, disc, pairs, qp, branch_samples, seed).w_sim;
}

int sample_jit_width_max_for_test(const PostGFProgram& prog, const std::vector<int>& disc,
                                  const std::vector<std::pair<int, int>>& pairs,
                                  int shots, unsigned seed) {
    const auto qp = precompute_q_perp_prog(prog);
    std::mt19937_64 rng(seed);
    int mx = 0;
    for (int k = 0; k < shots; ++k) {
        const auto r = run_post_gf_shot(prog, disc, pairs, true, nullptr, &qp, false,
                                        false, 0ULL, nullptr, &rng);
        mx = std::max(mx, r.w_sim);
    }
    return mx;
}

ReadoutOnlyShotResult sample_readout_only_m1_shot(const ReadoutOnlyM1Result& compiled,
                                                  uint64_t seed,
                                                  const ReadoutOnlyM1Options& opts) {
    return sample_readout_only_m1_shot(prepare_readout_only_m1_sampler(compiled), seed, opts);
}
