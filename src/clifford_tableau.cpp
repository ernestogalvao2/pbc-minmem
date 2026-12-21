// clifford_tableau.cpp — implementation of the backward Clifford tableau.
// [OPT FORK] Part of PBC_cpp_opt.
// [2b, 2026-12-03] Bit-packed rows; see clifford_tableau.h.  The byte-vector version
// is in ../backups/fork_2b_2026-12-03/ and, as a reference, in
// tests/test_clifford_tableau.cpp (RefTableau).

#include "clifford_tableau.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <sstream>
#include <string>

namespace {

inline int popc(uint64_t w) { return __builtin_popcountll(w); }

inline int mod4(int v) { return ((v % 4) + 4) % 4; }

// Sum over qubits of the i-exponent of a_j · b_j for single-qubit Paulis
// (X·Y = iZ, Y·Z = iX, Z·X = iY count +1; the reverse orders count −1).
// The same table as pauli_mult_into's gsum and RPQproduct's "contribution".
// Padding bits beyond n are zero on both sides, so they contribute nothing.
inline int g_sum(const uint64_t* ax, const uint64_t* az,
                 const uint64_t* bx, const uint64_t* bz, int W) {
    int plus = 0, minus = 0;
    for (int w = 0; w < W; ++w) {
        const uint64_t x1 = ax[w], z1 = az[w], x2 = bx[w], z2 = bz[w];
        const uint64_t Y1 = x1 & z1, X1 = x1 & ~z1, Z1 = ~x1 & z1;
        const uint64_t Y2 = x2 & z2, X2 = x2 & ~z2, Z2 = ~x2 & z2;
        plus  += popc((X1 & Y2) | (Y1 & Z2) | (Z1 & X2));
        minus += popc((X1 & Z2) | (Y1 & X2) | (Z1 & Y2));
    }
    return plus - minus;
}

// Symplectic inner product mod 2 (0 = commute, 1 = anti-commute).
inline int symp(const uint64_t* ax, const uint64_t* az,
                const uint64_t* bx, const uint64_t* bz, int W) {
    uint64_t acc = 0;
    for (int w = 0; w < W; ++w)
        acc ^= (ax[w] & bz[w]) ^ (az[w] & bx[w]);
    return popc(acc) & 1;
}

// Pack the x and z halves of a byte Pauli (length 2n+1) into W words each.
void pack(const PauliOperator& P, int n, int W, std::vector<uint64_t>& x,
          std::vector<uint64_t>& z) {
    x.assign(W, 0);
    z.assign(W, 0);
    const auto& b = P.bin_vec;
    for (int i = 0; i < n; ++i) {
        if (b[i])     x[i >> 6] |= uint64_t(1) << (i & 63);
        if (b[n + i]) z[i >> 6] |= uint64_t(1) << (i & 63);
    }
}

}  // namespace

// ── Constructor ──────────────────────────────────────────────────────────────

CliffordTableau::CliffordTableau(int n) : n(n), W_((n + 63) / 64) {
    bits_.assign(static_cast<size_t>(2 * n) * 2 * W_, 0);
    sign_.assign(2 * n, 0);
    slot_.resize(2 * n);
    for (int r = 0; r < 2 * n; ++r) slot_[r] = r;
    q_state_.assign(n, 0);
    active_pos_.assign(n, -1);
    active_qubits_.reserve(n);
    px_.assign(W_, 0); pz_.assign(W_, 0);
    qx_.assign(W_, 0); qz_.assign(W_, 0);
    pqx_.assign(W_, 0); pqz_.assign(W_, 0);
    // Row i   : X_i — set x_i = 1
    // Row n+i : Z_i — set z_i = 1
    for (int i = 0; i < n; ++i) {
        xs(i)[i >> 6]     |= uint64_t(1) << (i & 63);
        zs(n + i)[i >> 6] |= uint64_t(1) << (i & 63);
    }
}

void CliffordTableau::reset_from(const CliffordTableau& snap) {
    n = snap.n;
    W_ = snap.W_;
    max_word_ = snap.max_word_;
    bits_.resize(snap.bits_.size());
    if (!snap.bits_.empty())
        std::memcpy(bits_.data(), snap.bits_.data(), snap.bits_.size() * sizeof(uint64_t));
    sign_.resize(snap.sign_.size());
    if (!snap.sign_.empty())
        std::memcpy(sign_.data(), snap.sign_.data(), snap.sign_.size());
    slot_.resize(snap.slot_.size());
    if (!snap.slot_.empty())
        std::memcpy(slot_.data(), snap.slot_.data(), snap.slot_.size() * sizeof(int));
    q_state_.resize(snap.q_state_.size());
    if (!snap.q_state_.empty())
        std::memcpy(q_state_.data(), snap.q_state_.data(), snap.q_state_.size());
    active_pos_.resize(snap.active_pos_.size());
    if (!snap.active_pos_.empty())
        std::memcpy(active_pos_.data(), snap.active_pos_.data(), snap.active_pos_.size() * sizeof(int));
    active_qubits_.assign(snap.active_qubits_.begin(), snap.active_qubits_.end());
    if (static_cast<int>(px_.size()) != W_) {
        px_.assign(W_, 0); pz_.assign(W_, 0);
        qx_.assign(W_, 0); qz_.assign(W_, 0);
        pqx_.assign(W_, 0); pqz_.assign(W_, 0);
    }
}

void CliffordTableau::reset_identity(int new_n) {
    n = new_n;
    W_ = (new_n + 63) / 64;
    max_word_ = 0;
    const size_t nbits = static_cast<size_t>(2 * n) * 2 * W_;
    bits_.resize(nbits);
    if (nbits) std::memset(bits_.data(), 0, nbits * sizeof(uint64_t));
    sign_.assign(2 * n, 0);
    slot_.resize(2 * n);
    for (int r = 0; r < 2 * n; ++r) slot_[r] = r;
    q_state_.assign(n, 0);
    active_pos_.assign(n, -1);
    active_qubits_.clear();
    if (static_cast<int>(active_qubits_.capacity()) < n) active_qubits_.reserve(n);
    px_.assign(W_, 0); pz_.assign(W_, 0);
    qx_.assign(W_, 0); qz_.assign(W_, 0);
    pqx_.assign(W_, 0); pqz_.assign(W_, 0);
    for (int i = 0; i < n; ++i) {
        xs(i)[i >> 6]     |= uint64_t(1) << (i & 63);
        zs(n + i)[i >> 6] |= uint64_t(1) << (i & 63);
    }
}

void CliffordTableau::retire_qubit(int q) {
    if (q < 0 || q >= n) return;
    if (q_state_[q] == 1) {
        const int pos = active_pos_[q];
        const int last = active_qubits_.back();
        active_qubits_[pos] = last;
        active_pos_[last] = pos;
        active_qubits_.pop_back();
        active_pos_[q] = -1;
    }
    q_state_[q] = 2;
}

// ── Backward gate updates ────────────────────────────────────────────────────

void CliffordTableau::mult_into(int a, int b, int extra) {
    // row_a := i^extra · row_a · row_b.  Sign rule of pauli_mult_into:
    // gsum = Σ g + 2 s_a + 2 s_b (mod 4), plus extra; sign = 1 iff the result is 2.
    uint64_t *ax = xs(a), *az = zs(a);
    const uint64_t *bx = xs(b), *bz = zs(b);
    const int wm = max_word_;
    int g = mod4(g_sum(ax, az, bx, bz, wm) + 2 * sg(a) + 2 * sg(b));
    g = (g + extra) % 4;
    for (int w = 0; w < wm; ++w) {
        ax[w] ^= bx[w];
        az[w] ^= bz[w];
    }
    sg(a) = (g == 2) ? 1 : 0;
}

void CliffordTableau::backward_h(int q) {
    activate(q);
    // Swap row_q ↔ row_{n+q}.
    std::swap(slot_[q], slot_[n + q]);
}

void CliffordTableau::backward_s(int q) {
    activate(q);
    // Append S on qubit q:
    //   U†_new Z_q U_new = U†Z_qU  (unchanged, since S†ZS = Z)
    //   U†_new X_q U_new = U†(S†X_qS)U = U†(-Y_q)U = (-i)·rows[q]·rows[n+q]
    // X·Z = -iY, so rows[q]·rows[n+q] = -i·U†Y_qU; multiply the phase by -i (add 3).
    mult_into(q, n + q, 3);
}

void CliffordTableau::backward_sdg(int q) {
    activate(q);
    // Append S† on qubit q: same as backward_s with phase +i (add 1).
    mult_into(q, n + q, 1);
}

void CliffordTableau::backward_cx(int c, int t) {
    activate(c);
    activate(t);
    // Append CX(c,t):
    //   row_c     := row_c · row_t           [CX†X_cCX = X_cX_t]
    //   row_{n+t} := row_{n+c} · row_{n+t}   [CX†Z_tCX = Z_cZ_t]
    mult_into(c, t, 0);
    // pauli_mult_into(v1 = row_{n+c}, v2 = row_{n+t}) written to row_{n+t}: the phase
    // depends on the order, so compute it with row_{n+c} first.
    uint64_t *tx = xs(n + t), *tz = zs(n + t);
    const uint64_t *cx_ = xs(n + c), *cz = zs(n + c);
    const int wm = max_word_;
    int g = mod4(g_sum(cx_, cz, tx, tz, wm) + 2 * sg(n + c) + 2 * sg(n + t));
    for (int w = 0; w < wm; ++w) {
        tx[w] ^= cx_[w];
        tz[w] ^= cz[w];
    }
    sg(n + t) = (g == 2) ? 1 : 0;
}

void CliffordTableau::backward_v(const PauliOperator& P, const PauliOperator& Q,
                                  int sP, int sQ) {
    // Append V gate: conjugate every active row by V, as PauliOperator::v(P, Q, sP, sQ):
    //   row anti-commutes with Q only:  row := R·P·Q, sign = (b + sP + sQ) % 2
    //   row anti-commutes with P only:  row := R·P·Q, sign = (b + sP + sQ + 1) % 2
    //   with both:                      sign flips
    // where b is RPQproduct's stored phase (its i-exponent, with 2 mapped to 1).
    assert(P.n() == n && Q.n() == n);
    pack(P, n, W_, px_, pz_);
    pack(Q, n, W_, qx_, qz_);
    // Activate any untouched qubit in supp(P) U supp(Q) so its X/Z rows are updated.
    for (int w = 0; w < W_; ++w) {
        uint64_t sup = px_[w] | pz_[w] | qx_[w] | qz_[w];
        while (sup) {
            const int bit = __builtin_ctzll(sup);
            sup &= sup - 1;
            const int q = (w << 6) + bit;
            if (q_state_[q] == 0) activate(q);
        }
    }
    const int wm = max_word_;
    for (int w = 0; w < wm; ++w) {
        pqx_[w] = px_[w] ^ qx_[w];
        pqz_[w] = pz_[w] ^ qz_[w];
    }
    // Phase of P·Q (row-independent): RPQproduct's pq_phase.
    const int pq_phase = mod4(2 * P.bin_vec.back() + 2 * Q.bin_vec.back() +
                              g_sum(px_.data(), pz_.data(), qx_.data(), qz_.data(), wm));

    auto update_row = [&](int r) {
        uint64_t *rx = xs(r), *rz = zs(r);
        const int symP = symp(rx, rz, px_.data(), pz_.data(), wm);
        const int symQ = symp(rx, rz, qx_.data(), qz_.data(), wm);
        if (symP == symQ) {
            if (symP == 1) sg(r) = (sg(r) + 1) % 2;
            return;
        }
        int rpq = mod4(2 * sg(r) + pq_phase + g_sum(rx, rz, pqx_.data(), pqz_.data(), wm));
        if (rpq == 2) rpq = 1;                   // RPQproduct's stored phase
        for (int w = 0; w < wm; ++w) {
            rx[w] ^= pqx_[w];
            rz[w] ^= pqz_[w];
        }
        sg(r) = static_cast<uint8_t>(symP == 0 ? (rpq + sP + sQ) % 2
                                               : (rpq + sP + sQ + 1) % 2);
    };

    for (int q : active_qubits_) {
        update_row(q);
        update_row(n + q);
    }
}

int CliffordTableau::first_stab_x_bit(int r, int q_count) const {
    const uint64_t* rx = xs(r);
    const int full = q_count >> 6;
    for (int w = 0; w < full; ++w) {
        if (rx[w]) return (w << 6) + __builtin_ctzll(rx[w]);
    }
    const int rem = q_count & 63;
    if (rem > 0) {
        const uint64_t masked = rx[full] & ((uint64_t(1) << rem) - 1);
        if (masked) return (full << 6) + __builtin_ctzll(masked);
    }
    return -1;
}

void CliffordTableau::extract_magic_packed(int r, int q_count, int t_count,
                                           uint64_t* mx, uint64_t* mz,
                                           uint8_t& sign) const {
    const uint64_t* rx = xs(r);
    const uint64_t* rz = zs(r);
    const int wm = (t_count + 63) / 64;
    const int w0 = q_count >> 6;
    const int sh = q_count & 63;
    if (sh == 0) {
        for (int w = 0; w < wm; ++w) {
            mx[w] = (w0 + w < W_) ? rx[w0 + w] : 0;
            mz[w] = (w0 + w < W_) ? rz[w0 + w] : 0;
        }
    } else {
        const int lsh = 64 - sh;
        for (int w = 0; w < wm; ++w) {
            const uint64_t xlo = (w0 + w < W_) ? (rx[w0 + w] >> sh) : 0;
            const uint64_t xhi = (w0 + w + 1 < W_) ? (rx[w0 + w + 1] << lsh) : 0;
            const uint64_t zlo = (w0 + w < W_) ? (rz[w0 + w] >> sh) : 0;
            const uint64_t zhi = (w0 + w + 1 < W_) ? (rz[w0 + w + 1] << lsh) : 0;
            mx[w] = xlo | xhi;
            mz[w] = zlo | zhi;
        }
    }
    const int rem = t_count & 63;
    if (rem > 0 && wm > 0) {
        const uint64_t mask = (uint64_t(1) << rem) - 1;
        mx[wm - 1] &= mask;
        mz[wm - 1] &= mask;
    }
    sign = sg(r);
}

void CliffordTableau::backward_v_with_row(int z_stab_idx, const PauliOperator* P_ptr,
                                          int row_q, int sP, int sQ) {
    uint8_t p_sign = 0;
    if (z_stab_idx >= 0) {
        std::fill(px_.begin(), px_.end(), 0);
        std::fill(pz_.begin(), pz_.end(), 0);
        pz_[z_stab_idx >> 6] = uint64_t(1) << (z_stab_idx & 63);
        p_sign = 0;
    } else {
        assert(P_ptr && P_ptr->n() == n);
        pack(*P_ptr, n, W_, px_, pz_);
        p_sign = P_ptr->bin_vec.back();
    }
    const uint64_t* src_qx = xs(row_q);
    const uint64_t* src_qz = zs(row_q);
    const uint8_t q_sign = sg(row_q);
    for (int w = 0; w < W_; ++w) {
        qx_[w] = src_qx[w];
        qz_[w] = src_qz[w];
    }
    for (int w = 0; w < W_; ++w) {
        uint64_t sup = px_[w] | pz_[w] | qx_[w] | qz_[w];
        while (sup) {
            const int bit = __builtin_ctzll(sup);
            sup &= sup - 1;
            const int q = (w << 6) + bit;
            if (q_state_[q] == 0) activate(q);
        }
    }
    const int wm = max_word_;
    for (int w = 0; w < wm; ++w) {
        pqx_[w] = px_[w] ^ qx_[w];
        pqz_[w] = pz_[w] ^ qz_[w];
    }
    const int pq_phase = mod4(2 * p_sign + 2 * q_sign +
                              g_sum(px_.data(), pz_.data(), qx_.data(), qz_.data(), wm));

    auto update_row = [&](int r) {
        uint64_t *rx = xs(r), *rz = zs(r);
        const int symP = symp(rx, rz, px_.data(), pz_.data(), wm);
        const int symQ = symp(rx, rz, qx_.data(), qz_.data(), wm);
        if (symP == symQ) {
            if (symP == 1) sg(r) = (sg(r) + 1) % 2;
            return;
        }
        int rpq = mod4(2 * sg(r) + pq_phase + g_sum(rx, rz, pqx_.data(), pqz_.data(), wm));
        if (rpq == 2) rpq = 1;
        for (int w = 0; w < wm; ++w) {
            rx[w] ^= pqx_[w];
            rz[w] ^= pqz_[w];
        }
        sg(r) = static_cast<uint8_t>(symP == 0 ? (rpq + sP + sQ) % 2
                                               : (rpq + sP + sQ + 1) % 2);
    };

    for (int q : active_qubits_) {
        update_row(q);
        update_row(n + q);
    }
}

void CliffordTableau::extract_row_packed(int r, uint64_t* dst_x, uint64_t* dst_z,
                                         uint8_t& sign) const {
    if (W_ > 0) {
        std::memcpy(dst_x, xs(r), static_cast<size_t>(W_) * sizeof(uint64_t));
        std::memcpy(dst_z, zs(r), static_cast<size_t>(W_) * sizeof(uint64_t));
    }
    sign = sg(r);
}

void CliffordTableau::backward_v_with_packed_row(const uint64_t* px, const uint64_t* pz,
                                                 uint8_t p_sign, int row_q, int sP, int sQ) {
    const uint64_t* src_qx = xs(row_q);
    const uint64_t* src_qz = zs(row_q);
    const uint8_t q_sign = sg(row_q);
    for (int w = 0; w < W_; ++w) {
        px_[w] = px[w];
        pz_[w] = pz[w];
        qx_[w] = src_qx[w];
        qz_[w] = src_qz[w];
    }
    for (int w = 0; w < W_; ++w) {
        uint64_t sup = px_[w] | pz_[w] | qx_[w] | qz_[w];
        while (sup) {
            const int bit = __builtin_ctzll(sup);
            sup &= sup - 1;
            const int q = (w << 6) + bit;
            if (q_state_[q] == 0) activate(q);
        }
    }
    const int mw = max_word_;
    for (int w = 0; w < mw; ++w) {
        pqx_[w] = px_[w] ^ qx_[w];
        pqz_[w] = pz_[w] ^ qz_[w];
    }
    const int pq_phase = mod4(2 * p_sign + 2 * q_sign +
                              g_sum(px_.data(), pz_.data(), qx_.data(), qz_.data(), mw));

    auto update_row = [&](int r) {
        uint64_t *rx = xs(r), *rz = zs(r);
        const int symP = symp(rx, rz, px_.data(), pz_.data(), mw);
        const int symQ = symp(rx, rz, qx_.data(), qz_.data(), mw);
        if (symP == symQ) {
            if (symP == 1) sg(r) = (sg(r) + 1) % 2;
            return;
        }
        int rpq = mod4(2 * sg(r) + pq_phase + g_sum(rx, rz, pqx_.data(), pqz_.data(), mw));
        if (rpq == 2) rpq = 1;
        for (int w = 0; w < mw; ++w) {
            rx[w] ^= pqx_[w];
            rz[w] ^= pqz_[w];
        }
        sg(r) = static_cast<uint8_t>(symP == 0 ? (rpq + sP + sQ) % 2
                                               : (rpq + sP + sQ + 1) % 2);
    };

    for (int q : active_qubits_) {
        update_row(q);
        update_row(n + q);
    }
}

// ── Pauli extraction ─────────────────────────────────────────────────────────

std::vector<uint8_t> CliffordTableau::row(int r) const {
    std::vector<uint8_t> b(2 * n + 1, 0);
    const uint64_t *x = xs(r), *z = zs(r);
    for (int i = 0; i < n; ++i) {
        b[i]     = (x[i >> 6] >> (i & 63)) & 1;
        b[n + i] = (z[i >> 6] >> (i & 63)) & 1;
    }
    b[2 * n] = sg(r);
    return b;
}

PauliOperator CliffordTableau::extract_z_pauli(int q) const {
    return PauliOperator(row(n + q));
}

PauliOperator CliffordTableau::extract_x_pauli(int q) const {
    return PauliOperator(row(q));
}

// ── Gate-string dispatch ──────────────────────────────────────────────────────

// Helper: parse "q_stab[i]" or "q_magic[k]" starting at a string position,
// return the qubit index (q_magic indices are offset by q_count).
static int parse_qubit_index(const std::string& line, std::size_t reg_start,
                              int q_count) {
    auto bracket = line.find('[', reg_start);
    auto rbr     = line.find(']', bracket);
    int  idx     = std::stoi(line.substr(bracket + 1, rbr - bracket - 1));
    std::string reg = line.substr(reg_start, bracket - reg_start);
    return (reg == "q_magic") ? q_count + idx : idx;
}

void CliffordTableau::backward_apply_gate(const std::string& line, int q_count) {
    if (line.rfind("h ", 0) == 0) {
        auto pos = line.find("q_stab[");
        auto end = line.find(']', pos);
        int  q   = std::stoi(line.substr(pos + 7, end - pos - 7));
        backward_h(q);

    } else if (line.rfind("sdg ", 0) == 0) {
        // Must check "sdg " before "s " (prefix match).
        auto pos = line.find("q_stab[");
        auto end = line.find(']', pos);
        int  q   = std::stoi(line.substr(pos + 7, end - pos - 7));
        backward_sdg(q);

    } else if (line.rfind("s ", 0) == 0) {
        auto pos = line.find("q_stab[");
        auto end = line.find(']', pos);
        int  q   = std::stoi(line.substr(pos + 7, end - pos - 7));
        backward_s(q);

    } else if (line.rfind("cx ", 0) == 0) {
        // "cx q_stab[c],<reg>[t];"
        auto p1  = line.find("q_stab[");
        auto e1  = line.find(']', p1);
        int  c   = std::stoi(line.substr(p1 + 7, e1 - p1 - 7));
        auto comma = line.find(',', e1);
        int  t   = parse_qubit_index(line, comma + 1, q_count);
        backward_cx(c, t);
    }
    // All other lines (measure, if, barrier, blank, v) are ignored here.
    // V gates are applied explicitly by the compilation loop via backward_v().
}
