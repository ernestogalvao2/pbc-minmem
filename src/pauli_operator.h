// pauli_operator.h — Pauli operator engine for Pauli-based computation
// Ported from Python (F.C.R. Peres) to C++.
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.
//
// A Hermitian Pauli operator on n qubits is represented by a binary vector
// of length 2n+1:  [x_0 .. x_{n-1}, z_0 .. z_{n-1}, sign]
// where sign=0 means +, sign=1 means -.

#pragma once

#include <cassert>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// ---------- BitMatrix: packed mod-2 matrix for nullspace computation ----------
// Each row is stored as ceil(total_cols/64) uint64_t words.
// Row XOR is word-by-word, giving ~64x speedup over per-element int ops.

class BitMatrix {
public:
    int total_cols_ = 0;
    int n_words_ = 0;                 // words per row
    int n_rows_ = 0;
    int cached_rows_ = 0;             // rows [0, cached_rows_) already have valid pivot_col_
    std::vector<uint64_t> data_;      // flat contiguous buffer: row r starts at r * n_words_

    // Cached pivot information (persists across incremental nullspace calls).
    // pivot_col_[r] = the pivot column for row r (-1 if unknown)
    // col_to_row_[c] = which row has its pivot at column c (-1 if none)
    std::vector<int> pivot_col_;
    std::vector<int> col_to_row_;

    BitMatrix() = default;
    explicit BitMatrix(int total_cols)
        : total_cols_(total_cols),
          n_words_((total_cols + 63) / 64) {}

    // Reset dimensions & rows while keeping underlying vector capacities.
    void reset(int total_cols) {
        total_cols_ = total_cols;
        n_words_ = (total_cols + 63) / 64;
        n_rows_ = 0;
        cached_rows_ = 0;
        data_.clear();
        pivot_col_.clear();
        col_to_row_.clear();
    }

    int num_rows() const { return n_rows_; }
    int num_cols() const { return total_cols_; }

    uint64_t* row_ptr(int r) {
        return data_.data() + static_cast<size_t>(r) * n_words_;
    }
    const uint64_t* row_ptr(int r) const {
        return data_.data() + static_cast<size_t>(r) * n_words_;
    }

    // Get/set individual bit.
    int get(int r, int c) const {
        return (row_ptr(r)[c >> 6] >> (c & 63)) & 1;
    }
    void set(int r, int c, int val) {
        uint64_t& w = row_ptr(r)[c >> 6];
        const uint64_t mask = uint64_t(1) << (c & 63);
        if (val) w |= mask;
        else     w &= ~mask;
    }

    // Append a zero row, return its index.
    int push_row() {
        const size_t old_sz = data_.size();
        data_.resize(old_sz + static_cast<size_t>(n_words_), uint64_t(0));
        pivot_col_.push_back(-1);
        return n_rows_++;
    }

    // Remove the last row.  Clears its pivot cache entry.
    void pop_back() {
        const int r = n_rows_ - 1;
        if (r >= 0) {
            if (pivot_col_[r] >= 0)
                col_to_row_[pivot_col_[r]] = -1;
            --n_rows_;
            data_.resize(static_cast<size_t>(n_rows_) * n_words_);
            pivot_col_.pop_back();
            if (cached_rows_ > n_rows_) cached_rows_ = n_rows_;
        }
    }

    // XOR row src into row dst (dst ^= src).
    void xor_row(int dst, int src) {
        uint64_t* __restrict__ d = row_ptr(dst);
        const uint64_t* __restrict__ s = row_ptr(src);
        for (int w = 0; w < n_words_; ++w)
            d[w] ^= s[w];
    }

    // Check if bits [0, sel_cols) of row r are all zero.
    bool is_zero_prefix(int r, int sel_cols) const {
        const uint64_t* rp = row_ptr(r);
        const int full_words = sel_cols >> 6;
        for (int w = 0; w < full_words; ++w)
            if (rp[w] != 0) return false;
        const int rem = sel_cols & 63;
        if (rem > 0) {
            const uint64_t mask = (uint64_t(1) << rem) - 1;
            if (rp[full_words] & mask) return false;
        }
        return true;
    }

    // Find first set bit in [start, end) of row r.  Returns -1 if none.
    int first_set_bit(int r, int start, int end) const {
        const uint64_t* rp = row_ptr(r);
        const int w0 = start >> 6;
        const int w1 = (end + 63) >> 6;
        for (int w = w0; w < w1; ++w) {
            uint64_t word = rp[w];
            // Mask out bits before 'start' in the first word
            if (w == w0 && (start & 63) != 0)
                word &= ~((uint64_t(1) << (start & 63)) - 1);
            // Mask out bits at or after 'end' in the last partial word
            if ((w << 6) + 64 > end) {
                const int rem = end - (w << 6);
                if (rem < 64)
                    word &= (uint64_t(1) << rem) - 1;
            }
            if (word != 0) {
                const int bit = (w << 6) + __builtin_ctzll(word);
                return (bit < end) ? bit : -1;
            }
        }
        return -1;
    }

    // Extract bits [start, start+len) of row r as a vector<int>.
    std::vector<int> extract(int r, int start, int len) const {
        std::vector<int> out(len);
        const uint64_t* rp = row_ptr(r);
        for (int i = 0; i < len; ++i) {
            const int c = start + i;
            out[i] = static_cast<int>((rp[c >> 6] >> (c & 63)) & 1);
        }
        return out;
    }

    // Extract indices i in [0, len) where bit (start + i) of row r is 1.
    void extract_set_bits(int r, int start, int len, std::vector<int>& out) const {
        out.clear();
        if (len <= 0) return;
        const uint64_t* rp = row_ptr(r);
        const int end = start + len;
        const int w0 = start >> 6;
        const int w1 = (end + 63) >> 6;
        for (int w = w0; w < w1; ++w) {
            uint64_t word = rp[w];
            if (w == w0 && (start & 63) != 0)
                word &= ~((uint64_t(1) << (start & 63)) - 1);
            if ((w << 6) + 64 > end) {
                const int rem = end - (w << 6);
                if (rem < 64)
                    word &= (uint64_t(1) << rem) - 1;
            }
            while (word) {
                const int bit = (w << 6) + __builtin_ctzll(word);
                word &= word - 1;
                out.push_back(bit - start);
            }
        }
    }

    // Bulk-set a contiguous range of bits from a uint8_t array.
    // Sets bits [col_start, col_start + count) from src[0..count-1].
    void set_range(int r, int col_start, const uint8_t* src, int count) {
        uint64_t* rp = row_ptr(r);
        for (int i = 0; i < count; ++i) {
            if (src[i]) {
                const int c = col_start + i;
                rp[c >> 6] |= uint64_t(1) << (c & 63);
            }
        }
    }

    // [P3.1, 2026-12-05] Bulk-set [x_magic(t) | z_magic(t) | sign(1)] from
    // 64-bit packed magic words mx, mz (trailing bits beyond t must be zero).
    void set_magic_packed(int r, const uint64_t* mx, const uint64_t* mz,
                          int t_count, uint8_t sign) {
        const int wm = (t_count + 63) / 64;
        uint64_t* dst = row_ptr(r);
        for (int w = 0; w < wm; ++w) dst[w] |= mx[w];
        const int w0 = t_count >> 6;
        const int sh = t_count & 63;
        if (sh == 0) {
            for (int w = 0; w < wm; ++w) dst[w0 + w] |= mz[w];
        } else {
            const int rsh = 64 - sh;
            for (int w = 0; w < wm; ++w) {
                dst[w0 + w] |= mz[w] << sh;
                if (w0 + w + 1 < n_words_) dst[w0 + w + 1] |= mz[w] >> rsh;
            }
        }
        if (sign) set(r, 2 * t_count, 1);
    }
};

class PauliOperator {
public:
    std::vector<uint8_t> bin_vec;

    explicit PauliOperator(std::vector<uint8_t> bv);

    int nr_columns() const { return static_cast<int>(bin_vec.size()); }
    int n() const { return (nr_columns() - 1) / 2; }

    int magic_weight(int q_count) const;

    // Clifford gate propagation (Aaronson–Gottesman update rules)
    void h(int i);
    void s(int i);
    void sdg(int i);
    void cx(int i, int j);
    void v(const PauliOperator& P, const PauliOperator& Q, int sP, int sQ);

    // Propagate through a gate sequence (strings like "h q_stab[0];")
    void gen_update(const std::vector<std::string>& gate_sequence, int q_count);

    // String representation: "+XZIY" etc.
    std::string to_string() const;

    // Symplectic inner product (0 = commute, 1 = anti-commute)
    int symplectic_inner_product(const PauliOperator& P) const;

    // Triple product R' = PQR  (this = R).
    // Only valid when P,Q anti-commute and R anti-commutes with exactly one.
    PauliOperator RPQproduct(const PauliOperator& P,
                             const PauliOperator& Q) const;

    // Independence check against previously measured PIPC Paulis.
    // M is the row-reduced matrix used across the computation (modified in place).
    struct IndependenceResult {
        enum Tag { DETERMINISTIC, INDEPENDENT, DEPENDENT };
        Tag tag;
        int outcome;              // valid when tag == DETERMINISTIC
        std::vector<int> kernel;  // valid when tag == DEPENDENT
    };

    IndependenceResult is_independent(
        int q_count, int t_count,
        const std::vector<PauliOperator>& pipc_Paulis,
        BitMatrix& M) const;

    // Commutation check against PIPC Paulis.
    // Returns -1 if commutes with all; otherwise index of first anti-commuting.
    // If reduced_pipc_cache is non-null, uses pre-computed reductions of
    // pipc_Paulis[q_count..] instead of recomputing them each call.
    int is_commuting(int q_count, int t_count,
                     const std::vector<PauliOperator>& pipc_Paulis,
                     const std::vector<PauliOperator>* reduced_pipc_cache = nullptr) const;
};

// Reduce a Pauli to its magic-qubit sub-vector (x-part on magic qubits,
// z-part on magic qubits, sign).  Used by is_commuting caching.
PauliOperator reduce_pauli(const PauliOperator& P, int q_count, int t_count);

// ---------- Free functions ----------

// Multiply two Pauli operators; returns the binary vector of the product.
std::vector<uint8_t> pauli_mult(int q_count, const PauliOperator& P1,
                                const PauliOperator& P2);

// Zero-allocation variant: writes product of v1*v2 into dst.
// All three buffers must have size nc = 2*n + 1.
void pauli_mult_into(int q_count, const uint8_t* v1, const uint8_t* v2,
                     uint8_t* dst, int nc);

// Mod-2 row reduction on BitMatrix. Returns the kernel vector (empty if independent).
// The matrix is modified in place (last row reduced or absorbed).
std::vector<int> nullspace(BitMatrix& matrix);

// Zero-allocation variant: returns true iff dependent, and writes the set prior-row
// indices i in [0, n_rows - 1) of the kernel into `out_indices`.
bool nullspace_into(BitMatrix& matrix, std::vector<int>& out_indices);

// Initialize the Z_1,...,Z_{q_count} Pauli list and zero-outcome list.
std::pair<std::vector<PauliOperator>, std::vector<int>> initialize_lists(
    int q_count, int t_count);
