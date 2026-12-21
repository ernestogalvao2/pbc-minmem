// clifford_tableau.h — Backward Clifford tableau for MBQC pre-compilation.
// [OPT FORK] Part of PBC_cpp_opt.
//
// A CliffordTableau of n qubits maintains 2n rows (Paulis on n qubits with a sign)
// representing U† X_i U (rows 0..n-1) and U† Z_i U (rows n..2n-1),
// where U is the cumulative Clifford circuit appended so far.
//
// Gate update rules (appending gate G to the circuit, U → G·U):
//   backward_h(q)   : swap row_q ↔ row_{n+q}
//   backward_s(q)   : row_q := (−i)·row_q·row_{n+q}   [U†(S†X_qS)U = U†(−Y_q)U]
//   backward_sdg(q) : row_q := (+i)·row_q·row_{n+q}   [U†(SX_qS†)U = U†(+Y_q)U]
//   backward_cx(c,t): row_c     := row_c · row_t
//                     row_{n+t} := row_{n+c} · row_{n+t}  (full Pauli product)
//   backward_v(P,Q,sP,sQ): apply PauliOperator::v(P,Q,sP,sQ) to every row
//
// Note: for S/S† the phase factor (±i) is accounted for by adjusting the
// gsum exponent (mod 4) in the Pauli product formula (+3 for −i, +1 for +i).
//
// After appending all unconditional circuit gates in forward order, extract the
// back-propagated Pauli for measuring qubit q in Z basis: extract_z_pauli(q).
//
// [2b, 2026-12-03] Rows are bit-packed: 64-bit words for the x half and the z half,
// plus a sign byte; H swaps two entries of a row index.  Every update reproduces the
// former byte-vector code bit for bit (same phase table as pauli_mult_into, same sign
// mapping as PauliOperator::v / RPQproduct); tests/test_clifford_tableau.cpp checks
// this against the old implementation.  Reason: the night timings of 2026-12-02 showed
// backward_v (2n byte rows of length 2n+1, copied, two symplectic products each) at 82%
// of the MBQC time on the rotation benchmarks, where n = q + t includes every reserved
// rung qubit.

#pragma once

#include "pauli_operator.h"

#include <cstdint>
#include <string>
#include <vector>

class CliffordTableau {
public:
    int n;  // number of qubits

    // Construct identity tableau (U = I).
    explicit CliffordTableau(int n);

    // Reset this tableau to a pre-computed snapshot of the same size (zero heap allocs).
    void reset_from(const CliffordTableau& snap);
    // Reset this tableau back to identity of size `new_n` (reuses capacity when new_n == n).
    void reset_identity(int new_n);

    // ── Backward gate update rules ───────────────────────────────────────────

    // H on qubit q.
    void backward_h(int q);
    // S on qubit q.
    void backward_s(int q);
    // S† on qubit q.
    void backward_sdg(int q);
    // CX with control c and target t.
    void backward_cx(int c, int t);
    // V gate (CZX correction) parameterised by anti-commuting Paulis P, Q and
    // their measured outcomes sP, sQ.  Conjugates every row by the V Clifford.
    void backward_v(const PauliOperator& P, const PauliOperator& Q,
                    int sP, int sQ);

    // [P3.1, 2026-12-05] Fast packed-word helpers for compiling_mbqc (zero byte
    // unpack/repack on anti-commuting and commuting-check paths):
    // First stabilizer qubit i in [0, q_count) with X_i = 1 in row `r`, or -1.
    int first_stab_x_bit(int r, int q_count) const;
    // Extract magic-qubit subvector [q_count .. q_count + t_count) of row `r`
    // into packed 64-bit word buffers mx, mz (size >= ceil(t_count/64)), plus sign.
    void extract_magic_packed(int r, int q_count, int t_count,
                              uint64_t* mx, uint64_t* mz, uint8_t& sign) const;
    // Apply V(P, Q, sP, sQ) where Q is already row `row_q` of this tableau.
    // If `z_stab_idx >= 0`, P = +Z_{z_stab_idx}; else P is `*P_ptr`.
    void backward_v_with_row(int z_stab_idx, const PauliOperator* P_ptr,
                             int row_q, int sP, int sQ);
    // Copy full n-qubit packed words of row `r` into dst_x, dst_z (each of length n_words()).
    int n_words() const { return W_; }
    void extract_row_packed(int r, uint64_t* dst_x, uint64_t* dst_z, uint8_t& sign) const;
    // Same as backward_v_with_row, where P is given by full n-qubit packed words px, pz (length W_).
    void backward_v_with_packed_row(const uint64_t* px, const uint64_t* pz,
                                    uint8_t p_sign, int row_q, int sP, int sQ);

    // [P2.1, 2026-12-05] Mark qubit q as permanently retired (no further gate or
    // extraction will touch rows q or n+q).  Removes q from backward_v's active
    // row loop while leaving all remaining rows 100% bit-identical.
    void retire_qubit(int q);

    // ── Pauli extraction ─────────────────────────────────────────────────────

    // U† Z_q U  (the back-propagated Pauli for a Z measurement on qubit q).
    PauliOperator extract_z_pauli(int q) const;
    // U† X_q U.
    PauliOperator extract_x_pauli(int q) const;
    // [2b] Row r in the binary symplectic format [x_0..x_{n-1}, z_0..z_{n-1}, sign]
    // (2n+1 entries; rows 0..n-1 = U†X_iU, rows n..2n-1 = U†Z_iU).
    std::vector<uint8_t> row(int r) const;

    // ── Gate-string dispatch ─────────────────────────────────────────────────

    // Parse one MSI circuit line (h / s / sdg / cx) and apply the corresponding
    // backward update.  q_count is needed to resolve q_magic indices.
    // Lines that are not Clifford gates (measures, if-lines, blank) are ignored.
    void backward_apply_gate(const std::string& line, int q_count);

private:
    int W_;                       // 64-bit words per half (x or z) of a row
    int max_word_ = 0;            // [P2.1] highest active 64-bit word + 1 (exact upper bound on nonzero cols)
    std::vector<uint64_t> bits_;  // 2n storage slots × 2W words: x half, then z half
    std::vector<uint8_t> sign_;   // sign bit per storage slot
    std::vector<int> slot_;       // row r -> storage slot (backward_h swaps entries)

    // [P2.1] Active-qubit tracking: untouched qubits (state 0) have identity rows
    // X_q, Z_q commuting with any P, Q supported off q; retired qubits (state 2)
    // will never be read again.  Only active qubits (state 1) are looped in backward_v.
    std::vector<uint8_t> q_state_;
    std::vector<int> active_qubits_;
    std::vector<int> active_pos_;

    // Pre-allocated scratch buffers for backward_v (avoids per-call heap allocs).
    std::vector<uint64_t> px_, pz_, qx_, qz_, pqx_, pqz_;

    void activate(int q) {
        if (q_state_[q] == 0) {
            q_state_[q] = 1;
            active_pos_[q] = static_cast<int>(active_qubits_.size());
            active_qubits_.push_back(q);
            const int w1 = (q >> 6) + 1;
            if (w1 > max_word_) max_word_ = w1;
        }
    }

    uint64_t* xs(int r) { return &bits_[static_cast<size_t>(slot_[r]) * 2 * W_]; }
    uint64_t* zs(int r) { return xs(r) + W_; }
    const uint64_t* xs(int r) const { return &bits_[static_cast<size_t>(slot_[r]) * 2 * W_]; }
    const uint64_t* zs(int r) const { return xs(r) + W_; }
    uint8_t& sg(int r) { return sign_[slot_[r]]; }
    uint8_t sg(int r) const { return sign_[slot_[r]]; }

    // row_a := ph · row_a · row_b, ph = i^extra (pauli_mult_into's sign rule).
    void mult_into(int a, int b, int extra);
};
