// statevector.h — Minimal statevector simulator for Pauli measurement.
// Originally from session 4 of the PBC C++ port.
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.
//
// Supports: initialize |0⟩^n, single-qubit gates (H, T, S), CNOT,
// reset qubit, initialize from external amplitudes, measure single qubit
// (probabilistic, with projection).

#pragma once

#include <complex>
#include <cstdint>
#include <random>
#include <vector>

class Statevector {
public:
    using Complex = std::complex<double>;

    int num_qubits;
    std::vector<Complex> amps;  // length 2^num_qubits

    // Construct |0⟩^⊗n
    explicit Statevector(int n);

    // Construct from existing amplitudes (length must be 2^n for some n).
    explicit Statevector(std::vector<Complex> amplitudes);

    int dim() const { return static_cast<int>(amps.size()); }

    // ----- Single-qubit gates -----
    void h(int q);   // Hadamard
    void hs(int q);  // Fused S followed by H: |0> -> (|0>+|1>)/sqrt(2), |1> -> i(|0>-|1>)/sqrt(2)
    void t(int q);   // T = diag(1, e^{iπ/4})
    void tdg(int q); // T† = diag(1, e^{-iπ/4})
    void s(int q);   // S = diag(1, i)
    void x(int q);   // Pauli X

    // ----- Two-qubit gates -----
    void cx(int ctrl, int tgt);  // CNOT

    // ----- State manipulation -----
    // Reset qubit q to |0⟩ (partial trace + re-initialize).
    // Uses the simplified approach: measure, then flip if outcome was 1.
    void reset(int q, std::mt19937& rng);

    // Initialize from external state vector. The new amplitudes must have
    // the same dimension as the current state.
    void initialize(const std::vector<Complex>& new_amps);

    // ----- Measurement -----
    // Measure qubit q: returns 0 or 1, and projects the state.
    int measure(int q, std::mt19937& rng);

    // Probability of outcome 0 when measuring qubit q.
    double prob0(int q) const;
};

// ---------- Multi-ISA SIMD & cache-blocked fused kernels (Session 6) ----------
// Automatically selects ARM64 NEON, x86-64 AVX2+FMA (compile-time or runtime
// CPUID dispatch on GCC/Clang), or portable C++17 scalar fallback.

const char* sv_simd_isa_name();

// Compute dst[b * old_dim + i] = src[i] * blk_amps[b] for b in [0, bdim).
void sv_tensor_magic_block(const Statevector::Complex* src, size_t old_dim,
                           const Statevector::Complex* blk_amps, size_t bdim,
                           Statevector::Complex* dst, int sv_threads = 1);

// Apply H on bits in x_mask and S-then-H on bits in y_mask (disjoint masks).
// Tiles low qubits (0..9) in L1-resident 16 KB blocks and pairs high qubits into
// cache-blocked 2-qubit 4-point butterflies.
void sv_apply_h_hs_masks(Statevector::Complex* ptr, size_t dim,
                         uint64_t x_mask, uint64_t y_mask, int sv_threads = 1);

// Probability of parity(controls_and_pivot) == 0 without materializing CX gates.
double sv_fused_prob0(const Statevector::Complex* ptr, size_t dim,
                      int k, uint64_t other_mask, int sv_threads = 1);

// Project onto parity(controls_and_pivot) == bit, scale by inv_norm, and drop
// qubit k into `out` (length dim / 2).
void sv_fused_shrink(const Statevector::Complex* ptr, size_t dim,
                     int k, uint64_t other_mask, uint64_t bit, double inv_norm,
                     Statevector::Complex* out, int sv_threads = 1);

// Probability that parity(idx & mask) == 0 over [0, dim).
double sv_parity0_prob(const Statevector::Complex* ptr, size_t dim,
                       uint64_t mask, int sv_threads = 1);

// Multiply ptr[idx] in-place by c0 if parity(idx & mask) == 0, else by c1.
void sv_apply_parity_diag_inplace(Statevector::Complex* ptr, size_t dim,
                                  uint64_t mask, Statevector::Complex c0,
                                  Statevector::Complex c1, int sv_threads = 1);

// Single-pass L1-tiled low-qubit (0..9) H/HS followed immediately by parity-0
// probability accumulation on each hot 16 KB tile.
double sv_apply_low_h_hs_and_parity0(Statevector::Complex* ptr, size_t dim,
                                     uint64_t lo_x, uint64_t lo_y,
                                     uint64_t parity_mask, int sv_threads = 1);

// ---------- Extension E2: Direct Pauli rotation & 1-slot promotion kernels ----------
// Apply exp(-i * half_theta * (-1)^sign * P_M) in-place on `ptr` (length dim),
// where P_M has X-support `x_mask` and Z-support `z_mask` (Y = iXZ where both set).
void sv_apply_pauli_rot_inplace(Statevector::Complex* ptr, size_t dim,
                                uint64_t x_mask, uint64_t z_mask,
                                double half_theta, int sign, int sv_threads = 1);

// Compute exp(-i * half_theta * (-1)^sign * (X_new (x) P_M)) (|0>_new (x) src)
// into `dst` (length 2 * old_dim, new qubit at MSB index old_dim).
void sv_promote_pauli_rot(const Statevector::Complex* src, size_t old_dim,
                          uint64_t x_mask, uint64_t z_mask,
                          double half_theta, int sign,
                          Statevector::Complex* dst, int sv_threads = 1);

// ---------- Extension E6a: Single-precision (fp32) compressed SV kernels ----------
using ComplexF32 = std::complex<float>;

void sv_f32_tensor_magic_block(const ComplexF32* src, size_t old_dim,
                               const ComplexF32* blk_amps, size_t bdim,
                               ComplexF32* dst, int sv_threads = 1);

void sv_f32_apply_h_hs_masks(ComplexF32* ptr, size_t dim,
                             uint64_t x_mask, uint64_t y_mask, int sv_threads = 1);

double sv_f32_fused_prob0(const ComplexF32* ptr, size_t dim,
                          int k, uint64_t other_mask, int sv_threads = 1);

void sv_f32_fused_shrink(const ComplexF32* ptr, size_t dim,
                         int k, uint64_t other_mask, uint64_t bit, float inv_norm,
                         ComplexF32* out, int sv_threads = 1);

double sv_f32_parity0_prob(const ComplexF32* ptr, size_t dim,
                           uint64_t mask, int sv_threads = 1);

void sv_f32_apply_parity_diag_inplace(ComplexF32* ptr, size_t dim,
                                      uint64_t mask, ComplexF32 c0,
                                      ComplexF32 c1, int sv_threads = 1);

void sv_f32_apply_pauli_rot_inplace(ComplexF32* ptr, size_t dim,
                                    uint64_t x_mask, uint64_t z_mask,
                                    double half_theta, int sign, int sv_threads = 1);

void sv_f32_promote_pauli_rot(const ComplexF32* src, size_t old_dim,
                              uint64_t x_mask, uint64_t z_mask,
                              double half_theta, int sign,
                              ComplexF32* dst, int sv_threads = 1);
