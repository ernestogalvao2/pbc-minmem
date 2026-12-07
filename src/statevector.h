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
