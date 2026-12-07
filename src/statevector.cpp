// statevector.cpp — Minimal statevector simulator for Pauli measurement.
// Originally from session 4 of the PBC C++ port.
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.

#include "statevector.h"

#include <cassert>
#include <cmath>

static constexpr double INV_SQRT2 = 0.7071067811865475;
static const Statevector::Complex T_PHASE{INV_SQRT2, INV_SQRT2};   // e^{iπ/4}
static const Statevector::Complex TDG_PHASE{INV_SQRT2, -INV_SQRT2}; // e^{-iπ/4}
static const Statevector::Complex S_PHASE{0.0, 1.0};              // e^{iπ/2} = i

Statevector::Statevector(int n) : num_qubits(n), amps(1 << n, {0.0, 0.0}) {
    assert(n >= 0 && n <= 30);
    amps[0] = {1.0, 0.0};
}

Statevector::Statevector(std::vector<Complex> amplitudes)
    : num_qubits(0), amps(std::move(amplitudes)) {
    int d = static_cast<int>(amps.size());
    assert(d > 0 && (d & (d - 1)) == 0);  // power of 2
    while ((1 << num_qubits) < d) ++num_qubits;
}

// Gate helper: iterate over pairs of amplitudes that differ in bit `q`.
// For each pair (i0, i1) where i0 has bit q=0 and i1 has bit q=1,
// call f(amps[i0], amps[i1]).
template <typename F>
static void for_qubit_pairs(std::vector<Statevector::Complex>& amps,
                            int q, F&& f) {
    int d = static_cast<int>(amps.size());
    int mask = 1 << q;
    for (int i = 0; i < d; ++i) {
        if (i & mask) continue;  // only process i with bit q = 0
        f(amps[i], amps[i | mask]);
    }
}

void Statevector::h(int q) {
    for_qubit_pairs(amps, q, [](Complex& a, Complex& b) {
        Complex t = a;
        a = (t + b) * INV_SQRT2;
        b = (t - b) * INV_SQRT2;
    });
}

void Statevector::t(int q) {
    int mask = 1 << q;
    for (int i = 0; i < dim(); ++i) {
        if (i & mask) amps[i] *= T_PHASE;
    }
}

void Statevector::tdg(int q) {
    int mask = 1 << q;
    for (int i = 0; i < dim(); ++i) {
        if (i & mask) amps[i] *= TDG_PHASE;
    }
}

void Statevector::s(int q) {
    int mask = 1 << q;
    for (int i = 0; i < dim(); ++i) {
        if (i & mask) amps[i] *= S_PHASE;
    }
}

void Statevector::x(int q) {
    for_qubit_pairs(amps, q, [](Complex& a, Complex& b) {
        std::swap(a, b);
    });
}

void Statevector::cx(int ctrl, int tgt) {
    int cmask = 1 << ctrl;
    int tmask = 1 << tgt;
    int d = dim();
    for (int i = 0; i < d; ++i) {
        // Only act when ctrl=1 and tgt=0 (swap with tgt=1 partner).
        if ((i & cmask) && !(i & tmask)) {
            std::swap(amps[i], amps[i | tmask]);
        }
    }
}

double Statevector::prob0(int q) const {
    double p = 0.0;
    int mask = 1 << q;
    for (int i = 0; i < dim(); ++i) {
        if (!(i & mask)) p += std::norm(amps[i]);
    }
    return p;
}

int Statevector::measure(int q, std::mt19937& rng) {
    double p0 = prob0(q);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    int outcome = (dist(rng) < p0) ? 0 : 1;

    // Project and renormalize.
    int mask = 1 << q;
    double norm_sq = (outcome == 0) ? p0 : (1.0 - p0);
    double inv_norm = 1.0 / std::sqrt(norm_sq);

    for (int i = 0; i < dim(); ++i) {
        bool bit = (i & mask) != 0;
        if (static_cast<int>(bit) == outcome) {
            amps[i] *= inv_norm;
        } else {
            amps[i] = {0.0, 0.0};
        }
    }
    return outcome;
}

void Statevector::reset(int q, std::mt19937& rng) {
    int result = measure(q, rng);
    if (result == 1) x(q);  // flip back to |0⟩
}

void Statevector::initialize(const std::vector<Complex>& new_amps) {
    assert(static_cast<int>(new_amps.size()) == dim());
    amps = new_amps;
}
