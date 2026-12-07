// phase_poly.h — Phase polynomial optimization with CNOT re-synthesis.
// [OPT FORK] Extracts phase polynomial from CNOT+T+S regions (between H/measure/barrier),
// merges terms with identical linear functions (mod 8), and re-synthesizes the circuit
// with potentially fewer T gates. Based on Amy, Maslov & Mosca (2014).

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

// ---------- BitVec: GF(2) vector (linear Boolean function) ----------

struct BitVec {
    std::vector<uint8_t> bits;  // 0 or 1 per entry

    BitVec() = default;
    explicit BitVec(int n) : bits(n, 0) {}

    // Standard basis vector e_i of dimension n.
    static BitVec basis(int n, int i);

    int size() const { return static_cast<int>(bits.size()); }

    uint8_t& operator[](int i) { return bits[i]; }
    uint8_t  operator[](int i) const { return bits[i]; }

    // XOR (GF(2) addition). Result is normalized.
    BitVec operator^(const BitVec& other) const;
    BitVec& operator^=(const BitVec& other);

    bool operator==(const BitVec& other) const;
    bool operator!=(const BitVec& other) const { return !(*this == other); }
    bool operator<(const BitVec& other) const;

    // Remove trailing zeros so map keys are canonical.
    void normalize();

    // Number of 1-bits.
    int weight() const;

    // True if all bits are zero.
    bool is_zero() const;
};

// Hash for use in unordered containers.
struct BitVecHash {
    std::size_t operator()(const BitVec& v) const;
};

// ---------- GF2Matrix: n x n binary matrix ----------

struct GF2Matrix {
    std::vector<BitVec> rows;

    GF2Matrix() = default;

    static GF2Matrix identity(int n);

    int dim() const { return static_cast<int>(rows.size()); }

    // Row operation: row[tgt] ^= row[ctrl]  (= one CNOT gate).
    void apply_cx(int ctrl, int tgt);

    // Gaussian elimination to synthesize a CNOT circuit.
    // Returns a sequence of (ctrl, tgt) pairs such that applying them
    // to the identity matrix produces *this* matrix.
    std::vector<std::pair<int,int>> synthesize_cnots() const;
};

// ---------- PhasePolynomial: map from linear function to exponent ----------

struct PhasePolynomial {
    std::map<BitVec, int> terms;  // function -> exponent mod 8

    // Add exponent for function f (merges automatically).
    void add_term(const BitVec& f, int exp);

    // Remove entries with exponent == 0 (mod 8).
    void cleanup();

    // Count of terms requiring T or Tdg (odd exponent).
    int t_count() const;

    // Total number of non-zero terms.
    int size() const { return static_cast<int>(terms.size()); }

    bool empty() const { return terms.empty(); }
};

// ---------- CnotRegion: extracted data for one CNOT+T+S region ----------

struct CnotRegion {
    int start_idx;           // index in circuit_list (inclusive)
    int end_idx;             // index in circuit_list (exclusive)
    int num_qubits;          // number of qubits in the circuit
    GF2Matrix linear_map;    // cumulative CX effect on qubit functions
    PhasePolynomial phases;  // extracted phase terms
    int original_t_count;    // T/Tdg gates in the original region
    int original_s_count;    // S gates in the original region
};

// ---------- Public API ----------

// Segment the circuit into CNOT+T+S regions (between H/measure/barrier gates)
// and extract the phase polynomial and linear map for each region.
std::vector<CnotRegion> extract_regions(
    const std::vector<std::string>& circuit_list, int num_qubits);

// Re-synthesize a region from its phase polynomial and linear map.
// Returns the gate lines for the re-synthesized region.
std::vector<std::string> resynthesize_region(const CnotRegion& region);

// Top-level phase polynomial optimizer. Same semantics as optimize_t_count():
// modifies circuit_list in place, updates t_count, returns number of T/Tdg removed.
int optimize_phase_poly(std::vector<std::string>& circuit_list, int& t_count);
