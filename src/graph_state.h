// graph_state.h — Graph state extraction via Van den Nest decomposition.
// [OPT FORK] Part of PBC_cpp_opt.
//
// Given the Clifford backbone of an MSI circuit (all h/s/sdg/cx gates,
// ignoring measure and if lines), extract the equivalent graph state and
// local single-qubit Clifford corrections U_q such that
//   |ψ⟩ = (⊗_q U_q) |G⟩
//
// Algorithm (Van den Nest, O(n^3)):
//   1. Build the forward stabilizer tableau starting from |0⟩^n and
//      applying all Clifford gates in circuit order.
//   2. Gaussian-eliminate the x-part of the n stabilizer rows to the
//      identity, using:
//        - row swaps and row XOR (allowed stabilizer operations)
//        - local H corrections (swap x and z columns for a qubit)
//   3. Fix diagonal of the z-part (non-zero diagonal = local Y component)
//      using local S† corrections.
//   4. Remaining z-part is the adjacency matrix Γ.
//
// Reference: Van den Nest et al., PRA 69, 022316 (2004).

#pragma once

#include <cstdint>
#include <string>
#include <vector>

// ── LocalClifford ─────────────────────────────────────────────────────────────

// Single-qubit Clifford represented by the images of X and Z (both ±Pauli).
// Encoding: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z.
// Any element of the 24-element single-qubit Clifford group is uniquely
// determined by (x_to, z_to) where the images anticommute.
struct LocalClifford {
    uint8_t x_to;  // where X maps to
    uint8_t z_to;  // where Z maps to

    // Factory methods for common gates.
    static LocalClifford identity() { return {0, 4}; }  // X→+X, Z→+Z
    static LocalClifford H()        { return {4, 0}; }  // X→+Z, Z→+X
    static LocalClifford S()        { return {2, 4}; }  // X→+Y, Z→+Z
    static LocalClifford Sdg()      { return {3, 4}; }  // X→-Y, Z→+Z

    // Image of Y (derived from x_to, z_to via Y=iXZ).
    uint8_t y_to() const;

    // Composition: returns (applied_next ∘ *this).
    // i.e., *this is applied first, then applied_next.
    LocalClifford compose(const LocalClifford& applied_next) const;

    bool operator==(const LocalClifford& o) const {
        return x_to == o.x_to && z_to == o.z_to;
    }

    // Decompose into a sequence of gates from {H, S, S†}.
    // Returns gate indices: 0=H, 1=S, 2=Sdg.
    // Shortest decomposition via BFS; at most 6 gates.
    std::vector<uint8_t> decompose() const;
};

// ── GraphState ────────────────────────────────────────────────────────────────

struct GraphState {
    int n;  // total qubit count (q_count + t_count)

    // adjacency[i][j] = 1 iff there is an edge between qubits i and j.
    // Symmetric, zero diagonal.
    std::vector<std::vector<int>> adjacency;

    // local_cliffords[q] = U_q such that |ψ⟩ = (⊗_q U_q) |G⟩.
    std::vector<LocalClifford> local_cliffords;

    // Degree metrics.
    int    degree(int q) const;
    int    max_degree() const;
    double avg_degree() const;
    int    edge_count() const;

    // ── LC operations ────────────────────────────────────────────────────────

    // Local complementation on vertex v.
    // Toggles all edges among neighbors of v and updates local_cliffords[v]
    // by composing with √(−iX): X→+X, Z→−Y.
    // LC is an involution: applying twice restores the original graph.
    void lc_complement(int v);

    // Total degree of magic qubits (indices [q_count, n)).
    int total_magic_degree(int q_count) const;

    // Maximum degree among magic qubits.
    int max_magic_degree(int q_count) const;

    // Average degree of magic qubits.
    double avg_magic_degree(int q_count) const;

    // Greedy LC search: repeatedly try lc_complement(v) for all v in [0,n),
    // accept the v giving the largest decrease in total_magic_degree(q_count).
    // Stop when no single LC reduces degree, or after max_iter iterations.
    // Returns the sequence of vertices complemented.
    std::vector<int> lc_greedy_search(int q_count, int max_iter = 1000);
};

// ── Extraction function ───────────────────────────────────────────────────────

// Build the forward stabilizer tableau from circuit_list (starting from
// |0⟩^n, n = q_count + t_count) and extract the graph state via the
// Van den Nest algorithm.
//
// All h/s/sdg/cx lines in circuit_list are processed; measure, if, and
// blank lines are ignored.  Gate parsing is identical to backward_apply_gate
// (q_magic[j] → qubit index q_count + j).
GraphState extract_graph_state(const std::vector<std::string>& circuit_list,
                               int q_count, int t_count);
